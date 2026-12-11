"""Training and evaluation core for iter_001_crosshead."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import normalize_cont, pearson, direction, rmse
from model import build_model


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"r": pearson(pred, y), "dir": direction(pred, y), "rmse": rmse(pred, y)}


@torch.no_grad()
def predict_idx(model: nn.Module, cont_t: torch.Tensor, disc_t: torch.Tensor,
                idx: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    idx = np.asarray(idx)
    out = []
    for i in range(0, len(idx), batch):
        b = torch.as_tensor(idx[i:i + batch], dtype=torch.long)
        out.append(model(cont_t[b], disc_t[b]).detach().cpu().numpy())
    return np.concatenate(out) if out else np.array([], dtype=np.float32)


def train_model(data: dict, fit_idx: np.ndarray, ival_idx: np.ndarray, cfg: dict,
                seed: int = 0, verbose: bool = True, tag: str = "") -> tuple[nn.Module, dict]:
    t = cfg["train"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(int(cfg.get("compute", {}).get("threads", 8)))

    N = len(data["dates"])
    fit_mask = np.zeros(N, bool)
    fit_mask[fit_idx] = True
    cont, m, s = normalize_cont(data["cont"], fit_mask,
                                mode=t.get("normalize_mode", "fixed"))
    disc = data["disc"]
    y = data["target"].astype(np.float32)
    y_std = float(np.nanstd(y[fit_idx]))
    if not np.isfinite(y_std) or y_std <= 0:
        y_std = 1.0
    z = np.clip(y / y_std, -t["z_clip"], t["z_clip"]).astype(np.float32)

    n_cont = cont.shape[1]
    lookback = cont.shape[2]
    n_patches = (lookback - t["patch_len"]) // t["stride"] + 1
    disc_vocabs = [max(int(disc[:, d, :].max()) + 1, 2) for d in range(disc.shape[1])]
    model = build_model(cfg, n_cont, disc_vocabs, n_patches)
    if verbose:
        print(f"[{tag}] fit={len(fit_idx)} ival={len(ival_idx)} lookback={lookback} "
              f"patches={n_patches} channels={n_cont} params={model.n_params():,}", flush=True)

    cont_t = torch.from_numpy(cont)
    disc_t = torch.from_numpy(disc)
    z_t = torch.from_numpy(z)
    y_t = torch.from_numpy(y)

    head_mods = [model.head, model.channel_norm]
    if hasattr(model, "channel_score"):
        head_mods.append(model.channel_score)
    if hasattr(model, "attn_query"):
        head_mods.append(model.attn_query)
    for attr in ("snap_proj", "snap_norm", "patch_proj", "patch_ln", "snap_mlp", "snap_ln"):
        if hasattr(model, attr) and getattr(model, attr) is not None:
            head_mods.append(getattr(model, attr))
    head_ids = {id(p) for mod in head_mods for p in mod.parameters()}
    rest = [p for p in model.parameters() if id(p) not in head_ids]
    head_p = [p for p in model.parameters() if id(p) in head_ids]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": t["lr_encoder"]}, {"params": head_p, "lr": t["lr_head"]}],
        weight_decay=t["wd"],
    )
    huber = nn.HuberLoss(delta=t.get("huber_delta", 0.5))
    loss_kind = t.get("loss", "huber")

    bs = int(t["batch"])
    steps = math.ceil(len(fit_idx) / bs)
    total_steps = max(1, steps * int(t["epochs"]))
    warm = max(1, int(total_steps * t.get("warmup", 0.05)))
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    best = {"score": -9.9, "state": None, "epoch": 0, "kind": "raw"}
    patience = int(t.get("patience", 0))
    min_epochs = int(t.get("min_epochs", 0))
    improved_epoch = 0
    step = 0
    t0 = time.time()
    for epoch in range(1, int(t["epochs"]) + 1):
        model.train()
        perm = torch.randperm(len(fit_idx))
        epoch_loss = 0.0
        for bi in range(steps):
            step += 1
            scale = (step / warm if step < warm else
                     0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm))))
            for g, base in zip(opt.param_groups, (t["lr_encoder"], t["lr_head"])):
                g["lr"] = base * max(scale, 1e-3)
            idx = perm[bi * bs:(bi + 1) * bs]
            xb = cont_t[idx]
            if t.get("channel_dropout", 0):
                keep = (torch.rand(xb.size(0), xb.size(1), 1) >= t["channel_dropout"]).float()
                xb = xb * keep
            if t.get("input_noise", 0):
                xb = xb + t["input_noise"] * torch.randn_like(xb)
            pred = model(xb, disc_t[idx])
            if loss_kind == "mse":
                loss = torch.mean((pred - z_t[idx]) ** 2)
            elif loss_kind == "hybrid":
                loss = torch.mean((pred - z_t[idx]) ** 2) + t.get("w_huber", 0.5) * huber(pred, z_t[idx])
            else:
                loss = huber(pred, z_t[idx])
            if t.get("w_corr", 0):
                pb = pred - pred.mean()
                zb = z_t[idx] - z_t[idx].mean()
                corr = (pb * zb).mean() / ((pb.std() + 1e-3) * (zb.std() + 1e-6))
                loss = loss + t["w_corr"] * (1.0 - corr)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            opt.step()
            epoch_loss += float(loss.item())
            with torch.no_grad():
                sd = model.state_dict()
                for k in ema:
                    if sd[k].dtype.is_floating_point:
                        ema[k].mul_(t["ema_decay"]).add_(sd[k].float(), alpha=1 - t["ema_decay"])
                    else:
                        ema[k].copy_(sd[k])

        raw = predict_idx(model, cont_t, disc_t, ival_idx)
        vr = pearson(raw, y[ival_idx])
        probe = fit_idx[: min(1000, len(fit_idx))]
        fit_raw = predict_idx(model, cont_t, disc_t, probe)
        fr = pearson(fit_raw, y[probe])
        prev_ival = data["prev"][ival_idx]
        corr_prev = pearson(raw, prev_ival)
        ema_state = copy.deepcopy(model.state_dict())
        model.load_state_dict({k: v for k, v in ema.items()})
        emap = predict_idx(model, cont_t, disc_t, ival_idx)
        ver = pearson(emap, y[ival_idx])
        model.load_state_dict(ema_state)
        prev = best["score"]
        for kind, score, state in (("raw", vr, ema_state),
                                   ("ema", ver, {k: v.clone() for k, v in ema.items()})):
            if np.isfinite(score) and score > best["score"]:
                best = {"score": float(score), "state": copy.deepcopy(state),
                        "epoch": epoch, "kind": kind}
        if best["score"] > prev + 1e-6:
            improved_epoch = epoch
        if verbose and (epoch == 1 or epoch % max(1, int(t["epochs"]) // 8) == 0
                        or epoch == int(t["epochs"])):
            print(f"[{tag}] ep {epoch:3d}/{t['epochs']} loss={epoch_loss/steps:.4f} "
                  f"fit={fr:+.3f} val raw={vr:+.4f} ema={ver:+.4f} "
                  f"pred_sd={np.std(raw):.3f} corr_prev={corr_prev:+.3f} "
                  f"best={best['score']:+.4f} ({best['kind']}@{best['epoch']}) "
                  f"{time.time()-t0:.1f}s", flush=True)
        if patience > 0 and epoch >= min_epochs and (epoch - improved_epoch) >= patience:
            if verbose:
                print(f"[{tag}] early stop at {epoch}; best {best['kind']}@{best['epoch']} "
                      f"r={best['score']:+.4f}", flush=True)
            break

    last_state = copy.deepcopy(model.state_dict())
    last_ema = {k: v.clone() for k, v in ema.items()}
    last_epoch = epoch
    if t.get("select", "best") == "last":
        kind = t.get("select_kind", "ema")
        model.load_state_dict(last_ema if kind == "ema" else last_state)
        last_pred = predict_idx(model, cont_t, disc_t, ival_idx)
        best = {"score": float(pearson(last_pred, y[ival_idx])), "state": None,
                "epoch": last_epoch, "kind": f"last_{kind}"}
    else:
        model.load_state_dict(best["state"])
    model.eval()
    ctx = {"y_std": y_std, "m": m, "s": s, "best": best,
           "cont": cont_t, "disc": disc_t, "n_cont": n_cont, "n_patches": n_patches}
    return model, ctx


def evaluate(model: nn.Module, ctx: dict, idx: np.ndarray, y: np.ndarray) -> tuple[dict, np.ndarray]:
    pred_z = predict_idx(model, ctx["cont"], ctx["disc"], idx)
    pred = pred_z * ctx["y_std"]
    return _metrics(y[idx], pred), pred
