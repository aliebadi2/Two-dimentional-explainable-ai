"""SpectralX adapted to the 42-channel PatchTST.

Faithful to the existing port: STFT/ISTFT, RBP background, FIA
insertion/deletion/combined, faithfulness@k. The only change is the channel
space: all 42 inputs are continuous, so there is no price/aux split.
"""
from __future__ import annotations

import time

import numpy as np
import torch


class ChannelSpace42:
    def __init__(self, adapter):
        self.adapter = adapter
        self.names = list(adapter.feature_cols)
        self.n_price = len(self.names)
        self.n_aux = 0
        self.n_spectral = len(self.names)

    def windows(self, adapter, ctx):
        return torch.from_numpy(adapter.cont[np.asarray(ctx, dtype=int)])

    def model_inputs(self, W, adapter, idx):
        idx = np.asarray(idx, dtype=int)
        disc = adapter.disc[idx]
        return W, disc

    def feature_channels(self, c):
        return "cont", self.names[c]


class SpectralX:
    def __init__(self, adapter, cfg):
        self.adapter = adapter
        self.cfg = cfg
        self.channels = ChannelSpace42(adapter)
        self.n_fft = int(cfg["stft"]["nperseg"])
        self.noverlap = int(cfg["stft"]["noverlap"])
        self.hop = self.n_fft - self.noverlap
        self.window = torch.hann_window(self.n_fft)
        self.L = int(adapter.lookback)
        self.F = self.n_fft // 2 + 1
        self.T = 1 + self.L // self.hop
        self.C = self.channels.n_spectral
        self.nfeat = self.C * self.F * self.T
        self.region_h = int(cfg["fia"]["region_shape"][0])
        self.region_w = int(cfg["fia"]["region_shape"][1])
        if self.F % self.region_h or self.T % self.region_w:
            raise ValueError(f"region {cfg['fia']['region_shape']} does not divide F={self.F}, T={self.T}")
        self.n_band_blocks = self.F // self.region_h
        self.n_time_blocks = self.T // self.region_w
        self.regions_per_channel = self.n_band_blocks * self.n_time_blocks
        self.nregions = self.C * self.regions_per_channel
        region_of_cell = np.empty(self.nfeat, dtype=np.int64)
        for c in range(self.C):
            base = c * self.F * self.T
            for bi in range(self.n_band_blocks):
                for tj in range(self.n_time_blocks):
                    rid = c * self.regions_per_channel + bi * self.n_time_blocks + tj
                    for f in range(bi * self.region_h, (bi + 1) * self.region_h):
                        for t in range(tj * self.region_w, (tj + 1) * self.region_w):
                            region_of_cell[base + f * self.T + t] = rid
        self.region_of_cell = torch.as_tensor(region_of_cell)
        self.region_cells = [np.where(region_of_cell == r)[0] for r in range(self.nregions)]

    def _stft(self, x):
        B, C, L = x.shape
        z = torch.stft(x.permute(0, 2, 1).reshape(B * C, L), n_fft=self.n_fft,
                       hop_length=self.hop, win_length=self.n_fft, window=self.window,
                       center=True, pad_mode="constant", return_complex=True)
        return z.reshape(B, C, self.F, self.T)

    def _istft(self, Z):
        P, C, F, T = Z.shape
        x = torch.istft(Z.reshape(P * C, F, T), n_fft=self.n_fft,
                        hop_length=self.hop, win_length=self.n_fft, window=self.window,
                        center=True, length=self.L)
        return x.reshape(P, C, self.L)

    def _score(self, W, ctx):
        if np.isscalar(ctx):
            idx = np.full(len(W), int(ctx), dtype=int)
        else:
            idx = np.asarray(ctx, dtype=int)
            if len(idx) == 1 and len(W) > 1:
                idx = np.full(len(W), int(idx[0]), dtype=int)
        return self.adapter.score(W.numpy() if torch.is_tensor(W) else W,
                                  self.adapter.disc[idx], idx)

    def _rbp(self, Z):
        mag = Z.abs()
        mu = mag.mean(dim=-1)
        sd = mag.std(dim=-1)
        band = (mu / (sd + 1e-12)).argmax(dim=-1)
        idx = band.view(Z.shape[0], self.C, 1, 1).expand(Z.shape[0], self.C, 1, self.T)
        Zb = torch.zeros_like(Z)
        Zb.scatter_(2, idx, Z.gather(2, idx))
        return Zb, band

    def _sample_masks(self, rng, P, R, pool, exclude):
        allowed = np.setdiff1d(pool, np.asarray(exclude, dtype=np.int64))
        R = min(R, len(allowed))
        rand = rng.random((P, len(allowed)), dtype=np.float32)
        pick = np.argpartition(rand, R - 1, axis=1)[:, :R]
        return allowed[pick]

    def _aggregate(self, M, s):
        counts = M.sum(dim=0)
        sums = M.t().mv(torch.as_tensor(s, dtype=torch.float32))
        return (sums / counts.clamp(min=1)).numpy(), counts.numpy()

    def run(self, ctx, method="combined", direction=1, background=None,
            num_perturbations=None, selected_regions=None, topk=None,
            seed=None, tag=""):
        ctx = np.asarray(ctx, dtype=int)
        N = len(ctx)
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.ndim == 0:
            dir_arr = np.full(N, float(direction))
        P = int(num_perturbations or 2000)
        R = int(selected_regions or 1)
        K = int(topk or 8)
        w_ins = 0.2
        w_del = 0.8
        rng = np.random.default_rng(seed if seed is not None else 0)

        W = self.channels.windows(self.adapter, ctx)
        Z = self._stft(W)
        Zrbp, bands = self._rbp(Z)
        if background is not None:
            Zbg = self._stft(torch.as_tensor(np.asarray(background), dtype=torch.float32))
        else:
            Zbg = Zrbp

        pool = np.arange(self.nregions)
        selected, per_iter = [], []
        t0 = time.time()
        for it in range(K):
            masks = self._sample_masks(rng, P, R, pool, selected)
            M = torch.zeros(P, self.nregions, dtype=torch.float32)
            M[np.arange(P)[:, None], masks] = 1.0
            Mcell = M.index_select(1, self.region_of_cell)
            s_ins = np.zeros(P)
            s_del = np.zeros(P)
            for n in range(N):
                Zf = Z[n].reshape(-1)
                Bf = Zbg[n].reshape(-1)
                if method in ("insertion", "combined"):
                    Zp = Bf.unsqueeze(0) + Mcell * (Zf - Bf).unsqueeze(0)
                    Wp = self._istft(Zp.reshape(P, self.C, self.F, self.T))
                    s_ins += dir_arr[n] * self._score(Wp, int(ctx[n]))
                if method in ("deletion", "combined"):
                    Zp = Zf.unsqueeze(0) + Mcell * (Bf - Zf).unsqueeze(0)
                    Wp = self._istft(Zp.reshape(P, self.C, self.F, self.T))
                    s_del += dir_arr[n] * self._score(Wp, int(ctx[n]))
            s_ins /= N
            s_del /= N
            if method == "insertion":
                pf, counts = self._aggregate(M, s_ins)
                pf[counts == 0] = -np.inf
                pf[selected] = -np.inf
                pick = int(np.argmax(pf))
                score = float(pf[pick])
            elif method == "deletion":
                pf, counts = self._aggregate(M, s_del)
                pf[counts == 0] = np.inf
                pf[selected] = np.inf
                pick = int(np.argmin(pf))
                score = float(pf[pick])
            else:
                ins_pf, ci = self._aggregate(M, s_ins)
                del_pf, cd = self._aggregate(M, s_del)
                comb = np.abs(w_ins * ins_pf - w_del * del_pf)
                comb[(ci == 0) | (cd == 0)] = -np.inf
                comb[selected] = -np.inf
                pick = int(np.argmax(comb))
                score = float(comb[pick])
            selected.append(pick)
            per_iter.append({"iter": it, "region": pick, "score": score})
            print(f"[spectralx{tag}] iter {it+1}/{K} region={pick} score={score:+.5f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)

        faith = self._faithfulness(Z, Zbg, ctx, np.asarray(selected), direction)
        return {
            "method": method,
            "direction": (float(direction) if np.ndim(direction) == 0
                          else list(map(float, np.asarray(direction)))),
            "n_samples": int(N),
            "num_perturbations": int(P), "selected_regions": int(R), "topk": int(K),
            "region_shape": [self.region_h, self.region_w],
            "n_regions": int(self.nregions),
            "selected": [int(f) for f in selected],
            "selected_named": [self._feature_name(f) for f in selected],
            "per_iter": per_iter, "faithfulness": faith,
            "rbp_bands": bands.detach().cpu().numpy().tolist(),
        }

    def _feature_name(self, r):
        per_c = self.regions_per_channel
        c = r // per_c
        rem = r % per_c
        bi = rem // self.n_time_blocks
        tj = rem % self.n_time_blocks
        src, name = self.channels.feature_channels(c)
        f0, f1 = bi * self.region_h, (bi + 1) * self.region_h
        t0, t1 = tj * self.region_w, (tj + 1) * self.region_w
        return {"region": int(r), "channel": int(c), "source": src, "name": name,
                "band_lo": int(f0), "band_hi": int(f1 - 1),
                "frame_lo": int(t0), "frame_hi": int(t1 - 1),
                "band_center": int((f0 + f1 - 1) // 2),
                "frame_center": int((t0 + t1 - 1) // 2)}

    def _faithfulness(self, Z, Zbg, ctx, feats, direction):
        out = {}
        N = len(ctx)
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.ndim == 0:
            dir_arr = np.full(N, float(direction))
        Wbase = self.channels.windows(self.adapter, ctx)
        base = self._score(Wbase, ctx)
        cells = Zbg.reshape(N, -1)
        for mode in ("zero", "bg"):
            faith, per_sample = {}, {}
            for k in range(1, len(feats) + 1):
                idx = np.concatenate([self.region_cells[f] for f in feats[:k]])
                Zf = Z.reshape(N, -1).clone()
                vals = (torch.zeros(N, len(idx), dtype=torch.complex64) if mode == "zero"
                        else cells[:, idx])
                Zf[:, idx] = vals
                Wm = self._istft(Zf.reshape(N, self.C, self.F, self.T))
                masked = self._score(Wm, ctx)
                delta = dir_arr * (base - masked)
                faith[str(k)] = float(np.mean(delta))
                per_sample[str(k)] = [float(x) for x in delta]
            out[mode] = {"faithfulness_at_k": faith, "per_sample": per_sample}
        return out
