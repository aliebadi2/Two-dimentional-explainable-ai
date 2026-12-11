"""PatchTST variants for iter_001_crosshead.

The encoder is channel-independent: each channel is patched separately and
passed through the same transformer. The head is the only place where channels
meet. `last_linear` reads the last patch of every channel jointly; this is the
main hypothesis of the iteration.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LayerScale(nn.Module):
    def __init__(self, dim: int, init: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float,
                 layerscale: bool = False, ls_init: float = 1e-4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.drop = nn.Dropout(dropout)
        self.ls1 = LayerScale(d_model, ls_init) if layerscale else nn.Identity()
        self.ls2 = LayerScale(d_model, ls_init) if layerscale else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + self.ls1(self.drop(a))
        x = x + self.ls2(self.drop(self.ff(self.norm2(x))))
        return x


class PatchTSTCrossHead(nn.Module):
    def __init__(
        self,
        n_cont: int,
        disc_vocabs: list[int],
        n_patches: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 32,
        n_layers: int = 1,
        n_heads: int = 4,
        ffn_dim: int = 64,
        dropout: float = 0.2,
        head: str = "last_linear",
        head_hidden: int = 32,
        channel_embed: bool = False,
        layerscale: bool = False,
    ):
        super().__init__()
        self.n_cont = n_cont
        self.n_patches = n_patches
        self.patch_len = patch_len
        self.stride = stride
        self.head_kind = head
        self.channel_embed = channel_embed

        self.patch_linear = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.disc_embed = nn.ModuleList([nn.Embedding(v, d_model) for v in disc_vocabs])
        if channel_embed:
            self.chan_embed = nn.Parameter(torch.randn(1, n_cont, 1, d_model) * 0.02)
        else:
            self.register_parameter("chan_embed", None)

        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, ffn_dim, dropout, layerscale) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.channel_norm = nn.LayerNorm(d_model)

        if head == "last_linear":
            in_dim = n_cont * d_model
        elif head in ("last_direct", "last_raw"):
            in_dim = n_cont * d_model
        elif head == "snap_direct":
            in_dim = n_cont * d_model + d_model
            self.snap_proj = nn.Linear(n_cont, d_model)
            self.snap_norm = nn.LayerNorm(d_model)
            nn.init.normal_(self.snap_proj.weight, std=0.02)
            nn.init.zeros_(self.snap_proj.bias)
        elif head == "last2_linear":
            in_dim = n_cont * 2 * d_model
        elif head == "mean_linear":
            in_dim = n_cont * d_model
        elif head == "attn_linear":
            in_dim = n_cont * d_model
            self.attn_query = nn.Parameter(torch.randn(d_model) * 0.02)
        elif head == "channel_linear":
            in_dim = n_cont
            self.channel_score = nn.Linear(d_model, 1)
        elif head in ("snap_linear", "snap_channel"):
            in_dim = n_cont * d_model + d_model if head == "snap_linear" else n_cont + d_model
            self.snap_proj = nn.Linear(n_cont, d_model)
            self.snap_norm = nn.LayerNorm(d_model)
            nn.init.normal_(self.snap_proj.weight, std=0.02)
            nn.init.zeros_(self.snap_proj.bias)
            if head == "snap_channel":
                self.channel_score = nn.Linear(d_model, 1)
        elif head == "snap_only":
            in_dim = d_model
            self.snap_proj = nn.Linear(n_cont, d_model)
            self.snap_norm = nn.LayerNorm(d_model)
            nn.init.normal_(self.snap_proj.weight, std=0.02)
            nn.init.zeros_(self.snap_proj.bias)
        elif head == "linear_only":
            in_dim = 1
            self.snap_proj = nn.Linear(n_cont, 1)
        elif head == "two_branch":
            in_dim = head_hidden * 2
            self.patch_proj = nn.Linear(n_cont * d_model, head_hidden)
            self.patch_ln = nn.LayerNorm(head_hidden)
            self.snap_proj = nn.Linear(n_cont, d_model)
            self.snap_norm = nn.LayerNorm(d_model)
            self.snap_mlp = nn.Linear(d_model, head_hidden)
            self.snap_ln = nn.LayerNorm(head_hidden)
            nn.init.normal_(self.snap_proj.weight, std=0.02)
            nn.init.zeros_(self.snap_proj.bias)
        else:
            raise ValueError(f"unknown head {head}")
        self.in_dim = in_dim
        if head == "last_raw":
            self.head = nn.Linear(in_dim, 1)
        elif head in ("last_direct", "snap_direct", "two_branch"):
            self.head = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 1))
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, 1),
            )
        last = self.head[-1] if isinstance(self.head, nn.Sequential) else self.head
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        if head == "channel_linear":
            nn.init.normal_(self.channel_score.weight, std=0.02)
            nn.init.zeros_(self.channel_score.bias)

    def _disc_at_patches(self, disc: torch.Tensor) -> torch.Tensor:
        t = torch.arange(self.n_patches, device=disc.device) * self.stride + self.patch_len - 1
        return disc[:, :, t]

    def _tokens(self, cont: torch.Tensor, disc: torch.Tensor) -> torch.Tensor:
        B, C, L = cont.shape
        x = cont.unfold(-1, self.patch_len, self.stride)      # (B,C,N,P)
        x = self.patch_linear(x)                               # (B,C,N,d)
        x = x + self.pos_embed[:, : x.size(2), :].unsqueeze(0)
        didx = self._disc_at_patches(disc)
        de = 0
        for e, emb in enumerate(self.disc_embed):
            de = de + emb(didx[:, e, :])                       # (B,N,d)
        x = x + de.unsqueeze(1)
        if self.chan_embed is not None:
            x = x + self.chan_embed
        x = x.reshape(B * C, x.size(2), x.size(3))
        for blk in self.blocks:
            x = blk(x)
        return self.norm_out(x).reshape(B, C, self.n_patches, -1)

    def forward(self, cont: torch.Tensor, disc: torch.Tensor) -> torch.Tensor:
        if self.head_kind == "linear_only":
            return self.snap_proj(cont[:, :, -1]).squeeze(-1)
        out = self._tokens(cont, disc)                         # (B,C,N,d)
        B, C, N, d = out.shape
        if self.head_kind in ("last_linear", "last_direct"):
            z = out[:, :, -1, :]
            z = self.channel_norm(z).reshape(B, -1)
        elif self.head_kind == "last_raw":
            z = out[:, :, -1, :].reshape(B, -1)
        elif self.head_kind == "snap_direct":
            last = self.channel_norm(out[:, :, -1, :]).reshape(B, -1)
            snap = self.snap_norm(self.snap_proj(cont[:, :, -1]))
            z = torch.cat([last, snap], dim=1)
        elif self.head_kind == "last2_linear":
            z = out[:, :, -2:, :] if N >= 2 else out
            z = self.channel_norm(z).reshape(B, -1)
        elif self.head_kind == "mean_linear":
            z = self.channel_norm(out.mean(dim=2)).reshape(B, -1)
        elif self.head_kind == "attn_linear":
            scores = (out @ self.attn_query) / math.sqrt(d)     # (B,C,N)
            w = torch.softmax(scores, dim=-1).unsqueeze(-1)
            z = self.channel_norm((w * out).sum(dim=2)).reshape(B, -1)
        elif self.head_kind == "channel_linear":
            s = self.channel_score(self.channel_norm(out[:, :, -1, :])).squeeze(-1)  # (B,C)
            z = s
        elif self.head_kind in ("snap_linear", "snap_channel"):
            last = self.channel_norm(out[:, :, -1, :]).reshape(B, -1)
            snap = self.snap_norm(self.snap_proj(cont[:, :, -1]))
            z = torch.cat([last, snap], dim=1)
            if self.head_kind == "snap_channel":
                # combine the per-channel last-patch scores with the snapshot
                s = self.channel_score(self.channel_norm(out[:, :, -1, :])).squeeze(-1)
                z = torch.cat([s, snap], dim=1)
        elif self.head_kind == "snap_only":
            z = self.snap_norm(self.snap_proj(cont[:, :, -1]))
        elif self.head_kind == "two_branch":
            last = self.channel_norm(out[:, :, -1, :]).reshape(B, -1)
            p = torch.nn.functional.gelu(self.patch_ln(self.patch_proj(last)))
            s = torch.nn.functional.gelu(
                self.snap_ln(self.snap_mlp(self.snap_norm(self.snap_proj(cont[:, :, -1]))))
            )
            z = torch.cat([p, s], dim=1)
        else:
            raise ValueError(self.head_kind)
        return self.head(z).squeeze(-1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg: dict, n_cont: int, disc_vocabs: list[int], n_patches: int) -> PatchTSTCrossHead:
    t = cfg["train"]
    return PatchTSTCrossHead(
        n_cont=n_cont,
        disc_vocabs=disc_vocabs,
        n_patches=n_patches,
        patch_len=t["patch_len"],
        stride=t["stride"],
        d_model=t["d_model"],
        n_layers=t["n_layers"],
        n_heads=t["n_heads"],
        ffn_dim=t["ffn_dim"],
        dropout=t["dropout"],
        head=t.get("head", "last_linear"),
        head_hidden=t.get("head_hidden", 32),
        channel_embed=t.get("channel_embed", False),
        layerscale=t.get("layerscale", False),
    )
