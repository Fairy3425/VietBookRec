"""SASRec (Kang & McAuley, ICDM 2018): causal self-attention over the user's purchase sequence.

Sequence = the user's catalog purchases before the cutoff, ordered by purchase time. Purchases with the same
timestamp form one basket and have no true order: during training their order is re-shuffled every epoch (so no
fixed order is learned); at scoring time ties are ordered by item index (only the set matters for the last
hidden state up to that arbitrary order, which is applied identically to every model run).
Training follows the original: at every position predict the next item with binary cross-entropy against one
sampled negative that the user never bought. Padding id 0 is zeroed and masked out of the loss.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from vbr.models.base import Context
from vbr.models.neural import NegativeSampler, TorchRecommender


class _Net(torch.nn.Module):
    def __init__(self, n_items: int, dim: int, max_len: int, blocks: int, heads: int, dropout: float,
                 time_half_life_days: float | None = None) -> None:
        super().__init__()
        self.item = torch.nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos = torch.nn.Embedding(max_len, dim)
        self.drop = torch.nn.Dropout(dropout)
        self.heads = heads
        self.time_half_life_days = time_half_life_days
        layer = torch.nn.TransformerEncoderLayer(dim, heads, dim_feedforward=dim, dropout=dropout,
                                                 batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(dim)
        self.scale = dim**0.5
        mask = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", mask, persistent=False)

    def _time_attn_mask(self, seq: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        """Float additive attention mask (B * heads, L, L): causal + left-pad safe + -log(2)*(t_q - t_j)/h."""
        B, L = seq.shape
        causal = self.causal[:L, :L].unsqueeze(0)  # (1, L, L) True where j > q
        valid_q = seq > 0  # (B, L)
        valid_k = seq > 0  # (B, L)
        # Disallow attending to future keys or padded keys; for padded queries allow self-slot so softmax is finite.
        disallow = causal | (~valid_k.unsqueeze(1))
        eye = torch.eye(L, dtype=torch.bool, device=seq.device).unsqueeze(0)
        disallow = torch.where(valid_q.unsqueeze(-1), disallow, ~eye)

        dt_days = ((ts.unsqueeze(2) - ts.unsqueeze(1)) / 86400.0).clamp(min=0.0)
        bias = -(math.log(2.0) / float(self.time_half_life_days)) * dt_days
        mask = bias.masked_fill(disallow, float("-inf"))
        mask = torch.where(valid_q.unsqueeze(-1), mask, torch.where(eye, 0.0, float("-inf")))
        mask = mask.to(dtype=self.item.weight.dtype)
        if self.heads > 1:
            mask = mask.repeat_interleave(self.heads, dim=0)
        return mask

    def forward(self, seq: torch.Tensor, ts: torch.Tensor | None = None) -> torch.Tensor:
        keep = (seq > 0).unsqueeze(-1)
        pos = torch.arange(seq.shape[1], device=seq.device)
        h = self.drop(self.item(seq) * self.scale + self.pos(pos)) * keep
        if self.time_half_life_days is not None and math.isfinite(self.time_half_life_days) and ts is not None:
            attn_mask = self._time_attn_mask(seq, ts)
            # Bypass PyTorch's C++ MHA fastpath which silently ignores 3D float additive masks under eval()+no_grad().
            for layer in self.encoder.layers:
                h = h + layer._sa_block(layer.norm1(h), attn_mask, None, is_causal=False)
                h = h + layer._ff_block(layer.norm2(h))
        else:
            h = self.encoder(h, mask=self.causal[: seq.shape[1], : seq.shape[1]])
        return self.norm(h) * keep


class SASRec(TorchRecommender):
    def _setup(self, ctx: Context, rng: np.random.Generator) -> None:
        p = self.params
        self.max_len = int(p["max_len"])
        hl = p.get("time_half_life_days")
        self.time_hl = None if hl is None else float(hl)
        n_users, self.n_items = ctx.R.shape
        df = ctx.fit_df[["user", "product_id", "purchased_at"]].copy()
        df["row"] = pd.Index(ctx.users).get_indexer(df["user"])
        df["col"] = pd.Index(ctx.items).get_indexer(df["product_id"]) + 1  # 0 = padding
        self.events = df[["row", "col", "purchased_at"]].reset_index(drop=True)
        self.n_users = n_users
        self.sampler = NegativeSampler(ctx.R.tocsr())
        self.net = _Net(self.n_items, int(p["dim"]), self.max_len, int(p["blocks"]), int(p["heads"]),
                        float(p["dropout"]), time_half_life_days=self.time_hl).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(p["lr"]), betas=(0.9, 0.98),
                                    weight_decay=float(p["l2"]))
        self.score_seqs, self.score_ts = self._sequences_with_ts(
            tiebreak=self.events["col"].to_numpy().astype(float), length=self.max_len
        )

    def _sequences_with_ts(self, tiebreak: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
        """(n_users, length) left-padded item ids and matching timestamps, latest last."""
        ev = self.events.assign(tb=tiebreak).sort_values(["row", "purchased_at", "tb"])
        out = np.zeros((self.n_users, length), dtype=np.int64)
        out_ts = np.zeros((self.n_users, length), dtype=np.float64)
        rows, cols = ev["row"].to_numpy(), ev["col"].to_numpy()
        times = ev["purchased_at"].to_numpy(dtype=np.float64)
        starts = np.r_[0, np.flatnonzero(np.diff(rows)) + 1]
        ends = np.r_[starts[1:], len(rows)]
        for s, e in zip(starts, ends, strict=True):
            lo = max(s, e - length)
            items = cols[lo:e]
            ts = times[lo:e]
            out[rows[s], length - len(items) :] = items
            out_ts[rows[s], length - len(ts) :] = ts
        return out, out_ts

    def _sequences(self, tiebreak: np.ndarray, length: int) -> np.ndarray:
        return self._sequences_with_ts(tiebreak, length)[0]

    def _train_epoch(self, rng: np.random.Generator) -> float:
        p = self.params
        full, full_ts = self._sequences_with_ts(tiebreak=rng.random(len(self.events)), length=self.max_len + 1)
        users = rng.permutation(np.flatnonzero((full > 0).sum(axis=1) >= 2))
        bs, total, n_pos = int(p["batch_size"]), 0.0, 0
        use_ts = self.time_hl is not None and math.isfinite(self.time_hl)
        for s in range(0, len(users), bs):
            u = users[s : s + bs]
            batch, batch_ts = full[u], full_ts[u]
            inp, pos = batch[:, :-1], batch[:, 1:]
            inp_ts = batch_ts[:, :-1]  # strictly observed query timestamps t_q (never t_{q+1})
            valid = (pos > 0) & (inp > 0)
            neg = np.zeros_like(pos)
            rr, cc = np.nonzero(valid)
            neg[rr, cc] = self.sampler.sample(u[rr], rng, offset=1)
            inp_t, pos_t, neg_t = (torch.from_numpy(x).to(self.device) for x in (inp, pos, neg))
            ts_t = torch.from_numpy(inp_ts).to(self.device) if use_ts else None
            m = torch.from_numpy(valid).to(self.device)
            h = self.net(inp_t, ts_t)
            pl = (h * self.net.item(pos_t)).sum(-1)
            nl = (h * self.net.item(neg_t)).sum(-1)
            loss = (F.binary_cross_entropy_with_logits(pl[m], torch.ones_like(pl[m]), reduction="sum")
                    + F.binary_cross_entropy_with_logits(nl[m], torch.zeros_like(nl[m]), reduction="sum")) / m.sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * int(m.sum())
            n_pos += int(m.sum())
        return total / max(n_pos, 1)

    def _scores(self, rows: np.ndarray) -> torch.Tensor:
        seq = torch.from_numpy(self.score_seqs[rows]).to(self.device)
        ts = (torch.from_numpy(self.score_ts[rows]).to(self.device)
              if (self.time_hl is not None and math.isfinite(self.time_hl)) else None)
        h = self.net(seq, ts)[:, -1, :]
        return h @ self.net.item.weight[1:].T
