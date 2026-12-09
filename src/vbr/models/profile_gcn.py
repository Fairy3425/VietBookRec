"""ProfileLightGCN: semantic graph alignment (RLMRec) and language-space graph CF (AlphaRec).

Item-based basket/time profiles (`profile_source="items"`):
  - Item embedding x_i = L2-normalised bge-m3 embedding of LLM book profile (`item_source="qwen"`)
    or cleaned static metadata (`item_source="raw"`).
  - User profile p_u(t; h) = norm(sum_{b: t_b < t} 2^{-(t - t_b)/h} * m_b), where m_b is the mean of
    valid book embeddings in basket b (same user & purchased_at). Set `user_half_life_days=None` for no decay.

Fusion modes (`fusion`):
  - "align" (RLMRec-Con, Ren et al., WWW 2024):
      "item_only": lam * L_I with item projection head
      "user_item": lam * L_I + lam_u * L_U with separate item and user projection heads
  - "alpharec" (Time-Aware AlphaRec, Sheng et al., ICLR 2025):
      E_i^(0) = f_theta(x_i), E_u^(0) = 0, no free ID embedding table; propagated over the time-weighted graph.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from vbr.models.base import Context
from vbr.models.ease import load_item_embeddings_for_catalog
from vbr.models.lightgcn import LightGCN


def build_basket_user_profiles(ctx: Context, S_i: np.ndarray, has_i: np.ndarray,
                               half_life_days: float | None = 90.0) -> tuple[np.ndarray, np.ndarray]:
    """Basket-pooled, time-decayed L2-normalised user semantic profiles p_u(t; h) from purchased books."""
    n_users, d = len(ctx.users), S_i.shape[1]
    fit = ctx.fit_df
    if len(fit) == 0 or not np.any(has_i):
        return np.zeros((n_users, d), dtype=np.float32), np.zeros(n_users, dtype=bool)
    # Normalise valid item embeddings first
    norms = np.linalg.norm(S_i.astype(np.float64), axis=1, keepdims=True)
    valid_i = has_i & (norms.ravel() > 1e-12)
    X_i = np.zeros_like(S_i, dtype=np.float64)
    X_i[valid_i] = S_i[valid_i] / norms[valid_i]

    u_idx = pd.Index(ctx.users).get_indexer(fit["user"])
    i_idx = pd.Index(ctx.items).get_indexer(fit["product_id"])
    ts = fit["purchased_at"].to_numpy(dtype=np.float64)
    keep = (u_idx >= 0) & (i_idx >= 0) & (ts < ctx.cutoff)
    keep[keep] &= valid_i[i_idx[keep]]
    if not np.any(keep):
        return np.zeros((n_users, d), dtype=np.float32), np.zeros(n_users, dtype=bool)

    df = pd.DataFrame({"u": u_idx[keep], "i": i_idx[keep], "t": ts[keep]})
    # Average within each basket (u, t) first so large multi-item orders do not dominate
    baskets = df.groupby(["u", "t"], sort=False)
    S_u = np.zeros((n_users, d), dtype=np.float64)
    has_u = np.zeros(n_users, dtype=bool)
    for (u, t_b), grp in baskets:
        m_b = X_i[grp["i"].to_numpy()].mean(axis=0)
        if half_life_days is None:
            w_b = 1.0
        else:
            age_days = max(0.0, (float(ctx.cutoff) - float(t_b)) / 86400.0)
            w_b = 2.0 ** (-age_days / float(half_life_days))
        S_u[int(u)] += w_b * m_b
        has_u[int(u)] = True
    u_norms = np.linalg.norm(S_u, axis=1, keepdims=True)
    has_u &= u_norms.ravel() > 1e-12
    S_u[has_u] /= u_norms[has_u]
    S_u[~has_u] = 0.0
    return S_u.astype(np.float32), has_u


def shuffle_within_popularity_strata(ctx: Context, S_i: np.ndarray, has_i: np.ndarray,
                                     n_strata: int = 5, shuffle_seed: int = 12345
                                     ) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle valid item embeddings within fit-data popularity strata using a dedicated RNG."""
    rng = np.random.default_rng(shuffle_seed)
    pop = np.asarray(ctx.R.sum(axis=0)).ravel().astype(np.float64)
    out_S = S_i.copy()
    out_has = has_i.copy()
    valid_idx = np.flatnonzero(has_i)
    if len(valid_idx) <= 1:
        return out_S, out_has
    ranks = np.argsort(pop[valid_idx], kind="mergesort")
    strata = np.array_split(valid_idx[ranks], min(n_strata, len(valid_idx)))
    for st in strata:
        if len(st) > 1:
            perm = rng.permutation(st)
            out_S[st] = S_i[perm]
    return out_S, out_has


def profile_matrices(ctx: Context, source: str, cache_dir: str = "data/features",
                     item_source: str = "qwen", user_half_life_days: float | None = 90.0,
                     shuffle_strata: bool = False, shuffle_seed: int = 12345
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(S_user, has_user_profile, S_item, has_item_profile) aligned with ctx.users / ctx.items."""
    if "profiles" in ctx.extra and source in ctx.extra["profiles"]:
        return ctx.extra["profiles"][source]

    if source == "items":
        S_i, has_i = load_item_embeddings_for_catalog(ctx, item_source, cache_dir)
        if shuffle_strata:
            S_i, has_i = shuffle_within_popularity_strata(ctx, S_i, has_i, shuffle_seed=shuffle_seed)
        S_u, has_u = build_basket_user_profiles(ctx, S_i, has_i, half_life_days=user_half_life_days)
        return S_u, has_u, S_i, has_i

    from vbr.features.profiles import embed_item_profiles, embed_review_texts, profile_cache_path

    if source not in ("content", "all"):
        raise ValueError(f"unknown profile_source {source!r}")
    path = profile_cache_path(cache_dir)
    if not path.exists():
        raise SystemExit(f"item profiles missing: {path} (python -m vbr.features.profiles generate)")
    prof = pd.read_parquet(path)
    prof = prof[prof["product_id"].isin(ctx.items) & prof["profile"].fillna("").str.len().gt(0)]
    emb_i = embed_item_profiles(prof, cache_dir)
    pos = pd.Index(ctx.items).get_indexer(prof["product_id"])
    S_i = np.zeros((len(ctx.items), emb_i.shape[1]), dtype=np.float32)
    S_i[pos] = emb_i
    has_i = np.zeros(len(ctx.items), dtype=bool)
    has_i[pos] = True

    fit = ctx.fit_df
    text = fit.get("content", pd.Series("", index=fit.index)).fillna("").astype(str).str.strip()
    keep = (text.str.len() > 0) & (fit["created_at"] < ctx.cutoff)
    if source == "content":
        if "aspects" not in ctx.extra:
            raise ValueError("profile_source content needs the aspect table (a weights: block in the config)")
        keep &= ctx.extra["aspects"]["content"].reindex(fit.index).fillna(False).astype(bool)
    rows = fit[keep]
    emb_r = embed_review_texts(text[keep], cache_dir)
    u_idx = pd.Index(ctx.users).get_indexer(rows["user"])
    S_u = np.zeros((len(ctx.users), emb_r.shape[1]), dtype=np.float64)
    if len(u_idx) > 0:
        np.add.at(S_u, u_idx, emb_r)
    n = np.bincount(u_idx, minlength=len(ctx.users))
    has_u = n > 0
    S_u[has_u] /= n[has_u, None]
    return S_u.astype(np.float32), has_u, S_i, has_i


def info_nce(z_c: torch.Tensor, z_s: torch.Tensor, tau: float) -> torch.Tensor:
    """In-batch InfoNCE matching row r of z_c to row r of z_s against other rows."""
    logits = F.normalize(z_c, dim=1, eps=1e-8) @ F.normalize(z_s, dim=1, eps=1e-8).T / tau
    return F.cross_entropy(logits, torch.arange(len(z_c), device=z_c.device))


def _make_mlp(d_in: int, d_out: int) -> torch.nn.Sequential:
    hidden = (d_in + d_out) // 2
    return torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.LeakyReLU(), torch.nn.Linear(hidden, d_out))


class ProfileLightGCN(LightGCN):
    def _setup(self, ctx: Context, rng: np.random.Generator) -> None:
        super()._setup(ctx, rng)
        p = self.params
        self.fusion = str(p.get("fusion", "align"))
        if self.fusion not in ("align", "concat", "alpharec"):
            raise ValueError(f"unknown fusion {self.fusion!r}")
        self.align_mode = str(p.get("align_mode", "both_avg"))
        if self.align_mode not in ("both_avg", "item_only", "user_item"):
            raise ValueError(f"unknown align_mode {self.align_mode!r}")
        self.lam = float(p.get("align_lambda", 0.0))
        self.lam_u = float(p.get("align_lambda_u", self.lam))
        self.max_align_entities = int(p.get("max_align_entities", 512))

        if self.fusion == "align" and self.lam == 0.0 and (self.align_mode != "user_item" or self.lam_u == 0.0):
            self.use_profiles = False
            return

        self.use_profiles = True
        hl_u = p.get("user_half_life_days", 90.0)
        S_u, has_u, S_i, has_i = profile_matrices(
            ctx,
            source=str(p.get("profile_source", "content")),
            cache_dir=str(p.get("cache_dir", "data/features")),
            item_source=str(p.get("item_source", "qwen")),
            user_half_life_days=None if hl_u is None else float(hl_u),
            shuffle_strata=bool(p.get("shuffle_strata", False)),
            shuffle_seed=int(p.get("shuffle_seed", 12345)),
        )
        dev = self.device
        self.S_u, self.S_i = torch.from_numpy(S_u).to(dev), torch.from_numpy(S_i).to(dev)
        self.has_u, self.has_i = torch.from_numpy(has_u).to(dev), torch.from_numpy(has_i).to(dev)
        d_text, dim = S_i.shape[1], int(p["dim"])

        if self.fusion == "align":
            self.tau = float(p["align_tau"])
            if self.align_mode == "both_avg":
                self.net.add_module("proj", _make_mlp(d_text, dim).to(dev))
            elif self.align_mode == "item_only":
                self.net.add_module("proj_i", _make_mlp(d_text, dim).to(dev))
            else:
                self.net.add_module("proj_i", _make_mlp(d_text, dim).to(dev))
                self.net.add_module("proj_u", _make_mlp(d_text, dim).to(dev))
        elif self.fusion == "concat":
            self.net.add_module("side", torch.nn.Sequential(
                torch.nn.Dropout(float(p.get("side_dropout", 0.0))),
                torch.nn.Linear(d_text, int(p["side_dim"])),
            ).to(dev))
        else:
            # Time-Aware AlphaRec (Sheng et al., ICLR 2025): no free ID embedding table in optimizer.
            self.net.emb = None
            self.net.add_module("alpha_mlp", _make_mlp(d_text, dim).to(dev))

        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(p["lr"]))

    def _embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fusion == "alpharec":
            e_i0 = self.net.alpha_mlp(self.S_i) * self.has_i[:, None]
            e_u0 = e_i0.new_zeros((self.net.n_users, e_i0.shape[1]))
            x = torch.cat([e_u0, e_i0], dim=0)
            if self.net.layers == 0 or self.net.adj is None:
                return e_u0, e_i0
            cur = x
            acc = x
            for _ in range(self.net.layers):
                cur = torch.sparse.mm(self.net.adj, cur)
                acc = acc + cur
            out = acc / (self.net.layers + 1)
            return out[: self.net.n_users], out[self.net.n_users :]

        users, items = self.net.propagate()
        if self.use_profiles and self.fusion == "concat":
            gu = self.net.side(self.S_u) * self.has_u[:, None]
            gi = self.net.side(self.S_i) * self.has_i[:, None]
            users, items = torch.cat([users, gu], 1), torch.cat([items, gi], 1)
        return users, items

    def _align_term(self, emb: torch.Tensor, S: torch.Tensor, has: torch.Tensor,
                    idx: torch.Tensor, proj: torch.nn.Module) -> torch.Tensor | None:
        uniq = torch.unique(idx)
        uniq = uniq[has[uniq]]
        if len(uniq) > self.max_align_entities:
            perm = torch.randperm(len(uniq), device=uniq.device)[: self.max_align_entities]
            uniq = uniq[perm]
        if len(uniq) <= 1:
            return None
        return info_nce(emb[uniq], proj(S[uniq]), self.tau)

    def _extra_loss(self, users: torch.Tensor, items: torch.Tensor, ut: torch.Tensor, it: torch.Tensor
                    ) -> torch.Tensor | None:
        if not (self.use_profiles and self.fusion == "align"):
            return None
        if self.align_mode == "both_avg":
            terms = []
            for emb, S, has, idx in ((users, self.S_u, self.has_u, ut), (items, self.S_i, self.has_i, it)):
                t = self._align_term(emb, S, has, idx, self.net.proj)
                if t is not None:
                    terms.append(t)
            return self.lam * torch.stack(terms).mean() if terms else None
        if self.align_mode == "item_only":
            t_i = self._align_term(items, self.S_i, self.has_i, it, self.net.proj_i)
            return None if t_i is None else self.lam * t_i
        # user_item: keep item coefficient intact (lam * L_I + lam_u * L_U)
        total: torch.Tensor | None = None
        t_i = self._align_term(items, self.S_i, self.has_i, it, self.net.proj_i)
        if t_i is not None and self.lam > 0:
            total = self.lam * t_i
        t_u = self._align_term(users, self.S_u, self.has_u, ut, self.net.proj_u)
        if t_u is not None and self.lam_u > 0:
            term_u = self.lam_u * t_u
            total = term_u if total is None else total + term_u
        return total
