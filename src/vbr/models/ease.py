"""EASE, Time-Weighted EASE, and Semantic EASE (Steck, WWW 2019).

Closed-form linear autoencoder on the (optionally purchase-age-decayed) interaction matrix R_t:
  min_{diag(B) = 0} ||R_t - R_t B||_F^2 + lambda ||B - rho S||_F^2

With G = R_t^T R_t, H = G + lambda I, P = H^{-1}, U = H^{-1} (G + lambda rho S):
  B_{:j} = U_{:j} - P_{:j} * (U_{jj} / P_{jj}),  with diag(B) = 0.

When rho = 0, this reduces identically to vanilla or time-weighted EASE.
S is the asymmetric column-wise top-k positive cosine prior built strictly on the phase's catalog
(zero diagonal, ties broken by lower product_id; columns without a valid embedding have prior 0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

from vbr.models.base import Context, Recommender
from vbr.models.knn import age_weights


def build_semantic_prior(S_i: np.ndarray, has_i: np.ndarray, items: np.ndarray, top_k: int = 50) -> np.ndarray:
    """Column-wise top-k positive cosine prior S (n_items, n_items), diag=0, tie-broken by lower product_id.
    S[i, j] is the prior weight from historical book i to target book j."""
    n = len(items)
    if n == 0 or top_k <= 0 or not np.any(has_i):
        return np.zeros((n, n), dtype=np.float64)
    norms = np.linalg.norm(S_i.astype(np.float64), axis=1, keepdims=True)
    valid = has_i & (norms.ravel() > 1e-12)
    X = np.zeros_like(S_i, dtype=np.float64)
    X[valid] = S_i[valid] / norms[valid]
    cos = X @ X.T
    np.fill_diagonal(cos, -np.inf)
    # Invalidate rows/cols without valid embeddings
    invalid = ~valid
    if np.any(invalid):
        cos[invalid, :] = -np.inf
        cos[:, invalid] = -np.inf
    prior = np.zeros((n, n), dtype=np.float64)
    k = min(int(top_k), max(0, n - 1))
    if k == 0:
        return prior
    # Deterministic tie-breaking by lower product_id along rows for each column j
    pids = np.asarray(items)
    for j in range(n):
        if invalid[j]:
            continue
        col = cos[:, j]
        pos_idx = np.flatnonzero(col > 0.0)
        if len(pos_idx) == 0:
            continue
        if len(pos_idx) > k:
            order = np.lexsort((pids[pos_idx], -col[pos_idx]))[:k]
            pos_idx = pos_idx[order]
        vals = col[pos_idx]
        s_sum = float(vals.sum())
        if s_sum > 1e-12:
            prior[pos_idx, j] = vals / s_sum
    return prior


def solve_semantic_ease(R_t: sp.csr_matrix, ridge: float, rho: float = 0.0,
                        prior: np.ndarray | None = None) -> np.ndarray:
    """Exact float64 Cholesky solution to min_{diag(B)=0} ||R_t - R_t B||_F^2 + ridge ||B - rho S||_F^2."""
    G = (R_t.T @ R_t).toarray().astype(np.float64)
    n = G.shape[0]
    H = G.copy()
    H[np.diag_indices(n)] += float(ridge)
    cho = scipy.linalg.cho_factor(H, overwrite_a=True, check_finite=False)
    P = scipy.linalg.cho_solve(cho, np.eye(n, dtype=np.float64), check_finite=False)
    if rho > 0.0 and prior is not None:
        rhs = G + (float(ridge) * float(rho)) * prior.astype(np.float64, copy=False)
        U = scipy.linalg.cho_solve(cho, rhs, check_finite=False)
    else:
        U = np.eye(n, dtype=np.float64) - float(ridge) * P
    diag_p = np.diag(P)
    diag_u = np.diag(U)
    B = U - P * (diag_u / diag_p)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def load_item_embeddings_for_catalog(ctx: Context, source: str = "qwen",
                                     cache_dir: str = "data/features") -> tuple[np.ndarray, np.ndarray]:
    """Return (S_i, has_i) aligned with ctx.items from ctx.extra or the disk cache."""
    if "item_embeddings" in ctx.extra and source in ctx.extra["item_embeddings"]:
        return ctx.extra["item_embeddings"][source]
    from vbr.features.profiles import embed_item_profiles, embed_raw_metadata, profile_cache_path

    if source == "qwen":
        path = profile_cache_path(cache_dir)
        if not path.exists():
            raise FileNotFoundError(f"item profiles missing: {path}")
        prof = pd.read_parquet(path)
        prof = prof.drop_duplicates("product_id")
        prof = prof[prof["product_id"].isin(ctx.items) & prof["profile"].fillna("").str.len().gt(0)]
        emb = embed_item_profiles(prof, cache_dir)
        pids = prof["product_id"].to_numpy()
    elif source == "raw":
        items_df = ctx.extra.get("items")
        if items_df is None:
            items_df = pd.read_parquet(Path("data/processed/items.parquet"))
        sub = items_df.drop_duplicates("product_id")
        sub = sub[sub["product_id"].isin(ctx.items)]
        emb = embed_raw_metadata(sub, cache_dir)
        pids = sub["product_id"].to_numpy()
    else:
        raise ValueError(f"unknown item embedding source {source!r}")

    pos = pd.Index(ctx.items).get_indexer(pids)
    valid = pos >= 0
    pos, emb = pos[valid], emb[valid]
    d = emb.shape[1] if len(emb) else 1024
    S_i = np.zeros((len(ctx.items), d), dtype=np.float32)
    has_i = np.zeros(len(ctx.items), dtype=bool)
    S_i[pos] = emb
    has_i[pos] = True
    return S_i, has_i


class EASE(Recommender):
    """EASE, Time-Weighted EASE, and Semantic EASE with float32 storage and mmap export."""

    def fit(self, ctx: Context, seed: int = 0) -> EASE:
        p = self.params
        ridge = float(p["ridge"])
        rho = float(p.get("rho", 0.0))
        hl = p.get("half_life_days")
        if hl is not None:
            w = age_weights(ctx.fit_df, ctx.cutoff, float(hl))
            u_idx = pd.Index(ctx.users).get_indexer(ctx.fit_df["user"])
            i_idx = pd.Index(ctx.items).get_indexer(ctx.fit_df["product_id"])
            # Collapse duplicate (u, i) by keeping the max recency weight (same as knn.py)
            df = pd.DataFrame({"u": u_idx, "i": i_idx, "w": w}).groupby(["u", "i"], as_index=False)["w"].max()
            R_t = sp.csr_matrix((df["w"].to_numpy(np.float64), (df["u"].to_numpy(), df["i"].to_numpy())),
                                shape=ctx.R.shape)
        else:
            R_t = ctx.R.tocsr().astype(np.float64)

        prior = None
        if rho > 0.0:
            src = str(p.get("item_source", "qwen"))
            S_i, has_i = load_item_embeddings_for_catalog(ctx, src, str(p.get("cache_dir", "data/features")))
            prior = build_semantic_prior(S_i, has_i, ctx.items, top_k=int(p.get("prior_k", 50)))

        B = solve_semantic_ease(R_t, ridge=ridge, rho=rho, prior=prior)
        dtype = np.float64 if p.get("store_float64", False) else np.float32
        self.B = B.astype(dtype, copy=False)
        self.R_t = R_t.astype(dtype)
        self.items = np.asarray(ctx.items).copy()
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.R_t[rows] @ self.B, dtype=np.float64)

    def save_artifact(self, path: Path, phase_hash: str | None = None) -> None:
        """Save row-major B matrix (.npy) and catalog product_ids (.json) for mmap Sandbox & round-trip."""
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "ease_B.npy", np.ascontiguousarray(self.B, dtype=np.float32))
        import json

        meta: dict[str, Any] = {"items": self.items.tolist(), "shape": list(self.B.shape), "phase_hash": phase_hash}
        (path / "ease_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def score_sandbox(picked_indices: list[int], B_mmap: np.ndarray) -> np.ndarray:
        """Score all catalog items for a simulated user who picked `picked_indices` (equal weight, masked)."""
        if not picked_indices:
            return np.full(B_mmap.shape[1], -np.inf, dtype=np.float64)
        scores = np.asarray(B_mmap[picked_indices], dtype=np.float64).sum(axis=0)
        scores[picked_indices] = -np.inf
        return scores
