"""UserKNN and ItemKNN with shrinkage and exponential purchase-age decay.

Purchase-age decay weights an interaction of age `a` days at the phase cutoff by
`0.5 ** (a / half_life)`.
- UserKNN: `half_life_sim` decays user vectors used to find neighbors; `half_life_nb`
  decays neighbor purchases summed into the score.
- ItemKNN: `half_life_sim` decays vectors in item-item similarity; `half_life_profile`
  decays the user's own history when scoring.
- `None` disables decay; inverse-frequency weights and shrinkage counts always use
  binary purchases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from vbr.models.base import Context, Recommender


def age_weights(fit_df: pd.DataFrame, cutoff: float, half_life_days: float) -> np.ndarray:
    """Exponential recency weights `w = 0.5 ** (edge_age_days / half_life_days)` at `cutoff`."""
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    age = (cutoff - fit_df["purchased_at"].to_numpy(dtype=float)) / 86400.0
    if (age < 0).any():
        raise ValueError("a fit edge is after the cutoff")
    return np.power(0.5, age / float(half_life_days))


def cosine_topk(X: sp.csr_matrix, k: int, shrinkage: float, block: int = 2048) -> sp.csr_matrix:
    """Row-wise cosine similarity of X, shrunk by co-occurrence n/(n+shrinkage), top-k per row, no self."""
    X = X.tocsr().astype(np.float64)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()) + 1e-12
    Xn = (sp.diags(1.0 / norms) @ X).tocsr()
    XnT = Xn.T.tocsr()
    B = (X > 0).astype(np.float64).tocsr()
    BT = B.T.tocsr()
    n = X.shape[0]
    rows, cols, vals = [], [], []
    for b in range(0, n, block):
        S = (Xn[b : b + block] @ XnT).tocsr()
        if shrinkage > 0:
            co = (B[b : b + block] @ BT).tocsr()
            co.data = co.data / (co.data + shrinkage)
            S = S.multiply(co).tocsr()
        for r in range(S.shape[0]):
            i = b + r
            s, e = S.indptr[r], S.indptr[r + 1]
            idx, val = S.indices[s:e], S.data[s:e]
            mask = (idx != i) & (val != 0)
            idx, val = idx[mask], val[mask]
            if len(val) == 0:
                continue
            if len(val) > k:
                keep = np.argpartition(-val, k - 1)[:k]
                idx, val = idx[keep], val[keep]
            rows.append(np.full(len(idx), i))
            cols.append(idx)
            vals.append(val)
    if not rows:
        return sp.csr_matrix((n, n))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def edge_age_days(ctx: Context) -> sp.csr_matrix:
    """Age in days at the cutoff of every fit edge, same sparsity as ctx.R (ages >= 0)."""
    fit = ctx.fit_df
    age = (ctx.cutoff - fit["purchased_at"].to_numpy(dtype=float)) / 86400.0
    if (age < 0).any():
        raise ValueError("a fit edge is after the cutoff")
    u = pd.Index(ctx.users).get_indexer(fit["user"])
    i = pd.Index(ctx.items).get_indexer(fit["product_id"])
    if (u < 0).any() or (i < 0).any():
        raise ValueError("fit_df has rows outside the phase cohort/catalog")
    A = sp.csr_matrix((age, (u, i)), shape=ctx.R.shape)
    A.sum_duplicates()
    return A


def decayed(ctx: Context, half_life: float | None) -> sp.csr_matrix | None:
    """Edge values `0.5 ** (age / h)` (multiplied by ctx.W if set), or None when unchanged."""
    has_weights = ctx.W is not None and not np.all(ctx.W.data == 1.0)
    if half_life is None and not has_weights:
        return None
    R = ctx.R.astype(np.float64).tocsr()
    out = R.copy()
    if half_life is not None:
        if float(half_life) <= 0:
            raise ValueError("half-life must be positive")
        age = edge_age_days(ctx).tocsr()
        w = np.power(0.5, np.asarray(age[R.nonzero()]).ravel() / float(half_life))
        out = sp.csr_matrix((w, R.nonzero()), shape=R.shape)
    if has_weights:
        out = out.multiply(ctx.W.tocsr()).tocsr()
        out.eliminate_zeros()
    return out


class UserKNN(Recommender):
    def fit(self, ctx: Context, seed: int) -> UserKNN:
        R = ctx.R.astype(np.float64)
        A = decayed(ctx, self.params.get("half_life_sim"))
        A = R if A is None else A
        X = A
        if self.params.get("idf", True):
            item_freq = np.asarray(R.sum(axis=0)).ravel()
            X = A @ sp.diags(np.log1p(R.shape[0] / np.maximum(item_freq, 1.0)))
        self.S = cosine_topk(X, int(self.params["k"]), float(self.params.get("shrinkage", 0.0)))
        V = decayed(ctx, self.params.get("half_life_nb"))
        self.R = (R if V is None else V).tocsr()
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray((self.S[rows] @ self.R).todense())


class ItemKNN(Recommender):
    """Item-based collaborative filtering with optional temporal decay and edge weights."""

    def fit(self, ctx: Context, seed: int) -> ItemKNN:
        R = ctx.R.astype(np.float64)
        A = decayed(ctx, self.params.get("half_life_sim"))
        A = R if A is None else A
        X = A
        if self.params.get("idf", True):
            user_freq = np.asarray(R.sum(axis=1)).ravel()
            X = sp.diags(np.log1p(R.shape[1] / np.maximum(user_freq, 1.0))) @ A
        self.S = cosine_topk(X.T.tocsr(), int(self.params["k"]), float(self.params.get("shrinkage", 0.0)))
        P = decayed(ctx, self.params.get("half_life_profile"))
        self.R = (R if P is None else P).tocsr()
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray((self.R[rows] @ self.S.T).todense())
