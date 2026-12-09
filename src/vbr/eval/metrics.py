"""Full-catalog top-K metrics with multi-target ground truth, paired bootstrap, Holm correction and an exact
additive decomposition of ΔNDCG@K.

Conventions (stated in the report):
  * Each evaluated user u has a non-empty target set T_u (all items bought in the test window / basket).
  * Recall@K   = |top-K ∩ T_u| / |T_u|
  * HitRate@K  = 1[|top-K ∩ T_u| > 0]
  * NDCG@K     = Σ_{r<K, item_r ∈ T_u} 1/log2(r+2)  /  Σ_{r<min(K,|T_u|)} 1/log2(r+2)
  * MRR@K      = 1/(rank of first hit + 1), 0 if no hit
  * Coverage@K = distinct items recommended across users / catalog size
  * Bootstrap CIs are percentile intervals and are NOT multiplicity-adjusted; Holm adjusts p-values only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Targets = Sequence[np.ndarray]


def _hit_matrix(top_k: np.ndarray, targets: Targets) -> np.ndarray:
    """Boolean (n_users, K): whether the item at each rank is a target of that user (-1 sentinels never hit)."""
    if top_k.shape[0] != len(targets):
        raise ValueError("top_k and targets must have the same number of users")
    return np.stack([(row >= 0) & np.isin(row, np.asarray(t)) for row, t in zip(top_k, targets, strict=True)])


def _discounts(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(k) + 2.0)


def user_metrics(
    top_k: np.ndarray,
    targets: Targets,
    k_list: Sequence[int] = (10, 20),
    item_self_info: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-user metrics. `top_k` is (n_users, max_K) of item ids sorted by score, seen items already removed."""
    n_targets = np.array([len(t) for t in targets], dtype=np.float64)
    if (n_targets == 0).any():
        raise ValueError("every evaluated user needs at least one target item")
    hits_all = _hit_matrix(top_k, targets)
    out: dict[str, np.ndarray] = {}
    for k in k_list:
        hits = hits_all[:, :k]  # may be narrower than k when the catalog has fewer than k items
        disc = _discounts(k)
        n_hit = hits.sum(axis=1)
        dcg = (hits * disc[: hits.shape[1]]).sum(axis=1)
        ideal_len = np.minimum(n_targets, k).astype(int)
        idcg = np.array([disc[:m].sum() for m in ideal_len])
        first = np.where(n_hit > 0, hits.argmax(axis=1), -1)
        out[f"Recall@{k}"] = n_hit / n_targets
        out[f"HitRate@{k}"] = (n_hit > 0).astype(np.float64)
        out[f"NDCG@{k}"] = dcg / idcg
        out[f"MRR@{k}"] = np.where(first >= 0, 1.0 / (np.maximum(first, 0) + 1.0), 0.0)
        if item_self_info is not None:
            sl = top_k[:, :k]
            valid = sl >= 0
            v_sum = np.where(valid, item_self_info[np.maximum(sl, 0)], 0.0).sum(axis=1)
            v_cnt = valid.sum(axis=1)
            out[f"Novelty@{k}"] = np.where(v_cnt > 0, v_sum / np.maximum(v_cnt, 1), 0.0)
    return out


def aggregate(per_user: dict[str, np.ndarray], top_k: np.ndarray, n_items: int,
              k_list: Sequence[int] = (10, 20)) -> dict[str, float]:
    agg = {name: float(v.mean()) for name, v in per_user.items()}
    for k in k_list:
        sl = top_k[:, :k]
        agg[f"Coverage@{k}"] = np.unique(sl[sl >= 0]).size / float(n_items)
    return agg


def reachable_ceiling(targets: Targets, catalog: np.ndarray, k: int = 20) -> dict[str, np.ndarray]:
    """Best Recall@k / NDCG@k any model ranking only `catalog` items could reach per user: out-of-catalog targets are
    unreachable misses, so the ceiling is < 1 whenever some targets are new books."""
    disc = _discounts(k)
    n_t = np.array([len(t) for t in targets])
    n_r = np.array([np.isin(np.asarray(t), catalog).sum() for t in targets])
    best = np.minimum(n_r, k)
    idcg = np.array([disc[:m].sum() for m in np.minimum(n_t, k)])
    dcg = np.array([disc[:m].sum() for m in best])
    return {f"ceiling_Recall@{k}": best / n_t, f"ceiling_NDCG@{k}": dcg / idcg}


def item_self_information(train_item_counts: np.ndarray) -> np.ndarray:
    p = (train_item_counts + 1.0) / (train_item_counts.sum() + len(train_item_counts))
    return -np.log2(p)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0,
                     alpha: float = 0.05) -> dict[str, float]:
    """Paired bootstrap over users of mean(a - b). p-value = 2·min(P(Δ*≤0), P(Δ*≥0)) (bootstrap sign test)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        e = min(n_boot, s + 1000)
        boots[s:e] = d[rng.integers(0, len(d), size=(e - s, len(d)))].mean(axis=1)
    p = min(1.0, 2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {
        "delta": float(d.mean()),
        "ci_low": float(np.percentile(boots, 100 * alpha / 2)),
        "ci_high": float(np.percentile(boots, 100 * (1 - alpha / 2))),
        "p_value": float(p),
        "n_users": int(len(d)),
    }


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone)."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p[idx] * (len(p) - rank)))
        adj[idx] = running
    return adj.tolist()


def decompose_ndcg(
    top_k_a: np.ndarray, top_k_b: np.ndarray, targets: Targets, k: int = 20
) -> dict[str, float]:
    """Exact additive split of mean NDCG@k(A) − NDCG@k(B) over (user, target item) pairs:
    gained (target in A's top-k only), lost (in B's only), retained (in both, rank change).
    Descriptive only — it does not identify causes."""
    disc = _discounts(k)
    gained = lost = retained = 0.0
    n_g = n_l = n_r = 0
    for ra, rb, t in zip(top_k_a[:, :k], top_k_b[:, :k], targets, strict=True):
        idcg = disc[: min(len(t), k)].sum()
        pos_a = {int(item): r for r, item in enumerate(ra)}
        pos_b = {int(item): r for r, item in enumerate(rb)}
        for item in map(int, t):
            in_a, in_b = item in pos_a, item in pos_b
            if in_a and not in_b:
                gained += disc[pos_a[item]] / idcg
                n_g += 1
            elif in_b and not in_a:
                lost -= disc[pos_b[item]] / idcg
                n_l += 1
            elif in_a and in_b:
                retained += (disc[pos_a[item]] - disc[pos_b[item]]) / idcg
                n_r += 1
    n = len(targets)
    total = float(
        user_metrics(top_k_a, targets, (k,))[f"NDCG@{k}"].mean()
        - user_metrics(top_k_b, targets, (k,))[f"NDCG@{k}"].mean()
    )
    parts = {"gained": gained / n, "lost": lost / n, "retained_shift": retained / n}
    return {
        "delta_total": total,
        **parts,
        "n_gained": n_g,
        "n_lost": n_l,
        "n_retained": n_r,
        "abs_error": abs(total - sum(parts.values())),
    }


def top_k_from_scores(scores: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    """Top-k item indices per row after masking seen items; ties broken by lower item index.
    Slots that cannot be filled with unseen items are set to -1 so seen items never leak into Top-K."""
    s = np.where(seen, -np.inf, scores.astype(np.float64))
    order = np.lexsort((np.broadcast_to(np.arange(s.shape[1]), s.shape), -s), axis=1)
    top = order[:, :k]
    valid = np.isfinite(np.take_along_axis(s, top, axis=1))
    return np.where(valid, top, -1)
