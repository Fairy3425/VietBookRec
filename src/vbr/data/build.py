"""Build the evaluation dataset from normalized reviews: interactions, k-core, baskets, global temporal split.

Design (see PROTOCOL.md):
  * interaction = (user, product) with an original purchase time; earliest purchase kept if duplicated
  * cutoffs T_val < T_test = quantiles of purchase time over all interactions
  * each evaluation window is capped at `target_horizon_days` after its cutoff: val = [T_val, min(T_test, T_val+H)),
    test = [T_test, T_test+H). Purchases in the val->test gap ("gap") and after the test window ("after_test")
    are never targets; the gap still counts as history/fit data for the test phase (it is before T_test)
  * per-cutoff cohort and catalog: at cutoff t (T_val for the val phase, T_test for the test phase) the k-core
    is computed on purchases before t only, so selecting users/items never uses the future. The cohort (users)
    and catalog (items) of a phase are that core; the model is fit on the core rows. k is chosen once, on the
    T_val core. The T_test core contains the T_val core (k-cores grow monotonically with added data).
  * a basket = all purchases of a user with the same timestamp; splitting by time never cuts a basket
  * val/test targets = every purchase of a cohort user in the window (catalog or not: out-of-catalog targets
    stay as unreachable misses), excluding books already in that user's history before the window
  * a review is *available* as a feature at cutoff T only if review.created_at < T (see `available_reviews`)
  * optional second test window: T_test2 = end of the test window, test2 window =
    [T_test2, T_test2 + H); its own core/cohort/catalog at T_test2 (columns core_test2, cohort_test2,
    in_catalog_test2); purchases after it are "after_test"

Outputs (data/processed/): interactions.parquet (cohort users, all windows, with `split` and the per-phase flags
core_val/core_test (row is in that phase's k-core = fit data), cohort_val/cohort_test, in_catalog_val/in_catalog_test),
items.parquet, split.json.

Usage: python -m vbr.data.build [--config configs/data.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SPLITS = ("train", "val", "gap", "test", "test2", "after_test")
PHASES = ("val", "test", "test2")


def interactions_from_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """One row per (user, product): earliest original purchase; reviews without purchase time are dropped."""
    df = reviews.dropna(subset=["user", "purchased_at"]).copy()
    df = df.sort_values(["user", "product_id", "purchased_at", "review_id"])
    df = df.drop_duplicates(["user", "product_id"], keep="first")
    return df.reset_index(drop=True)


def k_core(df: pd.DataFrame, k: int, user: str = "user", item: str = "product_id") -> pd.DataFrame:
    """Iteratively keep users and items with >= k interactions."""
    while True:
        uc = df[user].map(df[user].value_counts())
        ic = df[item].map(df[item].value_counts())
        keep = (uc >= k) & (ic >= k)
        if keep.all():
            return df
        df = df[keep]


@dataclass
class SplitInfo:
    t_val: float
    t_test: float
    k: int
    val_end: float = np.inf  # end (exclusive) of the val target window
    test_end: float = np.inf  # end (exclusive) of the test target window
    t_test2: float | None = None  # second test window (None = not built)
    test2_end: float | None = None

    @property
    def phases(self) -> tuple[str, ...]:
        return PHASES if self.t_test2 is not None else PHASES[:2]


def window_ends(t_val: float, t_test: float, horizon_days: float | None) -> tuple[float, float]:
    if horizon_days is None:
        return t_test, np.inf
    h = 86400.0 * horizon_days
    return min(t_test, t_val + h), t_test + h


def assign_splits(df: pd.DataFrame, info: SplitInfo) -> pd.Series:
    t = df["purchased_at"].to_numpy()
    test2_end = info.test2_end if info.t_test2 is not None else -np.inf
    label = np.select(
        [t < info.t_val, t < info.val_end, t < info.t_test, t < info.test_end, t < test2_end],
        ["train", "val", "gap", "test", "test2"],
        default="after_test",
    )
    return pd.Series(label, index=df.index)


def build(inter: pd.DataFrame, val_q: float, test_q: float, k_pref: int, k_fb: int, min_users: int,
          horizon_days: float | None = None, second_test: bool = False) -> tuple[pd.DataFrame, SplitInfo]:
    t_val = float(inter["purchased_at"].quantile(val_q))
    t_test = float(inter["purchased_at"].quantile(test_q))
    val_end, test_end = window_ends(t_val, t_test, horizon_days)
    t_test2 = test2_end = None
    if second_test:
        if horizon_days is None:
            raise ValueError("a second test window needs a finite target horizon")
        t_test2, test2_end = test_end, test_end + 86400.0 * float(horizon_days)
    inter = inter.assign(split=assign_splits(inter, SplitInfo(t_val, t_test, 0, val_end, test_end, t_test2,
                                                              test2_end)))

    # k is chosen once, on the val-phase core (data before T_val), and reused for the test-phase core
    before_val = inter[inter["purchased_at"] < t_val]
    core_val = k_core(before_val, k_pref)
    k = k_pref
    if core_val["user"].nunique() < min_users:
        core_val, k = k_core(before_val, k_fb), k_fb
    cuts = {"val": t_val, "test": t_test}
    if t_test2 is not None:
        cuts["test2"] = t_test2
    cores = {"val": core_val}
    for phase, cut in cuts.items():
        if phase != "val":
            cores[phase] = k_core(inter[inter["purchased_at"] < cut], k)

    # Rows kept: the phase cores (fit data) plus every purchase of a cohort user from its phase cutoff on (targets,
    # including books outside the catalog: they stay as unreachable misses instead of being silently dropped).
    t = inter["purchased_at"]
    keep = np.zeros(len(inter), dtype=bool)
    for phase, cut in cuts.items():
        keep |= inter.index.isin(cores[phase].index) | ((t >= cut) & inter["user"].isin(set(cores[phase]["user"])))
    out = inter[keep].copy()
    for phase in cuts:
        out[f"core_{phase}"] = out.index.isin(cores[phase].index)
        out[f"cohort_{phase}"] = out["user"].isin(set(cores[phase]["user"]))
        out[f"in_catalog_{phase}"] = out["product_id"].isin(set(cores[phase]["product_id"]))
    out["basket"] = out.groupby("user")["purchased_at"].rank(method="dense").astype(int)
    return out.reset_index(drop=True), SplitInfo(t_val, t_test, k, val_end, test_end, t_test2, test2_end)


def phase_bounds(info: SplitInfo, phase: str) -> tuple[float, float]:
    if phase == "val":
        return info.t_val, info.val_end
    if phase == "test":
        return info.t_test, info.test_end
    if phase == "test2":
        if info.t_test2 is None or info.test2_end is None:
            raise ValueError("this dataset has no second test window (configs/data.yaml: second_test_window)")
        return info.t_test2, info.test2_end
    raise ValueError(phase)


def phase_data(df: pd.DataFrame, info: SplitInfo, phase: str) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Training interactions and per-user targets for one phase.

    phase="val":  fit on the k-core of purchases before T_val, targets of the val cohort in [T_val, val_end)
    phase="test": fit on the k-core of purchases before T_test, targets of the test cohort in [T_test, test_end)
    phase="test2": the same at T_test2, targets in [T_test2, test2_end)
    Cohort and catalog of a phase = users and items of that core (columns cohort_<phase>, in_catalog_<phase>)."""
    cut, end = phase_bounds(info, phase)
    fit = df[df[f"core_{phase}"]]
    return fit, targets_in_window(df[df[f"cohort_{phase}"]], cut, end)


FINGERPRINT_COLUMNS = ["user", "product_id", "purchased_at", "created_at", "review_id", "rating", "content", "suggestions"]


def phase_fingerprint(df: pd.DataFrame, info: SplitInfo, phase: str) -> str:
    """Hash of everything one phase's runs depend on: cutoff, window end, k, cohort, catalog, the fit rows (with the
    review fields features read) and the targets. Two dataset files with the same fingerprint for a phase give the
    same models and metrics on that phase, even if the files differ elsewhere (e.g. one also holds test2)."""
    cut, end = phase_bounds(info, phase)
    fit, targets = phase_data(df, info, phase)
    users, items = phase_users_items(df, phase)
    h = hashlib.sha256(json.dumps([phase, float(cut), float(end), int(info.k)]).encode())
    cols = [c for c in FINGERPRINT_COLUMNS if c in fit]
    rows = fit[cols].sort_values(["user", "product_id"]).reset_index(drop=True)
    h.update(pd.util.hash_pandas_object(rows.astype(str), index=False).to_numpy().tobytes())
    h.update("|".join(map(str, users)).encode() + b"#" + "|".join(map(str, items)).encode())
    for u in sorted(targets):
        h.update(f"{u}:{','.join(map(str, sorted(targets[u])))};".encode())
    return h.hexdigest()[:16]


def phase_users_items(df: pd.DataFrame, phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Sorted cohort users and catalog items of a phase."""
    if phase not in PHASES or f"cohort_{phase}" not in df:
        raise ValueError(f"unknown or unbuilt phase {phase!r}")
    users = np.array(sorted(df.loc[df[f"cohort_{phase}"], "user"].unique()))
    items = np.array(sorted(df.loc[df[f"in_catalog_{phase}"], "product_id"].unique()))
    return users, items


def history_before(df: pd.DataFrame, t: float) -> pd.DataFrame:
    """Interactions visible at cutoff t (purchase strictly before t)."""
    return df[df["purchased_at"] < t]


def targets_in_window(df: pd.DataFrame, t_from: float, t_to: float) -> dict[str, np.ndarray]:
    """Per-user target item sets in [t_from, t_to), excluding items already bought before t_from."""
    hist = history_before(df, t_from)
    seen = hist.groupby("user")["product_id"].agg(set).to_dict()
    win = df[(df["purchased_at"] >= t_from) & (df["purchased_at"] < t_to)]
    win = win[win["user"].isin(seen.keys())]
    out: dict[str, np.ndarray] = {}
    for u, items in win.groupby("user")["product_id"]:
        t = np.array(sorted(set(items) - seen[u]))
        if len(t):
            out[u] = t
    return out


def available_reviews(reviews: pd.DataFrame, t: float) -> pd.DataFrame:
    """Reviews usable as features at cutoff t: created strictly before t AND about a purchase before t."""
    return reviews[(reviews["created_at"] < t) & (reviews["purchased_at"] < t)]


def describe(df: pd.DataFrame, info: SplitInfo) -> dict:
    def date(x: float) -> str:
        return pd.Timestamp(x, unit="s").strftime("%Y-%m-%d")

    basket_sizes = df.groupby(["user", "basket"]).size()
    out: dict = {
        "k": info.k,
        "t_val": date(info.t_val),
        "val_end": date(info.val_end) if np.isfinite(info.val_end) else None,
        "t_test": date(info.t_test),
        "test_end": date(info.test_end) if np.isfinite(info.test_end) else None,
        "t_test2": date(info.t_test2) if info.t_test2 is not None else None,
        "test2_end": date(info.test2_end) if info.test2_end is not None else None,
        "rows_by_split": {k: int(v) for k, v in df["split"].value_counts().items()},
        "interactions": len(df),
        "pct_multi_item_baskets": round(100 * float((basket_sizes > 1).mean()), 2),
        "first_purchase": date(df["purchased_at"].min()),
        "last_purchase": date(df["purchased_at"].max()),
    }
    for phase in info.phases:
        fit, targets = phase_data(df, info, phase)
        users, items = phase_users_items(df, phase)
        catalog = set(items)
        n = sum(len(v) for v in targets.values())
        miss = sum(len(set(v) - catalog) for v in targets.values())
        out.update({
            f"{phase}_cohort_users": len(users),
            f"{phase}_catalog_items": len(items),
            f"{phase}_fit_interactions": len(fit),
            f"{phase}_density_pct": round(100 * len(fit) / max(len(users) * len(items), 1), 4),
            f"{phase}_users": len(targets),
            f"{phase}_targets": int(n),
            f"pct_{phase}_targets_outside_catalog": round(100 * miss / max(n, 1), 2),
            f"{phase}_users_with_reachable_target": int(sum(bool(set(v) & catalog) for v in targets.values())),
        })
    # backward-compatible names used by reports/audits
    out["users"], out["catalog_items"] = out["val_cohort_users"], out["val_catalog_items"]
    out["train_interactions"] = out["val_fit_interactions"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--interim", help="override interim_dir (e.g. a smoke-test copy)")
    ap.add_argument("--out", help="override processed_dir")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    interim, out = Path(a.interim or cfg["interim_dir"]), Path(a.out or cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    reviews = pd.read_parquet(interim / "reviews.parquet")
    inter = interactions_from_reviews(reviews)
    pairs = reviews.dropna(subset=["user", "purchased_at"]).groupby(["user", "product_id"]).size()
    repurchase_pct = round(100 * float((pairs > 1).mean()), 2)  # same user reviewing the same book twice
    df, info = build(inter, cfg["val_quantile"], cfg["test_quantile"], cfg["k_preferred"], cfg["k_fallback"],
                     cfg["min_users_for_k5"], cfg.get("target_horizon_days"), bool(cfg.get("second_test_window")))
    df.to_parquet(out / "interactions.parquet", index=False)
    products = pd.read_parquet(interim / "products.parquet")
    products[products["product_id"].isin(df["product_id"].unique())].to_parquet(out / "items.parquet", index=False)

    stats = {**describe(df, info), "pct_user_book_pairs_reviewed_more_than_once": repurchase_pct}
    def finite(x: float) -> float | None:
        return float(x) if np.isfinite(x) else None

    split = {"t_val": info.t_val, "val_end": finite(info.val_end), "t_test": info.t_test,
             "test_end": finite(info.test_end), "t_test2": info.t_test2, "test2_end": info.test2_end, "k": info.k,
             "config": cfg, "stats": stats}
    (out / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
