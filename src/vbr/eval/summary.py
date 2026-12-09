"""Summary table of selected validation trials across models in a campaign (runs/<campaign>/<model>/val_trials.csv).

Usage: python -m vbr.eval.summary --campaign val [--processed data/processed]
Writes runs/<campaign>/summary_val.csv and prints it. Validation metrics only.

Catalog diagnostics are recomputed from saved top-K predictions when the processed data matches the recorded hash:
ceiling_* = best reachable metric with out-of-catalog misses, pct_of_ceiling = NDCG@20 / ceiling, incat_* = metrics
on in-catalog targets only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from vbr.eval.metrics import reachable_ceiling, user_metrics
from vbr.tuning import edge_axes, open_edges

METRICS = ["NDCG@20", "Recall@20", "HitRate@20", "MRR@20", "NDCG@10", "Coverage@20", "Novelty@20"]


def edge_report(trials: pd.DataFrame, sel: pd.Series, limits: dict | None = None) -> tuple[str, bool, str]:
    """Axes at the edge of the values tried ("axis:low/high", '' if none), whether early stopping hit the cap, and the
    edges that are still open (could be extended within the config `limits`; '' = every edge is a hard bound)."""
    if "params_json" not in trials:
        return "n/a", False, "n/a"
    params = [json.loads(x) for x in trials["params_json"]]
    chosen = json.loads(sel["params_json"])
    tried: dict[str, list] = {}
    for p in params:
        for k, v in p.items():
            tried.setdefault(k, []).append(v)
    tried = {k: v for k, v in tried.items() if len({json.dumps(x, default=str) for x in v}) > 1}  # grid axes only
    edges = edge_axes(tried, chosen)
    at_cap = pd.notna(sel.get("best_epoch")) and "epochs" in chosen and int(sel["best_epoch"]) >= int(chosen["epochs"])
    still_open = open_edges(tried, chosen, limits)
    return (";".join(f"{k}:{v}" for k, v in edges.items()), bool(at_cap),
            ";".join(f"{k}:{edges[k]}" for k in still_open))


def catalog_diagnostics(trial_dir: Path, targets: dict[str, np.ndarray], catalog: np.ndarray, k: int = 20
                        ) -> dict[str, float]:
    users = pd.read_parquet(trial_dir / "per_user.parquet")["user"].tolist()
    top = np.load(trial_dir / "topk.npy")
    tg = [targets[u] for u in users]
    ceil = reachable_ceiling(tg, catalog, k)
    reach = ceil[f"ceiling_Recall@{k}"] > 0
    inc = user_metrics(top[reach], [t[np.isin(t, catalog)] for t, r in zip(tg, reach, strict=True) if r], (k,))
    ndcg = user_metrics(top, tg, (k,))[f"NDCG@{k}"].mean()
    out = {name: float(v.mean()) for name, v in ceil.items()}
    out[f"pct_of_ceiling_NDCG@{k}"] = float(ndcg / out[f"ceiling_NDCG@{k}"])
    out.update({f"incat_{m}@{k}": float(inc[f"{m}@{k}"].mean()) for m in ("NDCG", "Recall", "HitRate")})
    out["incat_users"] = int(reach.sum())
    return out


def val_reference(processed: Path) -> tuple[str, dict[str, np.ndarray], np.ndarray] | None:
    """(val phase fingerprint, val targets, val catalog) of the processed data, or None if it is absent."""
    if not (processed / "split.json").exists():
        return None
    from vbr.data.build import phase_data, phase_fingerprint, phase_users_items
    from vbr.run import load_dataset

    df, info, _, _ = load_dataset(processed)
    _, targets = phase_data(df, info, "val")
    return phase_fingerprint(df, info, "val"), targets, phase_users_items(df, "val")[1]


def summarize(campaign_dir: Path, processed: Path | None = None) -> pd.DataFrame:
    ref = val_reference(processed) if processed is not None else None
    rows = []
    for trials_path in sorted(campaign_dir.glob("*/val_trials.csv")):
        model_dir = trials_path.parent
        trials = pd.read_csv(trials_path)
        sel = trials[trials["is_selected"]].iloc[0]
        rec = json.loads((model_dir / "val" / f"trial_{int(sel['trial']):02d}" / "metrics.json").read_text(encoding="utf-8"))
        n_failed = sum(json.loads(p.read_text(encoding="utf-8")).get("status") == "failed"
                       for p in (model_dir / "val").glob("trial_*/metrics.json"))
        cfg_path = Path("configs/models") / f"{model_dir.name}.yaml"
        limits = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("limits") if cfg_path.exists() else None
        edges, at_cap, still_open = edge_report(trials, sel, limits)
        row = {"model": model_dir.name, **{m: rec.get(m) for m in METRICS}, "n_eval_users": rec.get("n_eval_users"),
               "trials": len(trials), "rounds": int(trials["round"].max()) if "round" in trials else 1,
               "selected_round": int(sel["round"]) if "round" in trials else 1, "selected_at_edge": edges,
               "open_edges": still_open,
               "best_epoch_at_cap": at_cap, "failed_trials": n_failed, "best_epoch": rec.get("best_epoch"),
               "fit_seconds_total": round(float(trials["fit_seconds"].sum()), 1),
               "peak_vram_mb": rec.get("peak_vram_mb"), "params": json.dumps(rec.get("params"), ensure_ascii=False)}
        if ref is not None and rec.get("phase_hash") == ref[0] and rec.get("status") == "completed":
            row.update(catalog_diagnostics(model_dir / "val" / f"trial_{int(sel['trial']):02d}", ref[1], ref[2]))
        elif ref is not None:
            print(f"  {model_dir.name}: val phase fingerprint differs from {processed}: no catalog diagnostics")
        seeds_path = model_dir / "val_seeds.csv"
        if seeds_path.exists():
            sd = pd.read_csv(seeds_path)["NDCG@20"]
            row.update({"seeds_NDCG@20_mean": sd.mean(), "seeds_NDCG@20_sd": sd.std(ddof=1) if len(sd) > 1 else 0.0,
                        "n_seeds": len(sd)})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--processed", default="data/processed", help="for the catalog diagnostics ('' to skip)")
    a = ap.parse_args()
    d = Path(a.runs) / a.campaign
    table = summarize(d, Path(a.processed) if a.processed else None)
    table.to_csv(d / "summary_val.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.drop(columns=["params"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
