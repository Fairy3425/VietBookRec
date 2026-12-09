"""Unified training and evaluation runner for all VietBookRec models.

Phases:
  val   : evaluate hyperparameter grid (<= max_trials configs) on validation phase,
          seed 17; select the best by val NDCG@20 -> runs/<campaign>/<model>/selected.json.
          --grid-round 2 : extend open grid edges or run stage-2 sweep.
          --val-seeds    : rerun selected config across all seeds on val.
  test, test2 : refit selected config on all interactions before T_test (or T_test2)
          for each seed and evaluate on that holdout window. Requires PROTOCOL.md
          to be locked (`Status: LOCKED`).

Usage:
  python -m vbr.run --model item-knn --phase val --campaign dev
  python -m vbr.run --model item-knn --phase val --campaign dev --grid-round 2
  python -m vbr.run --model item-knn --phase val --campaign dev --val-seeds
  python -m vbr.run --model item-knn --phase test --campaign holdout --selected runs/dev/item-knn/selected.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import platform
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

from vbr.data.build import PHASES, SplitInfo, phase_bounds, phase_data, phase_fingerprint, phase_users_items
from vbr.eval.metrics import aggregate, item_self_information, top_k_from_scores, user_metrics
from vbr.models import REGISTRY
from vbr.models.base import Context
from vbr.models.catalog import resolve_model_name
from vbr.models.knn import age_weights
from vbr.protocol import protocol_locked
from vbr.tuning import round2_grid

SEEDS = [17, 42, 2026]
MAX_TRIALS = 12
K = 20

# Static book attributes allowed as item metadata (excludes post-cutoff crawl-time aggregates).
ITEM_FEATURES = [
    "name",
    "authors",
    "translator",
    "publisher",
    "manufacturer",
    "n_pages",
    "publication_date",
    "book_cover",
    "leaf_category_id",
    "leaf_category",
    "category_path",
    "description",
    "short_description",
    "metadata_source",
]


def load_dataset(processed: Path) -> tuple[pd.DataFrame, SplitInfo, str, pd.DataFrame | None]:
    split = json.loads((processed / "split.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(processed / "interactions.parquet")
    h = hashlib.sha256((processed / "interactions.parquet").read_bytes())
    h.update((processed / "split.json").read_bytes())
    digest = h.hexdigest()[:16]

    def end(key: str) -> float:
        return np.inf if split.get(key) is None else float(split[key])

    info = SplitInfo(
        split["t_val"],
        split["t_test"],
        split["k"],
        end("val_end"),
        end("test_end"),
        split.get("t_test2"),
        split.get("test2_end"),
    )
    items_path = processed / "items.parquet"
    items_meta = pd.read_parquet(items_path) if items_path.exists() else None
    return df, info, digest, items_meta


def item_table(meta: pd.DataFrame | None, items: np.ndarray) -> pd.DataFrame:
    """Metadata rows aligned to catalog positions."""
    cols = [c for c in ITEM_FEATURES if meta is not None and c in meta]
    base = pd.DataFrame({"product_id": items})
    if not cols:
        return base.assign(metadata_source="none")
    out = base.merge(meta[["product_id", *cols]].drop_duplicates("product_id"), on="product_id", how="left")
    out["metadata_source"] = out.get("metadata_source", pd.Series(index=out.index, dtype=object)).fillna("none")
    return out


def environment() -> dict[str, Any]:
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def make_context(
    df: pd.DataFrame,
    info: SplitInfo,
    phase: str,
    items_meta: pd.DataFrame | None = None,
    weights: dict[str, Any] | None = None,
) -> tuple[Context, dict[str, np.ndarray]]:
    """Build phase Context and evaluation targets. Supports `weights: {kind: age}` for temporal decay."""
    fit_df, targets = phase_data(df, info, phase)
    users, items = phase_users_items(df, phase)
    u_idx = pd.Index(users).get_indexer(fit_df["user"])
    i_idx = pd.Index(items).get_indexer(fit_df["product_id"])
    R = sp.csr_matrix((np.ones(len(fit_df)), (u_idx, i_idx)), shape=(len(users), len(items)))
    R.data[:] = 1.0
    cutoff = phase_bounds(info, phase)[0]
    ctx = Context(R=R, users=users, items=items, fit_df=fit_df, cutoff=cutoff)
    ctx.extra["items"] = item_table(items_meta, items)
    ctx.extra["phase"] = phase
    ctx.extra["fit_index"] = (u_idx, i_idx)
    if weights:
        kind = str(weights.get("kind", "age"))
        if kind != "age":
            raise ValueError(f"unknown weights kind {kind!r}")
        ctx.extra["weights_kind"] = kind
    return ctx, targets


def with_edge_weights(ctx: Context, params: dict[str, Any], seed: int) -> Context:
    """Apply temporal age weights to `ctx.W` when configured; otherwise return `ctx` unchanged."""
    del seed
    kind = ctx.extra.get("weights_kind")
    if kind is None:
        return ctx
    if kind != "age":
        raise ValueError(f"unknown weights kind {kind!r}")
    w = age_weights(ctx.fit_df, ctx.cutoff, float(params["half_life_days"]))
    u_idx, i_idx = ctx.extra["fit_index"]
    W = sp.csr_matrix((w, (u_idx, i_idx)), shape=ctx.R.shape)
    return dataclasses.replace(ctx, W=W)


def _read_yaml(model: str) -> dict[str, Any]:
    return yaml.safe_load(Path(f"configs/models/{model}.yaml").read_text(encoding="utf-8"))


def _selected_params(runs: Path, model: str, campaign: str, selected_file: str, who: str) -> dict[str, Any]:
    path = runs / campaign / model / selected_file
    if not path.exists():
        raise SystemExit(f"[{who}] inherits {model} but {path} does not exist yet")
    return dict(json.loads(path.read_text(encoding="utf-8"))["params"])


def load_config(model: str, runs: Path = Path("runs")) -> dict[str, Any]:
    """Load `configs/models/<model>.yaml`, resolving `inherit: {model, campaign}` if declared."""
    cfg = _read_yaml(model)
    own_fixed = dict(cfg.get("fixed") or {})
    inh = cfg.get("inherit")
    if inh:
        base = _selected_params(
            runs,
            str(inh["model"]),
            str(inh["campaign"]),
            str(inh.get("selected_file", "selected.json")),
            model,
        )
        if "epochs_cap" in base:
            base["epochs"] = base.pop("epochs_cap")
        parent = _read_yaml(str(inh["model"]))
        if "weights" not in cfg and parent.get("weights"):
            cfg["weights"] = parent["weights"]
        cfg["fixed"] = {**base, **own_fixed}
    return cfg


def expand_grid(cfg: dict[str, Any], max_trials: int = MAX_TRIALS) -> list[dict[str, Any]]:
    if cfg.get("trials"):
        combos = [dict(c) for c in cfg["trials"]]
    else:
        grid = cfg.get("grid") or {}
        keys = list(grid)
        combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))] or [{}]
    if len(combos) > max_trials:
        pick = np.random.default_rng(0).choice(len(combos), size=max_trials, replace=False)
        combos = [combos[i] for i in sorted(pick)]
    return [{**(cfg.get("fixed") or {}), **c} for c in combos]


def evaluate(
    model: Any,
    ctx: Context,
    targets: dict[str, np.ndarray],
    block: int = 512,
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    """Full-catalog top-K for every evaluated user (seen items masked). Out-of-catalog targets count as misses."""
    eval_users = [u for u in ctx.users if u in targets]
    rows = pd.Index(ctx.users).get_indexer(eval_users)
    tops = []
    for s in range(0, len(rows), block):
        r = rows[s : s + block]
        scores = model.score(r)
        seen = ctx.R[r].toarray() > 0
        idx = top_k_from_scores(scores, seen, K)
        tops.append(np.where(idx >= 0, ctx.items[np.maximum(idx, 0)], -1))
    top = np.vstack(tops) if tops else np.empty((0, K), dtype=ctx.items.dtype)
    t = [targets[u] for u in eval_users]
    counts = np.asarray(ctx.R.sum(axis=0)).ravel()
    info_by_item = pd.Series(item_self_information(counts), index=ctx.items)
    raw_pos = pd.Index(ctx.items).get_indexer(top.ravel()).reshape(top.shape)
    pos = np.where(top >= 0, raw_pos, -1)
    per = user_metrics(top, t, k_list=(10, 20))
    if len(pos):
        info_arr = info_by_item.to_numpy()
        valid = pos >= 0
        val_sum = np.where(valid, info_arr[np.maximum(pos, 0)], 0.0).sum(axis=1)
        val_cnt = valid.sum(axis=1)
        per["Novelty@20"] = np.where(val_cnt > 0, val_sum / np.maximum(val_cnt, 1), 0.0)
    else:
        per["Novelty@20"] = np.array([])
    agg = aggregate(per, pos, len(ctx.items), k_list=(10, 20))
    per_df = pd.DataFrame({"user": eval_users, "n_targets": [len(x) for x in t], **per})
    return per_df, agg, top


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def run_case(
    code: str,
    params: dict[str, Any],
    seed: int,
    ctx: Context,
    targets: dict[str, np.ndarray],
    out: Path,
    meta: dict[str, Any],
) -> dict[str, float]:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        ctx = with_edge_weights(ctx, params, seed)
        if ctx.W is not None:
            meta = {**meta, "pct_edges_downweighted": round(100 * float((ctx.W.data < 1).mean()), 3)}
        model = REGISTRY[code](**params).fit(ctx, seed)
        t_fit = time.time() - t0
        per, agg, top = evaluate(model, ctx, targets)
    except Exception as e:
        record = {
            **meta,
            "model": code,
            "params": params,
            "seed": seed,
            "status": "failed",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }
        (out / "metrics.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        print(f"  FAILED {code} {params} seed={seed}: {record['error']}")
        return {
            **record,
            "NDCG@20": float("nan"),
            "Recall@20": float("nan"),
            "best_epoch": None,
            "fit_seconds": round(time.time() - t0, 2),
        }
    train_report = model.report() if hasattr(model, "report") else {}
    record = {
        **meta,
        "model": code,
        "params": params,
        "seed": seed,
        "fit_seconds": round(t_fit, 2),
        "eval_seconds": round(time.time() - t0 - t_fit, 2),
        "n_eval_users": len(per),
        **agg,
        "best_epoch": train_report.get("best_epoch"),
        "status": "completed",
    }
    if torch.cuda.is_available():
        record["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        torch.cuda.reset_peak_memory_stats()
    if hasattr(model, "net"):
        torch.save(model.net.state_dict(), out / "model.pt")
    if hasattr(model, "save_artifact") and out.parent.name in ("val_seeds", "test", "test2"):
        sb_name = "sandbox" if out.parent.name == "val_seeds" else f"sandbox_{out.parent.name}"
        model.save_artifact(out.parent.parent / sb_name, phase_hash=meta.get("phase_hash"))
    if train_report.get("history"):
        pd.DataFrame(train_report["history"]).to_csv(out / "train_history.csv", index=False)
    per.to_parquet(out / "per_user.parquet", index=False)
    np.save(out / "topk.npy", top)
    (out / "metrics.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def stage2_trials(cfg: dict[str, Any], selected: dict[str, Any], done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-2 configs: use explicit `stage2_sweep` if declared, else extend open grid edges via `round2_grid`."""
    sweep = cfg.get("stage2_sweep")
    if not sweep:
        return round2_grid(cfg.get("grid") or {}, cfg.get("fixed") or {}, selected, done, cfg.get("limits"))
    done_keys = {json.dumps(d, sort_keys=True, default=str) for d in done}
    out: list[dict[str, Any]] = []
    for k, vals in sweep.items():
        for v in vals:
            cand = {**selected, k: v}
            ck = json.dumps(cand, sort_keys=True, default=str)
            if ck not in done_keys:
                done_keys.add(ck)
                out.append(cand)
    return out


def seed_artifact_state(
    seed_dir: Path,
    model_code: str,
    phase: str,
    seed: int,
    phase_hash: str,
    params: dict[str, Any],
) -> str:
    """Return 'completed' (verified skip), 'conflict' (mismatched locked inputs -> abort), or 'missing'."""
    from vbr.models.neural import TorchRecommender

    mpath = seed_dir / "metrics.json"
    if not mpath.exists():
        return "missing"
    rec = json.loads(mpath.read_text(encoding="utf-8"))
    if rec.get("status") != "completed" or rec.get("failed"):
        return "missing"
    matches = (
        rec.get("model") == model_code
        and rec.get("phase") == phase
        and rec.get("seed") == seed
        and rec.get("phase_hash") == phase_hash
        and rec.get("params") == params
    )
    if not matches:
        return "conflict"
    has_files = (seed_dir / "per_user.parquet").exists() and (seed_dir / "topk.npy").exists()
    if issubclass(REGISTRY[model_code], TorchRecommender):
        has_files = has_files and (seed_dir / "model.pt").exists()
    return "completed" if has_files else "conflict"


def is_seed_completed(
    seed_dir: Path,
    model_code: str,
    seed: int,
    phase_hash: str,
    params: dict[str, Any],
    phase: str = "test",
) -> bool:
    return seed_artifact_state(seed_dir, model_code, phase, seed, phase_hash, params) == "completed"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="canonical model slug (e.g. time-weighted-user-knn, semantic-ensemble)",
    )
    ap.add_argument("--phase", choices=list(PHASES), default="val", help="test and test2 require locked PROTOCOL.md")
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--selected", help="holdout phase: path to selected.json from validation")
    ap.add_argument("--grid-round", type=int, choices=[1, 2], default=1, help="val: tuning round")
    ap.add_argument("--val-seeds", action="store_true", help="val: rerun selected config across all seeds")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="override seed list for test/test2")
    a = ap.parse_args(argv)
    try:
        a.model = resolve_model_name(a.model)
    except KeyError as exc:
        ap.error(f"invalid --model {a.model!r}; see vbr.models.catalog for valid slugs ({exc})")
    if a.phase != "val" and not protocol_locked():
        raise SystemExit(f"Refusing to evaluate on {a.phase}: PROTOCOL.md is not locked.")

    cfg = load_config(a.model)
    df, info, data_hash, items_meta = load_dataset(Path(a.processed))
    meta = {
        "campaign": a.campaign,
        "phase": a.phase,
        "data_hash": data_hash,
        "phase_hash": phase_fingerprint(df, info, "val" if a.phase == "val" else a.phase),
        "commit": git_commit(),
        "processed_dir": a.processed,
        "environment": environment(),
    }
    base = Path("runs") / a.campaign / a.model
    ctx, targets = make_context(df, info, a.phase, items_meta, cfg.get("weights"))
    ctx.extra["campaign"] = a.campaign
    ctx.extra["phase_hash"] = meta["phase_hash"]
    if a.phase == "val":
        ctx.extra["validate"] = lambda m: evaluate(m, ctx, targets)[1]["NDCG@20"]
    print(f"[{a.model}] phase={a.phase} users={len(ctx.users)} items={len(ctx.items)} eval_users={len(targets)}")

    if a.phase == "val" and a.val_seeds:
        sel = json.loads((base / "selected.json").read_text(encoding="utf-8"))
        params = dict(sel["params"])
        if "epochs_cap" in params:
            params["epochs"] = params.pop("epochs_cap")
        seeds = SEEDS if cfg.get("seeded", True) else SEEDS[:1]
        import shutil

        rows = []
        for s in seeds:
            dst = base / "val_seeds" / f"seed_{s}"
            reused = False
            if s == SEEDS[0] and "trial" in sel and cfg.get("seeded", True):
                src = base / "val" / f"trial_{int(sel['trial']):02d}"
                mpath = src / "metrics.json"
                from vbr.models.neural import TorchRecommender

                has_ckpt = (not issubclass(REGISTRY[a.model], TorchRecommender)) or (src / "model.pt").exists()
                if mpath.exists() and has_ckpt and (src / "per_user.parquet").exists() and (src / "topk.npy").exists():
                    rec0 = json.loads(mpath.read_text(encoding="utf-8"))
                    if (
                        rec0.get("status") == "completed"
                        and rec0.get("seed") == s
                        and rec0.get("phase_hash") == meta["phase_hash"]
                        and rec0.get("params") == params
                    ):
                        if dst.exists():
                            shutil.rmtree(dst)
                        shutil.copytree(src, dst)
                        rec = rec0
                        reused = True
            if not reused:
                rec = run_case(a.model, params, s, ctx, targets, dst, meta)
            rows.append(
                {
                    "seed": s,
                    "NDCG@20": rec["NDCG@20"],
                    "Recall@20": rec["Recall@20"],
                    "best_epoch": rec["best_epoch"],
                    "fit_seconds": rec["fit_seconds"],
                }
            )
            tag = " (reused trial)" if reused else ""
            print(f"  seed {s} NDCG@20={rec['NDCG@20']:.5f} Recall@20={rec['Recall@20']:.5f}{tag}")
        pd.DataFrame(rows).to_csv(base / "val_seeds.csv", index=False)
    elif a.phase == "val":
        trials_path = base / "val_trials.csv"
        if a.grid_round == 1:
            todo, prev = expand_grid(cfg), pd.DataFrame()
        else:
            if not trials_path.exists():
                raise SystemExit(f"[{a.model}] --grid-round 2 needs round 1 first ({trials_path})")
            prev = pd.read_csv(trials_path)
            if (prev["round"] >= 2).any():
                raise SystemExit(f"[{a.model}] round 2 already run (at most two rounds)")
            done = [json.loads(x) for x in prev["params_json"]]
            selected = done[int(prev.index[prev["is_selected"]][0])]
            todo = stage2_trials(cfg, selected, done)
            if not todo:
                print(f"[{a.model}] selection is not at an open grid edge: no round 2")
                return
            print(f"[{a.model}] round 2: {len(todo)} configs")
        rows = []
        for j, params in enumerate(todo):
            i = len(prev) + j
            rec = run_case(a.model, params, SEEDS[0], ctx, targets, base / "val" / f"trial_{i:02d}", meta)
            rows.append(
                {
                    "trial": i,
                    "round": a.grid_round,
                    **params,
                    "NDCG@20": rec["NDCG@20"],
                    "Recall@20": rec["Recall@20"],
                    "best_epoch": rec["best_epoch"],
                    "fit_seconds": rec["fit_seconds"],
                    "params_json": json.dumps(params, default=str),
                }
            )
            print(f"  trial {i:02d} {params} NDCG@20={rec['NDCG@20']:.5f} Recall@20={rec['Recall@20']:.5f}")
        trials = pd.concat(
            [prev.drop(columns=["is_selected"], errors="ignore"), pd.DataFrame(rows)],
            ignore_index=True,
        )
        if trials["NDCG@20"].isna().all():
            raise SystemExit(f"[{a.model}] every trial failed; see metrics.json in {base / 'val'}")
        best = int(trials["NDCG@20"].idxmax())
        trials["is_selected"] = trials.index == best
        trials.to_csv(trials_path, index=False)
        params = json.loads(trials.loc[best, "params_json"])
        if pd.notna(trials.loc[best, "best_epoch"]):
            params = {**params, "epochs_cap": params.get("epochs"), "epochs": int(trials.loc[best, "best_epoch"])}
        (base / "selected.json").write_text(
            json.dumps({"model": a.model, "params": params, "trial": best, **meta}, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"[{a.model}] selected trial {best}: {params}")
    else:
        if not protocol_locked():
            raise SystemExit("Refusing to evaluate on holdout: PROTOCOL.md is not locked.")
        if not a.selected:
            raise SystemExit("--selected is required for holdout phases")
        params = json.loads(Path(a.selected).read_text(encoding="utf-8"))["params"]
        seeds = list(a.seeds) if a.seeds is not None else (SEEDS if cfg.get("seeded", True) else SEEDS[:1])
        for s in seeds:
            dst = base / a.phase / f"seed_{s}"
            state = seed_artifact_state(dst, a.model, a.phase, s, meta["phase_hash"], params)
            if state == "completed":
                rec = json.loads((dst / "metrics.json").read_text(encoding="utf-8"))
                print(f"  seed {s} NDCG@20={rec['NDCG@20']:.5f} Recall@20={rec['Recall@20']:.5f} (completed, skipped)")
                continue
            if state == "conflict":
                raise SystemExit(
                    f"[{a.model}] {a.phase} seed {s}: existing completed artifact conflicts with locked selection ({dst})"
                )
            rec = run_case(a.model, params, s, ctx, targets, dst, meta)
            if rec.get("status") != "completed":
                raise SystemExit(f"[{a.model}] {a.phase} seed {s} FAILED: {rec.get('error')}")
            print(f"  seed {s} NDCG@20={rec['NDCG@20']:.5f} Recall@20={rec['Recall@20']:.5f}")


if __name__ == "__main__":
    main()
