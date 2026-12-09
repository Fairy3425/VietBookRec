"""Confirmatory statistical evaluation over pooled holdout windows (`test` + `test2`).

Procedure for each model contrast A - B on NDCG@20 and Recall@20:
  1. Average per-user metrics across seeds within each window.
  2. Pool across windows per unique user (user-clustered resampling unit).
  3. Compute 10,000-resample user-clustered bootstrap (seed 2026) for 95% CI (superiority),
     90% CI (TOST equivalence), and two-sided bootstrap p-value.
  4. Apply Holm-Bonferroni correction within each confirmatory hypothesis family
     (`time` and `semantic`) with practical threshold delta = 0.002.

Usage:
  python -m vbr.eval.final --manifest configs/benchmark_manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vbr.eval.metrics import decompose_ndcg, holm

DELTA, BOOT_SEED, N_BOOT = 0.002, 2026, 10_000
METRICS = ("NDCG@20", "Recall@20")


def read_seeds(
    campaign_dir: Path,
    model: str,
    window: str,
    metric: str,
    expected_seeds: list[int] | None = None,
    expected_phase_hash: str | None = None,
    require_metrics_json: bool = False,
    expected_params: dict | None = None,
) -> dict[int, pd.Series]:
    base = campaign_dir / model / window
    runs = sorted(base.glob("seed_*/per_user.parquet"))
    if not runs:
        raise FileNotFoundError(f"no per-user results in {base}")
    out = {}
    for p in runs:
        dir_seed = int(p.parent.name.removeprefix("seed_"))
        mpath = p.parent / "metrics.json"
        if require_metrics_json and not mpath.exists():
            raise FileNotFoundError(f"missing metrics.json in {p.parent}")
        if mpath.exists():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            if require_metrics_json:
                if meta.get("status") != "completed" or meta.get("failed"):
                    raise ValueError(f"{p.parent} not completed in metrics.json (status={meta.get('status')!r})")
                if meta.get("seed") != dir_seed:
                    raise ValueError(f"{p.parent} seed mismatch: dir={dir_seed}, metrics.json={meta.get('seed')!r}")
                if meta.get("model") != model:
                    raise ValueError(f"{p.parent} model mismatch: expected {model!r}, got {meta.get('model')!r}")
                if meta.get("phase") != window:
                    raise ValueError(f"{p.parent} phase mismatch: expected {window!r}, got {meta.get('phase')!r}")
                if expected_params is not None and meta.get("params") != expected_params:
                    raise ValueError(f"{p.parent} params mismatch locked selection")
            elif meta.get("failed") or (meta.get("status") not in (None, "completed")):
                raise ValueError(f"{p.parent} not completed in metrics.json (status={meta.get('status')!r})")
            if expected_phase_hash is not None and meta.get("phase_hash") != expected_phase_hash:
                raise ValueError(
                    f"{p.parent} phase_hash mismatch: expected {expected_phase_hash}, got {meta.get('phase_hash')}"
                )
        s = pd.read_parquet(p).set_index("user")[metric]
        if s.index.duplicated().any():
            raise ValueError(f"duplicate users in {p}")
        out[dir_seed] = s
    if expected_seeds is not None:
        exp_set = set(expected_seeds)
        got_set = set(out)
        missing = sorted(exp_set - got_set)
        extra = sorted(got_set - exp_set)
        if missing or extra:
            raise ValueError(f"{model}/{window}: seed mismatch (missing={missing}, extra={extra})")
    users = {frozenset(s.index) for s in out.values()}
    if len(users) != 1:
        raise ValueError(f"{model}/{window}: seeds were evaluated on different users")
    return out


def seed_mean(seeds: dict[int, pd.Series]) -> pd.Series:
    return pd.concat(seeds.values(), axis=1).mean(axis=1)


def pool_windows(per_window: dict[str, pd.Series]) -> pd.Series:
    """Per-user mean over the windows in which the user is evaluated (one row per unique user)."""
    return pd.concat(per_window.values()).groupby(level=0).mean()


def cluster_bootstrap(d: pd.Series, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    """User-clustered percentile bootstrap returning delta, 95%/90% CIs, and two-sided sign-test p-value."""
    if d.index.duplicated().any():
        raise ValueError("cluster bootstrap needs one row per user: pool the windows first")
    x = d.to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        e = min(n_boot, s + 1000)
        boots[s:e] = x[rng.integers(0, len(x), size=(e - s, len(x)))].mean(axis=1)
    p = min(1.0, 2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    q = np.percentile(boots, [2.5, 97.5, 5.0, 95.0])
    return {
        "delta": float(x.mean()),
        "ci95_low": float(q[0]),
        "ci95_high": float(q[1]),
        "ci90_low": float(q[2]),
        "ci90_high": float(q[3]),
        "p_value": float(p),
        "n_users": int(len(x)),
    }


def verdict(
    r: dict[str, float],
    seed_deltas: list[float],
    threshold: float = DELTA,
    p_holm: float | None = None,
    alpha: float = 0.05,
) -> str:
    stable_pos = len(seed_deltas) > 0 and all(x > 0 for x in seed_deltas)
    stable_neg = len(seed_deltas) > 0 and all(x < 0 for x in seed_deltas)
    sig = (p_holm < alpha) if p_holm is not None else True
    if sig and r["ci95_low"] > 0 and r["delta"] >= threshold and stable_pos:
        return "better"
    if sig and r["ci95_high"] < 0 and r["delta"] <= -threshold and stable_neg:
        return "worse"
    if -threshold < r["ci90_low"] and r["ci90_high"] < threshold:
        return "equivalent"
    return "inconclusive"


def holm_family(p_values: dict[str, float | None]) -> dict[str, float]:
    """Holm correction over a fixed family; missing members enter with p = 1."""
    names = list(p_values)
    adj = holm([1.0 if p_values[n] is None or np.isnan(p_values[n]) else float(p_values[n]) for n in names])
    return dict(zip(names, adj, strict=True))


def model_results(
    campaign_dir: Path,
    model: str,
    windows: list[str],
    metric: str,
    expected_seeds: list[int] | None = None,
    expected_phase_hashes: dict[str, str] | None = None,
    require_metrics_json: bool = False,
    expected_params: dict | None = None,
) -> tuple[dict[str, pd.Series], dict[int, dict[str, pd.Series]]]:
    """Return seed-averaged series per window and per-seed series per window."""
    per_window, per_seed = {}, {}
    for w in windows:
        ph = expected_phase_hashes.get(w) if expected_phase_hashes else None
        seeds = read_seeds(
            campaign_dir,
            model,
            w,
            metric,
            expected_seeds=expected_seeds,
            expected_phase_hash=ph,
            require_metrics_json=require_metrics_json,
            expected_params=expected_params,
        )
        per_window[w] = seed_mean(seeds)
        for s, v in seeds.items():
            per_seed.setdefault(s, {})[w] = v
    return per_window, per_seed


def contrast(
    campaign_dir: Path,
    a: str,
    b: str,
    windows: list[str],
    metric: str,
    n_boot: int = N_BOOT,
    expected_seeds: list[int] | None = None,
    seeds_by_model: dict[str, list[int]] | None = None,
    expected_phase_hashes: dict[str, str] | None = None,
    require_metrics_json: bool = False,
    params_by_model: dict[str, dict] | None = None,
) -> dict | None:
    sa_exp = seeds_by_model.get(a, expected_seeds) if seeds_by_model else expected_seeds
    sb_exp = seeds_by_model.get(b, expected_seeds) if seeds_by_model else expected_seeds
    pa_exp = params_by_model.get(a) if params_by_model else None
    pb_exp = params_by_model.get(b) if params_by_model else None
    try:
        wa, sa = model_results(
            campaign_dir,
            a,
            windows,
            metric,
            expected_seeds=sa_exp,
            expected_phase_hashes=expected_phase_hashes,
            require_metrics_json=require_metrics_json,
            expected_params=pa_exp,
        )
        wb, sb = model_results(
            campaign_dir,
            b,
            windows,
            metric,
            expected_seeds=sb_exp,
            expected_phase_hashes=expected_phase_hashes,
            require_metrics_json=require_metrics_json,
            expected_params=pb_exp,
        )
    except FileNotFoundError:
        return None
    for w in windows:
        if set(wa[w].index) != set(wb[w].index):
            raise ValueError(f"{a} and {b} were evaluated on different users in {w}")
    out: dict = {"a": a, "b": b, "metric": metric}
    for w in windows:
        out[w] = cluster_bootstrap(wa[w] - wb[w].reindex(wa[w].index), n_boot)
    d = pool_windows({w: wa[w] - wb[w].reindex(wa[w].index) for w in windows})
    pooled = cluster_bootstrap(d, n_boot)
    seeds_b = sb if len(sb) > 1 else {s: next(iter(sb.values())) for s in sa}
    seeds_a = sa if len(sa) > 1 else {s: next(iter(sa.values())) for s in seeds_b}
    common = sorted(set(seeds_a) & set(seeds_b))
    seed_deltas = [
        float(pool_windows({w: seeds_a[s][w] - seeds_b[s][w].reindex(seeds_a[s][w].index) for w in windows}).mean())
        for s in common
    ]
    out["pooled"] = {**pooled, "seed_deltas": seed_deltas, "verdict": verdict(pooled, seed_deltas)}
    out["per_user_delta"] = d
    return out


def seed_decomposition(
    campaign_dir: Path,
    a: str,
    b: str,
    window: str,
    targets: dict[str, np.ndarray],
) -> dict[str, float] | None:
    """Decompose delta NDCG@20 of A - B into gained, lost, and retained targets averaged across shared seeds."""

    def runs(model: str) -> dict[int, Path]:
        return {int(p.name.removeprefix("seed_")): p for p in sorted((campaign_dir / model / window).glob("seed_*"))}

    ra, rb = runs(a), runs(b)
    if not ra or not rb:
        return None
    if len(rb) == 1:
        rb = {s: next(iter(rb.values())) for s in ra}
    parts = []
    for s in sorted(set(ra) & set(rb)):
        ua = pd.read_parquet(ra[s] / "per_user.parquet")["user"].tolist()
        ub = pd.read_parquet(rb[s] / "per_user.parquet")["user"].tolist()
        if ua != ub:
            raise ValueError(f"{a}/{b} seed {s}: different user order")
        parts.append(decompose_ndcg(np.load(ra[s] / "topk.npy"), np.load(rb[s] / "topk.npy"), [targets[u] for u in ua]))
    return {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}


def _jsonable(x: object) -> object:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "per_user_delta"}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, float | np.floating):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def analyze_manifest(
    campaign_dir: Path,
    manifest: dict,
    expected_phase_hashes: dict[str, str] | None = None,
    n_boot: int = N_BOOT,
    params_by_model: dict[str, dict] | None = None,
) -> dict:
    """Run manifest-driven confirmatory analysis with strict per-model seed, parameter, and phase-hash checks."""
    windows = list(manifest["windows"])
    threshold = float(manifest.get("delta_threshold", DELTA))
    seeds_by_model = {m["model"]: [int(s) for s in m["seeds"]] for m in manifest["models"]}
    if params_by_model is None:
        params_by_model = {}
        for m in manifest["models"]:
            sel = Path(m["selected"])
            if sel.exists():
                params_by_model[m["model"]] = dict(json.loads(sel.read_text(encoding="utf-8"))["params"])
    report: dict = {
        "benchmark": manifest.get("benchmark", "vietbookrec_holdout"),
        "windows": windows,
        "delta_threshold": threshold,
        "families": {},
    }

    for metric in METRICS:
        fam_out: dict = {}
        for fam_name in ("time", "semantic"):
            items = manifest["families"].get(fam_name, [])
            raw: list[tuple[str, dict, dict]] = []
            for pair in items:
                a, b = pair["a"], pair["b"]
                key = f"{a} - {b}"
                res = contrast(
                    campaign_dir,
                    a,
                    b,
                    windows,
                    metric,
                    n_boot=n_boot,
                    seeds_by_model=seeds_by_model,
                    expected_phase_hashes=expected_phase_hashes,
                    require_metrics_json=True,
                    params_by_model=params_by_model,
                )
                if res is None:
                    raise FileNotFoundError(f"confirmatory contrast {key!r} missing required outputs in {campaign_dir}")
                raw.append((key, pair, res))
            p_holm = holm_family({k: r["pooled"]["p_value"] for k, _, r in raw})
            fam_out[fam_name] = {}
            for key, pair, r in raw:
                pooled = {
                    **r["pooled"],
                    "verdict_holm": verdict(
                        r["pooled"],
                        r["pooled"]["seed_deltas"],
                        threshold=threshold,
                        p_holm=p_holm[key],
                    ),
                    "stat_sig_holm": bool(p_holm[key] < 0.05),
                    "meets_practical_delta": bool(abs(r["pooled"]["delta"]) >= threshold),
                    "tost_equivalent": bool(
                        -threshold < r["pooled"]["ci90_low"] and r["pooled"]["ci90_high"] < threshold
                    ),
                }
                fam_out[fam_name][key] = {
                    "a": pair["a"],
                    "b": pair["b"],
                    **{w: r[w] for w in windows},
                    "pooled": pooled,
                    "p_holm": p_holm[key],
                }
        fam_out["exploratory"] = {}
        for pair in manifest["families"].get("exploratory", []):
            a, b = pair["a"], pair["b"]
            key = f"{a} - {b}"
            r = contrast(
                campaign_dir,
                a,
                b,
                windows,
                metric,
                n_boot=n_boot,
                seeds_by_model=seeds_by_model,
                expected_phase_hashes=expected_phase_hashes,
                require_metrics_json=True,
                params_by_model=params_by_model,
            )
            fam_out["exploratory"][key] = (
                None
                if r is None
                else {
                    "a": a,
                    "b": b,
                    **{w: r[w] for w in windows},
                    "pooled": r["pooled"],
                }
            )
        report["families"][metric] = fam_out
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="configs/benchmark_manifest.json", help="benchmark manifest JSON")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args(argv)

    from vbr.data.build import phase_fingerprint
    from vbr.eval.run_benchmark import verify_manifest_checksums
    from vbr.run import load_dataset, protocol_locked

    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if any(w not in ("val", "val_seeds") for w in manifest["windows"]) and not protocol_locked():
        raise SystemExit("Refusing to evaluate holdout manifest: PROTOCOL.md is not locked.")
    params_by_model = verify_manifest_checksums(manifest)
    d = Path(a.runs) / manifest.get("campaign", "holdout")
    df, info, _, _ = load_dataset(Path(a.processed))
    hashes = {w: phase_fingerprint(df, info, w) for w in manifest["windows"]}
    report = analyze_manifest(d, manifest, expected_phase_hashes=hashes, params_by_model=params_by_model)
    name = "final_" + "_".join(manifest["windows"]) + ".json"
    (d / name).write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(_jsonable(report["families"]["NDCG@20"]), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
