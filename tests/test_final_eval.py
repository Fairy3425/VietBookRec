"""Statistical evaluation tests (vbr.eval.final) on synthetic per-user results."""

import json

import numpy as np
import pandas as pd
import pytest

from vbr.eval.final import (
    analyze_manifest,
    cluster_bootstrap,
    contrast,
    holm_family,
    pool_windows,
    seed_decomposition,
    verdict,
)

SEEDS = (17, 42, 2026)
TEST1 = [f"u{i:03d}" for i in range(0, 300)]
TEST2 = [f"u{i:03d}" for i in range(200, 450)]


def write_runs(root, model, window, users, values_by_seed):
    for s, vals in values_by_seed.items():
        d = root / model / window / f"seed_{s}"
        d.mkdir(parents=True)
        pd.DataFrame({"user": users, "n_targets": 1, "NDCG@20": vals, "Recall@20": vals}).to_parquet(
            d / "per_user.parquet", index=False
        )
        (d / "metrics.json").write_text(
            json.dumps({"model": model, "phase": window, "seed": s, "status": "completed"}), encoding="utf-8"
        )


def test_pooling_makes_one_unit_per_user():
    a = pd.Series(1.0, index=TEST1)
    b = pd.Series(3.0, index=TEST2)
    p = pool_windows({"test": a, "test2": b})
    assert len(p) == 450 and not p.index.duplicated().any()
    assert p["u250"] == 2.0 and p["u000"] == 1.0 and p["u400"] == 3.0
    with pytest.raises(ValueError):
        cluster_bootstrap(pd.concat([a, b]))


def test_cluster_bootstrap_basic():
    d = pd.Series(np.r_[np.full(500, 0.01), np.full(500, 0.03)], index=[f"u{i}" for i in range(1000)])
    r = cluster_bootstrap(d, n_boot=2000)
    assert np.isclose(r["delta"], 0.02) and r["ci95_low"] > 0 and r["p_value"] < 0.01
    assert r["ci95_low"] <= r["ci90_low"] <= r["delta"] <= r["ci90_high"] <= r["ci95_high"]


@pytest.mark.parametrize(
    "r,seeds,expected",
    [
        (
            {"delta": 0.004, "ci95_low": 0.001, "ci95_high": 0.007, "ci90_low": 0.0015, "ci90_high": 0.0065},
            [0.003, 0.004, 0.005],
            "better",
        ),
        (
            {"delta": 0.004, "ci95_low": 0.001, "ci95_high": 0.007, "ci90_low": 0.0015, "ci90_high": 0.0065},
            [0.003, -0.001, 0.005],
            "inconclusive",
        ),
        (
            {"delta": 0.001, "ci95_low": 0.0002, "ci95_high": 0.0018, "ci90_low": 0.0003, "ci90_high": 0.0017},
            [0.001] * 3,
            "equivalent",
        ),
        (
            {"delta": -0.004, "ci95_low": -0.007, "ci95_high": -0.001, "ci90_low": -0.0065, "ci90_high": -0.0015},
            [-0.004] * 3,
            "worse",
        ),
        (
            {"delta": 0.0, "ci95_low": -0.004, "ci95_high": 0.004, "ci90_low": -0.0035, "ci90_high": 0.0035},
            [0.0] * 3,
            "inconclusive",
        ),
    ],
)
def test_verdicts(r, seeds, expected):
    assert verdict(r, seeds, 0.002) == expected


def test_holm_family_counts_missing_members():
    adj = holm_family({"a": 0.01, "b": 0.02, "c": None, "d": None, "e": float("nan")})
    assert np.isclose(adj["a"], 0.05) and np.isclose(adj["b"], 0.08) and adj["c"] == 1.0


def test_analyze_manifest_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    for window, users in (("test", TEST1), ("test2", TEST2)):
        base = rng.uniform(0, 0.2, len(users))
        for model, shift, seeds in (
            ("user-knn", 0.0, SEEDS[:1]),
            ("time-weighted-user-knn", 0.015, SEEDS[:1]),
            ("graph-time-backbone", 0.0, SEEDS),
            ("rlmrec-ui", 0.01, SEEDS),
            ("temporal-ensemble", 0.02, SEEDS),
            ("semantic-ensemble", 0.0205, SEEDS),
        ):
            write_runs(
                tmp_path,
                model,
                window,
                users,
                {s: np.clip(base + shift + rng.normal(0, 1e-4, len(users)), 0, 1) for s in seeds},
            )

    manifest = {
        "benchmark": "vietbookrec_test",
        "windows": ["test", "test2"],
        "delta_threshold": 0.002,
        "models": [
            {"model": "user-knn", "selected": "missing", "seeds": [17]},
            {"model": "time-weighted-user-knn", "selected": "missing", "seeds": [17]},
            {"model": "graph-time-backbone", "selected": "missing", "seeds": list(SEEDS)},
            {"model": "rlmrec-ui", "selected": "missing", "seeds": list(SEEDS)},
            {"model": "temporal-ensemble", "selected": "missing", "seeds": list(SEEDS)},
            {"model": "semantic-ensemble", "selected": "missing", "seeds": list(SEEDS)},
        ],
        "families": {
            "time": [{"a": "time-weighted-user-knn", "b": "user-knn"}],
            "semantic": [
                {"a": "rlmrec-ui", "b": "graph-time-backbone"},
                {"a": "semantic-ensemble", "b": "temporal-ensemble"},
            ],
            "exploratory": [],
        },
    }
    rep = analyze_manifest(tmp_path, manifest, n_boot=400)
    ndcg = rep["families"]["NDCG@20"]
    td = ndcg["time"]["time-weighted-user-knn - user-knn"]
    assert td["test"]["n_users"] == 300 and td["test2"]["n_users"] == 250
    assert td["pooled"]["n_users"] == 450
    assert td["pooled"]["verdict_holm"] == "better"
    assert ndcg["semantic"]["rlmrec-ui - graph-time-backbone"]["pooled"]["verdict_holm"] == "better"
    assert ndcg["semantic"]["semantic-ensemble - temporal-ensemble"]["pooled"]["tost_equivalent"] is True


def test_different_users_are_an_error(tmp_path):
    write_runs(tmp_path, "lightgcn", "test", TEST1, {17: np.zeros(300)})
    write_runs(tmp_path, "rlmrec-ui", "test", TEST1[:-1], {17: np.zeros(299)})
    with pytest.raises(ValueError):
        contrast(tmp_path, "rlmrec-ui", "lightgcn", ["test"], "NDCG@20", n_boot=10)


def test_seed_decomposition(tmp_path):
    users = ["a", "b"]
    targets = {"a": np.array([1]), "b": np.array([2])}
    for model, top in (("rlmrec-ui", [[1, 9], [8, 9]]), ("lightgcn", [[9, 1], [2, 9]])):
        for s in SEEDS:
            d = tmp_path / model / "test" / f"seed_{s}"
            d.mkdir(parents=True)
            pd.DataFrame({"user": users}).to_parquet(d / "per_user.parquet", index=False)
            np.save(d / "topk.npy", np.array(top))
    dec = seed_decomposition(tmp_path, "rlmrec-ui", "lightgcn", "test", targets)
    assert dec is not None and dec["lost"] < 0 and dec["retained_shift"] > 0 and dec["abs_error"] < 1e-12
