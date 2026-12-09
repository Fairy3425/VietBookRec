"""Dry-run tests for holdout locks, manifest checksums, artifact resume, and demo guards."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from vbr import run as vbr_run
from vbr.eval import final as vbr_final
from vbr.eval import run_benchmark
from vbr.eval.final import analyze_manifest, read_seeds
from vbr.models.base import Context
from vbr.models.ensemble import clear_component_cache, load_component


def test_draft_protocol_refuses_runner_and_evaluator_before_reading_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner, evaluator, and manifest runner must abort on draft PROTOCOL.md before loading data."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "PROTOCOL.md").write_text("# PROTOCOL\n\n> **Status: DRAFT**\n", encoding="utf-8")
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"campaign": "holdout_dry", "windows": ["test", "test2"], "models": [], "families": {}}),
        encoding="utf-8",
    )

    called = {"load_dataset": False}

    def _boom(*_args, **_kwargs):
        called["load_dataset"] = True
        raise AssertionError("load_dataset must not be called while PROTOCOL.md is draft")

    monkeypatch.setattr(vbr_run, "load_dataset", _boom)
    with pytest.raises(SystemExit, match="PROTOCOL.md is not locked"):
        vbr_run.main(["--model", "user-knn", "--phase", "test", "--campaign", "holdout_dry"])
    with pytest.raises(SystemExit, match="PROTOCOL.md is not locked"):
        vbr_final.main(["--manifest", str(manifest)])
    with pytest.raises(SystemExit, match="not locked"):
        run_benchmark.main(["--manifest", str(manifest)])
    assert called["load_dataset"] is False


def test_per_seed_resume_skips_completed_and_aborts_on_conflict(tmp_path: Path) -> None:
    """seed_artifact_state skips verified completed seeds, retries missing/failed, and flags conflicts."""
    params = {"k": 100, "idf": True}
    ph = "abc123phase"
    s17 = tmp_path / "seed_17"
    s17.mkdir()
    pd.DataFrame({"user": ["u1"], "NDCG@20": [0.1]}).to_parquet(s17 / "per_user.parquet")
    np.save(s17 / "topk.npy", np.array([[0, 1]]))
    (s17 / "metrics.json").write_text(
        json.dumps(
            {
                "model": "user-knn",
                "phase": "test",
                "status": "completed",
                "seed": 17,
                "phase_hash": ph,
                "params": params,
                "NDCG@20": 0.1,
            }
        ),
        encoding="utf-8",
    )

    assert vbr_run.seed_artifact_state(s17, "user-knn", "test", 17, ph, params) == "completed"
    assert vbr_run.seed_artifact_state(s17, "user-knn", "test", 17, ph, {"k": 200, "idf": True}) == "conflict"
    assert vbr_run.seed_artifact_state(s17, "user-knn", "test", 17, "wrong_hash", params) == "conflict"
    assert vbr_run.seed_artifact_state(tmp_path / "seed_42", "user-knn", "test", 42, ph, params) == "missing"

    (s17 / "metrics.json").write_text(
        json.dumps(
            {
                "model": "user-knn",
                "phase": "test",
                "status": "failed",
                "seed": 17,
                "phase_hash": ph,
                "params": params,
            }
        ),
        encoding="utf-8",
    )
    assert vbr_run.seed_artifact_state(s17, "user-knn", "test", 17, ph, params) == "missing"


def test_fusion_loader_rejects_wrong_phase_checkpoint(tmp_path: Path) -> None:
    """load_component() must reject a saved neural checkpoint whose phase_hash does not match."""
    clear_component_cache()
    runs = tmp_path / "runs"
    sel_dir = runs / "val" / "lightgcn"
    sel_dir.mkdir(parents=True)
    params = {
        "layers": 1,
        "dim": 8,
        "batch_size": 8,
        "epochs": 1,
        "eval_every": 1,
        "min_epochs": 1,
        "patience_epochs": 1,
        "device": "cpu",
        "lr": 0.01,
        "reg": 0.0,
    }
    (sel_dir / "selected.json").write_text(json.dumps({"params": params}), encoding="utf-8")

    ckpt_dir = runs / "holdout_dry" / "lightgcn" / "test" / "seed_17"
    ckpt_dir.mkdir(parents=True)
    torch.save({}, ckpt_dir / "model.pt")
    (ckpt_dir / "metrics.json").write_text(
        json.dumps({"status": "completed", "seed": 17, "phase_hash": "hash_of_val_wrong", "params": params}),
        encoding="utf-8",
    )

    R = sp.csr_matrix(np.array([[1, 0], [0, 1]], dtype=np.float32))
    ctx = Context(
        R=R,
        users=np.array(["u0", "u1"]),
        items=np.array([10, 20]),
        fit_df=pd.DataFrame([{"user": "u0", "product_id": 10, "purchased_at": 1.0}]),
        cutoff=10.0,
        extra={"phase": "test", "campaign": "holdout_dry", "phase_hash": "hash_of_test_real"},
    )
    with pytest.raises(ValueError, match="phase_hash mismatch"):
        load_component(ctx, "lightgcn", "val", seed=17, runs=runs)


def test_manifest_evaluator_rejects_missing_status_and_mismatched_seed_meta(tmp_path: Path) -> None:
    """Manifest evaluator must validate status, seed, model, phase, and phase_hash fields."""
    manifest = {
        "benchmark": "vietbookrec_dry",
        "campaign": "holdout_dry",
        "windows": ["test", "test2"],
        "delta_threshold": 0.002,
        "models": [
            {"model": "user-knn", "selected": "x", "seeds": [17]},
            {"model": "time-weighted-user-knn", "selected": "x", "seeds": [17]},
            {"model": "graph-time-backbone", "selected": "x", "seeds": [17, 42]},
            {"model": "rlmrec-ui", "selected": "x", "seeds": [17, 42]},
        ],
        "families": {
            "time": [{"a": "time-weighted-user-knn", "b": "user-knn"}],
            "semantic": [{"a": "rlmrec-ui", "b": "graph-time-backbone"}],
            "exploratory": [],
        },
    }
    hashes = {"test": "ph_test", "test2": "ph_test2"}
    users = [f"u{i}" for i in range(20)]

    def _write(
        model: str,
        win: str,
        dir_seed: int,
        val: float,
        *,
        meta_seed: int | None = None,
        ph: str | None = None,
        status: str | None = "completed",
    ) -> None:
        d = tmp_path / model / win / f"seed_{dir_seed}"
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"user": users, "NDCG@20": np.full(len(users), val), "Recall@20": np.full(len(users), val)}
        ).to_parquet(d / "per_user.parquet")
        meta = {
            "model": model,
            "phase": win,
            "seed": dir_seed if meta_seed is None else meta_seed,
            "phase_hash": ph or hashes[win],
        }
        if status is not None:
            meta["status"] = status
        (d / "metrics.json").write_text(json.dumps(meta), encoding="utf-8")

    for w in ("test", "test2"):
        _write("user-knn", w, 17, 0.05)
        _write("time-weighted-user-knn", w, 17, 0.07)
        for s in (17, 42):
            _write("graph-time-backbone", w, s, 0.06)
            _write("rlmrec-ui", w, s, 0.065)

    rep = analyze_manifest(tmp_path, manifest, expected_phase_hashes=hashes, n_boot=100)
    assert rep["families"]["NDCG@20"]["time"]["time-weighted-user-knn - user-knn"]["pooled"]["verdict_holm"] == "better"
    assert (
        rep["families"]["NDCG@20"]["semantic"]["rlmrec-ui - graph-time-backbone"]["pooled"]["verdict_holm"] == "better"
    )

    _write("user-knn", "test", 17, 0.05, status=None)
    with pytest.raises(ValueError, match="not completed"):
        read_seeds(
            tmp_path, "user-knn", "test", "NDCG@20", expected_seeds=[17], expected_phase_hash="ph_test",
            require_metrics_json=True,
        )
    _write("user-knn", "test", 17, 0.05, status="completed")

    _write("user-knn", "test", 17, 0.05, meta_seed=42)
    with pytest.raises(ValueError, match="seed mismatch"):
        read_seeds(
            tmp_path, "user-knn", "test", "NDCG@20", expected_seeds=[17], expected_phase_hash="ph_test",
            require_metrics_json=True,
        )
    _write("user-knn", "test", 17, 0.05, meta_seed=17)

    _write("user-knn", "test", 42, 0.05)
    with pytest.raises(ValueError, match="extra="):
        read_seeds(
            tmp_path, "user-knn", "test", "NDCG@20", expected_seeds=[17], expected_phase_hash="ph_test",
            require_metrics_json=True,
        )
    shutil.rmtree(tmp_path / "user-knn" / "test" / "seed_42")

    _write("graph-time-backbone", "test2", 42, 0.06, ph="corrupted_hash")
    with pytest.raises(ValueError, match="phase_hash mismatch"):
        analyze_manifest(tmp_path, manifest, expected_phase_hashes=hashes, n_boot=50)


def test_benchmark_runner_checksum_verification(tmp_path: Path) -> None:
    """verify_manifest_checksums requires non-empty SHA-256 matching selected.json."""
    sel = tmp_path / "sel_user_knn.json"
    sel.write_text(json.dumps({"params": {"k": 100}}), encoding="utf-8")
    sha = hashlib.sha256(sel.read_bytes()).hexdigest()[:16]
    manifest = {
        "campaign": "holdout_dry",
        "windows": ["test"],
        "models": [{"model": "user-knn", "selected": str(sel), "selected_sha256": sha, "seeds": [17, 42]}],
        "families": {"time": [], "semantic": [], "exploratory": []},
    }
    run_benchmark.verify_manifest_checksums(manifest)
    manifest_no_sha = {**manifest, "models": [{"model": "user-knn", "selected": str(sel), "seeds": [17]}]}
    with pytest.raises(SystemExit, match="missing required selected_sha256"):
        run_benchmark.verify_manifest_checksums(manifest_no_sha)
    sel.write_text(json.dumps({"params": {"k": 999}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        run_benchmark.verify_manifest_checksums(manifest)


def test_analyze_manifest_rejects_wrong_params_and_missing_model_or_phase(tmp_path: Path) -> None:
    """analyze_manifest() rejects artifacts whose params disagree with locked selection or lack model/phase."""
    sel_a = tmp_path / "sel_a.json"
    sel_b = tmp_path / "sel_b.json"
    sel_a.write_text(json.dumps({"params": {"k": 123}}), encoding="utf-8")
    sel_b.write_text(json.dumps({"params": {"k": 100}}), encoding="utf-8")
    manifest = {
        "campaign": "holdout_dry",
        "windows": ["test"],
        "models": [
            {"model": "time-weighted-user-knn", "selected": str(sel_a), "seeds": [17]},
            {"model": "user-knn", "selected": str(sel_b), "seeds": [17]},
        ],
        "families": {"time": [{"a": "time-weighted-user-knn", "b": "user-knn"}], "semantic": [], "exploratory": []},
    }
    users = [f"u{i}" for i in range(10)]
    for m, p in (("time-weighted-user-knn", {"k": 123}), ("user-knn", {"k": 100})):
        d = tmp_path / m / "test" / "seed_17"
        d.mkdir(parents=True)
        pd.DataFrame({"user": users, "NDCG@20": np.full(10, 0.1), "Recall@20": np.full(10, 0.1)}).to_parquet(
            d / "per_user.parquet"
        )
        (d / "metrics.json").write_text(
            json.dumps({"model": m, "phase": "test", "status": "completed", "seed": 17, "phase_hash": "ph", "params": p}),
            encoding="utf-8",
        )

    (tmp_path / "time-weighted-user-knn" / "test" / "seed_17" / "metrics.json").write_text(
        json.dumps(
            {
                "model": "time-weighted-user-knn",
                "phase": "test",
                "status": "completed",
                "seed": 17,
                "phase_hash": "ph",
                "params": {"k": 999},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="params mismatch"):
        analyze_manifest(tmp_path, manifest, expected_phase_hashes={"test": "ph"}, n_boot=50)

    (tmp_path / "time-weighted-user-knn" / "test" / "seed_17" / "metrics.json").write_text(
        json.dumps({"status": "completed", "seed": 17, "phase_hash": "ph", "params": {"k": 123}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model mismatch"):
        analyze_manifest(tmp_path, manifest, expected_phase_hashes={"test": "ph"}, n_boot=50)


def test_demo_holdout_guard_blocks_when_draft_even_with_artifacts(tmp_path: Path) -> None:
    """Demo Sidebar, Sandbox, and Benchmark share one protocol lock before reading holdout files."""
    from app_demo.holdout_guard import (
        available_ease_snapshots,
        available_phases,
        holdout_released,
        read_final_tables_if_released,
    )

    runs = tmp_path / "runs"
    holdout_dir = runs / "holdout"
    holdout_dir.mkdir(parents=True)
    (holdout_dir / "final_test_test2.json").write_text("{NOT_READ_IN_DRAFT", encoding="utf-8")
    (holdout_dir / "summary_test_test2.csv").write_text("slug,test_NDCG@20_mean\nuser-knn,0.1\n", encoding="utf-8")

    for snap in (
        holdout_dir / "semantic-ease" / "sandbox_test",
        holdout_dir / "semantic-ease" / "sandbox_test2",
        runs / "val" / "semantic-ease" / "sandbox",
    ):
        snap.mkdir(parents=True)
        np.save(snap / "ease_B.npy", np.zeros((2, 2), dtype=np.float32))
        (snap / "ease_meta.json").write_text(json.dumps({"items": [1, 2]}), encoding="utf-8")

    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("# PROTOCOL\n> **Status: DRAFT**\n", encoding="utf-8")

    assert holdout_released(runs, proto) is False
    assert available_phases(runs, proto) == ["val"]
    snaps = available_ease_snapshots(runs, proto)
    assert list(snaps.keys()) == ["val"]
    assert read_final_tables_if_released(runs, proto) == (None, None)

    (holdout_dir / "final_test_test2.json").write_text(
        json.dumps({"benchmark": "vietbookrec_holdout"}), encoding="utf-8"
    )
    proto.write_text("# PROTOCOL\n> **Status: LOCKED**\n", encoding="utf-8")
    assert holdout_released(runs, proto) is True
    assert available_phases(runs, proto) == ["test", "test2", "val"]
    assert set(available_ease_snapshots(runs, proto).keys()) == {"test2 (holdout)", "test (holdout)", "val"}
    df, rep = read_final_tables_if_released(runs, proto)
    assert df is not None and len(df) == 1 and rep == {"benchmark": "vietbookrec_holdout"}

    res_only = tmp_path / "results_only"
    res_only.mkdir()
    (res_only / "final_test_test2.json").write_text(json.dumps({"benchmark": "vietbookrec_holdout"}), encoding="utf-8")
    df_empty, rep2 = read_final_tables_if_released(tmp_path / "missing_runs", proto, results_dir=res_only)
    assert df_empty is not None and df_empty.empty and rep2 == {"benchmark": "vietbookrec_holdout"}
