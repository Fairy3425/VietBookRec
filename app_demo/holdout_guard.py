"""Holdout evaluation guard for the VietBookRec Streamlit demo.

Ensures the Sidebar, Book Sandbox, and Benchmark tabs share a single release
condition: PROTOCOL.md must be locked (`Status: LOCKED`) and the holdout report
JSON (`final_test_test2.json`) must be present before holdout phases or tables
are exposed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vbr.protocol import protocol_locked


def _final_json_path(runs_dir: Path, results_dir: Path | None = None) -> Path | None:
    p = runs_dir / "holdout" / "final_test_test2.json"
    if p.exists():
        return p
    if results_dir is not None:
        r = results_dir / "final_test_test2.json"
        if r.exists():
            return r
    return None


def holdout_released(
    runs_dir: Path = Path("runs"),
    protocol_path: Path = Path("PROTOCOL.md"),
    results_dir: Path | None = None,
) -> bool:
    """Return True iff PROTOCOL.md is locked and `final_test_test2.json` exists."""
    return protocol_locked(protocol_path) and (_final_json_path(runs_dir, results_dir) is not None)


def available_phases(runs_dir: Path = Path("runs"), protocol_path: Path = Path("PROTOCOL.md")) -> list[str]:
    if holdout_released(runs_dir, protocol_path):
        return ["test", "test2", "val"]
    return ["val"]


def available_ease_snapshots(
    runs_dir: Path = Path("runs"),
    protocol_path: Path = Path("PROTOCOL.md"),
) -> dict[str, Path]:
    """Discover EASE mmap sandbox directories; exclude test/test2 unless holdout is released."""
    holdout_dir = runs_dir / "holdout"
    candidates: list[tuple[str, Path]] = []
    if holdout_released(runs_dir, protocol_path):
        candidates.extend(
            [
                ("test2 (holdout)", holdout_dir / "semantic-ease" / "sandbox_test2"),
                ("test (holdout)", holdout_dir / "semantic-ease" / "sandbox_test"),
            ]
        )
    candidates.append(("val", runs_dir / "val" / "semantic-ease" / "sandbox"))

    out: dict[str, Path] = {}
    for label, path in candidates:
        if (path / "ease_B.npy").exists() and (path / "ease_meta.json").exists():
            out[label] = path
    if not out:
        for fallback in (
            runs_dir / "val" / "time-weighted-ease" / "sandbox",
            runs_dir / "val" / "ease" / "sandbox",
        ):
            if (fallback / "ease_B.npy").exists() and (fallback / "ease_meta.json").exists():
                out[f"{fallback.parent.name} (val)"] = fallback
                break
    return out


def read_final_tables_if_released(
    runs_dir: Path = Path("runs"),
    protocol_path: Path = Path("PROTOCOL.md"),
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame | None, dict | None]:
    """Read holdout `test`/`test2` summary CSV and report JSON only when `holdout_released()` is True."""
    if not holdout_released(runs_dir, protocol_path, results_dir):
        return None, None
    final_json = _final_json_path(runs_dir, results_dir)
    assert final_json is not None
    report = json.loads(final_json.read_text(encoding="utf-8"))
    final_csv = final_json.parent / "summary_test_test2.csv"
    if final_csv.exists():
        df = pd.read_csv(final_csv)
    else:
        holdout_dir = runs_dir / "holdout"
        if not holdout_dir.exists():
            return pd.DataFrame(), report
        rows = []
        for mdir in sorted(holdout_dir.iterdir()):
            if not mdir.is_dir() or not (mdir / "test").exists():
                continue
            rec: dict = {"slug": mdir.name}
            for w in ("test", "test2"):
                mfiles = sorted((mdir / w).glob("seed_*/metrics.json"))
                ms = [json.loads(f.read_text(encoding="utf-8")) for f in mfiles]
                rec["n_seeds"] = len(ms)
                for k in ("NDCG@20", "Recall@20", "HitRate@20", "MRR@20", "Coverage@20", "Novelty@20"):
                    vals = [float(x[k]) for x in ms]
                    rec[f"{w}_{k}_mean"] = float(np.mean(vals))
                    rec[f"{w}_{k}_sd"] = float(np.std(vals)) if len(vals) > 1 else 0.0
            rows.append(rec)
        df = (
            pd.DataFrame(rows).sort_values("test_NDCG@20_mean", ascending=False).reset_index(drop=True)
            if rows
            else pd.DataFrame()
        )
    return df, report
