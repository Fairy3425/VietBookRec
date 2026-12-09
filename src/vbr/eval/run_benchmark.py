"""Manifest-driven holdout benchmark runner for `test` and `test2`.

Verifies that PROTOCOL.md is locked and every selected configuration matches its
recorded SHA-256 checksum before reading holdout data, runs all model-seed jobs via
`vbr.run.main`, and produces the statistical evaluation report via `vbr.eval.final`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vbr import run as vbr_run
from vbr.eval import final as vbr_final


def verify_manifest_checksums(manifest: dict) -> dict[str, dict]:
    """Require every model entry to match its recorded `selected_sha256` checksum; return locked params."""
    params_by_model: dict[str, dict] = {}
    for entry in manifest["models"]:
        sel_path = Path(entry["selected"])
        if not sel_path.exists():
            raise SystemExit(f"Manifest selection missing: {sel_path}")
        expected = str(entry.get("selected_sha256") or "").strip()
        if not expected:
            raise SystemExit(f"[{entry['model']}] manifest missing required selected_sha256 checksum")
        actual = hashlib.sha256(sel_path.read_bytes()).hexdigest()[:16]
        if actual != expected:
            raise SystemExit(
                f"[{entry['model']}] selected.json checksum mismatch: expected {expected}, got {actual} ({sel_path})"
            )
        params_by_model[str(entry["model"])] = dict(json.loads(sel_path.read_text(encoding="utf-8"))["params"])
    return params_by_model


def run_manifest(
    manifest_path: Path,
    protocol_path: Path = Path("PROTOCOL.md"),
    processed: str = "data/processed",
    runs: str = "runs",
) -> None:
    if not vbr_run.protocol_locked(protocol_path):
        raise SystemExit(f"Refusing to run holdout manifest: {protocol_path} is not locked.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_manifest_checksums(manifest)
    campaign = str(manifest.get("campaign", "holdout"))
    for phase in manifest["windows"]:
        for entry in manifest["models"]:
            argv = [
                "--model",
                str(entry["model"]),
                "--phase",
                str(phase),
                "--campaign",
                campaign,
                "--processed",
                processed,
                "--selected",
                str(entry["selected"]),
                "--seeds",
                *[str(int(s)) for s in entry["seeds"]],
            ]
            vbr_run.main(argv)
        _release_phase_caches()
    vbr_final.main(["--manifest", str(manifest_path), "--processed", processed, "--runs", runs])


def _release_phase_caches() -> None:
    """Release cached ensemble GPU models between phases so VRAM peaks stay isolated."""
    import gc

    from vbr.models import ensemble

    ensemble._CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="configs/benchmark_manifest.json")
    ap.add_argument("--protocol", default="PROTOCOL.md")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    run_manifest(Path(a.manifest), Path(a.protocol), a.processed, a.runs)


if __name__ == "__main__":
    main()
