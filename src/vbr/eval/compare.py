"""Paired bootstrap between selected validation trials of two models in a campaign.

Usage: python -m vbr.eval.compare --campaign val --pairs time-weighted-user-knn:user-knn semantic-ease:ease
A model written as <campaign>/<model> is read from that campaign. Both runs must carry the same val phase
fingerprint (`phase_hash`). Writes runs/<campaign>/compare_val.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from vbr.eval.metrics import paired_bootstrap

BOOT_SEED, N_BOOT = 2026, 10_000


def selected_trial(model_dir: Path) -> Path:
    trials = pd.read_csv(model_dir / "val_trials.csv")
    trial = int(trials.loc[trials["is_selected"], "trial"].iloc[0])
    return model_dir / "val" / f"trial_{trial:02d}"


def selected_per_user(model_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(selected_trial(model_dir) / "per_user.parquet").set_index("user")


def phase_hash(model_dir: Path) -> str | None:
    rec = json.loads((selected_trial(model_dir) / "metrics.json").read_text(encoding="utf-8"))
    return rec.get("phase_hash")


def model_dir(campaign_dir: Path, name: str) -> Path:
    return campaign_dir.parent / name if "/" in name else campaign_dir / name


def compare(campaign_dir: Path, pairs: list[tuple[str, str]], metrics: tuple[str, ...] = ("NDCG@20", "Recall@20")
            ) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        da, db = model_dir(campaign_dir, a), model_dir(campaign_dir, b)
        ha, hb = phase_hash(da), phase_hash(db)
        if ha is None or hb is None or ha != hb:
            raise ValueError(f"{a} and {b} do not share a val phase fingerprint ({ha} vs {hb})")
        pa, pb = selected_per_user(da), selected_per_user(db)
        if set(pa.index) != set(pb.index):
            raise ValueError(f"{a} and {b} were evaluated on different users")
        pb = pb.loc[pa.index]
        for m in metrics:
            r = paired_bootstrap(pa[m].to_numpy(), pb[m].to_numpy(), n_boot=N_BOOT, seed=BOOT_SEED)
            rows.append({"a": a, "b": b, "metric": m, "mean_a": pa[m].mean(), "mean_b": pb[m].mean(), **r})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B pairs, delta = A - B")
    a = ap.parse_args()
    d = Path(a.runs) / a.campaign
    pairs = [tuple(p.split(":")) for p in a.pairs]
    table = compare(d, pairs)  # type: ignore[arg-type]
    table.to_csv(d / "compare_val.csv", index=False)
    with pd.option_context("display.width", 200):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
