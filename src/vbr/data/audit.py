"""Dataset quality audit: verifies core size, holdout user counts, and purchase-timestamp coverage.

Reads data/interim/normalize_report.json and data/processed/{split.json,interactions.parquet,items.parquet} and
writes data/processed/audit_report.json. Minimum thresholds:
  >= 2,000 users after k-core, >= 500 holdout users per test window, >= 90% reviews with original purchased_at.
Exit code 0 if audit passes, 1 otherwise.

Usage: python -m vbr.data.audit [--interim data/interim] [--processed data/processed]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

MIN_USERS, MIN_TEST_USERS, MIN_PCT_PURCHASED_AT = 2000, 500, 90.0


def audit(interim: Path, processed: Path) -> dict:
    norm = json.loads((interim / "normalize_report.json").read_text(encoding="utf-8"))
    split = json.loads((processed / "split.json").read_text(encoding="utf-8"))
    stats = split["stats"]
    flags = [f"in_catalog_{p}" for p in ("val", "test", "test2") if p == "val" or f"{p}_users" in stats]
    df = pd.read_parquet(processed / "interactions.parquet", columns=["product_id", *flags])
    catalog = set(df.loc[df[flags].any(axis=1), "product_id"])
    items = pd.read_parquet(processed / "items.parquet")
    detail = set(items.loc[items.get("metadata_source") == "product_detail", "product_id"]) if len(items) else set()
    checks = {
        "users_after_kcore": [stats["users"], MIN_USERS, stats["users"] >= MIN_USERS],  # val-phase cohort
        "test_users": [stats["test_users"], MIN_TEST_USERS, stats["test_users"] >= MIN_TEST_USERS],
        "pct_reviews_with_purchased_at": [norm["pct_reviews_with_purchased_at"], MIN_PCT_PURCHASED_AT,
                                          norm["pct_reviews_with_purchased_at"] >= MIN_PCT_PURCHASED_AT],
    }
    if "test2_users" in stats:
        checks["test2_users"] = [stats["test2_users"], MIN_TEST_USERS, stats["test2_users"] >= MIN_TEST_USERS]
    return {
        "passed": all(c[2] for c in checks.values()),
        "checks": {k: {"value": v, "threshold": t, "ok": bool(ok)} for k, (v, t, ok) in checks.items()},
        "catalog_items": len(catalog),
        "pct_catalog_with_product_detail": round(100 * len(catalog & detail) / max(len(catalog), 1), 2),
        "split": {k: stats[k] for k in ("k", "t_val", "val_end", "t_test", "test_end", "t_test2", "test2_end",
                                        *(f"{p}_{x}" for p in ("val", "test", "test2")
                                          for x in ("cohort_users", "catalog_items", "users",
                                                    "users_with_reachable_target")),
                                        *(f"pct_{p}_targets_outside_catalog" for p in ("val", "test", "test2")))
                  if k in stats},
        "normalize": {k: norm[k] for k in ("reviews", "users", "products_reviewed", "products_with_detail")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    rep = audit(Path(a.interim), Path(a.processed))
    (Path(a.processed) / "gate_a.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
