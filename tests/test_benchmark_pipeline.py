"""Unit tests for core benchmark pipeline utilities: protocol lock, caching, top-K, and stage-2 grids."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbr.eval.final import read_seeds, verdict
from vbr.eval.metrics import top_k_from_scores, user_metrics
from vbr.features.profiles import embed_cached, embed_raw_metadata
from vbr.run import expand_grid, load_config, protocol_locked, stage2_trials


def test_protocol_locked_strict_cases(tmp_path: Path) -> None:
    p = tmp_path / "PROTOCOL.md"
    p.write_text("# PROTOCOL\n\n> **Status: LOCKED**\n", encoding="utf-8")
    assert protocol_locked(p) is True

    p.write_text("# PROTOCOL\n\n> **Trạng thái: KHÓA**, 2026-12-01.\n", encoding="utf-8")
    assert protocol_locked(p) is True

    p.write_text("# PROTOCOL\n\n> **Status: DRAFT**\n", encoding="utf-8")
    assert protocol_locked(p) is False

    p.write_text("# PROTOCOL\n\n> **Status: not LOCKED**.\n", encoding="utf-8")
    assert protocol_locked(p) is False

    p.write_text("# PROTOCOL\n\n> **Status: LOCKED**\n> **Status: DRAFT**\n", encoding="utf-8")
    assert protocol_locked(p) is False


def test_embed_cached_empty_and_raw_metadata(tmp_path: Path) -> None:
    cache = tmp_path / "emb.npz"
    empty = embed_cached([], [], cache, encoder=lambda xs: np.ones((len(xs), 8), dtype=np.float32), dim=8)
    assert empty.shape == (0, 8)
    assert empty.dtype == np.float32

    items = pd.DataFrame(
        [
            {
                "product_id": 10,
                "name": "Sách A",
                "authors": "TG A",
                "category_path": "Nhà Sách Tiki > Văn học",
                "description": "Nội dung hay. Giá sản phẩm trên Tiki đã bao gồm thuế",
                "price": 99999,
            },
            {
                "product_id": 20,
                "name": "Sách B",
                "authors": "TG B",
                "category_path": "Kinh tế",
                "description": "Kinh tế học",
                "price": 12345,
            },
        ]
    )
    seen_texts: list[str] = []

    def fake_enc(xs: list[str]) -> np.ndarray:
        seen_texts.extend(xs)
        out = np.arange(len(xs) * 4, dtype=np.float32).reshape(len(xs), 4) + 1.0
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    e = embed_raw_metadata(items, cache_dir=tmp_path, encoder=fake_enc)
    assert e.shape == (2, 4)
    assert all("99999" not in t and "Giá sản phẩm trên Tiki" not in t for t in seen_texts)
    cache_file = next(tmp_path.glob("emb_items_raw_*.npz"))
    empty2 = embed_cached([], [], cache_file, dim=1024)
    assert empty2.shape == (0, 4)


def test_top_k_from_scores_never_leaks_seen_items() -> None:
    scores = np.array([[10.0, 9.0, 8.0, 1.0], [5.0, 4.0, 3.0, 2.0]])
    seen = np.array([[True, True, True, False], [True, True, True, True]])
    top = top_k_from_scores(scores, seen, k=3)
    assert top[0].tolist() == [3, -1, -1]
    assert top[1].tolist() == [-1, -1, -1]
    m = user_metrics(top, [np.array([3]), np.array([0])], (3,))
    assert m["HitRate@3"].tolist() == [1.0, 0.0]


def test_verdict_holm_and_read_seeds_validation(tmp_path: Path) -> None:
    r = {"delta": 0.005, "ci95_low": 0.002, "ci95_high": 0.008, "ci90_low": 0.0025, "ci90_high": 0.0075}
    assert verdict(r, [0.004, 0.005, 0.006], p_holm=0.01) == "better"
    assert verdict(r, [0.004, 0.005, 0.006], p_holm=0.08) == "inconclusive"

    sdir = tmp_path / "user-knn" / "test" / "seed_17"
    sdir.mkdir(parents=True)
    pd.DataFrame({"user": ["u1", "u2"], "NDCG@20": [0.1, 0.2], "Recall@20": [0.1, 0.2]}).to_parquet(
        sdir / "per_user.parquet"
    )
    (sdir / "metrics.json").write_text(json.dumps({"failed": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="not completed"):
        read_seeds(tmp_path, "user-knn", "test", "NDCG@20")

    (sdir / "metrics.json").write_text(json.dumps({"failed": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing="):
        read_seeds(tmp_path, "user-knn", "test", "NDCG@20", expected_seeds=[17, 42])


def test_semantic_ensemble_two_stage_generates_6_plus_2_on_winner() -> None:
    cfg = load_config("semantic-ensemble")
    stage1 = expand_grid(cfg)
    assert len(stage1) == 6
    assert all(c["alpha"] == 0.10 for c in stage1)
    winner = stage1[3]
    stage2 = stage2_trials(cfg, winner, stage1)
    assert len(stage2) == 2
    assert [c["alpha"] for c in stage2] == [0.05, 0.20]
    assert all(c["sem_source"] == "rlmrec" and c["fusion_mode"] == "zscore" for c in stage2)
    assert all(c["sem_component"] == {"model": "rlmrec-ui", "campaign": "val"} for c in stage2)
