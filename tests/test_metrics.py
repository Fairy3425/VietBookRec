import math

import numpy as np
import pytest

from vbr.eval.metrics import (
    aggregate,
    decompose_ndcg,
    holm,
    paired_bootstrap,
    reachable_ceiling,
    top_k_from_scores,
    user_metrics,
)

D = [1.0 / math.log2(r + 2) for r in range(5)]  # discounts for ranks 0..4


def test_single_target_hit_at_rank_2():
    m = user_metrics(np.array([[5, 7, 9]]), [np.array([9])], k_list=(3,))
    assert m["HitRate@3"][0] == 1.0
    assert m["Recall@3"][0] == 1.0
    assert m["MRR@3"][0] == pytest.approx(1 / 3)
    assert m["NDCG@3"][0] == pytest.approx(D[2] / D[0])


def test_multi_target_partial_hits():
    # targets {1,2,3}; hits at ranks 0 and 2 -> recall 2/3; IDCG uses 3 ideal positions
    m = user_metrics(np.array([[1, 9, 3, 8]]), [np.array([1, 2, 3])], k_list=(4,))
    assert m["Recall@4"][0] == pytest.approx(2 / 3)
    assert m["NDCG@4"][0] == pytest.approx((D[0] + D[2]) / (D[0] + D[1] + D[2]))
    assert m["MRR@4"][0] == 1.0


def test_more_targets_than_k_caps_idcg():
    m = user_metrics(np.array([[1, 2]]), [np.array([1, 2, 3, 4])], k_list=(2,))
    assert m["NDCG@2"][0] == pytest.approx(1.0)
    assert m["Recall@2"][0] == pytest.approx(0.5)


def test_catalog_smaller_than_k():
    m = user_metrics(np.array([[3, 1]]), [np.array([1])], k_list=(20,))
    assert m["NDCG@20"][0] == pytest.approx(D[1] / D[0])


def test_no_hit_is_zero_and_empty_targets_rejected():
    m = user_metrics(np.array([[4, 5]]), [np.array([1])], k_list=(2,))
    assert all(m[f"{n}@2"][0] == 0.0 for n in ("Recall", "HitRate", "NDCG", "MRR"))
    with pytest.raises(ValueError):
        user_metrics(np.array([[4, 5]]), [np.array([], dtype=int)], k_list=(2,))


def test_coverage():
    top = np.array([[0, 1], [1, 2]])
    agg = aggregate(user_metrics(top, [np.array([0]), np.array([2])], (2,)), top, n_items=10, k_list=(2,))
    assert agg["Coverage@2"] == pytest.approx(0.3)


def test_top_k_masks_seen_and_breaks_ties_by_item_id():
    scores = np.array([[0.5, 0.9, 0.5, 0.1]])
    seen = np.array([[False, True, False, False]])
    assert top_k_from_scores(scores, seen, 3).tolist() == [[0, 2, 3]]


def test_decomposition_is_exact():
    rng = np.random.default_rng(0)
    n_items, n_users = 30, 50
    a = np.stack([rng.permutation(n_items)[:10] for _ in range(n_users)])
    b = np.stack([rng.permutation(n_items)[:10] for _ in range(n_users)])
    t = [rng.choice(n_items, size=rng.integers(1, 4), replace=False) for _ in range(n_users)]
    d = decompose_ndcg(a, b, t, k=10)
    assert d["abs_error"] < 1e-12
    assert d["delta_total"] == pytest.approx(d["gained"] + d["lost"] + d["retained_shift"])


def test_holm_matches_textbook_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_detects_clear_difference_and_not_noise():
    rng = np.random.default_rng(1)
    base = rng.random(500)
    clear = paired_bootstrap(base + 0.1, base, n_boot=2000, seed=0)
    assert clear["ci_low"] > 0 and clear["p_value"] < 0.01
    noise = paired_bootstrap(base, base[rng.permutation(500)], n_boot=2000, seed=0)
    assert noise["ci_low"] < 0 < noise["ci_high"]


def test_reachable_ceiling():
    targets = [np.array([1, 2]), np.array([1, 99]), np.array([98, 99])]
    c = reachable_ceiling(targets, np.array([1, 2, 3]), k=20)
    assert np.allclose(c["ceiling_Recall@20"], [1.0, 0.5, 0.0])
    # 1 of 2 targets reachable: best DCG = 1 (rank 1), IDCG = 1 + 1/log2(3)
    assert np.allclose(c["ceiling_NDCG@20"], [1.0, 1.0 / (1 + 1 / np.log2(3)), 0.0])
    # a perfect ranking of the reachable targets attains the ceiling exactly
    top = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
    assert np.allclose(user_metrics(top, targets, (20,))["NDCG@20"], c["ceiling_NDCG@20"])


def test_topk_sentinel_preserved_and_excluded_from_metrics():
    """With < K finite unseen candidates and seen last catalog item, -1 padding must not map to items[-1]."""
    import pandas as pd
    import scipy.sparse as sp

    from vbr.eval.metrics import item_self_information
    from vbr.models.base import Context
    from vbr.run import evaluate

    items = np.array([101, 102, 103, 999], dtype=np.int64)  # 999 is last catalog book
    # User 0 has seen items 101 and 999 (last item); only 102 and 103 are unseen (< K=20)
    R = sp.csr_matrix(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    ctx = Context(R=R, users=np.array(["u0"], dtype=object), items=items,
                  fit_df=pd.DataFrame({"user": ["u0", "u0"], "product_id": [101, 999], "purchased_at": [1.0, 2.0]}),
                  cutoff=10.0)

    class FixedModel:
        def score(self, rows: np.ndarray) -> np.ndarray:
            return np.array([[5.0, 2.0, 1.0, 9.0]], dtype=np.float64)

    per_df, agg, top = evaluate(FixedModel(), ctx, targets={"u0": np.array([102], dtype=np.int64)})
    assert top.shape == (1, 4)
    assert top[0, :2].tolist() == [102, 103]
    assert (top[0, 2:] == -1).all()  # -1 preserved, NEVER mapped to 999
    assert 999 not in top[0]
    # Coverage@20 must count only the 2 valid recommended items (102, 103), not -1 sentinel
    assert agg["Coverage@20"] == pytest.approx(2.0 / 4.0)
    assert agg["Coverage@10"] == pytest.approx(2.0 / 4.0)
    # Novelty@20 averages only the 2 valid items, not padding slots
    expected_info = item_self_information(np.array([1.0, 0.0, 0.0, 1.0]))
    assert per_df["Novelty@20"].iloc[0] == pytest.approx(expected_info[[1, 2]].mean())
