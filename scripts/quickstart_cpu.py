"""CPU-only synthetic quickstart for VietBookRec (no real data or GPU required).

Generates a small synthetic temporal book dataset in memory, fits representative
collaborative, temporal, and semantic recommenders on CPU, and prints full-catalog
metrics alongside a Top-5 recommendation example.

Run from the repository root:
    python scripts/quickstart_cpu.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from vbr.eval.metrics import aggregate, top_k_from_scores, user_metrics
from vbr.models import REGISTRY
from vbr.models.base import Context
from vbr.models.catalog import public_display_name, resolve_model_name

SYNTHETIC_TITLES = [
    "Nhà giả kim",
    "Đắc nhân tâm",
    "Tuổi trẻ đáng giá bao nhiêu?",
    "Cây cam ngọt của tôi",
    "Muôn kiếp nhân sinh",
    "Sapiens: Lược sử loài người",
    "Tư duy nhanh và chậm",
    "Atomic Habits",
    "Rừng Na Uy",
    "Không gia đình",
    "Số đỏ",
    "Dế Mèn phiêu lưu ký",
    "Mắt biếc",
    "Cho tôi xin một vé đi tuổi thơ",
    "Bố già",
    "Hoàng tử bé",
    "Chiến binh cầu vồng",
    "Đời ngắn đừng ngủ dài",
    "Hành trình về phương Đông",
    "Thiên tài bên trái, kẻ điên bên phải",
    "Kẻ trộm sách",
    "Hai số phận",
    "Suối nguồn",
    "Bắt trẻ đồng xanh",
    "Trăm năm cô đơn",
    "Tội ác và hình phạt",
    "Đồi gió hú",
    "Kiêu hãnh và định kiến",
    "Sherlock Holmes toàn tập",
    "Án mạng trên chuyến tàu tốc hành Phương Đông",
]


def build_synthetic_fixture(seed: int = 2026) -> tuple[Context, dict[str, np.ndarray]]:
    """Create a small synthetic temporal interaction graph with two latent topic clusters."""
    rng = np.random.default_rng(seed)
    n_users, n_items = 60, len(SYNTHETIC_TITLES)
    users = np.array([f"user_{i:03d}" for i in range(n_users)], dtype=object)
    items = np.arange(1000, 1000 + n_items, dtype=np.int64)
    cutoff = 1_700_000_000.0

    centers = rng.normal(size=(2, 32))
    item_cluster = np.array([0 if j < n_items // 2 else 1 for j in range(n_items)])
    emb = centers[item_cluster] + 0.25 * rng.normal(size=(n_items, 32))
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)

    rows, cols, times = [], [], []
    targets: dict[str, np.ndarray] = {}
    for u in range(n_users):
        c = u % 2
        preferred = np.where(item_cluster == c)[0]
        other = np.where(item_cluster != c)[0]
        hist_pref = rng.choice(preferred, size=6, replace=False)
        hist_other = rng.choice(other, size=2, replace=False)
        hist = np.concatenate([hist_pref, hist_other])
        for idx, it in enumerate(hist):
            age_days = float(rng.uniform(5, 60) if idx < 4 else rng.uniform(120, 400))
            rows.append(u)
            cols.append(int(it))
            times.append(cutoff - age_days * 86400.0)
        rem_pref = np.setdiff1d(preferred, hist)
        tgt_idx = rng.choice(rem_pref, size=min(2, len(rem_pref)), replace=False)
        targets[str(users[u])] = items[tgt_idx]

    R = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_users, n_items))
    fit_df = pd.DataFrame(
        {
            "user": users[rows],
            "product_id": items[cols],
            "purchased_at": np.array(times, dtype=np.float64),
        }
    )
    ctx = Context(
        R=R,
        users=users,
        items=items,
        fit_df=fit_df,
        cutoff=cutoff,
        extra={"item_embeddings": {"qwen": (emb, np.ones(n_items, dtype=bool))}},
    )
    return ctx, targets


def main() -> None:
    print("=" * 72)
    print("VietBookRec — CPU Quickstart (Synthetic Sample Catalog)")
    print("=" * 72)

    ctx, targets = build_synthetic_fixture()
    eval_idx = np.arange(len(ctx.users))
    eval_users = ctx.users[eval_idx]
    seen_mask = ctx.R[eval_idx].toarray() > 0
    tgt_list = [targets[str(u)] for u in eval_users]

    demo_models = [
        ("user-knn", {"k": 20, "shrinkage": 5.0, "idf": True}),
        ("time-weighted-user-knn", {"k": 20, "shrinkage": 5.0, "idf": True, "half_life_sim": 180.0, "half_life_nb": 90.0}),
        ("item-knn", {"k": 20, "shrinkage": 5.0, "idf": True}),
        ("ease", {"ridge": 10.0}),
        ("time-weighted-ease", {"ridge": 10.0, "half_life_days": 90.0}),
        ("semantic-ease", {"ridge": 10.0, "half_life_days": 90.0, "rho": 0.2, "prior_k": 10, "item_source": "qwen"}),
    ]

    last_top: np.ndarray | None = None
    for slug, params in demo_models:
        key = resolve_model_name(slug)
        model = REGISTRY[key](**params).fit(ctx, seed=17)
        scores = model.score(eval_idx)
        top_pos = top_k_from_scores(scores, seen_mask, k=20)
        top_ids = np.where(top_pos >= 0, ctx.items[np.maximum(top_pos, 0)], -1)
        per_user = user_metrics(top_ids, tgt_list, k_list=(20,))
        agg = aggregate(per_user, top_ids, n_items=len(ctx.items), k_list=(20,))
        print(
            f"{public_display_name(key, 'en'):26s} [{slug:22s}] "
            f"NDCG@20={agg['NDCG@20']:.4f}  Rec@20={agg['Recall@20']:.4f}  Cov@20={agg['Coverage@20']:.3f}"
        )
        last_top = top_ids

    assert last_top is not None
    print("\nTop-5 recommendations (Semantic EASE, user_000):")
    for rank, pid in enumerate(last_top[0, :5], 1):
        title = SYNTHETIC_TITLES[int(pid) - 1000]
        print(f"  {rank}. {title} (#{int(pid)})")


if __name__ == "__main__":
    main()
