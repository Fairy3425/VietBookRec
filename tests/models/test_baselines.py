"""Memory-based collaborative filtering baselines on a synthetic two-group dataset."""

import numpy as np
import pandas as pd
import pytest

from vbr.data.build import build
from vbr.models import REGISTRY
from vbr.run import evaluate, expand_grid, make_context


def toy_interactions() -> pd.DataFrame:
    """Two taste groups: users 0-9 buy books 0-5, users 10-19 buy books 6-11, over increasing days."""
    rng = np.random.default_rng(0)
    rows, rid = [], 0
    for u in range(20):
        books = list(range(6)) if u < 10 else list(range(6, 12))
        rng.shuffle(books)
        for day, b in enumerate(books):
            rid += 1
            t = float(day * 10 + u) * 86400
            rows.append(
                {
                    "review_id": rid,
                    "user": f"u{u:02d}",
                    "product_id": b,
                    "purchased_at": t,
                    "created_at": t + 86400,
                    "purchase_time_source": "created_by.purchased_at",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def phase():
    df, info = build(toy_interactions(), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    return make_context(df, info, "val")


@pytest.mark.parametrize(
    "slug,params",
    [("user-knn", {"k": 5, "shrinkage": 0}), ("item-knn", {"k": 5, "shrinkage": 10})],
)
def test_scores_shape_and_determinism(phase, slug, params):
    ctx, _ = phase
    rows = np.arange(5)
    a = REGISTRY[slug](**params).fit(ctx, 17).score(rows)
    b = REGISTRY[slug](**params).fit(ctx, 42).score(rows)
    assert a.shape == (5, len(ctx.items))
    assert np.allclose(a, b)


@pytest.mark.parametrize("slug", ["user-knn", "item-knn"])
def test_knn_recommends_within_taste_group(phase, slug):
    ctx, targets = phase
    per, agg, top = evaluate(REGISTRY[slug](k=5, shrinkage=0).fit(ctx, 17), ctx, targets)
    for user, items in zip(per["user"], top, strict=True):
        group = range(6) if int(user[1:]) < 10 else range(6, 12)
        assert items[0] in group
    assert agg["HitRate@20"] == 1.0


def test_evaluate_masks_seen_items(phase):
    ctx, targets = phase
    _, _, top = evaluate(REGISTRY["user-knn"](k=5, shrinkage=0).fit(ctx, 17), ctx, targets)
    users = [u for u in ctx.users if u in targets]
    for u, items in zip(users, top, strict=True):
        seen = set(ctx.fit_df.loc[ctx.fit_df["user"] == u, "product_id"])
        assert not seen & set(items[: len(ctx.items) - len(seen)])


def test_grid_respects_budget():
    cfg = {"fixed": {"idf": True}, "grid": {"a": list(range(5)), "b": list(range(5))}}
    trials = expand_grid(cfg, max_trials=12)
    assert len(trials) == 12 and all(t["idf"] for t in trials)
    assert trials == expand_grid(cfg, max_trials=12)
