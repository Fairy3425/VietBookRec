"""Neural models (SASRec and LightGCN) on the synthetic two-group dataset."""

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import yaml
from tests.models.test_baselines import toy_interactions

from vbr.data.build import build
from vbr.models import REGISTRY
from vbr.models.lightgcn import normalized_adjacency
from vbr.models.neural import NegativeSampler, TorchRecommender
from vbr.run import evaluate, expand_grid, make_context

FAST = {"dim": 16, "epochs": 40, "eval_every": 5, "patience": 5, "device": "cpu"}
PARAMS = {
    "lightgcn": {**FAST, "layers": 2, "batch_size": 16, "lr": 0.05, "reg": 1e-4},
    "sasrec": {**FAST, "max_len": 6, "heads": 1, "blocks": 1, "dropout": 0.1, "l2": 0.0, "batch_size": 8, "lr": 0.01},
}


@pytest.fixture(scope="module")
def phase():
    df, info = build(toy_interactions(), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    return make_context(df, info, "val")


@pytest.mark.parametrize("slug", ["sasrec", "lightgcn"])
def test_shape_and_same_seed_determinism(phase, slug):
    ctx, _ = phase
    rows = np.arange(5)
    a = REGISTRY[slug](**PARAMS[slug]).fit(ctx, 17).score(rows)
    b = REGISTRY[slug](**PARAMS[slug]).fit(ctx, 17).score(rows)
    assert a.shape == (5, len(ctx.items)) and np.isfinite(a).all()
    assert np.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("slug", ["sasrec", "lightgcn"])
def test_learns_taste_groups_better_than_random(phase, slug):
    ctx, targets = phase
    _, _agg, top = evaluate(REGISTRY[slug](**PARAMS[slug]).fit(ctx, 17), ctx, targets)
    users = [u for u in ctx.users if u in targets]
    in_group = [items[0] in (range(6) if int(u[1:]) < 10 else range(6, 12)) for u, items in zip(users, top, strict=True)]
    assert np.mean(in_group) >= 0.8


def test_early_stopping_restores_best_epoch(phase):
    ctx, targets = phase
    ctx.extra["validate"] = lambda m: evaluate(m, ctx, targets)[1]["NDCG@20"]
    try:
        model = REGISTRY["lightgcn"](**PARAMS["lightgcn"]).fit(ctx, 17)
    finally:
        ctx.extra.pop("validate")
    best = max(h["val_NDCG@20"] for h in model.history)
    assert model.best_epoch in {h["epoch"] for h in model.history if h["val_NDCG@20"] == best}
    assert evaluate(model, ctx, targets)[1]["NDCG@20"] == pytest.approx(best)


def test_negative_sampler_never_returns_a_positive():
    R = sp.csr_matrix(np.array([[1, 1, 1, 0], [0, 1, 0, 1]]))
    s = NegativeSampler(R)
    neg = s.sample(np.array([0] * 200 + [1] * 200), np.random.default_rng(0))
    assert (neg[:200] == 3).all() and set(neg[200:]) <= {0, 2}


def test_normalized_adjacency_is_symmetric_and_degree_scaled():
    R = sp.csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]]))
    A = normalized_adjacency(R).toarray()
    assert np.allclose(A, A.T)
    assert A[0, 2] == pytest.approx(1 / np.sqrt(2 * 1))


@pytest.mark.parametrize("slug", ["sasrec", "lightgcn"])
def test_grid_within_budget(slug):
    with open(f"configs/models/{slug}.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    assert 1 <= len(expand_grid(cfg)) <= 12


class _Scripted(TorchRecommender):
    """Scripted validation curve for testing early-stopping rules in isolation."""

    def _setup(self, ctx, rng):
        self.net = torch.nn.Linear(1, 1)

    def _train_epoch(self, rng):
        return 0.0

    def _scores(self, rows):
        return torch.zeros(len(rows), 1)


def _fit_scripted(curve, **params):
    ctx, _ = make_context(*build(toy_interactions(), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1), "val")
    epochs_seen = []

    def validate(_m):
        epochs_seen.append(len(epochs_seen) + 1)
        return curve(len(epochs_seen) * params["eval_every"])

    ctx.extra["validate"] = validate
    return _Scripted(epochs=100, device="cpu", **params).fit(ctx, 0)


def test_no_stop_before_min_epochs_even_on_an_early_plateau():
    m = _fit_scripted(lambda e: 1.0 if e == 2 else 0.5, eval_every=2, patience_epochs=4, min_epochs=20)
    assert m.best_epoch == 2 and m.history[-1]["epoch"] == 20


def test_patience_counted_in_epochs():
    for every in (2, 5):
        m = _fit_scripted(lambda e: min(e, 30), eval_every=every, patience_epochs=20, min_epochs=20)
        assert m.best_epoch == 30 and m.history[-1]["epoch"] == 50
