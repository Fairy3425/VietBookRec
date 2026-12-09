"""Purchase-age temporal decay tests for UserKNN, ItemKNN, LightGCN, and ensembles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from tests.models.test_baselines import toy_interactions

from vbr.data.build import build
from vbr.models import REGISTRY
from vbr.models.ensemble import ScoreEnsemble, zscore_unseen
from vbr.models.knn import age_weights, decayed, edge_age_days
from vbr.run import evaluate, expand_grid, make_context, with_edge_weights

KNN = {"k": 5, "shrinkage": 10, "idf": True}
GCN_PARAMS = {
    "layers": 2,
    "dim": 16,
    "batch_size": 16,
    "epochs": 10,
    "eval_every": 5,
    "patience_epochs": 5,
    "lr": 0.05,
    "reg": 1e-4,
    "device": "cpu",
}


@pytest.fixture(scope="module")
def data():
    df, info = build(toy_interactions(), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    ctx, targets = make_context(df, info, "val")
    return df, info, ctx, targets


def scores(slug, params, ctx):
    return REGISTRY[slug](**params).fit(ctx, 17).score(np.arange(len(ctx.users)))


@pytest.mark.parametrize(
    "plain,timed,keys",
    [
        ("user-knn", "time-weighted-user-knn", ("half_life_sim", "half_life_nb")),
        ("item-knn", "time-weighted-item-knn", ("half_life_sim", "half_life_profile")),
    ],
)
def test_no_decay_matches_plain_knn(data, plain, timed, keys):
    _, _, ctx, _ = data
    a = scores(plain, KNN, ctx)
    b = scores(timed, {**KNN, **{k: None for k in keys}}, ctx)
    assert np.array_equal(a, b)
    assert not np.allclose(a, scores(timed, {**KNN, keys[0]: 5.0, keys[1]: 5.0}, ctx))


def test_edge_age_and_age_weights_match_purchase_times(data):
    df, info, ctx, _ = data
    A = edge_age_days(ctx).tocsr()
    fit = ctx.fit_df
    u = pd.Index(ctx.users).get_indexer(fit["user"])
    i = pd.Index(ctx.items).get_indexer(fit["product_id"])
    expect = (ctx.cutoff - fit["purchased_at"].to_numpy(float)) / 86400.0
    assert np.allclose(np.asarray(A[u, i]).ravel(), expect)
    assert (expect >= 0).all()
    w = decayed(ctx, 10.0)
    assert np.allclose(np.asarray(w[u, i]).ravel(), 0.5 ** (expect / 10.0))
    assert decayed(ctx, None) is None

    sample = pd.DataFrame({"purchased_at": [info.t_val - 90 * 86400, info.t_val - 180 * 86400, info.t_val]})
    assert np.allclose(age_weights(sample, info.t_val, 90), [0.5, 0.25, 1.0])
    with pytest.raises(ValueError):
        age_weights(sample, info.t_val, 0)
    with pytest.raises(ValueError):
        age_weights(sample, info.t_val - 1, 90)

    w_ctx, _ = make_context(df, info, "val", weights={"kind": "age"})
    cw = with_edge_weights(w_ctx, {"half_life_days": 90}, 17)
    assert (cw.W.data > 0).all() and (cw.W.data <= 1).all() and (cw.W.data < 1).any()
    assert not np.allclose(scores("lightgcn", GCN_PARAMS, ctx), scores("time-weighted-lightgcn", GCN_PARAMS, cw))


def test_neighbour_decay_scores_match_decayed_sum(data):
    _, _, ctx, _ = data
    m = REGISTRY["time-weighted-user-knn"](**KNN, half_life_sim=None, half_life_nb=10.0).fit(ctx, 17)
    rows = np.arange(len(ctx.users))
    manual = np.asarray((m.S[rows] @ decayed(ctx, 10.0)).todense())
    assert np.allclose(m.score(rows), manual)


def test_decay_rejects_non_positive_half_life(data):
    _, _, ctx, _ = data
    with pytest.raises(ValueError):
        scores("time-weighted-item-knn", {**KNN, "half_life_sim": 0.0, "half_life_profile": None}, ctx)


def test_weight_target_places_age_weights_correctly(data):
    df, info, plain, _ = data
    ctx, _ = make_context(df, info, "val", weights={"kind": "age"})
    cw = with_edge_weights(ctx, {"half_life_days": 20.0}, 17)
    both = REGISTRY["time-weighted-lightgcn"](**GCN_PARAMS, half_life_days=20.0).fit(cw, 17)
    graph = REGISTRY["time-weighted-lightgcn"](**GCN_PARAMS, half_life_days=20.0, weight_target="graph").fit(cw, 17)
    loss = REGISTRY["time-weighted-lightgcn"](**GCN_PARAMS, half_life_days=20.0, weight_target="loss").fit(cw, 17)
    assert both.w is not None and graph.w is None and loss.w is not None
    adj_vals = {
        k: m.net.adj.coalesce().values().cpu().numpy() for k, m in (("both", both), ("graph", graph), ("loss", loss))
    }
    assert np.allclose(adj_vals["both"], adj_vals["graph"])
    assert not np.allclose(adj_vals["both"], adj_vals["loss"])
    base = REGISTRY["lightgcn"](**GCN_PARAMS).fit(plain, 17)
    assert np.allclose(adj_vals["loss"], base.net.adj.coalesce().values().cpu().numpy())
    with pytest.raises(ValueError):
        REGISTRY["time-weighted-lightgcn"](**GCN_PARAMS, weight_target="edges").fit(cw, 17)


def test_zscore_unseen_standardises_unseen_items_only():
    rng = np.random.default_rng(0)
    s = rng.normal(5.0, 3.0, size=(4, 10))
    seen = np.zeros_like(s, dtype=bool)
    seen[:, :3] = True
    z = zscore_unseen(s, seen)
    assert np.allclose(z[:, :3], 0.0)
    assert np.allclose(z[:, 3:].mean(1), 0.0) and np.allclose(z[:, 3:].std(1), 1.0)


def _write_selected(runs, campaign, model, params):
    d = runs / campaign / model
    d.mkdir(parents=True)
    (d / "selected.json").write_text(json.dumps({"model": model, "params": params}), encoding="utf-8")


def test_ensemble_combines_z_scores(tmp_path, data):
    _, _, ctx, targets = data
    _write_selected(tmp_path, "c", "user-knn", KNN)
    _write_selected(tmp_path, "c", "item-knn", KNN)
    comps = [{"model": "user-knn", "campaign": "c"}, {"model": "item-knn", "campaign": "c"}]
    rows = np.arange(len(ctx.users))
    seen = ctx.R[rows].toarray() > 0
    one = ScoreEnsemble(components=comps, weights=[1.0, 0.0], runs_dir=str(tmp_path)).fit(ctx, 17)
    half = ScoreEnsemble(components=comps, weights=[0.5, 0.5], runs_dir=str(tmp_path)).fit(ctx, 17)
    u_sc, i_sc = scores("user-knn", KNN, ctx), scores("item-knn", KNN, ctx)
    assert np.allclose(one.score(rows), zscore_unseen(u_sc, seen))
    assert np.allclose(half.score(rows), 0.5 * zscore_unseen(u_sc, seen) + 0.5 * zscore_unseen(i_sc, seen))
    _, agg_one, _ = evaluate(one, ctx, targets)
    _, agg_u, _ = evaluate(REGISTRY["user-knn"](**KNN).fit(ctx, 17), ctx, targets)
    assert agg_one["NDCG@20"] == pytest.approx(agg_u["NDCG@20"])
    with pytest.raises(ValueError):
        ScoreEnsemble(components=comps, weights=[0.7, 0.7], runs_dir=str(tmp_path)).fit(ctx, 17)


def test_all_model_configs_within_trial_budget():
    for path in sorted(Path("configs/models").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert 1 <= len(expand_grid(cfg)) == len(expand_grid(cfg, max_trials=10**6)) <= 12
