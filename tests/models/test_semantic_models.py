"""Tests for semantic & temporal models: EASE, Semantic EASE, SASRec, SSM LightGCN, RLMRec, AlphaRec, and Fusion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from vbr.eval.metrics import top_k_from_scores
from vbr.models.base import Context
from vbr.models.ease import EASE, build_semantic_prior, solve_semantic_ease
from vbr.models.ensemble import build_candidate_mask, fuse_candidates
from vbr.models.lightgcn import LightGCN, sample_negatives_without_replacement, ssm_objective
from vbr.models.profile_gcn import ProfileLightGCN, build_basket_user_profiles, shuffle_within_popularity_strata
from vbr.models.sasrec import SASRec


def _toy_ctx(n_users: int = 12, n_items: int = 10, cutoff: float = 1_700_000_000.0) -> Context:
    rng = np.random.default_rng(7)
    rows = []
    users = np.array([f"u{i}" for i in range(n_users)])
    items = np.array([100 + j for j in range(n_items)])
    for u in range(n_users):
        chosen = rng.choice(n_items, size=4, replace=False)
        for k, j in enumerate(chosen):
            day_offset = 10 if k < 2 else (40 + k * 30)
            t = cutoff - day_offset * 86400.0
            rows.append(
                {
                    "user": users[u],
                    "product_id": int(items[j]),
                    "purchased_at": t,
                    "created_at": t + 3600.0,
                    "rating": 5,
                    "content": "",
                }
            )
    fit_df = pd.DataFrame(rows)
    u_idx = pd.Index(users).get_indexer(fit_df["user"])
    i_idx = pd.Index(items).get_indexer(fit_df["product_id"])
    R = sp.csr_matrix((np.ones(len(fit_df), dtype=np.float32), (u_idx, i_idx)), shape=(n_users, n_items))
    R.sum_duplicates()
    R.data[:] = 1.0
    S_i = rng.standard_normal((n_items, 16)).astype(np.float32)
    S_i /= np.linalg.norm(S_i, axis=1, keepdims=True)
    has_i = np.ones(n_items, dtype=bool)
    has_i[-1] = False
    S_i[-1] = 0.0
    return Context(
        R=R,
        fit_df=fit_df,
        users=users,
        items=items,
        cutoff=cutoff,
        extra={"item_embeddings": {"qwen": (S_i, has_i), "raw": (S_i * 0.5, has_i)}},
    )


def test_semantic_ease_exact_asymmetric_prior_and_mmap(tmp_path: Path) -> None:
    ctx = _toy_ctx()
    R = ctx.R.tocsr().astype(np.float64)
    rng = np.random.default_rng(99)
    S = rng.uniform(0.0, 1.0, size=(R.shape[1], R.shape[1]))
    np.fill_diagonal(S, 0.0)
    ridge, rho = 5.0, 0.3
    B = solve_semantic_ease(R, ridge=ridge, rho=rho, prior=S)
    assert np.allclose(np.diag(B), 0.0)

    X = R.toarray()
    n = X.shape[1]
    B_ref = np.zeros_like(B)
    for j in range(n):
        keep = [i for i in range(n) if i != j]
        Xj = X[:, keep]
        yj = X[:, j]
        sj = S[keep, j]
        lhs = Xj.T @ Xj + ridge * np.eye(n - 1)
        rhs = Xj.T @ yj + ridge * rho * sj
        B_ref[keep, j] = np.linalg.solve(lhs, rhs)
    assert np.allclose(B, B_ref, atol=1e-10)

    S_i, has_i = ctx.extra["item_embeddings"]["qwen"]
    pr = build_semantic_prior(S_i, has_i, ctx.items, top_k=3)
    assert np.allclose(pr[:, -1], 0.0)
    col_sums = pr.sum(axis=0)
    assert np.all((np.abs(col_sums - 1.0) < 1e-10) | (col_sums == 0.0))

    m0 = EASE(ridge=5.0, half_life_days=90.0, rho=0.0, store_float64=True).fit(ctx, seed=0)
    m_sem = EASE(ridge=5.0, half_life_days=90.0, rho=0.2, prior_k=3, store_float64=True).fit(ctx, seed=0)
    assert not np.allclose(m0.B, m_sem.B)
    assert np.any(m_sem.B[:, -1] != 0.0)

    m_sem.save_artifact(tmp_path)
    B_mmap = np.load(tmp_path / "ease_B.npy", mmap_mode="r")
    assert B_mmap.shape == m_sem.B.shape
    sb = EASE.score_sandbox([0, 2], B_mmap)
    assert sb[0] == -np.inf and sb[2] == -np.inf
    assert np.all(np.isfinite(np.delete(sb, [0, 2])))


def test_sasrec_time_equivalence_and_timestamp_sensitivity() -> None:
    ctx = _toy_ctx()
    base_params = dict(
        dim=16,
        max_len=8,
        blocks=1,
        heads=2,
        dropout=0.0,
        lr=0.005,
        l2=0.0,
        batch_size=8,
        epochs=2,
        eval_every=1,
        min_epochs=1,
        patience_epochs=2,
        device="cpu",
    )
    m_base = SASRec(**base_params).fit(ctx, seed=17)
    m_inf = SASRec(**base_params, time_half_life_days=float("inf")).fit(ctx, seed=17)
    m_inf.net.load_state_dict(m_base.net.state_dict())
    m_base.net.eval()
    m_inf.net.eval()
    rows = np.arange(len(ctx.users))
    assert np.allclose(m_base.score(rows), m_inf.score(rows), atol=1e-6)

    m_td = SASRec(**base_params, time_half_life_days=30.0).fit(ctx, seed=17)
    m_td.net.eval()
    sc1 = m_td.score(rows)
    assert np.all(np.isfinite(sc1))
    m_td.score_ts[0, -4:-2] -= 300.0 * 86400.0
    sc2 = m_td.score(rows)
    assert not np.allclose(sc1[0], sc2[0])
    m_td.score_seqs[1, :-1] = 0
    m_td.score_ts[1, :-1] = 0.0
    assert np.all(np.isfinite(m_td.score(np.array([1]))))


def test_ssm_cosine_sampling_edge_cases_and_bounds() -> None:
    R = sp.csr_matrix(
        np.array(
            [
                [1, 1, 1, 1],
                [1, 1, 1, 0],
                [1, 0, 0, 0],
            ],
            dtype=np.float32,
        )
    )
    neg, valid = sample_negatives_without_replacement(R, np.array([0, 1, 2]), k=8, rng=np.random.default_rng(0))
    assert not valid[0].any()
    assert valid[1].sum() == 1 and neg[1, 0] == 3
    assert valid[2].sum() == 3 and set(neg[2, :3].tolist()) == {1, 2, 3}

    pl = torch.tensor([0.5, 0.4, 0.3], requires_grad=True)
    nl = torch.zeros((3, 8), requires_grad=True)
    loss = ssm_objective(pl, nl, torch.from_numpy(valid), tau=0.1, reg_tensors=[], reg=0.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.all(torch.isfinite(pl.grad))

    ctx = _toy_ctx()
    m = LightGCN(
        layers=1,
        dim=16,
        batch_size=16,
        epochs=2,
        eval_every=1,
        min_epochs=1,
        patience_epochs=2,
        lr=0.01,
        reg=1e-4,
        device="cpu",
        score_mode="cosine",
        loss_mode="ssm",
        ssm_negatives=4,
        ssm_tau=0.1,
    ).fit(ctx, seed=17)
    sc = m.score(np.arange(len(ctx.users)))
    assert np.all(np.isfinite(sc)) and sc.min() >= -1.0001 and sc.max() <= 1.0001


def test_rlmrec_modes_alpharec_and_roundtrip(tmp_path: Path) -> None:
    ctx = _toy_ctx()
    common = dict(
        layers=1,
        dim=16,
        batch_size=16,
        epochs=2,
        eval_every=1,
        min_epochs=1,
        patience_epochs=2,
        lr=0.01,
        reg=1e-4,
        device="cpu",
        score_mode="cosine",
        loss_mode="ssm",
        ssm_negatives=4,
        ssm_tau=0.1,
    )

    g_base = LightGCN(**common).fit(ctx, seed=17)
    r_zero = ProfileLightGCN(
        **common, fusion="align", align_mode="item_only", profile_source="items", align_lambda=0.0, align_tau=0.1
    ).fit(ctx, seed=17)
    rows = np.arange(len(ctx.users))
    assert np.allclose(g_base.score(rows), r_zero.score(rows), atol=1e-7)

    r_ui = ProfileLightGCN(
        **common,
        fusion="align",
        align_mode="user_item",
        profile_source="items",
        align_lambda=0.1,
        align_tau=0.1,
        user_half_life_days=90.0,
    ).fit(ctx, seed=17)
    assert hasattr(r_ui.net, "proj_i") and hasattr(r_ui.net, "proj_u")
    assert np.all(np.isfinite(r_ui.score(rows)))

    ar = ProfileLightGCN(**common, fusion="alpharec", profile_source="items", item_source="qwen").fit(ctx, seed=17)
    assert ar.net.emb is None
    assert all("emb" not in name for name, _ in ar.net.named_parameters())
    sc_before = ar.score(rows)
    ckpt = tmp_path / "alpharec.pt"
    torch.save(ar.net.state_dict(), ckpt)

    ar2 = ProfileLightGCN(**common, fusion="alpharec", profile_source="items", item_source="qwen")
    ar2.device = torch.device("cpu")
    ar2._setup(ctx, np.random.default_rng(17))
    ar2.net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    ar2.net.eval()
    assert np.allclose(sc_before, ar2.score(rows), atol=1e-7)


def test_candidate_fusion_twin_top20_identity_and_edge_cases() -> None:
    rng = np.random.default_rng(123)
    B, n_items = 5, 30
    seen = np.zeros((B, n_items), dtype=bool)
    seen[:, :3] = True
    knn = rng.uniform(0.0, 2.0, size=(B, n_items))
    knn[0, :] = 0.0
    seq = rng.standard_normal((B, n_items))
    base = 0.25 * knn + 0.75 * seq
    sem = rng.standard_normal((B, n_items))
    sem[1, :] = 1.0

    cand = build_candidate_mask(knn, seq, base, seen, top_knn=10, top_seq=10, top_base=20)
    top_base = top_k_from_scores(base, seen, k=20)
    for mode in ("rrf", "zscore"):
        twin = fuse_candidates(base, sem, cand, alpha=0.0, mode=mode)
        top_twin = top_k_from_scores(twin, seen, k=20)
        assert np.array_equal(top_twin, top_base)
        fused = fuse_candidates(base, sem, cand, alpha=0.1, mode=mode)
        assert np.all(np.isfinite(fused[cand]))

    empty_cand = np.zeros((1, n_items), dtype=bool)
    assert np.all(np.isneginf(fuse_candidates(base[:1], sem[:1], empty_cand, alpha=0.1, mode="rrf")))


def test_semantic_features_future_invariance_and_positive_control() -> None:
    ctx = _toy_ctx()
    S_i, has_i = ctx.extra["item_embeddings"]["qwen"]
    p1, h1 = build_basket_user_profiles(ctx, S_i, has_i, half_life_days=90.0)
    pr1 = build_semantic_prior(S_i, has_i, ctx.items, top_k=3)
    sh1, _ = shuffle_within_popularity_strata(ctx, S_i, has_i, shuffle_seed=12345)

    future_rows = pd.DataFrame(
        [
            {"user": "u0", "product_id": 100, "purchased_at": ctx.cutoff, "created_at": ctx.cutoff, "rating": 5, "content": ""},
            {
                "user": "u1",
                "product_id": 101,
                "purchased_at": ctx.cutoff + 86400.0,
                "created_at": ctx.cutoff + 86400.0,
                "rating": 5,
                "content": "",
            },
        ]
    )
    ctx_fut = Context(
        R=ctx.R,
        fit_df=pd.concat([ctx.fit_df, future_rows], ignore_index=True),
        users=ctx.users,
        items=ctx.items,
        cutoff=ctx.cutoff,
        extra=ctx.extra,
    )
    p2, h2 = build_basket_user_profiles(ctx_fut, S_i, has_i, half_life_days=90.0)
    pr2 = build_semantic_prior(S_i, has_i, ctx_fut.items, top_k=3)
    sh2, _ = shuffle_within_popularity_strata(ctx_fut, S_i, has_i, shuffle_seed=12345)
    assert np.array_equal(p1, p2) and np.array_equal(h1, h2)
    assert np.array_equal(pr1, pr2) and np.array_equal(sh1, sh2)

    mod_df = ctx.fit_df.copy()
    mod_df.loc[mod_df["user"] == "u0", "purchased_at"] -= 200.0 * 86400.0
    mod_df.loc[mod_df.index[0], "purchased_at"] = ctx.cutoff - 86400.0
    ctx_past = Context(R=ctx.R, fit_df=mod_df, users=ctx.users, items=ctx.items, cutoff=ctx.cutoff, extra=ctx.extra)
    p3, _ = build_basket_user_profiles(ctx_past, S_i, has_i, half_life_days=90.0)
    assert not np.allclose(p1[0], p3[0])
