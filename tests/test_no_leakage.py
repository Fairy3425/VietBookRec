"""Temporal anti-leakage guards for dataset construction and phase splitting.

Part 1 tests the split logic on a small hand-built table (always runs).
Part 2 checks the real built dataset in data/processed (skipped until `python -m vbr.data.build` has run).
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbr.data.build import (
    available_reviews,
    build,
    history_before,
    interactions_from_reviews,
    k_core,
    phase_bounds,
    phase_data,
    phase_users_items,
    targets_in_window,
)


# --------------------------------------------------------------------------- part 1: logic on toy data
def toy_reviews() -> pd.DataFrame:
    rows = []
    rid = 0
    # 6 users x 6 items, every user buys every item at day (user + item); one duplicate purchase
    for u in range(6):
        for i in range(6):
            rid += 1
            t = float(u + i) * 86400
            rows.append({"review_id": rid, "user": f"u{u}", "product_id": i, "purchased_at": t,
                         "created_at": t + 3 * 86400})
    rows.append({"review_id": 999, "user": "u0", "product_id": 0, "purchased_at": 99 * 86400.0,
                 "created_at": 100 * 86400.0})
    rows.append({"review_id": 1000, "user": None, "product_id": 1, "purchased_at": 1.0, "created_at": 2.0})
    rows.append({"review_id": 1001, "user": "u1", "product_id": 2, "purchased_at": np.nan, "created_at": 2.0})
    return pd.DataFrame(rows)


def test_interactions_keep_earliest_purchase_and_drop_missing():
    inter = interactions_from_reviews(toy_reviews())
    assert len(inter) == 36
    assert inter.loc[(inter.user == "u0") & (inter.product_id == 0), "purchased_at"].item() == 0.0
    assert inter["user"].notna().all() and inter["purchased_at"].notna().all()


def test_k_core_property():
    df = pd.DataFrame({"user": list("aaabbbccd"), "product_id": [1, 2, 3, 1, 2, 3, 1, 2, 9]})
    core = k_core(df, 2)
    assert (core["user"].value_counts() >= 2).all() and (core["product_id"].value_counts() >= 2).all()
    assert "d" not in set(core["user"]) and 9 not in set(core["product_id"])


def test_split_core_uses_train_only_and_targets_exclude_history():
    inter = interactions_from_reviews(toy_reviews())
    df, info = build(inter, 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    assert (df.loc[df["split"] == "train", "purchased_at"] < info.t_val).all()
    assert (df.loc[df["split"] == "val", "purchased_at"] >= info.t_val).all()
    assert (df.loc[df["split"] == "test", "purchased_at"] >= info.t_test).all()
    # each phase core only uses purchases before its cutoff, and every core user/item has >= k of them
    for phase, cut in (("val", info.t_val), ("test", info.t_test)):
        core = df[df[f"core_{phase}"]]
        assert (core["purchased_at"] < cut).all()
        assert (core["user"].value_counts() >= info.k).all()
        assert (core["product_id"].value_counts() >= info.k).all()
    for u, t in targets_in_window(df, info.t_test, np.inf).items():
        hist = set(history_before(df[df.user == u], info.t_test)["product_id"])
        assert not hist & set(t)


def test_phase_cores_never_see_the_future():
    """Cohort/catalog of a phase must not change when everything after its cutoff is removed."""
    inter = interactions_from_reviews(toy_reviews())
    df, info = build(inter, 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    for phase, cut in (("val", info.t_val), ("test", info.t_test)):
        past = inter[inter["purchased_at"] < cut]
        expected = k_core(past, info.k)
        users, items = phase_users_items(df, phase)
        assert set(users) == set(expected["user"]) and set(items) == set(expected["product_id"])
    uv, iv = phase_users_items(df, "val")
    ut, it = phase_users_items(df, "test")
    assert set(uv) <= set(ut) and set(iv) <= set(it)  # k-cores grow monotonically


def test_out_of_catalog_targets_are_kept_and_never_trained_on():
    inter = interactions_from_reviews(toy_reviews())
    new_book = pd.DataFrame([{"review_id": 5000, "user": "u0", "product_id": 77, "purchased_at": 50 * 86400.0,
                              "created_at": 51 * 86400.0}])
    df, info = build(pd.concat([inter, new_book], ignore_index=True), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    fit_val, targets_val = phase_data(df, info, "val")
    fit_test, targets_test = phase_data(df, info, "test")
    assert 77 not in set(fit_val["product_id"]) | set(fit_test["product_id"])  # never in the training data
    assert 77 in set(targets_test.get("u0", []))  # but still a target -> counted as a miss
    assert (fit_test["purchased_at"] < info.t_test).all() and (fit_val["purchased_at"] < info.t_val).all()


def test_same_timestamp_basket_never_split():
    inter = pd.DataFrame({"user": ["a"] * 4, "product_id": [1, 2, 3, 4], "review_id": [1, 2, 3, 4],
                          "purchased_at": [1.0, 5.0, 5.0, 9.0], "created_at": [2.0, 6.0, 6.0, 10.0]})
    df, info = build(pd.concat([inter] * 1), 0.5, 0.9, k_pref=1, k_fb=1, min_users=1)
    assert df.groupby(["user", "basket"])["split"].nunique().max() == 1


def test_available_reviews_respects_creation_time():
    r = pd.DataFrame({"purchased_at": [1.0, 1.0, 5.0], "created_at": [2.0, 7.0, 6.0]})
    got = available_reviews(r, 6.0)
    assert len(got) == 1 and got["created_at"].item() == 2.0  # review written at t=7 is not yet visible


def test_target_horizon_caps_windows_and_gap_is_history_only():
    inter = interactions_from_reviews(toy_reviews())
    df, info = build(inter, 0.5, 0.7, k_pref=1, k_fb=1, min_users=1, horizon_days=1)
    assert info.val_end == min(info.t_test, info.t_val + 86400) and info.test_end == info.t_test + 86400
    _, tv = phase_data(df, info, "val")
    fit_t, tt = phase_data(df, info, "test")
    for targets, lo, hi in ((tv, info.t_val, info.val_end), (tt, info.t_test, info.test_end)):
        for u, items in targets.items():
            rows = df[(df.user == u) & df.product_id.isin(items)]
            assert rows["purchased_at"].between(lo, hi, inclusive="left").all()
    assert (fit_t["purchased_at"] < info.t_test).all()
    assert set(df["split"]) <= {"train", "val", "gap", "test", "after_test"}
    assert (df.loc[df.split == "after_test", "purchased_at"] >= info.test_end).all()


# --------------------------------------------------------------------------- part 2: the real dataset
PROC = Path(os.environ.get("VBR_PROCESSED", "data/processed"))  # override only for dry runs
needs_data = pytest.mark.skipif(not (PROC / "split.json").exists(), reason="dataset not built yet")


@pytest.fixture(scope="module")
def real():
    split = json.loads((PROC / "split.json").read_text(encoding="utf-8"))
    return pd.read_parquet(PROC / "interactions.parquet"), split


@needs_data
def test_real_split_boundaries(real):
    df, s = real
    assert (df.loc[df.split == "train", "purchased_at"] < s["t_val"]).all()
    val_end = s.get("val_end") or s["t_test"]
    test_end = s.get("test_end") or np.inf
    assert df.loc[df.split == "val", "purchased_at"].between(s["t_val"], val_end, inclusive="left").all()
    assert df.loc[df.split == "test", "purchased_at"].between(s["t_test"], test_end, inclusive="left").all()
    assert (df.loc[df.split == "after_test", "purchased_at"] >= test_end).all()


@needs_data
def test_real_phase_cores_use_only_the_past(real):
    df, s = real
    for phase, cut in (("val", s["t_val"]), ("test", s["t_test"])):
        core = df[df[f"core_{phase}"]]
        assert (core["purchased_at"] < cut).all()
        assert (core["user"].value_counts() >= s["k"]).all() and (core["product_id"].value_counts() >= s["k"]).all()
        assert set(df.loc[df[f"cohort_{phase}"], "user"]) == set(core["user"])  # cohort = core users
        assert set(df.loc[df[f"in_catalog_{phase}"], "product_id"]) == set(core["product_id"])  # catalog = core items
    phases = [p for p in ("val", "test", "test2") if f"cohort_{p}" in df]
    cohorts = [set(df.loc[df[f"cohort_{p}"], "user"]) for p in phases]
    assert set(df["user"]) == set().union(*cohorts)  # every kept row belongs to some phase cohort
    assert all(a <= b for a, b in zip(cohorts, cohorts[1:], strict=False))  # k-cores grow monotonically


@needs_data
def test_real_baskets_not_split_and_one_row_per_pair(real):
    df, _ = real
    assert df.groupby(["user", "basket"])["split"].nunique().max() == 1
    assert not df.duplicated(["user", "product_id"]).any()
    assert df["purchase_time_source"].eq("created_by.purchased_at").all()


@needs_data
def test_real_features_at_cutoff_only_use_past_reviews(real):
    df, s = real
    for t in (s["t_val"], s["t_test"]):
        feats = available_reviews(df, t)
        assert (feats["created_at"] < t).all() and (feats["purchased_at"] < t).all()


# --------------------------------------------------------------------------- second test window
def test_second_test_window_is_as_strict_as_the_others():
    inter = interactions_from_reviews(toy_reviews())
    df, info = build(inter, 0.4, 0.6, k_pref=1, k_fb=1, min_users=1, horizon_days=1, second_test=True)
    assert info.t_test2 == info.test_end and info.test2_end == info.test_end + 86400
    assert info.phases == ("val", "test", "test2")
    assert set(df["split"]) <= {"train", "val", "gap", "test", "test2", "after_test"}
    assert df.loc[df.split == "test2", "purchased_at"].between(info.t_test2, info.test2_end, inclusive="left").all()
    for phase in info.phases:
        cut, end = phase_bounds(info, phase)
        fit, targets = phase_data(df, info, phase)
        assert (fit["purchased_at"] < cut).all()
        expected = k_core(inter[inter["purchased_at"] < cut], info.k)
        users, items = phase_users_items(df, phase)
        assert set(users) == set(expected["user"]) and set(items) == set(expected["product_id"])
        for u, t in targets.items():
            assert not set(history_before(df[df.user == u], cut)["product_id"]) & set(t)
            rows = df[(df.user == u) & df.product_id.isin(t)]
            assert rows["purchased_at"].between(cut, end, inclusive="left").all()
    assert df.groupby(["user", "basket"])["split"].nunique().max() == 1


def test_no_second_window_unless_configured():
    df, info = build(interactions_from_reviews(toy_reviews()), 0.6, 0.8, k_pref=2, k_fb=1, min_users=1)
    assert info.phases == ("val", "test") and "core_test2" not in df
    with pytest.raises(ValueError):
        phase_bounds(info, "test2")
    with pytest.raises(ValueError):
        phase_users_items(df, "test2")


def test_runner_refuses_test_windows_while_protocol_is_draft(tmp_path, monkeypatch):
    from vbr import run

    draft = tmp_path / "PROTOCOL.md"
    draft.write_text("# PROTOCOL\n\n> **Status: DRAFT**\n", encoding="utf-8")
    locked = tmp_path / "LOCKED.md"
    locked.write_text("# PROTOCOL\n\n> **Status: LOCKED**\n", encoding="utf-8")
    assert not run.protocol_locked(draft) and run.protocol_locked(locked)
    monkeypatch.chdir(tmp_path)
    assert not run.protocol_locked()
    for phase in ("test", "test2"):
        with pytest.raises(SystemExit, match="not locked"):
            run.main(
                ["--model", "user-knn", "--phase", phase, "--campaign", "never_written", "--processed", str(tmp_path)]
            )
    assert not (tmp_path / "runs" / "never_written").exists()


@needs_data
def test_real_second_window(real):
    df, s = real
    if s.get("t_test2") is None:
        pytest.skip("dataset built without the second test window")
    assert s["t_test2"] == s["test_end"]
    assert df.loc[df.split == "test2", "purchased_at"].between(s["t_test2"], s["test2_end"], inclusive="left").all()
    assert (df.loc[df.split == "after_test", "purchased_at"] >= s["test2_end"]).all()
    core = df[df["core_test2"]]
    assert (core["purchased_at"] < s["t_test2"]).all()
    assert (core["user"].value_counts() >= s["k"]).all() and (core["product_id"].value_counts() >= s["k"]).all()
    assert set(df.loc[df["cohort_test2"], "user"]) == set(core["user"])
    assert set(df.loc[df["in_catalog_test2"], "product_id"]) == set(core["product_id"])
    feats = available_reviews(df, s["t_test2"])
    assert (feats["created_at"] < s["t_test2"]).all() and (feats["purchased_at"] < s["t_test2"]).all()


@needs_data
def test_real_targets_never_in_history(real):
    """For every built phase: no target is a book the user bought before the cutoff."""
    df, s = real
    for phase, cut in (("val", s["t_val"]), ("test", s["t_test"]), ("test2", s.get("t_test2"))):
        if cut is None:
            continue
        cohort = df[df[f"cohort_{phase}"]]
        hist = cohort[cohort["purchased_at"] < cut][["user", "product_id"]]
        end = {"val": s["val_end"], "test": s["test_end"], "test2": s.get("test2_end")}[phase]
        win = cohort[(cohort["purchased_at"] >= cut) & (cohort["purchased_at"] < end)][["user", "product_id"]]
        assert len(win.merge(hist, on=["user", "product_id"])) == 0  # one row per pair, so a target can't be seen
