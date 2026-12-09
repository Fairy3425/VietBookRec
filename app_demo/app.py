"""VietBookRec Interactive Demo (Streamlit).

Run from the repository root:
  python -m streamlit run app_demo/app.py

Tabs:
  1) Model Comparison: side-by-side Top-10 recommendations.
  2) Interactive Book Sandbox: pick 2-5 Vietnamese books and score via Semantic EASE.
  3) Benchmark Results: holdout leaderboard (`test` & `test2`) and paired statistical tests.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from app_demo.holdout_guard import (
        available_ease_snapshots as _available_ease_snapshots,
    )
    from app_demo.holdout_guard import (
        available_phases as _available_phases,
    )
    from app_demo.holdout_guard import (
        holdout_released as _holdout_released,
    )
    from app_demo.holdout_guard import (
        read_final_tables_if_released as _read_final_tables_if_released,
    )
except ModuleNotFoundError:
    from holdout_guard import (
        available_ease_snapshots as _available_ease_snapshots,
    )
    from holdout_guard import (
        available_phases as _available_phases,
    )
    from holdout_guard import (
        holdout_released as _holdout_released,
    )
    from holdout_guard import (
        read_final_tables_if_released as _read_final_tables_if_released,
    )
from vbr.data.build import SplitInfo, phase_data
from vbr.eval.metrics import decompose_ndcg, top_k_from_scores
from vbr.features.profiles import ENCODER_REVISION, profile_cache_path, profile_version
from vbr.models.catalog import public_display_name
from vbr.models.ease import EASE
from vbr.protocol import protocol_locked

PROCESSED, RUNS, FEATURES, RESULTS = Path("data/processed"), Path("runs"), Path("data/features"), Path("results")
HOLDOUT_DIR = RUNS / "holdout"
VAL_DIR = RUNS / "val"
PHONE, EMAIL = re.compile(r"(?<!\d)0\d{9}(?!\d)"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")

st.set_page_config(page_title="VietBookRec Demo", layout="wide")


def mask(text: object) -> str:
    return EMAIL.sub("[email]", PHONE.sub("[phone]", str(text or "")))


def display_name(slug: str) -> str:
    return public_display_name(slug, lang="en")


def available_phases() -> list[str]:
    return _available_phases(RUNS)


def available_ease_snapshots() -> dict[str, Path]:
    return _available_ease_snapshots(RUNS)


@st.cache_data(show_spinner="Loading evaluation phase data...")
def load_phase(phase: str) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, float]:
    s = json.loads((PROCESSED / "split.json").read_text(encoding="utf-8"))
    info = SplitInfo(
        s["t_val"],
        s["t_test"],
        s["k"],
        s.get("val_end") or np.inf,
        s.get("test_end") or np.inf,
        s.get("t_test2"),
        s.get("test2_end"),
    )
    df = pd.read_parquet(PROCESSED / "interactions.parquet")
    fit, targets = phase_data(df, info, phase)
    cutoff = info.t_val if phase == "val" else (info.t_test if phase == "test" else float(info.t_test2))
    items = pd.read_parquet(PROCESSED / "items.parquet", columns=["product_id", "name", "authors", "category_path"])
    return fit.reset_index(drop=True), targets, items.drop_duplicates("product_id").set_index("product_id"), cutoff


@st.cache_data(show_spinner="Loading LLM item profiles...")
def load_item_profiles() -> dict[int, str]:
    p = profile_cache_path(FEATURES)
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["product_id", "profile"]).drop_duplicates("product_id")
    return dict(zip(df["product_id"].astype(int), df["profile"].fillna("").astype(str), strict=True))


@st.cache_data(show_spinner="Loading saved model predictions...")
def load_models(phase: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if phase == "val":
        if not VAL_DIR.exists():
            return out
        for trials in sorted(VAL_DIR.glob("*/val_trials.csv")):
            t = pd.read_csv(trials)
            if "is_selected" not in t or not t["is_selected"].any():
                continue
            trial_name = f"trial_{int(t.loc[t['is_selected'], 'trial'].iloc[0]):02d}"
            d = trials.parent / "val" / trial_name
            if not (d / "topk.npy").exists():
                continue
            per = pd.read_parquet(d / "per_user.parquet")
            out[trials.parent.name] = {
                "seed": f"{trial_name} (seed_17)",
                "top": np.load(d / "topk.npy"),
                "users": pd.Index(per["user"]),
                "ndcg": per.set_index("user")["NDCG@20"],
            }
    else:
        if not _holdout_released(RUNS) or not HOLDOUT_DIR.exists():
            return out
        for mdir in sorted(HOLDOUT_DIR.iterdir()):
            if not mdir.is_dir():
                continue
            pdir = mdir / phase
            seeds = sorted(pdir.glob("seed_*/topk.npy")) if pdir.exists() else []
            if not seeds:
                continue
            seed_dirs = [s.parent for s in seeds]
            d = next((sd for sd in seed_dirs if sd.name == "seed_17"), seed_dirs[0])
            per = pd.read_parquet(d / "per_user.parquet")
            out[mdir.name] = {
                "seed": d.name,
                "all_seeds": [sd.name for sd in seed_dirs],
                "top": np.load(d / "topk.npy"),
                "users": pd.Index(per["user"]),
                "ndcg": per.set_index("user")["NDCG@20"],
            }
    return out


@st.cache_data(show_spinner="Loading benchmark summary...")
def load_final_tables(_released: bool) -> tuple[pd.DataFrame | None, dict | None]:
    if not _released:
        return None, None
    return _read_final_tables_if_released(RUNS, results_dir=RESULTS)


@st.cache_resource(show_spinner="Opening Semantic EASE matrix (mmap)...")
def load_ease_mmap(ease_dir_str: str) -> tuple[np.ndarray, list[int]]:
    ease_dir = Path(ease_dir_str)
    B_mmap = np.load(ease_dir / "ease_B.npy", mmap_mode="r")
    ease_items = [int(x) for x in json.loads((ease_dir / "ease_meta.json").read_text(encoding="utf-8"))["items"]]
    return B_mmap, ease_items


@st.cache_resource(show_spinner="Loading bge-m3 embeddings...")
def load_bge_embeddings() -> tuple[np.ndarray | None, list[int]]:
    emb_path = FEATURES / f"emb_items_{ENCODER_REVISION[:7]}-{profile_version()}.npz"
    if not emb_path.exists():
        return None, []
    z = np.load(emb_path, allow_pickle=False)
    emb_mat = z["emb"].astype(np.float32)
    norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
    emb_mat = np.where(norms > 1e-12, emb_mat / np.maximum(norms, 1e-12), 0.0)
    emb_items = [int(k) for k in z["keys"].tolist()]
    return emb_mat, emb_items


def book_name(items: pd.DataFrame, pid: int) -> str:
    if pid < 0:
        return "(no candidate)"
    return str(items["name"].get(pid, f"#{pid}"))


def _contrast_df(section: dict, is_confirmatory: bool) -> pd.DataFrame:
    rows = []
    for c in section.values():
        p = c["pooled"]
        p_val = c.get("p_holm", p["p_value"]) if is_confirmatory else p["p_value"]
        p_str = "< 0.0001" if p_val == 0.0 else f"{p_val:.4f}"
        verdict = p.get("verdict_holm", p["verdict"]) if is_confirmatory else p["verdict"]
        row = {
            "Contrast": f"{display_name(c['a'])} − {display_name(c['b'])}",
            "test Δ": c["test"]["delta"],
            "test2 Δ": c["test2"]["delta"],
            "Pooled Δ": p["delta"],
            "CI 95% Low": p["ci95_low"],
            "CI 95% High": p["ci95_high"],
            "p_Holm" if is_confirmatory else "p (bootstrap)": p_str,
            "Verdict": verdict,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _render_benchmark(final_df: pd.DataFrame, final_report: dict) -> None:
    st.subheader("Holdout Benchmark Results (test & test2 — 18 Models, 6,094 Unique Users)")
    st.caption(
        "Seed-averaged full-catalog metrics loaded directly from `results/summary_test_test2.csv` "
        "and `results/final_test_test2.json`."
    )

    view_df = final_df.copy()
    if "display_en" not in view_df.columns and "slug" in view_df.columns:
        view_df.insert(0, "display_en", view_df["slug"].map(display_name))
    view_df = view_df.rename(columns={"display_en": "Model", "slug": "Slug"})
    show_cols = [
        "Model",
        "Slug",
        "n_seeds",
        "test_NDCG@20_mean",
        "test_NDCG@20_sd",
        "test_Recall@20_mean",
        "test_Coverage@20_mean",
        "test2_NDCG@20_mean",
        "test2_NDCG@20_sd",
        "test2_Recall@20_mean",
        "test2_Coverage@20_mean",
    ]
    show_cols = [c for c in show_cols if c in view_df.columns]
    st.dataframe(view_df[show_cols].round(5), hide_index=True, use_container_width=True)

    chart_df = pd.melt(
        view_df[["Model", "test_NDCG@20_mean", "test2_NDCG@20_mean"]],
        id_vars="Model",
        var_name="Window",
        value_name="NDCG@20",
    )
    chart_df["Window"] = chart_df["Window"].map({"test_NDCG@20_mean": "test", "test2_NDCG@20_mean": "test2"})
    bars = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("NDCG@20:Q"),
            y=alt.Y("Model:N", sort="-x", title=None),
            color="Window:N",
            yOffset="Window:N",
        )
    )
    st.altair_chart(bars, use_container_width=True)

    st.subheader("Paired Statistical Comparisons (User-Clustered Bootstrap + Holm Correction)")
    metric_tab = st.radio("Metric", ["NDCG@20", "Recall@20"], horizontal=True)
    fam_data = final_report["families"][metric_tab]
    st.markdown("**Temporal Decay Family**")
    st.dataframe(_contrast_df(fam_data["time"], True).round(5), hide_index=True, use_container_width=True)
    st.markdown("**Semantic Representation Family**")
    st.dataframe(_contrast_df(fam_data["semantic"], True).round(5), hide_index=True, use_container_width=True)

    with st.expander("Additional Ablation & Comparison Contrasts", expanded=False):
        st.dataframe(_contrast_df(fam_data["exploratory"], False).round(5), hide_index=True, use_container_width=True)


@st.cache_resource(show_spinner="Initializing synthetic CPU demo fixture...")
def _load_public_synthetic_bundle() -> tuple[object, dict[str, np.ndarray], list[str], dict[str, np.ndarray], np.ndarray]:
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.quickstart_cpu import SYNTHETIC_TITLES, build_synthetic_fixture

    from vbr.models import REGISTRY
    from vbr.models.catalog import resolve_model_name

    ctx, targets = build_synthetic_fixture()
    eval_idx = np.arange(len(ctx.users))
    seen_mask = ctx.R[eval_idx].toarray() > 0
    tops: dict[str, np.ndarray] = {}
    ease_B = np.zeros((len(ctx.items), len(ctx.items)), dtype=np.float64)
    specs = [
        ("UserKNN", "user-knn", {"k": 20, "shrinkage": 5.0, "idf": True}),
        (
            "Time-Weighted UserKNN",
            "time-weighted-user-knn",
            {"k": 20, "shrinkage": 5.0, "idf": True, "half_life_sim": 180.0, "half_life_nb": 90.0},
        ),
        (
            "Semantic EASE",
            "semantic-ease",
            {"ridge": 10.0, "half_life_days": 90.0, "rho": 0.2, "prior_k": 10, "item_source": "qwen"},
        ),
    ]
    for label, slug, params in specs:
        m = REGISTRY[resolve_model_name(slug)](**params).fit(ctx, seed=17)
        top_pos = top_k_from_scores(m.score(eval_idx), seen_mask, k=10)
        tops[label] = np.where(top_pos >= 0, ctx.items[np.maximum(top_pos, 0)], -1)
        if slug == "semantic-ease":
            ease_B = np.asarray(m.B, dtype=np.float64)
    return ctx, targets, SYNTHETIC_TITLES, tops, ease_B


def _render_public_demo() -> None:
    st.info(
        "**Interactive Public Mode:** Tabs 1 & 2 run live on CPU using a built-in synthetic Vietnamese book catalog "
        "(no raw data or GPU required). Tab 3 displays the full holdout benchmark results from `results/`."
    )
    ctx, _targets, titles, tops, ease_B = _load_public_synthetic_bundle()
    t1, t2, t3 = st.tabs(
        [
            "1 · Model Comparison",
            "2 · Interactive Book Sandbox",
            "3 · Benchmark Results",
        ]
    )
    with t1:
        u = st.selectbox("Select sample user", list(ctx.users[:20]))
        u_idx = int(np.where(ctx.users == u)[0][0])
        hist_items = ctx.items[ctx.R[u_idx].indices]
        st.markdown("**Purchase history before cutoff:** " + ", ".join(titles[int(p) - 1000] for p in hist_items))
        cols = st.columns(len(tops))
        for col, (label, top_mat) in zip(cols, tops.items(), strict=True):
            col.markdown(f"**{label}**")
            for r, pid in enumerate(top_mat[u_idx][:5], 1):
                col.markdown(f"{r}. {titles[int(pid) - 1000]}")
    with t2:
        st.caption("Instant CPU scoring with **Semantic EASE** over the sample Vietnamese book catalog.")
        picks = st.multiselect(
            "Pick 2–5 books you enjoy",
            list(range(len(titles))),
            default=[0, 1],
            max_selections=5,
            format_func=lambda i: titles[i],
        )
        if picks:
            sc = EASE.score_sandbox(picks, ease_B)
            for rank, j in enumerate(np.argsort(-sc)[:5], 1):
                st.markdown(f"**{rank}. {titles[int(j)]}** *(score: {sc[int(j)]:.4f})*")
    with t3:
        released = _holdout_released(RUNS, results_dir=RESULTS)
        final_df, final_report = load_final_tables(released) if released else (None, None)
        if released and final_df is not None and final_report is not None:
            _render_benchmark(final_df, final_report)
        else:
            st.warning("Holdout benchmark tables require a locked `PROTOCOL.md` and `results/final_test_test2.json`.")


# --------------------------------------------------------------------------- UI
st.title("VietBookRec — Temporal & Semantic Vietnamese Book Recommendation")

if not (PROCESSED / "split.json").exists():
    _render_public_demo()
    st.stop()

with st.sidebar:
    st.header("Settings")
    phase = st.selectbox("Evaluation Phase", available_phases())
    st.caption(f"Protocol status: **{'LOCKED' if protocol_locked() else 'DRAFT (val only)'}**")

fit, targets, items, cutoff = load_phase(phase)
models = load_models(phase)
item_profiles = load_item_profiles()

st.caption(f"Phase **{phase}** · Cutoff: **{pd.to_datetime(cutoff, unit='s').date()}** · Read-only inference view.")

tab1, tab2, tab3 = st.tabs(
    [
        "1 · Model Comparison",
        "2 · Interactive Book Sandbox",
        "3 · Benchmark & ΔNDCG Decomposition",
    ]
)

# ---- TAB 1: Side-by-side comparison
with tab1:
    if not models:
        st.info("No saved model predictions found in `runs/` for this phase.")
    else:
        pref = (
            "temporal-ensemble",
            "semantic-ensemble",
            "rlmrec-ui",
            "time-weighted-user-knn",
            "semantic-ease",
            "lightgcn",
        )
        default = [m for m in pref if m in models][:2] or sorted(models)[:2]
        chosen = st.multiselect(
            "Select models to compare (up to 4)",
            sorted(models),
            default=default,
            max_selections=4,
            format_func=lambda m: f"{display_name(m)} ({models[m]['seed']})",
        )
        eval_users = pd.Index(sorted(targets))
        c1, c2, c3 = st.columns([2, 2, 1])
        sort_by = "random (seed 0)"
        if len(chosen) >= 2:
            sort_by = c1.selectbox(
                "Sort users by",
                [
                    "random (seed 0)",
                    f"ΔNDCG {display_name(chosen[1])} − {display_name(chosen[0])} desc",
                    f"ΔNDCG {display_name(chosen[1])} − {display_name(chosen[0])} asc",
                ],
            )
        if sort_by.startswith("ΔNDCG") and len(chosen) >= 2:
            a, b = models[chosen[1]]["ndcg"], models[chosen[0]]["ndcg"]
            d = (a - b.reindex(a.index)).reindex(eval_users).dropna()
            pool = d.sort_values(ascending=sort_by.endswith("asc")).index
        else:
            pool = eval_users[np.random.default_rng(0).permutation(len(eval_users))]

        user = c2.selectbox("User (hashed ID)", list(pool[:200]))
        show_targets = c3.toggle("Show future purchases", value=False)
        tgt = set(targets[user].tolist())

        h = fit[fit["user"] == user].sort_values("purchased_at")
        st.markdown(f"**{len(h)} purchases before cutoff** · {len(tgt)} purchases in the 180-day target window")
        hist = pd.DataFrame(
            {
                "Date": pd.to_datetime(h["purchased_at"], unit="s").dt.date,
                "Book": [book_name(items, int(p)) for p in h["product_id"]],
                "Category": [str(items["category_path"].get(int(p), ""))[-45:] for p in h["product_id"]],
                "Rating": h["rating"],
                "Review": h["content"].map(mask).str[:120],
            }
        )
        st.dataframe(hist, hide_index=True, use_container_width=True)

        st.subheader("Top-10 Recommendations")
        cols = st.columns(max(1, len(chosen)))
        for col, m in zip(cols, chosen, strict=False):
            info = models[m]
            if user not in info["users"]:
                col.warning(f"{display_name(m)}: user not in evaluation cohort")
                continue
            top = info["top"][info["users"].get_loc(user)][:10]
            hits = sum(int(p) in tgt for p in top if int(p) >= 0)
            seed_tag = f"`{info['seed']}`"
            hdr = f"**{display_name(m)}** ({seed_tag})" + (
                f"  \nNDCG@20 = {info['ndcg'][user]:.3f} · hits {hits}/10" if show_targets else ""
            )
            col.markdown(hdr)
            for r, p in enumerate(top):
                pid = int(p)
                hit_mark = "✅ " if (show_targets and pid in tgt) else ""
                col.markdown(f"{r + 1}. {hit_mark}{book_name(items, pid)[:65]}")
                if pid in item_profiles:
                    with col.expander("LLM Book Profile", expanded=False):
                        st.caption(item_profiles[pid])

# ---- TAB 2: Interactive Sandbox (mmap EASE / cosine bge-m3)
with tab2:
    st.subheader("Instant Recommendations from 2–5 Favorite Books")
    ease_snaps = available_ease_snapshots()
    emb_mat, emb_items = load_bge_embeddings()
    if not ease_snaps and emb_mat is None:
        st.info("No local Semantic EASE matrix or bge-m3 embeddings found.")
    else:
        modes = []
        if ease_snaps:
            modes.append("Semantic EASE (mmap)")
        if emb_mat is not None:
            modes.append("Semantic Cosine (bge-m3)")
        mcol1, mcol2 = st.columns([2, 2])
        sb_mode = mcol1.radio("Scoring Engine", modes, horizontal=True)
        use_ease = sb_mode.startswith("Semantic EASE")

        B_mmap, ease_items = None, []
        if use_ease:
            snap_keys = list(ease_snaps.keys())
            default_idx = next((i for i, k in enumerate(snap_keys) if k.startswith(f"{phase}")), 0)
            snap_label = mcol2.selectbox("Semantic EASE Snapshot", snap_keys, index=default_idx)
            B_mmap, ease_items = load_ease_mmap(str(ease_snaps[snap_label]))
            st.caption(f"Active Semantic EASE snapshot: **{snap_label}**")
        else:
            st.caption("Using `BAAI/bge-m3` dense embeddings over LLM book profiles.")

        cat_ids = ease_items if use_ease else emb_items
        id_to_pos = {pid: idx for idx, pid in enumerate(cat_ids)}
        options = [pid for pid in cat_ids if pid in items.index]

        if st.button("Load sample books"):
            st.session_state["sandbox_picks"] = options[:3]

        default_picks = [p for p in st.session_state.get("sandbox_picks", options[:2]) if p in id_to_pos]
        if not default_picks and options:
            default_picks = options[:2]
        picks = st.multiselect(
            "Select 2–5 books",
            options,
            default=default_picks,
            max_selections=5,
            format_func=lambda pid: f"{book_name(items, pid)[:75]} (#{pid})",
        )
        if picks:
            t0 = time.perf_counter()
            idxs = [id_to_pos[p] for p in picks]
            if use_ease:
                assert B_mmap is not None
                sc = EASE.score_sandbox(idxs, B_mmap)
            else:
                assert emb_mat is not None
                u_vec = emb_mat[idxs].mean(axis=0)
                u_vec /= max(float(np.linalg.norm(u_vec)), 1e-12)
                sc = (emb_mat @ u_vec).astype(np.float64)
                sc[idxs] = -np.inf
            top_idx = np.argsort(-sc)[:10]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            st.caption(f"CPU inference latency: **{elapsed_ms:.1f} ms** · Catalog size: {len(cat_ids):,} books")
            for rank, j in enumerate(top_idx, 1):
                pid = cat_ids[int(j)]
                st.markdown(f"**{rank}. {book_name(items, pid)}** *(score: {sc[int(j)]:.4f})*")
                if pid in item_profiles:
                    st.caption(item_profiles[pid])

# ---- TAB 3: Benchmark & ΔNDCG@20 Decomposition
with tab3:
    released = _holdout_released(RUNS, results_dir=RESULTS)
    final_df, final_report = load_final_tables(released) if released else (None, None)
    if released and final_df is not None and final_report is not None:
        _render_benchmark(final_df, final_report)

    if len(models) >= 2:
        st.divider()
        st.subheader(f"ΔNDCG@20 Decomposition on `{phase}`")
        d1, d2 = st.columns(2)
        m_a = d1.selectbox("Model A", sorted(models), index=0, format_func=display_name)
        m_b = d2.selectbox("Model B (reference)", sorted(models), index=min(1, len(models) - 1), format_func=display_name)
        if m_a != m_b:
            common_u = models[m_a]["users"].intersection(models[m_b]["users"])
            if len(common_u):
                ia = models[m_a]["users"].get_indexer(common_u)
                ib = models[m_b]["users"].get_indexer(common_u)
                dec = decompose_ndcg(models[m_a]["top"][ia], models[m_b]["top"][ib], [targets[u] for u in common_u])
                df_dec = pd.DataFrame(
                    [
                        {"Component": "Gained hits (+)", "Value": dec["gained"]},
                        {"Component": "Lost hits (−)", "Value": dec["lost"]},
                        {"Component": "Retained rank shift", "Value": dec["retained_shift"]},
                        {"Component": "Total ΔNDCG@20", "Value": dec["delta_total"]},
                    ]
                )
                st.dataframe(df_dec.round(5), hide_index=True)
