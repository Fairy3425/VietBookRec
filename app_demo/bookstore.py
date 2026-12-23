"""Render the illustrated Public Mode comparison."""

from __future__ import annotations

import json
from collections.abc import Callable
from html import escape
from inspect import signature
from pathlib import Path

import numpy as np
import streamlit as st

from vbr.models.base import Context

ASSETS = Path(__file__).with_name("static")
ART_WIDTH, ART_HEIGHT = 1672, 941
BASELINE, TEMPORAL = "UserKNN", "Time-Weighted UserKNN"
TIME_EASE, SEMANTIC_EASE = "Time-Weighted EASE", "Semantic EASE"
COMPARISON_MODELS = (TEMPORAL, TIME_EASE, SEMANTIC_EASE)
HALF_LIFE_CHOICES: tuple[int | None, ...] = (15, 30, 60, 90, 180, 365, None)

COVERS = json.loads(Path(__file__).with_name("book_covers.json").read_text(encoding="utf-8"))


def _art(bounds: tuple[int, int, int, int], classes: str) -> str:
    x, y, width, height = bounds
    size = f"{ART_WIDTH / width:.6%} {ART_HEIGHT / height:.6%}"
    position = f"{x / (ART_WIDTH - width):.6%} {y / (ART_HEIGHT - height):.6%}"
    return (
        f'<span class="bookstore-art {classes}" aria-hidden="true" '
        f'style="background-size:{size};background-position:{position}"></span>'
    )


def _cover(title: str) -> str:
    cover = COVERS.get(title)
    if cover is None:
        return '<span class="bookstore-cover bookstore-cover-fallback" aria-hidden="true"></span>'
    # Frame the printed cover inside the source photo without scaling it out of proportion.
    left, top, right, bottom = cover.get("crop", (0, 0, cover["width"], cover["height"]))
    width, height = right - left, bottom - top
    framing = (
        f"--cover-ratio:{width / height:.6f};--cover-image-width:{cover['width'] / width:.6%};"
        f"--cover-image-left:{-left / width:.6%};--cover-image-top:{-top / height:.6%}"
    )
    label = escape(title)
    return (
        f'<a class="bookstore-cover" href="{escape(cover["source"])}" target="_blank" rel="noopener noreferrer" '
        f'aria-label="Nguồn bìa sách {label}">'
        f'<span class="bookstore-cover-face" style="{framing}">'
        f'<img src="app/static/covers/{escape(cover["file"])}" alt="Bìa sách {label}" decoding="async">'
        '</span></a>'
    )


def render_header() -> None:
    st.html(ASSETS / "bookstore.css")
    brand = (
        '<div class="bookstore-brand notranslate" lang="vi" translate="no">'
        f'{_art((38, 6, 57, 44), "bookstore-logo")}<span>VietBookRec</span></div>'
    )
    if "unsafe_allow_javascript" not in signature(st.html).parameters:
        st.html(brand)
        return

    # This static script also marks Streamlit's native tabs and widgets.
    st.html(
        brand + """
        <script>
        (() => {
          const page = document.documentElement;
          page.lang = "vi";
          page.translate = false;
          page.classList.add("notranslate");
          document.body.classList.add("notranslate");

          if (!document.head.querySelector('meta[name="google"][content="notranslate"]')) {
            const translation = document.createElement("meta");
            translation.name = "google";
            translation.content = "notranslate";
            document.head.append(translation);
          }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _timeline(ctx: Context, user: str, titles: dict[int, str], half_life_days: float | None = 90.0) -> str:
    history = ctx.fit_df.loc[ctx.fit_df["user"] == user, ["product_id", "purchased_at"]].nlargest(3, "purchased_at")
    purchases = []
    for item_id, timestamp in history.itertuples(index=False, name=None):
        title = titles[item_id]
        age_days = max(0.0, (ctx.cutoff - timestamp) / 86400.0)
        age = round(age_days)
        weight = 1.0 if half_life_days is None else float(0.5 ** (age_days / half_life_days))
        pct = round(weight * 100)
        formula = "tắt suy giảm (w = 100%)" if half_life_days is None else f"w = 2^(-{age}/{int(half_life_days)}) = {pct}%"
        purchases.append(
            '<li class="bookstore-purchase">'
            f'{_cover(title)}<div class="bookstore-purchase-name">'
            f'<strong>{escape(title)}</strong><span>{age} ngày trước</span>'
            f'<div class="bookstore-weight" title="{escape(formula)}">'
            f'<span class="bookstore-weight-bar" aria-hidden="true"><i style="width:{pct}%"></i></span>'
            f'<em>Trọng số {pct}%</em></div></div></li>'
        )
    return (
        '<section class="bookstore-timeline notranslate" lang="vi" translate="no" aria-labelledby="bookstore-history">'
        '<div class="bookstore-timeline-heading"><h2 id="bookstore-history">Sách đã mua</h2>'
        f'{_art((25, 258, 269, 94), "bookstore-timeline-art")}</div>'
        f'<ol>{"".join(purchases)}</ol></section>'
    )


def _book_card(title: str, rank: int, *, highlighted: bool = False, score: float | None = None) -> str:
    highlight = " bookstore-hit" if highlighted else ""
    score_label = f'<span class="bookstore-score">Điểm {score:.4f}</span>' if score is not None else ""
    return (
        f'<li class="bookstore-card{highlight}">{_cover(title)}'
        f'<div class="bookstore-book-name"><b>{rank}.</b> <span>{escape(title)}</span></div>{score_label}</li>'
    )


def render_sandbox_books(titles: list[str], scores: np.ndarray) -> None:
    candidates = np.flatnonzero(np.isfinite(scores))
    top = candidates[np.argsort(-scores[candidates], kind="stable")[:5]]
    cards = "".join(_book_card(titles[i], rank, score=scores[i]) for rank, i in enumerate(top, 1))
    st.html(
        '<section class="bookstore-shelf bookstore-sandbox notranslate" lang="vi" translate="no">'
        '<h3>Gợi ý theo sách bạn chọn</h3>'
        f'<ol class="bookstore-books">{cards}</ol></section>'
    )


def _shelf(
    name: str, note: str, ranking: np.ndarray, titles: dict[int, str], highlighted: int | None = None,
) -> str:
    cards = "".join(
        _book_card(titles[item_id], rank, highlighted=item_id == highlighted)
        for rank, item_id in enumerate(ranking[:5], 1)
        if item_id in titles
    )
    ornament = (513, 379, 315, 102) if name == BASELINE else (1396, 379, 252, 102)
    return (
        '<section class="bookstore-shelf">'
        f'<header><h2>{escape(name)}</h2><p>{escape(note)}</p>{_art(ornament, "bookstore-shelf-art")}</header>'
        f'<ol class="bookstore-books">{cards}</ol></section>'
    )


def _comparison_header(model_name: str, half_life: int | None) -> tuple[str, str]:
    if model_name == TEMPORAL:
        if half_life is None:
            return "UserKNN (tắt bán rã)", "Tắt suy giảm thời gian · trùng mốc tĩnh"
        return TEMPORAL, f"+ Thời gian · bán rã h = {half_life} ngày"
    if model_name == TIME_EASE:
        if half_life is None:
            return "EASE (tĩnh)", "Đồng mua tuyến tính · không xét thời gian"
        return TIME_EASE, f"+ Thời gian · đồng mua (h = {half_life} ngày)"
    if half_life is None:
        return "Semantic EASE (tĩnh)", "+ Ngữ nghĩa sách · không xét thời gian"
    return SEMANTIC_EASE, f"+ Thời gian & Ngữ nghĩa · h = {half_life} ngày"


def _best_target(
    user_targets: np.ndarray,
    baseline_ranks: dict[int, int],
    right_ranks: dict[int, int],
) -> int | None:
    comparable = {int(x) for x in user_targets} & baseline_ranks.keys() & right_ranks.keys()
    return max(comparable, key=lambda pid: (baseline_ranks[pid] - right_ranks[pid], -pid), default=None)


def render_recommendations(
    ctx: Context,
    targets: dict[str, np.ndarray],
    catalog: list[str],
    baseline_ranking: np.ndarray,
    compute_comparison: Callable[[str, float | None], np.ndarray],
) -> None:
    titles = dict(zip(ctx.items, catalog, strict=True))
    sample_users = ctx.users[:20].tolist()
    user_to_row = {u: idx for idx, u in enumerate(sample_users)}

    default_temporal = compute_comparison(TEMPORAL, 90.0)
    profile_gains: dict[str, tuple[int, int, int]] = {}
    for row, uid in enumerate(sample_users):
        b_ranks = {int(pid): rank for rank, pid in enumerate(baseline_ranking[row], 1) if int(pid) in titles}
        t_ranks = {int(pid): rank for rank, pid in enumerate(default_temporal[row], 1) if int(pid) in titles}
        best = _best_target(targets[uid], b_ranks, t_ranks)
        if best is None:
            profile_gains[uid] = (0, 0, 999)
        else:
            gain = b_ranks[best] - t_ranks[best]
            profile_gains[uid] = (1 if t_ranks[best] <= 5 else 0, gain, t_ranks[best])

    ordered_users = sorted(
        sample_users,
        key=lambda uid: (-profile_gains[uid][0], -profile_gains[uid][1], profile_gains[uid][2], uid),
    )
    default_idx = ordered_users.index("user_004") if "user_004" in ordered_users else 0

    def _format_profile(uid: str) -> str:
        _, gain, _ = profile_gains[uid]
        suffix = f"+{gain} hạng" if gain > 0 else ("giữ hạng" if gain == 0 else f"{gain} hạng")
        return f"Hồ sơ · {uid} ({suffix})"

    heading, profile = st.columns([3.05, 1.62])
    with heading:
        st.html('<h1 class="bookstore-heading notranslate" lang="vi" translate="no">Bạn sẽ đọc gì tiếp theo?</h1>')
    with profile:
        user = st.selectbox(
            "Hồ sơ mẫu",
            ordered_users,
            index=default_idx,
            format_func=_format_profile,
            label_visibility="collapsed",
            key="bookstore_profile",
        )

    timeline_slot = st.empty()
    with st.container(key="bookstore_controls"):
        c_model, c_decay, c_reveal = st.columns([1.35, 1.5, 0.9], vertical_alignment="bottom")
        with c_model:
            right_model = st.selectbox(
                "Mô hình kệ phải",
                list(COMPARISON_MODELS),
                index=0,
                key="bookstore_model",
            )
        with c_decay:
            half_life = st.select_slider(
                "Chu kỳ bán rã thời gian (h)",
                options=list(HALF_LIFE_CHOICES),
                value=90,
                format_func=lambda value: "Tắt (tĩnh)" if value is None else f"{value} ngày",
                key="bookstore_half_life",
            )
        with c_reveal:
            revealed = st.toggle("Xem sách mua sau đó", value=True, key="bookstore_reveal")

    row = user_to_row[user]
    half_life_float = None if half_life is None else float(half_life)
    right_ranking = compute_comparison(right_model, half_life_float)
    baseline, comparison = baseline_ranking[row], right_ranking[row]
    baseline_ranks = {int(pid): rank for rank, pid in enumerate(baseline, 1) if int(pid) in titles}
    comparison_ranks = {int(pid): rank for rank, pid in enumerate(comparison, 1) if int(pid) in titles}
    future = _best_target(targets[user], baseline_ranks, comparison_ranks)

    timeline_slot.html(_timeline(ctx, user, titles, half_life_days=half_life_float))

    selected = future if revealed else None
    right_title, right_note = _comparison_header(right_model, half_life)
    st.html(
        '<div class="bookstore-shelves notranslate" lang="vi" translate="no">'
        f'{_shelf(BASELINE, "Mốc đối chứng · không xét thời gian", baseline, titles, selected)}'
        f'{_shelf(right_title, right_note, comparison, titles, selected)}</div>'
    )
    if selected is not None:
        delta = baseline_ranks[selected] - comparison_ranks[selected]
        delta_tag = f"+{delta} hạng" if delta > 0 else ("Giữ hạng" if delta == 0 else f"{delta} hạng")
        st.html(
            '<aside class="bookstore-outcome notranslate" lang="vi" translate="no">'
            f'{_art((53, 844, 75, 61), "bookstore-outcome-art")}'
            f'<div class="bookstore-outcome-book"><span>Sách mua sau đó</span><strong>{escape(titles[selected])}</strong></div>'
            f'<div class="bookstore-outcome-rank">Hạng {baseline_ranks[selected]} → Hạng {comparison_ranks[selected]}'
            f'<small>{escape(delta_tag)}</small></div></aside>'
        )
