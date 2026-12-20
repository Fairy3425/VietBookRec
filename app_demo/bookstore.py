"""Render the illustrated Public Mode comparison."""

from __future__ import annotations

import json
from html import escape
from inspect import signature
from pathlib import Path

import numpy as np
import streamlit as st

from vbr.models.base import Context

ASSETS = Path(__file__).with_name("static")
ART_WIDTH, ART_HEIGHT = 1672, 941
BASELINE, TEMPORAL = "UserKNN", "Time-Weighted UserKNN"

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


def _timeline(ctx: Context, user: str, titles: dict[int, str]) -> str:
    history = ctx.fit_df.loc[ctx.fit_df["user"] == user, ["product_id", "purchased_at"]].nlargest(3, "purchased_at")
    purchases = []
    for item_id, timestamp in history.itertuples(index=False, name=None):
        title = titles[item_id]
        age = round((ctx.cutoff - timestamp) / 86400)
        purchases.append(
            '<li class="bookstore-purchase">'
            f'{_cover(title)}<div class="bookstore-purchase-name">'
            f'<strong>{escape(title)}</strong><span>{age} ngày trước</span></div></li>'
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
        f'<header><h2>{name}</h2><p>{note}</p>{_art(ornament, "bookstore-shelf-art")}</header>'
        f'<ol class="bookstore-books">{cards}</ol></section>'
    )


def render_recommendations(
    ctx: Context, targets: dict[str, np.ndarray], catalog: list[str], rankings: dict[str, np.ndarray],
) -> None:
    titles = dict(zip(ctx.items, catalog, strict=True))
    users = ctx.users[:20].tolist()
    heading, profile = st.columns([3.25, 1.42])
    with heading:
        st.html('<h1 class="bookstore-heading notranslate" lang="vi" translate="no">Bạn sẽ đọc gì tiếp theo?</h1>')
    with profile:
        user = st.selectbox(
            "Hồ sơ mẫu", users, index=users.index("user_004"),
            format_func=lambda value: f"Hồ sơ mẫu · {value}", label_visibility="collapsed",
        )
    row = users.index(user)
    baseline, temporal = rankings[BASELINE][row], rankings[TEMPORAL][row]
    baseline_ranks = {pid: rank for rank, pid in enumerate(baseline, 1) if pid in titles}
    temporal_ranks = {pid: rank for rank, pid in enumerate(temporal, 1) if pid in titles}
    comparable = set(targets[user]) & baseline_ranks.keys() & temporal_ranks.keys()
    # Lead with the later purchase whose rank changed the most in favor of recency.
    future = max(comparable, key=lambda pid: (baseline_ranks[pid] - temporal_ranks[pid], -pid), default=None)

    st.html(_timeline(ctx, user, titles))
    shelves = st.empty()
    outcome = st.empty()
    revealed = st.toggle("Xem sách mua sau đó", value=True, key="bookstore_reveal")
    selected = future if revealed else None
    shelves.html(
        '<div class="bookstore-shelves notranslate" lang="vi" translate="no">'
        f'{_shelf(BASELINE, "Gợi ý từ người mua tương tự", baseline, titles, selected)}'
        f'{_shelf(TEMPORAL, "Ưu tiên giao dịch gần đây", temporal, titles, selected)}</div>'
    )
    if selected is not None:
        outcome.html(
            '<aside class="bookstore-outcome notranslate" lang="vi" translate="no">'
            f'{_art((53, 844, 75, 61), "bookstore-outcome-art")}'
            f'<div class="bookstore-outcome-book"><span>Sách mua sau đó</span><strong>{escape(titles[selected])}</strong></div>'
            f'<div class="bookstore-outcome-rank">Hạng {baseline_ranks[selected]} → Hạng {temporal_ranks[selected]}</div></aside>'
        )
