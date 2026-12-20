"""Present the released benchmark results in the demo."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from vbr.models.catalog import public_display_name

WINDOWS = {"test": "Kỳ 1 · test", "test2": "Kỳ 2 · test2"}
RESULT_LABELS = {
    "better": "Cải thiện",
    "worse": "Giảm",
    "equivalent": "Tương đương thực tiễn",
    "inconclusive": "Chưa đủ bằng chứng",
}


def _model(slug: str) -> str:
    return public_display_name(slug, lang="en")


def _overview(ranking: pd.DataFrame, metric: str) -> str:
    columns = [f"{window}_{metric}_mean" for window in WINDOWS]
    top = ranking.nlargest(5, columns[0])
    scale = max(float(top[columns].max().max()), 1e-9)
    header = "".join(f'<th scope="col">{label}</th>' for label in WINDOWS.values())
    rows = []
    for name, first, second in top[["Mô hình", *columns]].itertuples(index=False, name=None):
        cells = []
        for window, value in zip(WINDOWS, (first, second), strict=True):
            cells.append(
                f'<td class="benchmark-value {window}"><span>{value:.5f}</span>'
                f'<span class="benchmark-track" aria-hidden="true"><i style="width:{value / scale:.2%}"></i></span></td>'
            )
        rows.append(f'<tr><th scope="row">{escape(str(name))}</th>{"".join(cells)}</tr>')
    return (
        '<section class="benchmark-panel" aria-labelledby="benchmark-ranking">'
        '<div class="benchmark-panel-heading"><h2 id="benchmark-ranking">Mô hình dẫn đầu</h2>'
        f'<p>Top {len(top)} theo {metric} ở kỳ 1, đối chiếu với kết quả ở kỳ 2.</p></div>'
        '<table class="benchmark-table benchmark-overview"><thead><tr>'
        f'<th scope="col">Mô hình</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></section>'
    )


def _p_text(value: float) -> str:
    return "< 0.0001" if value == 0.0 else f"{value:.4f}"


def _pair_group(title: str, comparisons: dict) -> str:
    rows = []
    for contrast in comparisons.values():
        pooled = contrast["pooled"]
        a = escape(_model(contrast["a"]))
        b = escape(_model(contrast["b"]))
        p_value = escape(_p_text(contrast.get("p_holm", pooled["p_value"])))
        verdict = pooled.get("verdict_holm", pooled["verdict"])
        status = escape(RESULT_LABELS.get(verdict, verdict))
        rows.append(
            '<li class="benchmark-pair">'
            f'<div class="benchmark-pair-model"><strong>{a}</strong><span>so với {b}</span></div>'
            f'<div class="benchmark-pair-delta"><strong>{pooled["delta"]:+.5f}</strong><span>{status}</span></div>'
            f'<small>IC 95% [{pooled["ci95_low"]:.5f}, {pooled["ci95_high"]:.5f}] · p Holm {p_value}</small></li>'
        )
    return f'<section class="benchmark-pair-group"><h3>{title}</h3><ul>{"".join(rows)}</ul></section>'


def _contrast_details(comparisons: dict, *, adjusted: bool) -> pd.DataFrame:
    rows = []
    for contrast in comparisons.values():
        pooled = contrast["pooled"]
        p = contrast.get("p_holm", pooled["p_value"]) if adjusted else pooled["p_value"]
        verdict = pooled.get("verdict_holm", pooled["verdict"]) if adjusted else pooled["verdict"]
        rows.append({
            "So sánh": f"{_model(contrast['a'])} − {_model(contrast['b'])}",
            "Δ kỳ 1": contrast["test"]["delta"],
            "Δ kỳ 2": contrast["test2"]["delta"],
            "Δ gộp": pooled["delta"],
            "IC 95% thấp": pooled["ci95_low"],
            "IC 95% cao": pooled["ci95_high"],
            "p Holm" if adjusted else "p bootstrap": _p_text(p),
            "Kết luận": RESULT_LABELS.get(verdict, verdict),
        })
    return pd.DataFrame(rows)


def _detail_table(data: pd.DataFrame, label: str) -> None:
    table = data.to_html(index=False, border=0, classes="benchmark-table", na_rep="—", float_format="{:.5f}".format)
    st.html(
        f'<div class="benchmark-detail" role="region" aria-label="{escape(label)}" tabindex="0">{table}</div>'
    )


def render_benchmark(summary: pd.DataFrame, report: dict) -> None:
    st.html(Path(__file__).with_name("static") / "benchmark.css")
    if "display_en" not in summary:
        summary = summary.assign(display_en=summary["slug"].map(_model))
    ranking = summary.rename(columns={"display_en": "Mô hình", "slug": "Mã", "n_seeds": "Số seed"})
    users = next(iter(report["families"]["NDCG@20"]["time"].values()))["pooled"]["n_users"]
    user_count = f"{users:,}".replace(",", ".")
    st.html(
        '<header class="benchmark-hero"><h1>Benchmark gợi ý sách</h1>'
        '<p>Xếp hạng toàn danh mục đủ điều kiện trên Tiki, qua hai kỳ kiểm thử 180 ngày.</p></header>'
        '<dl class="benchmark-scope" aria-label="Phạm vi đánh giá">'
        f'<div><dt>Cấu hình</dt><dd>{len(ranking)}</dd></div>'
        f'<div><dt>Người dùng</dt><dd>{user_count}</dd></div>'
        '<div><dt>Kỳ kiểm thử</dt><dd>2</dd></div></dl>'
    )

    metric = st.radio("Chỉ số đánh giá", ["NDCG@20", "Recall@20"], horizontal=True, key="benchmark_metric")
    family = report["families"][metric]
    st.html(_overview(ranking, metric))
    st.html(
        '<section class="benchmark-panel" aria-labelledby="benchmark-pairs">'
        '<div class="benchmark-panel-heading"><h2 id="benchmark-pairs">So sánh theo cặp</h2>'
        f'<p>Chênh lệch {metric} gộp hai kỳ, kèm khoảng tin cậy 95% và p đã hiệu chỉnh Holm.</p></div>'
        '<div class="benchmark-pair-groups">'
        f'{_pair_group("Trọng số thời gian", family["time"])}'
        f'{_pair_group("Tín hiệu ngữ nghĩa", family["semantic"])}</div></section>'
    )

    with st.expander(f"Xem đủ {len(ranking)} cấu hình và chỉ số"):
        columns = {"Mô hình": "Mô hình", "Mã": "Mã", "Số seed": "Số seed"}
        for index, window in enumerate(WINDOWS, 1):
            for name in ("NDCG@20", "Recall@20", "Coverage@20"):
                columns[f"{window}_{name}_mean"] = f"{name} · Kỳ {index}"
            columns[f"{window}_NDCG@20_sd"] = f"SD NDCG · Kỳ {index}"
        ordered = [column for column in columns if column in ranking]
        ordered_ranking = ranking.sort_values(f"test_{metric}_mean", ascending=False, kind="stable")
        _detail_table(ordered_ranking[ordered].rename(columns=columns), "Chi tiết kết quả các mô hình")

    with st.expander("Kết quả kiểm định chi tiết"):
        primary = family["time"] | family["semantic"]
        _detail_table(_contrast_details(primary, adjusted=True), "Kiểm định chính")
        if family.get("exploratory"):
            st.html('<h3 class="benchmark-detail-heading">Các đối chiếu thăm dò</h3>')
            _detail_table(_contrast_details(family["exploratory"], adjusted=False), "Các đối chiếu thăm dò")
