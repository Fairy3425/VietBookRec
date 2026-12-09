"""Canonical model catalog for VietBookRec."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    display_en: str
    display_vi: str
    family_en: str
    family_vi: str


CATALOG: tuple[ModelSpec, ...] = (
    # ---- Static collaborative & sequential baselines ----
    ModelSpec("user-knn", "UserKNN", "UserKNN", "CF — Memory-based", "Lọc cộng tác — Bộ nhớ"),
    ModelSpec("item-knn", "ItemKNN", "ItemKNN", "CF — Memory-based", "Lọc cộng tác — Bộ nhớ"),
    ModelSpec("sasrec", "SASRec", "SASRec", "CF — Sequential", "Lọc cộng tác — Tuần tự"),
    ModelSpec("lightgcn", "LightGCN", "LightGCN", "CF — Graph", "Lọc cộng tác — Đồ thị"),
    # ---- Temporal recency & linear models ----
    ModelSpec(
        "time-weighted-user-knn",
        "Time-Weighted UserKNN",
        "UserKNN suy giảm thời gian",
        "CF — Memory-based (Temporal)",
        "Lọc cộng tác — Bộ nhớ (Thời gian)",
    ),
    ModelSpec(
        "time-weighted-item-knn",
        "Time-Weighted ItemKNN",
        "ItemKNN suy giảm thời gian",
        "CF — Memory-based (Temporal)",
        "Lọc cộng tác — Bộ nhớ (Thời gian)",
    ),
    ModelSpec(
        "time-weighted-lightgcn",
        "Time-Weighted LightGCN",
        "LightGCN suy giảm thời gian",
        "CF — Graph (Temporal)",
        "Lọc cộng tác — Đồ thị (Thời gian)",
    ),
    ModelSpec(
        "graph-time-backbone",
        "Time-Weighted Graph Backbone",
        "Backbone đồ thị thời gian",
        "CF — Graph (Temporal)",
        "Lọc cộng tác — Đồ thị (Thời gian)",
    ),
    ModelSpec("ease", "EASE", "EASE", "CF — Linear Autoencoder", "Lọc cộng tác — Tuyến tính"),
    ModelSpec(
        "time-weighted-ease",
        "Time-Weighted EASE",
        "EASE suy giảm thời gian",
        "CF — Linear Autoencoder (Temporal)",
        "Lọc cộng tác — Tuyến tính (Thời gian)",
    ),
    ModelSpec(
        "semantic-ease",
        "Semantic EASE",
        "EASE thời gian–ngữ nghĩa",
        "Hybrid — Linear + Semantic",
        "Lai — Tuyến tính + Ngữ nghĩa",
    ),
    # ---- Semantic alignment, language-space CF, and candidate fusion ----
    ModelSpec(
        "rlmrec-ui",
        "RLMRec User–Item Alignment",
        "RLMRec căn chỉnh User–Item",
        "Hybrid — Graph + Semantic",
        "Lai — Đồ thị + Ngữ nghĩa",
    ),
    ModelSpec(
        "rlmrec-raw",
        "RLMRec with Raw Metadata",
        "RLMRec (Metadata tĩnh)",
        "Hybrid — Semantic Ablation",
        "Lai — Đối chứng mô tả",
    ),
    ModelSpec(
        "rlmrec-shuffled",
        "RLMRec with Shuffled Profiles",
        "RLMRec (Tráo hồ sơ)",
        "Hybrid — Semantic Ablation",
        "Lai — Đối chứng mô tả",
    ),
    ModelSpec(
        "rlmrec-no-decay",
        "RLMRec without User Decay",
        "RLMRec (Không suy giảm User)",
        "Hybrid — Semantic Ablation",
        "Lai — Đối chứng mô tả",
    ),
    ModelSpec(
        "time-aware-alpharec",
        "Time-Aware AlphaRec",
        "AlphaRec nhận thức thời gian",
        "Content/Graph — Language Space",
        "Ngôn ngữ + Đồ thị",
    ),
    ModelSpec(
        "temporal-ensemble",
        "Temporal Ensemble",
        "Hợp nhất thời gian",
        "Hybrid — Candidate Fusion",
        "Lai — Hợp nhất ứng viên",
    ),
    ModelSpec(
        "semantic-ensemble",
        "Semantic Ensemble",
        "Hợp nhất ngữ nghĩa",
        "Hybrid — Candidate Fusion",
        "Lai — Hợp nhất ứng viên",
    ),
)

BY_SLUG: dict[str, ModelSpec] = {s.slug: s for s in CATALOG}

_NORMALIZED_LOOKUP: dict[str, str] = {}
for _s in CATALOG:
    for _key in (_s.slug, _s.display_en, _s.display_vi):
        _NORMALIZED_LOOKUP[_key.strip().lower()] = _s.slug


def resolve_model_name(name: str) -> str:
    """Resolve a model slug or display name to its canonical slug."""
    key = name.strip().lower()
    if key in _NORMALIZED_LOOKUP:
        return _NORMALIZED_LOOKUP[key]
    from vbr.models import REGISTRY

    if name in REGISTRY:
        return name
    raise KeyError(f"Unknown model name or slug: {name!r}")


def public_display_name(slug: str, lang: str = "en") -> str:
    spec = BY_SLUG.get(slug)
    if spec is None:
        return slug
    return spec.display_vi if lang == "vi" else spec.display_en


def public_slug(name: str) -> str:
    key = name.strip().lower()
    if key in _NORMALIZED_LOOKUP:
        return _NORMALIZED_LOOKUP[key]
    return name.lower()


def all_cli_model_choices() -> list[str]:
    """Return all accepted --model CLI slugs."""
    return sorted(BY_SLUG.keys())
