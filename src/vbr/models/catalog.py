"""Canonical model catalog and benchmark role classification for VietBookRec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelRole = Literal["main", "control", "ablation"]
VALID_ROLES: tuple[ModelRole, ...] = ("main", "control", "ablation")

_ROLE_LABELS: dict[ModelRole, tuple[str, str]] = {
    "main": ("Main Benchmark", "Benchmark chính"),
    "control": ("Backbone Control", "Đối chứng backbone"),
    "ablation": ("RLMRec Ablation", "Ablation RLMRec"),
}


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    display_en: str
    display_vi: str
    family_en: str
    family_vi: str
    role: ModelRole = "main"


CATALOG: tuple[ModelSpec, ...] = (
    # ---- Static collaborative & sequential baselines (5 main) ----
    ModelSpec("user-knn", "UserKNN", "UserKNN", "CF — Memory-based", "Lọc cộng tác — Bộ nhớ", "main"),
    ModelSpec("item-knn", "ItemKNN", "ItemKNN", "CF — Memory-based", "Lọc cộng tác — Bộ nhớ", "main"),
    ModelSpec("sasrec", "SASRec", "SASRec", "CF — Sequential", "Lọc cộng tác — Tuần tự", "main"),
    ModelSpec("lightgcn", "LightGCN", "LightGCN", "CF — Graph", "Lọc cộng tác — Đồ thị", "main"),
    # ---- Temporal recency & linear models (4 temporal main + 1 static EASE + 1 backbone control) ----
    ModelSpec(
        "time-weighted-user-knn",
        "Time-Weighted UserKNN",
        "UserKNN suy giảm thời gian",
        "CF — Memory-based (Temporal)",
        "Lọc cộng tác — Bộ nhớ (Thời gian)",
        "main",
    ),
    ModelSpec(
        "time-weighted-item-knn",
        "Time-Weighted ItemKNN",
        "ItemKNN suy giảm thời gian",
        "CF — Memory-based (Temporal)",
        "Lọc cộng tác — Bộ nhớ (Thời gian)",
        "main",
    ),
    ModelSpec(
        "time-weighted-lightgcn",
        "Time-Weighted LightGCN",
        "LightGCN suy giảm thời gian",
        "CF — Graph (Temporal)",
        "Lọc cộng tác — Đồ thị (Thời gian)",
        "main",
    ),
    ModelSpec(
        "graph-time-backbone",
        "Time-Weighted Graph Backbone",
        "Backbone đồ thị thời gian",
        "Control — Graph Backbone (Temporal)",
        "Đối chứng — Backbone đồ thị (Thời gian)",
        "control",
    ),
    ModelSpec("ease", "EASE", "EASE", "CF — Linear Autoencoder", "Lọc cộng tác — Tuyến tính", "main"),
    ModelSpec(
        "time-weighted-ease",
        "Time-Weighted EASE",
        "EASE suy giảm thời gian",
        "CF — Linear Autoencoder (Temporal)",
        "Lọc cộng tác — Tuyến tính (Thời gian)",
        "main",
    ),
    ModelSpec(
        "semantic-ease",
        "Semantic EASE",
        "EASE thời gian–ngữ nghĩa",
        "Hybrid — Linear + Semantic",
        "Lai — Tuyến tính + Ngữ nghĩa",
        "main",
    ),
    # ---- Semantic alignment (main + 3 ablations), language-space CF, and candidate fusion (2 main) ----
    ModelSpec(
        "rlmrec-ui",
        "RLMRec User–Item Alignment",
        "RLMRec căn chỉnh User–Item",
        "Hybrid — Graph + Semantic",
        "Lai — Đồ thị + Ngữ nghĩa",
        "main",
    ),
    ModelSpec(
        "rlmrec-raw",
        "RLMRec with Raw Metadata",
        "RLMRec (Metadata tĩnh)",
        "Ablation — Semantic Input",
        "Ablation — Nguồn ngữ nghĩa",
        "ablation",
    ),
    ModelSpec(
        "rlmrec-shuffled",
        "RLMRec with Shuffled Profiles",
        "RLMRec (Tráo hồ sơ)",
        "Ablation — Semantic Pairing",
        "Ablation — Ghép hồ sơ",
        "ablation",
    ),
    ModelSpec(
        "rlmrec-no-decay",
        "RLMRec without User Decay",
        "RLMRec (Không suy giảm User)",
        "Ablation — User Profile Decay",
        "Ablation — Suy giảm hồ sơ User",
        "ablation",
    ),
    ModelSpec(
        "time-aware-alpharec",
        "Time-Aware AlphaRec",
        "AlphaRec nhận thức thời gian",
        "Content/Graph — Language Space",
        "Ngôn ngữ + Đồ thị",
        "main",
    ),
    ModelSpec(
        "temporal-ensemble",
        "Temporal Ensemble",
        "Hợp nhất thời gian",
        "Hybrid — Candidate Fusion",
        "Lai — Hợp nhất ứng viên",
        "main",
    ),
    ModelSpec(
        "semantic-ensemble",
        "Semantic Ensemble",
        "Hợp nhất ngữ nghĩa",
        "Hybrid — Candidate Fusion",
        "Lai — Hợp nhất ứng viên",
        "main",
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


def model_role(name: str) -> ModelRole:
    """Return the canonical benchmark role (`main`, `control`, or `ablation`) for a model."""
    slug = resolve_model_name(name)
    return BY_SLUG[slug].role


def role_display_name(role: ModelRole, lang: str = "en") -> str:
    """Return the human-readable label for a benchmark role."""
    en_label, vi_label = _ROLE_LABELS[role]
    return vi_label if lang == "vi" else en_label


def slugs_by_role(*roles: ModelRole) -> tuple[str, ...]:
    """Return canonical slugs matching any of `roles`, preserving catalog order."""
    wanted = set(roles)
    invalid = wanted - set(VALID_ROLES)
    if invalid:
        raise ValueError(f"Unknown model role(s): {sorted(invalid)}")
    return tuple(spec.slug for spec in CATALOG if spec.role in wanted)


def main_model_slugs() -> tuple[str, ...]:
    """Return the 14 main benchmark model slugs."""
    return slugs_by_role("main")


def control_model_slugs() -> tuple[str, ...]:
    """Return the backbone control configuration slug(s)."""
    return slugs_by_role("control")


def ablation_model_slugs() -> tuple[str, ...]:
    """Return the RLMRec ablation configuration slugs."""
    return slugs_by_role("ablation")


def diagnostic_model_slugs() -> tuple[str, ...]:
    """Return all non-main diagnostic slugs (backbone control + ablations)."""
    return slugs_by_role("control", "ablation")


def all_cli_model_choices() -> list[str]:
    """Return all accepted --model CLI slugs."""
    return sorted(BY_SLUG.keys())
