"""Tests for the canonical VietBookRec model catalog, role classification, registry, and manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from vbr.models import REGISTRY
from vbr.models.catalog import (
    CATALOG,
    VALID_ROLES,
    ablation_model_slugs,
    all_cli_model_choices,
    control_model_slugs,
    diagnostic_model_slugs,
    main_model_slugs,
    model_role,
    public_display_name,
    public_slug,
    resolve_model_name,
    role_display_name,
    slugs_by_role,
)


def test_all_catalog_models_registered_and_have_configs() -> None:
    choices = set(all_cli_model_choices())
    assert len(CATALOG) == 18
    for spec in CATALOG:
        assert spec.slug in choices
        assert spec.role in VALID_ROLES
        assert resolve_model_name(spec.slug) == spec.slug
        assert resolve_model_name(spec.display_en) == spec.slug
        assert spec.slug in REGISTRY
        cfg_path = Path("configs/models") / f"{spec.slug}.yaml"
        assert cfg_path.exists(), f"missing config: {cfg_path}"
        assert public_slug(spec.display_en) == spec.slug
        assert public_display_name(spec.slug, "en") == spec.display_en
        assert public_display_name(spec.slug, "vi") == spec.display_vi
        assert model_role(spec.slug) == spec.role
        assert model_role(spec.display_en) == spec.role
        assert role_display_name(spec.role, "en")
        assert role_display_name(spec.role, "vi")


def test_catalog_role_counts_and_partition() -> None:
    main = main_model_slugs()
    control = control_model_slugs()
    ablation = ablation_model_slugs()
    diagnostic = diagnostic_model_slugs()

    assert len(main) == 14
    assert len(control) == 1
    assert len(ablation) == 3
    assert len(diagnostic) == 4
    assert control == ("graph-time-backbone",)
    assert set(ablation) == {"rlmrec-raw", "rlmrec-shuffled", "rlmrec-no-decay"}
    assert set(diagnostic) == set(control) | set(ablation)

    main_set, control_set, ablation_set = set(main), set(control), set(ablation)
    assert main_set.isdisjoint(control_set)
    assert main_set.isdisjoint(ablation_set)
    assert control_set.isdisjoint(ablation_set)
    assert main_set | control_set | ablation_set == {s.slug for s in CATALOG}
    assert slugs_by_role("main", "control", "ablation") == tuple(s.slug for s in CATALOG)

    with pytest.raises(ValueError, match="Unknown model role"):
        slugs_by_role("invalid-role")  # type: ignore[arg-type]


def test_all_18_manifest_models_match_catalog() -> None:
    manifest = json.loads(Path("configs/benchmark_manifest.json").read_text(encoding="utf-8"))
    catalog_slugs = {s.slug for s in CATALOG}
    manifest_slugs = {e["model"] for e in manifest["models"]}
    assert manifest_slugs == catalog_slugs
    assert len(manifest_slugs) == 18


def test_demo_benchmark_table_defaults_to_14_main_and_toggles_to_18() -> None:
    pytest.importorskip("streamlit")
    from app_demo.benchmark import prepare_benchmark_table

    summary = pd.read_csv(Path("results/summary_test_test2.csv"))
    main_df = prepare_benchmark_table(summary, include_controls=False)
    full_df = prepare_benchmark_table(summary, include_controls=True)

    assert len(main_df) == 14
    assert set(main_df["slug"]) == set(main_model_slugs())
    assert set(main_df["role"]) == {"main"}

    assert len(full_df) == 18
    assert full_df["role"].value_counts().to_dict() == {"main": 14, "ablation": 3, "control": 1}


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError):
        resolve_model_name("nonexistent-model-xyz")
