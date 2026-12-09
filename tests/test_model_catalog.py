"""Tests for the canonical VietBookRec model catalog, registry, and manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vbr.models import REGISTRY
from vbr.models.catalog import CATALOG, all_cli_model_choices, public_display_name, public_slug, resolve_model_name


def test_all_catalog_models_registered_and_have_configs() -> None:
    choices = set(all_cli_model_choices())
    assert len(CATALOG) == 18
    for spec in CATALOG:
        assert spec.slug in choices
        assert resolve_model_name(spec.slug) == spec.slug
        assert resolve_model_name(spec.display_en) == spec.slug
        assert spec.slug in REGISTRY
        cfg_path = Path("configs/models") / f"{spec.slug}.yaml"
        assert cfg_path.exists(), f"missing config: {cfg_path}"
        assert public_slug(spec.display_en) == spec.slug
        assert public_display_name(spec.slug, "en") == spec.display_en
        assert public_display_name(spec.slug, "vi") == spec.display_vi


def test_all_18_manifest_models_match_catalog() -> None:
    manifest = json.loads(Path("configs/benchmark_manifest.json").read_text(encoding="utf-8"))
    catalog_slugs = {s.slug for s in CATALOG}
    manifest_slugs = {e["model"] for e in manifest["models"]}
    assert manifest_slugs == catalog_slugs
    assert len(manifest_slugs) == 18


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError):
        resolve_model_name("nonexistent-model-xyz")
