"""Lazy model registry: canonical model slug -> Recommender class.

Neural models (torch-dependent) are imported on demand so CPU-only workflows
(e.g. scripts/quickstart_cpu.py, UserKNN, ItemKNN, EASE) run with base
dependencies (`pip install -e .`) without requiring PyTorch.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from importlib import import_module

from vbr.models.base import Recommender

_SPECS: dict[str, tuple[str, str]] = {
    "user-knn": ("vbr.models.knn", "UserKNN"),
    "time-weighted-user-knn": ("vbr.models.knn", "UserKNN"),
    "item-knn": ("vbr.models.knn", "ItemKNN"),
    "time-weighted-item-knn": ("vbr.models.knn", "ItemKNN"),
    "sasrec": ("vbr.models.sasrec", "SASRec"),
    "lightgcn": ("vbr.models.lightgcn", "LightGCN"),
    "time-weighted-lightgcn": ("vbr.models.lightgcn", "LightGCN"),
    "graph-time-backbone": ("vbr.models.lightgcn", "LightGCN"),
    "ease": ("vbr.models.ease", "EASE"),
    "time-weighted-ease": ("vbr.models.ease", "EASE"),
    "semantic-ease": ("vbr.models.ease", "EASE"),
    "rlmrec-ui": ("vbr.models.profile_gcn", "ProfileLightGCN"),
    "rlmrec-raw": ("vbr.models.profile_gcn", "ProfileLightGCN"),
    "rlmrec-shuffled": ("vbr.models.profile_gcn", "ProfileLightGCN"),
    "rlmrec-no-decay": ("vbr.models.profile_gcn", "ProfileLightGCN"),
    "time-aware-alpharec": ("vbr.models.profile_gcn", "ProfileLightGCN"),
    "temporal-ensemble": ("vbr.models.ensemble", "CandidateFusion"),
    "semantic-ensemble": ("vbr.models.ensemble", "CandidateFusion"),
}


class _LazyRegistry(Mapping[str, type[Recommender]]):
    def __init__(self, specs: dict[str, tuple[str, str]]) -> None:
        self._specs = specs
        self._cache: dict[str, type[Recommender]] = {}

    def __getitem__(self, key: str) -> type[Recommender]:
        if key not in self._cache:
            mod_name, cls_name = self._specs[key]
            self._cache[key] = getattr(import_module(mod_name), cls_name)
        return self._cache[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)


REGISTRY: Mapping[str, type[Recommender]] = _LazyRegistry(_SPECS)
