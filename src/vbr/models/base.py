"""Common model interface. Every model sees only the `Context` built from data available at the phase cutoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Context:
    """Everything a model may use when fitting for one phase (all of it from before the cutoff)."""

    R: sp.csr_matrix  # binary user x item purchases before the cutoff (catalog items only)
    users: np.ndarray  # row index -> hashed user id
    items: np.ndarray  # column index -> product_id
    fit_df: pd.DataFrame  # the purchase rows behind R (with review columns), for models that need them
    cutoff: float
    extra: dict[str, Any] = field(default_factory=dict)  # item metadata, features, ...
    # Optional edge weights (e.g. temporal decay): same sparsity as R, values in [0, 1]; None = unweighted.
    # R itself stays binary so seen-item masking and negative sampling never depend on edge weights.
    W: sp.csr_matrix | None = None


class Recommender:
    """fit() once per (config, seed); score() returns raw scores for a block of user rows (seen items unmasked)."""

    def __init__(self, **params: Any) -> None:
        self.params = params

    def fit(self, ctx: Context, seed: int) -> Recommender:
        raise NotImplementedError

    def score(self, rows: np.ndarray) -> np.ndarray:
        raise NotImplementedError
