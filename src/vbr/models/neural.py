"""Shared training loop and early stopping for PyTorch recommenders (SASRec, LightGCN, RLMRec, AlphaRec).

Early stopping: during validation, when `ctx.extra["validate"]` is provided, the model is evaluated every
`eval_every` epochs and stops once at least `min_epochs` epochs have run and the best validation NDCG@20 is
`patience_epochs` epochs old, restoring the best weights and recording `best_epoch`. On holdout phases, the
model trains for the exact `epochs` chosen on validation.
"""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

from vbr.models.base import Context, Recommender


def resolve_device(name: str = "auto") -> torch.device:
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NegativeSampler:
    """Uniform negatives that are never a known positive of the user (in the fit matrix)."""

    def __init__(self, R: sp.csr_matrix) -> None:
        coo = R.tocoo()
        self.n_items = R.shape[1]
        self.keys = np.sort(coo.row.astype(np.int64) * self.n_items + coo.col)

    def is_positive(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        k = users.astype(np.int64) * self.n_items + items
        pos = np.searchsorted(self.keys, k)
        pos[pos == len(self.keys)] = 0
        return self.keys[pos] == k

    def sample(self, users: np.ndarray, rng: np.random.Generator, offset: int = 0) -> np.ndarray:
        """Item column per user; `offset` shifts the returned ids (SASRec reserves 0 for padding)."""
        items = rng.integers(0, self.n_items, size=len(users))
        for _ in range(50):  # collisions are rare in a sparse matrix; bounded retries
            bad = self.is_positive(users, items)
            if not bad.any():
                break
            items[bad] = rng.integers(0, self.n_items, size=int(bad.sum()))
        return items + offset


class TorchRecommender(Recommender):
    """Subclasses implement _setup(ctx, rng), _train_epoch(rng), _scores(rows) -> torch (len(rows), n_items)."""

    net: torch.nn.Module

    def fit(self, ctx: Context, seed: int) -> TorchRecommender:
        p = self.params
        set_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = resolve_device(p.get("device", "auto"))
        self._setup(ctx, rng)
        validate = ctx.extra.get("validate")
        epochs, every = int(p["epochs"]), int(p["eval_every"])
        patience = int(p["patience_epochs"]) if "patience_epochs" in p else int(p["patience"]) * every
        min_epochs = int(p.get("min_epochs", 0))
        best, best_state = -np.inf, None
        self.best_epoch, self.history = epochs, []
        for epoch in range(1, epochs + 1):
            self.net.train()
            loss = self._train_epoch(rng)
            if validate is None or epoch % every:
                continue
            value = float(validate(self))
            self.history.append({"epoch": epoch, "loss": loss, "val_NDCG@20": value})
            if value > best:
                best, self.best_epoch = value, epoch
                best_state = copy.deepcopy(self.net.state_dict())
            elif epoch >= min_epochs and epoch - self.best_epoch >= patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, rows: np.ndarray) -> np.ndarray:
        self.net.eval()
        return self._scores(np.asarray(rows)).float().cpu().numpy()

    def report(self) -> dict[str, Any]:
        return {"best_epoch": self.best_epoch, "history": self.history}

    # -- to implement
    def _setup(self, ctx: Context, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def _train_epoch(self, rng: np.random.Generator) -> float:
        raise NotImplementedError

    def _scores(self, rows: np.ndarray) -> torch.Tensor:
        raise NotImplementedError
