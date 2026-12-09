"""Score-level and candidate-level ensembles for combining temporal and semantic models.

Provides:
- `ScoreEnsemble`: per-user Z-score weighted combination over unseen catalog items.
- `CandidateFusion`: two-stage candidate generation (`UserKNN + SASRec`) with RRF or
  candidate-level Z-score semantic reranking (`Temporal Ensemble` at `alpha = 0` and
  `Semantic Ensemble` at `alpha > 0`).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from vbr.models.base import Context, Recommender

_CACHE: dict[tuple[str, str, str, str, str, str, int], Recommender] = {}


def clear_component_cache() -> None:
    _CACHE.clear()


def zscore_unseen(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Per-row standardisation over the unseen entries; seen entries become 0."""
    s = np.where(seen, np.nan, scores.astype(np.float64))
    mu = np.nanmean(s, axis=1, keepdims=True)
    sd = np.nanstd(s, axis=1, keepdims=True)
    z = (s - mu) / (sd + 1e-12)
    return np.where(seen | ~np.isfinite(z), 0.0, z)


def component_params(model: str, campaign: str, runs: Path) -> dict[str, Any]:
    sel = json.loads((runs / campaign / model / "selected.json").read_text(encoding="utf-8"))
    params = dict(sel["params"])
    params.pop("epochs_cap", None)  # loading a saved model: no training happens
    return params


def _component_context(ctx: Context, model: str, params: dict[str, Any], seed: int) -> Context:
    """Build the context a component was fit with (applying temporal edge weights if configured)."""
    from vbr.run import load_config, with_edge_weights

    weights = load_config(model).get("weights")
    if not weights:
        return ctx
    kind = str(weights.get("kind", "age"))
    extra = {**ctx.extra, "weights_kind": kind}
    return with_edge_weights(dataclasses.replace(ctx, extra=extra), params, seed)


def load_component(ctx: Context, model: str, campaign: str, seed: int, runs: Path = Path("runs")) -> Recommender:
    from vbr.models import REGISTRY
    from vbr.models.neural import TorchRecommender, resolve_device, set_seed

    phase = str(ctx.extra.get("phase", "val"))
    target_campaign = str(ctx.extra.get("campaign", campaign))
    phase_hash = str(ctx.extra.get("phase_hash", ""))
    key = (str(runs), model, campaign, target_campaign, phase, phase_hash, seed)
    if key in _CACHE:
        return _CACHE[key]
    params = component_params(model, campaign, runs)
    seeded = bool(yaml.safe_load(Path(f"configs/models/{model}.yaml").read_text(encoding="utf-8")).get("seeded", True))
    cctx = _component_context(ctx, model, params, seed)
    m = REGISTRY[model](**params)
    if seeded and isinstance(m, TorchRecommender):
        if phase == "val":
            path = runs / campaign / model / "val_seeds" / f"seed_{seed}" / "model.pt"
        else:
            path = runs / str(ctx.extra["campaign"]) / model / phase / f"seed_{seed}" / "model.pt"
        if not path.exists():
            raise FileNotFoundError(f"ensemble component {model} has no saved model for seed {seed}: {path}")
        mpath = path.parent / "metrics.json"
        if mpath.exists():
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            if meta.get("status") != "completed" or meta.get("failed"):
                raise ValueError(f"component {model} checkpoint is not completed: {mpath}")
            if meta.get("seed") is not None and int(meta["seed"]) != int(seed):
                raise ValueError(f"component {model} seed mismatch: expected {seed}, got {meta['seed']}")
            expected_ph = ctx.extra.get("phase_hash")
            if expected_ph and meta.get("phase_hash") != expected_ph:
                raise ValueError(
                    f"component {model} phase_hash mismatch ({phase}): expected {expected_ph}, got {meta.get('phase_hash')}"
                )
            if phase != "val" and meta.get("params") is not None:
                c_params = {k: v for k, v in meta["params"].items() if k != "epochs_cap"}
                if c_params != params:
                    raise ValueError(f"component {model} checkpoint params mismatch locked selection: {mpath}")
        elif phase != "val":
            raise FileNotFoundError(f"component {model} missing metrics.json for {phase} verification: {mpath}")
        set_seed(seed)
        m.device = resolve_device(params.get("device", "auto"))
        m._setup(cctx, np.random.default_rng(seed))
        m.net.load_state_dict(torch.load(path, map_location=m.device))
        m.net.eval()
    else:
        m.fit(dataclasses.replace(cctx, extra={k: v for k, v in cctx.extra.items() if k != "validate"}), seed)
    _CACHE[key] = m
    return m


class ScoreEnsemble(Recommender):
    def fit(self, ctx: Context, seed: int) -> ScoreEnsemble:
        comps, ws = self.params["components"], [float(w) for w in self.params["weights"]]
        if len(comps) != len(ws) or any(w < 0 for w in ws) or abs(sum(ws) - 1.0) > 1e-9:
            raise ValueError("weights must be >= 0, sum to 1 and match the components")
        self.R = ctx.R.tocsr()
        runs = Path(self.params.get("runs_dir", "runs"))
        self.parts = [(load_component(ctx, c["model"], c["campaign"], seed, runs), w)
                      for c, w in zip(comps, ws, strict=True) if w > 0]
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        seen = self.R[rows].toarray() > 0
        return sum(w * zscore_unseen(m.score(rows), seen) for m, w in self.parts)


def build_candidate_mask(knn_scores: np.ndarray, seq_scores: np.ndarray, base_scores: np.ndarray,
                         seen: np.ndarray, top_knn: int = 200, top_seq: int = 200, top_base: int = 20
                         ) -> np.ndarray:
    """Boolean mask (B, n_items) of C_u = Top200(knn > 0) U Top200(seq) U Top20(base), all unseen."""
    B, n_items = base_scores.shape
    mask = np.zeros((B, n_items), dtype=bool)
    item_ids = np.broadcast_to(np.arange(n_items), (B, n_items))

    def _add_top(sc: np.ndarray, k: int, positive_only: bool = False) -> None:
        if k <= 0:
            return
        invalid = seen | (sc <= 0.0 if positive_only else False)
        s = np.where(invalid, -np.inf, sc.astype(np.float64))
        order = np.lexsort((item_ids, -s), axis=1)[:, : min(k, n_items)]
        vals = np.take_along_axis(s, order, axis=1)
        rr = np.broadcast_to(np.arange(B)[:, None], order.shape)
        ok = np.isfinite(vals)
        mask[rr[ok], order[ok]] = True

    _add_top(knn_scores, top_knn, positive_only=True)
    _add_top(seq_scores, top_seq, positive_only=False)
    _add_top(base_scores, top_base, positive_only=False)
    return mask


def fuse_candidates(base_scores: np.ndarray, sem_scores: np.ndarray, cand_mask: np.ndarray,
                    alpha: float, mode: str = "rrf", rrf_k: int = 60) -> np.ndarray:
    """Rerank `cand_mask` using RRF or candidate-level Z-score on combined base B and semantic score.
    At alpha == 0.0, returns exact base_scores on cand_mask (Top-20 identical to B)."""
    B, n_items = base_scores.shape
    out = np.full((B, n_items), -np.inf, dtype=np.float64)
    if alpha == 0.0:
        return np.where(cand_mask, base_scores.astype(np.float64), -np.inf)
    if mode not in ("rrf", "zscore"):
        raise ValueError(f"unknown fusion mode {mode!r}")

    for r in range(B):
        idx = np.flatnonzero(cand_mask[r])
        if len(idx) == 0:
            continue
        b_v = base_scores[r, idx].astype(np.float64)
        s_v = sem_scores[r, idx].astype(np.float64)
        if mode == "rrf":
            ord_b = np.lexsort((idx, -b_v))
            ord_s = np.lexsort((idx, -s_v))
            rank_b = np.empty(len(idx), dtype=np.float64)
            rank_s = np.empty(len(idx), dtype=np.float64)
            rank_b[ord_b] = np.arange(1, len(idx) + 1, dtype=np.float64)
            rank_s[ord_s] = np.arange(1, len(idx) + 1, dtype=np.float64)
            out[r, idx] = (1.0 - alpha) / (rrf_k + rank_b) + alpha / (rrf_k + rank_s)
        else:
            sb = b_v.std()
            ss = s_v.std()
            zb = np.zeros_like(b_v) if sb < 1e-12 else (b_v - b_v.mean()) / sb
            zs = np.zeros_like(s_v) if ss < 1e-12 else (s_v - s_v.mean()) / ss
            out[r, idx] = (1.0 - alpha) * zb + alpha * zs
    return out


class CandidateFusion(Recommender):
    """Temporal Ensemble (alpha=0) and Semantic Ensemble (RRF / Z-score reranking over candidate set C_u)."""

    def fit(self, ctx: Context, seed: int) -> CandidateFusion:
        p = self.params
        self.R = ctx.R.tocsr()
        self.alpha = float(p.get("alpha", 0.0))
        self.mode = str(p.get("fusion_mode", "rrf"))
        self.rrf_k = int(p.get("rrf_k", 60))
        self.top_knn = int(p.get("top_knn", 200))
        self.top_seq = int(p.get("top_seq", 200))
        self.top_base = int(p.get("top_base", 20))
        runs = Path(p.get("runs_dir", "runs"))

        knn_cfg, seq_cfg = p["knn_component"], p["seq_component"]
        self.w_knn = float(p.get("w_knn", 0.25))
        self.w_seq = float(p.get("w_seq", 0.75))
        self.m_knn = load_component(ctx, knn_cfg["model"], knn_cfg["campaign"], seed, runs)
        self.m_seq = load_component(ctx, seq_cfg["model"], seq_cfg["campaign"], seed, runs)

        self.sem_kind = str(p.get("sem_source", "cosine"))
        self.m_sem: Recommender | None = None
        self.S_u = self.S_i = None
        if self.alpha > 0.0:
            if self.sem_kind == "cosine":
                from vbr.models.ease import load_item_embeddings_for_catalog
                from vbr.models.profile_gcn import build_basket_user_profiles

                S_i, has_i = load_item_embeddings_for_catalog(
                    ctx, str(p.get("item_source", "qwen")), str(p.get("cache_dir", "data/features"))
                )
                hl = p.get("user_half_life_days", 90.0)
                S_u, _ = build_basket_user_profiles(ctx, S_i, has_i, None if hl is None else float(hl))
                norms = np.linalg.norm(S_i, axis=1, keepdims=True)
                X_i = np.where(norms > 1e-12, S_i / np.maximum(norms, 1e-12), 0.0)
                self.S_u, self.S_i = S_u.astype(np.float32), X_i.astype(np.float32)
            else:
                sem_cfg = p["sem_component"]
                self.m_sem = load_component(ctx, sem_cfg["model"], sem_cfg["campaign"], seed, runs)
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        seen = self.R[rows].toarray() > 0
        s_knn = self.m_knn.score(rows)
        s_seq = self.m_seq.score(rows)
        base = self.w_knn * zscore_unseen(s_knn, seen) + self.w_seq * zscore_unseen(s_seq, seen)
        cand = build_candidate_mask(s_knn, s_seq, base, seen, self.top_knn, self.top_seq, self.top_base)
        if self.alpha == 0.0:
            return fuse_candidates(base, base, cand, alpha=0.0, mode=self.mode, rrf_k=self.rrf_k)
        if self.sem_kind == "cosine":
            assert self.S_u is not None and self.S_i is not None
            sem = (self.S_u[rows] @ self.S_i.T).astype(np.float64)
        else:
            assert self.m_sem is not None
            sem = self.m_sem.score(rows)
        return fuse_candidates(base, sem, cand, alpha=self.alpha, mode=self.mode, rrf_k=self.rrf_k)
