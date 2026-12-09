"""LightGCN (He et al., SIGIR 2020) with optional temporal edge weighting and cosine/SSM objectives.

Score(u, i) = <e_u, e_i> (or cosine similarity) with e = mean over layers 0..L of A_hat^l E0,
where A_hat = D^-1/2 A D^-1/2 on the user-item bipartite graph. Setting L = 0 reduces to
matrix factorization trained with BPR.

Edge weights: when `ctx.W` is set and not all ones, weights enter (1) the normalized adjacency
matrix and/or (2) the pairwise loss according to `weight_target` ("both", "graph", or "loss").
`ctx.R` remains binary so seen-item masking and negative sampling stay unchanged.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from vbr.models.base import Context
from vbr.models.neural import NegativeSampler, TorchRecommender


def normalized_adjacency(R: sp.csr_matrix) -> sp.coo_matrix:
    n_u, n_i = R.shape
    A = sp.bmat([[None, R], [R.T, None]], format="csr").astype(np.float32)
    deg = np.asarray(A.sum(axis=1)).ravel()
    d = np.zeros_like(deg)
    d[deg > 0] = deg[deg > 0] ** -0.5
    D = sp.diags(d)
    assert A.shape == (n_u + n_i, n_u + n_i)
    return (D @ A @ D).tocoo()


def bpr_objective(diff: torch.Tensor, e0u: torch.Tensor, e0i: torch.Tensor, e0j: torch.Tensor, reg: float,
                  w: torch.Tensor | None = None) -> torch.Tensor:
    """diff = score(u, i+) - score(u, i-); e0* = layer-0 rows of the batch. w = None: standard unweighted BPR."""
    bpr = -F.logsigmoid(diff)
    if w is None:
        l2 = (e0u.pow(2).sum() + e0i.pow(2).sum() + e0j.pow(2).sum()) / (2 * len(diff))
        return bpr.mean() + reg * l2
    l2_b = (e0u.pow(2).sum(1) + e0i.pow(2).sum(1) + e0j.pow(2).sum(1)) / 2
    return (w * (bpr + reg * l2_b)).sum() / w.sum().clamp(min=1e-8)


def to_torch_sparse(m: sp.coo_matrix, device: torch.device) -> torch.Tensor:
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    val = torch.from_numpy(m.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, m.shape, check_invariants=False).coalesce().to(device)


class _Net(torch.nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int, layers: int, adj: torch.Tensor | None) -> None:
        super().__init__()
        self.n_users, self.layers, self.adj = n_users, layers, adj
        self.emb = torch.nn.Embedding(n_users + n_items, dim)
        torch.nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.emb.weight
        if self.layers == 0:
            out = e
        else:
            acc, cur = e, e
            for _ in range(self.layers):
                cur = torch.sparse.mm(self.adj, cur)
                acc = acc + cur
            out = acc / (self.layers + 1)
        return out[: self.n_users], out[self.n_users :]


def sample_negatives_without_replacement(R: sp.csr_matrix, users: np.ndarray, k: int,
                                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to k distinct unseen items per user uniformly without replacement via exact rank bijection.
    Returns (neg_ids, valid_mask) of shape (len(users), k); padded slots have id=0 and valid=False."""
    if not R.has_sorted_indices:
        R.sort_indices()
    n_items = R.shape[1]
    neg = np.zeros((len(users), k), dtype=np.int64)
    valid = np.zeros((len(users), k), dtype=bool)
    indptr, indices = R.indptr, R.indices
    for row, u in enumerate(users):
        pos = indices[indptr[u] : indptr[u + 1]]
        n_pos = len(pos)
        n_unseen = n_items - n_pos
        if n_unseen <= 0:
            continue
        if n_unseen <= k:
            ranks = np.arange(n_unseen, dtype=np.int64)
            if n_pos > 0:
                gap = pos - np.arange(n_pos, dtype=np.int64)
                unseen = ranks + np.searchsorted(gap, ranks, side="right")
            else:
                unseen = ranks
            neg[row, :n_unseen] = unseen
            valid[row, :n_unseen] = True
            continue
        ranks = rng.choice(n_unseen, size=k, replace=False)
        if n_pos > 0:
            gap = pos - np.arange(n_pos, dtype=np.int64)
            neg[row] = ranks + np.searchsorted(gap, ranks, side="right")
        else:
            neg[row] = ranks
        valid[row] = True
    return neg, valid


def ssm_objective(pos_logits: torch.Tensor, neg_logits: torch.Tensor, neg_valid: torch.Tensor,
                  tau: float, reg_tensors: list[torch.Tensor], reg: float,
                  weights: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted Sampled Softmax loss skipping positives with 0 valid negatives and masking padded negatives."""
    has_neg = neg_valid.any(dim=1)
    if not has_neg.any():
        return pos_logits.sum() * 0.0
    pl = pos_logits[has_neg] / tau
    nl = neg_logits[has_neg] / tau
    nv = neg_valid[has_neg]
    nl_masked = nl.masked_fill(~nv, float("-inf"))
    denom = torch.logaddexp(pl, torch.logsumexp(nl_masked, dim=1))
    per = denom - pl
    if weights is None:
        rank = per.mean()
    else:
        w = weights[has_neg]
        rank = (per * w).sum() / w.sum().clamp_min(1e-12)
    l2 = (sum(t.pow(2).sum() for t in reg_tensors) / max(len(pl), 1)) if (reg > 0 and reg_tensors) else 0.0
    return rank + reg * l2


class LightGCN(TorchRecommender):
    def _setup(self, ctx: Context, rng: np.random.Generator) -> None:
        p = self.params
        self.R_csr = ctx.R.tocsr()
        R = self.R_csr
        layers = int(p["layers"])
        self.score_mode = str(p.get("score_mode", "dot"))
        self.loss_mode = str(p.get("loss_mode", "bpr"))
        if self.score_mode not in ("dot", "cosine"):
            raise ValueError(f"unknown score_mode {self.score_mode!r}")
        if self.loss_mode not in ("bpr", "ssm"):
            raise ValueError(f"unknown loss_mode {self.loss_mode!r}")
        self.ssm_negatives = int(p.get("ssm_negatives", 128))
        self.ssm_tau = float(p.get("ssm_tau", 0.1))
        coo = R.tocoo()
        self.pos_u, self.pos_i = coo.row.astype(np.int64), coo.col.astype(np.int64)
        self.w: np.ndarray | None = None
        graph = R
        if ctx.W is not None:
            if ctx.W.shape != R.shape:
                raise ValueError("ctx.W must have the shape of ctx.R")
            w = np.asarray(ctx.W.tocsr()[self.pos_u, self.pos_i]).ravel().astype(np.float32)
            if (w < 0).any() or (w > 1).any():
                raise ValueError("edge weights must lie in [0, 1]")
            target = str(p.get("weight_target", "both"))
            if target not in ("both", "graph", "loss"):
                raise ValueError(f"unknown weight_target {target!r}")
            if not np.all(w == 1.0):
                keep = w > 0
                if target in ("both", "graph"):
                    graph = sp.csr_matrix((w[keep], (self.pos_u[keep], self.pos_i[keep])), shape=R.shape)
                else:
                    graph = sp.csr_matrix((np.ones(int(keep.sum())), (self.pos_u[keep], self.pos_i[keep])),
                                          shape=R.shape)
                self.pos_u, self.pos_i = self.pos_u[keep], self.pos_i[keep]
                self.w = w[keep] if target in ("both", "loss") else None
        adj = to_torch_sparse(normalized_adjacency(graph), self.device) if layers > 0 else None
        self.net = _Net(R.shape[0], R.shape[1], int(p["dim"]), layers, adj).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(p["lr"]))
        self.sampler = NegativeSampler(R)  # binary R: zero-weight edges are still known positives
        self.adt = p.get("adt")
        if self.adt not in (None, "tce", "rce"):
            raise ValueError(f"unknown adt {self.adt!r}")
        if self.adt and self.w is not None:
            raise ValueError("ADT is not combined with edge weights (not a registered variant)")
        self.step = 0  # batches done, for the T-BPR drop-rate schedule
        self.batches_per_epoch = max(1, -(-len(self.pos_u) // int(p["batch_size"])))

    def _drop_rate(self) -> float:
        eps_max, warm = float(self.params["eps_max"]), float(self.params["warmup_epochs"])
        return min(eps_max * self.step / (warm * self.batches_per_epoch), eps_max)

    def _batch_loss(self, diff: torch.Tensor, e0u: torch.Tensor, e0i: torch.Tensor, e0j: torch.Tensor, reg: float,
                    wt: torch.Tensor | None) -> torch.Tensor:
        p = self.params
        if self.adt == "tce" and float(p["eps_max"]) > 0:
            n_drop = int(self._drop_rate() * len(diff))
            if n_drop > 0:  # keep the pairs with the smallest BPR loss
                keep = torch.argsort(-F.logsigmoid(diff.detach()))[: len(diff) - n_drop]
                diff, e0u, e0i, e0j = diff[keep], e0u[keep], e0i[keep], e0j[keep]
            return bpr_objective(diff, e0u, e0i, e0j, reg)
        if self.adt == "rce" and float(p["b"]) > 0:
            return bpr_objective(diff, e0u, e0i, e0j, reg, torch.sigmoid(diff.detach()).pow(float(p["b"])))
        return bpr_objective(diff, e0u, e0i, e0j, reg, wt)

    def _reg_tensors(self, ut: torch.Tensor, it: torch.Tensor, jt: torch.Tensor | None = None) -> list[torch.Tensor]:
        if getattr(self.net, "emb", None) is None:
            return []
        e0, nu = self.net.emb.weight, self.net.n_users
        out = [e0[ut], e0[nu + it]]
        if jt is not None:
            out.append(e0[nu + jt])
        return out

    def _train_epoch(self, rng: np.random.Generator) -> float:
        p, n = self.params, len(self.pos_u)
        bs, reg = int(p["batch_size"]), float(p["reg"])
        order = rng.permutation(n)
        total = 0.0
        for s in range(0, n, bs):
            idx = order[s : s + bs]
            u, i = self.pos_u[idx], self.pos_i[idx]
            ut, it = torch.from_numpy(u).to(self.device), torch.from_numpy(i).to(self.device)
            users, items = self._embeddings()
            wt = None if self.w is None else torch.from_numpy(self.w[idx]).to(self.device)
            if self.loss_mode == "ssm":
                neg_np, nv_np = sample_negatives_without_replacement(self.R_csr, u, self.ssm_negatives, rng)
                jt = torch.from_numpy(neg_np).to(self.device)
                nv = torch.from_numpy(nv_np).to(self.device)
                eu, ei, ej = users[ut], items[it], items[jt]
                if self.score_mode == "cosine":
                    eu = F.normalize(eu, dim=-1, eps=1e-8)
                    ei = F.normalize(ei, dim=-1, eps=1e-8)
                    ej = F.normalize(ej, dim=-1, eps=1e-8)
                pos_l = (eu * ei).sum(dim=-1)
                neg_l = (eu.unsqueeze(1) * ej).sum(dim=-1)
                loss = ssm_objective(pos_l, neg_l, nv, self.ssm_tau, self._reg_tensors(ut, it), reg, wt)
            else:
                j = self.sampler.sample(u, rng)
                jt = torch.from_numpy(j).to(self.device)
                eu, ei, ej = users[ut], items[it], items[jt]
                if self.score_mode == "cosine":
                    eu = F.normalize(eu, dim=-1, eps=1e-8)
                    ei = F.normalize(ei, dim=-1, eps=1e-8)
                    ej = F.normalize(ej, dim=-1, eps=1e-8)
                if getattr(self.net, "emb", None) is not None:
                    e0, nu = self.net.emb.weight, self.net.n_users
                    loss = self._batch_loss((eu * ei).sum(1) - (eu * ej).sum(1), e0[ut], e0[nu + it], e0[nu + jt],
                                            reg, wt)
                else:
                    zero = eu.new_zeros((1,))
                    loss = self._batch_loss((eu * ei).sum(1) - (eu * ej).sum(1), zero, zero, zero, 0.0, wt)
            extra = self._extra_loss(users, items, ut, it)
            if extra is not None:
                loss = loss + extra
            self.step += 1
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * len(idx)
        return total / max(n, 1)

    # Hooks for semantic profile variants (vbr.models.profile_gcn); standard LightGCN path is unchanged.
    def _embeddings(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net.propagate()

    def _extra_loss(self, users: torch.Tensor, items: torch.Tensor, ut: torch.Tensor, it: torch.Tensor
                    ) -> torch.Tensor | None:
        return None

    def _scores(self, rows: np.ndarray) -> torch.Tensor:
        users, items = self._embeddings()
        u_emb = users[torch.from_numpy(rows).to(self.device)]
        if self.score_mode == "cosine":
            u_emb = F.normalize(u_emb, dim=-1, eps=1e-8)
            items = F.normalize(items, dim=-1, eps=1e-8)
        return u_emb @ items.T
