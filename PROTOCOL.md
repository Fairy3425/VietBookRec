# VietBookRec — Evaluation Protocol

> **Status: LOCKED**

This document specifies the leakage-free temporal evaluation protocol used across all models in **VietBookRec**.

---

## 1. Dataset & Temporal Split (`configs/data.yaml`)

- **Domain:** Vietnamese book interactions from Tiki (1.36M reviews with verified purchase timestamps `purchased_at`).
- **Global Temporal Cutoffs:**
  - `val`: 180-day target window starting at the 80th percentile of purchase timestamps (`2022-09-29`).
  - `test`: 180-day target window starting at the 90th percentile of purchase timestamps (`2023-07-14`).
  - `test2`: second non-overlapping 180-day holdout window immediately following `test` (`2024-01-10`).
- **Per-Cutoff 5-Core & Basket Integrity:**
  - For each cutoff $T$, the user cohort and item catalog are computed strictly from pre-cutoff purchases ($t < T$).
  - Multi-item baskets (same user and `purchased_at`) are never split across train and evaluation windows.
  - Previously purchased items are masked from candidate rankings; out-of-catalog targets remain in the denominator as misses.
- **Strict Feature Isolation:**
  - Item semantic profiles are generated solely from static catalog metadata (title, author, category, cleaned description) using `Qwen3-4B-Instruct-2507` and encoded with `BAAI/bge-m3`.
  - All temporal weights, semantic priors, user profile aggregations, and negative samplers consume only interactions before the phase cutoff.

---

## 2. Benchmarked Models (`configs/models/`)

All 18 benchmarked models share the identical data loader, masking rules, tuning budget, and evaluation pipeline:

1. **Static Baselines:** `user-knn`, `item-knn`, `sasrec`, `lightgcn`, `ease`
2. **Temporal Recency Models:** `time-weighted-user-knn`, `time-weighted-item-knn`, `time-weighted-lightgcn`, `graph-time-backbone`, `time-weighted-ease`
3. **LLM-Enhanced Semantic Models:** `semantic-ease`, `rlmrec-ui`, `rlmrec-raw`, `rlmrec-shuffled`, `rlmrec-no-decay`, `time-aware-alpharec`
4. **Candidate Fusion Ensembles:** `temporal-ensemble`, `semantic-ensemble`

---

## 3. Metrics & Statistical Testing

- **Full-Catalog Evaluation (no negative sampling):** `NDCG@20` (primary), `Recall@20`, `HitRate@20`, `MRR@20`, `NDCG@10`, `Coverage@20`, and `Novelty@20`.
- **Reproducibility:** Fixed seeds `[17, 42, 2026]` for all stochastic models (deterministic models run once).
- **Hypothesis Testing (`vbr.eval.final`):**
  - Per-user metrics are averaged across seeds and pooled across `test` and `test2` (**6,094 unique users**).
  - Paired user-clustered bootstrap (**10,000 resamples**, seed `2026`) with Holm-Bonferroni correction across confirmatory families:
    - **Temporal Decay Family:** `time-weighted-user-knn` vs. `user-knn`, `time-weighted-item-knn` vs. `item-knn`, `time-weighted-lightgcn` vs. `lightgcn`.
    - **Semantic Representation Family:** `rlmrec-ui` vs. `graph-time-backbone`, `semantic-ensemble` vs. `temporal-ensemble`.
