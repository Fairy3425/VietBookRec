# VietBookRec — Temporal & Semantic Vietnamese Book Recommendation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, modular recommender systems benchmark and library built on **1.36M Vietnamese book reviews** with original purchase timestamps, evaluating **14 main benchmark configurations**, **1 confirmatory backbone control**, and **3 RLMRec ablation configurations** (**18 locked benchmark entries total**) across two future holdout windows (`test` and `test2`, **6,094 unique users**).

VietBookRec combines **exponential temporal recency weighting**, **closed-form semantic linear autoencoders (Semantic EASE)**, **LLM-enhanced graph alignment (RLMRec & AlphaRec)**, and **two-stage candidate fusion** under a strict, leakage-free global temporal evaluation protocol. The canonical `main` / `control` / `ablation` taxonomy is defined in a single source of truth at `src/vbr/models/catalog.py`.

---

## Highlights & Benchmark Results

All 18 locked configurations are evaluated on full-catalog ranking (seen items masked, no negative sampling) across two non-overlapping 180-day future windows (`test` and `test2`) with 10,000-resample user-clustered paired bootstrap, Holm correction, and practical equivalence threshold $\delta = 0.002$ NDCG@20. Deterministic models run once (`seed = 17`), stochastic neural/ensemble models are averaged across 3 fixed seeds `(17, 42, 2026)`, and two exploratory ablations (`rlmrec-raw`, `rlmrec-shuffled`) run 1 seed (`17`) per the locked manifest.

### Key Findings

- **Temporal recency delivers the largest, most consistent gains across every model family:** adding purchase-age decay improves pooled `NDCG@20` by **+0.01416** on UserKNN, **+0.00624** on ItemKNN, **+0.00788** on LightGCN ($p_{\text{Holm}} < 0.0001$), and **+0.01342** on EASE (exploratory).
- **Semantic representations improve the graph backbone and expand catalog discovery:** `RLMRec User–Item Alignment` outperforms the matched `Time-Weighted Graph Backbone` (**+0.00236** pooled `NDCG@20`, 95% CI `[+0.00073, +0.00400]` spanning $\delta = 0.002$, $p_{\text{Holm}} = 0.0076$; **+0.00592** `Recall@20`, $p_{\text{Holm}} = 0.0004$), while `Semantic EASE` and `Time-Aware AlphaRec` raise `Coverage@20` to **63–80%**. Standalone neural/semantic graph models still trail `Time-Weighted UserKNN` on ranking accuracy (`RLMRec-UI − Time-Weighted UserKNN = −0.00677` pooled `NDCG@20`, exploratory).
- **Semantic Ensemble leads ranking accuracy, with a small practical margin over Temporal Ensemble:** `Semantic Ensemble` ranks first on both windows (**0.05362** `test`, **0.04073** `test2`); its pooled gain over `Temporal Ensemble` (**+0.00061**, $p_{\text{Holm}} = 0.0076$) is statistically significant after Holm but practically equivalent under TOST within $\pm 0.002$.
- **Exploratory RLMRec ablations clarify where semantic gains come from:** shuffling item profiles within popularity strata drops accuracy sharply (`RLMRec-UI − RLMRec-Shuffled = +0.00679` pooled `NDCG@20`, 1 seed for `rlmrec-shuffled`), cleaned static metadata encoded directly with `bge-m3` is practically equivalent to `Qwen3-4B` summaries on `NDCG@20` (`RLMRec-UI − RLMRec-Raw = −0.00033` pooled `NDCG@20`, 95% CI `[−0.00197, +0.00130]`, `p = 0.7034`, 1 seed for `rlmrec-raw`, TOST-equivalent within $\pm 0.002$), and disabling user-profile temporal decay (`h_u = ∞`) yields `RLMRec-NoDecay − RLMRec-UI = +0.00281` pooled `NDCG@20` (3 seeds).

### Main Benchmark Configurations (14 Models)

The 14 core benchmark models span four groups: **5 Baselines**, **4 Temporal**, **3 Semantic**, and **2 Ensembles** (`role="main"` in `src/vbr/models/catalog.py`).

| Model | Group | CLI Slug | Seeds | `test` NDCG@20 | `test` Cov@20 | `test2` NDCG@20 | `test2` Cov@20 |
|---|---|---|---:|---:|---:|---:|---:|
| **Semantic Ensemble** | Ensemble | `semantic-ensemble` | 3 | **0.05362** | 0.3980 | **0.04073** | 0.3687 |
| Temporal Ensemble | Ensemble | `temporal-ensemble` | 3 | 0.05301 | 0.3598 | 0.04003 | 0.3425 |
| Semantic EASE | Semantic | `semantic-ease` | 1 | 0.05101 | 0.6331 | 0.03814 | 0.6833 |
| Time-Weighted UserKNN | Temporal | `time-weighted-user-knn` | 1 | 0.05063 | 0.3887 | 0.03819 | 0.3642 |
| Time-Weighted EASE | Temporal | `time-weighted-ease` | 1 | 0.04898 | 0.3562 | 0.03769 | 0.3334 |
| Time-Weighted ItemKNN | Temporal | `time-weighted-item-knn` | 1 | 0.04458 | 0.6193 | 0.03576 | 0.5762 |
| RLMRec User–Item Alignment | Semantic | `rlmrec-ui` | 3 | 0.04174 | 0.2887 | 0.03470 | 0.2687 |
| Time-Weighted LightGCN | Temporal | `time-weighted-lightgcn` | 3 | 0.03928 | 0.3681 | 0.03238 | 0.3333 |
| Time-Aware AlphaRec | Semantic | `time-aware-alpharec` | 3 | 0.03920 | **0.8031** | 0.03282 | **0.7643** |
| SASRec | Baseline | `sasrec` | 3 | 0.03823 | 0.4839 | 0.02928 | 0.4109 |
| ItemKNN | Baseline | `item-knn` | 1 | 0.03815 | 0.4784 | 0.02948 | 0.4208 |
| UserKNN | Baseline | `user-knn` | 1 | 0.03515 | 0.2611 | 0.02624 | 0.2241 |
| EASE | Baseline | `ease` | 1 | 0.03508 | 0.2679 | 0.02509 | 0.2320 |
| LightGCN | Baseline | `lightgcn` | 3 | 0.03121 | 0.3991 | 0.02521 | 0.3619 |

### Control & Ablation Configurations (4 Diagnostic Entries)

Four additional locked configurations (`1 control` + `3 ablation` in `src/vbr/models/catalog.py`) support confirmatory backbone verification and RLMRec diagnostic ablations:

| Configuration | Role | CLI Slug | Seeds | `test` NDCG@20 | `test` Cov@20 | `test2` NDCG@20 | `test2` Cov@20 | Diagnostic Purpose |
|---|---|---|---:|---:|---:|---:|---:|---|
| Time-Weighted Graph Backbone | `control` | `graph-time-backbone` | 3 | 0.03928 | 0.3681 | 0.03238 | 0.3333 | 8-trial backbone selection (`BPR`/`SSM`, `dot`/`cosine`, `L∈{1,3}`) & locked Family B comparator; winning config (`L=3`, BPR-dot, `h=45d`) matches `Time-Weighted LightGCN` identically. |
| RLMRec without User Decay | `ablation` | `rlmrec-no-decay` | 3 | 0.04494 | 0.2742 | 0.03686 | 0.2518 | Disables user-profile decay (`h_u = ∞`) while keeping graph decay (`h=45d`); `RLMRec-NoDecay − RLMRec-UI = +0.00281` pooled NDCG@20 (3 seeds, exploratory). |
| RLMRec with Raw Metadata | `ablation` | `rlmrec-raw` | 1 | 0.04283 | 0.2983 | 0.03427 | 0.2803 | Encodes cleaned static metadata directly with `bge-m3` (no `Qwen3-4B`); TOST-equivalent to `rlmrec-ui` on NDCG@20 (`RLMRec-UI − RLMRec-Raw = −0.00033` pooled, 1 seed, exploratory). |
| RLMRec with Shuffled Profiles | `ablation` | `rlmrec-shuffled` | 1 | 0.03609 | 0.2747 | 0.02688 | 0.2637 | Popularity-stratified negative control; `RLMRec-UI − RLMRec-Shuffled = +0.00679` pooled NDCG@20 (1 seed, exploratory). |

*Complete aggregate metrics and paired bootstrap statistics for all 18 locked configurations are available in `results/summary_test_test2.csv` and `results/final_test_test2.json`.*

### Statistical Contrasts (Confirmatory Families, Pooled `test` + `test2`, 6,094 Unique Users)

| Family | Contrast | `test` Δ | `test2` Δ | Pooled Δ [95% CI] | $p_{\text{Holm}}$ | Verdict ($\delta = 0.002$) |
|---|---|---:|---:|---:|---:|---|
| **Temporal Decay** | Time-Weighted UserKNN − UserKNN | +0.01548 | +0.01195 | **+0.01416** [+0.01128, +0.01701] | `< 0.0001` | Better |
| **Temporal Decay** | Time-Weighted ItemKNN − ItemKNN | +0.00643 | +0.00628 | **+0.00624** [+0.00466, +0.00785] | `< 0.0001` | Better |
| **Temporal Decay** | Time-Weighted LightGCN − LightGCN | +0.00807 | +0.00717 | **+0.00788** [+0.00537, +0.01040] | `< 0.0001` | Better |
| **Semantic** | RLMRec User–Item Alignment − Time-Weighted Graph Backbone | +0.00246 | +0.00232 | **+0.00236** [+0.00073, +0.00400] | `0.0076` | Better (CI spans $\delta$) |
| **Semantic** | Semantic Ensemble − Temporal Ensemble | +0.00060 | +0.00069 | **+0.00061** [+0.00019, +0.00104] | `0.0076` | Equivalent (TOST) |

---

## Quickstart (CPU — No GPU or Data Required)

Install the base package and run the self-contained CPU quickstart in ~2 seconds:

```bash
python -m venv .venv
# Activate your virtual environment, then install:
pip install -e .

# Optional extras:
pip install -e ".[demo]"   # Streamlit for the interactive demo
pip install -e ".[ml]"     # PyTorch + Transformers for neural & LLM models
pip install -e ".[dev]"    # Pytest + Ruff for testing and linting
pip install -e ".[all]"    # All optional dependencies

# Run the synthetic CPU quickstart (fits KNN, Time-Weighted KNN, EASE & Semantic EASE):
python scripts/quickstart_cpu.py
```

---

## Interactive Streamlit Demo

Launch the interactive demo:

```bash
python -m streamlit run app_demo/app.py
```

- **Gợi ý sách:** Select a sample reader profile, compare Top-5 recommendations from static `UserKNN` against `Time-Weighted UserKNN`, `Time-Weighted EASE`, or `Semantic EASE`, adjust the temporal half-life slider (`15–365 days` or `off`) with live per-purchase recency weights, toggle the simulated later purchase reveal, and expand the `Semantic EASE` sandbox to score recommendations from 2–5 favorite books.
- **Benchmark:** Defaults to the **14 main benchmark configurations** (Top-5 window comparison and full 14-model ranking) with an optional toggle to inspect all **18 locked configurations** (`+1` backbone control, `+3` RLMRec ablations), alongside paired bootstrap / Holm statistical tables loaded directly from `results/`.

Works immediately out-of-the-box in Public Mode without requiring local datasets or GPU checkpoints.

---

## Testing & Code Quality

```bash
ruff check --no-cache src tests app_demo scripts
pytest -q
```

---

## Repository Structure

```text
├── app_demo/             # Interactive Streamlit app & holdout guard
├── configs/
│   ├── data.yaml         # Global temporal split & 5-core settings
│   ├── benchmark_manifest.json
│   └── models/           # 18 locked configs (14 main, 1 backbone control, 3 ablations)
├── results/              # Aggregate holdout benchmark metrics & bootstrap stats
├── scripts/
│   └── quickstart_cpu.py # Self-contained CPU quickstart
├── src/vbr/
│   ├── data/             # Tiki crawler, normalizer, leakage-free temporal builder
│   ├── eval/             # Full-catalog metrics, bootstrap/Holm evaluator, benchmark runner
│   ├── features/         # LLM item profile generation (Qwen3-4B) & bge-m3 encoding
│   ├── models/           # KNN, EASE, Semantic EASE, SASRec, LightGCN, RLMRec, AlphaRec, Fusion
│   ├── protocol.py       # Protocol lock guard
│   ├── run.py            # Unified training & evaluation CLI
│   └── tuning.py         # Automated grid-edge extension
├── tests/                # Anti-leakage, mathematical, model, and pipeline unit tests
└── PROTOCOL.md           # Locked evaluation protocol
```

---

## Data & Privacy

Raw platform reviews, user identifiers, and per-user prediction tables are excluded from this repository to protect user privacy and respect source platform terms. All model implementations, configurations, unit tests, aggregate benchmark results, and the interactive CPU demo are fully self-contained and reproducible.

## License

Released under the [MIT License](LICENSE).
