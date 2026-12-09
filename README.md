# VietBookRec — Temporal & Semantic Vietnamese Book Recommendation

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, modular recommender systems benchmark and library built on **1.36M Vietnamese book interactions** with original purchase timestamps, evaluating **18 models** across two future holdout windows (`test` and `test2`, **6,094 unique users**).

VietBookRec combines **exponential temporal recency weighting**, **closed-form semantic linear autoencoders (Semantic EASE)**, **LLM-enhanced graph alignment (RLMRec & AlphaRec)**, and **two-stage candidate fusion** under a strict, leakage-free global temporal evaluation protocol.

---

## Highlights & Benchmark Results

All models are evaluated on full-catalog ranking (seen items masked, no negative sampling) across two non-overlapping 180-day future windows (`test` and `test2`) with fixed seeds `(17, 42, 2026)` and 10,000-resample user-clustered paired bootstrap with Holm correction.

### Key Findings

- **Temporal recency delivers large, consistent gains across every model family:** adding purchase-age decay boosts `NDCG@20` by **+0.01416** on UserKNN, **+0.00624** on ItemKNN, **+0.00788** on LightGCN, and **+0.01342** on EASE ($p_{\text{Holm}} < 0.0001$).
- **LLM semantic representations improve both accuracy and catalog discovery:** `RLMRec User–Item Alignment` significantly outperforms the identical time-weighted graph backbone (**+0.00236** pooled NDCG@20, $p_{\text{Holm}} = 0.0076$), while `Semantic EASE` and `Time-Aware AlphaRec` raise catalog coverage to **63–80%**.
- **Semantic Ensemble achieves the best overall ranking accuracy** across both holdout windows (**0.05362** NDCG@20 on `test`, **0.04073** on `test2`).

### Top Leaderboard (Seed-Averaged Full-Catalog Metrics)

| Model | CLI Slug | Seeds | `test` NDCG@20 | `test` Cov@20 | `test2` NDCG@20 | `test2` Cov@20 |
|---|---|---:|---:|---:|---:|---:|
| **Semantic Ensemble** | `semantic-ensemble` | 3 | **0.05362** | 0.3980 | **0.04073** | 0.3687 |
| Temporal Ensemble | `temporal-ensemble` | 3 | 0.05301 | 0.3598 | 0.04003 | 0.3425 |
| Semantic EASE | `semantic-ease` | 1 | 0.05101 | 0.6331 | 0.03814 | 0.6833 |
| Time-Weighted UserKNN | `time-weighted-user-knn` | 1 | 0.05063 | 0.3887 | 0.03819 | 0.3642 |
| Time-Weighted EASE | `time-weighted-ease` | 1 | 0.04898 | 0.3562 | 0.03769 | 0.3334 |
| RLMRec without User Decay | `rlmrec-no-decay` | 3 | 0.04494 | 0.2742 | 0.03686 | 0.2518 |
| Time-Weighted ItemKNN | `time-weighted-item-knn` | 1 | 0.04458 | 0.6193 | 0.03576 | 0.5762 |
| RLMRec User–Item Alignment | `rlmrec-ui` | 3 | 0.04174 | 0.2887 | 0.03470 | 0.2687 |
| Time-Weighted LightGCN | `time-weighted-lightgcn` | 3 | 0.03928 | 0.3681 | 0.03238 | 0.3333 |
| Time-Aware AlphaRec | `time-aware-alpharec` | 3 | 0.03920 | **0.8031** | 0.03282 | **0.7643** |
| SASRec | `sasrec` | 3 | 0.03823 | 0.4839 | 0.02928 | 0.4109 |
| ItemKNN | `item-knn` | 1 | 0.03815 | 0.4784 | 0.02948 | 0.4208 |
| UserKNN | `user-knn` | 1 | 0.03515 | 0.2611 | 0.02624 | 0.2241 |
| EASE | `ease` | 1 | 0.03508 | 0.2679 | 0.02509 | 0.2320 |
| LightGCN | `lightgcn` | 3 | 0.03121 | 0.3991 | 0.02521 | 0.3619 |

*Complete aggregate metrics and paired bootstrap statistics for all 18 models are available in `results/summary_test_test2.csv` and `results/final_test_test2.json`.*

### Statistical Contrasts (Pooled `test` + `test2`, 6,094 Unique Users)

| Family | Contrast | `test` Δ | `test2` Δ | Pooled Δ [95% CI] | $p_{\text{Holm}}$ |
|---|---|---:|---:|---:|---:|
| **Temporal Decay** | Time-Weighted UserKNN − UserKNN | +0.01548 | +0.01195 | **+0.01416** [+0.01128, +0.01701] | `< 0.0001` |
| **Temporal Decay** | Time-Weighted ItemKNN − ItemKNN | +0.00643 | +0.00628 | **+0.00624** [+0.00466, +0.00785] | `< 0.0001` |
| **Temporal Decay** | Time-Weighted LightGCN − LightGCN | +0.00807 | +0.00717 | **+0.00788** [+0.00537, +0.01040] | `< 0.0001` |
| **Semantic** | RLMRec User–Item Alignment − Graph Backbone | +0.00246 | +0.00232 | **+0.00236** [+0.00073, +0.00400] | `0.0076` |
| **Semantic** | Semantic Ensemble − Temporal Ensemble | +0.00060 | +0.00069 | **+0.00061** [+0.00019, +0.00104] | `0.0076` |

---

## Quickstart (CPU — No GPU or Data Required)

Install the base package and run the self-contained CPU quickstart in ~2 seconds:

```bash
python -m venv .venv
# Activate your virtual environment, then install:
pip install -e .

# Optional extras:
pip install -e ".[demo]"   # Streamlit + Altair for the interactive demo
pip install -e ".[ml]"     # PyTorch + Transformers for neural & LLM models
pip install -e ".[dev]"    # Pytest + Ruff for testing and linting
pip install -e ".[all]"    # All optional dependencies

# Run the synthetic CPU quickstart (fits KNN, Time-Weighted KNN, EASE & Semantic EASE):
python scripts/quickstart_cpu.py
```

---

## Interactive Streamlit Demo

Launch the 3-tab interactive demo:

```bash
python -m streamlit run app_demo/app.py
```

- **Tab 1 — Model Comparison:** Side-by-side Top-K recommendations across collaborative, temporal, and semantic models.
- **Tab 2 — Interactive Book Sandbox:** Select 2–5 favorite Vietnamese books and get real-time CPU recommendations powered by **Semantic EASE**.
- **Tab 3 — Benchmark Results:** Interactive leaderboard, window comparison charts, and paired bootstrap / Holm statistical tables loaded directly from `results/`.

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
├── app_demo/             # 3-tab interactive Streamlit app & holdout guard
├── configs/
│   ├── data.yaml         # Global temporal split & 5-core settings
│   ├── benchmark_manifest.json
│   └── models/           # 18 model hyperparameter configs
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
