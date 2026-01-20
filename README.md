# X Algorithm Compensatory Scoring Proposals

Compensatory engineering improvements to X's recommendation algorithm ranking system.

## Overview

This repository contains analysis and proposed improvements to X's open-sourced For You feed algorithm. The core finding: Phoenix ranks candidates using only `P(favorite)`, ignoring 18 other computed predictions.

**Key Results:**
- NDCG@10: +34.2% improvement over baseline
- Satisfaction@10: +25.0% improvement
- Harmful content in top-10: 7.65% → 0%
- Gap to optimal ranking closed: 91.4%

## Repository Structure

```
x-algorithm-proposals/
├── src/
│   ├── scorers/
│   │   ├── non_linear_scorer.rs      # MLP interaction learning
│   │   ├── diversity_scorer.rs       # 5-dimension diversity
│   │   └── satisfaction_predictor.rs # Satisfaction calibration
│   ├── rerankers/
│   │   └── listwise_reranker.rs      # Contextual reranking
│   ├── filters/
│   │   └── graduated_visibility.rs   # 5-level visibility
│   ├── models/
│   │   └── improved_ranker.py        # JAX/Haiku model
│   └── benchmark/
│       ├── golden_dataset.py         # Benchmark data generator
│       ├── evaluation.py             # Evaluation harness
│       └── export_results.py         # Results exporter
│       └── results/                   # Generated results (JSON/CSV)
├── docs/
│   ├── IMPLEMENTATION_PROPOSAL.md    # Technical specification
│   └── COMPLETE_FINDINGS_REPORT.md   # Full analysis report
├── Cargo.toml
└── README.md
```

## Quick Start

### Run Benchmark

```bash
# Navigate to benchmark directory
cd src/benchmark

# Run evaluation (generates console output)
python evaluation.py

# Export results to JSON/CSV
python export_results.py

# Results saved to src/benchmark/results/
```

### Expected Output

```
ESMC vs Phoenix NDCG@10 improvement: +34.2%
Gap to Oracle closed: 91.4%
Harmful content reduction: +100.0%
```

### Build Rust Components (Optional)

```bash
cargo build --release
cargo run --bin demo
```

## Proposals Summary

| # | Component | Problem | Solution |
|---|-----------|---------|----------|
| 1 | NonLinearScorer | Linear scoring misses interactions | MLP learns non-linear effects |
| 2 | ListwiseReranker | Candidate isolation prevents comparison | Two-stage reranking |
| 3 | DiversityScorer | Only author diversity implemented | 5-dimension scoring |
| 4 | SatisfactionPredictor | Engagement ≠ satisfaction | Calibration layer |
| 5 | GraduatedVisibility | Binary show/hide too coarse | 5-level visibility |

## Benchmark Methodology

**Dataset:** 200 queries × 20 candidates = 4,000 test cases (synthetic)

**Quality Tiers:**
- HIGH_QUALITY: Moderate engagement, high satisfaction
- MEDIUM_QUALITY: Average engagement/satisfaction
- LOW_QUALITY (Clickbait): High engagement, low satisfaction
- HARMFUL: High engagement (controversy), very low satisfaction

**Metrics:**
- NDCG@K: Ranking quality (higher = better)
- Satisfaction@K: User value (higher = better)
- Harmful Ratio: Problematic content exposure (lower = better)

## Results

See `src/benchmark/results/` for raw data:
- `benchmark_results.json` - Aggregate metrics + improvements
- `benchmark_results.csv` - Tabular aggregate data
- `benchmark_per_query.csv` - Per-query breakdown

## Limitations

See [docs/COMPLETE_FINDINGS_REPORT.md](docs/COMPLETE_FINDINGS_REPORT.md#limitations) for detailed limitations.

**Key limitations:**
1. Synthetic benchmark data (not real X engagement/satisfaction labels)
2. Satisfaction signals are proxy-based (no ground truth surveys)
3. Rust implementations are proof-of-concept, not production-optimized
4. No A/B testing on live traffic
5. Topic clustering for diversity not implemented

## License

Apache-2.0 (matching upstream x-algorithm license)

## References

- Original algorithm: [xai-org/x-algorithm](https://github.com/xai-org/x-algorithm)
- Phoenix scoring bug: `phoenix/runners.py:343-345`
- Full analysis: [docs/COMPLETE_FINDINGS_REPORT.md](docs/COMPLETE_FINDINGS_REPORT.md)
