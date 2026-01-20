"""
Export benchmark results to JSON and CSV formats.

Run with: python export_results.py
Output: results/benchmark_results.json, results/benchmark_results.csv
"""

import json
import csv
import os
from pathlib import Path
from datetime import datetime

# Import our evaluation module
from evaluation import (
    run_benchmark,
    RankingMetrics,
    phoenix_baseline_ranker,
    weighted_scorer_ranker,
    esmc_improved_ranker,
    golden_oracle_ranker,
    RankingEvaluator,
    GoldenDatasetGenerator,
)


def export_results(num_queries: int = 200, seed: int = 42, output_dir: str = "results"):
    """
    Run benchmark and export results to JSON and CSV.

    Args:
        num_queries: Number of queries in benchmark
        seed: Random seed for reproducibility
        output_dir: Directory for output files
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate dataset
    print(f"Generating dataset ({num_queries} queries, seed={seed})...")
    generator = GoldenDatasetGenerator(seed=seed)
    dataset = generator.generate_dataset(num_queries=num_queries)

    # Define rankers
    rankers = {
        "phoenix_baseline": phoenix_baseline_ranker,
        "weighted_scorer": weighted_scorer_ranker,
        "esmc_improved": esmc_improved_ranker,
        "golden_oracle": golden_oracle_ranker,
    }

    # Evaluate all rankers
    evaluator = RankingEvaluator()
    results = {}
    per_query_results = {}

    for name, ranker_fn in rankers.items():
        print(f"Evaluating {name}...")
        aggregate, per_query = evaluator.evaluate_dataset(dataset, ranker_fn)
        results[name] = aggregate
        per_query_results[name] = per_query

    # Build JSON output
    json_output = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "num_queries": num_queries,
            "total_candidates": sum(len(q.candidates) for q in dataset),
            "seed": seed,
            "version": "1.0.0",
        },
        "aggregate_results": {
            name: metrics.to_dict() for name, metrics in results.items()
        },
        "improvements": {
            "ndcg_10": {
                "phoenix_baseline": results["phoenix_baseline"].ndcg_10,
                "esmc_improved": results["esmc_improved"].ndcg_10,
                "absolute_improvement": results["esmc_improved"].ndcg_10 - results["phoenix_baseline"].ndcg_10,
                "relative_improvement_pct": ((results["esmc_improved"].ndcg_10 - results["phoenix_baseline"].ndcg_10) / results["phoenix_baseline"].ndcg_10) * 100,
                "gap_to_oracle_closed_pct": ((results["esmc_improved"].ndcg_10 - results["phoenix_baseline"].ndcg_10) / (results["golden_oracle"].ndcg_10 - results["phoenix_baseline"].ndcg_10)) * 100,
            },
            "satisfaction_10": {
                "phoenix_baseline": results["phoenix_baseline"].satisfaction_10,
                "esmc_improved": results["esmc_improved"].satisfaction_10,
                "absolute_improvement": results["esmc_improved"].satisfaction_10 - results["phoenix_baseline"].satisfaction_10,
                "relative_improvement_pct": ((results["esmc_improved"].satisfaction_10 - results["phoenix_baseline"].satisfaction_10) / results["phoenix_baseline"].satisfaction_10) * 100,
            },
            "harmful_ratio": {
                "phoenix_baseline": results["phoenix_baseline"].harmful_ratio,
                "esmc_improved": results["esmc_improved"].harmful_ratio,
                "reduction_pct": ((results["phoenix_baseline"].harmful_ratio - results["esmc_improved"].harmful_ratio) / results["phoenix_baseline"].harmful_ratio) * 100 if results["phoenix_baseline"].harmful_ratio > 0 else 0,
            },
        },
    }

    # Write JSON
    json_path = output_path / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(json_output, f, indent=2)
    print(f"JSON results written to: {json_path}")

    # Build CSV output (aggregate metrics)
    csv_path = output_path / "benchmark_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            "ranker",
            "ndcg_5", "ndcg_10", "ndcg_20",
            "satisfaction_5", "satisfaction_10", "satisfaction_20",
            "high_quality_ratio", "low_quality_ratio", "harmful_ratio",
            "topic_diversity", "sentiment_diversity",
            "negative_exposure_5", "negative_exposure_10",
            "kendall_tau"
        ])

        # Data rows
        for name, metrics in results.items():
            writer.writerow([
                name,
                f"{metrics.ndcg_5:.4f}", f"{metrics.ndcg_10:.4f}", f"{metrics.ndcg_20:.4f}",
                f"{metrics.satisfaction_5:.4f}", f"{metrics.satisfaction_10:.4f}", f"{metrics.satisfaction_20:.4f}",
                f"{metrics.high_quality_ratio:.4f}", f"{metrics.low_quality_ratio:.4f}", f"{metrics.harmful_ratio:.4f}",
                f"{metrics.topic_diversity:.4f}", f"{metrics.sentiment_diversity:.4f}",
                f"{metrics.negative_exposure_5:.4f}", f"{metrics.negative_exposure_10:.4f}",
                f"{metrics.kendall_tau:.4f}"
            ])

    print(f"CSV results written to: {csv_path}")

    # Per-query CSV (detailed)
    per_query_csv_path = output_path / "benchmark_per_query.csv"
    with open(per_query_csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            "query_id", "ranker",
            "ndcg_5", "ndcg_10", "ndcg_20",
            "satisfaction_10", "harmful_ratio", "kendall_tau"
        ])

        # Data rows
        for name, per_query in per_query_results.items():
            for i, metrics in enumerate(per_query):
                writer.writerow([
                    i, name,
                    f"{metrics.ndcg_5:.4f}", f"{metrics.ndcg_10:.4f}", f"{metrics.ndcg_20:.4f}",
                    f"{metrics.satisfaction_10:.4f}", f"{metrics.harmful_ratio:.4f}", f"{metrics.kendall_tau:.4f}"
                ])

    print(f"Per-query CSV written to: {per_query_csv_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    print(f"Files generated in {output_path}:")
    print(f"  - benchmark_results.json (aggregate + improvements)")
    print(f"  - benchmark_results.csv (aggregate metrics)")
    print(f"  - benchmark_per_query.csv (per-query breakdown)")
    print()
    print("Key findings:")
    print(f"  NDCG@10 improvement: +{json_output['improvements']['ndcg_10']['relative_improvement_pct']:.1f}%")
    print(f"  Satisfaction@10 improvement: +{json_output['improvements']['satisfaction_10']['relative_improvement_pct']:.1f}%")
    print(f"  Gap to oracle closed: {json_output['improvements']['ndcg_10']['gap_to_oracle_closed_pct']:.1f}%")

    return json_output


if __name__ == "__main__":
    export_results(num_queries=200, seed=42)
