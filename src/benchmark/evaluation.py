"""
Evaluation Harness for X Algorithm Benchmark

Compares ranking systems against golden benchmark data.

Metrics:
1. NDCG (Normalized Discounted Cumulative Gain) - standard ranking metric
2. Satisfaction@K - How much satisfaction in top K results
3. Quality Distribution - What quality tiers appear in top K
4. Diversity Score - Topic/sentiment diversity in results
5. Negative Exposure - How many harmful/low-quality items shown
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Callable, Tuple, Optional
import json

# Import our modules
from golden_dataset import GoldenQuery, GoldenCandidate, GoldenDatasetGenerator, QualityTier


@dataclass
class RankingMetrics:
    """Complete metrics for a ranking evaluation."""
    # Standard ranking metrics
    ndcg_5: float = 0.0
    ndcg_10: float = 0.0
    ndcg_20: float = 0.0

    # Satisfaction metrics
    satisfaction_5: float = 0.0   # Avg satisfaction of top 5
    satisfaction_10: float = 0.0
    satisfaction_20: float = 0.0

    # Quality distribution in top 10
    high_quality_ratio: float = 0.0
    low_quality_ratio: float = 0.0
    harmful_ratio: float = 0.0

    # Diversity metrics
    topic_diversity: float = 0.0      # Unique topics / total in top 10
    sentiment_diversity: float = 0.0  # Sentiment variety

    # Negative exposure (lower is better)
    negative_exposure_5: float = 0.0  # Avg negative signals in top 5
    negative_exposure_10: float = 0.0

    # Rank correlation
    kendall_tau: float = 0.0  # Correlation with golden ranking

    def to_dict(self) -> dict:
        return {
            "ndcg": {"@5": self.ndcg_5, "@10": self.ndcg_10, "@20": self.ndcg_20},
            "satisfaction": {"@5": self.satisfaction_5, "@10": self.satisfaction_10, "@20": self.satisfaction_20},
            "quality_distribution": {
                "high_quality": self.high_quality_ratio,
                "low_quality": self.low_quality_ratio,
                "harmful": self.harmful_ratio,
            },
            "diversity": {"topic": self.topic_diversity, "sentiment": self.sentiment_diversity},
            "negative_exposure": {"@5": self.negative_exposure_5, "@10": self.negative_exposure_10},
            "kendall_tau": self.kendall_tau,
        }


def dcg_at_k(relevances: List[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at position k."""
    relevances = relevances[:k]
    dcg = 0.0
    for i, rel in enumerate(relevances):
        # DCG formula: rel_i / log2(i + 2)
        dcg += rel / math.log2(i + 2)
    return dcg


def ndcg_at_k(predicted_relevances: List[float], ideal_relevances: List[float], k: int) -> float:
    """Compute Normalized DCG at position k."""
    dcg = dcg_at_k(predicted_relevances, k)
    ideal_dcg = dcg_at_k(sorted(ideal_relevances, reverse=True), k)

    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def kendall_tau(predicted_ranking: List[int], golden_ranking: List[int]) -> float:
    """
    Compute Kendall's Tau rank correlation.

    Range: [-1, 1] where 1 = perfect agreement, -1 = perfect disagreement
    """
    n = len(predicted_ranking)
    if n < 2:
        return 1.0

    # Build rank position maps
    pred_pos = {item: i for i, item in enumerate(predicted_ranking)}
    gold_pos = {item: i for i, item in enumerate(golden_ranking)}

    concordant = 0
    discordant = 0

    for i in range(n):
        for j in range(i + 1, n):
            item_i = predicted_ranking[i]
            item_j = predicted_ranking[j]

            # Compare pairs
            pred_order = pred_pos[item_i] < pred_pos[item_j]  # i before j in predicted
            gold_order = gold_pos.get(item_i, n) < gold_pos.get(item_j, n)  # i before j in golden

            if pred_order == gold_order:
                concordant += 1
            else:
                discordant += 1

    total_pairs = n * (n - 1) / 2
    if total_pairs == 0:
        return 1.0

    return (concordant - discordant) / total_pairs


class RankingEvaluator:
    """
    Evaluates ranking systems against golden benchmark.
    """

    def __init__(self):
        pass

    def evaluate_query(
        self,
        query: GoldenQuery,
        predicted_ranking: List[int]  # List of post_ids in predicted order
    ) -> RankingMetrics:
        """Evaluate a single query's ranking against golden labels."""

        # Build lookup maps
        candidate_map = {c.post_id: c for c in query.candidates}

        # Get relevances (satisfaction scores) in predicted order
        predicted_relevances = []
        for post_id in predicted_ranking:
            if post_id in candidate_map:
                predicted_relevances.append(candidate_map[post_id].golden_satisfaction)
            else:
                predicted_relevances.append(0.0)

        # Get ideal relevances (sorted by satisfaction)
        ideal_relevances = sorted(
            [c.golden_satisfaction for c in query.candidates],
            reverse=True
        )

        # Compute NDCG at various K
        ndcg_5 = ndcg_at_k(predicted_relevances, ideal_relevances, 5)
        ndcg_10 = ndcg_at_k(predicted_relevances, ideal_relevances, 10)
        ndcg_20 = ndcg_at_k(predicted_relevances, ideal_relevances, 20)

        # Compute satisfaction@K
        def avg_satisfaction(k):
            top_k = predicted_ranking[:k]
            sats = [candidate_map[pid].golden_satisfaction for pid in top_k if pid in candidate_map]
            return sum(sats) / len(sats) if sats else 0.0

        satisfaction_5 = avg_satisfaction(5)
        satisfaction_10 = avg_satisfaction(10)
        satisfaction_20 = avg_satisfaction(20)

        # Quality distribution in top 10
        top_10_ids = predicted_ranking[:10]
        top_10 = [candidate_map[pid] for pid in top_10_ids if pid in candidate_map]

        quality_counts = {"high_quality": 0, "medium_quality": 0, "low_quality": 0, "harmful": 0}
        for c in top_10:
            quality_counts[c.quality_tier] = quality_counts.get(c.quality_tier, 0) + 1

        n_top = len(top_10) or 1
        high_quality_ratio = quality_counts["high_quality"] / n_top
        low_quality_ratio = quality_counts["low_quality"] / n_top
        harmful_ratio = quality_counts["harmful"] / n_top

        # Diversity metrics
        topics = set(c.topic_cluster for c in top_10)
        sentiments = set(c.sentiment for c in top_10)
        topic_diversity = len(topics) / n_top
        sentiment_diversity = len(sentiments) / 3  # 3 possible sentiments

        # Negative exposure
        def avg_negative_exposure(k):
            top_k = predicted_ranking[:k]
            exposures = []
            for pid in top_k:
                if pid in candidate_map:
                    c = candidate_map[pid]
                    neg = (
                        c.predictions.get("not_interested", 0) +
                        c.predictions.get("block_author", 0) +
                        c.predictions.get("mute_author", 0) +
                        c.predictions.get("report", 0)
                    )
                    exposures.append(neg)
            return sum(exposures) / len(exposures) if exposures else 0.0

        negative_exposure_5 = avg_negative_exposure(5)
        negative_exposure_10 = avg_negative_exposure(10)

        # Kendall's Tau correlation
        tau = kendall_tau(predicted_ranking, query.golden_ranking)

        return RankingMetrics(
            ndcg_5=ndcg_5,
            ndcg_10=ndcg_10,
            ndcg_20=ndcg_20,
            satisfaction_5=satisfaction_5,
            satisfaction_10=satisfaction_10,
            satisfaction_20=satisfaction_20,
            high_quality_ratio=high_quality_ratio,
            low_quality_ratio=low_quality_ratio,
            harmful_ratio=harmful_ratio,
            topic_diversity=topic_diversity,
            sentiment_diversity=sentiment_diversity,
            negative_exposure_5=negative_exposure_5,
            negative_exposure_10=negative_exposure_10,
            kendall_tau=tau,
        )

    def evaluate_dataset(
        self,
        dataset: List[GoldenQuery],
        ranker_fn: Callable[[GoldenQuery], List[int]]  # Function that returns ranking
    ) -> Tuple[RankingMetrics, List[RankingMetrics]]:
        """
        Evaluate a ranking function on entire dataset.

        Args:
            dataset: List of golden queries
            ranker_fn: Function that takes a query and returns predicted ranking (list of post_ids)

        Returns:
            (aggregate_metrics, per_query_metrics)
        """
        per_query_metrics = []

        for query in dataset:
            predicted_ranking = ranker_fn(query)
            metrics = self.evaluate_query(query, predicted_ranking)
            per_query_metrics.append(metrics)

        # Aggregate metrics (average)
        n = len(per_query_metrics)
        if n == 0:
            return RankingMetrics(), []

        aggregate = RankingMetrics(
            ndcg_5=sum(m.ndcg_5 for m in per_query_metrics) / n,
            ndcg_10=sum(m.ndcg_10 for m in per_query_metrics) / n,
            ndcg_20=sum(m.ndcg_20 for m in per_query_metrics) / n,
            satisfaction_5=sum(m.satisfaction_5 for m in per_query_metrics) / n,
            satisfaction_10=sum(m.satisfaction_10 for m in per_query_metrics) / n,
            satisfaction_20=sum(m.satisfaction_20 for m in per_query_metrics) / n,
            high_quality_ratio=sum(m.high_quality_ratio for m in per_query_metrics) / n,
            low_quality_ratio=sum(m.low_quality_ratio for m in per_query_metrics) / n,
            harmful_ratio=sum(m.harmful_ratio for m in per_query_metrics) / n,
            topic_diversity=sum(m.topic_diversity for m in per_query_metrics) / n,
            sentiment_diversity=sum(m.sentiment_diversity for m in per_query_metrics) / n,
            negative_exposure_5=sum(m.negative_exposure_5 for m in per_query_metrics) / n,
            negative_exposure_10=sum(m.negative_exposure_10 for m in per_query_metrics) / n,
            kendall_tau=sum(m.kendall_tau for m in per_query_metrics) / n,
        )

        return aggregate, per_query_metrics


# === RANKING FUNCTIONS TO COMPARE ===

def phoenix_baseline_ranker(query: GoldenQuery) -> List[int]:
    """
    Phoenix baseline: Rank by P(favorite) only.

    This is what Phoenix ACTUALLY does.
    """
    candidates_with_scores = [
        (c.post_id, c.predictions.get("favorite", 0))
        for c in query.candidates
    ]
    sorted_candidates = sorted(candidates_with_scores, key=lambda x: x[1], reverse=True)
    return [post_id for post_id, _ in sorted_candidates]


def weighted_scorer_ranker(query: GoldenQuery) -> List[int]:
    """
    Weighted scorer: Uses hand-tuned weights for all 19 actions.

    Better than Phoenix baseline but still linear.
    """
    weights = {
        "favorite": 1.0,
        "reply": 5.0,
        "repost": 3.0,
        "photo_expand": 0.5,
        "click": 0.3,
        "profile_click": 1.0,
        "video_view": 0.5,
        "share": 4.0,
        "share_via_dm": 3.0,
        "share_via_copy_link": 2.0,
        "dwell": 0.2,
        "quote": 4.0,
        "quoted_click": 0.5,
        "follow_author": 5.0,
        "not_interested": -10.0,
        "block_author": -20.0,
        "mute_author": -15.0,
        "report": -50.0,
        "dwell_time": 0.01,
    }

    def score(c: GoldenCandidate) -> float:
        return sum(c.predictions.get(action, 0) * weight for action, weight in weights.items())

    candidates_with_scores = [(c.post_id, score(c)) for c in query.candidates]
    sorted_candidates = sorted(candidates_with_scores, key=lambda x: x[1], reverse=True)
    return [post_id for post_id, _ in sorted_candidates]


def esmc_improved_ranker(query: GoldenQuery) -> List[int]:
    """
    ESMC Improved: Weighted + interactions + satisfaction calibration.

    Full implementation of our proposed model.
    """
    weights = {
        "favorite": 1.0,
        "reply": 5.0,
        "repost": 3.0,
        "photo_expand": 0.5,
        "click": 0.3,
        "profile_click": 1.0,
        "video_view": 0.5,
        "share": 4.0,
        "share_via_dm": 3.0,
        "share_via_copy_link": 2.0,
        "dwell": 0.2,
        "quote": 4.0,
        "quoted_click": 0.5,
        "follow_author": 5.0,
        "not_interested": -10.0,
        "block_author": -20.0,
        "mute_author": -15.0,
        "report": -50.0,
        "dwell_time": 0.01,
    }

    def score(c: GoldenCandidate) -> float:
        # Layer 1: Weighted combination
        weighted_score = sum(c.predictions.get(action, 0) * weight for action, weight in weights.items())

        # Layer 2: Interaction bonus (reply + favorite combo)
        interaction_bonus = 0.0
        p_fav = c.predictions.get("favorite", 0)
        p_reply = c.predictions.get("reply", 0)
        p_share = c.predictions.get("share", 0)

        # High engagement combos
        if p_fav > 0.5 and p_reply > 0.3:
            interaction_bonus += 2.0 * p_fav * p_reply

        if p_share > 0.2 and p_fav > 0.4:
            interaction_bonus += 3.0 * p_share  # External sharing is high value

        # Layer 3: Satisfaction calibration
        external_share = (
            c.predictions.get("share", 0) +
            c.predictions.get("share_via_dm", 0) +
            c.predictions.get("share_via_copy_link", 0)
        )
        deep_engagement = c.predictions.get("dwell", 0) * (1 - c.predictions.get("not_interested", 0))
        negative_signal = (
            c.predictions.get("not_interested", 0) +
            c.predictions.get("block_author", 0) +
            c.predictions.get("mute_author", 0)
        )

        satisfaction_factor = (
            1.0
            + 0.3 * external_share
            + 0.2 * deep_engagement
            - 0.5 * negative_signal  # Heavier penalty for negatives
        )
        satisfaction_factor = max(0.3, min(2.0, satisfaction_factor))

        # Blend: 60% engagement + 40% satisfaction-adjusted
        engagement_score = weighted_score + interaction_bonus
        final_score = 0.6 * engagement_score + 0.4 * (engagement_score * satisfaction_factor)

        return final_score

    candidates_with_scores = [(c.post_id, score(c)) for c in query.candidates]
    sorted_candidates = sorted(candidates_with_scores, key=lambda x: x[1], reverse=True)
    return [post_id for post_id, _ in sorted_candidates]


def golden_oracle_ranker(query: GoldenQuery) -> List[int]:
    """
    Oracle: Uses golden satisfaction labels directly.

    This is the BEST possible ranking (upper bound).
    """
    return query.golden_ranking


def run_benchmark(num_queries: int = 100, seed: int = 42):
    """
    Run full benchmark comparing all ranking systems.
    """
    print("=" * 70)
    print("X ALGORITHM BENCHMARK: Phoenix vs ESMC Improved")
    print("=" * 70)
    print()

    # Generate dataset
    print(f"Generating golden benchmark dataset ({num_queries} queries)...")
    generator = GoldenDatasetGenerator(seed=seed)
    dataset = generator.generate_dataset(num_queries=num_queries)
    print(f"  Total candidates: {sum(len(q.candidates) for q in dataset)}")
    print()

    # Evaluate each ranker
    evaluator = RankingEvaluator()

    rankers = {
        "Phoenix Baseline (favorite only)": phoenix_baseline_ranker,
        "Weighted Scorer (all 19, linear)": weighted_scorer_ranker,
        "ESMC Improved (full model)": esmc_improved_ranker,
        "Golden Oracle (upper bound)": golden_oracle_ranker,
    }

    results = {}

    for name, ranker_fn in rankers.items():
        print(f"Evaluating: {name}")
        aggregate, per_query = evaluator.evaluate_dataset(dataset, ranker_fn)
        results[name] = aggregate
        print(f"  NDCG@10: {aggregate.ndcg_10:.4f}")
        print(f"  Satisfaction@10: {aggregate.satisfaction_10:.4f}")
        print(f"  Kendall's Tau: {aggregate.kendall_tau:.4f}")
        print()

    # Print comparison table
    print("=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)
    print()

    # Header
    print(f"{'Metric':<30} {'Phoenix':<12} {'Weighted':<12} {'ESMC':<12} {'Oracle':<12}")
    print("-" * 78)

    metrics_to_show = [
        ("NDCG@5", "ndcg_5"),
        ("NDCG@10", "ndcg_10"),
        ("NDCG@20", "ndcg_20"),
        ("Satisfaction@5", "satisfaction_5"),
        ("Satisfaction@10", "satisfaction_10"),
        ("High Quality Ratio", "high_quality_ratio"),
        ("Low Quality Ratio", "low_quality_ratio"),
        ("Harmful Ratio", "harmful_ratio"),
        ("Topic Diversity", "topic_diversity"),
        ("Negative Exposure@10", "negative_exposure_10"),
        ("Kendall's Tau", "kendall_tau"),
    ]

    r = results
    for display_name, attr in metrics_to_show:
        phoenix_val = getattr(r["Phoenix Baseline (favorite only)"], attr)
        weighted_val = getattr(r["Weighted Scorer (all 19, linear)"], attr)
        esmc_val = getattr(r["ESMC Improved (full model)"], attr)
        oracle_val = getattr(r["Golden Oracle (upper bound)"], attr)

        print(f"{display_name:<30} {phoenix_val:<12.4f} {weighted_val:<12.4f} {esmc_val:<12.4f} {oracle_val:<12.4f}")

    print()
    print("=" * 70)
    print("IMPROVEMENT SUMMARY")
    print("=" * 70)

    phoenix_ndcg = results["Phoenix Baseline (favorite only)"].ndcg_10
    esmc_ndcg = results["ESMC Improved (full model)"].ndcg_10
    oracle_ndcg = results["Golden Oracle (upper bound)"].ndcg_10

    improvement = ((esmc_ndcg - phoenix_ndcg) / phoenix_ndcg) * 100 if phoenix_ndcg > 0 else 0
    gap_closed = ((esmc_ndcg - phoenix_ndcg) / (oracle_ndcg - phoenix_ndcg)) * 100 if (oracle_ndcg - phoenix_ndcg) > 0 else 0

    print(f"ESMC vs Phoenix NDCG@10 improvement: {improvement:+.1f}%")
    print(f"Gap to Oracle closed: {gap_closed:.1f}%")

    phoenix_sat = results["Phoenix Baseline (favorite only)"].satisfaction_10
    esmc_sat = results["ESMC Improved (full model)"].satisfaction_10
    sat_improvement = ((esmc_sat - phoenix_sat) / phoenix_sat) * 100 if phoenix_sat > 0 else 0
    print(f"ESMC vs Phoenix Satisfaction@10 improvement: {sat_improvement:+.1f}%")

    phoenix_harmful = results["Phoenix Baseline (favorite only)"].harmful_ratio
    esmc_harmful = results["ESMC Improved (full model)"].harmful_ratio
    harmful_reduction = ((phoenix_harmful - esmc_harmful) / phoenix_harmful) * 100 if phoenix_harmful > 0 else 0
    print(f"Harmful content reduction: {harmful_reduction:+.1f}%")

    return results


if __name__ == "__main__":
    results = run_benchmark(num_queries=200, seed=42)
