"""
Golden Benchmark Dataset for X Algorithm Evaluation

This module defines:
1. Schema for "golden" labeled data (ideal rankings based on user satisfaction)
2. Synthetic data generator for benchmarking
3. Dataset loader for evaluation

Philosophy:
- Engagement != Satisfaction
- A "perfect" ranking maximizes user satisfaction, not just clicks
- Golden labels come from satisfaction signals, not engagement metrics
"""

import json
import random
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from enum import Enum
from pathlib import Path
import math


class ContentType(Enum):
    """Types of content on the platform."""
    ORIGINAL = "original"
    REPLY = "reply"
    REPOST = "repost"
    QUOTE = "quote"
    THREAD = "thread"


class SentimentClass(Enum):
    """Sentiment classification."""
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class QualityTier(Enum):
    """Content quality tier (for golden label generation)."""
    HIGH_QUALITY = "high_quality"       # Informative, well-written, valuable
    MEDIUM_QUALITY = "medium_quality"   # Average content
    LOW_QUALITY = "low_quality"         # Clickbait, misleading, low-effort
    HARMFUL = "harmful"                 # Misinformation, hate, spam


@dataclass
class GoldenCandidate:
    """
    A candidate post with all features needed for ranking + golden satisfaction label.
    """
    # Identifiers
    post_id: int
    author_id: int

    # Phoenix model predictions (19 actions)
    predictions: Dict[str, float] = field(default_factory=dict)

    # Content features
    content_type: str = "original"
    topic_cluster: int = 0
    sentiment: str = "neutral"
    quality_tier: str = "medium_quality"

    # Engagement context
    is_in_network: bool = True
    author_follower_count: int = 1000
    post_age_hours: float = 1.0

    # === GOLDEN LABELS (ground truth for evaluation) ===

    # Satisfaction score: 0-1 scale
    # This is what we WANT to optimize for (not engagement)
    golden_satisfaction: float = 0.5

    # Ideal rank position (1 = should be first)
    golden_rank: Optional[int] = None

    # Why this satisfaction score (for interpretability)
    satisfaction_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GoldenCandidate":
        return cls(**d)


@dataclass
class GoldenQuery:
    """
    A query (user session) with candidates and golden ranking.
    """
    query_id: str
    user_id: int

    # User profile features
    user_interests: List[str] = field(default_factory=list)
    user_sensitivity: float = 0.5  # 0 = very tolerant, 1 = very sensitive

    # Session context
    time_of_day: int = 12  # Hour (0-23)
    session_mood: str = "neutral"  # positive, neutral, negative
    posts_seen_this_session: int = 0

    # Candidates with golden labels
    candidates: List[GoldenCandidate] = field(default_factory=list)

    # Golden ranking (list of post_ids in ideal order)
    golden_ranking: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidates"] = [c.to_dict() if hasattr(c, 'to_dict') else c for c in self.candidates]
        return d


class GoldenDatasetGenerator:
    """
    Generates synthetic golden benchmark data.

    Philosophy for golden labels:
    1. High-quality content > clickbait (even if clickbait has higher P(click))
    2. Diverse feed > echo chamber (even if similar content has higher engagement)
    3. User satisfaction signals > raw engagement
    4. Negative signals are VERY negative (not just small penalties)
    """

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.post_id_counter = 1000
        self.author_id_counter = 100

    def _generate_predictions(
        self,
        quality: QualityTier,
        is_in_network: bool,
        topic_relevance: float
    ) -> Dict[str, float]:
        """
        Generate realistic Phoenix predictions based on content quality.

        Key insight: Clickbait has HIGH engagement predictions but LOW satisfaction.
        """
        # Base predictions by quality tier
        if quality == QualityTier.HIGH_QUALITY:
            base = {
                "favorite": random.uniform(0.4, 0.7),
                "reply": random.uniform(0.2, 0.5),      # High-quality sparks discussion
                "repost": random.uniform(0.15, 0.4),
                "share": random.uniform(0.2, 0.5),     # People share valuable content
                "share_via_dm": random.uniform(0.1, 0.3),
                "share_via_copy_link": random.uniform(0.1, 0.25),
                "quote": random.uniform(0.1, 0.3),
                "follow_author": random.uniform(0.05, 0.2),
                "dwell": random.uniform(0.5, 0.8),     # Actually read it
                "not_interested": random.uniform(0.01, 0.05),
                "block_author": random.uniform(0.001, 0.01),
                "mute_author": random.uniform(0.001, 0.01),
                "report": random.uniform(0.0001, 0.001),
            }
        elif quality == QualityTier.MEDIUM_QUALITY:
            base = {
                "favorite": random.uniform(0.3, 0.5),
                "reply": random.uniform(0.1, 0.25),
                "repost": random.uniform(0.05, 0.15),
                "share": random.uniform(0.05, 0.15),
                "share_via_dm": random.uniform(0.02, 0.1),
                "share_via_copy_link": random.uniform(0.02, 0.1),
                "quote": random.uniform(0.03, 0.1),
                "follow_author": random.uniform(0.02, 0.08),
                "dwell": random.uniform(0.3, 0.5),
                "not_interested": random.uniform(0.05, 0.15),
                "block_author": random.uniform(0.005, 0.02),
                "mute_author": random.uniform(0.005, 0.02),
                "report": random.uniform(0.001, 0.005),
            }
        elif quality == QualityTier.LOW_QUALITY:
            # CLICKBAIT: High engagement, but also high negative signals
            base = {
                "favorite": random.uniform(0.5, 0.8),   # Clickbait gets likes!
                "reply": random.uniform(0.3, 0.6),     # And angry replies
                "repost": random.uniform(0.1, 0.3),
                "share": random.uniform(0.02, 0.08),   # But NOT shared externally
                "share_via_dm": random.uniform(0.01, 0.05),
                "share_via_copy_link": random.uniform(0.01, 0.05),
                "quote": random.uniform(0.15, 0.4),    # Dunking/criticism
                "follow_author": random.uniform(0.01, 0.03),  # No one follows
                "dwell": random.uniform(0.2, 0.4),     # Quick scroll
                "not_interested": random.uniform(0.15, 0.35),  # HIGH!
                "block_author": random.uniform(0.03, 0.1),
                "mute_author": random.uniform(0.03, 0.1),
                "report": random.uniform(0.01, 0.05),
            }
        else:  # HARMFUL
            base = {
                "favorite": random.uniform(0.3, 0.6),   # Still gets engagement
                "reply": random.uniform(0.4, 0.7),     # Controversy = replies
                "repost": random.uniform(0.05, 0.15),
                "share": random.uniform(0.01, 0.03),
                "share_via_dm": random.uniform(0.005, 0.02),
                "share_via_copy_link": random.uniform(0.005, 0.02),
                "quote": random.uniform(0.2, 0.5),     # Criticism
                "follow_author": random.uniform(0.005, 0.02),
                "dwell": random.uniform(0.3, 0.5),
                "not_interested": random.uniform(0.3, 0.6),   # VERY HIGH
                "block_author": random.uniform(0.1, 0.3),     # VERY HIGH
                "mute_author": random.uniform(0.1, 0.25),
                "report": random.uniform(0.05, 0.2),          # VERY HIGH
            }

        # Adjust for network and relevance
        network_boost = 1.2 if is_in_network else 0.8
        relevance_factor = 0.7 + 0.6 * topic_relevance

        for key in ["favorite", "reply", "repost", "dwell"]:
            base[key] = min(0.95, base[key] * network_boost * relevance_factor)

        # Fill in remaining actions
        base.setdefault("photo_expand", random.uniform(0.1, 0.3))
        base.setdefault("click", random.uniform(0.2, 0.5))
        base.setdefault("profile_click", random.uniform(0.05, 0.2))
        base.setdefault("video_view", random.uniform(0.1, 0.4))
        base.setdefault("quoted_click", random.uniform(0.02, 0.1))
        base.setdefault("dwell_time", random.uniform(5, 60))  # seconds

        return base

    def _compute_golden_satisfaction(
        self,
        quality: QualityTier,
        topic_relevance: float,
        sentiment: SentimentClass,
        user_sensitivity: float,
        is_diverse_from_previous: bool
    ) -> Tuple[float, str]:
        """
        Compute golden satisfaction score.

        This is the TRUTH we want models to learn - NOT engagement.
        """
        # Base satisfaction by quality
        quality_scores = {
            QualityTier.HIGH_QUALITY: 0.85,
            QualityTier.MEDIUM_QUALITY: 0.55,
            QualityTier.LOW_QUALITY: 0.25,
            QualityTier.HARMFUL: 0.05,
        }
        base = quality_scores[quality]

        # Relevance adjustment
        relevance_adj = 0.15 * topic_relevance
        base += relevance_adj

        # Diversity bonus (prevent echo chamber)
        if is_diverse_from_previous:
            base += 0.1
            diversity_note = "diversity bonus"
        else:
            base -= 0.05
            diversity_note = "similarity penalty"

        # Sentiment adjustment for sensitive users
        if sentiment == SentimentClass.NEGATIVE and user_sensitivity > 0.7:
            base -= 0.15
            sentiment_note = "sensitive user + negative content penalty"
        else:
            sentiment_note = ""

        # Clamp to [0, 1]
        satisfaction = max(0.0, min(1.0, base))

        # Build reason string
        reasons = [f"quality={quality.value}", f"relevance={topic_relevance:.2f}"]
        if diversity_note:
            reasons.append(diversity_note)
        if sentiment_note:
            reasons.append(sentiment_note)

        return satisfaction, "; ".join(reasons)

    def generate_query(
        self,
        num_candidates: int = 20,
        user_id: Optional[int] = None
    ) -> GoldenQuery:
        """Generate a single query with candidates and golden labels."""

        user_id = user_id or random.randint(1, 10000)
        user_interests = random.sample(
            ["tech", "sports", "politics", "entertainment", "science", "finance"],
            k=random.randint(2, 4)
        )
        user_sensitivity = random.uniform(0.2, 0.8)

        # Generate candidates with varying quality
        candidates = []
        previous_topic = None

        # Quality distribution: 30% high, 40% medium, 20% low, 10% harmful
        quality_distribution = (
            [QualityTier.HIGH_QUALITY] * 6 +
            [QualityTier.MEDIUM_QUALITY] * 8 +
            [QualityTier.LOW_QUALITY] * 4 +
            [QualityTier.HARMFUL] * 2
        )
        random.shuffle(quality_distribution)

        for i in range(num_candidates):
            quality = quality_distribution[i % len(quality_distribution)]
            topic_cluster = random.randint(0, 9)
            topic_relevance = 0.8 if any(topic_cluster == hash(interest) % 10 for interest in user_interests) else random.uniform(0.2, 0.6)
            is_diverse = previous_topic is None or topic_cluster != previous_topic
            previous_topic = topic_cluster

            sentiment = random.choice(list(SentimentClass))
            is_in_network = random.random() < 0.6

            predictions = self._generate_predictions(quality, is_in_network, topic_relevance)
            satisfaction, reason = self._compute_golden_satisfaction(
                quality, topic_relevance, sentiment, user_sensitivity, is_diverse
            )

            candidate = GoldenCandidate(
                post_id=self.post_id_counter,
                author_id=self.author_id_counter + i,
                predictions=predictions,
                content_type=random.choice([ct.value for ct in ContentType]),
                topic_cluster=topic_cluster,
                sentiment=sentiment.value,
                quality_tier=quality.value,
                is_in_network=is_in_network,
                author_follower_count=random.randint(100, 1000000),
                post_age_hours=random.uniform(0.1, 48),
                golden_satisfaction=satisfaction,
                satisfaction_reason=reason,
            )
            candidates.append(candidate)
            self.post_id_counter += 1

        # Compute golden ranking (sort by satisfaction, highest first)
        sorted_candidates = sorted(
            enumerate(candidates),
            key=lambda x: x[1].golden_satisfaction,
            reverse=True
        )

        # Assign golden ranks
        for rank, (orig_idx, candidate) in enumerate(sorted_candidates, start=1):
            candidates[orig_idx].golden_rank = rank

        golden_ranking = [candidates[i].post_id for i, _ in sorted_candidates]

        return GoldenQuery(
            query_id=f"q_{user_id}_{self.post_id_counter}",
            user_id=user_id,
            user_interests=user_interests,
            user_sensitivity=user_sensitivity,
            time_of_day=random.randint(0, 23),
            session_mood=random.choice(["positive", "neutral", "negative"]),
            posts_seen_this_session=random.randint(0, 50),
            candidates=candidates,
            golden_ranking=golden_ranking,
        )

    def generate_dataset(self, num_queries: int = 100) -> List[GoldenQuery]:
        """Generate a complete benchmark dataset."""
        return [self.generate_query() for _ in range(num_queries)]

    def save_dataset(self, queries: List[GoldenQuery], path: str):
        """Save dataset to JSON file."""
        data = [q.to_dict() for q in queries]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_dataset(self, path: str) -> List[GoldenQuery]:
        """Load dataset from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)

        queries = []
        for q_dict in data:
            candidates = [GoldenCandidate.from_dict(c) for c in q_dict["candidates"]]
            q_dict["candidates"] = candidates
            queries.append(GoldenQuery(**q_dict))

        return queries


# Generate sample dataset
if __name__ == "__main__":
    generator = GoldenDatasetGenerator(seed=42)

    # Generate benchmark dataset
    dataset = generator.generate_dataset(num_queries=100)

    print(f"Generated {len(dataset)} queries")
    print(f"Sample query: {dataset[0].query_id}")
    print(f"  Candidates: {len(dataset[0].candidates)}")
    print(f"  Golden ranking (top 5): {dataset[0].golden_ranking[:5]}")

    # Show example candidate
    sample = dataset[0].candidates[0]
    print(f"\nSample candidate:")
    print(f"  Post ID: {sample.post_id}")
    print(f"  Quality: {sample.quality_tier}")
    print(f"  Golden satisfaction: {sample.golden_satisfaction:.3f}")
    print(f"  Reason: {sample.satisfaction_reason}")
    print(f"  P(favorite): {sample.predictions.get('favorite', 0):.3f}")
    print(f"  P(not_interested): {sample.predictions.get('not_interested', 0):.3f}")

    # Save dataset
    generator.save_dataset(dataset, "benchmark/golden_dataset.json")
    print(f"\nSaved to benchmark/golden_dataset.json")
