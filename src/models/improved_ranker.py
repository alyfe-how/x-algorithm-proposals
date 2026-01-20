"""
ESMC Improved Ranker - Uses ALL 19 Prediction Heads

Phoenix claims to predict 19 engagement types but only ranks on P(favorite).
This model actually uses them all with learned weights + non-linear interactions.

Architecture:
    Input: 19 engagement probabilities from Phoenix
    Layer 1: Learned weighted combination (what Phoenix SHOULD have done)
    Layer 2: Non-linear interaction MLP (captures like+reply combos, diminishing returns)
    Layer 3: Satisfaction calibration (adjusts for user value vs pure engagement)
    Output: Final ranking score

Training: Can be trained on golden benchmark data with satisfaction labels.
"""

import jax
import jax.numpy as jnp
import haiku as hk
from typing import NamedTuple, List, Optional
from dataclasses import dataclass


# The 19 actions Phoenix predicts (from phoenix/runners.py:202-222)
ACTIONS = [
    "favorite",           # 0 - Phoenix ONLY uses this one!
    "reply",              # 1
    "repost",             # 2
    "photo_expand",       # 3
    "click",              # 4
    "profile_click",      # 5
    "video_view",         # 6
    "share",              # 7
    "share_via_dm",       # 8
    "share_via_copy_link", # 9
    "dwell",              # 10
    "quote",              # 11
    "quoted_click",       # 12
    "follow_author",      # 13
    "not_interested",     # 14 - NEGATIVE
    "block_author",       # 15 - NEGATIVE
    "mute_author",        # 16 - NEGATIVE
    "report",             # 17 - NEGATIVE
    "dwell_time",         # 18 - Continuous (seconds)
]

# Indices for negative signals (should reduce score)
NEGATIVE_ACTION_INDICES = [14, 15, 16, 17]

# Indices for high-value engagement (stronger signal than likes)
HIGH_VALUE_INDICES = [1, 2, 7, 11, 13]  # reply, repost, share, quote, follow


@dataclass
class ImprovedRankerConfig:
    """Configuration for the improved ranker."""
    num_actions: int = 19
    hidden_dim: int = 64
    interaction_dim: int = 32
    dropout_rate: float = 0.1

    # Satisfaction calibration weight (0 = pure engagement, 1 = pure satisfaction)
    satisfaction_weight: float = 0.4

    # Whether to use learned weights vs hand-tuned
    learn_action_weights: bool = True

    # Initial weights if not learning (based on engagement value)
    initial_weights: Optional[List[float]] = None

    def __post_init__(self):
        if self.initial_weights is None:
            # Default weights: positive for engagement, negative for bad signals
            self.initial_weights = [
                1.0,   # favorite
                5.0,   # reply (high value - indicates deep engagement)
                3.0,   # repost (sharing = valuable)
                0.5,   # photo_expand
                0.3,   # click
                1.0,   # profile_click
                0.5,   # video_view
                4.0,   # share (external sharing = very valuable)
                3.0,   # share_via_dm (personal recommendation)
                2.0,   # share_via_copy_link
                0.2,   # dwell (weak signal alone)
                4.0,   # quote (engagement + commentary)
                0.5,   # quoted_click
                5.0,   # follow_author (strongest positive signal)
                -10.0, # not_interested (explicit negative)
                -20.0, # block_author (strong negative)
                -15.0, # mute_author (strong negative)
                -50.0, # report (severe negative)
                0.1,   # dwell_time (per second, weak)
            ]


class LearnedWeightedScorer(hk.Module):
    """
    Layer 1: Learned weighted combination of all 19 predictions.

    This is what Phoenix SHOULD have done instead of just using favorite_score.
    """

    def __init__(self, config: ImprovedRankerConfig, name: str = "learned_weighted"):
        super().__init__(name=name)
        self.config = config

    def __call__(self, predictions: jax.Array) -> jax.Array:
        """
        Args:
            predictions: [B, C, 19] - Probabilities for each action

        Returns:
            weighted_scores: [B, C] - Weighted combination
        """
        if self.config.learn_action_weights:
            # Learnable weights initialized from config
            weights = hk.get_parameter(
                "action_weights",
                shape=[self.config.num_actions],
                dtype=jnp.float32,
                init=hk.initializers.Constant(jnp.array(self.config.initial_weights))
            )
        else:
            weights = jnp.array(self.config.initial_weights)

        # Weighted sum: [B, C, 19] @ [19] -> [B, C]
        weighted_scores = jnp.sum(predictions * weights, axis=-1)

        return weighted_scores


class InteractionMLP(hk.Module):
    """
    Layer 2: Non-linear interaction learning.

    Captures effects that linear combination misses:
    - Like + Reply combo (more than sum of parts)
    - Diminishing returns (P(like) > 0.9 doesn't add much)
    - Conditional negatives (not_interested after long dwell = worse)
    """

    def __init__(self, config: ImprovedRankerConfig, name: str = "interaction_mlp"):
        super().__init__(name=name)
        self.config = config

    def __call__(self, predictions: jax.Array, is_training: bool = False) -> jax.Array:
        """
        Args:
            predictions: [B, C, 19] - Raw probabilities
            is_training: Whether to apply dropout

        Returns:
            interaction_boost: [B, C] - Non-linear interaction score
        """
        B, C, _ = predictions.shape

        # Flatten for MLP: [B, C, 19] -> [B*C, 19]
        x = predictions.reshape(-1, self.config.num_actions)

        # Add interaction features
        # 1. Pairwise products for high-value actions
        high_value_probs = predictions[:, :, HIGH_VALUE_INDICES]  # [B, C, 5]
        # Outer product approximation: sum of pairwise products
        interaction_features = []
        for i in range(len(HIGH_VALUE_INDICES)):
            for j in range(i + 1, len(HIGH_VALUE_INDICES)):
                # Product of pairs: [B, C]
                pair_product = high_value_probs[:, :, i] * high_value_probs[:, :, j]
                interaction_features.append(pair_product)

        # Stack interaction features: [B, C, 10] (5 choose 2 = 10 pairs)
        if interaction_features:
            interactions = jnp.stack(interaction_features, axis=-1)
            interactions_flat = interactions.reshape(-1, len(interaction_features))
            x = jnp.concatenate([x, interactions_flat], axis=-1)

        # MLP layers
        x = hk.Linear(self.config.hidden_dim)(x)
        x = jax.nn.silu(x)

        if is_training:
            x = hk.dropout(hk.next_rng_key(), self.config.dropout_rate, x)

        x = hk.Linear(self.config.interaction_dim)(x)
        x = jax.nn.silu(x)

        # Output: single interaction boost score
        x = hk.Linear(1)(x)

        # Reshape back: [B*C, 1] -> [B, C]
        interaction_boost = x.reshape(B, C)

        return interaction_boost


class SatisfactionCalibrator(hk.Module):
    """
    Layer 3: Satisfaction calibration.

    Adjusts engagement scores toward user satisfaction:
    - High dwell + low negative = satisfied
    - High engagement + high negative = rage engagement (discount)
    - Share externally = very satisfied (boost)
    """

    def __init__(self, config: ImprovedRankerConfig, name: str = "satisfaction"):
        super().__init__(name=name)
        self.config = config

    def __call__(self, predictions: jax.Array, engagement_score: jax.Array) -> jax.Array:
        """
        Args:
            predictions: [B, C, 19] - Raw probabilities
            engagement_score: [B, C] - Score from previous layers

        Returns:
            calibrated_score: [B, C] - Satisfaction-adjusted score
        """
        # Extract satisfaction proxy signals
        p_dwell = predictions[:, :, 10]  # Dwell probability
        p_share = predictions[:, :, 7]   # Share probability
        p_share_dm = predictions[:, :, 8]  # Share via DM
        p_share_link = predictions[:, :, 9]  # Share via link
        p_follow = predictions[:, :, 13]  # Follow author

        # Negative signals
        p_not_interested = predictions[:, :, 14]
        p_block = predictions[:, :, 15]
        p_mute = predictions[:, :, 16]
        p_report = predictions[:, :, 17]

        # Positive satisfaction indicators
        external_share = p_share + p_share_dm + p_share_link  # Sharing outside X
        deep_engagement = p_dwell * (1 - p_not_interested)  # Dwell without rejection
        relationship_signal = p_follow  # Wants more from author

        # Negative satisfaction indicators
        negative_signal = p_not_interested + p_block + p_mute + p_report

        # Satisfaction adjustment factor
        # Range: roughly [0.5, 1.5] to scale engagement score
        satisfaction_factor = (
            1.0
            + 0.3 * external_share      # Boost for external sharing
            + 0.2 * deep_engagement     # Boost for deep engagement
            + 0.2 * relationship_signal # Boost for follow
            - 0.4 * negative_signal     # Penalty for negative signals
        )

        # Clamp to reasonable range
        satisfaction_factor = jnp.clip(satisfaction_factor, 0.3, 2.0)

        # Blend engagement with satisfaction-calibrated score
        # satisfaction_weight=0.4 means: 60% engagement + 40% satisfaction-adjusted
        calibrated_score = (
            (1 - self.config.satisfaction_weight) * engagement_score
            + self.config.satisfaction_weight * (engagement_score * satisfaction_factor)
        )

        return calibrated_score


class ESMCImprovedRanker(hk.Module):
    """
    Complete improved ranking model.

    Combines all three layers:
    1. Learned weighted combination (uses ALL 19 predictions)
    2. Non-linear interaction MLP (captures complex patterns)
    3. Satisfaction calibration (aligns with user value)
    """

    def __init__(self, config: ImprovedRankerConfig, name: str = "esmc_ranker"):
        super().__init__(name=name)
        self.config = config
        self.weighted_scorer = LearnedWeightedScorer(config)
        self.interaction_mlp = InteractionMLP(config)
        self.satisfaction_calibrator = SatisfactionCalibrator(config)

    def __call__(
        self,
        predictions: jax.Array,
        is_training: bool = False
    ) -> jax.Array:
        """
        Args:
            predictions: [B, C, 19] - Phoenix model output probabilities
            is_training: Whether in training mode

        Returns:
            final_scores: [B, C] - Ranking scores for each candidate
        """
        # Layer 1: Weighted combination of all 19 predictions
        weighted_score = self.weighted_scorer(predictions)

        # Layer 2: Non-linear interaction boost
        interaction_boost = self.interaction_mlp(predictions, is_training)

        # Combine weighted + interaction
        engagement_score = weighted_score + interaction_boost

        # Layer 3: Satisfaction calibration
        final_scores = self.satisfaction_calibrator(predictions, engagement_score)

        return final_scores

    def rank(self, predictions: jax.Array) -> jax.Array:
        """
        Rank candidates by score (descending).

        Args:
            predictions: [B, C, 19] - Phoenix model output

        Returns:
            ranked_indices: [B, C] - Indices sorted by score (best first)
        """
        scores = self(predictions, is_training=False)
        ranked_indices = jnp.argsort(-scores, axis=-1)
        return ranked_indices


def phoenix_baseline_rank(predictions: jax.Array) -> jax.Array:
    """
    Phoenix baseline: Only uses favorite_score (index 0).

    This is what Phoenix ACTUALLY does (runners.py:343-345).
    """
    favorite_probs = predictions[:, :, 0]
    ranked_indices = jnp.argsort(-favorite_probs, axis=-1)
    return ranked_indices


def create_improved_ranker(config: Optional[ImprovedRankerConfig] = None):
    """Create the improved ranker as a Haiku transformed function."""
    if config is None:
        config = ImprovedRankerConfig()

    def forward(predictions, is_training=False):
        model = ESMCImprovedRanker(config)
        return model(predictions, is_training)

    return hk.transform(forward)


# Example usage and comparison
if __name__ == "__main__":
    import jax.random as random

    # Create sample predictions [batch=2, candidates=10, actions=19]
    key = random.PRNGKey(42)
    sample_predictions = jax.nn.sigmoid(random.normal(key, (2, 10, 19)))

    # Phoenix baseline
    phoenix_ranking = phoenix_baseline_rank(sample_predictions)
    print("Phoenix baseline ranking (uses ONLY favorite_score):")
    print(phoenix_ranking)

    # ESMC improved ranker
    config = ImprovedRankerConfig()
    improved_ranker = create_improved_ranker(config)

    # Initialize parameters
    params = improved_ranker.init(key, sample_predictions)

    # Get improved scores and ranking
    improved_scores = improved_ranker.apply(params, None, sample_predictions)
    improved_ranking = jnp.argsort(-improved_scores, axis=-1)

    print("\nESMC improved ranking (uses ALL 19 predictions):")
    print(improved_ranking)

    print("\nScore comparison for batch 0:")
    print(f"Phoenix favorite_score: {sample_predictions[0, :, 0]}")
    print(f"ESMC improved scores:   {improved_scores[0]}")
