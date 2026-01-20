//! NonLinearScorer - Compensatory Layer for X Algorithm
//!
//! ESMC Proposal #1: Addresses the "dumb" linear scoring limitation
//!
//! Problem: Current scoring uses Final Score = Σ(weight_i × P(action_i))
//! - Cannot capture non-linear utility curves
//! - Misses conditional dependencies (e.g., like+reply combo)
//! - No diminishing returns modeling
//!
//! Solution: MLP layer that learns non-linear interactions while keeping linear base
//! Pattern: AUGMENT, DON'T REPLACE

use std::collections::HashMap;

/// Prediction outputs from Phoenix transformer
#[derive(Debug, Clone)]
pub struct EngagementPredictions {
    pub p_favorite: f32,
    pub p_reply: f32,
    pub p_repost: f32,
    pub p_quote: f32,
    pub p_click: f32,
    pub p_profile_click: f32,
    pub p_video_view: f32,
    pub p_photo_expand: f32,
    pub p_share: f32,
    pub p_dwell: f32,
    pub p_follow_author: f32,
    // Negative signals
    pub p_not_interested: f32,
    pub p_block_author: f32,
    pub p_mute_author: f32,
    pub p_report: f32,
}

impl EngagementPredictions {
    /// Convert to feature vector for MLP input
    pub fn to_vec(&self) -> Vec<f32> {
        vec![
            self.p_favorite,
            self.p_reply,
            self.p_repost,
            self.p_quote,
            self.p_click,
            self.p_profile_click,
            self.p_video_view,
            self.p_photo_expand,
            self.p_share,
            self.p_dwell,
            self.p_follow_author,
            self.p_not_interested,
            self.p_block_author,
            self.p_mute_author,
            self.p_report,
        ]
    }
}

/// Weights for linear scoring (existing X algorithm weights)
#[derive(Debug, Clone)]
pub struct LinearWeights {
    pub weights: HashMap<String, f32>,
}

impl Default for LinearWeights {
    fn default() -> Self {
        let mut weights = HashMap::new();
        // Positive engagement weights (approximate - actual values are proprietary)
        weights.insert("favorite".to_string(), 1.0);
        weights.insert("reply".to_string(), 27.0);      // Replies weighted heavily
        weights.insert("repost".to_string(), 1.0);
        weights.insert("quote".to_string(), 1.0);
        weights.insert("click".to_string(), 0.5);
        weights.insert("profile_click".to_string(), 1.0);
        weights.insert("video_view".to_string(), 0.5);
        weights.insert("photo_expand".to_string(), 0.25);
        weights.insert("share".to_string(), 1.0);
        weights.insert("dwell".to_string(), 0.1);
        weights.insert("follow_author".to_string(), 4.0);
        // Negative signal weights (penalize)
        weights.insert("not_interested".to_string(), -74.0);
        weights.insert("block_author".to_string(), -74.0);
        weights.insert("mute_author".to_string(), -74.0);
        weights.insert("report".to_string(), -369.0);

        Self { weights }
    }
}

/// Simple MLP for learning non-linear interactions
/// In production, this would be a trained neural network
pub struct InteractionMLP {
    // Layer 1: 15 inputs -> 32 hidden
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    // Layer 2: 32 hidden -> 16 hidden
    w2: Vec<Vec<f32>>,
    b2: Vec<f32>,
    // Layer 3: 16 hidden -> 1 output (interaction boost)
    w3: Vec<f32>,
    b3: f32,
}

impl InteractionMLP {
    /// Create with random initialization (in production: load trained weights)
    pub fn new() -> Self {
        // Placeholder - in production these would be learned weights
        Self {
            w1: vec![vec![0.1; 15]; 32],
            b1: vec![0.0; 32],
            w2: vec![vec![0.1; 32]; 16],
            b2: vec![0.0; 16],
            w3: vec![0.1; 16],
            b3: 0.0,
        }
    }

    /// Forward pass with ReLU activations
    pub fn forward(&self, input: &[f32]) -> f32 {
        // Layer 1
        let mut h1 = vec![0.0f32; 32];
        for i in 0..32 {
            for j in 0..15 {
                h1[i] += self.w1[i][j] * input[j];
            }
            h1[i] = (h1[i] + self.b1[i]).max(0.0); // ReLU
        }

        // Layer 2
        let mut h2 = vec![0.0f32; 16];
        for i in 0..16 {
            for j in 0..32 {
                h2[i] += self.w2[i][j] * h1[j];
            }
            h2[i] = (h2[i] + self.b2[i]).max(0.0); // ReLU
        }

        // Output layer (no activation - raw boost value)
        let mut output = self.b3;
        for i in 0..16 {
            output += self.w3[i] * h2[i];
        }

        output
    }
}

/// NonLinearScorer: Wraps linear scoring with learned interaction boost
///
/// Pattern: linear_base + interaction_boost (augment, not replace)
pub struct NonLinearScorer {
    linear_weights: LinearWeights,
    interaction_mlp: InteractionMLP,
    /// Weight for interaction boost (0.0 = pure linear, 1.0 = full MLP influence)
    boost_weight: f32,
}

impl NonLinearScorer {
    pub fn new(boost_weight: f32) -> Self {
        Self {
            linear_weights: LinearWeights::default(),
            interaction_mlp: InteractionMLP::new(),
            boost_weight: boost_weight.clamp(0.0, 1.0),
        }
    }

    /// Compute the original linear score
    pub fn linear_score(&self, predictions: &EngagementPredictions) -> f32 {
        let w = &self.linear_weights.weights;

        predictions.p_favorite * w.get("favorite").unwrap_or(&0.0)
            + predictions.p_reply * w.get("reply").unwrap_or(&0.0)
            + predictions.p_repost * w.get("repost").unwrap_or(&0.0)
            + predictions.p_quote * w.get("quote").unwrap_or(&0.0)
            + predictions.p_click * w.get("click").unwrap_or(&0.0)
            + predictions.p_profile_click * w.get("profile_click").unwrap_or(&0.0)
            + predictions.p_video_view * w.get("video_view").unwrap_or(&0.0)
            + predictions.p_photo_expand * w.get("photo_expand").unwrap_or(&0.0)
            + predictions.p_share * w.get("share").unwrap_or(&0.0)
            + predictions.p_dwell * w.get("dwell").unwrap_or(&0.0)
            + predictions.p_follow_author * w.get("follow_author").unwrap_or(&0.0)
            + predictions.p_not_interested * w.get("not_interested").unwrap_or(&0.0)
            + predictions.p_block_author * w.get("block_author").unwrap_or(&0.0)
            + predictions.p_mute_author * w.get("mute_author").unwrap_or(&0.0)
            + predictions.p_report * w.get("report").unwrap_or(&0.0)
    }

    /// Compute the non-linear interaction boost
    pub fn interaction_boost(&self, predictions: &EngagementPredictions) -> f32 {
        let features = predictions.to_vec();
        self.interaction_mlp.forward(&features)
    }

    /// Compute final score: linear_base + weighted interaction_boost
    ///
    /// This is the key ESMC compensatory engineering pattern:
    /// - Preserves linear base (backward compatible)
    /// - Adds learned non-linear interactions
    /// - Gradual rollout via boost_weight tuning
    pub fn score(&self, predictions: &EngagementPredictions) -> f32 {
        let linear = self.linear_score(predictions);
        let boost = self.interaction_boost(predictions);

        // Augment, don't replace
        linear + (self.boost_weight * boost)
    }
}

/// Example interactions the MLP can learn:
///
/// 1. Like + Reply combo: High P(favorite) AND high P(reply) together
///    indicates strong engagement - boost more than sum of parts
///
/// 2. Diminishing returns: Once P(favorite) > 0.8, additional probability
///    provides less marginal value
///
/// 3. Conditional negatives: P(not_interested) is worse when P(dwell) is high
///    (user looked carefully then explicitly rejected)
///
/// 4. Video engagement patterns: P(video_view) + P(share) together
///    indicates viral potential
///
/// 5. Author relationship signals: P(follow_author) modifies interpretation
///    of other engagement predictions

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_score() {
        let scorer = NonLinearScorer::new(0.0); // Pure linear
        let predictions = EngagementPredictions {
            p_favorite: 0.5,
            p_reply: 0.1,
            p_repost: 0.2,
            p_quote: 0.05,
            p_click: 0.3,
            p_profile_click: 0.1,
            p_video_view: 0.0,
            p_photo_expand: 0.1,
            p_share: 0.05,
            p_dwell: 0.8,
            p_follow_author: 0.02,
            p_not_interested: 0.01,
            p_block_author: 0.001,
            p_mute_author: 0.001,
            p_report: 0.0001,
        };

        let score = scorer.score(&predictions);
        assert!(score > 0.0, "Score should be positive for this engagement profile");
    }

    #[test]
    fn test_non_linear_boost() {
        let scorer = NonLinearScorer::new(0.5); // 50% boost weight
        let predictions = EngagementPredictions {
            p_favorite: 0.9,
            p_reply: 0.8, // High combo - should get interaction boost
            p_repost: 0.3,
            p_quote: 0.1,
            p_click: 0.5,
            p_profile_click: 0.2,
            p_video_view: 0.0,
            p_photo_expand: 0.1,
            p_share: 0.4,
            p_dwell: 0.9,
            p_follow_author: 0.1,
            p_not_interested: 0.01,
            p_block_author: 0.001,
            p_mute_author: 0.001,
            p_report: 0.0001,
        };

        let linear = scorer.linear_score(&predictions);
        let total = scorer.score(&predictions);

        // With boost weight > 0, total should differ from pure linear
        // (In production with trained weights, boost would be meaningful)
        println!("Linear: {}, Total: {}", linear, total);
    }
}
