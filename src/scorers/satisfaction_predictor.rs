//! SatisfactionPredictor - Compensatory Layer for X Algorithm
//!
//! ESMC Proposal #4: Addresses the Engagement vs Satisfaction Gap
//!
//! Problem: Phoenix predicts engagement actions (like, reply, repost, click...)
//! but these optimize for engagement, NOT user satisfaction.
//!
//! Critical omission: No P(satisfied), P(learned_something), P(time_well_spent)
//!
//! Elon himself noted: "The algorithm is dumb" - optimizing for clicks over value
//!
//! Solution: SatisfactionPredictor compensatory layer with proxy signals
//! Final blend: 0.6 × engagement_pred + 0.4 × satisfaction_adj
//!
//! Pattern: CALIBRATE EXISTING SIGNAL, DON'T REPLACE

/// Proxy signals that indicate satisfaction (vs pure engagement)
///
/// These are harder to game than clicks/likes and better indicate
/// whether the user actually found value in the content
#[derive(Debug, Clone)]
pub struct SatisfactionSignals {
    /// Long dwell time without scrolling indicates genuine reading/watching
    /// (vs rage-scrolling or confusion)
    pub dwell_without_scroll: f32,  // Weight: 0.30

    /// User returns to X after this content (positive session end)
    /// vs closes app and doesn't return for hours (negative session end)
    pub return_visit_likelihood: f32,  // Weight: 0.25

    /// User shares content outside X (copy link, share to other apps)
    /// Indicates content worth sharing beyond platform
    pub external_share_prob: f32,  // Weight: 0.20

    /// Session ends without rapid scrolling/closing
    /// (Not rage-quitting or boredom-closing)
    pub session_end_without_rage: f32,  // Weight: 0.15

    /// Explicit positive survey response (rare but high signal)
    pub survey_response_positive: f32,  // Weight: 0.10
}

impl Default for SatisfactionSignals {
    fn default() -> Self {
        Self {
            dwell_without_scroll: 0.5,
            return_visit_likelihood: 0.5,
            external_share_prob: 0.3,
            session_end_without_rage: 0.6,
            survey_response_positive: 0.5,
        }
    }
}

/// Weights for satisfaction signal combination
#[derive(Debug, Clone)]
pub struct SatisfactionWeights {
    pub dwell_without_scroll: f32,
    pub return_visit_likelihood: f32,
    pub external_share_prob: f32,
    pub session_end_without_rage: f32,
    pub survey_response_positive: f32,
}

impl Default for SatisfactionWeights {
    fn default() -> Self {
        Self {
            dwell_without_scroll: 0.30,
            return_visit_likelihood: 0.25,
            external_share_prob: 0.20,
            session_end_without_rage: 0.15,
            survey_response_positive: 0.10,
        }
    }
}

/// Negative satisfaction indicators (things that look like engagement
/// but indicate dissatisfaction)
#[derive(Debug, Clone)]
pub struct DissatisfactionSignals {
    /// Rage-quit probability (rapid close after viewing)
    pub rage_quit_prob: f32,

    /// Doom-scroll indicator (fast scrolling, no stops)
    pub doom_scroll_prob: f32,

    /// Hate-engagement (engaging to argue/mock)
    pub hate_engagement_prob: f32,

    /// Regret likelihood (undo actions, delete replies)
    pub regret_likelihood: f32,
}

impl Default for DissatisfactionSignals {
    fn default() -> Self {
        Self {
            rage_quit_prob: 0.1,
            doom_scroll_prob: 0.2,
            hate_engagement_prob: 0.05,
            regret_likelihood: 0.1,
        }
    }
}

/// Feature inputs for satisfaction model
#[derive(Debug, Clone)]
pub struct SatisfactionFeatures {
    // Content features
    pub content_length: u32,
    pub has_media: bool,
    pub is_thread: bool,
    pub information_density: f32,  // Estimated info per token

    // User-content interaction history features
    pub user_topic_affinity: f32,  // How much user engages with this topic
    pub author_quality_score: f32,  // Author's historical satisfaction rate

    // Session context features
    pub session_duration_so_far: u32,  // Seconds
    pub posts_seen_this_session: u32,
    pub negative_actions_this_session: u32,

    // Time context
    pub is_peak_hours: bool,  // User's typical high-engagement time
    pub time_since_last_visit: u32,  // Hours
}

/// SatisfactionPredictor: Estimates user satisfaction independent of engagement
pub struct SatisfactionPredictor {
    weights: SatisfactionWeights,
    /// Blend ratio: engagement vs satisfaction
    /// 0.0 = pure engagement, 1.0 = pure satisfaction
    satisfaction_weight: f32,
}

impl SatisfactionPredictor {
    pub fn new(satisfaction_weight: f32) -> Self {
        Self {
            weights: SatisfactionWeights::default(),
            satisfaction_weight: satisfaction_weight.clamp(0.0, 1.0),
        }
    }

    /// Predict satisfaction score from signals
    fn predict_satisfaction(&self, signals: &SatisfactionSignals) -> f32 {
        let w = &self.weights;

        w.dwell_without_scroll * signals.dwell_without_scroll
            + w.return_visit_likelihood * signals.return_visit_likelihood
            + w.external_share_prob * signals.external_share_prob
            + w.session_end_without_rage * signals.session_end_without_rage
            + w.survey_response_positive * signals.survey_response_positive
    }

    /// Compute dissatisfaction penalty
    fn dissatisfaction_penalty(&self, signals: &DissatisfactionSignals) -> f32 {
        // Weight negative signals more heavily (asymmetric)
        0.4 * signals.rage_quit_prob
            + 0.3 * signals.doom_scroll_prob
            + 0.2 * signals.hate_engagement_prob
            + 0.1 * signals.regret_likelihood
    }

    /// Estimate satisfaction signals from features
    /// In production: This would be a trained ML model
    pub fn estimate_signals(&self, features: &SatisfactionFeatures) -> SatisfactionSignals {
        // Heuristic estimation (replace with ML model in production)

        // Dwell without scroll: longer content, threads, info-dense content
        let dwell_signal = 0.3
            + 0.2 * (features.content_length.min(1000) as f32 / 1000.0)
            + 0.2 * if features.is_thread { 1.0 } else { 0.0 }
            + 0.3 * features.information_density;

        // Return visit: topic affinity, author quality
        let return_signal = 0.3
            + 0.4 * features.user_topic_affinity
            + 0.3 * features.author_quality_score;

        // External share: info-dense, author quality, has media
        let share_signal = 0.1
            + 0.3 * features.information_density
            + 0.3 * features.author_quality_score
            + 0.3 * if features.has_media { 1.0 } else { 0.0 };

        // Session end without rage: inversely related to negative actions
        let rage_free_signal = 1.0 - (features.negative_actions_this_session as f32 * 0.2).min(0.8);

        // Survey response: hard to estimate, use prior + topic affinity
        let survey_signal = 0.3 + 0.4 * features.user_topic_affinity;

        SatisfactionSignals {
            dwell_without_scroll: dwell_signal.clamp(0.0, 1.0),
            return_visit_likelihood: return_signal.clamp(0.0, 1.0),
            external_share_prob: share_signal.clamp(0.0, 1.0),
            session_end_without_rage: rage_free_signal.clamp(0.0, 1.0),
            survey_response_positive: survey_signal.clamp(0.0, 1.0),
        }
    }

    /// Estimate dissatisfaction signals from features
    pub fn estimate_dissatisfaction(&self, features: &SatisfactionFeatures) -> DissatisfactionSignals {
        // Rage quit: high negative actions, short session
        let rage = 0.1
            + 0.3 * (features.negative_actions_this_session as f32 * 0.1).min(0.5)
            + 0.2 * if features.session_duration_so_far < 30 { 0.3 } else { 0.0 };

        // Doom scroll: many posts seen, short session time per post
        let posts = features.posts_seen_this_session as f32;
        let duration = features.session_duration_so_far as f32;
        let time_per_post = if posts > 0.0 { duration / posts } else { 10.0 };
        let doom = if time_per_post < 2.0 { 0.4 } else { 0.1 * (5.0 / time_per_post).min(0.3) };

        // Hate engagement: low topic affinity but high engagement
        let hate = if features.user_topic_affinity < 0.3 { 0.2 } else { 0.05 };

        // Regret: hard to predict, use session negative signals
        let regret = 0.1 + 0.2 * (features.negative_actions_this_session as f32 * 0.1).min(0.3);

        DissatisfactionSignals {
            rage_quit_prob: rage.clamp(0.0, 1.0),
            doom_scroll_prob: doom.clamp(0.0, 1.0),
            hate_engagement_prob: hate.clamp(0.0, 1.0),
            regret_likelihood: regret.clamp(0.0, 1.0),
        }
    }

    /// Compute satisfaction-adjusted score
    ///
    /// This is the key blending formula:
    /// final = (1 - satisfaction_weight) × engagement + satisfaction_weight × satisfaction_adj
    ///
    /// With default 0.4 weight:
    /// final = 0.6 × engagement + 0.4 × satisfaction_adj
    pub fn adjust_score(
        &self,
        engagement_score: f32,
        features: &SatisfactionFeatures,
    ) -> f32 {
        let satisfaction_signals = self.estimate_signals(features);
        let dissatisfaction_signals = self.estimate_dissatisfaction(features);

        let satisfaction_score = self.predict_satisfaction(&satisfaction_signals)
            - self.dissatisfaction_penalty(&dissatisfaction_signals);

        let satisfaction_adjusted = satisfaction_score.clamp(0.0, 1.0);

        // Blend engagement with satisfaction
        let engagement_weight = 1.0 - self.satisfaction_weight;

        (engagement_weight * engagement_score) + (self.satisfaction_weight * satisfaction_adjusted * engagement_score)
    }
}

/// Content quality signals that predict satisfaction
#[derive(Debug, Clone)]
pub struct ContentQualityIndicators {
    /// Flesch-Kincaid readability (higher = easier to read)
    pub readability_score: f32,

    /// Fact-check confidence (from external validation)
    pub factual_confidence: f32,

    /// Original reporting vs aggregation
    pub originality_score: f32,

    /// Expert/authority on topic
    pub authority_score: f32,

    /// Constructive vs inflammatory tone
    pub constructive_tone: f32,
}

impl ContentQualityIndicators {
    /// Compute overall quality score
    pub fn overall_quality(&self) -> f32 {
        0.15 * self.readability_score
            + 0.25 * self.factual_confidence
            + 0.20 * self.originality_score
            + 0.25 * self.authority_score
            + 0.15 * self.constructive_tone
    }
}

/// Integration point in Home Mixer pipeline:
///
/// ```rust
/// // In home-mixer/scorers/mod.rs, after PhoenixScorer
///
/// let satisfaction_predictor = SatisfactionPredictor::new(0.4); // 40% satisfaction weight
///
/// for candidate in candidates.iter_mut() {
///     let engagement_score = candidate.phoenix_score;
///
///     // Extract/compute satisfaction features
///     let features = SatisfactionFeatures {
///         content_length: candidate.text_length,
///         has_media: candidate.has_media,
///         is_thread: candidate.is_thread,
///         information_density: compute_info_density(&candidate.text),
///         user_topic_affinity: get_user_topic_affinity(user_id, candidate.topic),
///         author_quality_score: get_author_quality(candidate.author_id),
///         session_duration_so_far: session.duration_seconds(),
///         posts_seen_this_session: session.posts_shown,
///         negative_actions_this_session: session.negative_actions,
///         is_peak_hours: is_user_peak_time(user_id),
///         time_since_last_visit: hours_since_last_visit(user_id),
///     };
///
///     // Apply satisfaction adjustment
///     candidate.score = satisfaction_predictor.adjust_score(engagement_score, &features);
/// }
/// ```

#[cfg(test)]
mod tests {
    use super::*;

    fn default_features() -> SatisfactionFeatures {
        SatisfactionFeatures {
            content_length: 280,
            has_media: false,
            is_thread: false,
            information_density: 0.5,
            user_topic_affinity: 0.5,
            author_quality_score: 0.5,
            session_duration_so_far: 300,
            posts_seen_this_session: 20,
            negative_actions_this_session: 0,
            is_peak_hours: true,
            time_since_last_visit: 2,
        }
    }

    #[test]
    fn test_satisfaction_adjustment() {
        let predictor = SatisfactionPredictor::new(0.4);
        let features = default_features();

        let engagement_score = 10.0;
        let adjusted = predictor.adjust_score(engagement_score, &features);

        // Adjusted score should be in reasonable range
        assert!(adjusted > 0.0);
        assert!(adjusted <= engagement_score * 1.5); // Satisfaction can boost but not excessively
    }

    #[test]
    fn test_high_quality_content_boost() {
        let predictor = SatisfactionPredictor::new(0.4);

        // High quality content features
        let high_quality = SatisfactionFeatures {
            content_length: 1000,
            has_media: true,
            is_thread: true,
            information_density: 0.9,
            user_topic_affinity: 0.8,
            author_quality_score: 0.9,
            session_duration_so_far: 300,
            posts_seen_this_session: 10,
            negative_actions_this_session: 0,
            is_peak_hours: true,
            time_since_last_visit: 2,
        };

        // Low quality content features
        let low_quality = SatisfactionFeatures {
            content_length: 50,
            has_media: false,
            is_thread: false,
            information_density: 0.2,
            user_topic_affinity: 0.2,
            author_quality_score: 0.3,
            session_duration_so_far: 30,
            posts_seen_this_session: 50,
            negative_actions_this_session: 5,
            is_peak_hours: false,
            time_since_last_visit: 48,
        };

        let engagement_score = 10.0;
        let high_adjusted = predictor.adjust_score(engagement_score, &high_quality);
        let low_adjusted = predictor.adjust_score(engagement_score, &low_quality);

        // High quality should get better satisfaction adjustment
        assert!(high_adjusted > low_adjusted);
    }
}
