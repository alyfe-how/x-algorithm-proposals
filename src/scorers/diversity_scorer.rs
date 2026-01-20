//! MultiDimensionalDiversityScorer - Compensatory Layer for X Algorithm
//!
//! ESMC Proposal #3: Addresses the Narrow Diversity Implementation
//!
//! Problem: Only author diversity is implemented (attenuating repeated authors)
//! Missing dimensions:
//! - Topic diversity (prevents echo chambers)
//! - Temporal diversity (balances stale vs breaking content)
//! - Sentiment diversity (prevents doom-scrolling)
//! - Source-type diversity (original vs repost vs reply balance)
//!
//! Solution: Multi-dimensional DiversityScorer struct
//! Pattern: EXTEND THE EXISTING PATTERN, NOT REPLACE

use std::collections::HashMap;

/// Configuration for each diversity dimension
#[derive(Debug, Clone)]
pub struct DiversityConfig {
    /// Author diversity - existing X algorithm behavior
    pub author_attenuation: f32,
    /// Topic diversity - new dimension
    pub topic_penalty: f32,
    /// Temporal diversity - new dimension
    pub recency_distribution: RecencyConfig,
    /// Sentiment diversity - new dimension
    pub sentiment_balance: SentimentConfig,
    /// Source-type diversity - new dimension
    pub source_type_mix: SourceTypeMixConfig,
}

impl Default for DiversityConfig {
    fn default() -> Self {
        Self {
            author_attenuation: 0.5,  // Existing X algorithm value
            topic_penalty: 0.3,
            recency_distribution: RecencyConfig::default(),
            sentiment_balance: SentimentConfig::default(),
            source_type_mix: SourceTypeMixConfig::default(),
        }
    }
}

/// Configuration for temporal/recency diversity
#[derive(Debug, Clone)]
pub struct RecencyConfig {
    /// Target percentage of posts from last hour
    pub last_hour_target: f32,
    /// Target percentage of posts from last 24 hours
    pub last_day_target: f32,
    /// Target percentage of evergreen/older content
    pub evergreen_target: f32,
    /// Penalty weight for deviation from targets
    pub deviation_penalty: f32,
}

impl Default for RecencyConfig {
    fn default() -> Self {
        Self {
            last_hour_target: 0.3,   // 30% very fresh
            last_day_target: 0.5,    // 50% from today
            evergreen_target: 0.2,   // 20% older/evergreen
            deviation_penalty: 0.2,
        }
    }
}

/// Configuration for sentiment diversity (anti-doom-scroll)
#[derive(Debug, Clone)]
pub struct SentimentConfig {
    /// Target positive:neutral:negative ratio
    pub positive_target: f32,
    pub neutral_target: f32,
    pub negative_target: f32,
    /// Max consecutive posts of same sentiment
    pub max_consecutive_same: usize,
    /// Penalty for exceeding consecutive limit
    pub consecutive_penalty: f32,
}

impl Default for SentimentConfig {
    fn default() -> Self {
        Self {
            positive_target: 0.4,
            neutral_target: 0.4,
            negative_target: 0.2,  // Limit negative content
            max_consecutive_same: 3,
            consecutive_penalty: 0.15,
        }
    }
}

/// Configuration for source type diversity
#[derive(Debug, Clone)]
pub struct SourceTypeMixConfig {
    /// Target percentage of original posts
    pub original_target: f32,
    /// Target percentage of replies/conversations
    pub reply_target: f32,
    /// Target percentage of reposts
    pub repost_target: f32,
    /// Target percentage of quote tweets
    pub quote_target: f32,
    /// Penalty for deviation
    pub deviation_penalty: f32,
}

impl Default for SourceTypeMixConfig {
    fn default() -> Self {
        Self {
            original_target: 0.5,  // Prioritize original content
            reply_target: 0.25,    // Some conversation threads
            repost_target: 0.15,   // Limited reposts
            quote_target: 0.10,    // Some commentary
            deviation_penalty: 0.15,
        }
    }
}

/// Candidate with all diversity-relevant features
#[derive(Debug, Clone)]
pub struct DiversityCandidate {
    pub post_id: u64,
    pub author_id: u64,
    pub score: f32,
    /// Topic cluster ID (from topic model)
    pub topic_cluster: u32,
    /// Post age category
    pub age_category: AgeCategory,
    /// Sentiment classification
    pub sentiment: SentimentClass,
    /// Content source type
    pub source_type: SourceType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AgeCategory {
    LastHour,
    LastDay,
    Evergreen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SentimentClass {
    Positive,
    Neutral,
    Negative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceType {
    Original,
    Reply,
    Repost,
    Quote,
}

/// Multi-dimensional diversity scorer
pub struct MultiDimensionalDiversityScorer {
    config: DiversityConfig,
    /// Track author occurrences (existing X behavior)
    author_counts: HashMap<u64, usize>,
    /// Track topic cluster occurrences (NEW)
    topic_counts: HashMap<u32, usize>,
    /// Track age distribution (NEW)
    age_counts: HashMap<AgeCategory, usize>,
    /// Track sentiment distribution (NEW)
    sentiment_counts: HashMap<SentimentClass, usize>,
    /// Track source type distribution (NEW)
    source_type_counts: HashMap<SourceType, usize>,
    /// Track consecutive same-sentiment posts (NEW)
    last_sentiments: Vec<SentimentClass>,
    /// Total posts scored
    total_scored: usize,
}

impl MultiDimensionalDiversityScorer {
    pub fn new(config: DiversityConfig) -> Self {
        Self {
            config,
            author_counts: HashMap::new(),
            topic_counts: HashMap::new(),
            age_counts: HashMap::new(),
            sentiment_counts: HashMap::new(),
            source_type_counts: HashMap::new(),
            last_sentiments: Vec::new(),
            total_scored: 0,
        }
    }

    /// Reset state for new feed generation
    pub fn reset(&mut self) {
        self.author_counts.clear();
        self.topic_counts.clear();
        self.age_counts.clear();
        self.sentiment_counts.clear();
        self.source_type_counts.clear();
        self.last_sentiments.clear();
        self.total_scored = 0;
    }

    /// Compute author diversity penalty (existing X algorithm)
    fn author_penalty(&self, author_id: u64) -> f32 {
        let count = *self.author_counts.get(&author_id).unwrap_or(&0);
        if count == 0 {
            0.0
        } else {
            // Exponential attenuation for repeated authors
            self.config.author_attenuation * (1.0 - (-(count as f32)).exp())
        }
    }

    /// Compute topic diversity penalty (NEW)
    fn topic_penalty(&self, topic_cluster: u32) -> f32 {
        let count = *self.topic_counts.get(&topic_cluster).unwrap_or(&0);
        if count == 0 {
            0.0
        } else {
            // Penalize over-representation of same topic
            self.config.topic_penalty * (count as f32 / (self.total_scored.max(1) as f32))
        }
    }

    /// Compute temporal distribution penalty (NEW)
    fn temporal_penalty(&self, age_category: AgeCategory) -> f32 {
        if self.total_scored == 0 {
            return 0.0;
        }

        let cfg = &self.config.recency_distribution;
        let current_ratio = *self.age_counts.get(&age_category).unwrap_or(&0) as f32
            / self.total_scored as f32;

        let target = match age_category {
            AgeCategory::LastHour => cfg.last_hour_target,
            AgeCategory::LastDay => cfg.last_day_target,
            AgeCategory::Evergreen => cfg.evergreen_target,
        };

        // Penalty if already over target
        if current_ratio >= target {
            cfg.deviation_penalty * (current_ratio - target)
        } else {
            0.0  // Under target = no penalty (encourage this category)
        }
    }

    /// Compute sentiment diversity penalty (NEW - anti-doom-scroll)
    fn sentiment_penalty(&self, sentiment: SentimentClass) -> f32 {
        let cfg = &self.config.sentiment_balance;
        let mut penalty = 0.0;

        // Check consecutive same-sentiment
        let consecutive_count = self.last_sentiments.iter()
            .rev()
            .take_while(|&&s| s == sentiment)
            .count();

        if consecutive_count >= cfg.max_consecutive_same {
            penalty += cfg.consecutive_penalty;
        }

        // Check distribution targets
        if self.total_scored > 0 {
            let current_ratio = *self.sentiment_counts.get(&sentiment).unwrap_or(&0) as f32
                / self.total_scored as f32;

            let target = match sentiment {
                SentimentClass::Positive => cfg.positive_target,
                SentimentClass::Neutral => cfg.neutral_target,
                SentimentClass::Negative => cfg.negative_target,
            };

            if current_ratio >= target {
                penalty += 0.1 * (current_ratio - target);
            }
        }

        penalty
    }

    /// Compute source type diversity penalty (NEW)
    fn source_type_penalty(&self, source_type: SourceType) -> f32 {
        if self.total_scored == 0 {
            return 0.0;
        }

        let cfg = &self.config.source_type_mix;
        let current_ratio = *self.source_type_counts.get(&source_type).unwrap_or(&0) as f32
            / self.total_scored as f32;

        let target = match source_type {
            SourceType::Original => cfg.original_target,
            SourceType::Reply => cfg.reply_target,
            SourceType::Repost => cfg.repost_target,
            SourceType::Quote => cfg.quote_target,
        };

        if current_ratio >= target {
            cfg.deviation_penalty * (current_ratio - target)
        } else {
            0.0
        }
    }

    /// Score a candidate with multi-dimensional diversity penalties
    pub fn score(&mut self, candidate: &DiversityCandidate) -> f32 {
        // Compute all penalties
        let author_pen = self.author_penalty(candidate.author_id);
        let topic_pen = self.topic_penalty(candidate.topic_cluster);
        let temporal_pen = self.temporal_penalty(candidate.age_category);
        let sentiment_pen = self.sentiment_penalty(candidate.sentiment);
        let source_pen = self.source_type_penalty(candidate.source_type);

        let total_penalty = author_pen + topic_pen + temporal_pen + sentiment_pen + source_pen;

        // Update tracking state
        *self.author_counts.entry(candidate.author_id).or_insert(0) += 1;
        *self.topic_counts.entry(candidate.topic_cluster).or_insert(0) += 1;
        *self.age_counts.entry(candidate.age_category).or_insert(0) += 1;
        *self.sentiment_counts.entry(candidate.sentiment).or_insert(0) += 1;
        *self.source_type_counts.entry(candidate.source_type).or_insert(0) += 1;
        self.last_sentiments.push(candidate.sentiment);
        self.total_scored += 1;

        // Return adjusted score
        candidate.score * (1.0 - total_penalty.min(0.9))  // Cap penalty at 90%
    }

    /// Get diversity metrics for logging/debugging
    pub fn get_metrics(&self) -> DiversityMetrics {
        DiversityMetrics {
            unique_authors: self.author_counts.len(),
            unique_topics: self.topic_counts.len(),
            age_distribution: self.age_counts.clone(),
            sentiment_distribution: self.sentiment_counts.clone(),
            source_type_distribution: self.source_type_counts.clone(),
            total_posts: self.total_scored,
        }
    }
}

#[derive(Debug)]
pub struct DiversityMetrics {
    pub unique_authors: usize,
    pub unique_topics: usize,
    pub age_distribution: HashMap<AgeCategory, usize>,
    pub sentiment_distribution: HashMap<SentimentClass, usize>,
    pub source_type_distribution: HashMap<SourceType, usize>,
    pub total_posts: usize,
}

/// Integration point in Home Mixer pipeline:
///
/// ```rust
/// // Replace existing AuthorDiversityScorer with MultiDimensionalDiversityScorer
/// // in home-mixer/scorers/mod.rs
///
/// let diversity_scorer = MultiDimensionalDiversityScorer::new(DiversityConfig::default());
///
/// for candidate in candidates.iter_mut() {
///     // Enrich candidate with diversity features (topic, sentiment, etc.)
///     let diversity_candidate = enrich_for_diversity(candidate);
///     candidate.score = diversity_scorer.score(&diversity_candidate);
/// }
///
/// // Log metrics for monitoring echo chamber prevention
/// let metrics = diversity_scorer.get_metrics();
/// log_diversity_metrics(&metrics);
/// ```

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candidate(
        post_id: u64,
        author_id: u64,
        score: f32,
        topic: u32,
        sentiment: SentimentClass,
    ) -> DiversityCandidate {
        DiversityCandidate {
            post_id,
            author_id,
            score,
            topic_cluster: topic,
            age_category: AgeCategory::LastDay,
            sentiment,
            source_type: SourceType::Original,
        }
    }

    #[test]
    fn test_author_diversity() {
        let mut scorer = MultiDimensionalDiversityScorer::new(DiversityConfig::default());

        let c1 = make_candidate(1, 100, 10.0, 1, SentimentClass::Neutral);
        let c2 = make_candidate(2, 100, 10.0, 2, SentimentClass::Neutral); // Same author

        let score1 = scorer.score(&c1);
        let score2 = scorer.score(&c2);

        // Second post from same author should be penalized
        assert!(score2 < score1);
    }

    #[test]
    fn test_sentiment_diversity() {
        let mut scorer = MultiDimensionalDiversityScorer::new(DiversityConfig::default());

        // Score 4 negative posts in a row
        for i in 0..4 {
            let c = make_candidate(i, i, 10.0, i as u32, SentimentClass::Negative);
            scorer.score(&c);
        }

        // 5th negative post should be heavily penalized
        let c5 = make_candidate(5, 5, 10.0, 5, SentimentClass::Negative);
        let score_negative = scorer.score(&c5);

        // Reset and try with positive
        scorer.reset();
        for i in 0..4 {
            let c = make_candidate(i, i, 10.0, i as u32, SentimentClass::Negative);
            scorer.score(&c);
        }
        let c_positive = make_candidate(5, 5, 10.0, 5, SentimentClass::Positive);
        let score_positive = scorer.score(&c_positive);

        // Positive after negatives should score better (diversity bonus)
        assert!(score_positive > score_negative);
    }
}
