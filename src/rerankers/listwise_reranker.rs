//! ListwiseReranker - Compensatory Layer for X Algorithm
//!
//! ESMC Proposal #2: Addresses the Candidate Isolation Trade-off
//!
//! Problem: Phoenix uses candidate isolation (posts can't attend to each other)
//! - Enables caching and batch-agnostic scoring (GOOD)
//! - But prevents contextual comparison, redundancy detection, narrative flow (BAD)
//!
//! Solution: Two-stage pattern
//! - Stage 1: Keep Phoenix isolated scoring (cacheable)
//! - Stage 2: Add listwise reranker considering top-50 together
//!
//! Pattern: AUGMENT THE PIPELINE, DON'T REPLACE PHOENIX

use std::collections::HashSet;

/// A candidate post with its Phoenix score and features
#[derive(Debug, Clone)]
pub struct ScoredCandidate {
    pub post_id: u64,
    pub author_id: u64,
    pub phoenix_score: f32,
    /// Topic embedding from Phoenix (or extracted via topic model)
    pub topic_embedding: Vec<f32>,
    /// Content type classification
    pub content_type: ContentType,
    /// Timestamp of post creation
    pub created_at: u64,
    /// Is this a repost/quote of another post?
    pub quoted_post_id: Option<u64>,
    /// Sentiment score (-1.0 to 1.0)
    pub sentiment: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ContentType {
    Original,
    Reply,
    Repost,
    Quote,
    Thread,
}

/// Listwise reranking that considers candidates together
pub struct ListwiseReranker {
    /// How much to weight redundancy penalties
    pub redundancy_weight: f32,
    /// How much to weight narrative flow bonuses
    pub flow_weight: f32,
    /// Similarity threshold for redundancy detection
    pub similarity_threshold: f32,
    /// Number of top candidates to consider for reranking
    pub top_k: usize,
}

impl Default for ListwiseReranker {
    fn default() -> Self {
        Self {
            redundancy_weight: 0.3,
            flow_weight: 0.2,
            similarity_threshold: 0.85,
            top_k: 50,
        }
    }
}

impl ListwiseReranker {
    /// Compute cosine similarity between two embeddings
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }

        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a * norm_b)
    }

    /// Detect redundant content (similar topics, quoted same post, etc.)
    fn compute_redundancy_penalties(&self, candidates: &[ScoredCandidate]) -> Vec<f32> {
        let n = candidates.len();
        let mut penalties = vec![0.0f32; n];
        let mut seen_quoted: HashSet<u64> = HashSet::new();

        for i in 0..n {
            let candidate = &candidates[i];

            // Penalty for quoting/reposting same content as earlier in list
            if let Some(quoted_id) = candidate.quoted_post_id {
                if seen_quoted.contains(&quoted_id) {
                    penalties[i] += 0.5; // Already seen this quoted content
                }
                seen_quoted.insert(quoted_id);
            }

            // Penalty for topic similarity to earlier candidates
            for j in 0..i {
                let similarity = Self::cosine_similarity(
                    &candidate.topic_embedding,
                    &candidates[j].topic_embedding,
                );

                if similarity > self.similarity_threshold {
                    // Diminishing penalty based on position gap
                    let position_factor = 1.0 / (1.0 + (i - j) as f32 * 0.1);
                    penalties[i] += (similarity - self.similarity_threshold) * position_factor;
                }
            }
        }

        penalties
    }

    /// Compute narrative flow bonuses (good transitions between topics)
    fn compute_flow_bonuses(&self, candidates: &[ScoredCandidate]) -> Vec<f32> {
        let n = candidates.len();
        let mut bonuses = vec![0.0f32; n];

        for i in 1..n {
            let prev = &candidates[i - 1];
            let curr = &candidates[i];

            // Bonus for good topic transitions (not too similar, not too different)
            let similarity = Self::cosine_similarity(
                &curr.topic_embedding,
                &prev.topic_embedding,
            );

            // Sweet spot: 0.3-0.6 similarity is good narrative flow
            if similarity >= 0.3 && similarity <= 0.6 {
                bonuses[i] += 0.1;
            }

            // Bonus for sentiment variety (prevents doom-scrolling)
            let sentiment_diff = (curr.sentiment - prev.sentiment).abs();
            if sentiment_diff > 0.5 {
                bonuses[i] += 0.05;
            }

            // Bonus for content type variety
            if curr.content_type != prev.content_type {
                bonuses[i] += 0.03;
            }

            // Bonus for breaking up reposts with original content
            if prev.content_type == ContentType::Repost
                && curr.content_type == ContentType::Original {
                bonuses[i] += 0.05;
            }
        }

        bonuses
    }

    /// Rerank candidates considering listwise context
    ///
    /// This is Stage 2 of the two-stage pattern:
    /// - Stage 1 (Phoenix): Isolated scoring for each candidate
    /// - Stage 2 (This): Listwise reranking considering context
    pub fn rerank(&self, mut candidates: Vec<ScoredCandidate>) -> Vec<ScoredCandidate> {
        if candidates.len() <= 1 {
            return candidates;
        }

        // Sort by Phoenix score first (preserves Stage 1 ranking as baseline)
        candidates.sort_by(|a, b| {
            b.phoenix_score.partial_cmp(&a.phoenix_score).unwrap()
        });

        // Only rerank top-K
        let rerank_count = candidates.len().min(self.top_k);
        let (mut to_rerank, rest) = candidates.split_at_mut(rerank_count)
            .0.to_vec().into_iter()
            .zip(std::iter::repeat(()))
            .map(|(c, _)| c)
            .collect::<Vec<_>>()
            .into_iter()
            .enumerate()
            .map(|(_, c)| c)
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Vec<_>>();

        // Recompute for clean slice
        let to_rerank: Vec<ScoredCandidate> = candidates.iter()
            .take(rerank_count)
            .cloned()
            .collect();
        let rest: Vec<ScoredCandidate> = candidates.iter()
            .skip(rerank_count)
            .cloned()
            .collect();

        // Compute contextual adjustments
        let penalties = self.compute_redundancy_penalties(&to_rerank);
        let bonuses = self.compute_flow_bonuses(&to_rerank);

        // Apply adjustments to create final scores
        let mut adjusted: Vec<(ScoredCandidate, f32)> = to_rerank
            .into_iter()
            .enumerate()
            .map(|(i, mut c)| {
                let adjustment =
                    - (self.redundancy_weight * penalties[i])
                    + (self.flow_weight * bonuses[i]);
                let final_score = c.phoenix_score + adjustment;
                (c, final_score)
            })
            .collect();

        // Re-sort by adjusted scores
        adjusted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        // Combine reranked top-K with rest
        let mut result: Vec<ScoredCandidate> = adjusted
            .into_iter()
            .map(|(c, _)| c)
            .collect();
        result.extend(rest);

        result
    }
}

/// Integration point in Home Mixer pipeline:
///
/// ```rust
/// // In home-mixer/selectors/mod.rs
///
/// // After Phoenix scoring, before final selection:
/// let scored_candidates = phoenix_scorer.score_all(candidates);
///
/// // NEW: Stage 2 listwise reranking
/// let reranker = ListwiseReranker::default();
/// let reranked = reranker.rerank(scored_candidates);
///
/// // Continue with selection
/// let final_feed = selector.select_top_k(reranked, feed_size);
/// ```

#[cfg(test)]
mod tests {
    use super::*;

    fn make_candidate(
        post_id: u64,
        score: f32,
        topic: Vec<f32>,
        content_type: ContentType,
        sentiment: f32,
    ) -> ScoredCandidate {
        ScoredCandidate {
            post_id,
            author_id: 1,
            phoenix_score: score,
            topic_embedding: topic,
            content_type,
            created_at: 0,
            quoted_post_id: None,
            sentiment,
        }
    }

    #[test]
    fn test_redundancy_detection() {
        let reranker = ListwiseReranker::default();

        // Two posts with very similar topics
        let candidates = vec![
            make_candidate(1, 10.0, vec![1.0, 0.0, 0.0], ContentType::Original, 0.5),
            make_candidate(2, 9.0, vec![0.99, 0.01, 0.0], ContentType::Original, 0.5), // Very similar
            make_candidate(3, 8.0, vec![0.0, 1.0, 0.0], ContentType::Original, 0.5), // Different
        ];

        let penalties = reranker.compute_redundancy_penalties(&candidates);

        // Second candidate should have penalty for similarity to first
        assert!(penalties[1] > penalties[0]);
        assert!(penalties[1] > penalties[2]);
    }

    #[test]
    fn test_rerank_preserves_order_when_no_redundancy() {
        let reranker = ListwiseReranker::default();

        // Diverse candidates - should mostly preserve Phoenix order
        let candidates = vec![
            make_candidate(1, 10.0, vec![1.0, 0.0, 0.0], ContentType::Original, 0.5),
            make_candidate(2, 9.0, vec![0.0, 1.0, 0.0], ContentType::Reply, -0.3),
            make_candidate(3, 8.0, vec![0.0, 0.0, 1.0], ContentType::Repost, 0.8),
        ];

        let reranked = reranker.rerank(candidates);

        // First place should still be first (highest Phoenix score, no penalties)
        assert_eq!(reranked[0].post_id, 1);
    }
}
