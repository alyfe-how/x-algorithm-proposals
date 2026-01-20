//! X Algorithm Compensatory Layers - ESMC Proposals
//!
//! This crate provides compensatory engineering layers for X's For You feed algorithm.
//! Each module addresses a specific limitation identified in the open-sourced algorithm.
//!
//! # Philosophy
//!
//! **Augment, don't replace.** Each layer wraps or extends existing functionality
//! without breaking backward compatibility. All layers support gradual rollout
//! via configurable weights.
//!
//! # Proposals
//!
//! 1. **NonLinearScorer** - Learns non-linear engagement interactions
//! 2. **ListwiseReranker** - Adds contextual reranking for top candidates
//! 3. **MultiDimensionalDiversityScorer** - Extends diversity beyond authors
//! 4. **SatisfactionPredictor** - Calibrates engagement with user satisfaction
//! 5. **GraduatedVisibilityFilter** - Replaces binary filters with 5-level visibility

pub mod scorers {
    pub mod non_linear_scorer;
    pub mod diversity_scorer;
    pub mod satisfaction_predictor;
}

pub mod rerankers {
    pub mod listwise_reranker;
}

pub mod filters {
    pub mod graduated_visibility;
}

// Re-exports for convenience
pub use scorers::non_linear_scorer::NonLinearScorer;
pub use scorers::diversity_scorer::MultiDimensionalDiversityScorer;
pub use scorers::satisfaction_predictor::SatisfactionPredictor;
pub use rerankers::listwise_reranker::ListwiseReranker;
pub use filters::graduated_visibility::GraduatedVisibilityFilter;
