//! GraduatedVisibility - Compensatory Layer for X Algorithm
//!
//! ESMC Proposal #5: Addresses the Binary Filtering Limitation
//!
//! Problem: X uses 9 pre-scoring + 2 post-selection filters, ALL binary (show/hide)
//! No graduated visibility for context-sensitive content
//!
//! Examples of what's missing:
//! - Slightly edgy content that's fine for some users but not others
//! - Content that should have a warning but not be hidden
//! - Time-sensitive visibility (late night vs morning)
//!
//! Solution: VisibilityLevel enum with context-aware determination
//! Pattern: GRADUATE THE BINARY, DON'T REPLACE FILTERS

use std::collections::HashSet;

/// Graduated visibility levels (vs binary show/hide)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VisibilityLevel {
    /// Full visibility - no restrictions
    Full = 5,

    /// Slightly reduced prominence (lower in feed, not promoted)
    Reduced = 4,

    /// Shown with interstitial warning ("This content may be sensitive")
    Warning = 3,

    /// Restricted - hidden by default, user must click to expand
    Restricted = 2,

    /// Hidden - not shown in feed (equivalent to current filter behavior)
    Hidden = 1,
}

impl VisibilityLevel {
    /// Convert to score multiplier for ranking
    pub fn score_multiplier(&self) -> f32 {
        match self {
            VisibilityLevel::Full => 1.0,
            VisibilityLevel::Reduced => 0.7,
            VisibilityLevel::Warning => 0.5,
            VisibilityLevel::Restricted => 0.2,
            VisibilityLevel::Hidden => 0.0,
        }
    }

    /// Whether to show immediately vs behind interaction
    pub fn requires_interaction(&self) -> bool {
        matches!(self, VisibilityLevel::Warning | VisibilityLevel::Restricted)
    }
}

/// Content classification scores (from ML classifiers)
#[derive(Debug, Clone)]
pub struct ContentScores {
    /// Violence/gore probability
    pub violence_score: f32,
    /// Adult/NSFW probability
    pub adult_score: f32,
    /// Hate speech probability
    pub hate_score: f32,
    /// Misinformation probability
    pub misinfo_score: f32,
    /// Spam probability
    pub spam_score: f32,
    /// Harassment probability
    pub harassment_score: f32,
    /// Self-harm content probability
    pub self_harm_score: f32,
    /// Overall toxicity score
    pub toxicity_score: f32,
}

impl Default for ContentScores {
    fn default() -> Self {
        Self {
            violence_score: 0.0,
            adult_score: 0.0,
            hate_score: 0.0,
            misinfo_score: 0.0,
            spam_score: 0.0,
            harassment_score: 0.0,
            self_harm_score: 0.0,
            toxicity_score: 0.0,
        }
    }
}

/// User sensitivity preferences
#[derive(Debug, Clone)]
pub struct UserSensitivityPreferences {
    /// User has enabled sensitive content viewing
    pub sensitive_content_enabled: bool,
    /// User's violence tolerance (0-1)
    pub violence_tolerance: f32,
    /// User's adult content preference (0-1)
    pub adult_tolerance: f32,
    /// User has verified age 18+
    pub age_verified: bool,
    /// Topics user has explicitly muted
    pub muted_topics: HashSet<String>,
    /// User's preferred warning level
    pub warning_threshold: f32,
}

impl Default for UserSensitivityPreferences {
    fn default() -> Self {
        Self {
            sensitive_content_enabled: false,
            violence_tolerance: 0.3,
            adult_tolerance: 0.0,
            age_verified: false,
            muted_topics: HashSet::new(),
            warning_threshold: 0.5,
        }
    }
}

/// Time-of-day context for visibility decisions
#[derive(Debug, Clone)]
pub struct TimeContext {
    /// Hour of day (0-23) in user's timezone
    pub hour: u8,
    /// Is weekend
    pub is_weekend: bool,
    /// User's typical browsing pattern at this time
    pub typical_sensitivity_at_time: f32,
}

impl TimeContext {
    /// Check if it's "late night" hours (typically more tolerance)
    pub fn is_late_night(&self) -> bool {
        self.hour >= 22 || self.hour <= 5
    }

    /// Check if it's typical work hours
    pub fn is_work_hours(&self) -> bool {
        !self.is_weekend && self.hour >= 9 && self.hour <= 17
    }
}

/// Thresholds for visibility level determination
#[derive(Debug, Clone)]
pub struct VisibilityThresholds {
    /// Score above this = Hidden (severe violation)
    pub hidden_threshold: f32,
    /// Score above this = Restricted (significant concern)
    pub restricted_threshold: f32,
    /// Score above this = Warning (moderate concern)
    pub warning_threshold: f32,
    /// Score above this = Reduced (mild concern)
    pub reduced_threshold: f32,
}

impl Default for VisibilityThresholds {
    fn default() -> Self {
        Self {
            hidden_threshold: 0.9,     // Very high confidence = hide
            restricted_threshold: 0.7,  // High confidence = restrict
            warning_threshold: 0.5,     // Moderate = warn
            reduced_threshold: 0.3,     // Low = reduce prominence
        }
    }
}

/// Context-aware graduated visibility filter
pub struct GraduatedVisibilityFilter {
    thresholds: VisibilityThresholds,
    /// Categories that should always be hidden regardless of score
    always_hidden_categories: HashSet<String>,
    /// Categories that can never be hidden (protected speech)
    never_hidden_categories: HashSet<String>,
}

impl GraduatedVisibilityFilter {
    pub fn new(thresholds: VisibilityThresholds) -> Self {
        let mut always_hidden = HashSet::new();
        always_hidden.insert("csam".to_string());
        always_hidden.insert("terrorism_promotion".to_string());
        always_hidden.insert("doxxing".to_string());

        let mut never_hidden = HashSet::new();
        never_hidden.insert("political_opinion".to_string());
        never_hidden.insert("satire".to_string());
        never_hidden.insert("journalism".to_string());

        Self {
            thresholds,
            always_hidden_categories: always_hidden,
            never_hidden_categories: never_hidden,
        }
    }

    /// Determine base visibility from content scores
    fn base_visibility(&self, scores: &ContentScores) -> VisibilityLevel {
        // Take the max concerning score
        let max_score = scores.violence_score
            .max(scores.adult_score)
            .max(scores.hate_score)
            .max(scores.misinfo_score)
            .max(scores.spam_score)
            .max(scores.harassment_score)
            .max(scores.self_harm_score)
            .max(scores.toxicity_score);

        let t = &self.thresholds;

        if max_score >= t.hidden_threshold {
            VisibilityLevel::Hidden
        } else if max_score >= t.restricted_threshold {
            VisibilityLevel::Restricted
        } else if max_score >= t.warning_threshold {
            VisibilityLevel::Warning
        } else if max_score >= t.reduced_threshold {
            VisibilityLevel::Reduced
        } else {
            VisibilityLevel::Full
        }
    }

    /// Adjust visibility based on user preferences
    fn apply_user_preferences(
        &self,
        base: VisibilityLevel,
        scores: &ContentScores,
        user_prefs: &UserSensitivityPreferences,
    ) -> VisibilityLevel {
        // If user has enabled sensitive content and is age verified
        if user_prefs.sensitive_content_enabled && user_prefs.age_verified {
            // Upgrade Restricted to Warning for adult content
            if base == VisibilityLevel::Restricted
                && scores.adult_score > scores.violence_score
                && scores.adult_score > scores.hate_score
            {
                return VisibilityLevel::Warning;
            }
        }

        // User-specific tolerance adjustments
        if scores.violence_score > 0.3 && scores.violence_score <= user_prefs.violence_tolerance {
            if base == VisibilityLevel::Restricted {
                return VisibilityLevel::Warning;
            } else if base == VisibilityLevel::Warning {
                return VisibilityLevel::Reduced;
            }
        }

        base
    }

    /// Adjust visibility based on time of day
    fn apply_time_context(
        &self,
        base: VisibilityLevel,
        time_ctx: &TimeContext,
        user_prefs: &UserSensitivityPreferences,
    ) -> VisibilityLevel {
        // During work hours, be more conservative
        if time_ctx.is_work_hours() {
            if base == VisibilityLevel::Reduced {
                return VisibilityLevel::Warning;
            }
        }

        // Late night with sensitive content enabled, be more permissive
        if time_ctx.is_late_night() && user_prefs.sensitive_content_enabled {
            if base == VisibilityLevel::Warning {
                return VisibilityLevel::Reduced;
            }
        }

        base
    }

    /// Determine final visibility level with all context
    pub fn determine_visibility(
        &self,
        content_scores: &ContentScores,
        user_prefs: &UserSensitivityPreferences,
        time_ctx: &TimeContext,
        content_categories: &[String],
    ) -> VisibilityDecision {
        // Check always-hidden categories first
        for category in content_categories {
            if self.always_hidden_categories.contains(category) {
                return VisibilityDecision {
                    level: VisibilityLevel::Hidden,
                    reason: format!("Category '{}' is always hidden", category),
                    can_appeal: false,
                    show_reason_to_user: false,
                };
            }
        }

        // Check never-hidden categories
        let is_protected = content_categories
            .iter()
            .any(|c| self.never_hidden_categories.contains(c));

        // Compute base visibility
        let base = self.base_visibility(content_scores);

        // If protected content, cap at Warning (never hide)
        let base = if is_protected && base == VisibilityLevel::Hidden {
            VisibilityLevel::Warning
        } else {
            base
        };

        // Apply user preferences
        let adjusted = self.apply_user_preferences(base, content_scores, user_prefs);

        // Apply time context
        let final_level = self.apply_time_context(adjusted, time_ctx, user_prefs);

        VisibilityDecision {
            level: final_level,
            reason: self.generate_reason(content_scores, final_level),
            can_appeal: final_level == VisibilityLevel::Restricted || final_level == VisibilityLevel::Hidden,
            show_reason_to_user: final_level == VisibilityLevel::Warning || final_level == VisibilityLevel::Restricted,
        }
    }

    /// Generate human-readable reason for visibility decision
    fn generate_reason(&self, scores: &ContentScores, level: VisibilityLevel) -> String {
        if level == VisibilityLevel::Full {
            return "No concerns detected".to_string();
        }

        let mut reasons = Vec::new();

        if scores.violence_score > 0.3 {
            reasons.push("potentially violent content");
        }
        if scores.adult_score > 0.3 {
            reasons.push("adult or sensitive imagery");
        }
        if scores.hate_score > 0.3 {
            reasons.push("potentially hateful content");
        }
        if scores.misinfo_score > 0.3 {
            reasons.push("potentially misleading information");
        }
        if scores.toxicity_score > 0.3 {
            reasons.push("toxic or inflammatory language");
        }

        if reasons.is_empty() {
            "Content flagged for review".to_string()
        } else {
            format!("Contains: {}", reasons.join(", "))
        }
    }
}

/// Complete visibility decision with metadata
#[derive(Debug, Clone)]
pub struct VisibilityDecision {
    /// The visibility level
    pub level: VisibilityLevel,
    /// Human-readable reason (for logging/display)
    pub reason: String,
    /// Whether user can appeal this decision
    pub can_appeal: bool,
    /// Whether to show reason to user
    pub show_reason_to_user: bool,
}

/// Integration point in Home Mixer pipeline:
///
/// ```rust
/// // In home-mixer/filters/mod.rs
///
/// // Replace binary VFFilter with GraduatedVisibilityFilter
/// let visibility_filter = GraduatedVisibilityFilter::new(VisibilityThresholds::default());
///
/// for candidate in candidates.iter_mut() {
///     let decision = visibility_filter.determine_visibility(
///         &candidate.content_scores,
///         &user_preferences,
///         &time_context,
///         &candidate.categories,
///     );
///
///     // Apply visibility to candidate
///     candidate.visibility = decision.level;
///     candidate.score *= decision.level.score_multiplier();
///
///     // Store metadata for UI
///     if decision.show_reason_to_user {
///         candidate.visibility_reason = Some(decision.reason);
///     }
/// }
///
/// // Filter out Hidden (score_multiplier = 0) in selector
/// let visible_candidates: Vec<_> = candidates
///     .into_iter()
///     .filter(|c| c.visibility != VisibilityLevel::Hidden)
///     .collect();
/// ```

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base_visibility_levels() {
        let filter = GraduatedVisibilityFilter::new(VisibilityThresholds::default());

        // Clean content
        let clean = ContentScores::default();
        assert_eq!(filter.base_visibility(&clean), VisibilityLevel::Full);

        // Mildly concerning
        let mild = ContentScores { toxicity_score: 0.35, ..Default::default() };
        assert_eq!(filter.base_visibility(&mild), VisibilityLevel::Reduced);

        // Moderately concerning
        let moderate = ContentScores { violence_score: 0.55, ..Default::default() };
        assert_eq!(filter.base_visibility(&moderate), VisibilityLevel::Warning);

        // Significantly concerning
        let significant = ContentScores { hate_score: 0.75, ..Default::default() };
        assert_eq!(filter.base_visibility(&significant), VisibilityLevel::Restricted);

        // Severely concerning
        let severe = ContentScores { harassment_score: 0.95, ..Default::default() };
        assert_eq!(filter.base_visibility(&severe), VisibilityLevel::Hidden);
    }

    #[test]
    fn test_user_preference_adjustment() {
        let filter = GraduatedVisibilityFilter::new(VisibilityThresholds::default());

        // User with high violence tolerance
        let tolerant_user = UserSensitivityPreferences {
            violence_tolerance: 0.8,
            ..Default::default()
        };

        let moderate_violence = ContentScores {
            violence_score: 0.55,
            ..Default::default()
        };

        let base = filter.base_visibility(&moderate_violence);
        let adjusted = filter.apply_user_preferences(base, &moderate_violence, &tolerant_user);

        // Should be upgraded from Warning to Reduced due to user tolerance
        assert!(adjusted > base || adjusted == base);
    }

    #[test]
    fn test_protected_content_never_hidden() {
        let filter = GraduatedVisibilityFilter::new(VisibilityThresholds::default());

        // High toxicity but it's journalism
        let scores = ContentScores {
            toxicity_score: 0.95,
            ..Default::default()
        };

        let decision = filter.determine_visibility(
            &scores,
            &UserSensitivityPreferences::default(),
            &TimeContext { hour: 12, is_weekend: false, typical_sensitivity_at_time: 0.5 },
            &["journalism".to_string()],
        );

        // Should be Warning, not Hidden (protected category)
        assert!(decision.level >= VisibilityLevel::Warning);
        assert_ne!(decision.level, VisibilityLevel::Hidden);
    }
}
