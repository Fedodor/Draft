//! Scoring system for hero recommendations
//!
//! Modular trait-based scorers for matchup, synergy, and composition evaluation

use crate::models::{DraftState, Hero, HeroId, TeamSide};
use std::collections::HashMap;

/// Canonicalize hero role names from any data source (heroes.json uses
/// capitalized names such as "Carry"; the scorer uses lowercase keys).
fn canonical_role(role: &str) -> Option<String> {
    let normalized = role.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" => None,
        "pusher" => Some("push".to_string()),
        "disable" => Some("disabler".to_string()),
        "initiation" => Some("initiator".to_string()),
        other => Some(other.to_string()),
    }
}

fn canonical_roles(roles: &[String]) -> Vec<String> {
    let mut result = Vec::with_capacity(roles.len());
    for role in roles {
        if let Some(role) = canonical_role(role) {
            if !result.contains(&role) {
                result.push(role);
            }
        }
    }
    result
}

/// Resolve a hero display name, falling back to the numeric id for heroes the
/// database did not provide.
fn hero_display_name(hero_names: &HashMap<HeroId, String>, hero_id: &HeroId) -> String {
    hero_names
        .get(hero_id)
        .cloned()
        .unwrap_or_else(|| hero_id.0.to_string())
}

/// Component weights for the recommendation score. All scorer outputs are in
/// [0, 1] with 0.5 as neutral, and the weights sum to 1.0 so the total score
/// stays in [0, 1] without saturating at the clamp.
pub const W_MATCHUP: f32 = 0.25;
pub const W_SYNERGY: f32 = 0.20;
pub const W_COMPOSITION: f32 = 0.15;
pub const W_META: f32 = 0.10;
pub const W_COMFORT: f32 = 0.05;
pub const W_ML: f32 = 0.25;

/// Share of the shipped ordering given to popularity (the seeded per-patch
/// pick rate) rather than the contextual components.
///
/// `docs/DRAFT_SCORER_BACKTEST.md` measured the previous context-only ordering
/// at 0.94% top-1 agreement with human picks, against 2.21% for a global
/// popularity prior and 2.48% for an equal-weight blend of the two.
/// Popularity therefore carries the majority of the ordering and the
/// contextual components refine it. The measured sweep is flat from 0.2 to 1.0
/// (all values beat the old ordering; 0.6-0.8 are within 0.05 pp of the peak),
/// so 0.6 is a round value inside that region, not a tuned peak.
pub const POPULARITY_ORDER_SHARE: f32 = 0.60;

/// Trait for all scorers in the recommendation pipeline
pub trait Scorer: Send + Sync {
    fn score(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> f32;
    fn explain(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> Vec<String>;
}

/// Matchup Scorer - evaluates how well a hero performs against enemy picks
#[derive(Clone)]
pub struct MatchupScorer {
    matchup_data: HashMap<HeroId, Vec<crate::models::HeroMatchup>>,
    hero_names: HashMap<HeroId, String>,
}

impl MatchupScorer {
    pub fn new() -> Self {
        Self {
            matchup_data: HashMap::new(),
            hero_names: HashMap::new(),
        }
    }

    pub fn with_data(matchup_data: HashMap<HeroId, Vec<crate::models::HeroMatchup>>) -> Self {
        Self {
            matchup_data,
            hero_names: HashMap::new(),
        }
    }

    pub fn with_hero_names(mut self, hero_names: HashMap<HeroId, String>) -> Self {
        self.hero_names = hero_names;
        self
    }

    pub fn hero_count(&self) -> usize {
        self.matchup_data.len()
    }
}

impl Default for MatchupScorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Scorer for MatchupScorer {
    fn score(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> f32 {
        let enemy_heroes: Vec<HeroId> = state
            .radiant_picks
            .iter()
            .chain(state.dire_picks.iter())
            .filter(|p| p.team != team)
            .map(|p| p.hero_id.clone())
            .collect();

        if enemy_heroes.is_empty() {
            return 0.5; // Neutral when no enemy picks
        }

        let mut total_advantage = 0.0;
        let mut count = 0;

        for enemy_id in enemy_heroes {
            if let Some(matchups) = self.matchup_data.get(&hero.id) {
                if let Some(matchup) = matchups.iter().find(|m| m.vs_hero_id == enemy_id) {
                    total_advantage += matchup.advantage;
                    count += 1;
                }
            }
        }

        if count == 0 {
            0.5
        } else {
            // Normalize from [-1, 1] to [0, 1]
            ((total_advantage / count as f32) + 1.0) / 2.0
        }
    }

    fn explain(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> Vec<String> {
        let mut explanations = Vec::new();

        let enemy_heroes: Vec<HeroId> = state
            .radiant_picks
            .iter()
            .chain(state.dire_picks.iter())
            .filter(|p| p.team != team)
            .map(|p| p.hero_id.clone())
            .collect();

        for enemy_id in enemy_heroes {
            if let Some(matchups) = self.matchup_data.get(&hero.id) {
                if let Some(matchup) = matchups.iter().find(|m| m.vs_hero_id == enemy_id) {
                    if matchup.advantage > 0.15 {
                        explanations.push(format!(
                            "Strong vs {} ({:.0}% winrate)",
                            hero_display_name(&self.hero_names, &enemy_id),
                            matchup.winrate * 100.0
                        ));
                    } else if matchup.advantage < -0.15 {
                        explanations.push(format!(
                            "Weak vs {} ({:.0}% winrate)",
                            hero_display_name(&self.hero_names, &enemy_id),
                            matchup.winrate * 100.0
                        ));
                    }
                }
            }
        }

        explanations
    }
}

/// Synergy Scorer - evaluates how well a hero synergizes with ally picks
#[derive(Clone)]
pub struct SynergyScorer {
    synergy_data: HashMap<HeroId, Vec<crate::models::HeroSynergy>>,
    hero_names: HashMap<HeroId, String>,
}

impl SynergyScorer {
    pub fn new() -> Self {
        Self {
            synergy_data: HashMap::new(),
            hero_names: HashMap::new(),
        }
    }

    pub fn with_data(synergy_data: HashMap<HeroId, Vec<crate::models::HeroSynergy>>) -> Self {
        Self {
            synergy_data,
            hero_names: HashMap::new(),
        }
    }

    pub fn with_hero_names(mut self, hero_names: HashMap<HeroId, String>) -> Self {
        self.hero_names = hero_names;
        self
    }

    pub fn hero_count(&self) -> usize {
        self.synergy_data.len()
    }
}

impl Default for SynergyScorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Scorer for SynergyScorer {
    fn score(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> f32 {
        let ally_heroes: Vec<HeroId> = state
            .radiant_picks
            .iter()
            .chain(state.dire_picks.iter())
            .filter(|p| p.team == team)
            .map(|p| p.hero_id.clone())
            .collect();

        if ally_heroes.is_empty() {
            return 0.5;
        }

        let mut total_synergy = 0.0;
        let mut count = 0;

        for ally_id in ally_heroes {
            if let Some(synergies) = self.synergy_data.get(&hero.id) {
                if let Some(synergy) = synergies.iter().find(|s| s.with_hero_id == ally_id) {
                    total_synergy += synergy.synergy;
                    count += 1;
                }
            }
        }

        if count == 0 {
            0.5
        } else {
            // Raw synergy is signed (typically [-0.8, 0.8]); map to [0, 1]
            // with 0.5 as neutral so it combines cleanly with other components.
            ((total_synergy / count as f32) + 1.0) / 2.0
        }
    }

    fn explain(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> Vec<String> {
        let mut explanations = Vec::new();

        let ally_heroes: Vec<HeroId> = state
            .radiant_picks
            .iter()
            .chain(state.dire_picks.iter())
            .filter(|p| p.team == team)
            .map(|p| p.hero_id.clone())
            .collect();

        for ally_id in ally_heroes {
            if let Some(synergies) = self.synergy_data.get(&hero.id) {
                if let Some(synergy) = synergies.iter().find(|s| s.with_hero_id == ally_id) {
                    if synergy.synergy > 0.15 {
                        explanations.push(format!(
                            "Synergizes with {} ({:.0}% winrate)",
                            hero_display_name(&self.hero_names, &ally_id),
                            synergy.winrate * 100.0
                        ));
                    }
                }
            }
        }

        explanations
    }
}

/// Composition Scorer - evaluates if a hero fills missing roles in team composition
#[derive(Clone)]
pub struct CompositionScorer {
    role_weights: HashMap<String, f32>,
    hero_roles: HashMap<HeroId, Vec<String>>,
}

impl CompositionScorer {
    pub fn new() -> Self {
        let mut role_weights = HashMap::new();
        role_weights.insert("initiator".to_string(), 1.0);
        role_weights.insert("disabler".to_string(), 1.0);
        role_weights.insert("durable".to_string(), 0.8);
        role_weights.insert("support".to_string(), 0.7);
        role_weights.insert("nuker".to_string(), 0.6);
        role_weights.insert("push".to_string(), 0.5);
        role_weights.insert("escape".to_string(), 0.4);
        role_weights.insert("carry".to_string(), 0.9);

        Self {
            role_weights,
            hero_roles: HashMap::new(),
        }
    }

    pub fn with_hero_roles(mut self, hero_roles: HashMap<HeroId, Vec<String>>) -> Self {
        self.hero_roles = hero_roles
            .into_iter()
            .map(|(hero_id, roles)| (hero_id, canonical_roles(&roles)))
            .collect();
        self
    }

    fn team_role_counts(&self, state: &DraftState, team: TeamSide) -> HashMap<String, f32> {
        let mut team_roles: HashMap<String, f32> = HashMap::new();
        for pick in state.radiant_picks.iter().chain(state.dire_picks.iter()) {
            if pick.team != team {
                continue;
            }
            if let Some(roles) = self.hero_roles.get(&pick.hero_id) {
                for role in roles {
                    *team_roles.entry(role.clone()).or_insert(0.0) += 1.0;
                }
            }
        }
        team_roles
    }
}

impl Default for CompositionScorer {
    fn default() -> Self {
        Self::new()
    }
}

impl Scorer for CompositionScorer {
    fn score(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> f32 {
        let team_roles = self.team_role_counts(state, team);

        // Score this hero based on missing roles
        let mut score = 0.0;
        let mut total_weight = 0.0;

        for role in canonical_roles(&hero.roles) {
            let weight = self.role_weights.get(&role).copied().unwrap_or(0.5);
            let current_count = team_roles.get(&role).copied().unwrap_or(0.0);

            // Higher score if team lacks this role
            let missing_factor = (1.0 - (current_count / 3.0).min(1.0)).max(0.2);
            score += weight * missing_factor;
            total_weight += weight;
        }

        if total_weight == 0.0 {
            0.5
        } else {
            (score / total_weight).clamp(0.0, 1.0)
        }
    }

    fn explain(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> Vec<String> {
        let mut explanations = Vec::new();

        let team_roles = self.team_role_counts(state, team);

        for role in canonical_roles(&hero.roles) {
            let current = team_roles.get(&role).copied().unwrap_or(0.0) as i32;
            if current == 0 {
                explanations.push(format!("Fills missing {}", role));
            } else if current == 1 {
                explanations.push(format!("Adds second {}", role));
            }
        }

        explanations
    }
}

/// Component weights for the current ML mode. With ML disabled the remaining
/// weights are renormalized so they still sum to 1.0.
pub fn active_weights(ml_enabled: bool) -> [f32; 6] {
    if ml_enabled {
        return [W_MATCHUP, W_SYNERGY, W_COMPOSITION, W_META, W_COMFORT, W_ML];
    }

    let heuristic_sum = W_MATCHUP + W_SYNERGY + W_COMPOSITION + W_META + W_COMFORT;
    [
        W_MATCHUP / heuristic_sum,
        W_SYNERGY / heuristic_sum,
        W_COMPOSITION / heuristic_sum,
        W_META / heuristic_sum,
        W_COMFORT / heuristic_sum,
        0.0,
    ]
}

/// Weighted sum of the six contextual components, clamped to [0, 1].
pub fn context_total(values: [f32; 6], ml_enabled: bool) -> f32 {
    let weights = active_weights(ml_enabled);
    values
        .iter()
        .zip(weights.iter())
        .map(|(value, weight)| value * weight)
        .sum::<f32>()
        .clamp(0.0, 1.0)
}

/// Final ordering score: popularity carries [`POPULARITY_ORDER_SHARE`], the
/// contextual components the remainder. Both inputs are in [0, 1].
pub fn blended_total(context: f32, popularity: f32) -> f32 {
    (POPULARITY_ORDER_SHARE * popularity + (1.0 - POPULARITY_ORDER_SHARE) * context).clamp(0.0, 1.0)
}

/// Popularity percentile of every available hero on the active patch, in
/// [0, 1] where 1 is the most-picked hero in the current pool.
///
/// The shipped ordering is popularity-first: the seeded per-patch pick rate
/// is the primary signal and the contextual components refine it. Ranks are
/// computed inside the current pool so the value is scale-free. A hero with
/// no seeded pick rate keeps the neutral 0.5 instead of being treated as
/// never picked, because a hero added after the meta snapshot has no row.
pub fn popularity_percentiles(
    state: &DraftState,
    pickrates: &HashMap<HeroId, f32>,
) -> HashMap<HeroId, f32> {
    let mut known: Vec<(&HeroId, f32)> = state
        .available_heroes
        .iter()
        .filter_map(|hero_id| pickrates.get(hero_id).copied().map(|rate| (hero_id, rate)))
        .collect();

    let mut percentiles: HashMap<HeroId, f32> = state
        .available_heroes
        .iter()
        .map(|hero_id| (hero_id.clone(), 0.5))
        .collect();
    if known.len() > 1 {
        known.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0 .0.cmp(&b.0 .0)));
        let last = (known.len() - 1) as f32;
        for (rank, (hero_id, _)) in known.iter().enumerate() {
            percentiles.insert((*hero_id).clone(), 1.0 - rank as f32 / last);
        }
    }
    percentiles
}

/// Inputs that supplement the context scorers.
pub struct CandidateContext {
    pub popularity: f32,
    pub meta: f32,
    pub comfort: f32,
    pub ml: f32,
    pub ml_enabled: bool,
}

pub fn score_candidate(
    hero: &Hero,
    state: &DraftState,
    team: TeamSide,
    (matchups, synergies, composition): (&MatchupScorer, &SynergyScorer, &CompositionScorer),
    input: CandidateContext,
) -> crate::models::ScoreBreakdown {
    let matchup = matchups.score(hero, state, team);
    let synergy = synergies.score(hero, state, team);
    let composition = composition.score(hero, state, team);
    let context = context_total(
        [
            matchup,
            synergy,
            composition,
            input.meta,
            input.comfort,
            input.ml,
        ],
        input.ml_enabled,
    );
    crate::models::ScoreBreakdown {
        popularity: input.popularity,
        matchup,
        synergy,
        composition,
        meta: input.meta,
        comfort: input.comfort,
        ml: input.ml,
        total: blended_total(context, input.popularity),
    }
}
