//! Desktop ONNX scorer and shared deterministic scorers.

pub use draft_core::scorer::*;

use crate::ml::build_feature_map;
use crate::models::{
    DraftPick, DraftState, Hero, HeroId, HeroMatchup, HeroSemantics, PlayerId, TeamSide,
};
use std::collections::HashMap;

/// ML Scorer - uses trained ONNX model for statistical enhancement
#[derive(Clone)]
pub struct MLScorer {
    hero_semantics: HashMap<HeroId, HeroSemantics>,
    meta_data: crate::models::MetaData,
    hero_db: Vec<Hero>,
    matchup_data: HashMap<HeroId, Vec<HeroMatchup>>,
}

impl MLScorer {
    pub fn new(
        hero_semantics: HashMap<HeroId, HeroSemantics>,
        meta_data: crate::models::MetaData,
        hero_db: Vec<Hero>,
        matchup_data: HashMap<HeroId, Vec<HeroMatchup>>,
    ) -> Self {
        Self {
            hero_semantics,
            meta_data,
            hero_db,
            matchup_data,
        }
    }

    /// Score several candidates in one inference call, building each row the
    /// same way [`Scorer::score`] does. Returns `None` when no model is loaded
    /// so the caller can fall back to the per-candidate path.
    pub fn score_batch(
        &self,
        heroes: &[&Hero],
        state: &DraftState,
        team: TeamSide,
    ) -> Option<Vec<f32>> {
        let ml_engine = crate::ml::get_ml_engine();
        let engine_guard = ml_engine.read();
        if !engine_guard.is_loaded() || heroes.is_empty() {
            return None;
        }
        let is_radiant = matches!(team, TeamSide::Radiant);
        let feature_schema = engine_guard.feature_schema();

        let build_row = |hero: &Hero| {
            let mut simulated_state = state.clone();
            let pick = DraftPick {
                hero_id: hero.id.clone(),
                player_id: PlayerId(0),
                order: simulated_state.pick_number + 1,
                team,
            };
            simulated_state.available_heroes.retain(|h| h != &hero.id);
            if is_radiant {
                simulated_state.radiant_picks.push(pick);
            } else {
                simulated_state.dire_picks.push(pick);
            }
            build_feature_map(
                &simulated_state,
                &self.hero_db,
                &self.hero_semantics,
                &self.meta_data,
                &self.matchup_data,
                feature_schema.as_deref(),
            )
        };

        // Build every row first, then pay for one session call for the pool.
        let rows: Vec<HashMap<String, f32>> = heroes.iter().map(|hero| build_row(hero)).collect();

        match engine_guard.predict_batch(&rows) {
            Ok(values) if values.len() == heroes.len() => Some(
                values
                    .into_iter()
                    .map(|prediction| {
                        if is_radiant {
                            prediction
                        } else {
                            1.0 - prediction
                        }
                    })
                    .collect(),
            ),
            _ => None,
        }
    }
}

impl Scorer for MLScorer {
    fn score(&self, hero: &Hero, state: &DraftState, team: TeamSide) -> f32 {
        // Get global ML engine
        let ml_engine = crate::ml::get_ml_engine();
        let engine_guard = ml_engine.read();

        if !engine_guard.is_loaded() {
            return 0.5; // Neutral if model not loaded
        }

        let is_radiant = matches!(team, TeamSide::Radiant);

        // Simulate the candidate pick so the model sees a complete draft
        let mut simulated_state = state.clone();
        let pick = DraftPick {
            hero_id: hero.id.clone(),
            player_id: PlayerId(0),
            order: simulated_state.pick_number + 1,
            team,
        };
        simulated_state.available_heroes.retain(|h| h != &hero.id);
        if is_radiant {
            simulated_state.radiant_picks.push(pick);
        } else {
            simulated_state.dire_picks.push(pick);
        }

        // Build the full feature vector and run inference
        let feature_schema = engine_guard.feature_schema();
        let features = build_feature_map(
            &simulated_state,
            &self.hero_db,
            &self.hero_semantics,
            &self.meta_data,
            &self.matchup_data,
            feature_schema.as_deref(),
        );

        match engine_guard.predict(&features) {
            Ok(prediction) => {
                // Model outputs Radiant win probability; convert to the picking team's value
                if is_radiant {
                    prediction
                } else {
                    1.0 - prediction
                }
            }
            Err(_) => 0.5,
        }
    }

    fn explain(&self, _hero: &Hero, _state: &DraftState, _team: TeamSide) -> Vec<String> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{AttackType, PrimaryAttribute};

    fn hero(id: i32, roles: &[&str]) -> Hero {
        Hero {
            id: HeroId(id),
            name: format!("hero_{id}"),
            localized_name: format!("Hero {id}"),
            primary_attr: PrimaryAttribute::Str,
            attack_type: AttackType::Melee,
            roles: roles.iter().map(|role| role.to_string()).collect(),
            legs: 2,
            img: String::new(),
            icon: String::new(),
            base_health: 0,
            base_mana: 0,
            base_armor: 0.0,
            base_attack_min: 0,
            base_attack_max: 0,
            base_str: 0.0,
            base_agi: 0.0,
            base_int: 0.0,
            str_gain: 0.0,
            agi_gain: 0.0,
            int_gain: 0.0,
            attack_range: 0,
            projectile_speed: 0,
            attack_rate: 0.0,
            move_speed: 0,
            turn_rate: 0.0,
            cm_enabled: true,
        }
    }

    fn pick(hero_id: i32, team: TeamSide) -> DraftPick {
        DraftPick {
            hero_id: HeroId(hero_id),
            player_id: PlayerId(0),
            order: 1,
            team,
        }
    }

    #[test]
    fn test_composition_normalizes_roles_on_both_sides() {
        for (ally, candidate) in [
            ("Carry", "carry"),
            ("support", "SUPPORT"),
            ("Pusher", "push"),
            ("disabler", "Disable"),
        ] {
            let roles = [(HeroId(1), vec![ally.to_string()])].into_iter().collect();
            let scorer = CompositionScorer::new().with_hero_roles(roles);
            let mut state = DraftState::default();
            state.radiant_picks.push(pick(1, TeamSide::Radiant));
            let score = scorer.score(&hero(2, &[candidate]), &state, TeamSide::Radiant);
            assert!((score - 2.0 / 3.0).abs() < 1e-5, "{ally} vs {candidate}");
        }
        let empty = CompositionScorer::new().score(
            &hero(2, &["  "]),
            &DraftState::default(),
            TeamSide::Radiant,
        );
        assert_eq!(empty, 0.5);
    }

    #[test]
    fn test_composition_scorer_uses_capitalized_hero_roles() {
        let hero_roles = [(HeroId(1), vec!["Carry".to_string()])]
            .into_iter()
            .collect();
        let scorer = CompositionScorer::new().with_hero_roles(hero_roles);

        let mut state = DraftState::default();
        state.radiant_picks.push(pick(1, TeamSide::Radiant));

        let candidate = hero(2, &["Carry"]);
        let score = scorer.score(&candidate, &state, TeamSide::Radiant);
        assert!(
            (score - 2.0 / 3.0).abs() < 1e-5,
            "expected carry weight to apply and ally count to be normalized, got {score}"
        );
        // A missing push role and one allied carry exercise both weights.
        let mixed = hero(3, &["Carry", "Pusher"]);
        let weighted = scorer.score(&mixed, &state, TeamSide::Radiant);
        let expected = (0.9 * (2.0 / 3.0) + 0.5) / (0.9 + 0.5);
        assert!((weighted - expected).abs() < 1e-5);
    }

    #[test]
    fn test_matchup_scorer_uses_loaded_data() {
        let data: HashMap<HeroId, Vec<HeroMatchup>> = [(
            HeroId(1),
            vec![crate::models::HeroMatchup {
                hero_id: HeroId(1),
                vs_hero_id: HeroId(2),
                advantage: 0.2,
                winrate: 0.6,
                games: 100,
            }],
        )]
        .into_iter()
        .collect();
        let hero_names = [(HeroId(2), "Axe".to_string())].into_iter().collect();
        let scorer = MatchupScorer::with_data(data.clone()).with_hero_names(hero_names);

        let mut state = DraftState::default();
        state.dire_picks.push(pick(2, TeamSide::Dire));

        let score = scorer.score(&hero(1, &[]), &state, TeamSide::Radiant);
        assert!((score - 0.6).abs() < 1e-5, "got {score}");
        assert_eq!(scorer.score(&hero(99, &[]), &state, TeamSide::Radiant), 0.5);
        assert_eq!(
            MatchupScorer::new().score(&hero(1, &[]), &state, TeamSide::Radiant),
            0.5
        );
        assert_eq!(
            scorer.explain(&hero(1, &[]), &state, TeamSide::Radiant),
            vec!["Strong vs Axe (60% winrate)".to_string()]
        );
        assert_eq!(
            MatchupScorer::with_data(data).explain(&hero(1, &[]), &state, TeamSide::Radiant),
            vec!["Strong vs 2 (60% winrate)".to_string()]
        );

        let updated = [(
            HeroId(1),
            vec![crate::models::HeroMatchup {
                hero_id: HeroId(1),
                vs_hero_id: HeroId(2),
                advantage: -0.2,
                winrate: 0.4,
                games: 100,
            }],
        )]
        .into_iter()
        .collect();
        let updated_score =
            MatchupScorer::with_data(updated).score(&hero(1, &[]), &state, TeamSide::Radiant);
        assert!((updated_score - 0.4).abs() < 1e-5, "got {updated_score}");
        assert!((updated_score - score).abs() > 1e-5);
    }

    #[test]
    fn test_synergy_scorer_uses_loaded_data() {
        let data: HashMap<HeroId, Vec<crate::models::HeroSynergy>> = [(
            HeroId(1),
            vec![crate::models::HeroSynergy {
                hero_id: HeroId(1),
                with_hero_id: HeroId(2),
                synergy: 0.2,
                winrate: 0.6,
                games: 100,
            }],
        )]
        .into_iter()
        .collect();
        let hero_names = [(HeroId(2), "Crystal Maiden".to_string())]
            .into_iter()
            .collect();
        let scorer = SynergyScorer::with_data(data.clone()).with_hero_names(hero_names);

        let mut state = DraftState::default();
        state.radiant_picks.push(pick(2, TeamSide::Radiant));

        let score = scorer.score(&hero(1, &[]), &state, TeamSide::Radiant);
        assert!((score - 0.6).abs() < 1e-5, "got {score}");
        assert_eq!(scorer.score(&hero(99, &[]), &state, TeamSide::Radiant), 0.5);
        assert_eq!(
            SynergyScorer::new().score(&hero(1, &[]), &state, TeamSide::Radiant),
            0.5
        );
        assert_eq!(
            scorer.explain(&hero(1, &[]), &state, TeamSide::Radiant),
            vec!["Synergizes with Crystal Maiden (60% winrate)".to_string()]
        );
        assert_eq!(
            SynergyScorer::with_data(data).explain(&hero(1, &[]), &state, TeamSide::Radiant),
            vec!["Synergizes with 2 (60% winrate)".to_string()]
        );
    }
}
