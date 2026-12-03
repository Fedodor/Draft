use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct HeroId(pub i32);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct PlayerId(pub i64);

impl From<i64> for PlayerId {
    fn from(id: i64) -> Self {
        PlayerId(id)
    }
}

impl From<i32> for PlayerId {
    fn from(id: i32) -> Self {
        PlayerId(id as i64)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct MatchId(pub i64);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hero {
    pub id: HeroId,
    pub name: String,
    pub localized_name: String,
    pub primary_attr: PrimaryAttribute,
    pub attack_type: AttackType,
    pub roles: Vec<String>,
    pub legs: i32,
    pub img: String,
    pub icon: String,
    pub base_health: i32,
    pub base_mana: i32,
    pub base_armor: f32,
    pub base_attack_min: i32,
    pub base_attack_max: i32,
    pub base_str: f32,
    pub base_agi: f32,
    pub base_int: f32,
    pub str_gain: f32,
    pub agi_gain: f32,
    pub int_gain: f32,
    pub attack_range: i32,
    pub projectile_speed: i32,
    pub attack_rate: f32,
    pub move_speed: i32,
    pub turn_rate: f32,
    pub cm_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum PrimaryAttribute {
    Str,
    Agi,
    Int,
    All,
}

impl PrimaryAttribute {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Str => "str",
            Self::Agi => "agi",
            Self::Int => "int",
            Self::All => "all",
        }
    }

    /// Parse the database representation. Unknown legacy values fall back to
    /// Strength, matching the previous behavior, while `all` is preserved.
    pub fn from_db(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "agi" => Self::Agi,
            "int" => Self::Int,
            "all" => Self::All,
            _ => Self::Str,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum AttackType {
    Melee,
    Ranged,
}

/// Semantic hero attributes for ML and scoring
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroSemantics {
    pub hero_id: HeroId,
    pub initiation: f32,
    pub stun: f32,
    pub save: f32,
    pub push: f32,
    pub scaling: f32,
    pub mobility: f32,
    pub durability: f32,
    pub teamfight: f32,
    pub splitpush: f32,
    pub vision: f32,
    pub magic_damage: f32,
    pub physical_damage: f32,
    pub pure_damage: f32,
    pub disable_count: f32,
    pub lane_strength: LaneStrength,
    pub tempo_profile: TempoProfile,
    pub roles_probability: HashMap<String, f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaneStrength {
    pub early: f32,
    pub mid: f32,
    pub late: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum TempoProfile {
    Early,
    Mid,
    Late,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroMatchup {
    pub hero_id: HeroId,
    pub vs_hero_id: HeroId,
    pub advantage: f32,
    pub winrate: f32,
    pub games: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeroSynergy {
    pub hero_id: HeroId,
    pub with_hero_id: HeroId,
    pub synergy: f32,
    pub winrate: f32,
    pub games: i32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum TeamSide {
    Radiant,
    Dire,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DraftPick {
    pub hero_id: HeroId,
    pub player_id: PlayerId,
    pub order: i32,
    pub team: TeamSide,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DraftBan {
    pub hero_id: HeroId,
    pub order: i32,
    pub team: TeamSide,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftState {
    pub radiant_picks: Vec<DraftPick>,
    pub dire_picks: Vec<DraftPick>,
    pub bans: Vec<DraftBan>,
    pub current_pick: Option<TeamSide>,
    pub pick_number: i32,
    pub is_picking_phase: bool,
    /// Whether GSI sent a `draft` component for this draft. False in All Pick,
    /// where Valve exposes no draft data, and for hand-recorded drafts; the UI
    /// uses it to skip ban suggestions that cannot describe a live ban turn.
    pub has_live_draft: bool,
    pub available_heroes: Vec<HeroId>,
    pub patch_version: String,
    pub timestamp: i64,
}

impl Default for DraftState {
    fn default() -> Self {
        Self {
            radiant_picks: Vec::new(),
            dire_picks: Vec::new(),
            bans: Vec::new(),
            current_pick: None,
            pick_number: 0,
            is_picking_phase: false,
            has_live_draft: false,
            available_heroes: Vec::new(),
            patch_version: "7.41".to_string(),
            timestamp: chrono::Utc::now().timestamp(),
        }
    }
}

/// Per-component scores behind a recommendation. All values are in [0, 1]
/// with 0.5 neutral. `popularity` is the seeded per-patch pick-rate percentile
/// within the current pool; it carries the majority of the ordering and the
/// contextual components refine it, so `total` is the popularity-first blend
/// rather than a plain weighted sum of the five heuristics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScoreBreakdown {
    pub popularity: f32,
    pub matchup: f32,
    pub synergy: f32,
    pub composition: f32,
    pub meta: f32,
    pub comfort: f32,
    pub ml: f32,
    pub total: f32,
}
