use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use draft_core::{
    models::{
        DraftPick, DraftState, Hero, HeroId, HeroMatchup, HeroSynergy, PlayerId, ScoreBreakdown,
        TeamSide,
    },
    scorer::{
        popularity_percentiles, score_candidate, CandidateContext, CompositionScorer,
        MatchupScorer, Scorer, SynergyScorer,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    env,
    error::Error,
    fs::File,
    io::BufReader,
    net::SocketAddr,
    path::Path,
    sync::Arc,
};

const MAX_HEROES: usize = 256;
const SUGGESTION_COUNT: usize = 3;

#[derive(Deserialize)]
struct MetaRow {
    hero_id: HeroId,
    pickrate: f32,
    meta_score: f32,
}

#[derive(Deserialize)]
struct Seed {
    patch_version: String,
    generated_at: String,
    meta: Vec<MetaRow>,
    matchups: Vec<HeroMatchup>,
    synergies: Vec<HeroSynergy>,
}

#[derive(Clone, Serialize)]
struct Coverage {
    patch: String,
    generated_at: String,
    snapshot_hero_count: usize,
    eligible_hero_count: usize,
    missing_context_hero_ids: Vec<HeroId>,
}

struct Snapshot {
    patch: String,
    generated_at: String,
    heroes: HashMap<HeroId, Hero>,
    meta_scores: HashMap<HeroId, f32>,
    pickrates: HashMap<HeroId, f32>,
    matchups: MatchupScorer,
    synergies: SynergyScorer,
    composition: CompositionScorer,
}

#[derive(Deserialize)]
struct SuggestionRequest {
    ally_hero_ids: Vec<HeroId>,
    enemy_hero_ids: Vec<HeroId>,
    #[serde(default)]
    banned_hero_ids: Vec<HeroId>,
    candidate_hero_ids: Vec<HeroId>,
}

#[derive(Serialize)]
struct Candidate {
    hero_id: HeroId,
    scores: ScoreBreakdown,
    reasons: Vec<String>,
}

#[derive(Serialize)]
struct Suggestions {
    coverage: Coverage,
    candidates: Vec<Candidate>,
}

impl Snapshot {
    fn load(dir: &Path) -> Result<Self, Box<dyn Error>> {
        let heroes: Vec<Hero> =
            serde_json::from_reader(BufReader::new(File::open(dir.join("heroes.json"))?))?;
        let seed: Seed =
            serde_json::from_reader(BufReader::new(File::open(dir.join("scoring_seed.json"))?))?;
        if heroes.is_empty()
            || seed.meta.is_empty()
            || seed.patch_version.trim().is_empty()
            || seed.generated_at.trim().is_empty()
        {
            return Err("draft snapshot is missing required data".into());
        }
        let names: HashMap<_, _> = heroes
            .iter()
            .map(|hero| (hero.id.clone(), hero.localized_name.clone()))
            .collect();
        let roles = heroes
            .iter()
            .map(|hero| (hero.id.clone(), hero.roles.clone()))
            .collect();
        let heroes = heroes
            .into_iter()
            .map(|hero| (hero.id.clone(), hero))
            .collect();
        let mut matchups: HashMap<_, Vec<_>> = HashMap::new();
        for row in seed.matchups {
            matchups.entry(row.hero_id.clone()).or_default().push(row);
        }
        let mut synergies: HashMap<_, Vec<_>> = HashMap::new();
        for row in seed.synergies {
            let reverse = HeroSynergy {
                hero_id: row.with_hero_id.clone(),
                with_hero_id: row.hero_id.clone(),
                ..row.clone()
            };
            if row.hero_id != row.with_hero_id {
                synergies
                    .entry(reverse.hero_id.clone())
                    .or_default()
                    .push(reverse);
            }
            synergies.entry(row.hero_id.clone()).or_default().push(row);
        }
        Ok(Self {
            patch: seed.patch_version,
            generated_at: seed.generated_at,
            heroes,
            meta_scores: seed
                .meta
                .iter()
                .map(|row| (row.hero_id.clone(), row.meta_score))
                .collect(),
            pickrates: seed
                .meta
                .into_iter()
                .map(|row| (row.hero_id, row.pickrate))
                .collect(),
            matchups: MatchupScorer::with_data(matchups).with_hero_names(names.clone()),
            synergies: SynergyScorer::with_data(synergies).with_hero_names(names),
            composition: CompositionScorer::new().with_hero_roles(roles),
        })
    }

    fn suggest(&self, request: SuggestionRequest) -> Result<Suggestions, &'static str> {
        if request.ally_hero_ids.len() > 4
            || request.enemy_hero_ids.len() > 5
            || request.banned_hero_ids.len() > MAX_HEROES
            || request.candidate_hero_ids.len() > MAX_HEROES
        {
            return Err("too many hero IDs in the request");
        }
        let occupied: Vec<_> = request
            .ally_hero_ids
            .iter()
            .chain(&request.enemy_hero_ids)
            .chain(&request.banned_hero_ids)
            .cloned()
            .collect();
        let unavailable: HashSet<_> = occupied.iter().cloned().collect();
        let pool: HashSet<_> = request.candidate_hero_ids.iter().cloned().collect();
        if unavailable.len() != occupied.len()
            || pool.len() != request.candidate_hero_ids.len()
            || unavailable.iter().chain(&pool).any(|id| id.0 <= 0)
        {
            return Err("hero IDs must be positive and unique within the draft and candidate pool");
        }
        let state = DraftState {
            radiant_picks: draft_picks(request.ally_hero_ids, TeamSide::Radiant),
            dire_picks: draft_picks(request.enemy_hero_ids, TeamSide::Dire),
            available_heroes: request
                .candidate_hero_ids
                .into_iter()
                .filter(|id| {
                    !unavailable.contains(id)
                        && self.heroes.contains_key(id)
                        && self.pickrates.contains_key(id)
                })
                .collect(),
            patch_version: self.patch.clone(),
            ..DraftState::default()
        };
        let popularity = popularity_percentiles(&state, &self.pickrates);
        let mut scored: Vec<_> = state
            .available_heroes
            .iter()
            .map(|id| {
                let scores = score_candidate(
                    &self.heroes[id],
                    &state,
                    TeamSide::Radiant,
                    (&self.matchups, &self.synergies, &self.composition),
                    CandidateContext {
                        popularity: popularity[id],
                        meta: self.meta_scores[id],
                        comfort: 0.5,
                        ml: 0.5,
                        ml_enabled: false,
                    },
                );
                (id, scores)
            })
            .collect();
        scored.sort_by(|(left_id, left), (right_id, right)| {
            right
                .total
                .total_cmp(&left.total)
                .then(left_id.0.cmp(&right_id.0))
        });
        let candidates = scored
            .into_iter()
            .take(SUGGESTION_COUNT)
            .map(|(id, scores)| {
                let hero = &self.heroes[id];
                let mut reasons = self.matchups.explain(hero, &state, TeamSide::Radiant);
                reasons.extend(self.synergies.explain(hero, &state, TeamSide::Radiant));
                reasons.extend(self.composition.explain(hero, &state, TeamSide::Radiant));
                Candidate {
                    hero_id: id.clone(),
                    scores,
                    reasons,
                }
            })
            .collect();
        let missing_context_hero_ids = state
            .radiant_picks
            .iter()
            .chain(&state.dire_picks)
            .map(|pick| &pick.hero_id)
            .filter(|id| !self.heroes.contains_key(id) || !self.pickrates.contains_key(id))
            .cloned()
            .collect();
        Ok(Suggestions {
            coverage: Coverage {
                patch: self.patch.clone(),
                generated_at: self.generated_at.clone(),
                snapshot_hero_count: self
                    .heroes
                    .keys()
                    .filter(|id| self.pickrates.contains_key(id))
                    .count(),
                eligible_hero_count: state.available_heroes.len(),
                missing_context_hero_ids,
            },
            candidates,
        })
    }
}

fn draft_picks(ids: Vec<HeroId>, team: TeamSide) -> Vec<DraftPick> {
    ids.into_iter()
        .enumerate()
        .map(|(index, hero_id)| DraftPick {
            hero_id,
            player_id: PlayerId(0),
            order: index as i32,
            team,
        })
        .collect()
}

async fn suggest(
    State(snapshot): State<Arc<Snapshot>>,
    Json(request): Json<SuggestionRequest>,
) -> Result<Json<Suggestions>, (StatusCode, &'static str)> {
    snapshot
        .suggest(request)
        .map(Json)
        .map_err(|detail| (StatusCode::UNPROCESSABLE_ENTITY, detail))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dir = env::var("DRAFT_SEED_DIR").unwrap_or_else(|_| "infrastructure/seeders".into());
    let address: SocketAddr = env::var("DRAFT_LISTEN_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8090".into())
        .parse()?;
    let snapshot = Arc::new(Snapshot::load(Path::new(&dir))?);
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::NO_CONTENT }))
        .route("/suggestions", post(suggest))
        .layer(DefaultBodyLimit::max(16 * 1024))
        .with_state(snapshot);
    let listener = tokio::net::TcpListener::bind(address).await?;
    eprintln!("draft-service listening on {}", listener.local_addr()?);
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> Snapshot {
        Snapshot::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../infrastructure/seeders"))
            .unwrap()
    }

    fn request() -> SuggestionRequest {
        SuggestionRequest {
            ally_hero_ids: vec![HeroId(2), HeroId(78)],
            enemy_hero_ids: vec![HeroId(3)],
            banned_hero_ids: vec![HeroId(7)],
            candidate_hero_ids: (1..=12)
                .map(HeroId)
                .chain([HeroId(78), HeroId(999)])
                .collect(),
        }
    }

    #[test]
    fn ranks_seeded_available_heroes_and_reports_coverage() {
        let snapshot = snapshot();
        let first = snapshot.suggest(request()).unwrap();
        let mut reversed = request();
        reversed.candidate_hero_ids.reverse();
        let second = snapshot.suggest(reversed).unwrap();
        assert_eq!(first.coverage.patch, "7.41");
        assert_eq!(first.coverage.missing_context_hero_ids, vec![HeroId(78)]);
        assert_eq!(first.candidates.len(), 3);
        assert!(!first
            .candidates
            .iter()
            .any(|candidate| [2, 3, 7, 78, 999].contains(&candidate.hero_id.0)));
        assert_eq!(
            serde_json::to_value(first).unwrap(),
            serde_json::to_value(second).unwrap()
        );
    }

    #[test]
    fn rejects_a_hero_on_both_teams() {
        let mut request = request();
        request.enemy_hero_ids.push(HeroId(2));
        assert!(snapshot().suggest(request).is_err());
    }
}
