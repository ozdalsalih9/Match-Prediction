export type TeamSearchResult = {
  id: number;
  name: string;
};

export type TeamFormSummary = {
  team_id: number;
  team_name: string;
  last5_points: number;
  last5_goals_for: number;
  last5_goals_against: number;
  win_rate_last5: number;
  elo: number;
  clubelo_rating?: number | null;
  clubelo_power_score?: number | null;
  rest_days: number | null;
};

export type CompareResponse = {
  home: TeamFormSummary;
  away: TeamFormSummary;
  h2h: {
    home_win_rate: number;
    draw_rate: number;
    away_win_rate: number;
    matches: number;
  };
  league_position_diff: number;
  clubelo_rating_diff?: number | null;
  clubelo_power_diff?: number | null;
};

export type ScorePrediction = {
  home_goals: number;
  away_goals: number;
  probability: number;
};

export type PredictionResponse = {
  home_team_id: number;
  away_team_id: number;
  home_win_probability: number;
  draw_probability: number;
  away_win_probability: number;
  predicted_result: "H" | "D" | "A";
  home_clubelo_rating?: number | null;
  away_clubelo_rating?: number | null;
  clubelo_rating_diff?: number | null;
  home_clubelo_power_score?: number | null;
  away_clubelo_power_score?: number | null;
  clubelo_power_diff?: number | null;
  expected_home_goals?: number | null;
  expected_away_goals?: number | null;
  home_injury_penalty: number;
  away_injury_penalty: number;
  injury_impact_diff: number;
  home_missing_players_count: number;
  away_missing_players_count: number;
  score_model_available?: boolean;
  score_method?: string | null;
  top_scores: ScorePrediction[];
  explanation: string;
  model_available: boolean;
  disclaimer: string;
};

export type FixtureTeamRef = {
  source_name: string;
  crest_url?: string | null;
  local_team_id?: number | null;
  local_team_name?: string | null;
};

export type ExternalFixture = {
  source_id: number;
  utc_date: string;
  competition: string;
  status: string;
  home: FixtureTeamRef;
  away: FixtureTeamRef;
  can_predict: boolean;
  home_score?: number | null;
  away_score?: number | null;
  actual_result?: "H" | "D" | "A" | null;
};

export type FixtureListResponse = {
  provider: string;
  token_configured: boolean;
  message?: string | null;
  fixtures: ExternalFixture[];
};

export type FixturePredictionItem = {
  fixture: ExternalFixture;
  prediction?: PredictionResponse | null;
  actual_result?: "H" | "D" | "A" | null;
  prediction_correct?: boolean | null;
};

export type FixturePredictionListResponse = {
  provider: string;
  token_configured: boolean;
  message?: string | null;
  predictions: FixturePredictionItem[];
  skipped_fixtures: number;
};
