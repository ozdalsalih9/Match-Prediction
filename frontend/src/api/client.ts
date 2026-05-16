import type {
  CompareResponse,
  FixtureListResponse,
  FixturePredictionListResponse,
  PredictionResponse,
  TeamSearchResult,
} from "../types/api";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `API error: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export function searchTeams(query: string, league?: string): Promise<TeamSearchResult[]> {
  const params = new URLSearchParams({ q: query });
  if (league) {
    params.set("league", league);
  }
  return request<TeamSearchResult[]>(`/teams/search?${params.toString()}`);
}

export function compareTeams(homeId: number, awayId: number): Promise<CompareResponse> {
  return request<CompareResponse>(`/compare?home=${homeId}&away=${awayId}`);
}

export function predictMatch(homeTeamId: number, awayTeamId: number): Promise<PredictionResponse> {
  return request<PredictionResponse>("/predict", {
    method: "POST",
    body: JSON.stringify({ home_team_id: homeTeamId, away_team_id: awayTeamId }),
  });
}

export function getUpcomingFixtures(days = 7): Promise<FixtureListResponse> {
  const params = new URLSearchParams({ days: String(days) });
  return request<FixtureListResponse>(`/fixtures/upcoming?${params.toString()}`);
}

export function getFixturePredictions(days = 7, lookbackDays = 3): Promise<FixturePredictionListResponse> {
  const params = new URLSearchParams({ days: String(days), lookback_days: String(lookbackDays) });
  return request<FixturePredictionListResponse>(`/fixtures/predictions?${params.toString()}`);
}
