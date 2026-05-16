import { AlertTriangle, CalendarDays, CheckCircle2, RefreshCw, XCircle } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { getFixturePredictions } from "../api/client";
import type { ExternalFixture, FixturePredictionItem, FixturePredictionListResponse, TeamSearchResult } from "../types/api";

type Props = {
  onFixtureSelect: (home: TeamSearchResult, away: TeamSearchResult) => void;
};

const OUTCOME_CLASS = {
  H: "home",
  D: "draw",
  A: "away",
} as const;

function formatCardDate(value: string) {
  const date = new Date(value);
  const time = new Intl.DateTimeFormat("tr-TR", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
  return time;
}

function dateKey(value: string | Date) {
  const date = value instanceof Date ? value : new Date(value);
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function addDays(date: Date, days: number) {
  const next = new Date(date);
  next.setDate(next.getDate() + days);
  return next;
}

function formatDayLabel(key: string) {
  const today = dateKey(new Date());
  const tomorrow = dateKey(addDays(new Date(), 1));
  if (key === today) return "Today";
  if (key === tomorrow) return "Tomorrow";

  return new Intl.DateTimeFormat("tr-TR", {
    weekday: "short",
    day: "2-digit",
    month: "short",
  }).format(new Date(`${key}T12:00:00`));
}

function formatDayMeta(key: string) {
  return new Intl.DateTimeFormat("tr-TR", {
    day: "2-digit",
    month: "short",
  }).format(new Date(`${key}T12:00:00`));
}

function competitionCode(name: string) {
  const normalized = name.toLowerCase();
  if (normalized.includes("premier league")) return "EPL";
  if (normalized.includes("primera") || normalized.includes("laliga")) return "LL";
  if (normalized.includes("ligue 1")) return "L1";
  if (normalized.includes("bundesliga")) return "BL";
  if (normalized.includes("serie a")) return "SA";
  if (normalized.includes("major league")) return "MLS";
  return name
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0])
    .join("")
    .slice(0, 4)
    .toUpperCase();
}

function localTeam(team: ExternalFixture["home"]): TeamSearchResult | null {
  if (!team.local_team_id || !team.local_team_name) return null;
  return { id: team.local_team_id, name: team.local_team_name };
}

function teamName(team: ExternalFixture["home"]) {
  return team.local_team_name ?? team.source_name;
}

function percent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function power(value?: number | null) {
  return value == null ? "--" : value.toFixed(1);
}

function outcomeText(result?: string) {
  if (result === "H") return "HOME";
  if (result === "A") return "AWAY";
  if (result === "D") return "DRAW";
  return "NO MATCH";
}

function actualScoreText(fixture: ExternalFixture) {
  if (fixture.home_score == null || fixture.away_score == null) return null;
  return `${fixture.home_score}-${fixture.away_score}`;
}

function verdictText(item: FixturePredictionItem) {
  if (item.prediction_correct === true) return "Dogru";
  if (item.prediction_correct === false) return "Yanlis";
  return null;
}

function injuryTag(prediction?: FixturePredictionItem["prediction"]) {
  if (!prediction) return null;

  const homePenalty = prediction.home_injury_penalty;
  const awayPenalty = prediction.away_injury_penalty;
  const homeMissing = prediction.home_missing_players_count;
  const awayMissing = prediction.away_missing_players_count;
  const important = Math.max(homePenalty, awayPenalty) >= 0.08 || Math.max(homeMissing, awayMissing) >= 2;

  if (!important) return null;

  const totalMissing = homeMissing + awayMissing;
  const homeImpact = homePenalty + homeMissing * 0.015;
  const awayImpact = awayPenalty + awayMissing * 0.015;
  const side = Math.abs(homeImpact - awayImpact) < 0.02 ? "Eksikler" : homeImpact > awayImpact ? "Ev eksik" : "Dep eksik";

  return {
    label: totalMissing > 0 ? `${totalMissing} eksik` : side,
    title: `${side}: ev -${Math.round(homePenalty * 100)}% / dep -${Math.round(awayPenalty * 100)}%, eksik ${homeMissing}-${awayMissing}`,
  };
}

function TeamLogo({ team }: { team: ExternalFixture["home"] }) {
  if (!team.crest_url) {
    return <span className="fixture-prediction-card__fallback-logo">{teamName(team).slice(0, 1).toUpperCase()}</span>;
  }

  return (
    <img
      src={team.crest_url}
      alt=""
      className="fixture-prediction-card__logo"
      loading="lazy"
      onError={(event) => {
        event.currentTarget.style.display = "none";
      }}
    />
  );
}

function FixturePredictionCard({
  item,
  selected,
  onSelect,
}: {
  item: FixturePredictionItem;
  selected: boolean;
  onSelect: () => void;
}) {
  const { fixture, prediction } = item;
  const outcome = prediction?.predicted_result as keyof typeof OUTCOME_CLASS | undefined;
  const canSelect = Boolean(prediction);
  const homeWin = prediction?.home_win_probability ?? 0;
  const draw = prediction?.draw_probability ?? 0;
  const awayWin = prediction?.away_win_probability ?? 0;
  const injury = injuryTag(prediction);
  const verdict = verdictText(item);
  const scoreText = actualScoreText(fixture);

  return (
    <button
      type="button"
      className={`fixture-prediction-card ${selected ? "is-selected" : ""} ${outcome ? `fixture-prediction-card--${OUTCOME_CLASS[outcome]}` : "fixture-prediction-card--unmatched"}`}
      onClick={onSelect}
      disabled={!canSelect}
      aria-label={`${teamName(fixture.home)} - ${teamName(fixture.away)} tahmini`}
    >
      <div className="fixture-prediction-card__topline">
        <div className="fixture-prediction-card__badges">
          <span className="fixture-prediction-card__league">{competitionCode(fixture.competition)}</span>
          {injury && (
            <span className="fixture-prediction-card__injury-tag" title={injury.title}>
              <AlertTriangle size={12} aria-hidden="true" />
              {injury.label}
            </span>
          )}
          {verdict && (
            <span
              className={`fixture-prediction-card__verdict fixture-prediction-card__verdict--${item.prediction_correct ? "correct" : "wrong"}`}
              title={scoreText ? `Mac sonucu ${scoreText}` : undefined}
            >
              {item.prediction_correct ? <CheckCircle2 size={13} aria-hidden="true" /> : <XCircle size={13} aria-hidden="true" />}
              {verdict}
            </span>
          )}
        </div>
        <span className="fixture-prediction-card__time">{scoreText ?? formatCardDate(fixture.utc_date)}</span>
      </div>

      <div className="fixture-prediction-card__matchup">
        <div className="fixture-prediction-card__team fixture-prediction-card__team--home">
          <TeamLogo team={fixture.home} />
          <strong>{teamName(fixture.home)}</strong>
          <span>{power(prediction?.home_clubelo_power_score)} PR</span>
        </div>
        <div className="fixture-prediction-card__versus">vs</div>
        <div className="fixture-prediction-card__team fixture-prediction-card__team--away">
          <TeamLogo team={fixture.away} />
          <strong>{teamName(fixture.away)}</strong>
          <span>{power(prediction?.away_clubelo_power_score)} PR</span>
        </div>
      </div>

      <div className="fixture-prediction-card__summary">
        <span className="fixture-prediction-card__pick">{outcomeText(prediction?.predicted_result)}</span>
        <div className="fixture-prediction-card__odds">
          <span>H {prediction ? percent(homeWin) : "--"}</span>
          <span>D {prediction ? percent(draw) : "--"}</span>
          <span>A {prediction ? percent(awayWin) : "--"}</span>
        </div>
      </div>

      <div className="fixture-prediction-card__probability" aria-hidden="true">
        <span style={{ width: prediction ? `${Math.max(homeWin * 100, 4)}%` : "33.33%" }} />
        <span style={{ width: prediction ? `${Math.max(draw * 100, 4)}%` : "33.33%" }} />
        <span style={{ width: prediction ? `${Math.max(awayWin * 100, 4)}%` : "33.33%" }} />
      </div>
    </button>
  );
}

function FixturePredictionDetail({ item }: { item: FixturePredictionItem }) {
  const { fixture, prediction } = item;
  if (!prediction) return null;

  const topScore = prediction.top_scores[0];
  const homeXg = prediction.expected_home_goals;
  const awayXg = prediction.expected_away_goals;
  const totalXg = homeXg != null && awayXg != null ? homeXg + awayXg : null;

  return (
    <div className="fixture-detail-panel">
        <div className="fixture-detail-panel__header">
        <div>
          <span className="section-kicker">{competitionCode(fixture.competition)} detay</span>
          <h3>
            {teamName(fixture.home)} vs {teamName(fixture.away)}
          </h3>
        </div>
        <span className="fixture-detail-panel__time">{actualScoreText(fixture) ?? formatCardDate(fixture.utc_date)}</span>
      </div>

      <div className="fixture-detail-panel__grid">
        <div className="fixture-detail-panel__primary">
          <span>Skor tahmini</span>
          <strong>{topScore ? `${topScore.home_goals}-${topScore.away_goals}` : "--"}</strong>
          <small>{topScore ? `${percent(topScore.probability)} olasilik` : "Skor modeli yok"}</small>
        </div>

        <div className="fixture-detail-panel__metric">
          <span>{teamName(fixture.home)} xG</span>
          <strong>{homeXg != null ? homeXg.toFixed(2) : "--"}</strong>
        </div>
        <div className="fixture-detail-panel__metric">
          <span>{teamName(fixture.away)} xG</span>
          <strong>{awayXg != null ? awayXg.toFixed(2) : "--"}</strong>
        </div>
        <div className="fixture-detail-panel__metric">
          <span>Toplam xG</span>
          <strong>{totalXg != null ? totalXg.toFixed(2) : "--"}</strong>
        </div>
      </div>

      {prediction.top_scores.length > 0 && (
        <div className="fixture-detail-panel__scores" aria-label="En olasi skorlar">
          {prediction.top_scores.slice(0, 5).map((score) => (
            <span key={`${score.home_goals}-${score.away_goals}-${score.probability}`}>
              <strong>
                {score.home_goals}-{score.away_goals}
              </strong>
              {percent(score.probability)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export function FixturePredictionBoard({ onFixtureSelect }: Props) {
  const [data, setData] = useState<FixturePredictionListResponse | null>(null);
  const [selectedDay, setSelectedDay] = useState("");
  const [selectedFixtureId, setSelectedFixtureId] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const dayGroups = useMemo(() => {
    const groups = new Map<string, FixturePredictionItem[]>();
    for (const item of data?.predictions ?? []) {
      const key = dateKey(item.fixture.utc_date);
      groups.set(key, [...(groups.get(key) ?? []), item]);
    }
    return [...groups.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, items]) => ({ key, items }));
  }, [data]);

  const visibleItems = dayGroups.find((group) => group.key === selectedDay)?.items ?? dayGroups[0]?.items ?? [];

  async function loadPredictions() {
    setLoading(true);
    setError("");
    try {
      const result = await getFixturePredictions(7);
      setData(result);
      const availableDays = [...new Set(result.predictions.map((item) => dateKey(item.fixture.utc_date)))].sort();
      setSelectedDay((current) => (current && availableDays.includes(current) ? current : availableDays[0] ?? ""));
      setSelectedFixtureId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Tahminler alinamadi");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadPredictions();
  }, []);

  function selectFixture(item: FixturePredictionItem) {
    if (item.prediction) {
      setSelectedFixtureId(item.fixture.source_id);
    }
    const home = localTeam(item.fixture.home);
    const away = localTeam(item.fixture.away);
    if (home && away) {
      onFixtureSelect(home, away);
    }
  }

  return (
    <section className="fixture-predictions-panel">
      <div className="fixture-predictions-panel__header">
        <div>
          <span className="section-kicker">Tum API maclari</span>
          <h2>Mac tahminleri</h2>
        </div>
        <button className="secondary-button" type="button" onClick={loadPredictions} disabled={loading}>
          {loading ? <RefreshCw className="spin" size={16} aria-hidden="true" /> : <CalendarDays size={16} aria-hidden="true" />}
          Yenile
        </button>
      </div>

      {error && <p className="error">{error}</p>}
      {data?.message && <p className="muted">{data.message}</p>}
      {data && data.skipped_fixtures > 0 && (
        <p className="muted">{data.skipped_fixtures} mac icin yerel takim eslesmesi bulunamadi; kartlar yine listeleniyor.</p>
      )}

      {dayGroups.length ? (
        <div className="fixture-day-tabs" aria-label="Mac gunleri">
          {dayGroups.map((group) => (
            <button
              key={group.key}
              type="button"
              className={group.key === selectedDay ? "fixture-day-tabs__button is-active" : "fixture-day-tabs__button"}
              onClick={() => {
                setSelectedDay(group.key);
                setSelectedFixtureId(null);
              }}
            >
              <span>{formatDayLabel(group.key)}</span>
              <strong>{group.items.length}</strong>
              <small>{formatDayMeta(group.key)}</small>
            </button>
          ))}
        </div>
      ) : null}

      {visibleItems.length ? (
        <div className="fixture-prediction-grid">
          {visibleItems.map((item) => {
            const isSelected = item.fixture.source_id === selectedFixtureId && Boolean(item.prediction);

            return (
              <div className="fixture-prediction-stack" key={item.fixture.source_id}>
                <FixturePredictionCard item={item} selected={isSelected} onSelect={() => selectFixture(item)} />
                {isSelected && <FixturePredictionDetail item={item} />}
              </div>
            );
          })}
        </div>
      ) : (
        !loading && !error && <p className="muted">Tahminlenebilir mac bulunamadi.</p>
      )}
    </section>
  );
}
