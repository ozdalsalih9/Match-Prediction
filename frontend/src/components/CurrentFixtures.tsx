import { CalendarDays, RefreshCw } from "lucide-react";
import { useState } from "react";
import { getUpcomingFixtures } from "../api/client";
import type { ExternalFixture, FixtureListResponse, TeamSearchResult } from "../types/api";

type Props = {
  onFixtureSelect: (home: TeamSearchResult, away: TeamSearchResult) => void;
};

function formatFixtureDate(value: string) {
  return new Intl.DateTimeFormat("tr-TR", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}

function localTeam(team: ExternalFixture["home"]): TeamSearchResult | null {
  if (!team.local_team_id || !team.local_team_name) return null;
  return { id: team.local_team_id, name: team.local_team_name };
}

export function CurrentFixtures({ onFixtureSelect }: Props) {
  const [data, setData] = useState<FixtureListResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadFixtures() {
    setLoading(true);
    setError("");
    try {
      setData(await getUpcomingFixtures(7));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Güncel maçlar alınamadı");
    } finally {
      setLoading(false);
    }
  }

  function selectFixture(fixture: ExternalFixture) {
    const home = localTeam(fixture.home);
    const away = localTeam(fixture.away);
    if (home && away) {
      onFixtureSelect(home, away);
    }
  }

  return (
    <section className="panel fixtures-panel">
      <div className="panel-title-row">
        <div>
          <span className="section-kicker">Canlı veri bağlantısı</span>
          <h2>Güncel maçlar</h2>
        </div>
        <button className="secondary-button" type="button" onClick={loadFixtures} disabled={loading}>
          {loading ? <RefreshCw className="spin" size={16} aria-hidden="true" /> : <CalendarDays size={16} aria-hidden="true" />}
          Maçları getir
        </button>
      </div>

      {error && <p className="error">{error}</p>}
      {data?.message && <p className="muted">{data.message}</p>}

      {data?.fixtures.length ? (
        <div className="fixture-list">
          {data.fixtures.slice(0, 12).map((fixture) => (
            <button
              key={fixture.source_id}
              className={fixture.can_predict ? "fixture-row" : "fixture-row is-disabled"}
              type="button"
              onClick={() => selectFixture(fixture)}
              disabled={!fixture.can_predict}
            >
              <span className="fixture-time">{formatFixtureDate(fixture.utc_date)}</span>
              <span className="fixture-teams">
                <strong>{fixture.home.local_team_name ?? fixture.home.source_name}</strong>
                <span>vs</span>
                <strong>{fixture.away.local_team_name ?? fixture.away.source_name}</strong>
              </span>
              <span className="fixture-competition">{fixture.competition}</span>
              {!fixture.can_predict && <span className="fixture-note">Yerel takım eşleşmesi yok</span>}
            </button>
          ))}
        </div>
      ) : null}
    </section>
  );
}
