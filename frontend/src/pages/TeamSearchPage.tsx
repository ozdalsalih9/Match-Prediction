import { TeamSearch } from "../components/TeamSearch";
import type { TeamSearchResult } from "../types/api";

type Props = {
  home: TeamSearchResult | null;
  away: TeamSearchResult | null;
  league: string;
  onLeagueChange: (league: string) => void;
  onHomeSelect: (team: TeamSearchResult) => void;
  onAwaySelect: (team: TeamSearchResult) => void;
};

const competitionOptions = [
  { label: "Genel", value: "" },
  { label: "Champions League", value: "UEFA-CL" },
  { label: "World Cup", value: "WORLD-CUP" },
  { label: "Premier League", value: "EN-1" },
  { label: "Süper Lig", value: "TR-1" },
];

export function TeamSearchPage({ home, away, league, onLeagueChange, onHomeSelect, onAwaySelect }: Props) {
  return (
    <section className="panel search-panel">
      <div className="panel-title-row search-title-row">
        <h2>Takım Seçimi</h2>
        <div className="competition-tabs" aria-label="Veri kapsamı">
          {competitionOptions.map((option) => (
            <button
              key={option.value || "all"}
              type="button"
              className={league === option.value ? "competition-tabs__button is-active" : "competition-tabs__button"}
              onClick={() => onLeagueChange(option.value)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>
      <div className="search-grid match-selector">
        <TeamSearch label="Ev sahibi" selected={home} onSelect={onHomeSelect} league={league || undefined} />
        <div className="versus-badge" aria-hidden="true">
          VS
        </div>
        <TeamSearch label="Deplasman" selected={away} onSelect={onAwaySelect} league={league || undefined} />
      </div>
    </section>
  );
}
