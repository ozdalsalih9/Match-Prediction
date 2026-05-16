import { Search } from "lucide-react";
import { useEffect, useState } from "react";
import { searchTeams } from "../api/client";
import type { TeamSearchResult } from "../types/api";

type Props = {
  label: string;
  selected: TeamSearchResult | null;
  onSelect: (team: TeamSearchResult) => void;
  league?: string;
};

export function TeamSearch({ label, selected, onSelect, league }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<TeamSearchResult[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    if (query.trim().length < 2) {
      setResults([]);
      return;
    }
    const timer = window.setTimeout(() => {
      searchTeams(query, league)
        .then((teams) => {
          setResults(teams);
          setError("");
        })
        .catch((err: Error) => setError(err.message));
    }, 250);
    return () => window.clearTimeout(timer);
  }, [query, league]);

  return (
    <div className="team-search">
      <label>{label}</label>
      <div className="search-box">
        <Search size={18} aria-hidden="true" />
        <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Takım ara" />
      </div>
      {selected && <div className="selected-team">{selected.name}</div>}
      {error && <div className="error">{error}</div>}
      {results.length > 0 && (
        <div className="search-results">
          {results.map((team) => (
            <button key={team.id} type="button" onClick={() => onSelect(team)}>
              {team.name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
