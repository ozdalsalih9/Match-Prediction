import { useState } from "react";
import { Disclaimer } from "./components/Disclaimer";
import { FixturePredictionBoard } from "./components/FixturePredictionBoard";
import { ComparePage } from "./pages/ComparePage";
import { TeamSearchPage } from "./pages/TeamSearchPage";
import type { TeamSearchResult } from "./types/api";

function App() {
  const [home, setHome] = useState<TeamSearchResult | null>(null);
  const [away, setAway] = useState<TeamSearchResult | null>(null);
  const [league, setLeague] = useState("");

  function handleLeagueChange(nextLeague: string) {
    setLeague(nextLeague);
    setHome(null);
    setAway(null);
  }

  function handleFixtureSelect(homeTeam: TeamSearchResult, awayTeam: TeamSearchResult) {
    setLeague("");
    setHome(homeTeam);
    setAway(awayTeam);
  }

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="app-header__brand">
          <span className="app-mark">S1</span>
          <div>
            <span className="eyebrow">Prediction Console</span>
            <h1>Match Intelligence</h1>
          </div>
        </div>
        <div className="app-header__meta" aria-label="Sistem durumu">
          <span>Live fixtures</span>
          <span>ML model</span>
          <span>ClubElo signal</span>
        </div>
      </header>
      <Disclaimer />
      <FixturePredictionBoard onFixtureSelect={handleFixtureSelect} />
      <TeamSearchPage
        home={home}
        away={away}
        league={league}
        onLeagueChange={handleLeagueChange}
        onHomeSelect={setHome}
        onAwaySelect={setAway}
      />
      <ComparePage home={home} away={away} />
    </main>
  );
}

export default App;
