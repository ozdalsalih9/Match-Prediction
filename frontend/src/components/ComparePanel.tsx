import type { CompareResponse } from "../types/api";
import { TeamCard } from "./TeamCard";

type Props = {
  compare: CompareResponse;
};

export function ComparePanel({ compare }: Props) {
  return (
    <section className="compare-grid">
      <TeamCard label="Ev sahibi" team={compare.home} />
      <section className="panel h2h-panel">
        <h2>Head-to-head</h2>
        <dl className="metrics">
          <div>
            <dt>Maç</dt>
            <dd>{compare.h2h.matches}</dd>
          </div>
          <div>
            <dt>Ev sahibi</dt>
            <dd>{(compare.h2h.home_win_rate * 100).toFixed(0)}%</dd>
          </div>
          <div>
            <dt>Beraberlik</dt>
            <dd>{(compare.h2h.draw_rate * 100).toFixed(0)}%</dd>
          </div>
          <div>
            <dt>Deplasman</dt>
            <dd>{(compare.h2h.away_win_rate * 100).toFixed(0)}%</dd>
          </div>
          <div>
            <dt>Pozisyon farkı</dt>
            <dd>{compare.league_position_diff}</dd>
          </div>
        </dl>
      </section>
      <TeamCard label="Deplasman" team={compare.away} />
    </section>
  );
}
