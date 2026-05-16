import type { TeamFormSummary } from "../types/api";

type Props = {
  label: string;
  team: TeamFormSummary;
};

export function TeamCard({ label, team }: Props) {
  return (
    <section className="panel team-card">
      <span className="eyebrow">{label}</span>
      <h2>{team.team_name}</h2>
      <dl className="metrics">
        <div>
          <dt>Son 5 puan</dt>
          <dd>{team.last5_points.toFixed(0)}</dd>
        </div>
        <div>
          <dt>Gol</dt>
          <dd>
            {team.last5_goals_for.toFixed(0)} / {team.last5_goals_against.toFixed(0)}
          </dd>
        </div>
        <div>
          <dt>Galibiyet oranı</dt>
          <dd>{(team.win_rate_last5 * 100).toFixed(0)}%</dd>
        </div>
        <div>
          <dt>ELO</dt>
          <dd>{team.elo.toFixed(0)}</dd>
        </div>
        <div>
          <dt>Dinlenme</dt>
          <dd>{team.rest_days ?? "-"} gün</dd>
        </div>
      </dl>
    </section>
  );
}
