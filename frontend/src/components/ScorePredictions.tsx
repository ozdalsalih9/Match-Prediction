import type { ScorePrediction } from "../types/api";

type Props = {
  scores: ScorePrediction[];
};

function outcomeLabel(score: ScorePrediction) {
  if (score.home_goals > score.away_goals) return "Ev";
  if (score.away_goals > score.home_goals) return "Dep";
  return "Ber";
}

export function ScorePredictions({ scores }: Props) {
  const topScore = scores[0];
  const maxProbability = Math.max(...scores.map((score) => score.probability), 0.01);

  return (
    <section className="panel score-panel">
      <div className="panel-title-row">
        <h2>En Olası Skorlar</h2>
        <span className="status">Top 5</span>
      </div>
      {topScore && (
        <div className="score-hero">
          <span className="score-hero__label">En güçlü senaryo</span>
          <strong>
            {topScore.home_goals}-{topScore.away_goals}
          </strong>
          <span>{(topScore.probability * 100).toFixed(2)}%</span>
        </div>
      )}
      <div className="score-list" aria-label="En olası skor listesi">
        {scores.map((score, index) => {
          const width = `${Math.max((score.probability / maxProbability) * 100, 8)}%`;
          return (
            <div className="score-row" key={`${score.home_goals}-${score.away_goals}-${score.probability}`}>
              <div className="score-row__main">
                <span className="score-rank">{index + 1}</span>
                <strong>
                  {score.home_goals}-{score.away_goals}
                </strong>
                <span className="score-outcome">{outcomeLabel(score)}</span>
              </div>
              <div className="score-row__meta">
                <span>{(score.probability * 100).toFixed(2)}%</span>
                <div className="score-meter" aria-hidden="true">
                  <div className="score-meter__fill" style={{ width }} />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
