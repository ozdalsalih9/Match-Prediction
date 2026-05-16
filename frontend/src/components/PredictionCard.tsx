import type { PredictionResponse } from "../types/api";
import { Disclaimer } from "./Disclaimer";
import { ProbabilityBar } from "./ProbabilityBar";
import { ScorePredictions } from "./ScorePredictions";

type Props = {
  prediction: PredictionResponse;
};

export function PredictionCard({ prediction }: Props) {
  const hasInjurySignal =
    prediction.home_injury_penalty > 0 ||
    prediction.away_injury_penalty > 0 ||
    prediction.home_missing_players_count > 0 ||
    prediction.away_missing_players_count > 0;

  return (
    <section className="prediction-grid">
      <div className="panel">
        <div className="panel-title-row">
          <h2>Maç Sonucu Olasılıkları</h2>
          <span className={prediction.model_available ? "status status--ok" : "status"}>
            {prediction.model_available ? "ML modeli" : "Fallback"}
          </span>
        </div>
        <ProbabilityBar label="Ev sahibi kazanır" value={prediction.home_win_probability} />
        <ProbabilityBar label="Beraberlik" value={prediction.draw_probability} />
        <ProbabilityBar label="Deplasman kazanır" value={prediction.away_win_probability} />
        {prediction.expected_home_goals != null && prediction.expected_away_goals != null && (
          <p className="expected-goals">
            Beklenen gol: {prediction.expected_home_goals.toFixed(2)} - {prediction.expected_away_goals.toFixed(2)}
          </p>
        )}
        {hasInjurySignal && (
          <div className="injury-impact-row">
            <span>Sakatlik etkisi</span>
            <strong>
              -{Math.round(prediction.home_injury_penalty * 100)}% / -{Math.round(prediction.away_injury_penalty * 100)}%
            </strong>
            <small>
              Eksik: {prediction.home_missing_players_count} - {prediction.away_missing_players_count}
            </small>
          </div>
        )}
        <p className="explanation">{prediction.explanation}</p>
        <Disclaimer />
      </div>
      <ScorePredictions scores={prediction.top_scores} />
    </section>
  );
}
