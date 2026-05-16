import { BarChart3 } from "lucide-react";
import { useState } from "react";
import { compareTeams, predictMatch } from "../api/client";
import { ComparePanel } from "../components/ComparePanel";
import { PredictionCard } from "../components/PredictionCard";
import type { CompareResponse, PredictionResponse, TeamSearchResult } from "../types/api";

type Props = {
  home: TeamSearchResult | null;
  away: TeamSearchResult | null;
};

export function ComparePage({ home, away }: Props) {
  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const disabled = !home || !away || home.id === away.id || loading;

  async function runAnalysis() {
    if (!home || !away) return;
    setLoading(true);
    setError("");
    setPrediction(null);
    try {
      const [compareResult, predictionResult] = await Promise.all([
        compareTeams(home.id, away.id),
        predictMatch(home.id, away.id),
      ]);
      setCompare(compareResult);
      setPrediction(predictionResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analiz çalıştırılamadı");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="analysis-section">
      <div className="action-row">
        <button className="primary-button" type="button" onClick={runAnalysis} disabled={disabled}>
          <BarChart3 size={18} aria-hidden="true" />
          Analiz Et
        </button>
        {home?.id === away?.id && <span className="error">İki farklı takım seçin.</span>}
        {error && <span className="error">{error}</span>}
      </div>
      {compare && <ComparePanel compare={compare} />}
      {prediction && <PredictionCard prediction={prediction} />}
    </section>
  );
}
