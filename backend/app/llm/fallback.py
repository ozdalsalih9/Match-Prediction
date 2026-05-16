"""Deterministic explanation fallback when no local LLM is available."""

from __future__ import annotations


def template_explanation(home_name: str, away_name: str, probabilities: dict[str, float], model_available: bool) -> str:
    source = "egitilmis ML modeli" if model_available else "model dosyasi bulunmadigi icin fallback hesaplama"
    return (
        f"{home_name} - {away_name} karsilastirmasi {source} ile analiz edildi. "
        f"Olasiliklar ev sahibi %{probabilities['H'] * 100:.1f}, beraberlik %{probabilities['D'] * 100:.1f}, "
        f"deplasman %{probabilities['A'] * 100:.1f} olarak hesaplandi. "
        "Bu yorum kesin sonuc belirtmez; sadece gecmis veriden turetilmis sinyalleri aciklar."
    )

