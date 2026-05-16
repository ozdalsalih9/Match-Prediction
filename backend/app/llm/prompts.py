"""Prompt construction for local explanation generation."""

from __future__ import annotations

import json
from typing import Any


def build_explanation_prompt(payload: dict[str, Any]) -> str:
    return (
        "Sen bir futbol veri analizi aciklama yardimcisisin. "
        "Kendi guncel bilgini kullanma, mac sonucu tahmini uretme ve kesin ifadeler kurma. "
        "Sadece asagidaki structured JSON verisini kullanarak kisa, temkinli ve egitim amacli "
        "Turkce bir aciklama yaz. Bahis, kupon veya para yonlendirmesi yapma.\n\n"
        f"JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )

