"""User-facing formatting rules for gender and speaker predictions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FormattedResult:
    title: str
    detail: str | None = None


def format_gender_prediction(label: str, confidence: float) -> FormattedResult:
    """Format gender result with an 80-percent confidence threshold."""
    normalized = str(label).strip().lower()
    display_label = {"male": "Erkek", "female": "Kadın"}.get(normalized)

    if confidence < 0.80:
        nearest = display_label or str(label)
        detail = f"En yakın sonuç %{confidence * 100:.1f} - {nearest}" if nearest else None
        return FormattedResult("Belirlenemedi", detail)

    return FormattedResult(display_label or str(label))


def format_speaker_prediction(label: str, confidence: float) -> FormattedResult:
    """Format speaker result with a 65-percent confidence threshold."""
    if confidence < 0.65:
        nearest = str(label).strip() or "Bilinmiyor"
        return FormattedResult(
            "Belirlenemedi",
            f"En yakın sonuç %{confidence * 100:.1f} - {nearest}",
        )

    return FormattedResult(str(label).strip() or "Bilinmiyor")
