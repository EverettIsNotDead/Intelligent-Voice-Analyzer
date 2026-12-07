"""Model loading and prediction interfaces."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


@dataclass(frozen=True)
class ModelCheck:
    loaded: bool
    message: str


class Analyzer:
    """Predict gender and speaker with optional trained models."""

    def __init__(self, gender_model_path: str | Path | None = None,
                 speaker_model_path: str | Path | None = None):
        self.gender_model = self._load(gender_model_path)
        self.speaker_model = self._load(speaker_model_path)

    @staticmethod
    def _load(path: str | Path | None):
        if path is None:
            return None
        path = Path(path)
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:  # noqa: BLE001 - model dosyaları bozuk veya uyumsuz olabilir
            return None

    @staticmethod
    def _predict(model, features: np.ndarray, fallback_label: str) -> Prediction:
        if model is None:
            return Prediction(fallback_label, 0.0)

        x = features.reshape(1, -1)
        label = str(model.predict(x)[0])
        confidence = 0.0
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(x)[0]
            confidence = float(np.max(probabilities))
        return Prediction(label, confidence)

    def predict(self, features: np.ndarray) -> tuple[Prediction, Prediction]:
        gender = self._predict(self.gender_model, features, "Model yüklenmedi")
        speaker = self._predict(self.speaker_model, features, "Model yüklenmedi")
        return gender, speaker

    def check_models(self) -> tuple[ModelCheck, ModelCheck]:
        """Validate model files and run one lightweight prediction smoke test."""
        return (
            self._check_model(self.gender_model, "Cinsiyet"),
            self._check_model(self.speaker_model, "Konuşmacı"),
        )

    @staticmethod
    def _check_model(model, name: str) -> ModelCheck:
        if model is None:
            return ModelCheck(False, f"{name} modeli bulunamadı veya yüklenemedi")

        if not hasattr(model, "predict"):
            return ModelCheck(False, f"{name} modeli geçerli değil: predict metodu yok")

        try:
            test_features = np.zeros((1, 80), dtype=np.float32)
            prediction = model.predict(test_features)
            if prediction is None or len(prediction) == 0:
                return ModelCheck(False, f"{name} modeli geçerli tahmin üretemedi")
            return ModelCheck(True, f"{name} modeli yüklendi ve çalışma testi geçti")
        except (AttributeError, TypeError, ValueError) as exc:
            return ModelCheck(False, f"{name} modeli çalışma testinde hata verdi: {exc}")
