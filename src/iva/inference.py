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


@dataclass(frozen=True)
class ModelLoadResult:
    model: object | None
    status: str
    detail: str


class Analyzer:
    """Predict gender and speaker with optional trained models."""

    def __init__(self, gender_model_path: str | Path | None = None,
                 speaker_model_path: str | Path | None = None):
        self.gender_load = self._load_with_status(gender_model_path)
        self.speaker_load = self._load_with_status(speaker_model_path)
        self.gender_model = self.gender_load.model
        self.speaker_model = self.speaker_load.model

    @staticmethod
    def _load_with_status(path: str | Path | None) -> ModelLoadResult:
        if path is None:
            return ModelLoadResult(None, "missing", "Model yolu belirtilmedi")

        path = Path(path)
        if not path.exists():
            return ModelLoadResult(None, "missing", f"Model dosyası bulunamadı: {path}")

        try:
            model = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - Joblib many different deserialization error types
            return ModelLoadResult(
                None,
                "load_error",
                f"Dosya Joblib olarak yüklenemedi: {type(exc).__name__}: {exc}",
            )

        return ModelLoadResult(model, "loaded", f"Dosya başarıyla yüklendi: {path}")

    @staticmethod
    def _predict(model, features: np.ndarray, fallback_label: str) -> Prediction:
        if model is None:
            return Prediction(fallback_label, 0.0)

        try:
            x = features.reshape(1, -1)
            labels = model.predict(x)
            if labels is None or len(labels) == 0:
                return Prediction("Tahmin boş döndü", 0.0)

            label = str(labels[0])
            confidence = 0.0
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(x)[0]
                confidence = float(np.max(probabilities))
            return Prediction(label, confidence)
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            return Prediction(f"Tahmin hatası: {type(exc).__name__}", 0.0)

    def predict(self, features: np.ndarray) -> tuple[Prediction, Prediction]:
        gender = self._predict(self.gender_model, features, "Model yüklenmedi")
        speaker = self._predict(self.speaker_model, features, "Model yüklenmedi")
        return gender, speaker

    def predict_gender(self, features: np.ndarray) -> Prediction:
        """Return a prediction from the gender model only."""
        return self._predict(self.gender_model, features, "Model yüklenmedi")

    def predict_speaker(self, features: np.ndarray) -> Prediction:
        """Return a prediction from the speaker model only."""
        return self._predict(self.speaker_model, features, "Model yüklenmedi")

    def check_models(self) -> tuple[ModelCheck, ModelCheck]:
        """Validate model files and run a 80-feature prediction smoke test."""
        return (
            self._check_load_result(self.gender_load, "Cinsiyet"),
            self._check_load_result(self.speaker_load, "Konuşmacı"),
        )

    @staticmethod
    def _check_load_result(load_result: ModelLoadResult, name: str) -> ModelCheck:
        if load_result.status == "missing":
            return ModelCheck(False, f"{name} modeli bulunamadı. {load_result.detail}")
        if load_result.status == "load_error":
            return ModelCheck(False, f"{name} modeli yüklenemedi. {load_result.detail}")

        model = load_result.model
        if not hasattr(model, "predict"):
            artifact_type = type(model).__name__
            return ModelCheck(
                False,
                f"{name} dosyası yüklendi ancak tahmin nesnesi değil; "
                f"predict() metodu yok (artifact türü: {artifact_type}).",
            )

        try:
            test_features = np.zeros((1, 80), dtype=np.float32)
            prediction = model.predict(test_features)
        except (AttributeError, TypeError, ValueError) as exc:
            return ModelCheck(
                False,
                f"{name} modeli yüklendi fakat çalışma testinde hata verdi: "
                f"{type(exc).__name__}: {exc}",
            )

        if prediction is None:
            return ModelCheck(False, f"{name} modeli boş tahmin döndürdü.")

        try:
            if len(prediction) == 0:
                return ModelCheck(False, f"{name} modeli boş tahmin listesi döndürdü.")
        except TypeError:
            return ModelCheck(False, f"{name} modeli beklenmeyen bir tahmin biçimi döndürdü.")

        return ModelCheck(True, f"{name} modeli yüklendi ve 80 özellik ile çalışma testi geçti.")
