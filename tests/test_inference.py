import numpy as np

from iva.inference import Analyzer, ModelLoadResult


class DummyWorkingModel:
    def predict(self, features):
        assert features.shape == (1, 80)
        return np.array(["female"])


class DummyBrokenModel:
    pass


def test_missing_models_report_failed_check():
    analyzer = Analyzer("models/missing_gender.joblib", "models/missing_speaker.joblib")

    gender_check, speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert not speaker_check.loaded


def test_working_model_passes_smoke_check():
    analyzer = Analyzer()
    analyzer.gender_load = ModelLoadResult(DummyWorkingModel(), "loaded", "Test modeli")

    gender_check, speaker_check = analyzer.check_models()

    assert gender_check.loaded
    assert "çalışma testi geçti" in gender_check.message
    assert not speaker_check.loaded


def test_model_without_predict_is_rejected():
    analyzer = Analyzer()
    analyzer.speaker_load = ModelLoadResult(DummyBrokenModel(), "loaded", "Test nesnesi")

    gender_check, speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert not speaker_check.loaded
