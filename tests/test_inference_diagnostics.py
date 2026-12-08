import numpy as np

from iva.inference import Analyzer, ModelLoadResult


class DummyBrokenModel:
    pass


class DummyErrorModel:
    def predict(self, features):
        raise ValueError("Beklenen 80 özellik bulunamadı")


class DummyEmptyModel:
    def predict(self, features):
        return np.array([])


def test_broken_joblib_file_is_reported_as_load_error(tmp_path):
    broken_model = tmp_path / "broken.joblib"
    broken_model.write_text('{"nbformat": 4}', encoding="utf-8")

    analyzer = Analyzer(broken_model, None)
    gender_check, speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert "yüklenemedi" in gender_check.message
    assert not speaker_check.loaded


def test_dictionary_artifact_is_reported_as_not_predictable():
    analyzer = Analyzer()
    analyzer.gender_load = ModelLoadResult(
        {"model": object(), "classes": ["female", "male"]},
        "loaded",
        "Test sözlüğü",
    )

    gender_check, _speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert "tahmin nesnesi değil" in gender_check.message


def test_model_without_predict_is_reported_separately():
    analyzer = Analyzer()
    analyzer.speaker_load = ModelLoadResult(DummyBrokenModel(), "loaded", "Test nesnesi")

    gender_check, speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert not speaker_check.loaded
    assert "predict() metodu yok" in speaker_check.message


def test_prediction_error_is_reported_separately():
    analyzer = Analyzer()
    analyzer.gender_load = ModelLoadResult(DummyErrorModel(), "loaded", "Test hatalı modeli")

    gender_check, _speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert "çalışma testinde hata verdi" in gender_check.message
    assert "ValueError" in gender_check.message


def test_empty_prediction_is_reported_separately():
    analyzer = Analyzer()
    analyzer.speaker_load = ModelLoadResult(DummyEmptyModel(), "loaded", "Test boş modeli")

    gender_check, speaker_check = analyzer.check_models()

    assert not gender_check.loaded
    assert "boş tahmin listesi" in speaker_check.message
