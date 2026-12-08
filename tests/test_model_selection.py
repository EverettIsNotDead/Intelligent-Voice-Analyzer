import numpy as np

from iva.inference import Analyzer, ModelLoadResult


class DummyGenderModel:
    def predict(self, features):
        assert features.shape == (1, 80)
        return np.array(["female"])


class DummySpeakerModel:
    def predict(self, features):
        assert features.shape == (1, 80)
        return np.array(["Abdulkadir"])


def test_gender_prediction_uses_only_gender_model():
    analyzer = Analyzer()
    analyzer.gender_load = ModelLoadResult(DummyGenderModel(), "loaded", "Gender test")
    analyzer.gender_model = analyzer.gender_load.model

    prediction = analyzer.predict_gender(np.zeros(80, dtype=np.float32))

    assert prediction.label == "female"


def test_speaker_prediction_uses_only_speaker_model():
    analyzer = Analyzer()
    analyzer.speaker_load = ModelLoadResult(DummySpeakerModel(), "loaded", "Speaker test")
    analyzer.speaker_model = analyzer.speaker_load.model

    prediction = analyzer.predict_speaker(np.zeros(80, dtype=np.float32))

    assert prediction.label == "Abdulkadir"


def test_models_can_receive_the_same_80_features():
    features = np.zeros(80, dtype=np.float32)
    analyzer = Analyzer()
    analyzer.gender_load = ModelLoadResult(DummyGenderModel(), "loaded", "Gender test")
    analyzer.speaker_load = ModelLoadResult(DummySpeakerModel(), "loaded", "Speaker test")
    analyzer.gender_model = analyzer.gender_load.model
    analyzer.speaker_model = analyzer.speaker_load.model

    gender = analyzer.predict_gender(features)
    speaker = analyzer.predict_speaker(features)

    assert gender.label == "female"
    assert speaker.label == "Abdulkadir"
