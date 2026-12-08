import numpy as np
import pytest

from iva.audio import (
    extract_features,
    load_audio_bytes,
    normalize_audio,
    prepare_audio,
    validate_audio_duration,
)


def test_normalize_audio_trims_and_normalizes():
    audio = np.concatenate((np.zeros(100), np.linspace(-0.5, 0.5, 1000)))
    normalized = normalize_audio(audio.astype(np.float32))

    assert normalized.size > 0
    assert float(np.max(np.abs(normalized))) == 1.0


def test_normalize_audio_rejects_silent_recording():
    with pytest.raises(ValueError, match="sessiz"):
        normalize_audio(np.zeros(16_000, dtype=np.float32))


def test_extract_features_has_expected_size():
    rng = np.random.default_rng(42)
    features = extract_features(rng.normal(size=16_000).astype(np.float32), 16_000)

    assert features.shape == (80,)


def test_prepare_audio_converts_stereo_48khz_to_mono_16khz():
    audio = np.zeros((48_000, 2), dtype=np.float32)

    prepared, sample_rate = prepare_audio(audio, 48_000)

    assert prepared.shape == (16_000,)
    assert prepared.dtype == np.float32
    assert sample_rate == 16_000


@pytest.mark.parametrize(
    ("audio", "sample_rate"),
    [
        (np.array([], dtype=np.float32), 16_000),
        (np.array([np.nan], dtype=np.float32), 16_000),
        (np.zeros(16, dtype=np.float32), 0),
        (np.zeros((2, 2, 2), dtype=np.float32), 16_000),
    ],
)
def test_prepare_audio_rejects_invalid_input(audio, sample_rate):
    with pytest.raises(ValueError):
        prepare_audio(audio, sample_rate)


def test_validate_audio_duration_rejects_silence_and_short_audio():
    with pytest.raises(ValueError, match="sessiz veya boş"):
        validate_audio_duration(np.array([], dtype=np.float32), 16_000)

    with pytest.raises(ValueError, match="çok kısa"):
        validate_audio_duration(np.ones(4_000, dtype=np.float32), 16_000)


def test_validate_audio_duration_accepts_minimum_length():
    duration = validate_audio_duration(np.ones(8_000, dtype=np.float32), 16_000)

    assert duration == 0.5


@pytest.mark.parametrize("audio_bytes", [b"", b"not an audio file"])
def test_load_audio_bytes_rejects_empty_or_malformed_content(audio_bytes):
    with pytest.raises(ValueError):
        load_audio_bytes(audio_bytes)
