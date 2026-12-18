"""Audio loading and preprocessing helpers."""

from io import BytesIO
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16_000
MIN_AUDIO_DURATION_SEC = 0.5
SILENCE_PEAK_THRESHOLD = 1e-8


def load_audio_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode in-memory audio bytes and report malformed input as ValueError."""
    if not audio_bytes:
        raise ValueError("Ses dosyası boş.")
    try:
        audio, sample_rate = sf.read(BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("Ses dosyası okunamadı veya desteklenen bir ses biçiminde değil.") from exc
    return prepare_audio(audio, sample_rate)


def prepare_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Convert audio to mono and resample it to the target sample rate."""
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Örnekleme hızı pozitif bir tam sayı olmalıdır.")

    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("Ses kaydı boş.")
    if audio.ndim > 2:
        raise ValueError("Ses kaydı tek veya iki boyutlu olmalıdır.")
    if audio.ndim == 2:
        if audio.shape[1] == 0:
            raise ValueError("Ses kaydında kanal bulunamadı.")
        audio = np.mean(audio, axis=1)
    if not np.all(np.isfinite(audio)):
        raise ValueError("Ses kaydı geçersiz sayısal değerler içeriyor.")
    if sample_rate != target_sr:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_sr)
        sample_rate = target_sr
    if audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("Ses dönüştürme sonucu geçerli veri üretmedi.")
    return audio.astype(np.float32), sample_rate


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load an audio file as mono and resample it."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    return prepare_audio(audio, sample_rate, target_sr)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Remove silence at boundaries and normalize peak amplitude."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Normalizasyon için mono ses bekleniyor.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Ses kaydı geçersiz sayısal değerler içeriyor.")
    trimmed, _ = librosa.effects.trim(audio, top_db=30)
    peak = float(np.max(np.abs(trimmed))) if trimmed.size else 0.0
    if peak <= SILENCE_PEAK_THRESHOLD:
        raise ValueError("Ses kaydı sessiz; konuşma içeren bir kayıt deneyin.")
    trimmed = trimmed / peak
    return trimmed.astype(np.float32)


def validate_audio_duration(
    audio: np.ndarray,
    sample_rate: int,
    min_duration: float = MIN_AUDIO_DURATION_SEC,
) -> float:
    """Reject empty or too-short audio and return its duration in seconds."""
    if sample_rate <= 0:
        raise ValueError("Örnekleme hızı pozitif olmalıdır.")
    if audio.size == 0:
        raise ValueError("Konuşma içeren ses bulunamadı; kayıt sessiz veya boş olabilir.")

    duration = audio.size / sample_rate
    if duration < min_duration:
        raise ValueError(f"Ses çok kısa. En az {min_duration:.1f} saniyelik konuşma gerekli.")
    return duration


def extract_features(audio: np.ndarray, sample_rate: int = TARGET_SR) -> np.ndarray:
    """Extract the MFCC statistic vector planned by the roadmap."""
    if audio.size == 0:
        return np.zeros(40 * 2, dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mean = np.mean(mfcc, axis=1)
    std = np.std(mfcc, axis=1)
    return np.concatenate((mean, std)).astype(np.float32)

def validate_human_voice(
    audio: np.ndarray,
    sample_rate: int,
    min_rms: float = 0.01,
    min_zcr: float = 0.01,
    max_zcr: float = 0.25,
) -> None:
    """Reject silence, static, or non-human sounds before peak normalization."""
    rms = float(np.mean(librosa.feature.rms(y=audio)))
    if rms < min_rms:
        raise ValueError(f"İnsan sesi algılanmadı veya ses çok düşük (RMS={rms:.4f}).")

    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=audio)))
    if zcr < min_zcr or zcr > max_zcr:
        raise ValueError(f"Girdi insan sesi profiline uymuyor (ZCR={zcr:.4f}).")
