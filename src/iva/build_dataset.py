"""Batch audio preprocessing and feature extraction script."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from iva.audio import TARGET_SR, extract_features, load_audio, normalize_audio

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


def infer_gender_from_speaker_id(speaker_id: str) -> str:
    """Infer gender label from common folder naming conventions."""
    lower = speaker_id.lower()
    if lower.endswith(("_f", "_female", "_kadin", "_kadın")):
        return "female"
    if lower.endswith(("_m", "_male", "_erkek")):
        return "male"
    return "unknown"


def load_metadata_map(metadata_path: Path | None) -> dict[str, str]:
    """Load optional speaker_id -> gender mapping from a CSV file."""
    mapping: dict[str, str] = {}
    if metadata_path is None or not metadata_path.exists():
        return mapping

    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            spk = (row.get("speaker_id") or "").strip()
            gen = (row.get("gender") or "").strip().lower()
            if spk and gen:
                mapping[spk] = gen
    return mapping


def collect_audio_records(raw_dir: Path, metadata_map: dict[str, str]) -> list[dict]:
    """Scan raw/<speaker_id>/ folders and collect valid audio file records."""
    records: list[dict] = []
    if not raw_dir.exists():
        raise FileNotFoundError(f"Ham veri klasoru bulunamadi: {raw_dir}")

    for speaker_dir in sorted(raw_dir.iterdir()):
        if not speaker_dir.is_dir():
            continue

        speaker_id = speaker_dir.name
        gender = metadata_map.get(speaker_id) or infer_gender_from_speaker_id(speaker_id)

        for file_path in sorted(speaker_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            records.append(
                {
                    "file_id": f"{speaker_id}_{file_path.stem}",
                    "speaker_id": speaker_id,
                    "gender": gender,
                    "raw_path": file_path,
                }
            )

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build acoustic feature dataset from raw audio.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Ham ses klasoru yolu",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Islenmis WAV dosyalarinin kaydedilecegi klasor",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=PROJECT_ROOT / "data" / "features" / "dataset.npz",
        help="Cikti .npz dosyasi yolu",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "metadata.csv",
        help="Opsiyonel speaker_id,gender CSV dosyasi",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.5,
        help="Normalizasyon sonrasi minimum gecerli sure (saniye)",
    )
    args = parser.parse_args()

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)

    metadata_map = load_metadata_map(args.metadata_csv)
    records = collect_audio_records(args.raw_dir, metadata_map)

    if not records:
        print(f"Uyari: '{args.raw_dir}' icinde islenecek ses dosyasi bulunamadi.")
        return

    features_list: list[np.ndarray] = []
    speaker_ids: list[str] = []
    genders: list[str] = []
    file_ids: list[str] = []
    processed_paths: list[str] = []

    skipped = 0
    for item in records:
        try:
            audio, sr = load_audio(item["raw_path"], target_sr=TARGET_SR)
            clean_audio = normalize_audio(audio)

            duration_sec = clean_audio.size / float(sr)
            if clean_audio.size == 0 or duration_sec < args.min_duration:
                print(f"[ATLANDI] Cok kisa veya bos ses: {item['raw_path']}")
                skipped += 1
                continue

            feat = extract_features(clean_audio, sr)
            if not np.all(np.isfinite(feat)):
                print(f"[ATLANDI] NaN/Inf ozellik uretildi: {item['raw_path']}")
                skipped += 1
                continue

            out_wav = args.processed_dir / item["speaker_id"] / f"{item['file_id']}.wav"
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_wav, clean_audio, sr)

            features_list.append(feat.astype(np.float32))
            speaker_ids.append(item["speaker_id"])
            genders.append(item["gender"])
            file_ids.append(item["file_id"])
            processed_paths.append(str(out_wav.relative_to(PROJECT_ROOT)))

        except Exception as exc:
            print(f"[HATA] Islenemedi ({item['raw_path']}): {exc}")
            skipped += 1

    if not features_list:
        print("Hicbir ses dosyasindan gecerli ozellik cikarilamadi.")
        return

    X = np.vstack(features_list)
    np.savez_compressed(
        args.output_npz,
        X=X,
        speaker_id=np.array(speaker_ids),
        gender=np.array(genders),
        file_id=np.array(file_ids),
        processed_path=np.array(processed_paths),
        sample_rate=np.array([TARGET_SR], dtype=np.int32),
    )

    print("-" * 50)
    print(f"Tamamlandi! Basarili kayit: {len(features_list)} | Atlanan/Hatalı: {skipped}")
    print(f"Ozellik matrisi sekli (X): {X.shape}")
    print(f"Konusmacilar: {sorted(set(speaker_ids))}")
    print(f"Cinsiyet dagilimi: { {g: genders.count(g) for g in sorted(set(genders))} }")
    print(f"Kaydedilen dosya: {args.output_npz}")


if __name__ == "__main__":
    main()
