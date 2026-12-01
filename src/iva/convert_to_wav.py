import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_ROOT = BASE_DIR / "data" / "raw"
OUTPUT_ROOT = BASE_DIR / "data" / "wav_raw"
EXTS = {".opus", ".m4a", ".mp3", ".ogg", ".flac", ".wav", ".mp4"}


def convert_all() -> None:
    if not INPUT_ROOT.exists():
        print(f"Klasor bulunamadi: {INPUT_ROOT}")
        return

    converted = 0
    failed = 0

    for src_file in sorted(INPUT_ROOT.rglob("*")):
        if not src_file.is_file() or src_file.suffix.lower() not in EXTS:
            print(f"[FARKLI/UZANTISIZ]: {src_file}")
            continue

        rel_path = src_file.relative_to(INPUT_ROOT).with_suffix(".wav")
        dst_file = OUTPUT_ROOT / rel_path
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(src_file),
            "-ac", "1",        # mono
            "-ar", "16000",    # 16 kHz
            str(dst_file),
        ]

        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and dst_file.exists():
            converted += 1
        else:
            print(f"[HATA] Cevrilemedi: {src_file}")
            failed += 1

    print(f"Bitti! Basarili WAV: {converted} | Hatali: {failed}")


if __name__ == "__main__":
    convert_all()
