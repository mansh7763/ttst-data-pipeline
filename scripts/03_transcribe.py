"""
03_transcribe.py
----------------
Transcribes all audio segments using the Sarvam ASR REST API (saaras:v3).

Segments longer than 30s are split into sub-chunks, transcribed separately,
and concatenated.

Usage (from project root):
    python scripts/03_transcribe.py [--src-id en_src_01] [--force]
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "logs" / "03_transcribe.log"),
    ],
)
log = logging.getLogger(__name__)

(ROOT / "logs").mkdir(exist_ok=True)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
ASR_URL = "https://api.sarvam.ai/speech-to-text"
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
SOURCES_PATH = ROOT / "sources.json"

MIN_CHARS_PER_SECOND = 2.0
MAX_CHARS_PER_SECOND = 25.0
ASR_MAX_DURATION_S = 28.0


def read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes()), wf.getframerate()


def write_wav_pcm(path: Path, pcm: bytes, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def iter_asr_chunks(audio_path: Path, max_duration_s: float = ASR_MAX_DURATION_S):
    """Yield temporary WAV paths covering the full audio in <= max_duration_s chunks."""
    pcm, sample_rate = read_wav_pcm(audio_path)
    bytes_per_second = sample_rate * 2
    chunk_bytes = int(max_duration_s * bytes_per_second)

    if len(pcm) <= chunk_bytes:
        yield audio_path
        return

    offset = 0
    chunk_idx = 0
    while offset < len(pcm):
        piece = pcm[offset:offset + chunk_bytes]
        if not piece:
            break
        tmp = tempfile.NamedTemporaryFile(suffix=f"_{chunk_idx}.wav", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        write_wav_pcm(tmp_path, piece, sample_rate)
        yield tmp_path
        offset += chunk_bytes
        chunk_idx += 1


def transcribe_file(audio_path: Path, language: str, retries: int = 3) -> dict:
    if not SARVAM_API_KEY:
        raise EnvironmentError("SARVAM_API_KEY not set. Check your .env file.")

    headers = {"api-subscription-key": SARVAM_API_KEY}
    temp_files: list[Path] = []
    transcripts: list[str] = []
    last_response: dict = {}

    try:
        for chunk_path in iter_asr_chunks(audio_path):
            if chunk_path != audio_path:
                temp_files.append(chunk_path)

            for attempt in range(1, retries + 1):
                try:
                    with open(chunk_path, "rb") as f:
                        files = {"file": (chunk_path.name, f, "audio/wav")}
                        data = {
                            "model": "saaras:v3",
                            "mode": "transcribe",
                            "language_code": language,
                        }
                        response = requests.post(
                            ASR_URL,
                            headers=headers,
                            files=files,
                            data=data,
                            timeout=90,
                        )

                    if response.status_code == 200:
                        last_response = response.json()
                        piece = last_response.get("transcript", "").strip()
                        if piece:
                            transcripts.append(piece)
                        break

                    if response.status_code == 429:
                        wait = 5 * attempt
                        log.warning(f"Rate limited. Waiting {wait}s before retry {attempt}/{retries}...")
                        time.sleep(wait)
                        continue

                    if response.status_code == 413:
                        return {"transcript": "", "error": "file_too_large"}

                    log.error(f"ASR API error {response.status_code}: {response.text}")
                    if attempt == retries:
                        return {"transcript": "", "error": f"http_{response.status_code}"}
                    time.sleep(2)

                except requests.exceptions.Timeout:
                    log.warning(f"Request timed out (attempt {attempt}/{retries})")
                    if attempt == retries:
                        return {"transcript": "", "error": "timeout"}
                    time.sleep(3)

                except Exception as e:
                    log.error(f"Unexpected error: {e}")
                    return {"transcript": "", "error": str(e)}

        transcript = " ".join(transcripts).strip()
        return {
            "transcript": transcript,
            "language_code": last_response.get("language_code"),
            "language_probability": last_response.get("language_probability"),
        }

    finally:
        for tmp in temp_files:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def quality_check(transcript: str, duration_s: float) -> dict:
    flags = []

    if not transcript or not transcript.strip():
        flags.append("empty_transcript")
    elif len(transcript.strip()) < 5:
        flags.append("too_short_transcript")
    else:
        chars_per_second = len(transcript) / max(duration_s, 0.1)

        if chars_per_second < MIN_CHARS_PER_SECOND:
            flags.append(f"low_density:{chars_per_second:.1f}cps")

        if chars_per_second > MAX_CHARS_PER_SECOND:
            flags.append(f"high_density:{chars_per_second:.1f}cps")

        words = transcript.split()
        if len(words) > 6:
            word_bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
            unique_ratio = len(set(word_bigrams)) / len(word_bigrams)
            if unique_ratio < 0.5:
                flags.append("repeated_phrases")

    recommendation = "review" if flags else "ok"
    return {"flags": flags, "recommendation": recommendation}


def load_segments(src_id: str) -> list[dict]:
    meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
    if not meta_path.exists():
        log.error(f"Segment file not found: {meta_path}. Run 02_segment.py first.")
        return []
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def save_segments(src_id: str, segments: list[dict]):
    meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)


def transcribe_source(src_id: str, language: str, force: bool = False):
    segments = load_segments(src_id)
    if not segments:
        return

    total = len(segments)
    already_done = sum(1 for s in segments if s.get("transcript") is not None and not force)
    log.info(f"[{src_id}] {total} segments total, {already_done} already transcribed")

    for i, seg in enumerate(segments):
        seg_id = seg["segment_id"]

        if seg.get("transcript") is not None and not force:
            continue

        audio_path = ROOT / seg["audio_path"]
        if not audio_path.exists():
            log.warning(f"[{seg_id}] Audio file missing: {audio_path}")
            seg["transcript"] = ""
            seg["flag"] = "missing_audio"
            continue

        duration = seg["duration_seconds"]
        log.info(f"[{seg_id}] ({i+1}/{total}) Transcribing {duration:.1f}s segment...")

        result = transcribe_file(audio_path, language)

        transcript = result.get("transcript", "")
        seg["transcript"] = transcript
        seg["language_code_detected"] = result.get("language_code")
        seg["language_probability"] = result.get("language_probability")
        seg["asr_error"] = result.get("error")

        qc = quality_check(transcript, duration)
        seg["asr_flags"] = qc["flags"]
        seg["flag"] = qc["recommendation"]

        if qc["flags"]:
            log.warning(f"[{seg_id}] QC flags: {qc['flags']} — marked for review")
        else:
            preview = transcript[:80] + "..." if len(transcript) > 80 else transcript
            log.info(f"[{seg_id}] OK: \"{preview}\"")

        save_segments(src_id, segments)
        time.sleep(0.5)

    ok = sum(1 for s in segments if s.get("flag") == "ok")
    review = sum(1 for s in segments if s.get("flag") == "review")
    log.info(f"[{src_id}] Done: {ok} OK, {review} flagged for review")


def main():
    parser = argparse.ArgumentParser(description="Transcribe segments via Sarvam ASR")
    parser.add_argument("--src-id", help="Process only this source ID", default=None)
    parser.add_argument("--force", action="store_true", help="Re-transcribe even if already done")
    args = parser.parse_args()

    if not SARVAM_API_KEY:
        log.error("SARVAM_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = json.load(f)

    if args.src_id:
        sources = [s for s in sources if s["id"] == args.src_id]

    for source in sources:
        transcribe_source(source["id"], source["language"], force=args.force)

    log.info("=" * 50)
    all_segs = []
    for source in sources:
        all_segs.extend(load_segments(source["id"]))

    ok = sum(1 for s in all_segs if s.get("flag") == "ok")
    review = sum(1 for s in all_segs if s.get("flag") == "review")
    log.info(f"Global: {len(all_segs)} segments | {ok} OK | {review} need review")
    log.info("Run 05_quality_check.py --report to review flagged segments.")


if __name__ == "__main__":
    main()
