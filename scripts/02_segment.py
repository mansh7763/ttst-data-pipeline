"""
02_segment.py
-------------
Segments long audio files into 15-30 second chunks using Voice Activity Detection (VAD).
Segments are capped at 30s to stay within Sarvam ASR REST API limits.

Usage (from project root):
    python scripts/02_segment.py [--src-id en_src_01]
"""

import argparse
import json
import logging
import sys
import wave
from pathlib import Path

import webrtcvad

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_audio"
SEG_DIR = ROOT / "data" / "segments"
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
LOG_DIR = ROOT / "logs"
SOURCES_PATH = ROOT / "sources.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "02_segment.log"),
    ],
)
log = logging.getLogger(__name__)

for d in (SEG_DIR, TRANSCRIPTS_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Tunable Parameters ---
VAD_AGGRESSIVENESS = 2
FRAME_MS = 30
TARGET_DURATION_S = 25       # Target segment length (ASR REST limit is 30s)
MIN_DURATION_S = 15
MAX_DURATION_S = 30          # Hard cap for Sarvam REST ASR
MIN_SILENCE_MS = 350
# --------------------------


def read_wav_16k_mono(path: Path):
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000, f"Expected 16kHz, got {wf.getframerate()}Hz."
        assert wf.getnchannels() == 1, f"Expected mono, got {wf.getnchannels()} channels."
        assert wf.getsampwidth() == 2, "Expected 16-bit PCM audio."
        pcm = wf.readframes(wf.getnframes())
        return pcm, wf.getframerate(), wf.getnframes()


def frame_generator(frame_duration_ms: int, audio: bytes, sample_rate: int):
    frame_size = int(sample_rate * frame_duration_ms / 1000) * 2
    offset = 0
    while offset + frame_size <= len(audio):
        yield audio[offset:offset + frame_size]
        offset += frame_size


def vad_segment(audio: bytes, sample_rate: int, aggressiveness: int = VAD_AGGRESSIVENESS):
    vad = webrtcvad.Vad(aggressiveness)
    frame_size_bytes = int(sample_rate * FRAME_MS / 1000) * 2
    frames = list(frame_generator(FRAME_MS, audio, sample_rate))

    is_speech = []
    for frame in frames:
        try:
            speech = vad.is_speech(frame, sample_rate)
        except Exception:
            speech = False
        is_speech.append(speech)

    padding_frames = int(200 / FRAME_MS)
    smoothed = []
    for i, s in enumerate(is_speech):
        window = is_speech[max(0, i - padding_frames): i + padding_frames + 1]
        smoothed.append(any(window))

    segments = []
    current_state = smoothed[0]
    start = 0
    for i, s in enumerate(smoothed):
        if s != current_state:
            segments.append((start * frame_size_bytes, i * frame_size_bytes, current_state))
            start = i
            current_state = s
    segments.append((start * frame_size_bytes, len(frames) * frame_size_bytes, current_state))

    return segments


def merge_into_chunks(vad_segments, audio: bytes, sample_rate: int):
    bytes_per_second = sample_rate * 2
    target_bytes = TARGET_DURATION_S * bytes_per_second
    max_bytes = MAX_DURATION_S * bytes_per_second
    min_silence_bytes = (MIN_SILENCE_MS / 1000) * bytes_per_second

    chunks = []
    chunk_start = 0
    last_silence_end = 0

    i = 0
    while i < len(vad_segments):
        _, seg_end, is_speech = vad_segments[i]
        current_length = seg_end - chunk_start

        if not is_speech and (seg_end - vad_segments[i][0]) >= min_silence_bytes:
            last_silence_end = seg_end

        if current_length >= target_bytes and last_silence_end > chunk_start:
            chunks.append((chunk_start, last_silence_end))
            chunk_start = last_silence_end
            last_silence_end = chunk_start

        elif current_length >= max_bytes:
            cut_at = chunk_start + target_bytes
            chunks.append((chunk_start, cut_at))
            chunk_start = cut_at
            last_silence_end = chunk_start

        i += 1

    if chunk_start < len(audio):
        chunks.append((chunk_start, len(audio)))

    return chunks


def write_wav(path: Path, pcm: bytes, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def segment_file(src_id: str, audio_path: Path, language: str) -> list[dict]:
    log.info(f"[{src_id}] Loading audio: {audio_path}")
    audio, sample_rate, _ = read_wav_16k_mono(audio_path)

    total_duration = len(audio) / (sample_rate * 2)
    log.info(f"[{src_id}] Total duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")

    vad_segs = vad_segment(audio, sample_rate)
    chunks = merge_into_chunks(vad_segs, audio, sample_rate)

    lang_prefix = "en" if language == "en-IN" else "hi"
    src_num = src_id.split("_")[-1]
    metadata = []
    kept = 0
    dropped = 0

    src_seg_dir = SEG_DIR / src_id
    src_seg_dir.mkdir(exist_ok=True)

    for i, (start_byte, end_byte) in enumerate(chunks):
        chunk_pcm = audio[start_byte:end_byte]
        duration_s = len(chunk_pcm) / (sample_rate * 2)

        if duration_s < MIN_DURATION_S:
            dropped += 1
            continue

        if duration_s > MAX_DURATION_S:
            log.warning(
                f"[{src_id}] Chunk {i:03d} is {duration_s:.1f}s — trimming to {MAX_DURATION_S}s"
            )
            max_bytes = int(MAX_DURATION_S * sample_rate * 2)
            chunk_pcm = chunk_pcm[:max_bytes]
            duration_s = MAX_DURATION_S

        segment_id = f"{lang_prefix}{src_num}_{i:03d}"
        out_path = src_seg_dir / f"{segment_id}.wav"
        write_wav(out_path, chunk_pcm)

        metadata.append({
            "segment_id": segment_id,
            "source_id": src_id,
            "language": language,
            "audio_path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "duration_seconds": round(duration_s, 2),
            "start_seconds": round(start_byte / (sample_rate * 2), 2),
            "end_seconds": round(end_byte / (sample_rate * 2), 2),
            "transcript": None,
            "emotion_style": None,
            "quality_score": None,
            "flag": None,
        })
        kept += 1

    log.info(f"[{src_id}] Segmentation done: {kept} kept, {dropped} dropped (too short)")
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Segment audio files using VAD")
    parser.add_argument("--src-id", help="Process only this source ID", default=None)
    args = parser.parse_args()

    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = json.load(f)

    if args.src_id:
        sources = [s for s in sources if s["id"] == args.src_id]

    all_metadata = []

    for source in sources:
        src_id = source["id"]
        audio_path = RAW_DIR / f"{src_id}.wav"

        if not audio_path.exists():
            log.warning(f"[{src_id}] Audio file not found: {audio_path} — run 01_download.py first")
            continue

        segments = segment_file(src_id, audio_path, source["language"])
        all_metadata.extend(segments)

        meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)
        log.info(f"[{src_id}] Saved {len(segments)} segment records → {meta_path}")

    total_duration = sum(s["duration_seconds"] for s in all_metadata)
    log.info("=" * 50)
    log.info(f"Total segments: {len(all_metadata)}")
    log.info(f"Total duration: {total_duration:.0f}s = {total_duration/60:.1f} min")

    en_segs = [s for s in all_metadata if s["language"] == "en-IN"]
    hi_segs = [s for s in all_metadata if s["language"] == "hi-IN"]
    log.info(f"  English: {len(en_segs)} segments, {sum(s['duration_seconds'] for s in en_segs)/60:.1f} min")
    log.info(f"  Hindi:   {len(hi_segs)} segments, {sum(s['duration_seconds'] for s in hi_segs)/60:.1f} min")


if __name__ == "__main__":
    main()
