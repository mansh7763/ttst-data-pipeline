"""
09_validate.py
--------------
Three-part dataset validation:

  1. Audio quality metrics per segment
       - SNR estimate (dB)
       - Silence ratio (fraction of silent frames)
       - Clipping ratio (fraction of samples near ±1.0)
       - Composite audio_quality_score (1–5)

  2. Emotion tag consistency audit
       - Re-tags a random 10 % sample via Sarvam LLM (independently)
       - Reports per-tag and overall agreement rate
       - Saves  data/final/emotion_audit.json

  3. Train / validation split assignment (80 / 20, stratified by language)
       - Adds  "split": "train" | "validation"  to every record
       - Saves  data/final/dataset_metadata.jsonl  (in-place update)

Usage (from project root):
    python scripts/09_validate.py              # full run
    python scripts/09_validate.py --skip-audit # skip LLM re-tagging
"""

import argparse
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

FINAL_JSONL = ROOT / "data" / "final" / "dataset_metadata.jsonl"
AUDIT_JSON  = ROOT / "data" / "final" / "emotion_audit.json"
REPORT_JSON = ROOT / "data" / "final" / "validation_report.json"
LOG_DIR     = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "09_validate.log", encoding="utf-8"),
    ],
)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
log = logging.getLogger(__name__)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
LLM_URL = "https://api.sarvam.ai/v1/chat/completions"

VALID_TAGS = {
    "neutral", "formal", "happy", "excited", "sad", "angry",
    "sarcastic", "narration", "conversational", "passionate",
    "dramatic", "whisper",
}

# ─────────────────────────────────────────────────────────────
# 1.  Audio quality metrics
# ─────────────────────────────────────────────────────────────

FRAME_MS     = 20          # ms per energy frame
SILENCE_THRESH_FACTOR = 0.05   # frame energy below 5 % of max → silence
CLIP_THRESH  = 0.99        # |sample| > this → clipped


def _compute_audio_metrics(wav_path: Path) -> dict:
    """Return SNR (dB), silence_ratio, clipping_ratio, rms, quality_score."""
    try:
        array, sr = sf.read(str(wav_path), dtype="float32")
    except Exception as e:
        return {"snr_db": None, "silence_ratio": None,
                "clipping_ratio": None, "rms": None,
                "audio_quality_score": None, "_audio_error": str(e)}

    if array.ndim > 1:
        array = array.mean(axis=1)

    # clipping
    clip_count = np.sum(np.abs(array) > CLIP_THRESH)
    clipping_ratio = float(clip_count) / max(len(array), 1)

    # RMS
    rms = float(np.sqrt(np.mean(array ** 2)))

    # frame energy  →  SNR & silence ratio
    frame_len = int(sr * FRAME_MS / 1000)
    n_frames = len(array) // frame_len
    if n_frames < 2:
        snr_db = None
        silence_ratio = None
    else:
        frames = array[: n_frames * frame_len].reshape(n_frames, frame_len)
        energies = np.mean(frames ** 2, axis=1)

        thresh = SILENCE_THRESH_FACTOR * energies.max()
        silent = energies < thresh
        silence_ratio = float(silent.mean())

        noise_frames  = energies[silent]
        signal_frames = energies[~silent]

        if len(noise_frames) == 0 or len(signal_frames) == 0:
            snr_db = None
        else:
            noise_e  = float(noise_frames.mean())
            signal_e = float(signal_frames.mean())
            snr_db   = round(10 * math.log10(signal_e / max(noise_e, 1e-12)), 1)

    # composite quality score 1–5
    score = _quality_score(snr_db, silence_ratio, clipping_ratio)

    return {
        "snr_db":            snr_db,
        "silence_ratio":     round(silence_ratio, 3) if silence_ratio is not None else None,
        "clipping_ratio":    round(clipping_ratio, 4),
        "rms":               round(rms, 4),
        "audio_quality_score": score,
    }


def _quality_score(snr_db, silence_ratio, clipping_ratio) -> int:
    """Heuristic 1–5 composite score (5 = best).

    Calibrated for YouTube-sourced speech audio (typical SNR 8–25 dB).
    """
    pts = 5
    if snr_db is not None:
        if snr_db < 5:    pts -= 3
        elif snr_db < 10: pts -= 2
        elif snr_db < 15: pts -= 1
        # >= 15 dB: no penalty (good for YouTube)
    if silence_ratio is not None:
        if silence_ratio > 0.60:   pts -= 2
        elif silence_ratio > 0.45: pts -= 1
    if clipping_ratio > 0.01:    pts -= 2
    elif clipping_ratio > 0.005: pts -= 1
    return max(1, pts)


# ─────────────────────────────────────────────────────────────
# 2.  Emotion tag consistency audit
# ─────────────────────────────────────────────────────────────

_SYSTEM = """You are an expert at analyzing speech emotion and style for TTS curation.
Given a transcript, choose EXACTLY ONE tag:
neutral, formal, happy, excited, sad, angry, sarcastic, narration, conversational, passionate, dramatic, whisper

Respond ONLY with JSON (no markdown):
{"emotion_style":"<tag>","confidence":"high|medium|low","reasoning":"<one sentence>"}"""

_GENRE_HINTS = {
    "comedy":    "This is from a comedy set.",
    "tedx":      "This is from a TEDx talk.",
    "podcast":   "This is from a podcast or monologue.",
    "news":      "This is from a news broadcast.",
    "audiobook": "This is from an audiobook narration.",
}


def _llm_tag(transcript: str, language: str, genre: str) -> str | None:
    if not SARVAM_API_KEY:
        return None
    lang_label = "Indian English" if language == "en-IN" else "Hindi"
    hint = _GENRE_HINTS.get(genre, "")
    user = f"Language: {lang_label}\nGenre context: {hint}\nTranscript:\n\"\"\"{transcript[:1200]}\"\"\""

    headers = {"Authorization": f"Bearer {SARVAM_API_KEY}",
               "Content-Type": "application/json"}
    payload = {
        "model": "sarvam-30b",
        "messages": [{"role": "system", "content": _SYSTEM},
                     {"role": "user",   "content": user}],
        "temperature": 0.1,
        "max_tokens":  256,
        "reasoning_effort": None,
    }

    for attempt in range(1, 4):
        try:
            r = requests.post(LLM_URL, headers=headers, json=payload, timeout=60)
            if r.status_code != 200:
                time.sleep(2 * attempt); continue
            msg = r.json()["choices"][0]["message"]
            raw = (msg.get("content") or "").strip()
            if not raw:
                rc = msg.get("reasoning_content") or ""
                hits = re.findall(r'\{[^{}]*"emotion_style"[^{}]*\}', rc, re.DOTALL)
                raw = hits[-1] if hits else ""
            if not raw:
                time.sleep(2); continue
            if raw.startswith("```"):
                raw = raw.split("```", 2)[1]
                if raw.startswith("json"): raw = raw[4:]
                raw = raw.strip()
            tag = json.loads(raw).get("emotion_style", "").lower().strip()
            # normalise common aliases (same as 04_tag_emotions.py)
            tag = {"narrative": "narration", "humorous": "sarcastic",
                   "joyful": "happy", "lighthearted": "conversational"}.get(tag, tag)
            return tag if tag in VALID_TAGS else None
        except Exception:
            time.sleep(2 * attempt)
    return None


def run_emotion_audit(records: list[dict], sample_frac: float = 0.10) -> dict:
    """Re-tag a random sample and compare with stored tags."""
    random.seed(99)

    # stratified sample by language
    en_recs = [r for r in records if r["language"] == "en-IN" and r.get("transcript")]
    hi_recs = [r for r in records if r["language"] == "hi-IN" and r.get("transcript")]
    n_en = max(1, round(len(en_recs) * sample_frac))
    n_hi = max(1, round(len(hi_recs) * sample_frac))
    sample = random.sample(en_recs, n_en) + random.sample(hi_recs, n_hi)

    log.info(f"Emotion audit: re-tagging {len(sample)} segments ({n_en} en, {n_hi} hi)")

    results = []
    for i, rec in enumerate(sample, 1):
        orig = rec.get("emotion_style")
        new  = _llm_tag(rec["transcript"], rec["language"], rec.get("genre", "podcast"))
        agreed = (new == orig) if new else None
        results.append({
            "segment_id": rec["segment_id"],
            "language":   rec["language"],
            "original_tag": orig,
            "audit_tag":    new,
            "agreed":       agreed,
        })
        sym = "✓" if agreed else ("?" if agreed is None else "✗")
        log.info(f"  [{i}/{len(sample)}] {rec['segment_id']:15s} {orig} → {new}  {sym}")
        time.sleep(0.5)

    valid = [r for r in results if r["agreed"] is not None]
    agreement_rate = round(sum(r["agreed"] for r in valid) / max(len(valid), 1), 3)
    log.info(f"Agreement rate: {agreement_rate:.1%} ({sum(r['agreed'] for r in valid)}/{len(valid)})")

    by_tag = {}
    for r in valid:
        t = r["original_tag"]
        by_tag.setdefault(t, {"agree": 0, "total": 0})
        by_tag[t]["total"] += 1
        if r["agreed"]: by_tag[t]["agree"] += 1

    return {
        "sample_size":    len(sample),
        "valid_responses": len(valid),
        "agreement_rate": agreement_rate,
        "by_tag":         by_tag,
        "samples":        results,
    }


# ─────────────────────────────────────────────────────────────
# 3.  Train / validation split (80 / 20, stratified by language)
# ─────────────────────────────────────────────────────────────

def assign_splits(records: list[dict], val_frac: float = 0.20, seed: int = 42) -> list[dict]:
    """Adds 'split' field to each record. Returns updated records."""
    random.seed(seed)

    en = [r for r in records if r["language"] == "en-IN"]
    hi = [r for r in records if r["language"] == "hi-IN"]

    def split_group(group):
        shuffled = group.copy()
        random.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_frac))
        for r in shuffled[:n_val]:  r["split"] = "validation"
        for r in shuffled[n_val:]:  r["split"] = "train"

    split_group(en)
    split_group(hi)

    train_n = sum(1 for r in records if r.get("split") == "train")
    val_n   = sum(1 for r in records if r.get("split") == "validation")
    log.info(f"Split: train={train_n}, validation={val_n}")
    return records


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def load_records() -> list[dict]:
    records = []
    with open(FINAL_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_records(records: list[dict]) -> None:
    with open(FINAL_JSONL, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_SECONDARY_SYSTEM = """You tagged a speech segment as {primary}. 
If a SECOND emotion/style tag also fits, name it. If none fits, return null.
Valid tags: neutral, formal, happy, excited, sad, angry, sarcastic, narration, conversational, passionate, dramatic, whisper
Reply ONLY with JSON (no markdown): {{"secondary_emotion": "<tag or null>", "reasoning": "<one sentence>"}}"""

_TAG_ALIASES = {"narrative": "narration", "humorous": "sarcastic",
                "joyful": "happy", "lighthearted": "conversational",
                "frustrated": "passionate", "frustrated_humorous": "sarcastic"}


def add_secondary_emotions(records: list[dict]) -> list[dict]:
    """For medium-confidence segments, ask LLM for a secondary emotion tag."""
    if not SARVAM_API_KEY:
        log.warning("SARVAM_API_KEY not set — skipping secondary emotion tagging")
        return records

    medium = [r for r in records
              if r.get("emotion_confidence") == "medium"
              and r.get("transcript")
              and not r.get("secondary_emotion")]
    log.info(f"Adding secondary emotions for {len(medium)} medium-confidence segments")

    headers = {"Authorization": f"Bearer {SARVAM_API_KEY}",
               "Content-Type": "application/json"}

    updated = 0
    for i, rec in enumerate(medium, 1):
        primary = rec["emotion_style"]
        transcript = rec["transcript"][:800]
        system = _SECONDARY_SYSTEM.format(primary=primary)
        payload = {
            "model": "sarvam-30b",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Transcript:\n\"\"\"{transcript}\"\"\""}],
            "temperature": 0.2,
            "max_tokens": 150,
            "reasoning_effort": None,
        }
        secondary = None
        for attempt in range(1, 4):
            try:
                r = requests.post(LLM_URL, headers=headers, json=payload, timeout=60)
                if r.status_code != 200:
                    time.sleep(2 * attempt); continue
                msg = r.json()["choices"][0]["message"]
                raw = (msg.get("content") or "").strip()
                if not raw:
                    rc = msg.get("reasoning_content") or ""
                    hits = re.findall(r'\{[^{}]*"secondary_emotion"[^{}]*\}', rc, re.DOTALL)
                    raw = hits[-1] if hits else ""
                if not raw:
                    time.sleep(1); continue
                if raw.startswith("```"):
                    raw = raw.split("```", 2)[1]
                    if raw.startswith("json"): raw = raw[4:]
                    raw = raw.strip()
                parsed = json.loads(raw)
                tag = (parsed.get("secondary_emotion") or "").lower().strip()
                tag = _TAG_ALIASES.get(tag, tag)
                secondary = tag if tag and tag in VALID_TAGS and tag != primary else None
                break
            except Exception:
                time.sleep(2 * attempt)

        rec["secondary_emotion"] = secondary
        updated += 1
        log.info(f"  [{i}/{len(medium)}] {rec['segment_id']:15s} {primary} + {secondary}")
        time.sleep(0.4)

    # also fill None for high-confidence segments that don't have the field
    for rec in records:
        if "secondary_emotion" not in rec:
            rec["secondary_emotion"] = None

    log.info(f"Secondary emotions added: {updated} updated, "
             f"{sum(1 for r in records if r.get('secondary_emotion'))} non-null")
    return records


def main():
    parser = argparse.ArgumentParser(description="Validate TTS dataset")
    parser.add_argument("--skip-audit", action="store_true",
                        help="Skip LLM emotion re-tagging (faster)")
    parser.add_argument("--skip-secondary", action="store_true",
                        help="Skip secondary emotion tagging")
    args = parser.parse_args()

    records = load_records()
    log.info(f"Loaded {len(records)} records")

    # ── 1. Audio quality metrics ──────────────────────────────
    log.info("=== Step 1: Audio quality metrics ===")
    missing_audio = 0
    for i, rec in enumerate(records, 1):
        wav = ROOT / rec["audio_path"]
        if not wav.exists():
            missing_audio += 1
            rec.update({"snr_db": None, "silence_ratio": None,
                        "clipping_ratio": None, "rms": None,
                        "audio_quality_score": None})
            continue
        metrics = _compute_audio_metrics(wav)
        rec.update(metrics)
        if i % 30 == 0:
            log.info(f"  Processed {i}/{len(records)} segments…")

    snrs    = [r["snr_db"] for r in records if r.get("snr_db") is not None]
    scores  = [r["audio_quality_score"] for r in records if r.get("audio_quality_score")]
    log.info(
        f"Audio metrics done. SNR avg={sum(snrs)/len(snrs):.1f} dB  "
        f"Quality dist={dict(Counter(scores).most_common())}  "
        f"Missing audio={missing_audio}"
    )

    # ── 2. Emotion audit ─────────────────────────────────────
    audit_result = None
    if not args.skip_audit:
        if not SARVAM_API_KEY:
            log.warning("SARVAM_API_KEY not set — skipping emotion audit")
        else:
            log.info("=== Step 2: Emotion tag consistency audit ===")
            audit_result = run_emotion_audit(records)
            with open(AUDIT_JSON, "w", encoding="utf-8") as f:
                json.dump(audit_result, f, ensure_ascii=False, indent=2)
            log.info(f"Audit saved → {AUDIT_JSON}")
    else:
        log.info("=== Step 2: Emotion audit skipped ===")

    # ── 3. Train / validation split ───────────────────────────
    log.info("=== Step 3: Train/validation split ===")
    records = assign_splits(records)

    # ── 4. Secondary emotions ─────────────────────────────────
    if not args.skip_secondary:
        log.info("=== Step 4: Secondary emotion tagging ===")
        records = add_secondary_emotions(records)
    else:
        log.info("=== Step 4: Secondary emotion tagging skipped ===")

    # ── Save updated metadata ─────────────────────────────────
    save_records(records)
    log.info(f"Updated metadata saved → {FINAL_JSONL}")

    # ── Validation report ─────────────────────────────────────
    secondary_count = sum(1 for r in records if r.get("secondary_emotion"))
    report = {
        "total_segments": len(records),
        "split": {
            "train":      sum(1 for r in records if r.get("split") == "train"),
            "validation": sum(1 for r in records if r.get("split") == "validation"),
        },
        "audio_quality": {
            "mean_snr_db":          round(sum(snrs) / len(snrs), 1) if snrs else None,
            "score_distribution":   dict(Counter(scores).most_common()),
            "missing_audio":        missing_audio,
        },
        "emotion_audit": {
            "agreement_rate": audit_result["agreement_rate"] if audit_result else None,
            "sample_size":    audit_result["sample_size"]    if audit_result else None,
        },
        "secondary_emotion": {
            "medium_confidence_segments": sum(1 for r in records if r.get("emotion_confidence") == "medium"),
            "with_secondary_tag":         secondary_count,
        },
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info(f"Validation report saved → {REPORT_JSON}")

    print("\n" + "=" * 60)
    print("  VALIDATION SUMMARY")
    print("=" * 60)
    print(f"  Segments          : {report['total_segments']}")
    print(f"  Train split       : {report['split']['train']}")
    print(f"  Validation split  : {report['split']['validation']}")
    print(f"  Mean SNR          : {report['audio_quality']['mean_snr_db']} dB")
    print(f"  Quality score dist: {report['audio_quality']['score_distribution']}")
    if audit_result:
        print(f"  Emotion agreement : {audit_result['agreement_rate']:.1%} "
              f"({audit_result['valid_responses']}/{audit_result['sample_size']} valid)")
    print(f"  Secondary emotions: {secondary_count} segments with dual tag")
    print("=" * 60)


if __name__ == "__main__":
    main()
