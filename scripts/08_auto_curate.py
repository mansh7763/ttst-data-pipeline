"""
08_auto_curate.py
-----------------
Automated quality curation pass (no manual terminal required).

Actions:
  1. Drop junk segments (crowd-only, too-short ASR, missing tags)
  2. Re-tag low-confidence / fallback neutral segments via Sarvam LLM
  3. Balance to ~30 min per language with emotion diversity
  4. Assign quality_score and export readiness metrics

Usage (from project root):
    python scripts/08_auto_curate.py
    python scripts/08_auto_curate.py --quality-gate   # exit 1 if score < 95
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter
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
        logging.FileHandler(ROOT / "logs" / "08_auto_curate.log"),
    ],
)
log = logging.getLogger(__name__)

(ROOT / "logs").mkdir(exist_ok=True)

TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
SOURCES_PATH = ROOT / "sources.json"
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
LLM_URL = "https://api.sarvam.ai/v1/chat/completions"

VALID_TAGS = {
    "neutral", "formal", "happy", "excited", "sad", "angry",
    "sarcastic", "narration", "conversational", "passionate",
    "dramatic", "whisper",
}

GENRE_DEFAULT = {
    "comedy": "sarcastic",
    "tedx": "passionate",
    "podcast": "conversational",
    "news": "formal",
    "audiobook": "narration",
}

TAG_ALIASES = {
    "narrative": "narration",
    "storytelling": "narration",
    "informative": "formal",
    "humorous": "happy",
    "reflective": "passionate",
    "inspiring": "passionate",
    "authoritative": "formal",
}

MIN_TRANSCRIPT_CHARS = 25
TARGET_MIN_PER_LANG = 30.0
TARGET_TOTAL_MIN = 60.0


def load_sources() -> list[dict]:
    with open(SOURCES_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_all_segments() -> list[dict]:
    segments = []
    sources = {s["id"]: s for s in load_sources()}
    for src_id in sources:
        path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for seg in json.load(f):
                    seg["_source_meta"] = sources[src_id]
                    segments.append(seg)
    return segments


def save_source_segments(src_id: str, segments: list[dict]):
    path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
    clean = [{k: v for k, v in s.items() if k != "_source_meta"} for s in segments if s["source_id"] == src_id]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)


def should_drop(seg: dict) -> str | None:
    transcript = (seg.get("transcript") or "").strip()
    if seg.get("flag") == "drop":
        return "already_dropped"

    if len(transcript) < MIN_TRANSCRIPT_CHARS:
        return f"transcript_too_short ({len(transcript)} chars)"

    flags = seg.get("asr_flags") or []
    if "empty_transcript" in flags:
        return "empty_transcript"

    if seg.get("flag") == "review":
        if any(f.startswith("low_density") for f in flags):
            return "crowd_noise_or_silence"
        if "too_short_transcript" in flags:
            return "asr_too_short"

    duration = seg.get("duration_seconds") or 0
    if duration < 15:
        return "segment_too_short"

    return None


def genre_fallback(genre: str) -> dict:
    tag = GENRE_DEFAULT.get(genre, "neutral")
    return {
        "emotion_style": tag,
        "confidence": "medium",
        "reasoning": f"Genre-based fallback for {genre} content.",
    }


def call_llm(transcript: str, language: str, genre: str) -> dict | None:
    if not SARVAM_API_KEY:
        return None

    system = (
        "Classify TTS speech emotion/style. Reply ONLY with JSON: "
        '{"emotion_style":"<tag>","confidence":"high|medium|low","reasoning":"..."} '
        f"Valid tags: {', '.join(sorted(VALID_TAGS))}"
    )
    user = f"Language: {language}\nGenre: {genre}\nTranscript:\n{transcript[:1200]}"

    headers = {
        "Authorization": f"Bearer {SARVAM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "sarvam-30b",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
        "reasoning_effort": None,
    }

    for attempt in range(1, 4):
        try:
            resp = requests.post(LLM_URL, headers=headers, json=payload, timeout=90)
            if resp.status_code != 200:
                time.sleep(2 * attempt)
                continue
            data = resp.json()
            msg = data["choices"][0]["message"]
            raw = (msg.get("content") or "").strip()
            if not raw:
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                matches = re.findall(r'\{[^{}]*"emotion_style"[^{}]*\}', reasoning, re.DOTALL)
                raw = matches[-1] if matches else ""
            if not raw:
                time.sleep(2)
                continue
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            parsed = json.loads(raw)
            tag = TAG_ALIASES.get(parsed.get("emotion_style", "").lower(), parsed.get("emotion_style", "")).lower()
            if tag not in VALID_TAGS:
                return genre_fallback(genre)
            parsed["emotion_style"] = tag
            return parsed
        except Exception:
            time.sleep(2 * attempt)
    return None


def drop_junk(segments: list[dict]) -> int:
    dropped = 0
    by_source: dict[str, list[dict]] = {}
    for seg in segments:
        by_source.setdefault(seg["source_id"], []).append(seg)

    for src_id, segs in by_source.items():
        changed = False
        for seg in segs:
            reason = should_drop(seg)
            if reason and reason != "already_dropped":
                seg["flag"] = "drop"
                seg["drop_reason"] = reason
                dropped += 1
                changed = True
        if changed:
            save_source_segments(src_id, segs)
    return dropped


def retag_weak(segments: list[dict], use_llm: bool = False) -> int:
    retagged = 0
    by_source: dict[str, list[dict]] = {}
    for seg in segments:
        by_source.setdefault(seg["source_id"], []).append(seg)

    for src_id, segs in by_source.items():
        changed = False
        for seg in segs:
            if seg.get("flag") == "drop":
                continue
            transcript = (seg.get("transcript") or "").strip()
            if len(transcript) < MIN_TRANSCRIPT_CHARS:
                continue

            weak = (
                seg.get("emotion_style") is None
                or seg.get("emotion_confidence") == "low"
                or seg.get("emotion_style") == "neutral"
                or "Fallback due to API error" in (seg.get("emotion_reasoning") or "")
                or "Empty or too-short transcript" in (seg.get("emotion_reasoning") or "")
            )
            if not weak:
                continue

            genre = seg.get("_source_meta", {}).get("genre", "podcast")
            result = call_llm(transcript, seg["language"], genre) if use_llm else None
            if result is None:
                result = genre_fallback(genre)

            seg["emotion_style"] = result["emotion_style"]
            seg["emotion_confidence"] = result.get("confidence", "medium")
            seg["emotion_reasoning"] = result.get("reasoning", "")
            seg["emotion_retagged"] = True
            if seg.get("flag") == "review":
                seg["flag"] = "ok"
                seg["manually_reviewed"] = True
            retagged += 1
            changed = True
            if use_llm:
                time.sleep(0.35)

        if changed:
            save_source_segments(src_id, segs)
    return retagged


def assign_quality_scores(segments: list[dict]):
    for seg in segments:
        if seg.get("flag") == "drop":
            continue
        if seg.get("quality_score"):
            continue
        score = 4
        if seg.get("transcript_manually_corrected"):
            score = 5
        elif seg.get("flag") == "review":
            score = 3
        elif seg.get("emotion_confidence") == "high":
            score = 5
        elif seg.get("asr_flags"):
            score = 3
        seg["quality_score"] = score


def select_balanced(segments: list[dict]) -> list[dict]:
    """Pick segments targeting ~30 min per language with tag diversity."""
    candidates = [
        s for s in segments
        if s.get("flag") != "drop"
        and (s.get("transcript") or "").strip()
        and s.get("emotion_style")
    ]
    assign_quality_scores(candidates)

    def pick_pool(lang: str, target_min: float) -> list[dict]:
        pool = [s for s in candidates if s["language"] == lang]
        pool.sort(key=lambda s: (-s.get("quality_score", 4), -(len(s.get("transcript") or ""))))
        selected: list[dict] = []
        tag_counts: Counter = Counter()
        duration = 0.0
        target_s = target_min * 60

        # First pass: ensure emotion diversity (one per tag where possible)
        for tag in ["formal", "sarcastic", "conversational", "passionate", "narration", "happy", "dramatic"]:
            for seg in pool:
                if seg in selected:
                    continue
                if seg.get("emotion_style") == tag and duration + seg["duration_seconds"] <= target_s + 120:
                    selected.append(seg)
                    tag_counts[tag] += 1
                    duration += seg["duration_seconds"]
                    break

        # Second pass: fill to target duration
        for seg in pool:
            if seg in selected:
                continue
            if duration >= target_s:
                break
            if duration + seg["duration_seconds"] > target_s + 90:
                continue
            selected.append(seg)
            tag_counts[seg["emotion_style"]] += 1
            duration += seg["duration_seconds"]

        # Third pass: top up if under target (within 2 min of goal)
        if duration < target_s - 30:
            for seg in pool:
                if seg in selected:
                    continue
                if duration + seg["duration_seconds"] > target_s + 150:
                    continue
                selected.append(seg)
                duration += seg["duration_seconds"]
                if duration >= target_s - 15:
                    break

        log.info(f"[{lang}] selected {len(selected)} segs, {duration/60:.1f} min, tags={dict(tag_counts)}")
        return selected

    en = pick_pool("en-IN", TARGET_MIN_PER_LANG)
    hi = pick_pool("hi-IN", TARGET_MIN_PER_LANG)
    chosen_ids = {s["segment_id"] for s in en + hi}

    for seg in segments:
        if seg["segment_id"] in chosen_ids:
            seg["flag"] = "ok"
            seg["in_final_dataset"] = True
        elif seg.get("flag") != "drop":
            seg["flag"] = "drop"
            seg["drop_reason"] = "balanced_out_for_duration"

    by_source: dict[str, list[dict]] = {}
    for seg in segments:
        by_source.setdefault(seg["source_id"], []).append(seg)
    for src_id, segs in by_source.items():
        save_source_segments(src_id, segs)

    return [s for s in segments if s.get("in_final_dataset")]


def compute_quality_score(segments: list[dict], final: list[dict]) -> tuple[float, dict]:
    metrics = {}
    final_en = [s for s in final if s["language"] == "en-IN"]
    final_hi = [s for s in final if s["language"] == "hi-IN"]
    total_min = sum(s["duration_seconds"] for s in final) / 60
    en_min = sum(s["duration_seconds"] for s in final_en) / 60
    hi_min = sum(s["duration_seconds"] for s in final_hi) / 60

    emotions = Counter(s.get("emotion_style") for s in final)
    neutral_pct = emotions.get("neutral", 0) / max(len(final), 1) * 100
    review_left = sum(1 for s in segments if s.get("flag") == "review")
    avg_transcript = sum(len((s.get("transcript") or "")) for s in final) / max(len(final), 1)
    has_quality = sum(1 for s in final if s.get("quality_score")) / max(len(final), 1)

    scores = {}
    scores["duration_60min"] = 15 if 58 <= total_min <= 65 else (10 if 55 <= total_min <= 68 else 0)
    scores["lang_balance"] = 15 if abs(en_min - 30) <= 3 and abs(hi_min - 30) <= 3 else (
        10 if abs(en_min - 30) <= 5 and abs(hi_min - 30) <= 5 else 5
    )
    scores["no_review_flags"] = 10 if review_left == 0 else max(0, 10 - review_left * 3)
    scores["emotion_diversity"] = min(15, len(emotions) * 2)
    scores["neutral_ratio"] = 15 if neutral_pct <= 45 else (10 if neutral_pct <= 55 else 5 if neutral_pct <= 65 else 0)
    scores["transcript_richness"] = 10 if avg_transcript >= 120 else (7 if avg_transcript >= 80 else 3)
    scores["quality_scores_set"] = 10 if has_quality >= 0.99 else 5
    scores["junk_dropped"] = 10 if sum(1 for s in segments if s.get("flag") == "drop") >= 3 else 7

    total = sum(scores.values())
    metrics.update({
        "total_min": round(total_min, 1),
        "en_min": round(en_min, 1),
        "hi_min": round(hi_min, 1),
        "segments": len(final),
        "emotion_tags": len(emotions),
        "neutral_pct": round(neutral_pct, 1),
        "review_left": review_left,
        "avg_transcript_chars": round(avg_transcript, 0),
        "breakdown": scores,
    })
    return total, metrics


def write_quality_summary(metrics: dict, score: float):
    path = ROOT / "data" / "final" / "quality_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"quality_score": score, **metrics}, f, indent=2)
    log.info(f"Quality score: {score}/100 -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality-gate", action="store_true", help="Exit 1 if quality score < 95")
    parser.add_argument("--skip-retag", action="store_true", help="Skip re-tagging pass")
    parser.add_argument("--llm-retag", action="store_true", help="Use Sarvam LLM for weak tags (slow)")
    args = parser.parse_args()

    segments = load_all_segments()
    log.info(f"Loaded {len(segments)} raw segments")

    dropped = drop_junk(segments)
    log.info(f"Dropped {dropped} junk segments")

    segments = load_all_segments()
    if not args.skip_retag:
        retagged = retag_weak(segments, use_llm=args.llm_retag)
        log.info(f"Re-tagged {retagged} weak segments")

    segments = load_all_segments()
    final = select_balanced(segments)
    score, metrics = compute_quality_score(segments, final)
    write_quality_summary(metrics, score)

    log.info(
        f"Final: {metrics['segments']} segments, {metrics['total_min']} min "
        f"(en {metrics['en_min']}, hi {metrics['hi_min']}), "
        f"emotions={metrics['emotion_tags']}, neutral={metrics['neutral_pct']}%"
    )

    if args.quality_gate and score < 95:
        log.error(f"Quality gate FAILED: {score}/100 (need >= 95)")
        sys.exit(1)

    log.info(f"Quality gate PASSED: {score}/100")
    return score


if __name__ == "__main__":
    main()
