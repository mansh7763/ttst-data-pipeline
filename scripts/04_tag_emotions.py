"""
04_tag_emotions.py
------------------
Tags each transcript segment with an emotion/style label using the
Sarvam Chat Completion API (sarvam-m model).

Usage (from project root):
    python scripts/04_tag_emotions.py [--src-id en_src_01] [--force]
"""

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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "logs" / "04_tag_emotions.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

(ROOT / "logs").mkdir(exist_ok=True)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
LLM_URL = "https://api.sarvam.ai/v1/chat/completions"
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
SOURCES_PATH = ROOT / "sources.json"

VALID_TAGS = {
    "neutral", "formal", "happy", "excited", "sad", "angry",
    "sarcastic", "narration", "conversational", "passionate",
    "dramatic", "whisper",
}

GENRE_HINTS = {
    "comedy": "This is from a comedy set — likely humorous, sarcastic, or animated.",
    "tedx": "This is from a TEDx talk — likely serious, reflective, or inspiring.",
    "podcast": "This is from a podcast/monologue — likely conversational or passionate.",
    "news": "This is from a news broadcast — likely neutral or formal.",
    "audiobook": "This is from an audiobook narration — likely narration style.",
}

SYSTEM_PROMPT = """You are an expert at analyzing speech emotion and style for TTS (Text-to-Speech) dataset curation.

Given a transcript from a speech segment, classify the primary emotion or speaking style.

Choose EXACTLY ONE tag from this list:
- neutral: Plain, flat delivery. No strong emotion.
- formal: Structured, authoritative, professional tone.
- happy: Warm, positive, cheerful.
- excited: High energy, enthusiastic, fast-paced.
- sad: Low energy, somber, melancholic.
- angry: Tense, raised intensity, confrontational.
- sarcastic: Ironic, dry, mocking tone.
- narration: Storytelling mode, measured pacing, character voices.
- conversational: Informal, natural everyday speech.
- passionate: Strong conviction, emotional intensity without anger.
- dramatic: Theatrical, expressive, performative.
- whisper: Soft, hushed, intimate delivery.

Respond ONLY with a JSON object — no extra text, no markdown, no explanation outside the JSON:
{
  "emotion_style": "<tag>",
  "confidence": "<high|medium|low>",
  "reasoning": "<1 sentence explaining your choice>"
}"""


def build_user_prompt(transcript: str, language: str, genre: str) -> str:
    genre_hint = GENRE_HINTS.get(genre, "")
    lang_label = "Indian English" if language == "en-IN" else "Hindi"
    return f"""Language: {lang_label}
Genre context: {genre_hint}

Transcript:
\"\"\"{transcript}\"\"\"

Classify the emotion/style of this speech segment."""


def genre_fallback(genre: str) -> dict:
    tag = {
        "comedy": "sarcastic",
        "tedx": "passionate",
        "podcast": "conversational",
        "news": "formal",
        "audiobook": "narration",
    }.get(genre, "neutral")
    return {
        "emotion_style": tag,
        "confidence": "medium",
        "reasoning": f"Genre-based fallback for {genre}.",
    }


def _fallback_tag(genre: str = "podcast") -> dict:
    return genre_fallback(genre)


def _strip_json_fence(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return raw


def extract_llm_text(message: dict) -> str:
    """Return assistant text; Sarvam-30B may put chain-of-thought in reasoning_content."""
    content = (message.get("content") or "").strip()
    if content:
        return _strip_json_fence(content)

    reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    if not reasoning:
        return ""

    # If the model ran out of tokens while "thinking", JSON may only appear in reasoning.
    matches = re.findall(r'\{[^{}]*"emotion_style"[^{}]*\}', reasoning, re.DOTALL)
    if matches:
        return matches[-1]
    return ""


def call_llm(transcript: str, language: str, genre: str, retries: int = 3) -> dict:
    if not SARVAM_API_KEY:
        raise EnvironmentError("SARVAM_API_KEY not set.")

    headers = {
        "Authorization": f"Bearer {SARVAM_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "sarvam-30b",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(transcript, language, genre)},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
        # Without this, sarvam-30b spends the whole budget on reasoning_content
        # and returns empty message.content (finish_reason=length).
        "reasoning_effort": None,
    }

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(LLM_URL, headers=headers, json=payload, timeout=60)

            if response.status_code == 200:
                data = response.json()
                choice = data["choices"][0]
                raw_text = extract_llm_text(choice["message"])

                if not raw_text:
                    fr = choice.get("finish_reason")
                    rc_len = len(choice["message"].get("reasoning_content") or "")
                    raise ValueError(
                        f"Empty LLM response content (finish_reason={fr}, reasoning_len={rc_len})"
                    )

                parsed = json.loads(raw_text)
                tag = parsed.get("emotion_style", "").lower().strip()
                if tag == "narrative":
                    tag = "narration"
                    parsed["emotion_style"] = tag
                if tag not in VALID_TAGS:
                    log.warning(f"LLM returned invalid tag '{tag}', using genre fallback")
                    return genre_fallback(genre)

                return parsed

            if response.status_code == 429:
                wait = 5 * attempt
                log.warning(f"Rate limited. Waiting {wait}s (attempt {attempt}/{retries})")
                time.sleep(wait)
            else:
                log.error(f"LLM API error {response.status_code}: {response.text[:200]}")
                if attempt == retries:
                    return _fallback_tag(genre)
                time.sleep(2)

        except json.JSONDecodeError as e:
            log.warning(f"Failed to parse LLM JSON response (attempt {attempt}): {e}")
            if attempt == retries:
                return _fallback_tag(genre)

        except Exception as e:
            log.error(f"LLM call error (attempt {attempt}): {e}")
            if attempt == retries:
                return _fallback_tag(genre)
            time.sleep(2)

    return _fallback_tag(genre)


def load_sources_by_id() -> dict:
    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = json.load(f)
    return {s["id"]: s for s in sources}


def tag_source(src_id: str, source_meta: dict, force: bool = False):
    meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
    if not meta_path.exists():
        log.error(f"[{src_id}] Segment file not found. Run 03_transcribe.py first.")
        return

    with open(meta_path, encoding="utf-8") as f:
        segments = json.load(f)

    genre = source_meta.get("genre", "podcast")
    language = source_meta.get("language", "en-IN")
    total = len(segments)

    already_tagged = sum(1 for s in segments if s.get("emotion_style") is not None and not force)
    log.info(f"[{src_id}] {total} segments, {already_tagged} already tagged")

    for i, seg in enumerate(segments):
        seg_id = seg["segment_id"]

        if seg.get("emotion_style") is not None and not force:
            continue

        transcript = seg.get("transcript", "")

        if not transcript or len(transcript.strip()) < 10:
            seg["emotion_style"] = None
            seg["emotion_confidence"] = "low"
            seg["emotion_reasoning"] = "Empty or too-short transcript — skipped."
            log.info(f"[{seg_id}] Skipped (empty transcript)")
            continue

        log.info(f"[{seg_id}] ({i+1}/{total}) Tagging...")

        result = call_llm(transcript, language, genre)

        seg["emotion_style"] = result.get("emotion_style", "neutral")
        seg["emotion_confidence"] = result.get("confidence", "low")
        seg["emotion_reasoning"] = result.get("reasoning", "")

        log.info(
            f"[{seg_id}] -> {seg['emotion_style']} ({seg['emotion_confidence']}) | "
            f"{seg['emotion_reasoning']}"
        )

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

        time.sleep(0.5)

    tags = [s["emotion_style"] for s in segments if s.get("emotion_style")]
    dist = Counter(tags)
    log.info(f"[{src_id}] Emotion distribution: {dict(dist.most_common())}")


def print_global_distribution(source_ids: list[str]):
    all_tags = []
    for src_id in source_ids:
        meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
        if not meta_path.exists():
            continue
        with open(meta_path, encoding="utf-8") as f:
            segs = json.load(f)
        all_tags.extend(s["emotion_style"] for s in segs if s.get("emotion_style"))

    dist = Counter(all_tags)
    log.info("=" * 50)
    log.info("Global emotion distribution:")
    for tag, count in dist.most_common():
        bar = "#" * count
        log.info(f"  {tag:20s} {count:3d}  {bar}")


def main():
    parser = argparse.ArgumentParser(description="Tag segments with emotion/style via Sarvam LLM")
    parser.add_argument("--src-id", help="Process only this source ID", default=None)
    parser.add_argument("--force", action="store_true", help="Re-tag even if already done")
    args = parser.parse_args()

    if not SARVAM_API_KEY:
        log.error("SARVAM_API_KEY not set. Check your .env file.")
        sys.exit(1)

    sources_by_id = load_sources_by_id()

    if args.src_id:
        if args.src_id not in sources_by_id:
            log.error(f"Source ID '{args.src_id}' not found in sources.json")
            sys.exit(1)
        sources_by_id = {args.src_id: sources_by_id[args.src_id]}

    for src_id, source_meta in sources_by_id.items():
        tag_source(src_id, source_meta, force=args.force)

    print_global_distribution(list(sources_by_id.keys()))


if __name__ == "__main__":
    main()
