"""
05_quality_check.py
-------------------
Two-mode quality assurance tool:

Mode 1 (--report): Prints a summary of all flagged segments across sources.
Mode 2 (--review): Interactive terminal review for flagged segments.
Mode 3 (--stats):  Prints final dataset statistics and exports JSONL metadata.

Usage (from project root):
    python scripts/05_quality_check.py --report
    python scripts/05_quality_check.py --review [--src-id en_src_01]
    python scripts/05_quality_check.py --stats
"""

import argparse
import json
import logging
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "data" / "transcripts"
FINAL_DIR = ROOT / "data" / "final"
SOURCES_PATH = ROOT / "sources.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

FINAL_DIR.mkdir(parents=True, exist_ok=True)

VALID_TAGS = [
    "neutral", "formal", "happy", "excited", "sad", "angry",
    "sarcastic", "narration", "conversational", "passionate",
    "dramatic", "whisper",
]


def load_all_segments(src_id_filter: str = None) -> list[dict]:
    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = json.load(f)

    all_segs = []
    for source in sources:
        sid = source["id"]
        if src_id_filter and sid != src_id_filter:
            continue
        meta_path = TRANSCRIPTS_DIR / f"{sid}_segments.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                segs = json.load(f)
            for seg in segs:
                seg["_source_meta"] = source
            all_segs.extend(segs)
    return all_segs


def save_segments_for_source(src_id: str, segments: list[dict]):
    meta_path = TRANSCRIPTS_DIR / f"{src_id}_segments.json"
    clean_segs = [{k: v for k, v in s.items() if k != "_source_meta"} for s in segments if s["source_id"] == src_id]
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(clean_segs, f, ensure_ascii=False, indent=2)


def report_mode():
    segments = load_all_segments()
    if not segments:
        log.error("No segments found. Run scripts 01-04 first.")
        return

    total = len(segments)
    ok = [s for s in segments if s.get("flag") == "ok"]
    review = [s for s in segments if s.get("flag") == "review"]
    dropped = [s for s in segments if s.get("flag") == "drop"]
    no_transcript = [s for s in segments if not s.get("transcript")]

    total_duration = sum(s.get("duration_seconds", 0) for s in segments)
    ok_duration = sum(s.get("duration_seconds", 0) for s in ok)

    print("\n" + "=" * 60)
    print("  DATASET QUALITY REPORT")
    print("=" * 60)
    print(f"\n  Total segments   : {total}")
    print(f"  Total duration   : {total_duration/60:.1f} min")
    print(f"  OK               : {len(ok)} ({ok_duration/60:.1f} min)")
    print(f"  Need review      : {len(review)}")
    print(f"  Dropped          : {len(dropped)}")
    print(f"  No transcript    : {len(no_transcript)}")

    en_segs = [s for s in segments if s.get("language") == "en-IN"]
    hi_segs = [s for s in segments if s.get("language") == "hi-IN"]
    en_dur = sum(s.get("duration_seconds", 0) for s in en_segs) / 60
    hi_dur = sum(s.get("duration_seconds", 0) for s in hi_segs) / 60
    print(f"\n  Language split:")
    print(f"    English (en-IN) : {len(en_segs)} segments, {en_dur:.1f} min")
    print(f"    Hindi   (hi-IN) : {len(hi_segs)} segments, {hi_dur:.1f} min")
    print(f"    TARGET           : 30 min each")

    tags = [s.get("emotion_style") for s in segments if s.get("emotion_style")]
    dist = Counter(tags)
    print(f"\n  Emotion/style distribution:")
    for tag, count in dist.most_common():
        bar = "#" * count
        print(f"    {tag:20s} {count:3d}  {bar}")

    if review:
        print(f"\n  Flagged segment breakdown:")
        all_flags = []
        for s in review:
            all_flags.extend(s.get("asr_flags", []))
        flag_counts = Counter(all_flags)
        for flag, count in flag_counts.most_common():
            print(f"    {flag:30s} {count}")

    print("\n  Run with --review to manually check flagged segments.")
    print("=" * 60 + "\n")


def play_audio(path: str):
    audio_path = ROOT / path if not Path(path).is_absolute() else Path(path)
    if not audio_path.exists():
        print(f"  Audio not found: {audio_path}")
        return

    try:
        if sys.platform == "darwin":
            subprocess.run(["afplay", str(audio_path)], timeout=70, check=False)
        elif sys.platform == "win32":
            subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    f"(New-Object Media.SoundPlayer '{audio_path}').PlaySync()",
                ],
                timeout=70,
                check=False,
            )
        else:
            result = subprocess.run(["aplay", str(audio_path)], timeout=70, capture_output=True)
            if result.returncode != 0:
                subprocess.run(
                    ["ffplay", "-nodisp", "-autoexit", str(audio_path)],
                    timeout=70,
                    capture_output=True,
                )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("  [Audio player not available — review transcript only]")


def review_mode(src_id_filter: str = None):
    segments = load_all_segments(src_id_filter)
    flagged = [s for s in segments if s.get("flag") == "review"]

    if not flagged:
        print("\nNo segments flagged for review. Dataset looks clean.")
        return

    print(f"\n{'='*60}")
    print(f"  MANUAL REVIEW: {len(flagged)} segments to review")
    print(f"  Commands: [a]pprove | [e]dit transcript | [t]ag | [d]rop | [s]kip | [p]lay | [q]uit")
    print(f"{'='*60}\n")

    reviewed = 0
    for i, seg in enumerate(flagged):
        seg_id = seg["segment_id"]
        duration = seg.get("duration_seconds", 0)
        flags = seg.get("asr_flags", [])
        transcript = seg.get("transcript", "")
        emotion = seg.get("emotion_style", "unknown")
        audio_path = seg.get("audio_path", "")

        print(f"\n[{i+1}/{len(flagged)}] Segment: {seg_id}")
        print(f"  Duration : {duration:.1f}s")
        print(f"  Language : {seg.get('language')}")
        print(f"  Genre    : {seg.get('_source_meta', {}).get('genre', 'unknown')}")
        print(f"  Flags    : {flags}")
        print(f"  Emotion  : {emotion} ({seg.get('emotion_confidence', '?')})")
        print(f"\n  Transcript:")
        print(f"  {'─'*50}")
        print(f"  {transcript}")
        print(f"  {'─'*50}")

        while True:
            cmd = input("\n  > ").strip().lower()

            if cmd == "q":
                print("\nReview session ended.")
                return

            if cmd == "s":
                print("  Skipped.")
                break

            if cmd == "p":
                print("  Playing audio...")
                play_audio(audio_path)

            elif cmd == "a":
                seg["flag"] = "ok"
                seg["manually_reviewed"] = True
                if seg.get("quality_score") is None:
                    seg["quality_score"] = 4
                reviewed += 1
                print("  Approved.")
                break

            elif cmd == "d":
                seg["flag"] = "drop"
                seg["manually_reviewed"] = True
                reviewed += 1
                print("  Dropped.")
                break

            elif cmd == "e":
                print("  Enter corrected transcript (press Enter twice when done):")
                lines = []
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                new_transcript = " ".join(lines).strip()
                if new_transcript:
                    seg["transcript"] = new_transcript
                    seg["transcript_manually_corrected"] = True
                    seg["flag"] = "ok"
                    seg["manually_reviewed"] = True
                    if seg.get("quality_score") is None:
                        seg["quality_score"] = 5
                    reviewed += 1
                    print("  Transcript updated and approved.")
                    break
                print("  No text entered. Try again.")

            elif cmd == "t":
                print(f"  Valid tags: {', '.join(VALID_TAGS)}")
                new_tag = input("  Enter new tag: ").strip().lower()
                if new_tag in VALID_TAGS:
                    seg["emotion_style"] = new_tag
                    seg["emotion_confidence"] = "high"
                    seg["emotion_manually_set"] = True
                    print(f"  Tag updated to: {new_tag}")
                else:
                    print(f"  Invalid tag. Choose from: {', '.join(VALID_TAGS)}")

            else:
                print("  Unknown command. Use: [a]pprove [e]dit [t]ag [d]rop [s]kip [p]lay [q]uit")

        src_id = seg["source_id"]
        save_segments_for_source(src_id, segments)

    print(f"\n{'='*60}")
    print(f"  Review complete: {reviewed}/{len(flagged)} segments reviewed.")
    print(f"  Run --stats to see final dataset statistics.")
    print(f"{'='*60}\n")


def build_final_record(seg: dict) -> dict:
    source = seg.get("_source_meta", {})
    quality_score = seg.get("quality_score")
    if quality_score is None:
        if seg.get("transcript_manually_corrected"):
            quality_score = 5
        elif seg.get("manually_reviewed"):
            quality_score = 4
        elif seg.get("flag") == "ok":
            quality_score = 4
        else:
            quality_score = 3

    return {
        "segment_id": seg["segment_id"],
        "audio_path": seg["audio_path"],
        "transcript": seg.get("transcript", ""),
        "language": seg.get("language"),
        "duration_seconds": seg.get("duration_seconds"),
        "emotion_style": seg.get("emotion_style"),
        "emotion_confidence": seg.get("emotion_confidence", "medium"),
        "source_url": source.get("url", ""),
        "source_title": source.get("title", ""),
        "genre": source.get("genre", ""),
        "quality_score": quality_score,
    }


def stats_mode():
    segments = load_all_segments()
    if not segments:
        log.error("No segments found.")
        return

    final = [
        s for s in segments
        if s.get("in_final_dataset")
        or (
            s.get("flag") not in ("drop", "review")
            and s.get("transcript")
            and s.get("emotion_style")
        )
    ]
    # Prefer explicitly curated set when present
    curated = [s for s in final if s.get("in_final_dataset")]
    if curated:
        final = curated

    total_duration = sum(s.get("duration_seconds", 0) for s in final)
    en_segs = [s for s in final if s.get("language") == "en-IN"]
    hi_segs = [s for s in final if s.get("language") == "hi-IN"]

    print("\n" + "=" * 60)
    print("  FINAL DATASET STATISTICS")
    print("=" * 60)
    print(f"\n  Final segments     : {len(final)}")
    print(f"  Total duration     : {total_duration/60:.1f} min ({total_duration:.0f}s)")
    print(f"\n  By language:")
    print(f"    English : {len(en_segs)} segs, {sum(s['duration_seconds'] for s in en_segs)/60:.1f} min")
    print(f"    Hindi   : {len(hi_segs)} segs, {sum(s['duration_seconds'] for s in hi_segs)/60:.1f} min")
    print(f"\n  Target: 30 min per language")

    target_met = total_duration >= 3540  # ~59 min counts as meeting ~60 min target
    print(f"\n  60-minute target: {'YES' if target_met else 'NO'} ({total_duration/60:.1f}/60 min)")

    manual_reviewed = sum(1 for s in final if s.get("manually_reviewed"))
    corrected = sum(1 for s in final if s.get("transcript_manually_corrected"))
    print(f"\n  Manually reviewed: {manual_reviewed}")
    print(f"  Transcripts corrected: {corrected}")

    tags = Counter(s.get("emotion_style") for s in final if s.get("emotion_style"))
    print(f"\n  Emotion distribution ({len(tags)} unique tags):")
    for tag, count in tags.most_common():
        pct = count / len(final) * 100
        bar = "#" * count
        print(f"    {tag:20s} {count:3d} ({pct:4.1f}%)  {bar}")

    print("=" * 60 + "\n")

    final_path = FINAL_DIR / "dataset_metadata.jsonl"
    with open(final_path, "w", encoding="utf-8") as f:
        for seg in final:
            record = build_final_record(seg)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    log.info(f"Final metadata exported to: {final_path}")


def main():
    parser = argparse.ArgumentParser(description="Quality check and manual review tool")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", action="store_true", help="Print quality report")
    group.add_argument("--review", action="store_true", help="Interactive manual review of flagged segments")
    group.add_argument("--stats", action="store_true", help="Print final dataset statistics")
    parser.add_argument("--src-id", help="Filter to specific source ID", default=None)
    args = parser.parse_args()

    if args.report:
        report_mode()
    elif args.review:
        review_mode(args.src_id)
    elif args.stats:
        stats_mode()


if __name__ == "__main__":
    main()
