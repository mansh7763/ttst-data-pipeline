"""
01_download.py
--------------
Downloads YouTube videos as audio and converts to 16kHz mono WAV.
Uses yt-dlp for downloading and ffmpeg for conversion.

Usage (from project root):
    python scripts/01_download.py --sources sources.json
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_audio"
LOG_DIR = ROOT / "logs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "01_download.log"),
    ],
)
log = logging.getLogger(__name__)

RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)


def download_audio(source: dict) -> Path | None:
    """Download audio from YouTube URL using yt-dlp."""
    url = source["url"]
    src_id = source["id"]
    out_path = RAW_DIR / f"{src_id}.wav"

    if out_path.exists():
        log.info(f"[{src_id}] Already downloaded, skipping: {out_path}")
        return out_path

    if "REPLACE_WITH_YOUTUBE_URL" in url:
        log.warning(f"[{src_id}] URL not set in sources.json — skipping.")
        return None

    clip_start = source.get("clip_start_seconds")
    clip_end = source.get("clip_end_seconds")
    if clip_start is not None and clip_end is not None:
        log.info(f"[{src_id}] Downloading clip {clip_start}s–{clip_end}s from: {url}")
    else:
        log.info(f"[{src_id}] Downloading: {url}")

    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "wav",
        "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
        "--output", str(RAW_DIR / f"{src_id}.%(ext)s"),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
    ]

    if clip_start is not None and clip_end is not None:
        def _fmt_ts(seconds: int) -> str:
            seconds = int(seconds)
            hours, rem = divmod(seconds, 3600)
            minutes, secs = divmod(rem, 60)
            return f"{hours}:{minutes:02d}:{secs:02d}"

        section = f"*{_fmt_ts(clip_start)}-{_fmt_ts(clip_end)}"
        cmd.extend(["--download-sections", section])

    cmd.append(url)

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            log.error(f"[{src_id}] yt-dlp failed:\n{result.stderr}")
            return None

        if out_path.exists():
            size_mb = out_path.stat().st_size / (1024 * 1024)
            log.info(f"[{src_id}] Downloaded successfully: {out_path} ({size_mb:.1f} MB)")
            return out_path

        log.error(f"[{src_id}] Expected output file not found: {out_path}")
        return None

    except subprocess.TimeoutExpired:
        log.error(f"[{src_id}] Download timed out after 10 minutes.")
        return None
    except FileNotFoundError:
        log.error("yt-dlp not found. Install with: pip install yt-dlp")
        return None


def verify_audio(path: Path, src_id: str) -> bool:
    """Quick sanity check on downloaded audio using ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)
        stream = info["streams"][0]

        sample_rate = int(stream.get("sample_rate", 0))
        channels = int(stream.get("channels", 0))
        duration = float(stream.get("duration", 0))

        if sample_rate != 16000:
            log.warning(f"[{src_id}] Sample rate is {sample_rate}Hz, expected 16000Hz")
        if channels != 1:
            log.warning(f"[{src_id}] {channels} channels found, expected mono (1)")
        if duration < 60:
            log.warning(f"[{src_id}] Audio is only {duration:.1f}s — very short")

        log.info(f"[{src_id}] Audio verified: {duration:.1f}s, {sample_rate}Hz, {channels}ch")
        return True

    except Exception as e:
        log.warning(f"[{src_id}] Could not verify audio: {e}")
        return True


def main():
    parser = argparse.ArgumentParser(description="Download YouTube audio sources")
    parser.add_argument("--sources", default=str(ROOT / "sources.json"))
    parser.add_argument("--language", help="Filter by language (e.g. en-IN or hi-IN)", default=None)
    parser.add_argument("--src-id", help="Process only this source id", default=None)
    args = parser.parse_args()

    with open(args.sources, encoding="utf-8") as f:
        sources = json.load(f)

    if args.language:
        sources = [s for s in sources if s["language"] == args.language]
        log.info(f"Filtered to {len(sources)} sources for language: {args.language}")

    if getattr(args, "src_id", None):
        sources = [s for s in sources if s["id"] == args.src_id]
        if not sources:
            log.error(f"No source found with id: {args.src_id}")
            sys.exit(1)
        log.info(f"Filtered to source id: {args.src_id}")

    log.info(f"Starting download of {len(sources)} source(s)...")

    results = {"success": [], "failed": [], "skipped": []}

    for source in sources:
        src_id = source["id"]

        if "REPLACE_WITH_YOUTUBE_URL" in source["url"]:
            results["skipped"].append(src_id)
            continue

        path = download_audio(source)
        if path:
            verify_audio(path, src_id)
            results["success"].append(src_id)
        else:
            results["failed"].append(src_id)

    log.info("=" * 50)
    log.info("Download complete.")
    log.info(f"  Success : {len(results['success'])} — {results['success']}")
    log.info(f"  Failed  : {len(results['failed'])} — {results['failed']}")
    log.info(f"  Skipped : {len(results['skipped'])} (URL not set)")


if __name__ == "__main__":
    main()
