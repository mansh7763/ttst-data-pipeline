"""
06_push_to_hf.py
----------------
Builds a HuggingFace dataset from curated segment metadata and uploads it.

Run 05_quality_check.py --stats first to export data/final/dataset_metadata.jsonl.

Usage (from project root):
    python scripts/06_push_to_hf.py [--dry-run]
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "logs" / "06_push_to_hf.log"),
    ],
)
log = logging.getLogger(__name__)

(ROOT / "logs").mkdir(exist_ok=True)

HF_TOKEN = os.getenv("HF_TOKEN")
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO")
FINAL_JSONL = ROOT / "data" / "final" / "dataset_metadata.jsonl"


def load_final_records() -> list[dict]:
    if not FINAL_JSONL.exists():
        log.error(f"{FINAL_JSONL} not found. Run: python scripts/05_quality_check.py --stats")
        sys.exit(1)

    records = []
    with open(FINAL_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_audio_array(path: Path) -> dict:
    """Load WAV as HF Audio dict. File paths trigger torchcodec; arrays do not."""
    import numpy as np
    import soundfile as sf

    array, sr = sf.read(str(path), dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    return {"array": np.asarray(array, dtype=np.float32), "sampling_rate": int(sr)}


def build_dataset(records: list[dict]):
    from datasets import Dataset, DatasetDict, Features, Value, Audio

    rows = []
    for rec in records:
        audio_path = ROOT / rec["audio_path"]
        if not audio_path.exists():
            log.warning(f"Skipping missing audio: {audio_path}")
            continue

        rows.append({
            "audio": load_audio_array(audio_path),
            "transcript": rec["transcript"],
            "language": rec["language"],
            "duration_seconds": float(rec["duration_seconds"]),
            "emotion_style": rec["emotion_style"],
            "emotion_confidence": rec.get("emotion_confidence", "medium"),
            "source_url": rec.get("source_url", ""),
            "source_title": rec.get("source_title", ""),
            "genre": rec.get("genre", ""),
            "quality_score": int(rec.get("quality_score") or 4),
            "segment_id": rec["segment_id"],
            "split": rec.get("split", "train"),
            # audio quality fields (added by 09_validate.py)
            "snr_db": float(rec["snr_db"]) if rec.get("snr_db") is not None else -1.0,
            "silence_ratio": float(rec["silence_ratio"]) if rec.get("silence_ratio") is not None else -1.0,
            "clipping_ratio": float(rec["clipping_ratio"]) if rec.get("clipping_ratio") is not None else -1.0,
            "audio_quality_score": int(rec["audio_quality_score"]) if rec.get("audio_quality_score") is not None else 3,
            "secondary_emotion": rec.get("secondary_emotion") or "",
        })

    if not rows:
        log.error("No valid rows to upload.")
        sys.exit(1)

    features = Features({
        "audio": Audio(sampling_rate=16000),
        "transcript": Value("string"),
        "language": Value("string"),
        "duration_seconds": Value("float32"),
        "emotion_style": Value("string"),
        "emotion_confidence": Value("string"),
        "source_url": Value("string"),
        "source_title": Value("string"),
        "genre": Value("string"),
        "quality_score": Value("int32"),
        "segment_id": Value("string"),
        "split": Value("string"),
        "snr_db": Value("float32"),
        "silence_ratio": Value("float32"),
        "clipping_ratio": Value("float32"),
                    "audio_quality_score": Value("int32"),
                    "secondary_emotion": Value("string"),
                })

    full = Dataset.from_list(rows, features=features)

    # create named splits if the split field was assigned by 09_validate.py
    splits_present = set(r.get("split", "train") for r in rows)
    if "validation" in splits_present:
        train_ds = full.filter(lambda x: x["split"] == "train")
        val_ds   = full.filter(lambda x: x["split"] == "validation")
        log.info(f"Dataset splits: train={len(train_ds)}, validation={len(val_ds)}")
        return DatasetDict({"train": train_ds, "validation": val_ds})

    return DatasetDict({"train": full})


def main():
    parser = argparse.ArgumentParser(description="Push curated dataset to HuggingFace Hub")
    parser.add_argument("--dry-run", action="store_true", help="Build dataset locally without uploading")
    parser.add_argument("--repo", default=HF_DATASET_REPO, help="HF dataset repo id (user/dataset-name)")
    args = parser.parse_args()

    records = load_final_records()
    log.info(f"Loaded {len(records)} records from {FINAL_JSONL}")

    dataset_dict = build_dataset(records)
    train = dataset_dict["train"]
    log.info(f"Built dataset with {len(train)} train rows")
    if "validation" in dataset_dict:
        log.info(f"Validation split: {len(dataset_dict['validation'])} rows")

    en_count = sum(1 for r in train if r["language"] == "en-IN")
    hi_count = sum(1 for r in train if r["language"] == "hi-IN")
    total_min = sum(r["duration_seconds"] for r in train) / 60
    log.info(f"Languages: en-IN={en_count}, hi-IN={hi_count}, total={total_min:.1f} min")

    if args.dry_run:
        preview = ROOT / "data" / "final" / "hf_preview.json"
        with open(preview, "w", encoding="utf-8") as f:
            json.dump(train[:3], f, ensure_ascii=False, indent=2, default=str)
        log.info(f"Dry run complete. Preview saved to {preview}")
        return

    if not HF_TOKEN:
        log.error("HF_TOKEN not set. Add it to your .env file.")
        sys.exit(1)

    if not args.repo:
        log.error("HF_DATASET_REPO not set. Pass --repo or set it in .env")
        sys.exit(1)

    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    log.info(f"Ensuring dataset repo exists: {args.repo}")
    api.create_repo(
        repo_id=args.repo,
        repo_type="dataset",
        exist_ok=True,
        private=False,
    )

    log.info(f"Uploading to https://huggingface.co/datasets/{args.repo} ...")
    train.push_to_hub(
        args.repo,
        token=HF_TOKEN,
        commit_message="Upload TTS training dataset (Indian English + Hindi)",
    )

    card_path = ROOT / "data" / "final" / "README.md"
    if card_path.exists():
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=args.repo,
            repo_type="dataset",
        )

    log.info("Upload complete.")
    log.info(f"Dataset URL: https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
