# TTS Training Dataset Pipeline

### Sarvam AI Internship Assignment

A pipeline to create a high-quality TTS training dataset of 60 minutes — 30 min Indian English + 30 min Hindi — sourced from YouTube, transcribed via Sarvam ASR, tagged with emotion/style labels, and published to HuggingFace.

---

## Repo Structure

```
tts-dataset-pipeline/
├── scripts/
│   ├── 01_download.py
│   ├── 02_segment.py
│   ├── 03_transcribe.py
│   ├── 04_tag_emotions.py
│   ├── 05_quality_check.py
│   ├── 06_push_to_hf.py
│   ├── 07_generate_report.py
│   ├── 08_auto_curate.py
│   └── 09_validate.py
├── report/
│   └── TTS_Dataset_Report.pdf
├── SUBMISSION.md
├── data/
│   ├── raw_audio/              # Downloaded full-length audio files
│   ├── segments/               # Split audio segments (WAV, 16kHz mono)
│   ├── transcripts/            # JSON transcripts per segment
│   └── final/                  # Final curated metadata JSONL
├── logs/                       # Pipeline run logs
├── sources.json                # YouTube URLs + metadata for all source videos
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

```bash
# 1. Clone repo
git clone https://github.com/mansh7763/ttst-data-pipeline
cd ttst-data-pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install ffmpeg (required for audio processing)
# Ubuntu/Debian:
sudo apt install ffmpeg
# macOS:
brew install ffmpeg
# Windows (winget):
winget install Gyan.FFmpeg

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your keys
```

---

## Environment Variables

```
SARVAM_API_KEY=your_sarvam_api_key_here
HF_TOKEN=your_huggingface_write_token_here
HF_DATASET_REPO=your_hf_username/tts-indian-dataset
```

Get a Sarvam API key at [dashboard.sarvam.ai](https://dashboard.sarvam.ai).

---

## Source Videos

Each entry in `sources.json` has a `recommended_url` field with a curated pick. Copy it into `url` (replace `REPLACE_WITH_YOUTUBE_URL`) before running the pipeline, or paste your own URLs if you prefer different sources.

**Selection criteria:**

- Single dominant speaker throughout
- No background music
- Clean studio/stage audio
- Emotional/stylistic range across the video
- Indian English or Hindi (minimal code-switching within one segment)

---

## Pipeline — Run Order

Run all commands from the **project root**:

```bash
# Step 0: Fill in YouTube URLs in sources.json (see recommended_url for each entry)

# Step 1: Download YouTube videos as audio
python scripts/01_download.py --sources sources.json

# Step 2: Segment into 15-30s chunks using Voice Activity Detection
python scripts/02_segment.py

# Step 3: Transcribe all segments via Sarvam ASR
python scripts/03_transcribe.py

# Step 4: Tag emotion/style via Sarvam LLM
python scripts/04_tag_emotions.py

# Step 5: Quality check — flags bad segments, prompts manual review
python scripts/05_quality_check.py --report
python scripts/05_quality_check.py --review

# Step 7: Automated curation (drop junk, re-tag, balance languages)
python scripts/08_auto_curate.py --quality-gate

# Step 8: Export final stats + metadata
python scripts/05_quality_check.py --stats

# Step 9: Validate — audio quality metrics, emotion audit, train/val split, secondary emotions
python scripts/09_validate.py

# Step 10: Push to HuggingFace (includes validation fields + split)
python scripts/06_push_to_hf.py

# Step 11: Generate PDF report
python scripts/07_generate_report.py
```

---

## Dataset Schema

| Column               | Type   | Description                                |
| -------------------- | ------ | ------------------------------------------ |
| `audio`              | Audio  | WAV segment, 16kHz mono                    |
| `transcript`         | string | Sarvam ASR transcript (manually reviewed)  |
| `language`           | string | `en-IN` or `hi-IN`                         |
| `duration_seconds`   | float  | Segment length                             |
| `emotion_style`      | string | Primary emotion/style tag                  |
| `emotion_confidence` | string | `high` / `medium` / `low`                  |
| `source_url`         | string | YouTube source URL                         |
| `source_title`       | string | Video title                                |
| `genre`              | string | comedy / tedx / podcast / news / audiobook |
| `quality_score`      | int    | Manual rating 1–5                          |
| `segment_id`         | string | Unique ID e.g. `en01_001`                  |
| `split`              | string | `train` or `validation` (80/20 stratified) |
| `secondary_emotion`  | string | Second-best tag for medium-confidence segs |
| `snr_db`             | float  | Signal-to-noise ratio (dB)                 |
| `silence_ratio`      | float  | Fraction of silent frames                  |
| `clipping_ratio`     | float  | Fraction of clipped samples                |
| `audio_quality_score`| int    | Heuristic 1–5 score from audio metrics     |

---

## Emotion Tags Used

`neutral` · `formal` · `happy` · `excited` · `sad` · `angry` · `sarcastic` · `narration` · `conversational` · `passionate` · `dramatic` · `whisper`

---

## HuggingFace Dataset

Dataset: [abhiyanta/tts-indian-dataset](https://huggingface.co/datasets/abhiyanta/tts-indian-dataset)

---

## Submission Report (PDF)

Generate after running the pipeline:

```bash
python scripts/07_generate_report.py
```

Output: `report/TTS_Dataset_Report.pdf` — covers pipeline design, quality iterations, what worked/didn't, and observations (required by the assignment).

---

## Submission Checklist

1. Public HuggingFace dataset URL
2. Public GitHub repo with all scripts
3. PDF report (`report/TTS_Dataset_Report.pdf`)
4. Google Form: https://forms.gle/bGwhWXZ4eKNKTvMx9

1. **Listen** to 10–15 random segments after transcription — ASR errors on names and English loanwords in Hindi are common.
2. **Drop** segments with audience laughter dominating the clip, or overlapping speakers.
3. Use `clip_start_seconds` / `clip_end_seconds` in `sources.json` to restrict long videos to the most speech-dense section.
4. Aim for **~30 min per language** after dropping bad segments; download more source audio if you fall short.
5. Run `09_validate.py` before uploading — it adds audio quality metrics, an emotion consistency audit, and secondary emotion tags for ambiguous segments.
