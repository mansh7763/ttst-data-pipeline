---
license: apache-2.0
task_categories:
- text-to-speech
language:
- en
- hi
tags:
- tts
- indian-english
- hindi
- sarvam
- emotion
size_categories:
- 100<n<1K
---

# Indian English + Hindi TTS Training Dataset

Curated **single-speaker** speech dataset for TTS training, built for the Sarvam AI internship assignment.

## Overview

| | |
|---|---|
| **Total duration** | 60.1 minutes |
| **Languages** | Indian English (`en-IN`) + Hindi (`hi-IN`) |
| **Segments** | 148 |
| **Sample rate** | 16 kHz mono WAV |
| **ASR** | Sarvam `saaras:v3` |
| **Emotion/style** | Sarvam `sarvam-30b` + curation |

## Schema

| Column | Description |
|--------|-------------|
| `audio` | WAV segment (16 kHz mono) |
| `transcript` | Sarvam ASR transcript, quality-checked |
| `language` | `en-IN` or `hi-IN` |
| `duration_seconds` | Segment length |
| `emotion_style` | Primary emotion/style tag |
| `emotion_confidence` | `high` / `medium` / `low` |
| `source_url` | YouTube source |
| `source_title` | Video title |
| `genre` | tedx / comedy / podcast / news / audiobook |
| `quality_score` | Manual rating 1-5 |
| `segment_id` | Unique ID |

## Emotion tags used

`conversational` · `sarcastic` · `formal` · `narration` · `passionate` · `happy` · `sad` · `excited` · `neutral` · `angry` · `dramatic` · `whisper`

## Usage

```python
from datasets import load_dataset

ds = load_dataset("abhiyanta/tts-indian-dataset")
sample = ds["train"][0]
print(sample["transcript"], sample["emotion_style"])
```

## Source genres

- TEDx personal talk (Indian English)
- Stand-up comedy (en-IN + hi-IN)
- Solo monologue / motivational (en-IN + hi-IN)
- News editorial (WION + Ravish Kumar)
- Hindi literary narration (Premchand)

## Pipeline

Built with an open-source 8-stage pipeline: YouTube download -> VAD segmentation -> Sarvam ASR -> LLM tagging -> automated curation -> HuggingFace export.

## Citation

If you use this dataset, please link to the HuggingFace repo and credit Sarvam AI APIs used in construction.
