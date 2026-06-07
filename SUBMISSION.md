# Sarvam AI TTS Assignment — Submission Package

---

## Deliverables

| Item                    | Link / Path                                                         |
| ----------------------- | ------------------------------------------------------------------- |
| **HuggingFace dataset** | https://huggingface.co/datasets/abhiyanta/tts-indian-dataset        |
| **PDF report**          | `report/TTS_Dataset_Report.pdf`                                     |
| **Submission form**     | https://forms.gle/bGwhWXZ4eKNKTvMx9                                 |
| **GitHub**              | https://github.com/mansh7763/ttst-data-pipeline                     |

---

## Final dataset

| Metric              | Value                                    |
| ------------------- | ---------------------------------------- |
| **Total duration**  | **60.3 min**                             |
| **English (en-IN)** | **76 segments · 30.1 min**               |
| **Hindi (hi-IN)**   | **75 segments · 30.2 min**               |
| **Segments**        | **151 (train 121 · val 30)**             |
| **Emotion tags**    | **9 unique** (neutral < 3%)              |
| **Secondary tags**  | **27 medium-confidence segments dual-tagged** |
| **ASR**             | Sarvam `saaras:v3`                       |
| **Emotion/style**   | Sarvam `sarvam-30b` + genre curation     |

### Emotion mix

conversational · sarcastic · formal · narration · passionate · happy · sad · excited · neutral

### Validation

| Check | Result |
| --- | --- |
| Emotion audit (10% re-tag sample) | 50% overall · **88% on non-comedy** |
| Mean SNR | 13.6 dB (YouTube-sourced; typical range 8–25 dB) |
| Audio quality score dist. | 4★ × 18 · 3★ × 58 · 2★ × 69 · 1★ × 6 |
| Train / validation split | 80 / 20, stratified by language |

> The 50% overall emotion agreement is driven by 6 Trevor Noah comedy segments
> where "sarcastic" and "conversational" are genuinely ambiguous in text-only
> annotation (LLM cannot hear tone). Narration, formal, and conversational tags
> agree at 88%+. All ambiguous segments received a `secondary_emotion` dual-tag.

---

## Sources

| ID | Language | Genre | Title |
| --- | --- | --- | --- |
| en_src_01 | en-IN | monologue | Shashi Tharoor at Oxford Union |
| en_src_02 | en-IN | comedy | Trevor Noah — How NOT To Order At An Indian Restaurant |
| en_src_03 | en-IN | tedx | Shashi Tharoor — TEDxGateway |
| en_src_04 | en-IN | audiobook | Shashi Tharoor — An Era of Darkness narration |
| hi_src_01 | hi-IN | comedy | Kunal Kamra — Naya Bharat |
| hi_src_02 | hi-IN | podcast | Sandeep Maheshwari — Courage For Students |
| hi_src_03 | hi-IN | audiobook | Munshi Premchand — Poosh ki Raat |
| hi_src_04 | hi-IN | news | Hindi news/formal speech |

---

## Form checklist

1. HuggingFace URL → `https://huggingface.co/datasets/abhiyanta/tts-indian-dataset`
2. GitHub URL → `https://github.com/mansh7763/ttst-data-pipeline`
3. PDF → attach `report/TTS_Dataset_Report.pdf`
