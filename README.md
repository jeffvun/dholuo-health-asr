# Dholuo Health ASR

**Fine-tuning Whisper for Dholuo speech recognition to support community health communication in western Kenya**

Strathmore University · School of Computing and Engineering Sciences · MSc IT · NLP Mini Project 2026

| Student no. | Name |
|---|---|
| 136371 | Joseph Vunanga |
| 225518 | Nathan Omeri |
| 138133 | Neville Masheti |

---

## 1. What this project does

Dholuo (ISO 639-3 `luo`) has more than 4 million speakers, mainly in the counties around Lake Victoria (Kisumu, Homa Bay, Siaya, Migori). Most digital health tools in Kenya only work in English or Kiswahili, and general speech models do not support Dholuo. Whisper has no Dholuo language at all.

We fine-tune **OpenAI Whisper-small** on Dholuo speech from **Google FLEURS – Luo (Kenya)** using **LoRA** (parameter-efficient fine-tuning). The result is an automatic speech recognition (ASR) model that turns Dholuo speech into Dholuo text. A **Gradio demo** shows the use case: a community health volunteer records a patient's voice note, the app transcribes it, and it can add an optional machine translation to Kiswahili or English (NLLB-200).

```
 Dholuo audio ──► Whisper-small + LoRA (fine-tuned) ──► Dholuo transcript ──► (optional) NLLB-200 ──► Kiswahili / English
```

## 2. Repository structure

```
dholuo-health-asr/
├── configs/config.yaml          # all settings: data, model, LoRA, training, evaluation, demo
├── src/
│   ├── text_normalizer.py       # Dholuo transcript normalisation (used for training and scoring)
│   ├── fetch_fleurs.py          # download FLEURS Luo (Kenya) and write a CSV manifest
│   ├── data_prep.py             # filter, resample, normalise, split, cap hours -> CSV manifests
│   ├── train_whisper_lora.py    # LoRA fine-tuning of Whisper (Seq2SeqTrainer)
│   ├── evaluate.py              # WER/CER, bootstrap CI, error types, per-group WER, RTF; 3 systems
│   ├── report.py                # summary tables + figures for the paper and slides
│   ├── infer.py                 # command-line transcription
│   └── utils.py
├── app/app.py                   # Gradio demo (speech -> text -> optional translation)
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_finetune_whisper_lora_colab.ipynb   # end-to-end run on a free Colab T4
│   └── 03_evaluation_and_results.ipynb
├── data/
│   ├── raw/                     # <split>_metadata_original.csv (source metadata); audio is git-ignored
│   └── processed/               # train/validation/test.csv manifests + data_stats.json
├── models/whisper-small-dholuo-lora/   # adapter/ + processor/ (the trained model)
├── results/                     # *_metrics.json, *_predictions.csv, summary.md, figures/
├── tests/                       # unit tests + offline end-to-end smoke test
├── docs/                        # concept paper (.pdf/.docx), presentation (.pptx) + its generator
├── scripts/run_all.sh           # whole pipeline in one command
└── requirements.txt
```

## 3. Data

| | |
|---|---|
| Corpus | **FLEURS – Luo (Kenya)** (`luo_ke`), Google; read Wikipedia sentences, up to 3 speakers per sentence |
| Licence | CC BY 4.0 |
| Download | `python -m src.fetch_fleurs` (2.0 GB archive → `data/raw/fleurs_luo/manifest.csv`) |

| Split | Recordings | Kept | Hours |
|---|---|---|---|
| train | 2,384 | 2,299 | 9.17 |
| validation (FLEURS dev) | 102 | 101 | 0.36 |
| test | 256 | 254 | 0.96 |

Splits are sentence-disjoint; FLEURS publishes no speaker IDs. 88 recordings over 30 s were dropped.

**Larger corpus (supported, access pending):** AfriVoices-KE Dholuo (`Anv-ke/Dholuo`, ~723 h, Maseno University, CC BY 4.0) is gated; access was requested on 13 Dec 2026. Once granted, set `data.source: hf` in `configs/config.yaml` and run the same pipeline.

Preparation steps (`src/data_prep.py`): choose the transcript, decode and resample to 16 kHz mono, keep clips of 1–30 s, drop silent clips, normalise text, remove duplicate (speaker, text) pairs, cap hours per split, and check that no recording/speaker appears in two splits. See [`data/README.md`](data/README.md).

## 4. Model and fine-tuning

| | |
|---|---|
| Base model | `openai/whisper-small` (241.7M parameters, multilingual encoder–decoder) |
| Language prompt | Whisper has no Dholuo token, so we use the Kiswahili token `<\|sw\|>` as a proxy prefix and fine-tuning adapts it |
| Method | LoRA, r = 32, α = 64, dropout 0.05, on `q,k,v,out_proj,fc1,fc2` → **12.98M trainable parameters (5.1%)**, ~52 MB adapter |
| Training | AdamW, LR 5e-4, 200 warm-up steps, batch 16, 2,000 steps (~14 passes over 2,299 clips), fp16, gradient checkpointing; best checkpoint by validation WER (every 250 steps) |
| Baselines | Whisper-small zero-shot (same prompt) and Meta MMS-1B-all with its `luo` language adapter (zero-shot; the script checks the adapter exists and skips cleanly if not) |

## 5. Evaluation

Metrics on the held-out speaker-disjoint test set, after the same normalisation for references and hypotheses:

* **WER** (main metric) and **CER**
* substitution / deletion / insertion rates
* **95 % bootstrap confidence interval** for WER (1,000 resamples of utterances)
* WER **by speaker gender, recording type, dialect and domain** (where the test set varies)
* **real-time factor** (RTF) and exact-match rate
* most frequent word confusions (`results/top_confusions.csv`)

Results are written to `results/summary.md` and `results/figures/`.

## 6. Results (final run of 13 Dec 2026, Kaggle T4)

Test set: FLEURS Luo `test`, 254 clips (0.96 h) of sentences never seen in training.

| System | WER (%) | WER 95% CI | CER (%) | Sub / Del / Ins (%) | RTF |
|---|---|---|---|---|---|
| MMS-1B-all + `luo` adapter (zero-shot) | 26.53 | 24.7–28.5 | 6.34 | 18.7 / 3.8 / 4.1 | 0.013 |
| Whisper-small (zero-shot) | 94.07 | 88.1–101.8 | 35.30 | 68.6 / 12.3 / 13.1 | 0.012 |
| **Whisper-small + LoRA (ours)** | **29.58** | **27.6–31.6** | **8.14** | 20.3 / 3.2 / 6.0 | 0.009 |

* Fine-tuning cut Whisper-small's WER by **69% relative** (94.1% → 29.6%).
* MMS-1B-all is still ~3 points better. It is 4× larger, and its fine-tuning data includes FLEURS.
* Training: 2,000 steps at LR 5e-4 in 1 h 50 min. Validation WER fell steadily from 37.4% (step 250) to 28.2% (step 2,000, best checkpoint). An earlier attempt at LR 1e-3 diverged at step ~300.
* Most frequent errors are spelling and word-split variants: *kwom/kuom*, *mag/mar*, *kwonde/kuonde*, *jii/ji*, *e/ei*. That is why CER (8.1%) is much lower than WER.
* The FLEURS Luo validation and test sets contain only women's voices, so accuracy on men's voices is untested.

Full outputs: `results/summary.md`, `results/*_metrics.json`, `results/*_predictions.csv`, `results/top_confusions.csv`, `results/figures/`.

## 7. Installation

```bash
git clone https://github.com/jeffvun/dholuo-health-asr.git
cd dholuo-health-asr
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

FLEURS and all models used are public, so no Hugging Face login is needed. (The optional AfriVoices-KE corpus is gated: accept its terms and run `huggingface-cli login`.)

A GPU is needed for training. The easiest option is **Google Colab (T4)** with `notebooks/02_finetune_whisper_lora_colab.ipynb`.

## 8. How to run

```bash
# 1. Get and prepare data  -> data/processed/{train,validation,test}.csv
python -m src.fetch_fleurs
python -m src.data_prep

# 2. Fine-tune      -> models/whisper-small-dholuo-lora/{adapter,processor}
python -m src.train_whisper_lora --merge

# 3. Evaluate the three systems  -> results/*_metrics.json
python -m src.evaluate --system mms_zero
python -m src.evaluate --system whisper_zero
python -m src.evaluate --system finetuned --adapter models/whisper-small-dholuo-lora/adapter

# 4. Tables and figures  -> results/summary.md, results/figures/*.png
python -m src.report

# 5. Transcribe a file / launch the demo
python -m src.infer my_clip.wav
python app/app.py --share
```

Or run everything with `bash scripts/run_all.sh`.

**Using your own recordings or another Dholuo corpus** (for example DhoNam): build a CSV with columns `audio_path,text` (optional: `speaker,dialect,type,domain,split`) and run `python -m src.data_prep --source csv --csv_manifest my_manifest.csv`.

## 9. Concept paper and presentation

* `docs/Concept_Paper_Dholuo_Health_ASR.pdf` / `.docx`: the project concept paper (10 pages, with results).
* `docs/Dholuo_Health_ASR_Presentation.pptx`: the slides, built from `results/` by:

```bash
npm install pptxgenjs
node docs/presentation/build_presentation.js
```

## 10. Tests

```bash
pytest -q
```

`tests/test_smoke_pipeline.py` runs the **whole pipeline offline on CPU in under a minute**. It uses synthetic audio and a tiny randomly initialised Whisper, so it checks that every stage runs and writes its outputs, not accuracy.

## 11. Loading the trained model

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(base, "models/whisper-small-dholuo-lora/adapter").merge_and_unload()
processor = WhisperProcessor.from_pretrained("models/whisper-small-dholuo-lora/processor")
```

## 12. Limitations and ethics

* Whisper has no native Dholuo token, so we rely on a Kiswahili proxy prompt.
* 9.2 h of read Wikipedia speech is small and not conversational. AfriVoices-KE (723 h, spontaneous speech) and a larger model should lower WER further.
* FLEURS has no speaker IDs, so a speaker may appear in both training and test.
* MMS-1B-all was fine-tuned on data that includes FLEURS, so the MMS baseline has seen FLEURS training audio.
* Digits are kept as written, and code-switching with Kiswahili and English is common in spontaneous speech.
* This is a research prototype and **not a medical device**. Transcripts and especially translations must be checked by a person before any clinical use. Voice data is personal data under Kenya's Data Protection Act 2019, so deployments need consent and secure storage.

## 13. Acknowledgements and citation

Data: Conneau, A. et al. (2023). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* IEEE SLT 2022. CC BY 4.0. · Wanzare, L. et al. (2026). *AfriVoices-KE: A Multilingual Speech Dataset for Kenyan Languages.* SIGUL 2026, ELRA. CC BY 4.0.
Models: Radford et al. (2023) Whisper; Hu et al. (2022) LoRA; Pratap et al. (2024) MMS; NLLB Team (2022) NLLB-200.

Code: MIT licence (see `LICENSE`).
