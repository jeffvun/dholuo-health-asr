# Data

## Source used: FLEURS – Luo (Kenya)

Google **FLEURS** (`luo_ke`), CC BY 4.0. Native speakers read Wikipedia sentences from FLoRes-101, with up to three speakers per sentence.

> Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C., & Bapna, A. (2023). FLEURS: Few-shot learning evaluation of universal representations of speech. *IEEE Spoken Language Technology Workshop (SLT 2022)*, 798–805.

Download: `python -m src.fetch_fleurs` fetches `https://storage.googleapis.com/xtreme_translations/FLEURS102/luo_ke.tar.gz` (2.0 GB), extracts it, and writes `raw/fleurs_luo/manifest.csv`.

| Split | Recordings | Kept after preparation | Hours |
|---|---|---|---|
| train | 2,384 | 2,299 | 9.17 |
| validation (FLEURS `dev`) | 102 | 101 | 0.36 |
| test | 256 | 254 | 0.96 |

Recordings by gender: 1,753 female, 989 male. Splits are sentence-disjoint, but FLEURS publishes no speaker IDs, so each recording is treated as its own "speaker".

## Larger corpus, supported but gated: AfriVoices-KE Dholuo

`Anv-ke/Dholuo` on Hugging Face (~723 h scripted and spontaneous Dholuo, Maseno University / African Next Voices, CC BY 4.0, research use). Access is reviewed by its authors. We requested it on 13 Dec 2026, and the request is pending. To use it, set `data.source: hf` in `configs/config.yaml`, run `huggingface-cli login`, then run `python -m src.data_prep`.

> Wanzare, L., Amol, C. J., Maina, E., Odhiambo, N., Kerubo, H., Misula, L., Oloo, V., Mboya, R., et al. (2026). AfriVoices-KE: A multilingual speech dataset for Kenyan languages. *Proceedings of the SIGUL 2026 Joint Workshop*, 288–298. ELRA.

## What is in this folder

| Path | Content | In git? |
|---|---|---|
| `raw/fleurs_luo/manifest.csv` | Original dataset index: one row per FLEURS recording (path, raw transcription, split, gender, sentence id) | yes |
| `raw/<split>_metadata_original.csv` | Every source row read by `data_prep.py`, before filtering | yes |
| `raw/fleurs_luo/extracted/`, `raw/<split>/*.wav` | Original and decoded 16 kHz audio | **no** (2 GB; recreate with the two commands below) |
| `processed/<split>.csv` | Clean manifest: `id, source_id, audio_path, text_raw, text, duration, n_words, speaker, dialect, type, domain, gender` | yes |
| `processed/data_stats.json` | Clips, hours, vocabulary, rows dropped per reason, split-overlap check | yes |

Recreate everything with:

```bash
python -m src.fetch_fleurs
python -m src.data_prep
```

## Preparation steps (`src/data_prep.py`)

1. Read the manifest (or stream AfriVoices-KE from the Hub).
2. Take the raw transcription; drop empty rows.
3. Decode the audio, convert to mono, resample to 16 kHz.
4. Drop clips shorter than 1 s, longer than 30 s (Whisper's window), or silent. This removed 88 FLEURS recordings over 30 s.
5. Normalise the text (`src/text_normalizer.py`): NFC, unify apostrophes (e.g. `ng'ato`), remove tags like `[noise]`, lower-case, strip punctuation, collapse spaces.
6. Remove duplicate (speaker, text) pairs.
7. Cap hours per split (the FLEURS splits are smaller than the caps, so all of them are used).
8. Check that no recording or speaker ID appears in two splits.
