"""Data collection and preparation for Dholuo ASR.

Pipeline (one pass per split):
  1. Load AfriVoices-KE Dholuo from the Hugging Face Hub (streaming), or a
     local CSV manifest (e.g. DhoNam or own recordings).
  2. Keep the selected recording types (scripted / unscripted).
  3. Pick the transcript field (actualSentence for scripted prompts,
     transcript for spontaneous speech) and drop empty/untranscribed rows.
  4. Decode audio, resample to 16 kHz mono, drop clips outside
     [min_duration, max_duration].
  5. Normalise text (src/text_normalizer.py) and drop exact duplicates of
     (speaker, text).
  6. Stop when the split's hour cap is reached (seeded shuffle buffer).
  7. Write:
       data/raw/<split>/<id>.wav                     decoded audio (git-ignored)
       data/raw/<split>_metadata_original.csv        untouched source metadata
       data/processed/<split>.csv                    clean manifest for training
       data/processed/data_stats.json                counts, hours, filtering log
Usage:
  python -m src.data_prep                       # uses configs/config.yaml
  python -m src.data_prep --source csv --csv_manifest my.csv
  HF_TOKEN=... python -m src.data_prep          # if the dataset is gated
"""
from __future__ import annotations

import argparse
import io
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import soundfile as sf

from src.text_normalizer import normalize_text
from src.utils import get_logger, load_config, resolve, save_json, set_seed

log = get_logger("data_prep")

TEXT_FIELDS = ["transcript", "actualSentence", "sentence", "text", "transcription"]
SPEAKER_FIELDS = ["recorder_uuid", "speaker_id", "client_id", "speaker"]
ID_FIELDS = ["mediaPathId", "id", "path", "audio_path"]


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #
def to_mono_16k(array: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:  # (samples, channels) or (channels, samples)
        array = array.mean(axis=0 if array.shape[0] < array.shape[-1] else 1)
    if sr != target_sr:
        import librosa

        array = librosa.resample(array, orig_sr=sr, target_sr=target_sr)
    return array


def decode_audio_bytes(data: bytes, name: str | None, target_sr: int) -> np.ndarray:
    """Decode raw audio bytes (wav/flac/ogg via soundfile; mp3/webm/m4a via librosa+ffmpeg)."""
    try:
        array, sr = sf.read(io.BytesIO(data), always_2d=False)
        return to_mono_16k(array, sr, target_sr)
    except Exception:
        suffix = os.path.splitext(name or "")[1] or ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()
            return load_audio_file(tmp.name, target_sr)


def load_audio_file(path: str, target_sr: int) -> np.ndarray:
    try:
        array, sr = sf.read(path, always_2d=False)
    except Exception:  # webm/mp3 etc. -> librosa/audioread fallback
        import librosa

        array, sr = librosa.load(path, sr=None, mono=False)
    return to_mono_16k(array, sr, target_sr)


def first_present(row: dict[str, Any], fields: Iterable[str]) -> Any:
    for f in fields:
        v = row.get(f)
        if v is not None and str(v).strip() not in ("", "nan", "None"):
            return v
    return None


def _rel(p: Path) -> str:
    """Repo-relative path when inside the repo (portable manifests), else absolute."""
    try:
        return str(p.resolve().relative_to(resolve(".").resolve()))
    except ValueError:
        return str(p.resolve())


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def iter_hf(cfg: dict, split_name: str) -> Iterator[dict]:
    """Yield raw rows from the Hugging Face dataset."""
    from datasets import Audio, load_dataset

    d = cfg["data"]
    ds = load_dataset(
        d["hf_dataset"],
        d.get("hf_config"),
        split=split_name,
        streaming=d.get("streaming", True),
        token=os.environ.get("HF_TOKEN"),
    )
    features = ds.features or {}
    audio_col = next((k for k, v in features.items() if isinstance(v, Audio)), None)
    if audio_col is None and "audio" in features:
        audio_col = "audio"
    if audio_col:
        # decode=False: we get the raw bytes and decode them ourselves (no torchcodec needed)
        ds = ds.cast_column(audio_col, Audio(decode=False))
        log.info("Audio column detected: %s", audio_col)
    else:
        log.warning(
            "No Audio feature found; will resolve 'mediaPathId' files from the dataset repo."
        )
    ds = ds.shuffle(seed=cfg["seed"], buffer_size=2000) if d.get("streaming", True) else ds.shuffle(seed=cfg["seed"])
    for row in ds:
        row = dict(row)
        row["_audio_col"] = audio_col
        yield row


def resolve_audio_from_repo(cfg: dict, media_path: str) -> str:
    """Download one audio file referenced by path from the dataset repo."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=cfg["data"]["hf_dataset"],
        filename=media_path,
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN"),
    )


def iter_csv(cfg: dict, split_name: str) -> Iterator[dict]:
    """Yield rows from a local manifest. If it has a 'split' column it is used,
    otherwise a speaker-disjoint 85/5/10 split is created."""
    path = resolve(cfg["data"]["csv_manifest"])
    df = pd.read_csv(path)
    if "split" not in df.columns:
        spk = df["speaker"] if "speaker" in df.columns else pd.Series(range(len(df)))
        speakers = sorted(spk.astype(str).unique())
        rng = np.random.default_rng(cfg["seed"])
        rng.shuffle(speakers)
        n = len(speakers)
        n_test = max(1, int(round(0.10 * n)))
        n_val = max(1, int(round(0.05 * n)))
        test_s, val_s = set(speakers[:n_test]), set(speakers[n_test:n_test + n_val])
        df["split"] = [
            "test" if s in test_s else "validation" if s in val_s else "train"
            for s in spk.astype(str)
        ]
    base = path.parent
    for row in df[df["split"] == split_name].sample(frac=1.0, random_state=cfg["seed"]).to_dict("records"):
        p = Path(str(row["audio_path"]))
        if not p.is_absolute():  # repo-relative first, then relative to the manifest
            p = resolve(p) if resolve(p).exists() else base / p
        row["audio_path"] = str(p)
        row["_audio_col"] = None
        yield row


# --------------------------------------------------------------------------- #
# Main preparation
# --------------------------------------------------------------------------- #
def prepare_split(cfg: dict, our_split: str) -> dict:
    d = cfg["data"]
    sr = d["sampling_rate"]
    cap_s = float(d["hours_cap"][our_split]) * 3600
    raw_dir = resolve(d["raw_dir"]) / our_split
    raw_dir.mkdir(parents=True, exist_ok=True)

    if d["source"] == "hf":
        rows = iter_hf(cfg, d["splits"][our_split])
    elif d["source"] == "csv":
        rows = iter_csv(cfg, our_split)
    else:
        raise ValueError(f"Unknown data.source: {d['source']}")

    use_types = set(t.lower() for t in d.get("use_types") or [])
    drop = Counter()
    kept, original_meta, seen = [], [], set()
    total_s = 0.0

    for i, row in enumerate(rows):
        meta = {k: v for k, v in row.items() if not k.startswith("_") and k != row.get("_audio_col")}
        original_meta.append(meta)

        rtype = str(row.get("type") or "unknown").lower()
        if use_types and rtype != "unknown" and rtype not in use_types:
            drop["type_excluded"] += 1
            continue

        text_raw = first_present(row, TEXT_FIELDS)
        text = normalize_text(text_raw)
        if not text:
            drop["no_transcript"] += 1
            continue

        # ---- audio
        try:
            col = row.get("_audio_col")
            if col and row.get(col) is not None:
                a = row[col]
                if a.get("bytes"):
                    audio = decode_audio_bytes(a["bytes"], a.get("path"), sr)
                elif a.get("path") and os.path.exists(a["path"]):
                    audio = load_audio_file(a["path"], sr)
                elif a.get("path"):
                    audio = load_audio_file(resolve_audio_from_repo(cfg, a["path"]), sr)
                else:
                    drop["no_audio"] += 1
                    continue
            elif row.get("audio_path"):
                audio = load_audio_file(row["audio_path"], sr)
            elif row.get("mediaPathId"):
                audio = load_audio_file(resolve_audio_from_repo(cfg, row["mediaPathId"]), sr)
            else:
                drop["no_audio"] += 1
                continue
        except Exception as e:  # corrupt / missing file
            log.debug("audio error row %d: %s", i, e)
            drop["audio_error"] += 1
            continue

        dur = len(audio) / sr
        if dur < d["min_duration"]:
            drop["too_short"] += 1
            continue
        if dur > d["max_duration"]:
            drop["too_long"] += 1
            continue
        if float(np.abs(audio).max(initial=0.0)) < 1e-4:
            drop["silent"] += 1
            continue

        speaker = str(first_present(row, SPEAKER_FIELDS) or f"spk_{i}")
        key = (speaker, text)
        if key in seen:
            drop["duplicate"] += 1
            continue
        seen.add(key)

        uid = f"{our_split}_{len(kept):06d}"
        wav_path = raw_dir / f"{uid}.wav"
        sf.write(wav_path, audio, sr, subtype="PCM_16")

        kept.append(
            {
                "id": uid,
                "source_id": str(first_present(row, ID_FIELDS) or ""),
                "audio_path": _rel(wav_path),
                "text_raw": str(text_raw),
                "text": text,
                "duration": round(dur, 3),
                "n_words": len(text.split()),
                "speaker": speaker,
                "dialect": str(row.get("sentenceDialect") or row.get("dialect") or "unknown"),
                "type": rtype,
                "domain": str(row.get("domain") or "unknown"),
                "gender": str(row.get("gender") or "unknown").lower(),
            }
        )
        total_s += dur
        if len(kept) % 500 == 0:
            log.info("[%s] kept %d clips, %.2f h", our_split, len(kept), total_s / 3600)
        if total_s >= cap_s:
            log.info("[%s] hour cap reached (%.2f h)", our_split, total_s / 3600)
            break

    out = resolve(d["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(kept)
    df.to_csv(out / f"{our_split}.csv", index=False)
    pd.DataFrame(original_meta).to_csv(resolve(d["raw_dir"]) / f"{our_split}_metadata_original.csv", index=False)

    stats = {
        "rows_seen": len(original_meta),
        "clips_kept": len(df),
        "hours_kept": round(total_s / 3600, 3),
        "dropped": dict(drop),
        "speakers": int(df["speaker"].nunique()) if len(df) else 0,
        "mean_duration_s": round(float(df["duration"].mean()), 2) if len(df) else 0,
        "mean_words": round(float(df["n_words"].mean()), 2) if len(df) else 0,
        "vocab_size": len(set(" ".join(df["text"]).split())) if len(df) else 0,
        "by_type": df["type"].value_counts().to_dict() if len(df) else {},
        "by_dialect": df["dialect"].value_counts().to_dict() if len(df) else {},
        "by_domain": df["domain"].value_counts().to_dict() if len(df) else {},
        "by_gender": df["gender"].value_counts().to_dict() if len(df) else {},
    }
    log.info("[%s] %s", our_split, {k: stats[k] for k in ("clips_kept", "hours_kept", "speakers", "dropped")})
    return stats


def check_speaker_overlap(processed_dir: Path) -> dict:
    sets = {}
    for s in ("train", "validation", "test"):
        p = processed_dir / f"{s}.csv"
        if p.exists() and p.stat().st_size > 1:
            sets[s] = set(pd.read_csv(p)["speaker"].astype(str))
    overlap = {
        f"{a}&{b}": len(sets[a] & sets[b])
        for a in sets for b in sets if a < b
    }
    return overlap


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", choices=["hf", "csv"])
    ap.add_argument("--csv_manifest")
    ap.add_argument("--train_hours", type=float)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    if args.csv_manifest:
        cfg["data"]["csv_manifest"] = args.csv_manifest
    if args.train_hours:
        cfg["data"]["hours_cap"]["train"] = args.train_hours
    set_seed(cfg["seed"])

    all_stats = {s: prepare_split(cfg, s) for s in args.splits}
    proc = resolve(cfg["data"]["processed_dir"])
    all_stats["speaker_overlap"] = check_speaker_overlap(proc)
    all_stats["config"] = cfg["data"]
    save_json(all_stats, proc / "data_stats.json")
    log.info("Speaker overlap between splits (should be 0): %s", all_stats["speaker_overlap"])
    log.info("Done. Manifests in %s", proc)


if __name__ == "__main__":
    main()
