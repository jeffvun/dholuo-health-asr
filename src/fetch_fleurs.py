"""Download Google FLEURS – Luo (Kenya) and write a CSV manifest for src/data_prep.py.

FLEURS (Conneau et al., 2023) is a multi-speaker read-speech benchmark covering
102 languages, released under CC BY 4.0. Its Luo subset (`luo_ke`) is openly
downloadable, so it is the primary data source of this project. The larger
AfriVoices-KE corpus is gated (access is reviewed by its authors) and is
supported through `data.source: hf` in configs/config.yaml.

Archive layout: <lang>/{train,dev,test}.tsv and <lang>/audio/{train,dev,test}/*.wav
(or tar.gz files of those audio folders). TSV columns:
  id, file_name, raw_transcription, transcription, phonemes, num_samples, gender

Writes data/raw/fleurs_luo/manifest.csv with columns:
  audio_path, text, split (train/validation/test), speaker, gender, sentence_id,
  dialect, type, domain
Usage:  python -m src.fetch_fleurs [--lang luo_ke]
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

from src.utils import get_logger, resolve

log = get_logger("fetch_fleurs")
URL = "https://storage.googleapis.com/xtreme_translations/FLEURS102/{lang}.tar.gz"
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log.info("Using cached %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    log.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def extract_all(archive: Path, out: Path) -> None:
    """Extract the archive and any nested audio tar.gz files inside it."""
    with tarfile.open(archive) as t:
        t.extractall(out, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(out)
    for nested in list(out.rglob("*.tar.gz")):
        with tarfile.open(nested) as t:
            t.extractall(nested.parent, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(nested.parent)
        nested.unlink()


def parse_tsv(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            rows.append({
                "sentence_id": parts[0],
                "file_name": parts[1],
                "raw_transcription": parts[2],
                "transcription": parts[3],
                "gender": (parts[6] if len(parts) > 6 else "unknown").lower(),
            })
    return rows


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(resolve(".").resolve()))
    except ValueError:
        return str(p.resolve())


def build_manifest(root: Path, manifest: Path) -> int:
    wavs = {p.name: p for p in root.rglob("*.wav")}
    n = 0
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio_path", "text", "split", "speaker", "gender",
                                          "sentence_id", "dialect", "type", "domain"])
        w.writeheader()
        for fleurs_split, ours in SPLITS.items():
            tsvs = [p for p in root.rglob(f"{fleurs_split}.tsv")]
            if not tsvs:
                log.warning("No %s.tsv found", fleurs_split)
                continue
            for r in parse_tsv(tsvs[0]):
                wav = wavs.get(r["file_name"])
                if wav is None:
                    continue
                w.writerow({
                    "audio_path": _rel(wav),
                    "text": r["raw_transcription"] or r["transcription"],
                    "split": ours,
                    # FLEURS has no speaker id; each recording is treated as its own speaker.
                    # Its splits are sentence-disjoint (no test sentence is seen in training).
                    "speaker": f"{ours}_{Path(r['file_name']).stem}",
                    "gender": r["gender"],
                    "sentence_id": r["sentence_id"],
                    "dialect": "unknown",
                    "type": "read",
                    "domain": "wikipedia",
                })
                n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="luo_ke")
    ap.add_argument("--out", default="data/raw/fleurs_luo")
    ap.add_argument("--archive", help="use a local copy of the archive instead of downloading")
    a = ap.parse_args(argv)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = Path(a.archive) if a.archive else download(URL.format(lang=a.lang), out / f"{a.lang}.tar.gz")
    extract_all(archive, out / "extracted")
    n = build_manifest(out / "extracted", out / "manifest.csv")
    log.info("Manifest: %s (%d recordings)", out / "manifest.csv", n)
    if not a.archive and os.environ.get("KEEP_ARCHIVE") != "1":
        archive.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
