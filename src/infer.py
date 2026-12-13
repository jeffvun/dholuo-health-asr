"""Transcribe Dholuo audio files with the fine-tuned model.

Usage:
  python -m src.infer path/to/audio1.wav [audio2.mp3 ...]
  python -m src.infer clip.wav --adapter models/whisper-small-dholuo-lora/adapter
  python -m src.infer clip.wav --hub jeffvun/whisper-small-dholuo-lora
Long recordings are split into 30-second windows.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.data_prep import load_audio_file
from src.utils import load_config, resolve

WINDOW_S = 30


class DholuoASR:
    def __init__(self, adapter: str | None = None, hub: str | None = None, config: str | None = None):
        from src.evaluate import WhisperTranscriber

        cfg = load_config(config)
        adapter = hub or adapter or str(resolve(cfg["training"]["output_dir"]) / "adapter")
        self.tr = WhisperTranscriber(cfg, cfg["model"]["base"], adapter=adapter)

    def transcribe_array(self, audio: np.ndarray, sr: int = 16000) -> str:
        step = WINDOW_S * sr
        chunks = [audio[i:i + step] for i in range(0, max(len(audio), 1), step)]
        return " ".join(t.strip() for t in self.tr(chunks)).strip()

    def transcribe_file(self, path: str) -> str:
        return self.transcribe_array(load_audio_file(path, 16000))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--adapter")
    ap.add_argument("--hub")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    asr = DholuoASR(a.adapter, a.hub, a.config)
    for p in a.audio:
        print(f"{p}\t{asr.transcribe_file(p)}")


if __name__ == "__main__":
    main()
