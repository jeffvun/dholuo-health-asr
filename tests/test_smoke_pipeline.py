"""End-to-end smoke test on synthetic audio and a tiny random Whisper.

Runs offline on CPU in about a minute:
  synthetic WAVs + CSV manifest -> data_prep (csv source) -> LoRA training
  (a few steps) -> evaluation (finetuned + zero-shot) -> report.
It verifies that every stage runs and writes its outputs. It does NOT measure
accuracy (the model has random weights and the audio is synthetic tones).
Run:  pytest -q tests/test_smoke_pipeline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from src.utils import ROOT

SENTENCES = [
    "ber ahinya", "ng'ato nyalo konyo", "wuoth maber", "jaok kisumu", "dhako gi nyako",
    "inyalo konya", "an gi midekre", "wan e ot thieth", "kawuono", "nyiero",
]


def _make_data(tmp: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(36):
        sr = 22050 if i % 2 else 16000                      # exercises resampling
        dur = rng.uniform(1.2, 3.0)
        t = np.arange(int(sr * dur)) / sr
        y = 0.2 * np.sin(2 * np.pi * (200 + 30 * (i % 10)) * t) + 0.01 * rng.standard_normal(t.size)
        p = tmp / "wav" / f"clip_{i:03d}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, y.astype(np.float32), sr)
        rows.append({"audio_path": str(p), "text": SENTENCES[i % 10].capitalize() + ".",
                     "speaker": f"spk{i % 12}", "dialect": ["Nyandwat", "Milambo"][i % 2],
                     "type": ["scripted", "unscripted"][i % 2], "domain": ["health", "agriculture"][i % 2]})
    # one clip too short and one empty transcript -> must be filtered
    sf.write(tmp / "wav" / "short.wav", np.zeros(800, dtype=np.float32) + 0.1, 16000)
    rows.append({"audio_path": str(tmp / "wav" / "short.wav"), "text": "ber", "speaker": "spk0",
                 "dialect": "Nyandwat", "type": "scripted", "domain": "health"})
    rows.append({"audio_path": str(tmp / "wav" / "clip_000.wav"), "text": "[noise]", "speaker": "spk1",
                 "dialect": "Nyandwat", "type": "scripted", "domain": "health"})
    m = tmp / "manifest.csv"
    pd.DataFrame(rows).to_csv(m, index=False)
    return m


def test_full_pipeline(tmp_path):
    from tests.tiny_whisper import build

    manifest = _make_data(tmp_path)
    tiny = build(tmp_path / "tiny_whisper", SENTENCES * 20)

    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    work = tmp_path / "work"
    cfg["data"].update({"source": "csv", "csv_manifest": str(manifest),
                        "raw_dir": str(work / "raw"), "processed_dir": str(work / "processed"),
                        "hours_cap": {"train": 1, "validation": 1, "test": 1}})
    cfg["model"].update({"base": str(tiny), "language_proxy": "swahili"})
    cfg["lora"]["target_modules"] = ["q_proj", "v_proj"]
    cfg["training"].update({"output_dir": str(work / "model"), "per_device_train_batch_size": 4,
                            "per_device_eval_batch_size": 4, "max_steps": 4, "eval_steps": 2,
                            "logging_steps": 1, "warmup_steps": 1, "fp16": False,
                            "gradient_checkpointing": False, "generation_max_length": 10})
    cfg["evaluation"].update({"results_dir": str(work / "results"), "batch_size": 4, "bootstrap_samples": 50})
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    from src import data_prep, evaluate, report, train_whisper_lora

    data_prep.main(["--config", str(cfg_path)])
    stats = json.loads((work / "processed" / "data_stats.json").read_text())
    assert stats["train"]["clips_kept"] > 0 and stats["test"]["clips_kept"] > 0
    assert all(v == 0 for v in stats["speaker_overlap"].values())
    total_dropped = sum(sum(stats[s]["dropped"].values()) for s in ("train", "validation", "test"))
    assert total_dropped >= 2  # short clip + empty transcript
    train_df = pd.read_csv(work / "processed" / "train.csv")
    assert set(train_df["text"]) <= set(SENTENCES)  # normalised (lower-case, no '.')

    train_whisper_lora.main(["--config", str(cfg_path)])
    assert (work / "model" / "adapter" / "adapter_config.json").exists()
    assert (work / "results" / "training_log.json").exists()

    evaluate.main(["--config", str(cfg_path), "--system", "finetuned",
                   "--adapter", str(work / "model" / "adapter")])
    evaluate.main(["--config", str(cfg_path), "--system", "whisper_zero"])
    m = json.loads((work / "results" / "finetuned_metrics.json").read_text())
    assert 0 <= m["cer"] and m["wer"] >= 0 and len(m["wer_ci95"]) == 2
    assert {"type", "dialect", "domain"} <= set(m["breakdown"])

    report.main(["--config", str(cfg_path)])
    figs = {p.name for p in (work / "results" / "figures").glob("*.png")}
    assert {"fig_wer_comparison.png", "fig_error_types.png", "fig_training_curves.png",
            "fig_data_durations.png", "fig_wer_by_group.png"} <= figs
    assert (work / "results" / "summary.csv").exists()
