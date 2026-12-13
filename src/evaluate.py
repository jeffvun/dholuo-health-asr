"""Evaluate Dholuo ASR systems on the held-out test manifest.

Systems:
  finetuned       base Whisper + our LoRA adapter      (--adapter DIR)
  merged          a merged fine-tuned model directory  (--model_dir DIR)
  whisper_zero    base Whisper, no fine-tuning (Swahili-proxy prompt)
  mms_zero        facebook/mms-1b-all with its Dholuo ('luo') adapter

Metrics (all on normalised text, src/text_normalizer.py):
  WER, CER (corpus level), substitution/deletion/insertion rates,
  95% bootstrap confidence interval of WER (resampling utterances),
  WER broken down by recording type, dialect and domain,
  real-time factor (processing time / audio duration).

Outputs:
  results/<name>_metrics.json
  results/<name>_predictions.csv   (per utterance: ref, hyp, errors)

Usage:
  python -m src.evaluate --system finetuned --adapter models/whisper-small-dholuo-lora/adapter
  python -m src.evaluate --system whisper_zero
  python -m src.evaluate --system mms_zero
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import torch

from src.text_normalizer import normalize_text
from src.utils import get_logger, load_config, resolve, save_json, set_seed

log = get_logger("evaluate")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Transcribers
# --------------------------------------------------------------------------- #
class WhisperTranscriber:
    def __init__(self, cfg: dict, base: str, adapter: str | None = None, model_dir: str | None = None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        m = cfg["model"]
        src = model_dir or base
        proc_src = model_dir or (str(Path(adapter).parent / "processor") if adapter and (Path(adapter).parent / "processor").exists() else base)
        self.processor = WhisperProcessor.from_pretrained(proc_src, language=m["language_proxy"], task=m["task"])
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(src, torch_dtype=dtype)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()
        model.generation_config.forced_decoder_ids = None
        self.model = model.to(DEVICE).eval()
        self.dtype = dtype
        self.lang, self.task = m["language_proxy"], m["task"]
        self.max_len = cfg["training"]["generation_max_length"]

    @torch.no_grad()
    def __call__(self, arrays: list[np.ndarray]) -> list[str]:
        feats = self.processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
        ids = self.model.generate(
            feats.to(DEVICE, dtype=self.dtype),
            language=self.lang,
            task=self.task,
            max_new_tokens=self.max_len,
        )
        return self.processor.batch_decode(ids, skip_special_tokens=True)


class MMSTranscriber:
    def __init__(self, cfg: dict):
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        e = cfg["evaluation"]
        self.processor = AutoProcessor.from_pretrained(e["mms_model"])
        vocab = getattr(self.processor.tokenizer, "vocab", {}) or {}
        if vocab and e["mms_lang"] not in vocab:
            raise SystemExit(
                f"MMS has no adapter for '{e['mms_lang']}'. Skip this baseline or set evaluation.mms_lang."
            )
        self.model = Wav2Vec2ForCTC.from_pretrained(e["mms_model"])
        self.processor.tokenizer.set_target_lang(e["mms_lang"])
        self.model.load_adapter(e["mms_lang"])
        self.dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        self.model.to(DEVICE, dtype=self.dtype).eval()

    @torch.no_grad()
    def __call__(self, arrays: list[np.ndarray]) -> list[str]:
        inputs = self.processor(arrays, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: (v.to(DEVICE, dtype=self.dtype) if v.is_floating_point() else v.to(DEVICE)) for k, v in inputs.items()}
        logits = self.model(**inputs).logits
        return self.processor.batch_decode(logits.argmax(dim=-1))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def utterance_errors(ref: str, hyp: str) -> dict:
    if not ref:
        return {"S": 0, "D": 0, "I": len(hyp.split()), "N": 0, "char_err": len(hyp), "char_N": 0}
    w = jiwer.process_words(ref, hyp if hyp else "")
    c = jiwer.process_characters(ref, hyp if hyp else "")
    return {
        "S": w.substitutions,
        "D": w.deletions,
        "I": w.insertions,
        "N": w.substitutions + w.deletions + w.hits,
        "char_err": c.substitutions + c.deletions + c.insertions,
        "char_N": c.substitutions + c.deletions + c.hits,
    }


def corpus_rates(df: pd.DataFrame) -> dict:
    n = max(int(df["N"].sum()), 1)
    cn = max(int(df["char_N"].sum()), 1)
    s, d, i = int(df["S"].sum()), int(df["D"].sum()), int(df["I"].sum())
    return {
        "wer": (s + d + i) / n,
        "cer": int(df["char_err"].sum()) / cn,
        "sub_rate": s / n,
        "del_rate": d / n,
        "ins_rate": i / n,
        "ref_words": n,
        "utterances": len(df),
    }


def bootstrap_wer(df: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    err = (df["S"] + df["D"] + df["I"]).to_numpy()
    n = df["N"].to_numpy()
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    wers = err[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(np.percentile(wers, 2.5)), float(np.percentile(wers, 97.5))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    from src.train_whisper_lora import read_audio

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--system", required=True, choices=["finetuned", "merged", "whisper_zero", "mms_zero"])
    ap.add_argument("--adapter")
    ap.add_argument("--model_dir")
    ap.add_argument("--base")
    ap.add_argument("--name", help="results file prefix (default: system name)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_samples", type=int)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    base = args.base or cfg["model"]["base"]
    name = args.name or args.system

    if args.system == "finetuned":
        adapter = args.adapter or str(resolve(cfg["training"]["output_dir"]) / "adapter")
        tr = WhisperTranscriber(cfg, base, adapter=adapter)
        label = f"{base} + LoRA (fine-tuned)"
    elif args.system == "merged":
        tr = WhisperTranscriber(cfg, base, model_dir=args.model_dir)
        label = f"{args.model_dir} (fine-tuned, merged)"
    elif args.system == "whisper_zero":
        tr = WhisperTranscriber(cfg, base)
        label = f"{base} (zero-shot)"
    else:
        tr = MMSTranscriber(cfg)
        label = f"{cfg['evaluation']['mms_model']} [{cfg['evaluation']['mms_lang']}] (zero-shot)"

    df = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / f"{args.split}.csv")
    if args.max_samples:
        df = df.head(args.max_samples)
    log.info("Evaluating %s on %d %s clips", label, len(df), args.split)

    bs = cfg["evaluation"]["batch_size"]
    if args.system == "mms_zero":  # 1B-parameter CTC model on padded raw audio: smaller batches fit a T4
        bs = cfg["evaluation"].get("mms_batch_size", 4)
    hyps, t0 = [], time.perf_counter()
    for i in range(0, len(df), bs):
        chunk = df.iloc[i:i + bs]
        arrays = [read_audio(str(resolve(p))) for p in chunk["audio_path"]]
        hyps.extend(tr(arrays))
        log.info("  %d/%d", min(i + bs, len(df)), len(df))
    elapsed = time.perf_counter() - t0

    df["hyp_raw"] = hyps
    df["ref"] = df["text"].map(normalize_text)
    df["hyp"] = df["hyp_raw"].map(normalize_text)
    errs = pd.DataFrame([utterance_errors(r, h) for r, h in zip(df["ref"], df["hyp"])])
    df = pd.concat([df.reset_index(drop=True), errs], axis=1)
    df["utt_wer"] = (df["S"] + df["D"] + df["I"]) / df["N"].clip(lower=1)

    overall = corpus_rates(df)
    lo, hi = bootstrap_wer(df, cfg["evaluation"]["bootstrap_samples"], cfg["seed"])
    breakdown = {}
    for col in ("type", "dialect", "domain", "gender"):
        if col in df.columns:
            breakdown[col] = {
                str(k): {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in corpus_rates(g).items()}
                for k, g in df.groupby(col)
            }
    audio_s = float(df["duration"].sum())
    metrics = {
        "system": name,
        "label": label,
        "split": args.split,
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in overall.items()},
        "wer_ci95": [round(lo, 4), round(hi, 4)],
        "audio_hours": round(audio_s / 3600, 3),
        "rtf": round(elapsed / max(audio_s, 1e-9), 4),
        "device": DEVICE,
        "exact_match_rate": round(float((df["ref"] == df["hyp"]).mean()), 4),
        "breakdown": breakdown,
    }
    rd = resolve(cfg["evaluation"]["results_dir"])
    save_json(metrics, rd / f"{name}_metrics.json")
    keep = ["id", "type", "dialect", "domain", "gender", "duration", "ref", "hyp", "S", "D", "I", "N", "utt_wer"]
    df[[c for c in keep if c in df.columns]].to_csv(rd / f"{name}_predictions.csv", index=False)
    log.info("%s | WER %.2f%% [%.2f, %.2f] | CER %.2f%%", label, 100 * overall["wer"], 100 * lo, 100 * hi, 100 * overall["cer"])


if __name__ == "__main__":
    main()
