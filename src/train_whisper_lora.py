"""Fine-tune Whisper on Dholuo with LoRA (parameter-efficient fine-tuning).

Only the low-rank adapter matrices are trained: for whisper-small with r=32 on
all attention and feed-forward projections that is 12.98M parameters (5.1% of
254.7M); the 241.7M base weights stay frozen. This fits a free T4 GPU (Colab or Kaggle)
(16 GB) and gives a ~52 MB adapter that can be committed to GitHub and pushed
to the Hugging Face Hub.

Usage:
  python -m src.train_whisper_lora                     # configs/config.yaml
  python -m src.train_whisper_lora --max_steps 1000 --base openai/whisper-base
Outputs (training.output_dir):
  adapter/          LoRA adapter (adapter_config.json, adapter_model.safetensors)
  processor/        feature extractor + tokenizer
  merged/           (with --merge) full model with adapter merged, for inference
  results/training_log.json  loss / WER curves
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch

from src.text_normalizer import normalize_text
from src.utils import get_logger, load_config, resolve, save_json, set_seed

log = get_logger("train")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_manifest(split: str, cfg: dict, max_samples: int | None = None):
    """Manifest CSV -> datasets.Dataset with absolute audio paths.
    Audio is read with soundfile in `preprocess` (the prepared WAVs are already
    16 kHz mono), which avoids extra audio-decoding dependencies."""
    from datasets import Dataset

    df = pd.read_csv(resolve(cfg["data"]["processed_dir"]) / f"{split}.csv")
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=cfg["seed"])
    df["audio"] = df["audio_path"].map(lambda p: str(resolve(p)))
    return Dataset.from_pandas(df[["audio", "text"]].reset_index(drop=True))


def read_audio(path: str, target_sr: int = 16000):
    import soundfile as sf

    from src.data_prep import to_mono_16k

    array, sr = sf.read(path, dtype="float32")
    return to_mono_16k(array, sr, target_sr)


def make_preprocess(processor, max_label_tokens: int):
    def preprocess(batch):
        array = read_audio(batch["audio"])
        batch["input_features"] = processor.feature_extractor(
            array, sampling_rate=16000
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids[:max_label_tokens]
        return batch

    return preprocess


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels = [{"input_ids": f["labels"]} for f in features]
        lab = self.processor.tokenizer.pad(labels, return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        # the model prepends the start token itself
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(cfg: dict, base: str):
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    m = cfg["model"]
    processor = WhisperProcessor.from_pretrained(base, language=m["language_proxy"], task=m["task"])
    model = WhisperForConditionalGeneration.from_pretrained(base)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = m["language_proxy"]
    model.generation_config.task = m["task"]
    model.generation_config.forced_decoder_ids = None

    lc = cfg["lora"]
    lora = LoraConfig(
        r=lc["r"],
        lora_alpha=lc["alpha"],
        lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    log.info("Trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)
    return model, processor, {"trainable_params": trainable, "total_params": total}


def make_compute_metrics(processor):
    import jiwer

    def compute_metrics(pred):
        pred_ids, label_ids = pred.predictions, pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_ids[pred_ids == -100] = processor.tokenizer.pad_token_id
        hyp = [normalize_text(t) for t in processor.batch_decode(pred_ids, skip_special_tokens=True)]
        ref = [normalize_text(t) for t in processor.batch_decode(label_ids, skip_special_tokens=True)]
        pairs = [(r, h) for r, h in zip(ref, hyp) if r]
        if not pairs:
            return {"wer": 1.0, "cer": 1.0}
        r, h = zip(*pairs)
        return {"wer": jiwer.wer(list(r), list(h)), "cer": jiwer.cer(list(r), list(h))}

    return compute_metrics


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--base", help="override model.base (HF id or local dir)")
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--output_dir")
    ap.add_argument("--merge", action="store_true", help="also save a merged full model")
    ap.add_argument("--no_fp16", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    t = cfg["training"]
    if args.max_steps:
        t["max_steps"] = args.max_steps
    if args.output_dir:
        t["output_dir"] = args.output_dir
    base = args.base or cfg["model"]["base"]
    set_seed(cfg["seed"])
    use_fp16 = bool(t["fp16"]) and torch.cuda.is_available() and not args.no_fp16

    model, processor, param_info = build_model(cfg, base)

    prep = make_preprocess(processor, cfg["data"]["max_label_tokens"])
    train_ds = load_manifest("train", cfg)
    eval_ds = load_manifest("validation", cfg, t.get("eval_max_samples"))
    log.info("Train clips: %d | Validation clips: %d", len(train_ds), len(eval_ds))
    train_ds = train_ds.map(prep, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(prep, remove_columns=eval_ds.column_names)

    collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor, decoder_start_token_id=model.config.decoder_start_token_id
    )
    out_dir = resolve(t["output_dir"])
    eval_steps = min(t["eval_steps"], t["max_steps"])
    targs = Seq2SeqTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=float(t["learning_rate"]),
        warmup_steps=min(t["warmup_steps"], max(t["max_steps"] // 10, 1)),
        max_steps=t["max_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=use_fp16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=eval_steps,
        save_total_limit=2,
        logging_steps=min(t["logging_steps"], t["max_steps"]),
        predict_with_generate=True,
        generation_max_length=t["generation_max_length"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=["none"],
        seed=cfg["seed"],
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor.feature_extractor,
    )
    model.config.use_cache = False
    train_result = trainer.train()

    # ---- save artefacts
    (out_dir / "adapter").mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir / "adapter")
    processor.save_pretrained(out_dir / "processor")
    if args.merge:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(out_dir / "merged")
        processor.save_pretrained(out_dir / "merged")
        log.info("Merged model saved to %s", out_dir / "merged")

    log_info = {
        "base_model": base,
        "train_runtime_s": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_val_wer": trainer.state.best_metric,
        "params": param_info,
        "train_clips": len(train_ds),
        "val_clips": len(eval_ds),
        "hyperparameters": {**cfg["lora"], **t, "fp16_used": use_fp16},
        "log_history": trainer.state.log_history,
    }
    save_json(log_info, resolve(cfg["evaluation"]["results_dir"]) / "training_log.json")
    log.info("Adapter saved to %s | best val WER %.4f", out_dir / "adapter", trainer.state.best_metric or float("nan"))

    if t.get("push_to_hub") and t.get("hub_model_id"):
        trainer.model.push_to_hub(t["hub_model_id"])
        processor.push_to_hub(t["hub_model_id"])
        log.info("Pushed to https://huggingface.co/%s", t["hub_model_id"])


if __name__ == "__main__":
    main()
