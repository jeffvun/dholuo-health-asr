"""Build a tiny, randomly initialised Whisper model + processor fully offline.

Used only by the smoke test so the whole pipeline (data prep -> LoRA training
-> evaluation -> report) can be exercised on CPU without downloading weights.
Its transcripts are meaningless; it checks that the code runs, not accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path

from transformers.models.whisper.tokenization_whisper import LANGUAGES

# Real Whisper layout: language tokens follow <|startoftranscript|> in this order
LANG_TOKENS = [f"<|{code}|>" for code in LANGUAGES]
SPECIAL = ["<|endoftext|>", "<|startoftranscript|>", *LANG_TOKENS,
           "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
           "<|nospeech|>", "<|notimestamps|>"]


def build(out_dir: str | Path, corpus: list[str]) -> Path:
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (GenerationConfig, WhisperConfig, WhisperFeatureExtractor,
                              WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=600, min_frequency=1, special_tokens=["<|endoftext|>"])
    bpe.save_model(str(out))

    tok = WhisperTokenizer(vocab_file=str(out / "vocab.json"), merges_file=str(out / "merges.txt"),
                           unk_token="<|endoftext|>", bos_token="<|endoftext|>", eos_token="<|endoftext|>",
                           pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": SPECIAL[1:]})
    fe = WhisperFeatureExtractor(feature_size=80)
    WhisperProcessor(feature_extractor=fe, tokenizer=tok).save_pretrained(out)

    ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIAL}
    cfg = WhisperConfig(
        vocab_size=len(tok), num_mel_bins=80, d_model=64, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128,
        max_source_positions=1500, max_target_positions=448,
        pad_token_id=ids["<|endoftext|>"], bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|endoftext|>"],
        decoder_start_token_id=ids["<|startoftranscript|>"],
    )
    model = WhisperForConditionalGeneration(cfg)
    gen = GenerationConfig(
        decoder_start_token_id=ids["<|startoftranscript|>"], eos_token_id=ids["<|endoftext|>"],
        pad_token_id=ids["<|endoftext|>"], bos_token_id=ids["<|endoftext|>"],
        max_length=64, is_multilingual=True,
        lang_to_id={t: ids[t] for t in LANG_TOKENS},
        task_to_id={"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]},
        no_timestamps_token_id=ids["<|notimestamps|>"], suppress_tokens=[], begin_suppress_tokens=[],
    )
    model.generation_config = gen
    model.save_pretrained(out)
    (out / "TINY_TEST_MODEL.json").write_text(json.dumps({"note": "random weights, smoke test only"}))
    return out
