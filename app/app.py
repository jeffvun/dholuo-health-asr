"""Gradio demo: Dholuo speech -> text (+ optional Swahili/English translation).

Use case: a community health volunteer records a patient's Dholuo voice note
(symptoms, follow-up answers); the app returns a Dholuo transcript that can be
stored in the record, and an optional machine translation for staff who do
not speak Dholuo. Translations are machine-generated and must be reviewed.

Run locally:   python app/app.py            (opens http://127.0.0.1:7860)
Colab/Spaces:  python app/app.py --share
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from src.data_prep import to_mono_16k  # noqa: E402
from src.infer import DholuoASR  # noqa: E402
from src.utils import load_config  # noqa: E402

CFG = load_config()
_asr: DholuoASR | None = None
_mt = {}


def get_asr(adapter, hub):
    global _asr
    if _asr is None:
        _asr = DholuoASR(adapter=adapter, hub=hub)
    return _asr


def translate(text: str, target: str) -> str:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    d = CFG["demo"]
    if "model" not in _mt:
        _mt["tok"] = AutoTokenizer.from_pretrained(d["nllb_model"], src_lang=d["nllb_src"])
        _mt["model"] = AutoModelForSeq2SeqLM.from_pretrained(d["nllb_model"])
    tok, model = _mt["tok"], _mt["model"]
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=400)
    out = model.generate(**inputs, forced_bos_token_id=tok.convert_tokens_to_ids(d["nllb_targets"][target]), max_new_tokens=256)
    return tok.batch_decode(out, skip_special_tokens=True)[0]


def build(adapter=None, hub=None):
    def run(audio, target):
        if audio is None:
            return "Please record or upload audio.", ""
        sr, data = audio
        data = data.astype(np.float32)
        if np.abs(data).max() > 1.0:  # int16 from the microphone
            data = data / 32768.0
        text = get_asr(adapter, hub).transcribe_array(to_mono_16k(data, sr, 16000))
        tr = translate(text, target) if (CFG["demo"]["translate"] and target != "None" and text) else ""
        return text, tr

    with gr.Blocks(title="Dholuo Health ASR") as demo:
        gr.Markdown(
            "# Dholuo Health ASR\n"
            "Speak or upload Dholuo audio. The fine-tuned Whisper model writes it down in Dholuo. "
            "You can also get a machine translation to help staff who don't speak Dholuo.\n\n"
            "*Strathmore University — NLP Mini Project 2026 · J. Vunanga, N. Omeri, N. Masheti*"
        )
        with gr.Row():
            audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Dholuo audio")
            with gr.Column():
                target = gr.Radio(["None", "Swahili", "English"], value="Swahili", label="Translate transcript to")
                btn = gr.Button("Transcribe", variant="primary")
        out_text = gr.Textbox(label="Dholuo transcript", lines=4)
        out_tr = gr.Textbox(label="Machine translation (check before use)", lines=4)
        btn.click(run, [audio, target], [out_text, out_tr])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter")
    ap.add_argument("--hub")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.adapter, a.hub).launch(share=a.share)
