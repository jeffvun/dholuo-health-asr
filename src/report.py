"""Aggregate evaluation outputs into tables and figures for the paper/slides.

Reads results/*_metrics.json, results/*_predictions.csv,
results/training_log.json and data/processed/*.csv and writes:
  results/summary.csv, results/summary.md
  results/top_confusions.csv            most frequent word substitutions
  results/figures/fig_data_durations.png
  results/figures/fig_training_curves.png
  results/figures/fig_wer_comparison.png
  results/figures/fig_error_types.png
  results/figures/fig_wer_by_group.png
Usage:  python -m src.report [--main finetuned]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import jiwer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import get_logger, load_config, resolve  # noqa: E402

log = get_logger("report")
ORDER = ["mms_zero", "whisper_zero", "finetuned", "merged"]
NICE = {"mms_zero": "MMS-1B (zero-shot)", "whisper_zero": "Whisper-small (zero-shot)",
        "finetuned": "Whisper-small + LoRA (ours)", "merged": "Whisper-small + LoRA (merged)"}
COLORS = {"mms_zero": "#9aa5b1", "whisper_zero": "#7b8794", "finetuned": "#1f6f8b", "merged": "#1f6f8b"}

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_metrics(rd):
    ms = {}
    for p in sorted(rd.glob("*_metrics.json")):
        m = json.loads(p.read_text())
        ms[m["system"]] = m
    return dict(sorted(ms.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def summary_tables(ms, rd):
    rows = [{
        "System": NICE.get(k, m["label"]),
        "WER (%)": round(100 * m["wer"], 2),
        "WER 95% CI": f"{100*m['wer_ci95'][0]:.1f}–{100*m['wer_ci95'][1]:.1f}",
        "CER (%)": round(100 * m["cer"], 2),
        "Sub (%)": round(100 * m["sub_rate"], 2),
        "Del (%)": round(100 * m["del_rate"], 2),
        "Ins (%)": round(100 * m["ins_rate"], 2),
        "Exact match (%)": round(100 * m["exact_match_rate"], 2),
        "RTF": m["rtf"],
        "Utterances": m["utterances"],
    } for k, m in ms.items()]
    df = pd.DataFrame(rows)
    df.to_csv(rd / "summary.csv", index=False)
    (rd / "summary.md").write_text(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
    log.info("\n%s", df.to_string(index=False))
    return df


def fig_wer(ms, fd):
    keys = list(ms)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric, title in [(axes[0], "wer", "Word error rate"), (axes[1], "cer", "Character error rate")]:
        vals = [100 * ms[k][metric] for k in keys]
        bars = ax.bar([NICE.get(k, k) for k in keys], vals, color=[COLORS.get(k, "#1f6f8b") for k in keys])
        if metric == "wer":
            lo = [100 * (ms[k]["wer"] - ms[k]["wer_ci95"][0]) for k in keys]
            hi = [100 * (ms[k]["wer_ci95"][1] - ms[k]["wer"]) for k in keys]
            ax.errorbar(range(len(keys)), vals, yerr=[lo, hi], fmt="none", ecolor="black", capsize=4, lw=1)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title + " (%) — lower is better")
        ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(fd / "fig_wer_comparison.png")
    plt.close(fig)


def fig_errors(ms, fd):
    keys = list(ms)
    s = [100 * ms[k]["sub_rate"] for k in keys]
    d = [100 * ms[k]["del_rate"] for k in keys]
    i = [100 * ms[k]["ins_rate"] for k in keys]
    names = [NICE.get(k, k) for k in keys]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(names, s, label="Substitutions", color="#1f6f8b")
    ax.barh(names, d, left=s, label="Deletions", color="#e8a33d")
    ax.barh(names, i, left=[a + b for a, b in zip(s, d)], label="Insertions", color="#c8553d")
    ax.set_xlabel("% of reference words")
    ax.set_title("Error composition")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "fig_error_types.png")
    plt.close(fig)


def fig_groups(m, fd):
    br = m.get("breakdown", {})
    present = [g for g in ("type", "dialect", "domain", "gender") if br.get(g)]
    groups = [g for g in present if len(br[g]) > 1] or present  # prefer groups that actually vary
    if not groups:
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3.4), squeeze=False)
    for ax, g in zip(axes[0], groups):
        items = sorted(br[g].items(), key=lambda kv: kv[1]["wer"])
        ax.barh([k for k, _ in items], [100 * v["wer"] for _, v in items], color="#1f6f8b")
        ax.set_title(f"WER (%) by {g}")
    fig.suptitle(NICE.get(m["system"], m["label"]), fontsize=10)
    fig.tight_layout()
    fig.savefig(fd / "fig_wer_by_group.png")
    plt.close(fig)


def fig_training(rd, fd):
    p = rd / "training_log.json"
    if not p.exists():
        return
    hist = json.loads(p.read_text())["log_history"]
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"], h.get("eval_wer")) for h in hist if "eval_loss" in h]
    fig, ax1 = plt.subplots(figsize=(6.5, 3.4))
    if tr:
        ax1.plot(*zip(*tr), label="train loss", color="#7b8794")
    if ev:
        ax1.plot([e[0] for e in ev], [e[1] for e in ev], "o-", label="validation loss", color="#1f6f8b")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss")
    if ev and ev[0][2] is not None:
        ax2 = ax1.twinx()
        ax2.plot([e[0] for e in ev], [100 * e[2] for e in ev], "s--", color="#c8553d", label="validation WER")
        ax2.set_ylabel("WER (%)")
        ax2.spines["right"].set_visible(True)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8)
    else:
        ax1.legend(frameon=False, fontsize=8)
    ax1.set_title("Training curves")
    fig.tight_layout()
    fig.savefig(fd / "fig_training_curves.png")
    plt.close(fig)


def fig_data(cfg, fd):
    pd_dir = resolve(cfg["data"]["processed_dir"])
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    found = False
    for s, c in [("train", "#1f6f8b"), ("validation", "#e8a33d"), ("test", "#c8553d")]:
        p = pd_dir / f"{s}.csv"
        if p.exists() and p.stat().st_size > 1:
            d = pd.read_csv(p)
            if len(d):
                ax.hist(d["duration"], bins=40, alpha=0.6, label=f"{s} ({len(d)} clips, {d['duration'].sum()/3600:.1f} h)", color=c)
                found = True
    if found:
        ax.set_xlabel("clip duration (s)")
        ax.set_ylabel("clips")
        ax.set_title("Prepared data: clip durations")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(fd / "fig_data_durations.png")
    plt.close(fig)


def confusions(rd, main, top=30):
    p = rd / f"{main}_predictions.csv"
    if not p.exists():
        return
    df = pd.read_csv(p).fillna("")
    cnt = Counter()
    for r, h in zip(df["ref"], df["hyp"]):
        if not r:
            continue
        out = jiwer.process_words(r, h)
        rw, hw = r.split(), h.split()
        for chunk in out.alignments[0]:
            if chunk.type == "substitute":
                for a, b in zip(rw[chunk.ref_start_idx:chunk.ref_end_idx], hw[chunk.hyp_start_idx:chunk.hyp_end_idx]):
                    cnt[(a, b)] += 1
    pd.DataFrame([{"reference": a, "hypothesis": b, "count": c} for (a, b), c in cnt.most_common(top)]).to_csv(
        rd / "top_confusions.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--main", default="finetuned", help="system used for group/confusion analysis")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    rd = resolve(cfg["evaluation"]["results_dir"])
    fd = rd / "figures"
    fd.mkdir(parents=True, exist_ok=True)

    fig_data(cfg, fd)
    fig_training(rd, fd)
    ms = load_metrics(rd)
    if ms:
        summary_tables(ms, rd)
        fig_wer(ms, fd)
        fig_errors(ms, fd)
        if args.main in ms:
            fig_groups(ms[args.main], fd)
        confusions(rd, args.main)
    log.info("Report written to %s", rd)


if __name__ == "__main__":
    main()
