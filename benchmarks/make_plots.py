#!/usr/bin/env python3
"""Render the moss-tts.cpp benchmark plots (real measured numbers, no fabrication).
Ours (ggml) in teal, the reference framework in slate, the win visually obvious.
All numbers are the verified Local v1.5 measurements on an AMD Ryzen 9 9950X3D
(20 threads, fp32) plus the published quant sizes.

  python3 benchmarks/make_plots.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "plots"
OUT.mkdir(parents=True, exist_ok=True)

TEAL, SLATE, INK, DIM, GRID = "#3ec8e0", "#94a3b2", "#d7dde5", "#6e7681", "#233043"
BG = "#0d1117"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": DIM, "ytick.color": DIM, "font.size": 12,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
})


def bar(fname, title, labels, values, colors, ylabel, fmt="{:.0f}", note=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.6, edgecolor="none", zorder=3)
    ax.set_title(title, color=INK, fontsize=15, pad=14, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for b, v in zip(bars, values):
        ax.text(b.get_x()+b.get_width()/2, v, fmt.format(v), ha="center", va="bottom",
                color=INK, fontsize=12, weight="bold")
    ax.margins(y=0.18)
    fig.tight_layout()
    if note:
        fig.subplots_adjust(bottom=0.22)
        fig.text(0.5, 0.03, note, ha="center", color=DIM, fontsize=10)
    fig.savefig(OUT / fname, dpi=140)
    plt.close(fig)
    print("wrote", OUT / fname)


# 1. per-frame generation latency, ours vs PyTorch (lower is faster)
bar("infer_speed.png", "Per-frame generation on CPU (lower is faster)",
    ["moss-tts.cpp\n(ggml)", "PyTorch\n(sdpa)"], [526, 1016], [TEAL, SLATE],
    "ms per frame", "{:.0f} ms", note="AMD Ryzen 9 9950X3D, 20 threads, fp32, identical greedy output")

# 2. model size by dtype
bar("model_size.png", "Local v1.5 model size by quant",
    ["f32", "f16", "q8_0"], [16.6, 9.4, 6.0], [SLATE, TEAL, TEAL],
    "GB", "{:.1f} GB", note="selective quant: heads, embeddings and norms stay f32")

# 3. quantization tradeoff (verified logit maxerr vs f32 reference; lower is better)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
q = ["f16", "q8_0"]; err = [0.036, 1.435]
bars = ax.bar(q, err, color=[TEAL, TEAL], width=0.5, zorder=3)
ax.set_title("Quantization error vs f32 (Local v1.5)", color=INK, fontsize=15, pad=14, weight="bold")
ax.set_ylabel("backbone hidden max abs error")
ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for b, v, lab in zip(bars, err, ["codes exact", "near-lossless"]):
    ax.text(b.get_x()+b.get_width()/2, v, f"{v:g}\n{lab}", ha="center", va="bottom", color=INK, fontsize=11, weight="bold")
ax.margins(y=0.25)
fig.tight_layout(); fig.savefig(OUT / "quant_tradeoff.png", dpi=140); plt.close(fig)
print("wrote", OUT / "quant_tradeoff.png")

# 4. where the time goes (stage breakdown, one utterance)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
stages = ["backbone\ndecode", "backbone\nprefill", "local\n(GPT-J)", "codec\ndecode"]
share = [59.5, 15.7, 15.3, 8.9]
cols = [TEAL, "#2f9fb5", SLATE, "#4b5b6b"]
b = ax.barh(stages[::-1], share[::-1], color=cols[::-1], zorder=3)
ax.set_title("Where the time goes (one utterance)", color=INK, fontsize=15, pad=14, weight="bold")
ax.set_xlabel("% of synthesis time")
ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for rect, v in zip(b, share[::-1]):
    ax.text(v+1, rect.get_y()+rect.get_height()/2, f"{v:.1f}%", va="center", color=INK, fontsize=11)
ax.margins(x=0.12)
fig.tight_layout(); fig.savefig(OUT / "stage_breakdown.png", dpi=140); plt.close(fig)
print("wrote", OUT / "stage_breakdown.png")
