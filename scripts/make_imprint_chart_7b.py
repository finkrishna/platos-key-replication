"""Render figures/imprint_controls_7b.png from the I7 result JSON.

Usage: python scripts/make_imprint_chart_7b.py

The wrong-subject bar is the I7c correction. The other bars are the frozen Stage 1 arms.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
stage1 = json.loads((ROOT / "results/i7/stage1_v2.json").read_text())
i7c = json.loads((ROOT / "results/i7/i7c_results.json").read_text())

def pct(block):
    overall = block["overall"]
    return 100.0 * overall["k"] / overall["n"]

def rows_for(direction):
    test = stage1["directions"][direction]["test"]
    wrong = i7c["directions"][direction]["test"]["WRONG-SUBJ-DONOR"]
    return [
        ("Shuffled map (original control)", pct(test["SHUF"]), False),
        ("Recipient's own bare subject", pct(test["SELF-BARE"]), False),
        ("Random push, same size", pct(test["RAND-DIR"]), False),
        ("Donor, wrong subject (corrected)", pct(wrong), False),
        ("Donor, bare subject (no question)", pct(test["BARE-D"]), False),
        ("Donor, full question (Imprint)", pct(test["FULL"]), True),
    ]

panels = [
    ("mistral_to_qwen", "Mistral-7B → Qwen2.5-7B"),
    ("qwen_to_mistral", "Qwen2.5-7B → Mistral-7B"),
]

ACCENT, MUTED, TEXT, TEXT2, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.9), dpi=150)
fig.patch.set_facecolor("white")
h = 0.62
for ax, (direction, title) in zip(axes, panels):
    rows = rows_for(direction)
    ax.set_facecolor("white")
    for i, (_label, v, hl) in enumerate(rows):
        ax.add_patch(FancyBboxPatch(
            (0, i - h / 2), v, h, boxstyle="round,pad=0,rounding_size=0.35",
            mutation_aspect=1 / 12, linewidth=0, facecolor=ACCENT if hl else MUTED,
        ))
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", ha="left", color=TEXT,
                fontsize=13, fontweight="bold" if hl else "normal")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=TEXT, fontsize=11)
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row[2]:
            tick.set_fontweight("bold")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 48)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.tick_params(axis="x", colors=TEXT2, labelsize=11, length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", color=TEXT, fontsize=14, fontweight="bold", pad=12)

fig.text(0.02, 0.96, "At 7B, what does the edit transfer?", fontsize=21, fontweight="bold", color=TEXT, ha="left")
fig.text(0.02, 0.915, "Share of the recipient's missed facts recovered after a closed-form weight edit, by what was written in",
         fontsize=12, color=TEXT2, ha="left")
fig.text(0.02, 0.03,
         "Mistral-7B ↔ Qwen2.5-7B · 300 CounterFact facts each way · wrong-subject bar is the corrected extra pool · "
         "one pair, agent-run",
         fontsize=10.5, color=TEXT2, ha="left")
plt.subplots_adjust(left=0.20, right=0.98, top=0.84, bottom=0.12, wspace=0.55)
out = ROOT / "figures/imprint_controls_7b.png"
fig.savefig(out, facecolor="white")
print(out)
