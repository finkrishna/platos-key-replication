"""Render figures/imprint_controls.png from results/i4/results.json. Usage: python scripts/make_imprint_chart.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/i4/results.json").read_text())
tp = R["directions"]["smol_to_q15"]["test_pooled"]
i4d = R["i4d"]
def pct(o): return 100.0 * o["overall"]["k"] / o["overall"]["n"]
n_test = tp["FULL"]["overall"]["n"]
dkn = i4d["donor_knows_nothing"]
dkn_full, dkn_shuf = pct(dkn["FULL"]), pct(dkn["SHUF"])
rows = [
    ("Shuffled map (original control)",       pct(tp["SHUF"]), False),
    ("Recipient's own bare subject",          pct(tp["SELF-BARE"]), False),
    ("Random push, same size",                pct(i4d["test"]["arms"]["RAND-DIR"]), False),
    ("Donor, wrong subject (same relation)",  pct(i4d["test"]["arms"]["WRONG-SUBJ-DONOR"]), False),
    ("Donor, bare subject (no question)",     pct(tp["BARE-D"]), False),
    ("Donor, full question (Imprint)",        pct(tp["FULL"]), True),
]

ACCENT, MUTED, TEXT, TEXT2, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
h = 0.62
for i, (label, v, hl) in enumerate(rows):
    y = i
    ax.add_patch(FancyBboxPatch((0, y - h/2), v, h, boxstyle="round,pad=0,rounding_size=0.35",
                                mutation_aspect=1/12, linewidth=0, facecolor=ACCENT if hl else MUTED))
    ax.text(v + 0.6, y, f"{v:.1f}%", va="center", ha="left", color=TEXT,
            fontsize=15, fontweight="bold" if hl else "normal")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows], color=TEXT)
for t, r in zip(ax.get_yticklabels(), rows):
    if r[2]: t.set_fontweight("bold")
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(0, 40)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
ax.tick_params(axis="x", colors=TEXT2, labelsize=12, length=0)
ax.tick_params(axis="y", length=0, pad=10)
ax.grid(axis="x", color=GRID, linewidth=1); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
fig.text(0.02, 0.95, "What does Plato's Imprint actually transfer?", fontsize=21, fontweight="bold", color=TEXT, ha="left")
fig.text(0.02, 0.895, "Share of the recipient's missed facts recovered after a closed-form weight edit, by what was written in",
         fontsize=13, color=TEXT2, ha="left")
fig.text(0.02, 0.03, f"SmolLM2-1.7B → Qwen2.5-1.5B · {n_test} CounterFact facts (3 batches) · facts both models miss: {dkn_full:.0f}% vs {dkn_shuf:.0f}% (n.s.) · "
         "small-scale, agent-run replication",
         fontsize=10.5, color=TEXT2, ha="left")
plt.subplots_adjust(left=0.37, right=0.97, top=0.85, bottom=0.12)
out = ROOT / "figures/imprint_controls.png"
fig.savefig(out, facecolor="white"); print(out)
