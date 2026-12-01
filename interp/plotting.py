"""Plots drawn from the same arrays that are written to results.json."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_logit_lens(path: Path, lens: dict, title: str) -> None:
    layers = lens["layer_index"]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(layers, lens["median_rank"], marker="o", color="C0", label="median rank")
    axis.set_xlabel("decoder layer output")
    axis.set_ylabel("median rank of answer token")
    axis.set_title(title)
    twin = axis.twinx()
    twin.plot(layers, lens["median_probability"], marker="s", color="C1", label="median probability")
    twin.set_ylabel("median probability")
    lines = axis.get_lines() + twin.get_lines()
    axis.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _panel(axis, matrix: np.ndarray, categories: list[str], subtitle: str) -> None:
    image = axis.imshow(matrix, aspect="auto", origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
    axis.set_xticks(range(len(categories)))
    axis.set_xticklabels(categories, rotation=30, ha="right")
    axis.set_ylabel("decoder layer")
    axis.set_title(subtitle)
    return image


def plot_trace(path: Path, trace: dict, title: str) -> None:
    panels = [("residual probability", trace["heatmap"])]
    for kind, label in (("mlp_heatmap", "MLP restore"), ("attn_heatmap", "attention restore")):
        block = trace.get(kind)
        if isinstance(block, dict) and "mean_probability" in block:
            panels.append((label, block))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 6), squeeze=False)
    image = None
    for axis, (subtitle, block) in zip(axes[0], panels):
        categories = block["categories"]
        matrix = np.array(
            [[np.nan if value is None else value for value in row] for row in block["mean_probability"]],
            dtype=np.float64,
        )
        image = _panel(axis, matrix, categories, subtitle)
    fig.suptitle(title)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, label="mean P(answer)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
