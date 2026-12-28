"""Plots shared by both models, so all figures in the slides look the same."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _finish(fig, ax, path, title):
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def learning_curves(groups, path, title, target=None):
    """groups: {label: [evals.csv, ...]}. Line = mean over runs, band = lowest to highest run."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, files in groups.items():
        runs = pd.concat([pd.read_csv(f).set_index("steps")["mean_pipes"] for f in files], axis=1)
        line = ax.plot(runs.index, runs.mean(axis=1), label=label)[0]
        if runs.shape[1] > 1:
            ax.fill_between(runs.index, runs.min(axis=1), runs.max(axis=1), alpha=0.2, color=line.get_color())
    if target is not None:
        ax.axhline(target, color="black", linestyle="--", linewidth=1, label=f"simple rule ({target:.1f})")
    ax.set_xlabel("training steps")
    ax.set_ylabel("pipes passed (mean of 20 tuning games)")
    ax.legend()
    return _finish(fig, ax, path, title)


def score_bars(scores, path, title, errors=None):
    """scores: {label: mean pipes}. errors: {label: std}, optional."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = list(scores)
    bars = ax.bar(labels, scores.values(), yerr=[errors.get(k, 0) for k in labels] if errors else None, capsize=4)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_ylabel("pipes passed (mean)")
    ax.tick_params(axis="x", rotation=15)
    return _finish(fig, ax, path, title)
