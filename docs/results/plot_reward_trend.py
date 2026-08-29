#!/usr/bin/env python3
"""Render the focused reward trend used by the public reference-run notes."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "aggregate_training_metrics.csv"
OUTPUT_PATH = ROOT / "reward_trend_zoomed.png"
WINDOW = 7


def load_series() -> tuple[np.ndarray, np.ndarray]:
    steps: list[int] = []
    rewards: list[float] = []
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row["all_trajectory_reward"]
            if value:
                steps.append(int(row["step"]))
                rewards.append(float(value))
    return np.asarray(steps), np.asarray(rewards)


def centered_mean(values: np.ndarray, window: int) -> np.ndarray:
    radius = window // 2
    return np.asarray(
        [
            values[max(0, index - radius) : min(len(values), index + radius + 1)].mean()
            for index in range(len(values))
        ]
    )


def phase_mean(steps: np.ndarray, values: np.ndarray, start: int, end: int) -> float:
    mask = (steps >= start) & (steps <= end)
    return float(values[mask].mean())


def main() -> None:
    steps, rewards = load_series()
    smooth = centered_mean(rewards, WINDOW)
    early_start, early_end = 10, 19
    late_start, late_end = 80, 94
    early = phase_mean(steps, rewards, early_start, early_end)
    late = phase_mean(steps, rewards, late_start, late_end)
    delta = late - early

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    blue = "#0072B2"
    orange = "#D55E00"
    green = "#009E73"
    gray = "#666666"

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.8), sharex=True, constrained_layout=True)
    fig.suptitle(
        "All-candidate trajectory reward: early dip and subsequent recovery",
        fontsize=13,
        fontweight="bold",
    )

    full, zoom = axes
    full.plot(
        steps,
        rewards,
        color=blue,
        alpha=0.24,
        linewidth=1.0,
        marker="o",
        markersize=2.5,
        label="Raw observation",
    )
    full.plot(
        steps,
        smooth,
        color=blue,
        linewidth=2.6,
        label=f"Centered {WINDOW}-step moving average",
    )
    full.set_ylim(0.0, max(0.42, float(rewards.max()) * 1.08))
    full.set_ylabel("Raw reward")
    full.set_title("(a) Full reward scale with every observation", loc="left")
    full.legend(loc="upper left", frameon=False, ncol=2)

    zoom.plot(steps, smooth, color=blue, linewidth=2.8, zorder=3)
    zoom.scatter(steps, smooth, color=blue, s=8, alpha=0.55, zorder=3)
    zoom.axvspan(early_start, early_end, color=orange, alpha=0.08, linewidth=0)
    zoom.axvspan(late_start, late_end, color=green, alpha=0.08, linewidth=0)
    zoom.hlines(
        early,
        early_start,
        early_end,
        color=orange,
        linewidth=2.2,
        label=f"Step {early_start}-{early_end} mean = {early:.3f}",
    )
    zoom.hlines(
        late,
        late_start,
        late_end,
        color=green,
        linewidth=2.2,
        label=f"Step {late_start}-{late_end} mean = {late:.3f}",
    )
    annotation_x = 31
    zoom.annotate(
        "",
        xy=(annotation_x, late),
        xytext=(annotation_x, early),
        arrowprops={"arrowstyle": "<|-|>", "color": gray, "lw": 1.2},
    )
    zoom.text(
        annotation_x + 1.5,
        (early + late) / 2,
        f"+{delta:.3f} reward\n(+{delta * 100:.1f} percentage points)",
        ha="left",
        va="center",
        color=gray,
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )
    zoom.set_ylim(float(smooth.min()) - 0.012, float(smooth.max()) + 0.025)
    zoom.set_ylabel("Smoothed reward")
    zoom.set_xlabel("Training step")
    zoom.set_title("(b) Zoomed nonzero y-axis for trend inspection", loc="left")
    zoom.text(
        0.99,
        0.04,
        "Nonzero y-axis; phase means use raw observations",
        transform=zoom.transAxes,
        ha="right",
        va="bottom",
        color=gray,
        fontsize=8.5,
    )
    zoom.legend(loc="upper left", frameon=False)

    for axis in axes:
        axis.axvline(20, color=gray, linestyle=(0, (3, 3)), linewidth=1.1)
        axis.text(20.6, axis.get_ylim()[1], "resume", color=gray, va="top", fontsize=8.5)
        axis.axvspan(93.5, 94.5, color="#BDBDBD", alpha=0.16, linewidth=0)
        axis.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.75)
        axis.set_xlim(-1, 95)

    full.text(
        94,
        full.get_ylim()[1] * 0.93,
        "rollout only",
        rotation=90,
        ha="center",
        va="top",
        color=gray,
        fontsize=8,
    )

    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "Matplotlib", "Title": "BroRL reference reward trend"},
    )
    print(
        f"wrote {OUTPUT_PATH} early={early:.6f} late={late:.6f} "
        f"delta={delta:.6f}"
    )


if __name__ == "__main__":
    main()
