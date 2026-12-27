#!/usr/bin/env python3
"""Redraw the README figures from a finished run: python scripts/figures.py work docs"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from crimecast.config import Paths
from crimecast.pipeline import RiskMap

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c2c2c2"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RISK = LinearSegmentedColormap.from_list("risk", ["#eef4fc", "#9dc8f7", "#257de0", "#0e3d7e"])
NAMES = {
    "lightgbm_poisson": "LightGBM",
    "torch_poisson": "PyTorch",
    "prospective_hotspot": "Prospective hotspotting",
    "kde_3m": "Kernel density, 3 months",
    "ewma_hl3": "Weighted recent average",
    "historical_mean": "Long-run average",
    "persistence": "Last month's map",
}
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GREY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.dpi": 160,
        "savefig.facecolor": "white",
    }
)


def title(fig, head: str, sub: str) -> None:
    fig.text(0.02, 0.965, head, fontsize=14.5, weight="bold", va="top", color=INK)
    fig.text(0.02, 0.965 - 0.36 / fig.get_figheight(), sub, fontsize=10.5, va="top", color=MUTED)


def risk_map(work: Path, out: Path) -> None:
    rm = RiskMap(Paths(root=work))
    d = rm.score_latest()  # fitted on earlier months only
    top = d.nlargest(int(0.05 * len(d)), "score")
    hit = top.y.sum() / d.y.sum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.1))
    shape = (d.cy.max() - d.cy.min() + 1, d.cx.max() - d.cx.min() + 1)
    row, col = d.cy - d.cy.min(), d.cx - d.cx.min()

    risk = np.full(shape, np.nan)
    risk[row, col] = np.sqrt(d.score)  # square root keeps the quiet cells visible
    axes[0].imshow(risk, origin="lower", cmap=RISK, interpolation="nearest")
    axes[0].set_title("Forecast risk", loc="left", fontsize=12, color=INK)

    chosen = np.full(shape, np.nan)
    chosen[row, col] = 0.0
    chosen[top.cy - d.cy.min(), top.cx - d.cx.min()] = 0.55
    axes[1].imshow(chosen, origin="lower", cmap=RISK, interpolation="nearest", vmin=0, vmax=1)
    happened = d[d.y > 0]
    axes[1].scatter(
        happened.cx - d.cx.min(), happened.cy - d.cy.min(), s=5 * happened.y, color=ORANGE, lw=0
    )
    axes[1].set_title(
        "The 5% of cells to patrol, and the burglaries that followed",
        loc="left", fontsize=12, color=INK,
    )  # fmt: skip
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.02, wspace=0.05)
    title(
        fig,
        f"{hit:.0%} of the month's burglaries fell inside the chosen 5%",
        f"Synthetic city, {d.month.iloc[0]}, 150 m cells. The model saw earlier months only.",
    )
    fig.savefig(out / "risk-map.png")


def models(work: Path, out: Path) -> None:
    d = pd.read_csv(work / "reports" / "backtest_summary.csv").sort_values("hit_rate_5pct")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    learned = d.model.isin(["lightgbm_poisson", "torch_poisson"])
    ax.barh([NAMES[m] for m in d.model], 100 * d.hit_rate_5pct, height=0.6,
            color=np.where(learned, BLUE, GREY))  # fmt: skip
    for i, v in enumerate(d.hit_rate_5pct):
        ax.text(100 * v + 0.6, i, f"{100 * v:.1f}%", va="center", color=INK)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 56)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_xlabel("Share of next month's burglaries caught in 5% of the map")
    fig.subplots_adjust(left=0.24, right=0.97, top=0.8, bottom=0.14)
    title(
        fig,
        "LightGBM wins, but only just",
        "Mean of 12 monthly forecasts on synthetic data. Blue is learned, grey is a standard method.",
    )
    fig.savefig(out / "models.png")


def feedback(work: Path, out: Path) -> None:
    d = pd.DataFrame(json.loads((work / "reports" / "audit.json").read_text())["feedback"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for ax, col, head, colour in (
        (axes[0], "gini_recorded", "Recorded crime looks more concentrated (Gini)", BLUE),
        (axes[1], "share_of_latent_crime_covered", "Patrols cover less of the real crime", ORANGE),
    ):
        ax.plot(d["round"], d[col], "-o", color=colour, lw=2, ms=7, mec="white", mew=1.5)
        for i in (0, len(d) - 1):
            ax.annotate(f"{d[col].iloc[i]:.2f}", (d["round"].iloc[i], d[col].iloc[i]),
                        xytext=(0, 11), textcoords="offset points", ha="center", color=INK)  # fmt: skip
        ax.set_title(head, loc="left", fontsize=11.5, color=INK)
        ax.set_xlabel("Rounds of patrolling where the model points")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.margins(0.09, 0.28)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.14, wspace=0.18)
    title(
        fig,
        "Left alone, the system grows surer and less useful",
        "Real crime is held fixed. Only the chance of recording it rises where patrols go. Simulated.",
    )
    fig.savefig(out / "feedback-loop.png")


if __name__ == "__main__":
    work, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for draw in (risk_map, models, feedback):
        draw(work, out)
