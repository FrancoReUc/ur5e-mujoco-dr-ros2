#!/usr/bin/env python
"""Plot training reward and evaluation success rate from a run's CSV logs."""

import argparse
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, VERMILLION = "#0072B2", "#D55E00"  # Okabe-Ito
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e4e4e4"


def read(path: Path) -> dict[str, list[float]]:
    with path.open() as file:
        rows = list(csv.DictReader(file))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    run = ROOT / "outputs" / "runs" / args.run_name
    progress, evals = read(run / "progress.csv"), read(run / "eval.csv")
    meta = json.loads((run / "meta.json").read_text())

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, layout="constrained")
    top.plot([t / 1e6 for t in progress["timesteps"]], progress["ep_reward_mean"], color=BLUE, lw=2)
    top.set_ylabel("Episode reward")
    top.set_title("Training reward (mean of the last 100 episodes)", loc="left", fontsize=11)
    bottom.plot([t / 1e6 for t in evals["timesteps"]], [100 * s for s in evals["success_rate"]],
                color=VERMILLION, lw=2, marker="o", ms=5)
    bottom.set_ylabel("Success rate (%)")
    bottom.set_ylim(-4, 104)
    bottom.set_title(f"Evaluation success ({meta['eval_episodes']} deterministic episodes, fixed seeds)",
                     loc="left", fontsize=11)
    bottom.set_xlabel("Environment steps (millions)")
    for ax in (top, bottom):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for name in ("early", "mid", "best"):
        step = meta["checkpoints"][name]["timesteps"] / 1e6
        for ax in (top, bottom):
            ax.axvline(step, color=MUTED, lw=1, ls=":")
        top.annotate(name, (step, 0.98), xycoords=("data", "axes fraction"), color=MUTED,
                     fontsize=9, ha="right", va="top", xytext=(-3, 0), textcoords="offset points")
    if frac := meta.get("dr_curriculum_frac"):
        end = frac * meta["requested_timesteps"] / 1e6
        for ax in (top, bottom):
            ax.axvspan(0, end, color=MUTED, alpha=0.08, lw=0)
            ax.axvline(end, color=INK, lw=1.2, ls="--")
        top.annotate("DR curriculum ramp ends", (end, 0.04), xycoords=("data", "axes fraction"), color=INK,
                     fontsize=9, ha="left", va="bottom", xytext=(4, 0), textcoords="offset points")
    fig.suptitle(f"{meta['algo'].upper()} on {Path(meta['config']).name}, seed {meta['seed']}: "
                 f"{meta['timesteps'] / 1e6:.1f}M steps in {meta['wall_clock_s'] / 60:.1f} min")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
