"""Learning curves (mean ± std over training seeds) and LaTeX comparison table.
Compare baselines + dqn with plots"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASELINES = ("fixed5", "threshold", "personal")
METRICS = ("reward", "cost", "drop_rate", "switches")
HIGHER_IS_BETTER = {"reward": True, "cost": False, "drop_rate": False, "switches": False}
FMT = {"reward": ".2f", "cost": ".2f", "drop_rate": ".5f", "switches": ".2f"}


def draw_mean_std(ax, per_seed: pd.DataFrame, **style) -> None:
    """Mean over training seeds (one column per seed) with a ± std band."""
    mean, std = per_seed.mean(axis=1), per_seed.std(axis=1)
    line, = ax.plot(mean.index, mean, **style)
    ax.fill_between(mean.index, mean - std, mean + std, alpha=0.25, color=line.get_color())


def draw_baselines(ax, baselines: pd.DataFrame, col: str) -> None:
    """Baselines do not learn: horizontal reference lines (evaluation seeds)."""
    for i, policy in enumerate(BASELINES):
        rows = baselines[baselines["policy"] == policy]
        if not rows.empty:
            ax.axhline(rows[col].mean(), ls="--", lw=1, label=policy, color=f"C{i + 1}")


def save_figure(fig, axes, title: str, out: Path) -> None:
    for ax in axes.flat:
        ax.set_xlabel("day (episode)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_training_curves(train: pd.DataFrame, baselines: pd.DataFrame, out: Path,
                         scenario: str, smooth: int) -> None:
    """Epsilon-greedy behaviour during training."""
    columns = ["reward", "mean_loss", "cost", "drop_rate", "switches", "epsilon"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, col in zip(axes.flat, columns):
        # one curve per training seed, smoothed, then mean ± std across seeds
        per_seed = train.pivot(index="day", columns="train_seed", values=col)
        if col != "epsilon":  # deterministic schedule: no smoothing
            per_seed = per_seed.rolling(smooth, min_periods=1).mean()
        draw_mean_std(ax, per_seed, label=f"DQN (n={per_seed.shape[1]} seeds)")
        if col in METRICS:
            draw_baselines(ax, baselines, col)
        ax.set_title(col)
    save_figure(fig, axes, f"Training, ε-greedy - {scenario} (mean ± std over training seeds, "
                f"moving average {smooth} days)", out)


def plot_validation_curves(train: pd.DataFrame, baselines: pd.DataFrame, out: Path,
                           scenario: str) -> None:
    """Greedy policy (epsilon = 0) on the fixed validation seeds, not smoothed."""
    val = train.dropna(subset=["val_reward"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, col in zip(axes.flat, METRICS):
        per_seed = val.pivot(index="day", columns="train_seed", values=f"val_{col}")
        draw_mean_std(ax, per_seed, marker="o", ms=3,
                      label=f"DQN (n={per_seed.shape[1]} seeds)")
        draw_baselines(ax, baselines, col)
        ax.set_title(col)
    save_figure(fig, axes, f"Validation, greedy - {scenario} "
                "(mean ± std over training seeds)", out)


def latex_table(baselines: pd.DataFrame, dqn: pd.DataFrame, scenario: str, dqn_name: str) -> str:
    stats = {}
    for policy in BASELINES:
        rows = baselines[baselines["policy"] == policy]
        if not rows.empty:  # mean (std) over evaluation episodes
            stats[policy] = {m: (rows[m].mean(), rows[m].std(ddof=0)) for m in METRICS}
    if dqn is not None:  # mean over all episodes, std between training runs
        run_means = dqn.groupby("train_seed")[list(METRICS)].mean()
        stats[dqn_name] = {m: (dqn[m].mean(), run_means[m].std(ddof=0)) for m in METRICS}

    best = {m: (max if HIGHER_IS_BETTER[m] else min)(s[m][0]
                                                     for s in stats.values()) for m in METRICS}
    lines = [r"\begin{table}[H]", r"    \centering", r"    \small",
             r"    \begin{tabular}{lrrrr}", r"        \toprule",
             r"        \textbf{Policy} & \textbf{Reward} & \textbf{Cost} & "
             r"\textbf{Drop rate} & \textbf{Switches} \\", r"        \midrule"]
    for policy, s in stats.items():
        cells = []
        for m in METRICS:
            mean, std = s[m]
            value = format(mean, FMT[m])
            if mean == best[m]:
                value = rf"\mathbf{{{value}}}"
            cells.append(rf"${value} \ ({format(std, FMT[m])})$")
        label = policy.replace("_", r"\_")
        lines.append(f"        {label} & " + " & ".join(cells) + r" \\")
    scenario_tex = scenario.replace("_", r"\_")
    lines += [r"        \bottomrule", r"    \end{tabular}",
              rf"    \caption{{Evaluation results on the {scenario_tex} workload profile.}}",
              rf"    \label{{tab:{scenario}_comparison}}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--scenario", choices=["daily", "volatile", "shifted_peak"], required=True)
    parser.add_argument("--dqn_name", default="dqn_mlp")
    parser.add_argument("--smooth", type=int, default=5, help="moving-average window (days)")
    args = parser.parse_args()

    d, s, n = args.input_dir, args.scenario, args.dqn_name
    baselines = pd.read_csv(d / f"eval_baselines_{s}.csv")
    dqn_eval = pd.read_csv(d / f"eval_{n}_{s}.csv") if (d / f"eval_{n}_{s}.csv").is_file() else None
    train_file = d / f"train_{n}_{s}.csv"

    if train_file.is_file():
        train = pd.read_csv(train_file)
        plot_training_curves(train, baselines, d / f"training_curves_{n}_{s}.png", s, args.smooth)
        if "val_reward" in train.columns and train["val_reward"].notna().any():
            plot_validation_curves(train, baselines, d / f"validation_curves_{n}_{s}.png", s)

    table = latex_table(baselines, dqn_eval, s, n)
    (d / f"table_{n}_{s}.tex").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
