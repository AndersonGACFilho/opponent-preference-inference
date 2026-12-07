"""Figures for the omega-hat agent vs MO-PPO: learning curves, test utility, heatmaps, inference.

Reads the training logs and evaluation CSVs written by `train_mo_ppo.py`, `train_belief_agent.py`
and `evaluate_agent.py`, plus `results/phase0_identification.csv`. Writes PNGs to
`results/figures/` (git-ignored).

Example:
    uv run python scripts/plot_results.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from opponent_inference.evaluate import summarize  # noqa: E402
from opponent_inference.solver import load_q_tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {"mo_ppo": "MO-PPO", "oracle": "oracle", "belief": "ω̂ agent",
          "belief_grid": "ω̂ agent (full grid)"}
COLORS = {"mo_ppo": "#7f8c8d", "oracle": "#2ca02c", "belief": "#1f77b4",
          "belief_grid": "#ff7f0e"}
OUTCOMES = ("win_rate", "draw_rate", "loss_rate")


def omega_text(w: np.ndarray) -> str:
    """Omega as '(0.25, 0.00, 0.75)', for axis labels."""
    return "(" + ", ".join(f"{x:.2f}" for x in w) + ")"


def omega_compact(w: np.ndarray) -> str:
    """Omega as '(.25,0,.75)', short enough to fit under narrow heatmap columns."""
    return "(" + ",".join(f"{x:g}".removeprefix("0") if 0 < x < 1 else f"{x:g}" for x in w) + ")"


def learning_curves(results: Path, out: Path, window: int = 20) -> None:
    """Mean utility during training, averaged over seeds (band = min/max over seeds)."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for agent, label in AGENTS.items():
        logs = []
        for path in sorted((results / agent).glob("seed*/train_log.csv")):
            log = pd.read_csv(path)
            log["mean_utility"] = log["mean_utility"].rolling(window, min_periods=1).mean()
            logs.append(log.set_index("global_step")["mean_utility"])
        if not logs:
            continue
        curves = pd.concat(logs, axis=1)
        mean = curves.mean(axis=1)
        ax.plot(mean.index, mean.values, color=COLORS[agent], label=f"{label} (n={len(logs)})")
        ax.fill_between(mean.index, curves.min(axis=1), curves.max(axis=1),
                        color=COLORS[agent], alpha=0.2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"mean training utility (moving average, {window} updates)")
    ax.set_title("Learning curves (train opponents)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def test_utility_by_opponent(df: pd.DataFrame, weights: np.ndarray, out: Path) -> None:
    """Mean utility on each test opponent with 95% CI over seeds."""
    stats = summarize(df, by=["agent", "opponent_id"])
    opponents = sorted(stats["opponent_id"].unique())
    agents = [a for a in AGENTS if a in set(stats["agent"])]
    width = 0.8 / len(agents)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, agent in enumerate(agents):
        sub = stats[stats["agent"] == agent].set_index("opponent_id").loc[opponents]
        x = np.arange(len(opponents)) + (i - (len(agents) - 1) / 2) * width
        ax.bar(x, sub["mean_utility_mean"], width, yerr=sub["mean_utility_ci95"], capsize=4,
               color=COLORS[agent], label=AGENTS[agent])
    ax.set_xticks(np.arange(len(opponents)))
    ax.set_xticklabels([f"opponent {k}\nω = {omega_text(weights[k])}" for k in opponents])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("mean utility (ω·R)")
    ax.set_title("Test utility per opponent (95% CI over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def outcome_rates(df: pd.DataFrame, out: Path) -> None:
    """Win, draw and loss rates per agent, with 95% CI over seeds."""
    agents = [a for a in AGENTS if a in set(df["agent"])]
    stats = summarize(df, by=["agent"]).set_index("agent").loc[agents]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    width = 0.8 / len(OUTCOMES)
    for i, outcome in enumerate(OUTCOMES):
        x = np.arange(len(agents)) + (i - 1) * width
        ax.bar(x, stats[f"{outcome}_mean"], width,
               yerr=stats[f"{outcome}_ci95"], capsize=4,
               label=outcome.replace("_rate", ""))
    ax.set_xticks(np.arange(len(agents)))
    ax.set_xticklabels([AGENTS[a] for a in agents])
    ax.set_ylabel("fraction of games")
    ax.set_title("Test outcomes (95% CI over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def utility_heatmaps(df: pd.DataFrame, weights: np.ndarray, out: Path) -> None:
    """Utility per (own omega, test opponent): MO-PPO, omega-hat agent, and their difference."""
    cell = df.groupby(["agent", "own_omega_id", "opponent_id"])["mean_utility"].mean().unstack(
        "opponent_id")
    grids = {agent: cell.loc[agent] for agent in ("mo_ppo", "belief")}
    diff = grids["belief"] - grids["mo_ppo"]
    labels = [f"({w[0]:.2f},{w[1]:.2f},{w[2]:.2f})" for w in weights]
    opponents = list(diff.columns)
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.5))
    vmax = max(abs(grids["mo_ppo"].values).max(), abs(grids["belief"].values).max())
    panels = [
        (grids["mo_ppo"], "MO-PPO", "RdBu", -vmax, vmax),
        (grids["belief"], "ω̂ agent", "RdBu", -vmax, vmax),
        (diff, "ω̂ − MO-PPO", "PiYG", -np.abs(diff.values).max(), np.abs(diff.values).max()),
    ]
    for ax, (grid, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(grid.values, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(opponents)))
        ax.set_xticklabels([f"opp {k}\n{omega_compact(weights[k])}" for k in opponents],
                           fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(labels), fontsize=8)
        ax.set_xlabel("test opponent")
        fig.colorbar(im, ax=ax, fraction=0.046)
    axes[0].set_ylabel("agent's own ω")
    fig.suptitle("Utility per own ω and test opponent (mean over sides and seeds)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def inference_quality(phase0: Path, out: Path) -> None:
    """Posterior mass on the true behaviour group after 1, 2, 4 and 8 opponent moves."""
    df = pd.read_csv(phase0)
    moves = [1, 2, 4, 8]
    cols = [f"mass_after_{m}" for m in moves]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for _, row in df.iterrows():
        ax.plot(moves, row[cols].values.astype(float), color="#bbbbbb", lw=1)
    ax.plot(moves, df[cols].astype(float).mean(), color="#1f77b4", lw=2.5,
            label="mean of the 15 opponents")
    ax.axhline(0.9, color="red", ls="--", label="identification threshold (0.9)")
    ax.set_xlabel("opponent moves observed")
    ax.set_ylabel("posterior mass on the true behaviour group")
    ax.set_ylim(0, 1)
    ax.set_xticks(moves)
    ax.set_title("Opponent identification by the filter (random agent, τ = 0.1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def regret_by_opponent(df: pd.DataFrame, br: pd.DataFrame, weights: np.ndarray,
                       out: Path) -> None:
    """Mean regret (best-response value - utility) per test opponent, 95% CI over seeds."""
    cells = df.merge(br, on=["own_omega_id", "opponent_id", "side"])
    cells = cells.assign(regret=cells["br_value"] - cells["mean_utility"])
    per_seed = cells.groupby(["agent", "opponent_id", "seed"])["regret"].mean().reset_index()
    opponents = sorted(per_seed["opponent_id"].unique())
    agents = [a for a in AGENTS if a in set(per_seed["agent"])]
    width = 0.8 / len(agents)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, agent in enumerate(agents):
        g = per_seed[per_seed["agent"] == agent].groupby("opponent_id")["regret"]
        mean, sem, n = g.mean().loc[opponents], g.sem().loc[opponents], g.count().loc[opponents]
        ci = sem * np.array([stats.t.ppf(0.975, m - 1) if m > 1 else np.nan for m in n])
        x = np.arange(len(opponents)) + (i - (len(agents) - 1) / 2) * width
        ax.bar(x, mean, width, yerr=ci, capsize=4, color=COLORS[agent], label=AGENTS[agent])
    ax.set_xticks(np.arange(len(opponents)))
    ax.set_xticklabels([f"opponent {k}\nω = {omega_text(weights[k])}" for k in opponents])
    ax.set_ylabel("regret (best response − utility)")
    ax.set_title("Test regret per opponent (95% CI over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def multi_game_identification(path: Path, test_ids: list[int], out: Path) -> None:
    """Posterior mass on the true group over repeated games (posterior carried over)."""
    d = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    test_colors = dict(zip(test_ids, ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b")))
    for k, sub in d.groupby("opponent"):
        test = k in test_colors
        ax.plot(sub["games"], sub["mean_mass"], color=test_colors.get(k, "#bbbbbb"),
                lw=1.8 if test else 1, label=f"test opponent {k}" if test else None)
    mean = d.groupby("games")["mean_mass"].mean()
    ax.plot(mean.index, mean.values, color="black", lw=2.5, label="mean of the 15 opponents")
    ax.axhline(0.9, color="red", ls="--", label="identification threshold (0.9)")
    ax.set_xlabel("games played against the same opponent")
    ax.set_ylabel("posterior mass on the true behaviour group")
    ax.set_ylim(0, 1)
    ax.set_title("Identification over repeated games (random agent, τ = 0.1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--tables", type=Path, default=ROOT / "data" / "q_tables_4x4.npz")
    args = parser.parse_args()

    out_dir = args.results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = load_q_tables(args.tables)

    eval_df = pd.concat([
        pd.read_csv(path) for agent in AGENTS
        if (path := args.results / agent / "eval_test.csv").exists()
    ], ignore_index=True)
    eval_df = eval_df[eval_df["agent"].isin(AGENTS)]

    learning_curves(args.results, out_dir / "learning_curves.png")
    test_utility_by_opponent(eval_df, tables.weights, out_dir / "test_utility_by_opponent.png")
    outcome_rates(eval_df, out_dir / "test_outcome_rates.png")
    utility_heatmaps(eval_df, tables.weights, out_dir / "utility_heatmaps.png")
    inference_quality(args.results / "phase0_identification.csv",
                      out_dir / "inference_quality.png")
    test_ids = sorted(eval_df["opponent_id"].unique())
    if (args.results / "best_response.csv").exists():
        regret_by_opponent(eval_df, pd.read_csv(args.results / "best_response.csv"),
                           tables.weights, out_dir / "regret_by_opponent.png")
    if (args.results / "multi_game_identification.csv").exists():
        multi_game_identification(args.results / "multi_game_identification.csv", test_ids,
                                  out_dir / "multi_game_identification.png")
    for path in sorted(out_dir.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
