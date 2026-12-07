"""LaTeX tables for the paper, built from the evaluation and identification CSVs.

Reads `results/<agent>/eval_test.csv` (random, MO-PPO, oracle, omega-hat agent with train or
full-grid hypotheses), `results/best_response.csv` (regret), the cross-validation folds under
`results/folds/`, and the identification CSVs, and writes the tables to `paper/tables/`. Also
prints the paired comparisons quoted in the text.

Example:
    uv run python scripts/make_tables.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from opponent_inference.evaluate import summarize
from opponent_inference.solver import load_q_tables

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {
    "random": "Random",
    "mo_ppo": "MO-PPO",
    "oracle": r"Oracle (true opponent $\boldsymbol{\omega}$)",
    "belief": r"$\hat{\boldsymbol{\omega}}$ agent ($\mathcal{H}$ = train)",
    "belief_grid": r"$\hat{\boldsymbol{\omega}}$ agent ($\mathcal{H}$ = full grid)",
}
TAUS = ("0", "0.02", "0.05", "0.1")
MOVES = (1, 2, 4, 8)
GAMES = (1, 5, 10, 30)
CELL = ["own_omega_id", "opponent_id", "side"]


def fmt(mean: float, ci: float, signed: bool = False) -> str:
    """'+0.146 $\\pm$ 0.014', or the mean alone when there is a single seed (no CI)."""
    m = f"{mean:+.3f}" if signed else f"{mean:.3f}"
    return m if pd.isna(ci) else rf"{m} $\pm$ {ci:.3f}"


def load_eval(results: Path) -> pd.DataFrame:
    """All test evaluations of one fold directory; the random agent comes from the MO-PPO file."""
    frames = []
    for agent in ("mo_ppo", "oracle", "belief", "belief_grid"):
        path = results / agent / "eval_test.csv"
        if path.exists():
            df = pd.read_csv(path)
            keep = [agent, "random"] if agent == "mo_ppo" else [agent]
            frames.append(df[df["agent"].isin(keep)])
    return pd.concat(frames, ignore_index=True)


def add_regret(df: pd.DataFrame, results: Path) -> pd.DataFrame:
    """Regret per cell = exact best-response value - mean utility (NaN without the BR file)."""
    path = results / "best_response.csv"
    if not path.exists():
        return df.assign(regret=np.nan)
    br = pd.read_csv(path)
    out = df.merge(br, on=CELL, how="left")
    return out.assign(regret=out["br_value"] - out["mean_utility"])


def seed_ci(df: pd.DataFrame, column: str) -> tuple[float, float]:
    """Mean over seeds of the per-seed cell average, and its 95% CI half-width."""
    per_seed = df.groupby("seed")[column].mean()
    n = len(per_seed)
    ci = stats.t.ppf(0.975, n - 1) * per_seed.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return float(per_seed.mean()), float(ci)


def paired(df: pd.DataFrame, agent: str, base: str = "mo_ppo") -> dict:
    """Cell-level paired difference agent - base (cells averaged over seeds first).

    Both agents play every cell with the same seeds, so cells are paired. Returns the mean
    difference, a bootstrap 95% CI over cells, the Wilcoxon signed-rank p-value and the share
    of cells where the agent is better.
    """
    cells = df.groupby(["agent", *CELL])["mean_utility"].mean().unstack("agent")
    diff = (cells[agent] - cells[base]).dropna().to_numpy()
    rng = np.random.default_rng(0)
    boots = rng.choice(diff, size=(10_000, len(diff))).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return {"mean": diff.mean(), "lo": lo, "hi": hi, "p": p, "better": (diff > 0).mean(),
            "n": len(diff)}


def main_results(df: pd.DataFrame) -> str:
    stats_ = summarize(df, by=["agent"]).set_index("agent")
    has_regret = df["regret"].notna().any()
    rows = []
    for agent, label in AGENTS.items():
        if agent not in stats_.index:
            continue
        s = stats_.loc[agent]
        regret = [fmt(*seed_ci(df[df["agent"] == agent], "regret"))] if has_regret else []
        rows.append(" & ".join([
            label,
            fmt(s["mean_utility_mean"], s["mean_utility_ci95"], signed=True),
            *regret,
            fmt(s["win_rate_mean"], s["win_rate_ci95"]),
            fmt(s["draw_rate_mean"], s["draw_rate_ci95"]),
            fmt(s["loss_rate_mean"], s["loss_rate_ci95"]),
        ]) + r" \\")
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Results on the three held-out test opponents (15 own preference vectors"
        r" $\times$ 3 opponents $\times$ 2 sides $\times$ 100 games per seed). Mean $\pm$ 95\%"
        r" CI over 5 training seeds; the random agent is a single run. Regret is the exact"
        r" best-response value minus the agent's utility, per cell.}",
        r"  \label{tab:main}",
        r"  \begin{tabular}{l" + "c" * (5 if has_regret else 4) + "}",
        r"    \toprule",
        "    Agent & Utility & " + ("Regret & " if has_regret else "") + r"Win & Draw & Loss \\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def per_opponent(df: pd.DataFrame, weights) -> str:
    df = df[df["agent"] != "random"]
    stats = summarize(df, by=["agent", "opponent_id"]).set_index(["agent", "opponent_id"])
    agents = [a for a in AGENTS if a != "random" and a in stats.index.get_level_values(0)]
    rows = []
    for k in sorted(df["opponent_id"].unique()):
        w = ", ".join(f"{x:g}" for x in weights[k])
        cells = [fmt(stats.loc[(a, k), "mean_utility_mean"], stats.loc[(a, k), "mean_utility_ci95"],
                     signed=True) for a in agents]
        rows.append(f"{k} & $({w})$ & " + " & ".join(cells) + r" \\")
    short = {"oracle": "Oracle"}
    header = " & ".join(["Opponent", r"$\boldsymbol{\omega}$"] +
                        [short.get(a, AGENTS[a].replace(" agent", "")) for a in agents])
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Mean test utility per opponent ($\boldsymbol{\omega}$ = win, win fast,"
        r" column control). Mean $\pm$ 95\% CI over 5 seeds.}",
        r"  \label{tab:per-opponent}",
        r"  \begin{tabular}{ll" + "c" * len(agents) + "}",
        r"    \toprule",
        f"    {header} \\\\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def identifiability(results: Path) -> str:
    rows = []
    prior = None
    for tau in TAUS:
        d = pd.read_csv(results / f"phase0_identification_tau{tau}.csv")
        prior = d["mass_after_1"].mean() if prior is None else prior
        masses = " & ".join(f"{d[f'mass_after_{m}'].mean():.3f}" for m in MOVES)
        rows.append(f"{tau} & {masses} & {d['frac_pass_0.9'].mean():.3f} \\\\")
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Identifiability within one game. Posterior mass on the opponent's true"
        r" behaviour group after $t$ opponent moves, averaged over the 15 grid opponents (100"
        r" games each, random agent, full-grid hypotheses), and fraction of games in which the"
        rf" mass reaches $0.9$. The uniform prior gives a mean mass of ${prior:.3f}$.}}",
        r"  \label{tab:identifiability}",
        r"  \begin{tabular}{lccccc}",
        r"    \toprule",
        r"    $\tau$ & $t=1$ & $t=2$ & $t=4$ & $t=8$ & identified ($\geq 0.9$) \\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def cross_validation(results: Path) -> tuple[str, list[dict]]:
    """Utility of MO-PPO and the omega-hat agent on every fold, with the paired difference."""
    rows, records = [], []
    for fold in range(4):
        base = results if fold == 0 else results / "folds" / f"fold{fold}"
        if not (base / "belief" / "eval_test.csv").exists():
            continue
        df = add_regret(load_eval(base), results)
        test_ids = sorted(df["opponent_id"].unique())
        mo, be = (seed_ci(df[df["agent"] == a], "mean_utility") for a in ("mo_ppo", "belief"))
        pr = paired(df, "belief")
        records.append({"fold": fold, **pr})
        rows.append(" & ".join([
            str(fold), ", ".join(map(str, test_ids)), fmt(*mo, signed=True), fmt(*be, signed=True),
            rf"{pr['mean']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]", f"{pr['p']:.3f}",
        ]) + r" \\")
    table = "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Cross-validation over behaviour groups. Each fold holds out different"
        r" opponents (grid indices). Utility: mean $\pm$ 95\% CI over 5 seeds. $\Delta$: paired"
        r" difference ($\hat{\boldsymbol{\omega}}$ agent $-$ MO-PPO) over cells, with a bootstrap"
        r" 95\% CI, and the Wilcoxon signed-rank $p$-value.}",
        r"  \label{tab:cv}",
        r"  \begin{tabular}{llcccc}",
        r"    \toprule",
        r"    Fold & Test opponents & MO-PPO & $\hat{\boldsymbol{\omega}}$ agent"
        r" & $\Delta$ & $p$ \\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])
    return table, records


def train_opponents(results: Path) -> str:
    """In-distribution check: utility and regret on the training opponents."""
    frames = []
    for agent in ("mo_ppo", "oracle", "belief"):
        path = results / agent / "eval_train.csv"
        if path.exists():
            df = pd.read_csv(path)
            frames.append(df[df["agent"] == agent])
    df = add_regret(pd.concat(frames, ignore_index=True), results)
    rows = []
    for agent in ("mo_ppo", "oracle", "belief"):
        sub = df[df["agent"] == agent]
        if sub.empty:
            continue
        line = [AGENTS[agent], fmt(*seed_ci(sub, "mean_utility"), signed=True),
                fmt(*seed_ci(sub, "regret"))]
        line.append("--" if agent == "mo_ppo" else
                    "{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**paired(df, agent)))
        rows.append(" & ".join(line) + r" \\")
    br = df.drop_duplicates(CELL)["br_value"].mean()
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{In-distribution check on the twelve training opponents (same protocol)."
        rf" The exact best response obtains ${br:+.3f}$. $\Delta$: paired difference to MO-PPO"
        r" over cells, with a bootstrap 95\% CI.}",
        r"  \label{tab:train}",
        r"  \begin{tabular}{lccc}",
        r"    \toprule",
        r"    Agent & Utility & Regret & $\Delta$ \\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def multi_game(results: Path, test_ids: list[int]) -> str:
    """Posterior mass on the true group after several games with the posterior carried over."""
    d = pd.read_csv(results / "multi_game_identification.csv")
    pass_col = next(c for c in d.columns if c.startswith("frac_pass"))
    rows = []
    for name, sub in (("all 15", d), ("test (" + ", ".join(map(str, test_ids)) + ")",
                                      d[d["opponent"].isin(test_ids)])):
        g = sub.groupby("games")[["mean_mass", pass_col]].mean()
        cells = [f"{g.loc[n, 'mean_mass']:.2f} ({g.loc[n, pass_col]:.2f})" for n in GAMES]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \caption{Identification over repeated games against the same opponent, with the"
        r" posterior carried across games (random agent, full-grid hypotheses, $\tau = 0.1$, 50"
        r" sequences per opponent). Mean posterior mass on the true behaviour group, and in"
        r" parentheses the fraction of sequences in which it reaches $0.9$.}",
        r"  \label{tab:multigame}",
        r"  \begin{tabular}{l" + "c" * len(GAMES) + "}",
        r"    \toprule",
        "    Opponents & " + " & ".join(f"{n} game{'s' if n > 1 else ''}" for n in GAMES)
        + r" \\",
        r"    \midrule",
        *("    " + r for r in rows),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--tables", type=Path, default=ROOT / "data" / "q_tables_4x4.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "tables")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = add_regret(load_eval(args.results), args.results)
    weights = load_q_tables(args.tables).weights
    test_ids = sorted(df["opponent_id"].unique())
    cv_table, cv_records = cross_validation(args.results)
    outputs = {
        "main_results.tex": main_results(df),
        "per_opponent.tex": per_opponent(df, weights),
        "identifiability.tex": identifiability(args.results),
        "cross_validation.tex": cv_table,
        "multi_game.tex": multi_game(args.results, test_ids),
        "train_opponents.tex": train_opponents(args.results),
    }
    for name, text in outputs.items():
        (args.out / name).write_text(text)
        print(args.out / name)

    print("\npaired differences vs MO-PPO on the headline split (cells averaged over seeds):")
    for agent in ("oracle", "belief", "belief_grid"):
        if agent in set(df["agent"]):
            pr = paired(df, agent)
            print(f"  {agent}: {pr['mean']:+.4f} [{pr['lo']:+.4f}, {pr['hi']:+.4f}], "
                  f"p = {pr['p']:.3f}, better in {pr['better']:.0%} of {pr['n']} cells")
    print("\ncross-validation records:")
    for r in cv_records:
        print(f"  fold {r['fold']}: {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], "
              f"p = {r['p']:.3f}")
    if df["regret"].notna().any():
        print("\nregret by agent (per-seed mean, 95% CI):")
        for agent in AGENTS:
            if agent in set(df["agent"]):
                m, ci = seed_ci(df[df["agent"] == agent], "regret")
                print(f"  {agent}: {m:.4f} +- {ci:.4f}")
        print("  best response utility:", round(df.drop_duplicates(CELL)["br_value"].mean(), 4))


if __name__ == "__main__":
    main()
