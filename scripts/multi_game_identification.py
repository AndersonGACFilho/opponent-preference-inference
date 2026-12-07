"""Identification over repeated games: does the filter find the opponent given more evidence?

Like `phase0_identification.py`, but the filter keeps its posterior across games against the
same opponent (`BeliefWrapper(carry_over=True)`). For every grid opponent, a random agent plays
`--repeats` independent sequences of `--games` games (random side each game); after each game we
record the posterior mass on the opponent's true behaviour group. Writes per-opponent means to
results/multi_game_identification.csv.

Example:
    uv run python scripts/multi_game_identification.py --games 20 --repeats 50 --tau 0.1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from opponent_inference.env import ConnectFourOpponentEnv
from opponent_inference.inference import BeliefWrapper
from opponent_inference.solver import load_q_tables
from opponent_inference.splits import behaviour_groups

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.9


def mass_per_game(env: BeliefWrapper, group: list[int], n_games: int,
                  rng: np.random.Generator) -> list[float]:
    """Mass on the true group after each of `n_games` consecutive games (posterior carried)."""
    env.filter.reset()
    masses = []
    for _ in range(n_games):
        obs, _ = env.reset(seed=int(rng.integers(2**31)))
        done = False
        while not done:
            action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, _, done, _, _ = env.step(action)
        masses.append(float(obs["belief"][group].sum()))
    return masses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=20, help="consecutive games per sequence")
    parser.add_argument("--repeats", type=int, default=50, help="sequences per opponent")
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tables", type=Path, default=ROOT / "data" / "q_tables_4x4.npz")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "results" / "multi_game_identification.csv")
    args = parser.parse_args()

    tables = load_q_tables(args.tables)
    groups = behaviour_groups(tables)
    grid = list(range(len(tables.weights)))
    rng = np.random.default_rng(args.seed)
    rows = []
    for k in grid:
        group = next(g for g in groups if k in g)
        env = BeliefWrapper(ConnectFourOpponentEnv(tables, [k], tau=args.tau, agent_side="random"),
                            tables, grid, args.tau, carry_over=True)
        curves = np.array([mass_per_game(env, group, args.games, rng)
                           for _ in range(args.repeats)])
        for g in range(args.games):
            rows.append({"opponent": k, "group": "/".join(map(str, group)), "games": g + 1,
                         "mean_mass": curves[:, g].mean(),
                         f"frac_pass_{THRESHOLD}": (curves[:, g] >= THRESHOLD).mean()})
        print(f"opponent {k}: mass after {args.games} games {curves[:, -1].mean():.2f}, "
              f"pass {(curves[:, -1] >= THRESHOLD).mean():.2f}", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = df.groupby("games")[["mean_mass", f"frac_pass_{THRESHOLD}"]].mean()
    shown = sorted({g for g in (1, 2, 5, 10, args.games) if g <= args.games})
    print(summary.loc[shown].to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
