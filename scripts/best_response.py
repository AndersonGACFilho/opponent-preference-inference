"""Exact best-response values against every grid opponent, for the regret metric (TD-01).

For each opponent k and side, solves expectimax against `softmax(Q_k / tau)` for all 15 own
omegas at once (`best_response.best_response_values`). Writes one row per (own omega, opponent,
side) to results/best_response.csv; regret = br_value - an agent's mean utility in that cell.

Example:
    uv run python scripts/best_response.py --tau 0.1 --workers 4
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from opponent_inference.best_response import best_response_values
from opponent_inference.evaluate import SIDES
from opponent_inference.solver import load_q_tables

ROOT = Path(__file__).resolve().parents[1]


def solve_cell(task: tuple[int, str], tables_path: Path, tau: float) -> list[dict]:
    k, side = task
    tables = load_q_tables(tables_path)
    values = best_response_values(tables, k, side, tau)
    return [{"own_omega_id": j, "opponent_id": k, "side": side, "br_value": float(v)}
            for j, v in enumerate(values)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tables", type=Path, default=ROOT / "data" / "q_tables_4x4.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "best_response.csv")
    args = parser.parse_args()

    n = len(load_q_tables(args.tables).weights)
    tasks = [(k, side) for k in range(n) for side in SIDES]
    with Pool(args.workers) as pool:
        rows = pool.map(partial(solve_cell, tables_path=args.tables, tau=args.tau), tasks)
    df = pd.DataFrame([r for cell in rows for r in cell])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} cells)")


if __name__ == "__main__":
    main()
