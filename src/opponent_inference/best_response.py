"""Exact best response against a fixed softmax opponent, and the regret it defines.

The opponent k plays `softmax(Q_k / tau)` (the policy of `QTables.action_probs`). Knowing k, the
best the agent can do is solved by expectimax over the game tree: at the agent's positions it
takes the column with the highest expected utility, at the opponent's positions it averages over
the opponent's move distribution. The value at the empty board is the expected utility of the
exact best response, which upper-bounds every agent (MO-PPO, omega-hat agent, oracle) facing
that opponent. Regret of an agent in one cell = best-response value - the agent's mean utility.

The recursion is vectorized over the agent's own omegas: every node holds one value per own
omega, and the max at agent nodes is taken separately for each of them.

Example:
    values = best_response_values(tables, opponent_id=9, agent_piece="X", tau=0.1)
    values[j]  # expected utility of the exact best response for own omega j
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np

from .solver import (
    Board,
    QTables,
    empty_board,
    legal_moves,
    play,
    player_to_move,
    terminal_outcome,
)


def best_response_values(
    tables: QTables,
    opponent_id: int,
    agent_piece: str,
    tau: float,
    own_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Expected utility of the exact best response at the empty board, one value per own omega.

    Args:
        tables: Q tables of the opponent population (they also give the board size).
        opponent_id: grid index k of the opponent.
        agent_piece: "X" (the agent moves first) or "O".
        tau: opponent softmax temperature (same rule as `QTables.action_probs`).
        own_weights: (J, 3) own omegas; defaults to the whole grid of the tables.
    """
    if agent_piece not in ("X", "O"):
        raise ValueError(f"agent_piece must be 'X' or 'O', got {agent_piece!r}")
    weights = np.asarray(tables.weights if own_weights is None else own_weights, dtype=np.float64)
    sign = 1.0 if agent_piece == "X" else -1.0  # outcomes are given from X's point of view
    width, height = tables.width, tables.height

    @lru_cache(maxsize=None)
    def value(board: Board) -> np.ndarray:
        piece = player_to_move(board)
        children = []
        for col in legal_moves(board, height):
            child = play(board, col, piece)
            outcome = terminal_outcome(child, height, piece)
            if outcome is None:
                children.append((col, value(child)))
            else:
                children.append((col, sign * (weights @ np.asarray(outcome))))
        if piece == agent_piece:
            return np.max(np.stack([v for _, v in children]), axis=0)
        probs = tables.action_probs(board, opponent_id, tau)
        return sum(probs[col] * v for col, v in children)

    return value(empty_board(width))

