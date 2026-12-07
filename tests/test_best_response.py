from pathlib import Path

import numpy as np
import pytest

from opponent_inference.best_response import best_response_values
from opponent_inference.solver import empty_board, load_q_tables

TABLES = Path(__file__).resolve().parents[1] / "data" / "q_tables_4x4.npz"


@pytest.fixture(scope="module")
def tables():
    return load_q_tables(TABLES)


def test_best_response_to_optimal_opponent_with_same_omega_is_the_game_value(tables):
    # At tau = 0 the opponent plays its equilibrium moves; for the agent with the same omega
    # the game is zero-sum, so the best response is worth exactly the minimax root value.
    k = 0
    values = best_response_values(tables, k, "X", tau=0.0, own_weights=tables.weights[[k]])
    root = tables.q_values(empty_board(tables.width), k).max()
    assert values[0] == pytest.approx(root, abs=1e-9)


def test_best_response_is_vectorized_over_own_omegas(tables):
    one = best_response_values(tables, 10, "O", tau=0.1, own_weights=tables.weights[[3]])
    many = best_response_values(tables, 10, "O", tau=0.1, own_weights=tables.weights[[0, 3]])
    assert many[1] == pytest.approx(one[0], abs=1e-12)
    assert np.all(np.isfinite(many))
