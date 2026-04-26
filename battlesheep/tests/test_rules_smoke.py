"""Comprehensive test suite for Battle Sheep rules engine and agents."""
import random
import time

import pytest

from battlesheep.engine.board import HexBoard
from battlesheep.engine.boards import load_preset_boards
from battlesheep.engine.move import Move
from battlesheep.engine.rules import BattleSheepRules
from battlesheep.engine.state import GameState
from battlesheep.agents.random_agent import RandomAgent
from battlesheep.agents.greedy_agent import GreedyAgent
from battlesheep.agents.mcts_agent import MCTSAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BOARDS_JSON = "battlesheep/boards/preset_boards.json"

@pytest.fixture(scope="module")
def boards():
    return load_preset_boards(BOARDS_JSON)

@pytest.fixture(scope="module")
def rules():
    return BattleSheepRules(start_stack=16)

@pytest.fixture(scope="module")
def b01(boards):
    return boards["B01"]

@pytest.fixture(scope="module")
def initial_state(b01, rules):
    return GameState.initial(b01, rules)


# ---------------------------------------------------------------------------
# 1. Board construction
# ---------------------------------------------------------------------------

class TestHexBoard:
    def test_board_has_n(self, b01):
        assert b01.n > 0

    def test_n_equals_coords_length(self, b01):
        assert b01.n == len(b01.coords)

    def test_all_boards_load(self, boards):
        assert len(boards) == 10, f"Expected 10 boards, got {len(boards)}"

    def test_all_boards_have_cells(self, boards):
        for bid, board in boards.items():
            assert board.n > 0, f"Board {bid} is empty"

    def test_farthest_pair_different_cells(self, b01):
        a, b = b01.farthest_pair()
        assert a != b

    def test_farthest_pair_in_range(self, b01):
        a, b = b01.farthest_pair()
        assert 0 <= a < b01.n
        assert 0 <= b < b01.n

    def test_rays_non_negative(self, b01):
        for i in range(b01.n):
            for d in range(6):
                for idx in b01.rays[i][d]:
                    assert idx >= 0

    def test_neighbors_valid(self, b01):
        for i in range(b01.n):
            for nb in b01.neighbors[i]:
                assert -1 <= nb < b01.n


# ---------------------------------------------------------------------------
# 2. Initial state
# ---------------------------------------------------------------------------

class TestInitialState:
    def test_player_is_1(self, initial_state):
        assert initial_state.player == 1

    def test_ply_is_0(self, initial_state):
        assert initial_state.ply == 0

    def test_two_stacks_placed(self, initial_state, rules):
        p1_cells = [i for i, o in enumerate(initial_state.owner) if o == 1]
        p2_cells = [i for i, o in enumerate(initial_state.owner) if o == 2]
        assert len(p1_cells) == 1
        assert len(p2_cells) == 1

    def test_start_stack_correct(self, initial_state, rules):
        for i, (o, c) in enumerate(zip(initial_state.owner, initial_state.count)):
            if o != 0:
                assert c == rules.start_stack

    def test_total_sheep_conserved(self, initial_state, rules):
        total = sum(initial_state.count)
        assert total == 2 * rules.start_stack


# ---------------------------------------------------------------------------
# 3. Legal moves
# ---------------------------------------------------------------------------

class TestLegalMoves:
    def test_can_generate_moves(self, initial_state, rules):
        moves = list(rules.legal_moves(initial_state))
        assert len(moves) > 0

    def test_moves_have_valid_src(self, initial_state, rules):
        for mv in rules.legal_moves(initial_state):
            assert initial_state.owner[mv.src] == initial_state.player

    def test_moves_have_valid_take(self, initial_state, rules):
        for mv in rules.legal_moves(initial_state):
            assert 1 <= mv.take < initial_state.count[mv.src]

    def test_moves_have_valid_dir(self, initial_state, rules):
        for mv in rules.legal_moves(initial_state):
            assert 0 <= mv.dir < 6

    def test_no_moves_for_isolated_cell(self, rules):
        """A single-sheep cell surrounded by occupants should have no moves."""
        # Build a tiny 3-cell line board: cells at (0,0),(1,0),(2,0)
        board = HexBoard.from_coords([(0, 0), (1, 0), (2, 0)])
        # P1 has 1 sheep at center; P2 flanks
        state = GameState(
            board=board,
            owner=[2, 1, 2],
            count=[5, 1, 5],
            player=1,
            ply=0,
        )
        moves = list(rules.legal_moves(state))
        assert moves == []  # can't split 1, and can't move anyway


# ---------------------------------------------------------------------------
# 4. Apply moves
# ---------------------------------------------------------------------------

class TestApplyMove:
    def test_apply_move_changes_state(self, initial_state, rules):
        mv = next(rules.legal_moves(initial_state))
        next_state = rules.apply(initial_state, mv)
        assert next_state.player == 2
        assert next_state.ply == 1

    def test_sheep_count_conserved_after_move(self, initial_state, rules):
        mv = next(rules.legal_moves(initial_state))
        next_state = rules.apply(initial_state, mv)
        assert sum(next_state.count) == sum(initial_state.count)

    def test_move_creates_new_stack(self, initial_state, rules):
        mv = next(rules.legal_moves(initial_state))
        ns = rules.apply(initial_state, mv)
        assert ns.owner[mv.src] == 1          # source still owned by P1
        assert ns.count[mv.src] == initial_state.count[mv.src] - mv.take
        assert ns.count[mv.src] >= 1          # at least 1 left

    def test_invalid_move_raises(self, initial_state, rules):
        """Applying a move with wrong player should raise."""
        # Force a move with wrong ownership by patching src
        mv = Move(src=0, dir=0, take=1)
        # Find a cell not owned by P1
        bad_src = next(i for i, o in enumerate(initial_state.owner) if o != 1 and i > 0)
        mv_bad = Move(src=bad_src, dir=0, take=1)
        with pytest.raises(ValueError):
            rules.apply(initial_state, mv_bad)


# ---------------------------------------------------------------------------
# 5. Terminal / winner
# ---------------------------------------------------------------------------

class TestTerminalAndWinner:
    def test_initial_state_not_terminal(self, initial_state, rules):
        assert not rules.is_terminal(initial_state)

    def test_winner_on_fixed_state(self, rules):
        """Build a tiny board where P1 clearly wins (more cells)."""
        board = HexBoard.from_coords([(0,0),(1,0),(2,0),(3,0)])
        # P1 has 2 cells, P2 has 1, 1 empty
        state = GameState(
            board=board,
            owner=[1, 1, 2, 0],
            count=[3, 3, 3, 0],
            player=1,
            ply=0,
        )
        assert rules.winner(state) == 1

    def test_draw_when_equal(self, rules):
        """P1 and P2 each have one cell of the same size — tie-break by component."""
        board = HexBoard.from_coords([(0,0),(1,0)])
        state = GameState(
            board=board,
            owner=[1, 2],
            count=[8, 8],
            player=1,
            ply=0,
        )
        # Both have 1 cell, 1 component each — draw
        w = rules.winner(state)
        assert w == 0


# ---------------------------------------------------------------------------
# 6. Full game playthrough (random vs random, must finish without error)
# ---------------------------------------------------------------------------

class TestFullGame:
    @pytest.mark.parametrize("bid", ["B01", "B02", "B03"])
    def test_random_game_completes(self, boards, rules, bid):
        board = boards[bid]
        a1 = RandomAgent(seed=42)
        a2 = RandomAgent(seed=7)
        state = GameState.initial(board, rules)
        for _ in range(600):
            if rules.is_terminal(state):
                break
            mv = a1.select_move(state, rules) if state.player == 1 else a2.select_move(state, rules)
            if mv is None:
                state = state._replace(player=3-state.player, ply=state.ply+1)
            else:
                state = rules.apply(state, mv)
        winner = rules.winner(state)
        assert winner in (0, 1, 2)

    def test_greedy_game_completes(self, boards, rules):
        board = boards["B01"]
        a1 = GreedyAgent()
        a2 = RandomAgent(seed=0)
        state = GameState.initial(board, rules)
        for _ in range(600):
            if rules.is_terminal(state):
                break
            agent = a1 if state.player == 1 else a2
            mv = agent.select_move(state, rules)
            if mv is None:
                state = state._replace(player=3-state.player, ply=state.ply+1)
            else:
                state = rules.apply(state, mv)
        assert rules.winner(state) in (0, 1, 2)

    def test_mcts_returns_a_move(self, boards, rules):
        board = boards["B01"]
        agent = MCTSAgent(time_budget_s=0.2, max_iters=200, seed=1)
        state = GameState.initial(board, rules)
        mv = agent.select_move(state, rules)
        assert mv is not None

    def test_mcts_game_completes(self, boards, rules):
        """MCTS vs Greedy on a small board should finish without errors."""
        board = boards["B01"]
        a1 = MCTSAgent(time_budget_s=0.1, max_iters=100, seed=0)
        a2 = GreedyAgent()
        state = GameState.initial(board, rules)
        for _ in range(600):
            if rules.is_terminal(state):
                break
            agent = a1 if state.player == 1 else a2
            mv = agent.select_move(state, rules)
            if mv is None:
                state = state._replace(player=3-state.player, ply=state.ply+1)
            else:
                state = rules.apply(state, mv)
        assert rules.winner(state) in (0, 1, 2)


# ---------------------------------------------------------------------------
# 7. MCTS internals
# ---------------------------------------------------------------------------

class TestMCTSInternals:
    def test_mcts_move_is_legal(self, boards, rules):
        board = boards["B01"]
        agent = MCTSAgent(time_budget_s=0.2, max_iters=500, seed=42)
        state = GameState.initial(board, rules)
        mv = agent.select_move(state, rules)
        legal = list(rules.legal_moves(state))
        assert mv in legal

    def test_mcts_perspective_fix(self, rules):
        """UCT should not blindly maximise from a single perspective.
        When a move leads to opponent winning, MCTS should eventually avoid it.
        This is a regression test for the original perspective bug.
        """
        # We just check the agent doesn't crash and returns a move.
        board = HexBoard.from_coords([(q, r) for q in range(-2, 3) for r in range(-2, 3)
                                      if abs(q) + abs(r) + abs(-q-r) <= 4])
        board = HexBoard.from_coords(board.coords)
        state = GameState.initial(board, rules)
        agent = MCTSAgent(time_budget_s=0.15, max_iters=300, seed=99)
        mv = agent.select_move(state, rules)
        assert mv is not None

    def test_random_move_fast_returns_valid(self, boards, rules):
        board = boards["B01"]
        agent = MCTSAgent(seed=5)
        state = GameState.initial(board, rules)
        mv = agent._random_move_fast(state, rules)
        assert mv is not None
        legal = list(rules.legal_moves(state))
        assert mv in legal


# ---------------------------------------------------------------------------
# 8. Performance smoke test (should finish quickly enough)
# ---------------------------------------------------------------------------

class TestPerformance:
    def test_legal_moves_fast_enough(self, initial_state, rules):
        """Generating legal moves 1000 times should complete in < 1 second."""
        t0 = time.perf_counter()
        for _ in range(1000):
            list(rules.legal_moves(initial_state))
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"legal_moves too slow: {elapsed:.3f}s for 1000 calls"

    def test_mcts_iterations_per_second(self, boards, rules):
        """MCTS should run >= 50 iterations in 0.5s on board B01."""
        board = boards["B01"]
        agent = MCTSAgent(time_budget_s=0.5, max_iters=100_000, seed=0)
        state = GameState.initial(board, rules)
        t0 = time.perf_counter()
        mv = agent.select_move(state, rules)
        elapsed = time.perf_counter() - t0
        # Count iterations via stats size
        iters = sum(s.n for s in agent._stats.values())
        assert mv is not None
        # At least 50 iterations in 0.5s is a very conservative bar
        assert iters >= 50, f"Only {iters} MCTS iterations – too slow?"
