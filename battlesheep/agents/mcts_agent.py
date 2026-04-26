import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from battlesheep.engine.move import Move
from battlesheep.engine.rules import BattleSheepRules
from battlesheep.engine.state import GameState
from battlesheep.engine.zobrist import Zobrist

@dataclass
class _Stats:
    n: int = 0
    w: float = 0.0  # accumulated value from root player's perspective

class MCTSAgent:
    """A practical UCT MCTS agent for Battle Sheep.
    - Fixed time budget per move (seconds) OR fixed iterations.
    - Random rollout by default (fast and robust early on).
    - Uses a transposition table keyed by Zobrist hash, so repeated states share stats.

    Bug fixes vs original scaffold:
    - UCT selection now accounts for player perspective (opponent should minimise root's Q).
    - Rollout uses fast random sampling instead of full legal-move enumeration.
    """

    def __init__(self,
                 time_budget_s: float = 0.5,
                 max_iters: int = 10_000,
                 c_uct: float = 1.2,
                 rollout_depth: int = 200,
                 seed: int = 0):
        self.time_budget_s = time_budget_s
        self.max_iters = max_iters
        self.c_uct = c_uct
        self.rollout_depth = rollout_depth
        self.rng = random.Random(seed)

        self._z: Optional[Zobrist] = None
        self._stats: Dict[int, _Stats] = {}
        self._children: Dict[int, List] = {}  # hash -> list of moves

    def select_move(self, state: GameState, rules: BattleSheepRules):
        # lazily init zobrist for this board size
        if self._z is None or self._z.n != state.board.n:
            self._z = Zobrist.make(state.board.n, max_bucket=rules.start_stack, seed=12345)
            self._stats.clear()
            self._children.clear()

        root_player = state.player
        root_h = self._z.hash(state.owner, state.count, state.player)

        start = time.perf_counter()
        it = 0
        while it < self.max_iters and (time.perf_counter() - start) < self.time_budget_s:
            self._simulate(state, rules, root_player)
            it += 1

        # pick child with highest visit count
        moves = self._children.get(root_h, [])
        if not moves:
            return None

        best_mv = None
        best_n = -1
        for mv in moves:
            nxt = rules.apply(state, mv)
            h = self._z.hash(nxt.owner, nxt.count, nxt.player)
            n = self._stats.get(h, _Stats()).n
            if n > best_n:
                best_n = n
                best_mv = mv
        return best_mv

    def _simulate(self, root: GameState, rules: BattleSheepRules, root_player: int) -> float:
        assert self._z is not None
        path_hashes: List[int] = []

        state = root
        # 1) Selection & Expansion
        for _ in range(512):  # hard safety cap
            h = self._z.hash(state.owner, state.count, state.player)
            path_hashes.append(h)

            if rules.is_terminal(state):
                value = self._terminal_value(state, rules, root_player)
                self._backup(path_hashes, value)
                return value

            if h not in self._children:
                # Expand
                self._children[h] = list(rules.legal_moves(state))
                # If no moves for current player, just switch player (pass) for simulation purposes.
                if not self._children[h]:
                    state = state._replace(player=3-state.player)
                    continue
                # Pick one move to continue
                mv = self.rng.choice(self._children[h])
                state = rules.apply(state, mv)
                break

            # Fully expanded: choose UCT best child
            mv = self._uct_select(state, rules, root_player)
            if mv is None:
                state = state._replace(player=3-state.player)
            else:
                state = rules.apply(state, mv)

        # 2) Rollout (fast: sample a random move without full enumeration)
        value = self._rollout(state, rules, root_player)
        # 3) Backprop
        self._backup(path_hashes, value)
        return value

    def _uct_select(self, state: GameState, rules: BattleSheepRules, root_player: int):
        assert self._z is not None
        h = self._z.hash(state.owner, state.count, state.player)
        moves = self._children.get(h, [])
        if not moves:
            return None

        parent_stats = self._stats.get(h, _Stats())
        N = max(1, parent_stats.n)

        # FIX: when opponent is to move, they minimise root's value → negate Q.
        perspective = 1.0 if state.player == root_player else -1.0

        best_mv = None
        best_score = -1e18
        for mv in moves:
            nxt = rules.apply(state, mv)
            ch = self._z.hash(nxt.owner, nxt.count, nxt.player)
            st = self._stats.get(ch, _Stats())
            if st.n == 0:
                score = 1e9  # force exploration at least once
            else:
                q = perspective * (st.w / st.n)
                # UCT: q + c * sqrt(ln(N)/n)
                score = q + self.c_uct * math.sqrt(math.log(N) / st.n)
            if score > best_score:
                best_score = score
                best_mv = mv
        return best_mv

    def _rollout(self, state: GameState, rules: BattleSheepRules, root_player: int) -> float:
        """Fast rollout: sample a random move without enumerating all legal moves."""
        for _ in range(self.rollout_depth):
            if rules.is_terminal(state):
                break
            mv = self._random_move_fast(state, rules)
            if mv is None:
                # current player has no moves – pass
                state = state._replace(player=3-state.player)
                continue
            state = rules.apply(state, mv)
        return self._terminal_value(state, rules, root_player)

    def _random_move_fast(self, state: GameState, rules: BattleSheepRules) -> Optional[Move]:
        """Sample one random legal move without full enumeration.

        We shuffle source cells and directions, then return the first valid
        (src, dir, random_take) triple we find.  This is O(active_cells * 6)
        worst-case but typically terminates in 1-3 tries.
        """
        b = state.board
        p = state.player
        owner = state.owner
        count = state.count

        # Collect source cells that can move
        srcs = [i for i in range(b.n) if owner[i] == p and count[i] > 1]
        if not srcs:
            return None

        self.rng.shuffle(srcs)
        for src in srcs:
            dirs = list(range(6))
            self.rng.shuffle(dirs)
            for d in dirs:
                dest = rules._furthest_empty_dest(state, src, d)
                if dest is not None:
                    k = self.rng.randint(1, count[src] - 1)
                    return Move(src=src, dir=d, take=k)
        return None

    def _terminal_value(self, state: GameState, rules: BattleSheepRules, root_player: int) -> float:
        w = rules.winner(state)
        if w == 0:
            return 0.0
        return 1.0 if w == root_player else -1.0

    def _backup(self, path_hashes: List[int], value: float):
        for h in path_hashes:
            st = self._stats.get(h)
            if st is None:
                st = _Stats()
                self._stats[h] = st
            st.n += 1
            st.w += value
