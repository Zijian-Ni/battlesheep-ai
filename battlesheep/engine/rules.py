from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple
from .move import Move
from .board import HexBoard

@dataclass(frozen=True)
class BattleSheepRules:
    """Rules for Battle Sheep (core parts used for AI research).
    Key points:
    - Split a stack: take k sheep where 1 <= k <= stack-1 (must leave at least 1).
    - Move the new stack in a straight line and it MUST go as far as possible.
    - You stop before an occupied cell; destination must be the last empty along that ray.
    """
    start_stack: int = 16  # classic game uses 16 sheep per player (can change for experiments)

    def legal_moves(self, state: "GameState") -> Iterable[Move]:
        b = state.board
        owner = state.owner
        count = state.count
        p = state.player

        for src in range(b.n):
            if owner[src] != p:
                continue
            c = count[src]
            if c <= 1:
                continue  # cannot split
            for d in range(6):
                dest = self._furthest_empty_dest(state, src, d)
                if dest is None:
                    continue
                # choose how many to move
                for k in range(1, c):
                    yield Move(src=src, dir=d, take=k)

    def apply(self, state: "GameState", mv: Move) -> "GameState":
        owner = state.owner[:]
        count = state.count[:]

        # Validate source
        if owner[mv.src] != state.player:
            raise ValueError("Move source does not belong to player")
        if count[mv.src] <= 1 or not (1 <= mv.take <= count[mv.src]-1):
            raise ValueError("Invalid split size")

        dest = self._furthest_empty_dest(state, mv.src, mv.dir)
        if dest is None:
            raise ValueError("No legal destination in that direction")

        # Execute
        count[mv.src] -= mv.take
        owner[dest] = state.player
        count[dest] = mv.take

        return state._replace(owner=owner, count=count, player=3-state.player, ply=state.ply+1)

    def is_terminal(self, state: "GameState") -> bool:
        # End when BOTH players have no legal moves.
        if any(True for _ in self.legal_moves(state)):
            return False
        other = state._replace(player=3-state.player)
        if any(True for _ in self.legal_moves(other)):
            return False
        return True

    def winner(self, state: "GameState") -> int:
        """Return 1 or 2 for winner, or 0 for draw."""
        p1_cells = sum(1 for o in state.owner if o == 1)
        p2_cells = sum(1 for o in state.owner if o == 2)
        if p1_cells > p2_cells:
            return 1
        if p2_cells > p1_cells:
            return 2
        # Tie-break: largest connected component (flock size)
        c1 = self._largest_component(state, 1)
        c2 = self._largest_component(state, 2)
        if c1 > c2:
            return 1
        if c2 > c1:
            return 2
        return 0

    # ---------------- internal helpers ----------------
    def _furthest_empty_dest(self, state: "GameState", src: int, d: int) -> Optional[int]:
        b = state.board
        owner = state.owner
        dest = None
        # Walk the precomputed ray until blocked. dest tracks last empty.
        for idx in b.rays[src][d]:
            if owner[idx] != 0:
                break
            dest = idx
        return dest  # None => cannot move at least 1 step

    def _largest_component(self, state: "GameState", player: int) -> int:
        b = state.board
        owner = state.owner
        seen = [False]*b.n
        best = 0
        for i in range(b.n):
            if owner[i] != player or seen[i]:
                continue
            # BFS/DFS on hex adjacency
            stack = [i]
            seen[i] = True
            size = 0
            while stack:
                u = stack.pop()
                size += 1
                for v in b.neighbors[u]:
                    if v != -1 and not seen[v] and owner[v] == player:
                        seen[v] = True
                        stack.append(v)
            best = max(best, size)
        return best
