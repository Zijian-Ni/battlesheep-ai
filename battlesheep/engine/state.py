from __future__ import annotations
from dataclasses import dataclass, replace
from typing import List
from .board import HexBoard
from .rules import BattleSheepRules

@dataclass(frozen=True)
class GameState:
    board: HexBoard
    owner: List[int]  # 0 empty, 1 P1, 2 P2
    count: List[int]  # sheep count per cell (0 for empty)
    player: int       # 1 or 2
    ply: int          # move count

    def _replace(self, **kw) -> "GameState":
        return replace(self, **kw)

    @staticmethod
    def initial(board: HexBoard, rules: BattleSheepRules) -> "GameState":
        """Deterministic initial placement: two far-apart cells get start_stack."""
        n = board.n
        owner = [0]*n
        count = [0]*n
        a, b = board.farthest_pair()
        owner[a], count[a] = 1, rules.start_stack
        owner[b], count[b] = 2, rules.start_stack
        return GameState(board=board, owner=owner, count=count, player=1, ply=0)
