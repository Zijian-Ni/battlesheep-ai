import random
from typing import Optional
from battlesheep.engine.rules import BattleSheepRules
from battlesheep.engine.state import GameState

class RandomAgent:
    """Lowest baseline: pick a random legal move."""
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def select_move(self, state: GameState, rules: BattleSheepRules):
        moves = list(rules.legal_moves(state))
        if not moves:
            return None
        return self.rng.choice(moves)
