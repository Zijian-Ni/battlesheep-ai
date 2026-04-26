from battlesheep.engine.rules import BattleSheepRules
from battlesheep.engine.state import GameState

class GreedyAgent:
    """Simple baseline: choose the move that looks best *right now*.

    Scoring = territory gain  +  own mobility gain  -  opponent mobility gain.

    Bug fix vs original scaffold:
    After rules.apply(), nxt.player is already the OPPONENT (player has switched).
    The original code had my_mob and opp_mob swapped — it was accidentally
    maximising opponent mobility and minimising its own.  Fixed below.
    """
    def __init__(self, w_cells: float = 3.0, w_mob: float = 1.0, w_opp_mob: float = 1.0):
        self.w_cells   = w_cells
        self.w_mob     = w_mob
        self.w_opp_mob = w_opp_mob

    def select_move(self, state: GameState, rules: BattleSheepRules):
        best_mv    = None
        best_score = -1e18

        p = state.player

        base_cells   = sum(1 for o in state.owner if o == p)
        base_mob     = sum(1 for _ in rules.legal_moves(state))
        base_opp_mob = sum(1 for _ in rules.legal_moves(state._replace(player=3-p)))

        for mv in rules.legal_moves(state):
            nxt = rules.apply(state, mv)          # nxt.player == opponent (3-p)

            my_cells = sum(1 for o in nxt.owner if o == p)

            # FIX: query mobility from the correct player perspective.
            # nxt.player is the opponent → their moves come from nxt directly.
            # Switch back to p to get our own remaining moves.
            my_mob  = sum(1 for _ in rules.legal_moves(nxt._replace(player=p)))
            opp_mob = sum(1 for _ in rules.legal_moves(nxt))   # nxt.player == opponent

            score = (
                self.w_cells   * (my_cells - base_cells)
                + self.w_mob   * (my_mob   - base_mob)
                - self.w_opp_mob * (opp_mob - base_opp_mob)
            )

            if score > best_score:
                best_score = score
                best_mv    = mv

        return best_mv
