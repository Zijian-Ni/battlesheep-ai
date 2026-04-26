import random
from dataclasses import dataclass
from typing import List, Tuple

try:
    import torch
except Exception:
    torch = None

from battlesheep.engine.state import GameState
from battlesheep.engine.rules import BattleSheepRules
from .network import NetConfig, encode_state, legal_action_mask, action_size
from .mcts_puct import PUCTMCTS

@dataclass
class Sample:
    x: "torch.Tensor"      # encoded state
    pi: "torch.Tensor"     # target policy over full action space
    z: float               # final outcome from the perspective of the player at that state

def self_play_game(board, rules: BattleSheepRules, net, cfg: NetConfig,
                   mcts_iters: int = 200, temperature: float = 1.0, seed: int = 0) -> List[Sample]:
    if torch is None:
        raise RuntimeError("PyTorch not installed. Install torch to use training.")

    rng = random.Random(seed)
    mcts = PUCTMCTS(net, cfg, cpuct=1.5, seed=seed, max_bucket=rules.start_stack)

    state = GameState.initial(board, rules)
    trajectory = []  # store (state, visit_counts, player_to_move)

    # Play until terminal or safety cap
    for _ in range(600):
        if rules.is_terminal(state):
            break

        visit = mcts.run(state, rules, iters=mcts_iters)  # action->count
        if not visit:
            state = state._replace(player=3-state.player, ply=state.ply+1)
            continue

        # Build full pi vector
        pi = torch.zeros((action_size(cfg),), dtype=torch.float32)
        total = sum(visit.values())
        for a, n in visit.items():
            pi[a] = float(n) / float(total)

        # Save for training (state->pi)
        x = encode_state(state.owner, state.count, state.player, cfg)
        trajectory.append((x, pi, state.player))

        # Sample action with temperature
        # temperature=0 -> argmax; else sample proportional to pi^(1/T)
        if temperature <= 1e-6:
            a = max(visit.items(), key=lambda kv: kv[1])[0]
        else:
            probs = [(a, (pi[a].item() ** (1.0/temperature))) for a in visit.keys()]
            s = sum(p for _, p in probs)
            r = rng.random() * s
            acc = 0.0
            a = probs[-1][0]
            for aa, pp in probs:
                acc += pp
                if acc >= r:
                    a = aa
                    break

        mv = mcts._decode_action_to_move(a)
        state = rules.apply(state, mv)

    # Final outcome
    w = rules.winner(state)  # 0/1/2
    samples: List[Sample] = []
    for x, pi, player_at_state in trajectory:
        if w == 0:
            z = 0.0
        else:
            z = 1.0 if w == player_at_state else -1.0
        samples.append(Sample(x=x, pi=pi, z=z))
    return samples
