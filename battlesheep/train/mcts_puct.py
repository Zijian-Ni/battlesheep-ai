"""PUCT MCTS guided by a policy+value network (AlphaZero-lite).
This module is designed to be 'good enough' for a student project:
- fixed budget (iterations)
- single-threaded
- sparse legality masking
"""

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from battlesheep.engine.zobrist import Zobrist

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

@dataclass
class EdgeStats:
    n: int = 0
    w: float = 0.0
    p: float = 0.0  # prior prob

@dataclass
class Node:
    # We store children as action_index -> EdgeStats, so policy head can match directly.
    edges: Dict[int, EdgeStats]
    expanded: bool = False

class PUCTMCTS:
    def __init__(self, net, cfg, cpuct: float = 1.5, seed: int = 0, max_bucket: int = 16):
        self.net = net
        self.cfg = cfg
        self.cpuct = cpuct
        self.rng = random.Random(seed)
        self.z = None
        self.nodes: Dict[int, Node] = {}
        self.max_bucket = max_bucket

    def _ensure_zobrist(self, n: int):
        if self.z is None or self.z.n != n:
            self.z = Zobrist.make(n, max_bucket=self.max_bucket, seed=12345)
            self.nodes.clear()

    def run(self, root_state, rules, iters: int = 200) -> Dict[int, int]:
        """Return root visit counts over action indices."""
        self._ensure_zobrist(root_state.board.n)
        root_h = self.z.hash(root_state.owner, root_state.count, root_state.player)

        for _ in range(iters):
            self._simulate(root_state, rules)

        node = self.nodes.get(root_h)
        if node is None:
            return {}
        return {a: es.n for a, es in node.edges.items()}

    def _simulate(self, state, rules):
        assert torch is not None
        assert self.z is not None

        path: List[Tuple[int, int]] = []  # (node_hash, action_index)
        cur = state

        # Selection
        for _ in range(512):
            h = self.z.hash(cur.owner, cur.count, cur.player)
            node = self.nodes.get(h)
            if node is None or not node.expanded:
                v = self._expand_and_eval(h, cur, rules)
                self._backup(path, v, cur_player_at_leaf=cur.player)
                return

            # pick action by PUCT
            a = self._select_puct(h)
            path.append((h, a))

            mv = self._decode_action_to_move(a)
            # It is possible that an action becomes illegal (because of masking/padding).
            # If illegal, we end simulation with value 0.
            try:
                cur = rules.apply(cur, mv)
            except Exception:
                self._backup(path, 0.0, cur_player_at_leaf=cur.player)
                return

            if rules.is_terminal(cur):
                w = rules.winner(cur)
                if w == 0: v = 0.0
                else: v = 1.0 if w == cur.player else -1.0  # from current player view
                self._backup(path, v, cur_player_at_leaf=cur.player)
                return

    def _expand_and_eval(self, h, state, rules) -> float:
        # network inference
        from .network import encode_state, legal_action_mask, action_size
        x = encode_state(state.owner, state.count, state.player, self.cfg).unsqueeze(0)
        with torch.no_grad():
            logits, v = self.net(x)
        logits = logits.squeeze(0)

        # build priors only for legal actions
        mask = legal_action_mask(state, rules, self.cfg)  # sparse dict
        if not mask:
            self.nodes[h] = Node(edges={}, expanded=True)
            return float(v.item())

        # softmax over legal actions
        legal_idx = torch.tensor(list(mask.keys()), dtype=torch.long)
        legal_logits = logits[legal_idx]
        probs = torch.softmax(legal_logits, dim=0).cpu().numpy()

        edges = {}
        for i, a in enumerate(legal_idx.tolist()):
            edges[a] = EdgeStats(n=0, w=0.0, p=float(probs[i]))

        self.nodes[h] = Node(edges=edges, expanded=True)
        return float(v.item())

    def _select_puct(self, h) -> int:
        node = self.nodes[h]
        # total visits at node
        N = sum(es.n for es in node.edges.values()) + 1

        best_a = None
        best = -1e18
        for a, es in node.edges.items():
            q = 0.0 if es.n == 0 else es.w / es.n
            u = self.cpuct * es.p * math.sqrt(N) / (1 + es.n)
            score = q + u
            if score > best:
                best = score
                best_a = a
        return best_a

    def _backup(self, path, v, cur_player_at_leaf):
        # In AlphaZero, value is backed up along the path. Here we treat v as from the leaf player’s view.
        # Each move flips player, so we alternate sign along the path.
        val = v
        for h, a in reversed(path):
            node = self.nodes.get(h)
            if node is None:
                continue
            es = node.edges.get(a)
            if es is None:
                continue
            es.n += 1
            es.w += val
            val = -val  # switch perspective for parent

    def _decode_action_to_move(self, a: int):
        # action = ((src*6 + dir)*max_take + (take-1))
        src = a // (6 * self.cfg.max_take)
        rem = a % (6 * self.cfg.max_take)
        d = rem // self.cfg.max_take
        take = (rem % self.cfg.max_take) + 1
        from battlesheep.engine.move import Move
        return Move(src=src, dir=d, take=take)
