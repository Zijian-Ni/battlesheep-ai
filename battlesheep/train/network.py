"""A small policy+value network for variable hex boards.
We keep it simple on purpose:
- Flattened feature vector for up to MAX_N cells (default 61 from S5).
- Action space is fixed as (src, dir, take), with MAX_TAKE buckets.
This is not the most elegant representation, but it is *very* easy to implement,
debug, and deploy in a student project.
"""

from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as e:
    torch = None
    nn = None
    F = None

@dataclass(frozen=True)
class NetConfig:
    max_n: int = 61
    max_take: int = 16
    hidden: int = 512

def action_size(cfg: NetConfig) -> int:
    return cfg.max_n * 6 * cfg.max_take

def encode_state(owner, count, player, cfg: NetConfig):
    """Return a float tensor [input_dim]. Pads to max_n."""
    if torch is None:
        raise RuntimeError("PyTorch not installed. Install torch to use training.")
    n = len(owner)
    # owner one-hot: 3 channels
    # count: normalised
    x = torch.zeros((cfg.max_n, 4), dtype=torch.float32)
    for i in range(n):
        o = owner[i]
        x[i, o] = 1.0
        x[i, 3] = min(count[i], cfg.max_take) / float(cfg.max_take)
    # current player bit (simple): +1 for P1, -1 for P2
    p = 1.0 if player == 1 else -1.0
    x = x.view(-1)
    extra = torch.tensor([p], dtype=torch.float32)
    return torch.cat([x, extra], dim=0)

def legal_action_mask(state, rules, cfg: NetConfig):
    """Return a {action_index: 1} dict for legal actions (sparse mask)."""
    mask = {}
    for mv in rules.legal_moves(state):
        a = ((mv.src * 6 + mv.dir) * cfg.max_take) + (mv.take - 1)
        if a < action_size(cfg):
            mask[a] = 1
    return mask

class PolicyValueNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        input_dim = cfg.max_n * 4 + 1
        self.fc1 = nn.Linear(input_dim, cfg.hidden)
        self.fc2 = nn.Linear(cfg.hidden, cfg.hidden)
        self.pi = nn.Linear(cfg.hidden, action_size(cfg))
        self.v = nn.Linear(cfg.hidden, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.pi(x)
        value = torch.tanh(self.v(x)).squeeze(-1)
        return logits, value
