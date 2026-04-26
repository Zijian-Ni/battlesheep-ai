import random
from dataclasses import dataclass
from typing import List

try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

from .network import PolicyValueNet, NetConfig, action_size
from .selfplay import Sample

@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 2

def train_on_samples(net: PolicyValueNet, samples: List[Sample], cfg: NetConfig, tcfg: TrainConfig):
    if torch is None:
        raise RuntimeError("PyTorch not installed. Install torch to use training.")

    opt = torch.optim.Adam(net.parameters(), lr=tcfg.lr)
    net.train()

    data = samples[:]
    rng = random.Random(0)

    for ep in range(tcfg.epochs):
        rng.shuffle(data)
        for i in range(0, len(data), tcfg.batch_size):
            batch = data[i:i+tcfg.batch_size]
            x = torch.stack([s.x for s in batch], dim=0)
            target_pi = torch.stack([s.pi for s in batch], dim=0)
            target_z = torch.tensor([s.z for s in batch], dtype=torch.float32)

            logits, v = net(x)
            # Policy loss: cross-entropy with soft targets
            logp = F.log_softmax(logits, dim=1)
            loss_pi = -(target_pi * logp).sum(dim=1).mean()
            # Value loss: MSE
            loss_v = F.mse_loss(v, target_z)
            loss = loss_pi + loss_v

            opt.zero_grad()
            loss.backward()
            opt.step()

    return net
