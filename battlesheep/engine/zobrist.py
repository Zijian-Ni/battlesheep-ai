import random
from dataclasses import dataclass
from typing import List

@dataclass
class Zobrist:
    """Simple Zobrist hash for (cell owner, count bucket, player).
    We bucket counts to keep tables small; for Battle Sheep, counts are typically <= 16.
    """
    n: int
    max_bucket: int
    table_owner: List[List[int]]   # [n][3] for owner 0/1/2
    table_count: List[List[int]]   # [n][max_bucket+1]
    table_player: List[int]        # [3] only use indices 1,2

    @staticmethod
    def make(n: int, max_bucket: int = 16, seed: int = 12345) -> "Zobrist":
        rng = random.Random(seed)
        table_owner = [[rng.getrandbits(64) for _ in range(3)] for _ in range(n)]
        table_count = [[rng.getrandbits(64) for _ in range(max_bucket+1)] for _ in range(n)]
        table_player = [0, rng.getrandbits(64), rng.getrandbits(64)]
        return Zobrist(n=n, max_bucket=max_bucket, table_owner=table_owner, table_count=table_count, table_player=table_player)

    def hash(self, owner: List[int], count: List[int], player: int) -> int:
        h = 0
        for i in range(self.n):
            o = owner[i]
            c = count[i]
            if o == 0 and c == 0:
                continue
            h ^= self.table_owner[i][o]
            h ^= self.table_count[i][min(c, self.max_bucket)]
        h ^= self.table_player[player]
        return h
