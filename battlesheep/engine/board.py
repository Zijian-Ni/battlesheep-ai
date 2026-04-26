import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Axial hex direction vectors (pointy-top axial coordinates):
# 0 E, 1 NE, 2 NW, 3 W, 4 SW, 5 SE
AXIAL_DIRS: List[Tuple[int,int]] = [
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
]

def hex_distance(a: Tuple[int,int], b: Tuple[int,int]) -> int:
    aq, ar = a
    bq, br = b
    # Convert to cube coords (x=q, z=r, y=-x-z)
    ax, az = aq, ar
    ay = -ax - az
    bx, bz = bq, br
    by = -bx - bz
    return max(abs(ax-bx), abs(ay-by), abs(az-bz))

@dataclass(frozen=True)
class HexBoard:
    """A fixed hex-grid board defined by a set/list of axial coordinates."""
    coords: List[Tuple[int,int]]              # index -> (q,r)
    coord_to_idx: Dict[Tuple[int,int], int]  # (q,r) -> index
    neighbors: List[List[int]]               # [n][6], -1 if missing
    rays: List[List[List[int]]]              # [n][6] list of indices along direction (excluding start)

    @property
    def n(self) -> int:
        """Number of cells on the board."""
        return len(self.coords)

    @staticmethod
    def from_coords(coords: List[Tuple[int,int]]) -> "HexBoard":
        coords = list(coords)
        coord_to_idx = {c:i for i,c in enumerate(coords)}
        n = len(coords)
        neighbors = [[-1]*6 for _ in range(n)]

        for i, (q,r) in enumerate(coords):
            for d, (dq,dr) in enumerate(AXIAL_DIRS):
                nxt = (q+dq, r+dr)
                neighbors[i][d] = coord_to_idx.get(nxt, -1)

        # Precompute rays: for each (cell,dir), step until edge
        rays: List[List[List[int]]] = [[[] for _ in range(6)] for _ in range(n)]
        for i in range(n):
            for d in range(6):
                path = []
                cur = i
                while True:
                    nxt = neighbors[cur][d]
                    if nxt == -1:
                        break
                    path.append(nxt)
                    cur = nxt
                rays[i][d] = path

        return HexBoard(coords, coord_to_idx, neighbors, rays)

    def farthest_pair(self) -> Tuple[int,int]:
        """Pick two far-apart cells for deterministic starting positions."""
        # Deterministic: take extremes by (q,r,q+r), then refine by distance.
        candidates = []
        for i,(q,r) in enumerate(self.coords):
            candidates.append((q, i))
            candidates.append((r, i))
            candidates.append((q+r, i))
            candidates.append((-q, i))
            candidates.append((-r, i))
            candidates.append((-(q+r), i))
        candidates.sort()
        # take a small set of extreme indices
        extreme = list({idx for _,idx in (candidates[:8] + candidates[-8:])})
        best = (0, 0, -1)
        for a in extreme:
            for b in extreme:
                if a >= b:
                    continue
                dist = hex_distance(self.coords[a], self.coords[b])
                if dist > best[2]:
                    best = (a, b, dist)
        return best[0], best[1]
