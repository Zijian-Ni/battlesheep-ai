import json
from pathlib import Path
from typing import Dict, List, Tuple
from .board import HexBoard

def _hex_coords_radius(radius: int) -> List[Tuple[int,int]]:
    coords = []
    for q in range(-radius, radius+1):
        for r in range(-radius, radius+1):
            s = -q-r
            if max(abs(q), abs(r), abs(s)) <= radius:
                coords.append((q,r))
    return coords

def load_preset_boards(json_path: str) -> Dict[str, HexBoard]:
    """Load boards from preset JSON and return id -> HexBoard."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out: Dict[str, HexBoard] = {}
    for b in data:
        base = b["base"]
        if base["type"] != "hex_radius":
            raise ValueError("Only hex_radius base is supported in this scaffold")
        coords = set(_hex_coords_radius(int(base["radius"])))
        for h in b.get("holes", []):
            coords.discard(tuple(h))
        board = HexBoard.from_coords(sorted(coords))
        out[b["id"]] = board
    return out
