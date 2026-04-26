from dataclasses import dataclass

@dataclass(frozen=True)
class Move:
    """A single Battle Sheep move.
    src: source cell index (where you split a stack)
    dir: direction index 0..5 (axial hex directions)
    take: how many sheep moved (1..count[src]-1)
    """
    src: int
    dir: int
    take: int
