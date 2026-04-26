"""Tiny board renderer to the terminal.
This is *not* pretty, but it's good enough to debug and to demo quickly.
"""
from battlesheep.engine.board import AXIAL_DIRS

def ascii_state(state):
    # Very basic: list occupied coords
    parts = []
    for i,(q,r) in enumerate(state.board.coords):
        if state.owner[i] != 0:
            parts.append(f"({q},{r}) P{state.owner[i]}:{state.count[i]}")
    return " ".join(parts) if parts else "<empty>"
