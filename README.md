# Battle Sheep AI — COMP3931 Individual Project

**Artificial Intelligence for Battle Sheep: A Monte Carlo Tree Search Approach**

**Author:** Zijian Ni (201753248) · University of Leeds · BSc Computer Science with AI  
**Module:** COMP3931 Individual Project · **Supervisor:** Steven Noble · **Session:** 2025/26

---

## Overview

This repository contains a complete Python implementation of AI agents for **Battle Sheep** — a two-player hexagonal board strategy game — as the software deliverable for the COMP3931 Individual Project.

The project implements and empirically evaluates three agents of increasing sophistication:

| Agent | Strategy | Avg. step time |
|-------|----------|----------------|
| `RandomAgent` | Uniform random legal move | < 1 ms |
| `GreedyAgent` | One-ply mobility maximisation | < 1 ms |
| `MCTSAgent` | UCT Monte Carlo Tree Search | ~68 ms (0.1 s budget) |

**Key results** (8 games per board × 3 boards = 24 games per pairing):

| Match-up | Wins | Win rate | Wilson 95% CI |
|----------|------|----------|---------------|
| MCTS vs Greedy | 21/24 | 87.5% | [69.0%, 95.7%] |
| Greedy vs Random | 19/24 | 79.2% | [59.5%, 90.8%] |
| MCTS vs Random | 24/24 | 100.0% | [86.2%, 100.0%] |

---

## Repository Structure

```
battlesheep/
├── agents/
│   ├── random_agent.py        # RandomAgent — uniform random baseline
│   ├── greedy_agent.py        # GreedyAgent — one-ply mobility heuristic
│   └── mcts_agent.py          # MCTSAgent — UCT MCTS with Zobrist transposition table
├── engine/
│   ├── board.py               # HexBoard: axial coordinates, precomputed rays
│   ├── boards.py              # Load preset boards from JSON
│   ├── move.py                # Move dataclass
│   ├── rules.py               # BattleSheepRules: legal moves, apply, terminal, winner
│   ├── state.py               # GameState: immutable frozen dataclass
│   └── zobrist.py             # Zobrist hashing for transposition table
├── eval/
│   └── tournament.py          # Tournament runner with CSV export
├── boards/
│   └── preset_boards.json     # 10 preset hex boards (B01–B10)
└── tests/
    └── test_rules_smoke.py    # 36 unit + integration tests (all passing)
results_mcts_vs_greedy.csv     # Tournament results: MCTS vs Greedy (24 games)
results_greedy_vs_random.csv   # Tournament results: Greedy vs Random (24 games)
results_mcts_vs_random.csv     # Tournament results: MCTS vs Random (24 games)
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Zijian-Ni/battlesheep-ai.git
cd battlesheep-ai

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux/macOS
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, pytest, scipy (see `requirements.txt`)

---

## Quick Start

### Run a single game (MCTS vs Greedy)

```bash
python -m battlesheep.eval.tournament \
  --agent1 mcts --agent2 greedy \
  --board-ids B01 --games 1
```

### Reproduce the full paper tournament

```bash
# MCTS vs Greedy (8 games × 3 boards)
python -m battlesheep.eval.tournament \
  --agent1 mcts --agent2 greedy \
  --board-ids B01,B03,B05 --games 8 \
  --time-budget 0.1 --csv results_mcts_vs_greedy.csv

# Greedy vs Random
python -m battlesheep.eval.tournament \
  --agent1 greedy --agent2 random \
  --board-ids B01,B03,B05 --games 8 \
  --csv results_greedy_vs_random.csv

# MCTS vs Random
python -m battlesheep.eval.tournament \
  --agent1 mcts --agent2 random \
  --board-ids B01,B03,B05 --games 8 \
  --time-budget 0.1 --csv results_mcts_vs_random.csv
```

### Run the test suite

```bash
python -m pytest battlesheep/tests/ -v
# Expected: 36 passed in ~1.4 s
```

---

## Game Rules (Brief)

Battle Sheep is a two-player abstract strategy game on a hexagonal board:

1. Each player starts with a stack of **16 sheep** on a border hex.
2. On each turn, a player **splits** a stack (taking 1 to *n*−1 sheep) and **slides** the split portion in one of six directions to the **farthest empty hex**.
3. The game ends when neither player can move. The player occupying more hexes **wins**; ties are broken by largest connected region.

---

## MCTS Agent Details

The `MCTSAgent` implements UCT (Upper Confidence Bounds applied to Trees):

- **Selection:** UCT formula with exploration constant *C* = 1.2
- **Expansion:** Add one unexplored child per iteration
- **Simulation:** Fast random rollout (`_random_move_fast`) — samples without full enumeration
- **Backpropagation:** Alternating sign per player (perspective-aware)
- **Transposition table:** Zobrist hashing to share statistics across repeated states
- **Time budget:** Configurable per-move wall-clock limit (default 0.5 s; experiments use 0.1 s)

### Bug fixes applied

Three correctness defects were identified and fixed during development (documented in the project report):

1. **Missing `HexBoard.n` property** — `@property` added to `board.py`
2. **UCT perspective error** — opponent nodes now negate Q value (`perspective = ±1`)
3. **Greedy mobility inversion** — correct player perspective enforced after `rules.apply()`

---

## Boards

Ten preset boards are provided in `battlesheep/boards/preset_boards.json`:

| Board | Cells | Description |
|-------|-------|-------------|
| B01 | 19 | Small standard |
| B02 | 61 | Large standard |
| B03 | 60 | Medium |
| B04 | 59 | Medium with asymmetry |
| B05 | 58 | Medium with holes |
| B06–B10 | varies | Further hole/irregular variants |

---

## Project Report

The full project report (`NI26-FINAL.pdf`) is submitted separately to Minerva.  
Raw tournament CSV results are included in this repository for independent verification.

---

## License

This project was produced as assessed coursework for COMP3931 at the University of Leeds.  
All code is original work by Zijian Ni unless noted in Appendix B of the project report.
