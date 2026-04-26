#!/usr/bin/env bash
python -m battlesheep.eval.tournament --boards battlesheep/boards/preset_boards.json --agent1 mcts --agent2 greedy --games 40
