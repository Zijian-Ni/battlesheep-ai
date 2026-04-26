import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

from battlesheep.engine.boards import load_preset_boards
from battlesheep.engine.rules import BattleSheepRules
from battlesheep.engine.state import GameState
from battlesheep.agents.random_agent import RandomAgent
from battlesheep.agents.greedy_agent import GreedyAgent
from battlesheep.agents.mcts_agent import MCTSAgent

AGENTS = {
    "random": lambda: RandomAgent(seed=0),
    "greedy": lambda: GreedyAgent(),
    "mcts":   lambda: MCTSAgent(time_budget_s=0.4, max_iters=10_000),
}

def play_game(board, rules, a1, a2, max_plies=400):
    """Play one game; return (winner, elapsed_s, ply_count, move_times_ms)."""
    state = GameState.initial(board, rules)
    agents = {1: a1, 2: a2}
    move_times: List[float] = []  # ms per move

    t0 = time.perf_counter()
    while state.ply < max_plies and not rules.is_terminal(state):
        agent = agents[state.player]
        mt0 = time.perf_counter()
        mv = agent.select_move(state, rules)
        move_times.append((time.perf_counter() - mt0) * 1000)
        if mv is None:
            state = state._replace(player=3-state.player, ply=state.ply+1)
            continue
        state = rules.apply(state, mv)
    elapsed = time.perf_counter() - t0
    return rules.winner(state), elapsed, state.ply, move_times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", default="battlesheep/boards/preset_boards.json")
    ap.add_argument("--agent1", choices=AGENTS.keys(), default="mcts")
    ap.add_argument("--agent2", choices=AGENTS.keys(), default="greedy")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--board-ids", default=None,
                    help="Comma-separated board ids to run, e.g. B01,B02 (default: all)")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="Override MCTS time budget per move in seconds (default: agent default)")
    ap.add_argument("--csv", default=None,
                    help="Optional path to write per-game CSV results (e.g. results.csv)")
    args = ap.parse_args()

    boards = load_preset_boards(args.boards)
    rules  = BattleSheepRules(start_stack=16)

    def make_agent(name):
        if args.time_budget is not None and name == "mcts":
            return MCTSAgent(time_budget_s=args.time_budget, max_iters=10_000)
        return AGENTS[name]()

    a1 = make_agent(args.agent1)
    a2 = make_agent(args.agent2)

    csv_rows: List[Dict] = []

    if args.board_ids:
        wanted = set(x.strip() for x in args.board_ids.split(","))
        boards = {k: v for k, v in boards.items() if k in wanted}

    for bid, board in boards.items():
        w1 = w2 = draws = 0
        game_times: List[float]      = []
        all_move_times: List[float]  = []
        ply_counts: List[int]        = []

        for g in range(args.games):
            if g % 2 == 0:
                winner, t, plies, mtimes = play_game(board, rules, a1, a2)
                if winner == 1:   w1 += 1
                elif winner == 2: w2 += 1
                else:             draws += 1
                a1_wins_this = int(winner == 1)
            else:
                winner, t, plies, mtimes = play_game(board, rules, a2, a1)
                if winner == 1:   w2 += 1
                elif winner == 2: w1 += 1
                else:             draws += 1
                a1_wins_this = int(winner == 2)

            game_times.append(t)
            all_move_times.extend(mtimes)
            ply_counts.append(plies)

            if args.csv:
                csv_rows.append({
                    "board": bid,
                    "game": g,
                    "agent1": args.agent1,
                    "agent2": args.agent2,
                    "winner_seat": winner,   # 1 or 2 in that game
                    "a1_win": a1_wins_this,
                    "plies": plies,
                    "game_time_s": f"{t:.4f}",
                    "avg_move_ms": f"{sum(mtimes)/len(mtimes):.2f}" if mtimes else "0",
                })

        total  = w1 + w2 + draws
        avg_gt = sum(game_times) / len(game_times)
        avg_mt = sum(all_move_times) / len(all_move_times) if all_move_times else 0
        avg_pl = sum(ply_counts) / len(ply_counts)
        print(
            f"{bid}: {args.agent1} vs {args.agent2} → "
            f"W/L/D = {w1}/{w2}/{draws}  win_rate={w1/total:.3f}  "
            f"| avg_game={avg_gt:.3f}s  avg_move={avg_mt:.1f}ms  avg_plies={avg_pl:.1f}"
        )

    if args.csv and csv_rows:
        out = Path(args.csv)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n[csv] Results saved → {out.resolve()}")


if __name__ == "__main__":
    main()
