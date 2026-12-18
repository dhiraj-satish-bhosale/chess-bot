"""Replay the published match and check paired openings, scores and predictions."""
import csv
from collections import Counter
from pathlib import Path

import chess.pgn

root = Path(__file__).resolve().parent
with (root / "data/positions.csv").open() as f:
    samples = {r["puzzle_id"]: r for r in csv.DictReader(f)}
with (root / "results/predictions.csv").open() as f:
    predictions = list(csv.DictReader(f))
assert len(samples) == len(predictions) == 128
ranks = []
for row in predictions:
    sample = samples.pop(row["puzzle_id"])
    board = chess.Board(sample["fen"])
    assert board.is_valid()
    target = board.parse_uci(sample["target_uci"])
    prediction = board.parse_san(row["phase5_san"])
    assert board.san(target) == sample["target_san"] == row["target_san"]
    rank = int(row["target_rank"])
    assert 1 <= rank <= board.legal_moves.count()
    assert (rank == 1) == (target == prediction)
    ranks.append(rank)
print("Sample top 1 / top 5", ranks.count(1), sum(r <= 5 for r in ranks))

counts, pairs = Counter(), {}
with (root / "results/phase5-vs-phase4.pgn").open() as f:
    while (game := chess.pgn.read_game(f)):
        assert not game.errors
        h = game.headers
        assert {h["White"], h["Black"]} == {"Phase 4", "Phase 5"}
        board = game.end().board()
        result = board.result()
        if result == "*" and (board.is_fifty_moves() or board.is_repetition(3)):
            result = "1/2-1/2"
        assert result == h["Result"] and result != "*"
        opening = tuple(board.move_stack[:10])
        pair = pairs.setdefault(h["Round"], {})
        assert h["White"] not in pair
        pair[h["White"]] = opening
        if result == "1/2-1/2":
            counts["draw"] += 1
        else:
            winner = h["White"] if result == "1-0" else h["Black"]
            counts["win" if winner == "Phase 5" else "loss"] += 1
assert len(pairs) == 12
assert all(p["Phase 4"] == p["Phase 5"] for p in pairs.values())
assert counts == {"win": 12, "draw": 5, "loss": 7}
print("Phase 5", dict(counts))
