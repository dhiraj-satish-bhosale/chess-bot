"""Phase 5 policy loss with a small CPU demonstration on the public sample.

The real trainer supplies network logits. The demonstration uses three move
features and a fixed illustrative teacher so it needs no checkpoint.
"""
import csv
from pathlib import Path

import chess
import torch
from torch.nn import functional as F


def policy_loss(p, y, soft):
    """Blend the target move with the frozen teacher's move distribution."""
    return 0.65 * F.cross_entropy(p, y) + 0.35 * F.cross_entropy(p, soft)


def sample_batch():
    path = Path(__file__).resolve().parents[1] / "data" / "positions.csv"
    features, targets = [], []
    with path.open() as stream:
        for row in csv.DictReader(stream):
            board = chess.Board(row["fen"])
            moves = list(board.legal_moves)
            target = board.parse_uci(row["target_uci"])
            if board.san(target) != row["target_san"]:
                raise ValueError(row["puzzle_id"])
            targets.append(moves.index(target))
            features.append(torch.tensor([
                [board.is_capture(m), board.gives_check(m), bool(m.promotion)]
                for m in moves
            ], dtype=torch.float32))
    x = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
    mask = torch.arange(x.shape[1])[None, :] >= torch.tensor(list(map(len, features)))[:, None]
    return x, mask, torch.tensor(targets)


def demo():
    torch.set_num_threads(1)
    x, padding, y = sample_batch()

    def logits(weights):
        return (x @ weights).masked_fill(padding, -1e4)

    teacher = logits(torch.tensor([0.5, 0.7, 1.0])).softmax(1)
    weights = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.AdamW([weights], lr=0.05)
    for step in range(101):
        loss = policy_loss(logits(weights), y, teacher)
        if step % 25 == 0:
            print(f"{len(y)} positions | step {step:3d} | training loss {loss.item():.4f}")
        if step < 100:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    demo()
