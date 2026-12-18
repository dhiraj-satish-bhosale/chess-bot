# Chess Bot · Neural move selection and Monte Carlo Tree Search

**[Try the 128-position challenge](https://dhiraj-satish-bhosale.github.io/chess-bot/)** · [Start with a move the network missed](https://dhiraj-satish-bhosale.github.io/chess-bot/#JJKk1)

Choose a move, then compare it with the puzzle solution and the network's prediction before search. The board uses recorded predictions from training positions. You can explore the 29 misses without an account or a local installation.

[Watch @dhirajbhosale on Lichess](https://lichess.org/@/dhirajbhosale) · [Browse the positions](data/positions.csv) · [Inspect the training loss](training/policy_loss.py) · [Replay 24 games](results/phase5-vs-phase4.pgn)

I built a chess engine on a laptop with a 4 GB RTX 2050. A residual neural network proposes moves and estimates who is ahead. Monte Carlo Tree Search uses both predictions to decide which replies to explore before the clock runs out.

## Lichess ratings · 18 December 2026

| Bullet | Blitz | Rapid | Classical |
| ---: | ---: | ---: | ---: |
| **2036** | **1943** | **2145** | **2126** |
| 119 games | 388 games | 113 games | 106 games |

[Account snapshot](https://lichess.org/api/user/dhirajbhosale) taken on 18 December 2026 at 10:09 UTC. These ratings span multiple versions of the bot. [View live ratings and games](https://lichess.org/@/dhirajbhosale).

## Why Phase 5 still plays

Phase 5 learned from two million game and puzzle positions. In 12 paired openings against Phase 4, it scored **12 wins, 5 draws and 7 losses**. Each side had 80 simulations per move and played each opening once with each color.

The latest experiment, Phase 8, learned from the bot's own losses. It beat Phase 7 but scored only 9½ out of 24 against Phase 5. I kept Phase 5 as the default. [See the experiments and held-out results](METHODS.md).

The playing client warms up before matchmaking, covers all 20 first moves in its opening book and consults five-piece Syzygy endgame tables. It considers draw offers using exact endgame results or a sequence of stable evaluations.

## Inspect a decision

In [puzzle JJKk1](https://lichess.org/training/JJKk1), the target is **b4**. Before search, the model preferred **Bc5** and ranked b4 eleventh. The [prediction table](results/predictions.csv) includes misses like this alongside correct choices. Join it to the [128 training positions](data/positions.csv) by puzzle ID.

## Run the public checks

With Python 3.11, run these commands from the repository root.

```sh
python -m pip install python-chess
python verify.py
```

The checker validates the moves, checks the recorded rankings for consistency and replays the paired games. To try the training objective on CPU, run

```sh
python -m pip install torch
python training/policy_loss.py
```

The demo uses a small illustrative scorer. The production weights, full dataset, search implementation and Lichess client remain private.

## License

The [MIT license](LICENSE) applies only to Dhiraj Bhosale’s original source code. Puzzle data, game records, predictions, model weights and third-party material are excluded. The [Lichess puzzle database](https://database.lichess.org/#puzzles) is CC0.
