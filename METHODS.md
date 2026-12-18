# Training and evaluation

[Project overview](README.md) · [Sample](data/positions.csv) · [Predictions](results/predictions.csv)

## Phase 5 training

I mixed one million game positions with one million puzzle positions. I removed duplicate positions and excluded positions reserved for evaluation. Only the move predictor changed during this stage. The shared network layers and position evaluator stayed fixed.

The [loss function](training/policy_loss.py) combines cross-entropy against the target move with cross-entropy against the previous network's distribution. The first term rewards the recorded move. The second preserves some of the teacher's preferences among alternatives. The public example fits a small scorer for captures, checks and promotions using a fixed illustrative teacher. Its loss is useful for checking the calculation, not for estimating chess strength.

### Reading the sample

The 128 rows come from the [Lichess puzzle database](https://database.lichess.org/#puzzles) (CC0). I matched the boards and target moves to the first Phase 5 training shard. Each FEN describes the position **after** the puzzle's setup move. The next move is given in UCI coordinates and standard algebraic notation.

I ran the Phase 5 network on CPU and ranked legal moves before search. The first choice matched 99 of 128 targets and the top five included 126. These are training examples. The CSV records the top choice and target rank so readers can inspect individual mistakes without a checkpoint.

### Held-out first-choice agreement

| Reference move | Phase 4 | Phase 5 |
| --- | ---: | ---: |
| Puzzle solution | 1,445 / 2,048 | 1,458 / 2,048 |
| Move played in a game | 1,127 / 2,048 | 1,117 / 2,048 |
| Quiet Stockfish move | 609 / 2,033 | 608 / 2,033 |
| Active Stockfish move | 498 / 760 | 501 / 760 |

Agreement measures whether the network preferred a particular move before search. Several moves can be good in the same position.

## What changed

| Phase | Approach | What we learned |
| --- | --- | --- |
| **5 · Playing baseline** | Trained on two million examples from games and puzzles. | Scored 12 wins, 5 draws and 7 losses against Phase 4 in a short paired match. |
| **6 · Position evaluation** | Used [Lichess community Stockfish evaluations](https://database.lichess.org/#evals) to teach the network to assess positions. | Selected a position evaluator after 1.5 million training examples. |
| **7 · Hybrid** | Combined Phase 5 move selection with Phase 6 evaluation in a single network pass. | Added checks for quiet mating threats and opponent replies that force mate. |
| **8 · Learning from losses** | Compared decisions from real games with alternatives found by deeper analysis. | Reduced repeat mistakes on familiar positions. Performance on unseen mistakes stayed flat. |

### Playing on Lichess

- **Faster starts.** The client warms up the GPU before matchmaking, reserves its single game slot while a challenge is pending and reuses the engine between games. Two offline checks took under 5 ms each to attach to the warmed engine. Live first-move latency still needs measurement.
- **Opening coverage.** The book now includes a reply to every legal first move by White, including all 16 previously missing replies.
- **Draw decisions.** The bot can offer draws in proven draws or consistently equal endings. It can also accept an offer when clearly worse. A cooldown limits repeat offers.

## Learning from losses

In [one rapid game](https://lichess.org/d64ysnCO/black#109), Black had more than five minutes left and played **55...Qg2+**. The check looked forcing, but Stockfish evaluated the resulting line at roughly five pawns down for Black. The quiet **55...Rc5** held equality.

That game illustrates a recurring problem. In **40 of 47** costly decisions, the stronger move was neither a check nor a capture.

### From a game to a training example

1. **Replay the losses.** We reconstructed 21 games that ended in checkmate from local Lichess logs and verified the moves against the final positions.
2. **Find turning points.** We screened 2,621 positions at depth 13, then investigated three decisions per game with [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) at depth 24. We compared the best continuation with the line after the bot's move.
3. **Separate mistakes from forced losses.** Of the 63 decisions, 47 met the review criteria for a significant error. Forty occurred in the middlegame. This sample deliberately focuses on large evaluation swings.
4. **Teach the preference.** We used Direct Preference Optimization alongside imitation learning to favor the stronger alternative over the played move. We kept the position evaluator and shared network layers fixed, mixing in earlier examples to retain broader chess knowledge.
5. **Test on separate games.** We reserved the five most recent losses before training and compared both models on identical boards with equal search budgets.

| Repeat mistakes at 512 simulations per move | Phase 7 | Phase 8 |
| --- | ---: | ---: |
| Positions seen during training | 22 / 36 | **15 / 36** |
| Positions from held-out games | 4 / 11 | 4 / 11 |

Avoiding the original mistake can still leave a better move undiscovered. Both versions found Stockfish's first choice on just 3 of the 11 held-out positions. On a broader defensive test, first-choice agreement before search fell from 798 to 779 out of 1,982.

## Match results

Each comparison used 12 openings played twice with colors reversed. Both engines received the same simulation budget within a match. A win earns one point and a draw earns half a point.

| Phase 8 opponent | Simulations per move | Wins | Draws | Losses | Phase 8 score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 7 | 192 | 14 | 2 | 8 | **62.5%** |
| Phase 5 | 128 | 7 | 5 | 12 | **39.6%** |

**Why Phase 5 stays the default.** Phase 8 scored 9½ points out of 24 against the playing baseline. Combined with the unchanged result on unseen mistakes, that leaves too little evidence to promote it. These short offline matches cannot establish a live Elo gain.

### Next experiment

Can the engine find a quiet defensive move before committing to an attractive check? The next evaluation will use fresh defensive positions and longer paired matches at realistic time controls, with Phase 5 as the benchmark.

---

Inspired by [DeepMind's AlphaZero](https://arxiv.org/abs/1712.01815). Built with [PyTorch](https://pytorch.org/) and [python-chess](https://python-chess.readthedocs.io/en/latest/). Thanks to [Lichess](https://lichess.org/) and the [Stockfish project](https://stockfishchess.org/) for their contributions to computer chess.
