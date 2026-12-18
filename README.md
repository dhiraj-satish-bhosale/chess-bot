# AlphaZero Chess Bot

[Watch on Lichess](https://lichess.org/@/dhirajbhosale) · [How it plays](#how-it-plays) · [Learning from losses](#learning-from-losses) · [Match results](#match-results)

An AlphaZero-inspired chess engine built and tested on a Lenovo IdeaPad Gaming 3 with a 4 GB RTX 2050. The project explores how far a small neural network can go when it spends its limited thinking time on the right moves.

**December 2026 · Phase 5 is the playing default. Phase 8 is the latest research candidate.** Phase 8 beat its immediate predecessor in a short match but lost to Phase 5. The opening, startup and draw improvements are available across all three versions.

> **Public scope**  
> This repository preserves an earlier implementation and older checkpoints. The current engine, trained weights, training pipeline and private game data are maintained separately. This page documents the methods and measured results.

## How it plays

The network answers two questions about a position. The **policy** suggests which moves deserve a closer look. The **value** estimates how promising the position is. Monte Carlo Tree Search uses both predictions to explore replies, revisiting promising lines as the clock allows.

The engine also uses an opening book, checks forcing lines for tactical threats and consults local Syzygy tables for exact results in supported endgames with up to five pieces. Stockfish supplies offline analysis and training targets. The bot chooses its own moves during play.

## What changed

| Phase | Approach | What we learned |
| --- | --- | --- |
| **5 · Playing baseline** | Trained on two million examples drawn from games, puzzles and analyzed positions. | Scored 12 wins, 5 draws and 7 losses against Phase 4 in a short paired match. |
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
