# MCTS Move Selection And Demo

The engine chooses moves by combining neural-network intuition with Monte Carlo Tree Search. The network gives an initial policy and value. MCTS improves that initial guess by searching legal continuations and updating tree statistics.

## Neural Network Intuition

For a given board, `ChessNet` predicts:

- policy logits over `4672` possible move indexes
- a value estimate in `[-1, 1]`

The policy logits are converted into probabilities only for legal moves. This gives MCTS a prior probability for each legal child move.

The value estimate gives MCTS a first evaluation of leaf positions. The search also blends this neural value with a classical board evaluation, controlled by `mcts.classical_value_alpha`.

## MCTS Search Loop

The search process is:

1. Expand the root using model policy and value.
2. Repeat for the configured number of simulations.
3. Select child moves using a PUCT-style score.
4. Apply virtual visits while batched inference is pending.
5. Expand leaf nodes with model predictions.
6. Backpropagate the evaluated value through the search path.
7. Build a policy target from child visit counts.
8. Adjust the root policy for repetition and penalties.
9. Select the final root move.

Default config includes:

```yaml
mcts:
  num_simulations: 256
  c_puct: 1.8
  temperature: 1.0
  inference_batch_size: 16
  classical_value_alpha: 0.35
  fpu_reduction: 0.25
  reuse_tree: true
```

The tree is retained between searches: a search on the same position continues it, and a search after the played move and the reply starts from that subtree (see [SEARCH_STRENGTH_2026-09-22.md](SEARCH_STRENGTH_2026-09-22.md)).

The API can use smaller or adaptive simulation budgets for interactive speed.

## Selection

During selection, each child receives a score based on:

- `Q`: the average value from previous simulations
- `U`: exploration bonus from the policy prior
- in-flight (virtual) visits counted as losses diluted by the child's real visits
- first-play urgency: an unvisited child starts from the parent's value minus `fpu_reduction`
- move penalties for risky or unproductive moves, computed once per node and cached on the edge

The core idea is:

```text
score = value term + exploration term - virtual loss - move penalties
```

The search therefore balances moves that already look good with moves that the policy prior says deserve exploration.

## Expansion And Evaluation

When MCTS reaches a leaf node, it asks the neural network for:

- policy logits for legal child priors
- value for the leaf position

The engine expands children only for legal moves. If root noise is enabled, it can mix Dirichlet noise into root priors to encourage exploration during self-play.

The value used by MCTS is blended:

```text
blended_value = classical_alpha * classical_value + (1 - classical_alpha) * neural_value
```

Progress penalties can reduce the value when the halfmove clock suggests the game is becoming stagnant.

## MCTS Backpropagation

MCTS backpropagation updates search-tree statistics, not neural-network weights.

For each node in the reversed search path:

- increment `visit_count`
- add the current value to `value_sum`
- flip the sign of the value for the opponent perspective

The node quality is:

```text
q = value_sum / visit_count
```

This tells future simulations which branches have performed well in search.

## MCTS Backpropagation Vs Neural Network Backpropagation

These two processes share the word "backpropagation", but they are different:

- MCTS backpropagation updates tree statistics such as visits and average value.
- Neural-network backpropagation computes gradients and updates model weights.

MCTS backpropagation happens during move search. It affects only the current search tree.

Neural-network backpropagation happens during training. It changes `ChessNet` parameters through the optimizer.

## Penalties And Repetition Handling

The search includes penalties that guide the engine away from weak behavior:

- oscillating a piece back and forth
- repeating positions without useful progress
- reaching draw-claim conditions
- increasing the halfmove clock without capture or pawn progress
- leaving valuable pieces tactically exposed
- violating chess principles such as king safety, development, center control, and piece activity

At the root, the policy can also be adjusted to reduce repeated positions. This helps self-play generate more useful games and helps the engine avoid unnecessary repetition in play.

## Final Move Selection

After simulations finish, the engine builds a policy target from root child visit counts. Temperature controls how sharp or broad this distribution is.

The final move is selected from the adjusted root policy. If the top two moves are close, the engine compares penalties and can prefer the safer move.

The API returns:

- `best_move`
- visit counts
- policy target
- adjusted policy target
- root value
- optional diagnostics

## Interactive search

By default, `/fastmove` runs a single search with a time budget. At level 6 the
base limits are 5 seconds in the opening, 7 in the middlegame and 12 in the
endgame. Checks, forced replies and capture-heavy positions can add up to two
seconds, capped at 12 before level scaling. The deadline is cooperative. A batch
already in progress can finish after the deadline.

Set `adaptive` to `false` for a screened policy move without MCTS. Use `/bestmove`
for a fixed simulation count, or `/predict` to inspect the network's legal move
ranking. The engine does not update its weights during play.

## Try the API

Start the [local service](../README.md#run-locally) first. This Python example
uses the same move history as the board after 1. e4.

```python
import json
from urllib.request import Request, urlopen

import chess

board = chess.Board()
board.push_uci("e2e4")
payload = {"fen": board.fen(), "moves": ["e2e4"], "depth": 2}
request = Request(
    "http://127.0.0.1:8000/fastmove",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    result = json.load(response)

assert result["adaptive"]["history"]
board.push_uci(result["move"])
print(result["san"], result["source"], result["timing_ms"])
```

For candidate visits and values, inspect `result["candidates"]`. The reported
source distinguishes a proven mate, a policy move and an MCTS decision.
