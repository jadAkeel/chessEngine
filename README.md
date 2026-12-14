# ChessNet

[Play a game](https://chessengine-u1ol.onrender.com/) · [API docs](https://chessengine-2.onrender.com/docs) · [Model evaluation](#why-s3)

ChessNet is a chess engine built with PyTorch and Monte Carlo tree search (MCTS).
A React board lets you play the engine as either color or invite a friend to a game by link.

Try **1. e4** and watch the move list. Increase the level to give the search more
time, or undo the last turn to try another line. The free API sleeps between visits.
If it takes a while to start, choose **Play locally** for a simple browser opponent.
You can switch back to ChessNet without resetting the board.

![ChessNet after 1. e4 e5, with the board, move list and search level controls](docs/chessnet.png)

## How it chooses a move

1. The [board](frontend/src/pages/ChessHybridApp.jsx) sends the position and move history to
   [FastAPI](backend/app/api/main.py). A position alone cannot tell the engine how many times it has occurred.
2. [ChessNet](backend/app/model/network.py) reads 20 board planes. Its policy head scores
   4,672 move indices and its value head estimates the position for the player to move.
3. [Search](backend/app/mcts/search.py) explores legal continuations in batches.
   It can reuse a subtree after the opponent replies. A [tactical check](backend/app/game/tactics.py)
   catches short forced mates and immediate material losses.
4. The API returns a move, candidate statistics and timing. The browser checks the move
   against its current board and discards replies that arrive after an undo or reset.

## Why S3

The included S3 network has 24 residual blocks, 160 channels and 11,757,287 trainable
parameters. I chose it for play with search based on two recorded comparisons.
Each used 486 positions, 150 simulations per position and a Stockfish evaluation
budget of 150,000 nodes. Lower average loss of estimated winning chances is better.

| Comparison | S3 | Other checkpoints |
| --- | ---: | --- |
| Endgame training variants | 4.50 pp | S1 4.60 pp, S2 4.73 pp |
| Alternate training run | 4.55 pp | Alternate 4.69 pp |

The differences are small. The alternate network did better without search in the
second comparison. These are historical results on a selected position suite,
not an Elo rating. [Evaluation method and checkpoint details](docs/MODEL_TRAINING_AND_DATA.md#s3-evaluation)

## Run locally

Use Python 3.11 or 3.12, Node.js 22 and Git LFS. The model is included in the
repository. You do not need a training dataset or an API key to play.

```bash
git clone https://github.com/jadAkeel/chessEngine.git
cd chessEngine
git lfs install --local
git lfs pull
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in Bash. From the repository root, start the API.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.api.main:app --app-dir backend
```

Open [readiness](http://127.0.0.1:8000/ready) to check the loaded checkpoint.
In a second terminal, run the frontend and open [localhost:5173](http://localhost:5173).

```bash
cd frontend
npm ci
npm run dev
```

## Verify a change

[GitHub Actions](https://github.com/jadAkeel/chessEngine/actions/workflows/checks.yml) runs the Python and JavaScript tests and builds the frontend on pushes to main and pull requests.

Run the Python suite from the root with the environment active. The frontend tests
use Node's built-in test runner.

```bash
python -m pytest -q
cd frontend
npm test
npm run build
```

[Architecture](docs/PROJECT_ARCHITECTURE.md) covers deployment and multiplayer limits.
[Search examples](docs/MCTS_MOVE_SELECTION_AND_DEMO.md) compare the HTTP endpoints.
[Training](docs/MODEL_TRAINING_AND_DATA.md) covers supervised learning, self-play and checkpoint selection.

## Chess Model Challenge

The separate [Chess Model Challenge](challenge/README.md) lets two API models
play each other with the same legal move list and swapped colors. Try the scripted
replay without a key, or use your own provider credentials for a live match.
The arena runs independently of ChessNet and its trained checkpoint.
