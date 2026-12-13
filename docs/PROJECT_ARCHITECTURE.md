# Architecture

## A turn against ChessNet

[ChessHybridApp](../frontend/src/pages/ChessHybridApp.jsx) owns the current game.
It uses chess.js for legal moves and game history, and react-chessboard for display.
The [game utilities](../frontend/src/utils/game.mjs) handle notation, captures and the
optional local practice opponent.

The board posts FEN, the starting position and a sequence of UCI moves to
[`/fastmove`](../backend/app/api/main.py). The API replays the moves and verifies
the resulting position, including the clocks. If the history is inconsistent,
it searches the supplied position without relying on the history.

[Board encoding](../backend/app/game/board_encoding.py) represents the current position
as 20 planes. Twelve hold pieces, four hold castling rights and the remaining four
encode the turn, en passant target and move counters. Black positions rotate by
180 degrees. [Move encoding](../backend/app/game/move_encoding.py) uses 73 planes
per square, including underpromotions.

[Search](../backend/app/mcts/search.py) uses batched model inference and a cooperative
time limit. The API holds a lock while reusing the search tree. Concurrent requests
therefore share CPU time and may queue. The game ID is a log field. Reuse depends on
the board and its history. The [terminal engine](../backend/app/core/engine.py) also
supports cached analysis. The [policy ranker](../backend/app/game/fast_policy.py)
is shared with the Lichess bot.

## Service boundaries

- `/health` reports the process state. `/ready` requires trained weights and exposes the
  checkpoint hash and Render revision when available. Random weights are limited to
  local tests with `ALLOW_RANDOM_WEIGHTS=1` and fail the readiness check.
- `/gemini-move` is an optional API-only opponent. Configure `GEMINI_API_KEY` on the
  server if needed. The web board uses ChessNet by default.
- `/ws/{room_id}` keeps a room's position in memory until the last connection closes.
  The server checks legality and broadcasts accepted moves. A room link is for casual
  play. There are no authenticated seats or persistent game records. Use one API worker.
- The browser can play against a separate local bot when the API is starting or
  unavailable. It favors immediate mates, captures and central squares. Switching
  opponents preserves the position and cancels any pending engine reply.

## Hosting

[Render configuration](../render.yaml) defines a static Vite site and a Python web
service. Set `VITE_API_BASE_URL` to the API origin at build time. The client derives
the WebSocket origin unless `VITE_WS_BASE_URL` is set. Redeploy the static site
after changing these values. A free API can sleep during inactivity. Local practice
works once the page has loaded, while neural search and rooms require the API.
