from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
import time

import chess
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.infra.config import get_current_config, load_config, validate_config
from app.infra.device import select_device
from app.infra.logging import setup_logging
from app.infra.runtime import configure_torch_runtime
from app.game.fast_policy import _fast_policy_move, _legal_moves_with_probs
from app.game.tactics import find_forcing_mate_in_two, find_mate_in_one, select_safe_move
from app.mcts.search import MCTS
from app.model.inference import predict_boards
from app.model.network import ChessNet
from app.opponents.gemini import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_THINKING_LEVEL,
    GeminiInvalidResponseError,
    GeminiNotConfiguredError,
    GeminiOpponent,
    GeminiProviderError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)


load_dotenv()
load_config()
logger = setup_logging('api.main')

MODEL: ChessNet | None = None
DEVICE: str | None = None


class ConnectionManager:
    def __init__(self) -> None:
        self.rooms: dict[str, set[WebSocket]] = {}
        self.room_fens: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def connect(self, room_id: str, websocket: WebSocket) -> str:
        await websocket.accept()
        async with self._lock:
            self.rooms.setdefault(room_id, set()).add(websocket)
            fen = self.room_fens.setdefault(room_id, chess.STARTING_FEN)

        logger.info(f"Room connected | room={room_id} | clients={len(self.rooms[room_id])}")
        return fen

    async def disconnect(self, room_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            room = self.rooms.get(room_id)
            if room is not None:
                room.discard(websocket)
                if not room:
                    self.rooms.pop(room_id, None)
                    self.room_fens.pop(room_id, None)

        logger.info(f"Room disconnected | room={room_id}")

    async def play(self, room_id: str, move: chess.Move) -> dict:
        # Validate and commit against the same position, even on simultaneous sends.
        async with self._lock:
            board = chess.Board(self.room_fens[room_id])
            if board.is_game_over() or move not in board.legal_moves:
                return {'type': 'error', 'error': 'Illegal move', 'room_id': room_id, 'fen': board.fen()}
            board.push(move)
            self.room_fens[room_id] = board.fen()
            return {'type': 'move', 'move': move.uci(), 'room_id': room_id, 'fen': board.fen()}

    async def broadcast(self, room_id: str, payload: dict) -> None:
        async with self._lock:
            sockets = list(self.rooms.get(room_id, set()))

        stale: list[WebSocket] = []
        for websocket in sockets:
            try:
                await websocket.send_json(payload)
            except Exception:
                stale.append(websocket)

        for websocket in stale:
            await self.disconnect(room_id, websocket)


manager = ConnectionManager()


class FenRequest(BaseModel):
    fen: str


class BestMoveRequest(FenRequest):
    simulations: int | None = Field(default=None, ge=1, le=80)


class PredictRequest(FenRequest):
    topk: int | None = Field(default=5, ge=1, le=50)


class FastMoveRequest(FenRequest):
    game_id: str | None = Field(default=None, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    topk: int | None = Field(default=16, ge=1, le=36)
    # UI strength slider: scales the stage-aware thinking time unless time_budget_sec is given.
    depth: int | None = Field(default=6, ge=1, le=10)
    # Cap on root visits for the search (retained visits count towards it).
    max_simulations: int | None = Field(default=None, ge=0, le=1024)
    # False: instant policy move (screened), no search.
    adaptive: bool = True
    time_budget_sec: float | None = Field(default=None, gt=0.0, le=30.0)
    # Optional game history: UCI moves from start_fen (default: the standard start).
    # When it reproduces `fen`, the search sees repetitions and keeps its tree between moves.
    moves: list[str] | None = Field(default=None, max_length=1200)
    start_fen: str | None = None


class GeminiMoveRequest(FenRequest):
    pass


def _validate_fen(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen.strip())
    except ValueError as exc:
        raise HTTPException(400, 'Invalid FEN') from exc
    if not board.is_valid():
        raise HTTPException(400, 'Invalid chess position')
    return board


def _get_model() -> ChessNet:
    if MODEL is None:
        logger.error("MODEL not loaded")
        raise HTTPException(503, 'Model not loaded')
    return MODEL


def _get_device() -> str:
    if DEVICE is None:
        logger.error("DEVICE not initialized")
        raise HTTPException(503, 'Device not initialized')
    return DEVICE


def _load_model():
    cfg = load_config()
    validate_config(cfg)

    device = select_device(cfg.system.device)
    configure_torch_runtime(cfg, device=str(device), role='api', worker_count=1)

    model = ChessNet(cfg).to(device)

    path = Path(cfg.system.checkpoint_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path

    if path.is_file():
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            stream.seek(0)
            weights = torch.load(stream, map_location=device, weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.checkpoint_sha256 = digest
        logger.info("Loaded %s (SHA-256 %s)", path.name, digest)
    else:
        allow_random = os.environ.get("ALLOW_RANDOM_WEIGHTS", "").lower() in ("1", "true", "yes")
        if not allow_random:
            raise RuntimeError(
                f"Checkpoint not found at '{path}'. "
                "Set ALLOW_RANDOM_WEIGHTS=1 (or true/yes) to allow random-weight startup (testing only)."
            )
        logger.warning("Using random weights for testing")

    model.eval()
    return model, str(device)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


# Reuse the subtree only when the supplied position and game history match.
_MCTS_BY_MODEL: dict[tuple[int, str], MCTS] = {}
_SEARCH_LOCK = threading.Lock()


def _get_mcts(model, device) -> MCTS:
    key = (id(model), str(device))
    mcts = _MCTS_BY_MODEL.get(key)
    if mcts is None:
        mcts = MCTS(model=model, cfg=getattr(model, 'cfg', None), device=device)
        _MCTS_BY_MODEL[key] = mcts
    return mcts


def _run_mcts(
    model,
    board,
    device,
    simulations,
    *,
    time_limit_sec: float | None = None,
    cumulative: bool = False,
) -> dict:
    """Run the shared per-model MCTS and return its raw result.

    ``simulations`` is the number of new rollouts, or with ``cumulative=True`` the
    total root visits to reach (counting visits retained from an earlier search of
    the same game). ``time_limit_sec`` is a cooperative deadline.
    """
    with _SEARCH_LOCK:
        mcts = _get_mcts(model, device)
        target = max(1, int(simulations))
        retained = mcts.retained_visits(board) if cumulative else 0
        run = max(1, target - retained)
        logger.info(f"[MCTS START] sims={run} target={target} retained={retained} budget={time_limit_sec}")
        kwargs = {} if time_limit_sec is None else {'time_limit_sec': max(0.01, float(time_limit_sec))}
        result = mcts.search(board, num_simulations=run, **kwargs)
    move = result.get('best_move')
    if move is None or move not in board.legal_moves:
        logger.error("[MCTS ERROR] MCTS did not return a legal move")
        raise HTTPException(500, 'MCTS did not return a legal move')
    return result


def _best_move_with_mcts(
    model,
    board,
    device,
    simulations,
    include_diagnostics: bool = False,
    time_limit_sec: float | None = None,
    cumulative: bool = False,
):
    start = time.perf_counter()
    result = _run_mcts(model, board, device, simulations, time_limit_sec=time_limit_sec, cumulative=cumulative)
    move = result['best_move']
    logger.info(
        f"[MCTS DONE] move={move.uci()} | root_visits={sum(result.get('visit_counts', {}).values())} | "
        f"completed={result.get('completed_simulations')} | search_ms={_elapsed_ms(start)}"
    )
    if include_diagnostics:
        return move.uci(), board.san(move), result.get('root_diagnostics', [])
    return move.uci(), board.san(move)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, DEVICE

    try:
        MODEL, DEVICE = _load_model()
        logger.info(f"ChessNet ready on {DEVICE}")
        if DEVICE == 'cpu':
            # Pay the one-time TorchScript cost before /health lets the UI request a move.
            warmup_start = time.perf_counter()
            predict_boards(MODEL, [chess.Board()], device=DEVICE)
            logger.info("CPU inference ready | warmup_ms=%s", _elapsed_ms(warmup_start))
    except Exception:
        if os.environ.get("GEMINI_API_KEY", "").strip():
            MODEL, DEVICE = None, None
            logger.exception("ChessNet unavailable; continuing with the configured Gemini opponent")
        else:
            logger.exception("Failed to load ChessNet")
            raise

    try:
        yield
    finally:
        _MCTS_BY_MODEL.clear()
        MODEL, DEVICE = None, None


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()

    response = await call_next(request)

    duration = round((time.time() - start) * 1000, 2)
    logger.info("%s %s returned %s in %s ms", request.method, request.url.path, response.status_code, duration)

    return response


@app.get('/')
def root():
    return {'ok': True}


@app.get('/health')
def health():
    return {
        'ok': True,
        'model': MODEL is not None,
        'checkpoint_sha256': getattr(MODEL, 'checkpoint_sha256', None),
        'revision': os.getenv('RENDER_GIT_COMMIT'),
        'device': str(DEVICE),
        'gemini': {
            'configured': bool(os.environ.get('GEMINI_API_KEY', '').strip()),
            'model': os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL),
            'thinking_level': os.environ.get(
                'GEMINI_THINKING_LEVEL',
                DEFAULT_GEMINI_THINKING_LEVEL,
            ).lower(),
        },
    }


@app.get('/ready')
def ready():
    """Report readiness only after trained weights and startup inference succeed."""
    if not getattr(MODEL, 'checkpoint_sha256', None):
        raise HTTPException(503, 'Trained model unavailable')
    return health()


@app.post('/gemini-move')
async def gemini_move(req: GeminiMoveRequest):
    total_start = time.perf_counter()
    board = _validate_fen(req.fen)
    if board.is_game_over(claim_draw=True):
        raise HTTPException(400, 'Game over')

    fen_before = board.fen()
    try:
        result = await GeminiOpponent().choose_move(board)
    except GeminiNotConfiguredError as exc:
        logger.warning("Gemini opponent is not configured: %s", exc)
        raise HTTPException(503, 'Gemini API is not configured') from exc
    except GeminiRateLimitError as exc:
        logger.warning("Gemini opponent rate limit reached")
        raise HTTPException(429, 'Gemini rate limit reached') from exc
    except GeminiTimeoutError as exc:
        logger.warning("Gemini opponent request timed out")
        raise HTTPException(504, 'Gemini request timed out') from exc
    except GeminiInvalidResponseError as exc:
        logger.warning("Gemini opponent returned an invalid move: %s", exc)
        raise HTTPException(502, 'Gemini returned an invalid move') from exc
    except GeminiProviderError as exc:
        logger.warning("Gemini opponent request failed: %s", exc)
        raise HTTPException(502, 'Gemini request failed') from exc

    san = board.san(result.move)
    board.push(result.move)
    return {
        'move': result.move.uci(),
        'san': san,
        'source': 'gemini',
        'model': result.model,
        'thinking_level': result.thinking_level,
        'fen_before': fen_before,
        'fen_after': board.fen(),
        'timing_ms': {'total': _elapsed_ms(total_start)},
    }


@app.post('/predict')
def predict(req: PredictRequest):
    total_start = time.perf_counter()

    model = _get_model()
    validate_start = time.perf_counter()
    board = _validate_fen(req.fen)
    validate_ms = _elapsed_ms(validate_start)

    predict_start = time.perf_counter()
    with torch.no_grad():
        logits, value = model.predict(board, device=_get_device())
    predict_ms = _elapsed_ms(predict_start)

    rank_start = time.perf_counter()
    moves = _legal_moves_with_probs(board, logits, req.topk)
    rank_ms = _elapsed_ms(rank_start)
    total_ms = _elapsed_ms(total_start)
    logger.info(
        f"/predict TIMING | validate_ms={validate_ms} | predict_ms={predict_ms} | "
        f"rank_ms={rank_ms} | total_ms={total_ms} | topk={req.topk}"
    )

    return {
        'value': float(value),
        'moves': moves,
        'timing_ms': {
            'validate': validate_ms,
            'predict': predict_ms,
            'rank': rank_ms,
            'total': total_ms,
        },
    }


# The six UI levels scale a stage-aware budget; an explicit API budget still wins.
FASTMOVE_LEVEL_FACTOR = {1: 0.35, 2: 0.50, 3: 0.65, 4: 0.80, 5: 0.90, 6: 1.00}
FASTMOVE_DEFAULT_MAX_SIMULATIONS = 400


def _fastmove_budget(board: chess.Board, depth: int) -> tuple[float, str, bool]:
    non_pawn_pieces = sum(
        len(board.pieces(piece, color))
        for color in chess.COLORS
        for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    if non_pawn_pieces <= 8 or board.fullmove_number >= 35:
        phase, budget = 'endgame', 12.0
    elif board.fullmove_number <= 10:
        phase, budget = 'opening', 5.0
    else:
        phase, budget = 'middlegame', 7.0

    legal_moves = list(board.legal_moves)
    difficult = (
        board.is_check()
        or len(legal_moves) <= 8
        or sum(board.is_capture(move) or move.promotion is not None for move in legal_moves) >= 3
    )
    if difficult:
        budget = min(12.0, budget + 2.0)
    factor = FASTMOVE_LEVEL_FACTOR.get(depth, 1.0)
    return max(2.0, round(budget * factor, 1)), phase, difficult


def _board_from_request(req: FastMoveRequest) -> tuple[chess.Board, bool]:
    """The position to search, with its game history when the request carries one that
    reproduces ``fen`` (otherwise the FEN alone)."""
    board = _validate_fen(req.fen)
    if not req.moves:
        return board, False
    try:
        replay = chess.Board(req.start_fen) if req.start_fen else chess.Board()
        for uci in req.moves:
            move = chess.Move.from_uci(uci)
            if move not in replay.legal_moves:
                raise ValueError(f"illegal history move {uci}")
            replay.push(move)
    except ValueError as exc:
        logger.warning(f"/fastmove history ignored: {exc}")
        return board, False
    if replay.fen() != board.fen():
        logger.warning(f"/fastmove history ends at {replay.fen()}, not at the requested FEN; using the FEN only")
        return board, False
    return replay, True


def _root_candidates(result: dict, limit: int) -> list[dict]:
    rows = []
    for item in result.get('root_diagnostics', [])[: max(1, int(limit))]:
        rows.append({
            'uci': item['uci'],
            'san': item['san'],
            'visits': item['visits'],
            'value': round(-float(item['q']), 4),
            'prior': item['prior'],
        })
    return rows


def _policy_move(model, board: chess.Board, topk: int) -> tuple[chess.Move, float, list[dict]]:
    """Instant move without search: fast policy ranking, proven mates first, then the screen."""
    with torch.no_grad():
        logits, value = model.predict(board, device=_get_device())
    raw_policy_top = _legal_moves_with_probs(board, logits, topk)
    _move, _san, candidates = _fast_policy_move(board, logits, topk, raw_policy_top)
    proven = find_mate_in_one(board) or find_forcing_mate_in_two(board)
    if proven is not None:
        return proven, 1.0, candidates
    ranked = [chess.Move.from_uci(item['uci']) for item in candidates]
    ranked += [move for move in board.legal_moves if move not in ranked]
    chosen, _rejected = select_safe_move(board, ranked, root_value=float(value))
    return chosen or ranked[0], float(value), candidates


@app.post('/fastmove')
def fastmove(req: FastMoveRequest):
    """The web UI's engine move.

    With ``adaptive`` (the UI default) this is one time-bounded search: the depth
    slider sets the thinking time, ``max_simulations`` caps root visits, the tree
    carries over between moves when the request includes the game history, and
    the search stops early once its move cannot change. Only proven tactics
    (short mates, dropped material) can override the searched move. Without
    ``adaptive`` it is an instant, screened policy move.
    """
    total_start = time.perf_counter()
    model = _get_model()
    validate_start = time.perf_counter()
    board, with_history = _board_from_request(req)
    validate_ms = _elapsed_ms(validate_start)
    if board.is_game_over(claim_draw=False) or board.is_repetition(3):
        raise HTTPException(400, 'Game over')

    depth = int(req.depth or 6)
    topk = int(req.topk or 8)
    game_id = req.game_id or '-'
    if not req.adaptive:
        search_start = time.perf_counter()
        move, value, candidates = _policy_move(model, board, topk)
        total_ms = _elapsed_ms(total_start)
        logger.info(
            "/fastmove decision | game=%s ply=%s fen=%s move=%s mode=fast_policy "
            "value=%+.3f history=%s total_ms=%s",
            game_id, board.ply(), board.fen(), move.uci(), value, with_history, total_ms,
        )
        return {
            'move': move.uci(),
            'san': board.san(move),
            'source': 'fast_policy',
            'value': value,
            'candidates': candidates[:topk],
            'adaptive': {'depth': depth, 'simulations': 0, 'history': with_history},
            'timing_ms': {'validate': validate_ms, 'search': _elapsed_ms(search_start), 'total': total_ms},
        }

    stage_budget, phase, difficult = _fastmove_budget(board, depth)
    budget = float(req.time_budget_sec if req.time_budget_sec is not None else stage_budget)
    cap = int(req.max_simulations) if req.max_simulations else FASTMOVE_DEFAULT_MAX_SIMULATIONS
    search_start = time.perf_counter()
    result = _run_mcts(model, board, _get_device(), cap, time_limit_sec=budget, cumulative=True)
    search_ms = _elapsed_ms(search_start)
    move = result['best_move']
    proven = int(result.get('completed_simulations') or 0) == 0 and float(result.get('root_value', 0.0)) == 1.0
    root_visits = int(sum(result.get('visit_counts', {}).values()))
    total_ms = _elapsed_ms(total_start)
    mode = 'mate_proof' if proven else ('policy_fallback' if root_visits == 0 else 'searched')
    presearch_ms = float(result.get('presearch_ms') or 0.0)
    reason = ('deadline_before_rollout' if presearch_ms >= budget * 1000 else 'no_completed_rollout') if mode == 'policy_fallback' else '-'
    log = logger.warning if mode == 'policy_fallback' else logger.info
    log(
        "/fastmove decision | game=%s ply=%s fen=%s phase=%s difficult=%s move=%s mode=%s reason=%s "
        "value=%+.3f root_visits=%s new=%s retained=%s requested=%s history=%s "
        "budget_ms=%.0f root_eval_ms=%.2f presearch_ms=%.2f search_ms=%s total_ms=%s",
        game_id, board.ply(), board.fen(), phase, difficult, move.uci(), mode, reason,
        float(result.get('root_value', 0.0)), root_visits,
        result.get('completed_simulations'), result.get('retained_visits'), cap, with_history,
        budget * 1000, float(result.get('root_eval_ms') or 0.0), presearch_ms, search_ms, total_ms,
    )
    return {
        'move': move.uci(),
        'san': board.san(move),
        'source': 'mate_proof' if proven else 'mcts',
        'value': float(result.get('root_value', 0.0)),
        'candidates': _root_candidates(result, topk),
        'adaptive': {
            'depth': depth,
            'time_budget_sec': budget,
            'max_simulations': cap,
            'simulations': int(result.get('completed_simulations') or 0),
            'retained_visits': int(result.get('retained_visits') or 0),
            'root_visits': root_visits,
            'history': with_history,
        },
        'timing_ms': {'validate': validate_ms, 'search': search_ms, 'total': total_ms},
    }


@app.post('/bestmove')
def bestmove(req: BestMoveRequest):
    total_start = time.perf_counter()

    validate_start = time.perf_counter()
    board = _validate_fen(req.fen)
    validate_ms = _elapsed_ms(validate_start)

    if board.is_game_over():
        logger.warning("game over")
        raise HTTPException(400, 'Game over')

    sims = req.simulations or int(get_current_config().system.default_bestmove_simulations)

    move, san = _best_move_with_mcts(_get_model(), board, _get_device(), sims)
    total_ms = _elapsed_ms(total_start)
    logger.info(
        f"/bestmove TIMING | move={move} | validate_ms={validate_ms} | "
        f"total_ms={total_ms} | sims={sims}"
    )

    return {
        'move': move,
        'san': san,
        'simulations': sims,
        'timing_ms': {
            'validate': validate_ms,
            'total': total_ms,
        },
    }


@app.websocket('/ws/{room_id}')
async def websocket_endpoint(websocket: WebSocket, room_id: str):
    initial_fen = await manager.connect(room_id, websocket)

    try:
        await websocket.send_json({'type': 'init', 'room_id': room_id, 'fen': initial_fen})
        while True:
            try:
                data = await websocket.receive_json()
                if not isinstance(data, dict):
                    raise ValueError('Expected a JSON object')
                if data.get('type') == 'move':
                    move = chess.Move.from_uci(str(data.get('move', '')))
                    result = await manager.play(room_id, move)
                    if result['type'] == 'move':
                        await manager.broadcast(room_id, result)
                        continue
                elif data.get('type') == 'analyze':
                    board = _validate_fen(str(data.get('fen', '')))
                    logits, value = await asyncio.to_thread(_get_model().predict, board, device=_get_device())
                    result = {
                        'type': 'analyze',
                        'room_id': room_id,
                        'value': float(value),
                        'moves': _legal_moves_with_probs(board, logits, topk=5),
                    }
                else:
                    raise ValueError('Unsupported message type')
            except json.JSONDecodeError:
                result = {'type': 'error', 'room_id': room_id, 'error': 'Invalid JSON'}
            except (ValueError, HTTPException) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                result = {'type': 'error', 'room_id': room_id, 'error': detail}
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    finally:
        await manager.disconnect(room_id, websocket)
