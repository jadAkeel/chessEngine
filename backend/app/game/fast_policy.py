"""Policy ranking shared by the API and Lichess bot, plus search budget experiments."""
from __future__ import annotations

import chess
import torch

from app.game.move_encoding import move_to_index
from app.game.principles import principle_penalty_components
from app.game.tactics import find_mate_in_one, has_forcing_mate_in_two
from app.infra.config import get_current_config

MIN_ADAPTIVE_SIMULATIONS: int = 30
MID_PROBE_RUNG: int = 64
HIGH_PROBE_RUNG: int = 96
MIN_BAD_EXCHANGE_LOSS: int = 150
LIGHT_MIN_CONFIDENCE_SIMS: int = 30
COMPLEX_TOPK_BOOST_THRESHOLD: int = 6
COMPLEX_TOPK_MAX: int = 36


def _legal_moves_with_probs(board, logits, topk):
    probs = torch.softmax(torch.as_tensor(logits), dim=0)
    moves = [
        {'uci': move.uci(), 'san': board.san(move), 'prob': float(probs[move_to_index(move, board)])}
        for move in board.legal_moves
    ]
    moves.sort(key=lambda item: item['prob'], reverse=True)
    return moves[:topk]


def _piece_value(piece_type: chess.PieceType | None) -> int:
    values = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0,
    }
    return values.get(piece_type, 0)


def _is_opening_minor_development(board: chess.Board, move: chess.Move) -> bool:
    piece = board.piece_at(move.from_square)
    if piece is None or piece.piece_type not in {chess.KNIGHT, chess.BISHOP}:
        return False
    home_rank = 0 if piece.color == chess.WHITE else 7
    return chess.square_rank(move.from_square) == home_rank and chess.square_rank(move.to_square) != home_rank


def _fast_principle_penalty(board: chess.Board, move: chess.Move, candidate: chess.Board) -> float:
    if board.is_capture(move) or move.promotion or candidate.is_check():
        return 0.0
    return float(principle_penalty_components(
        board,
        candidate,
        move,
        get_current_config().principle_penalties,
    ).total)


def _score_fast_candidate(board: chess.Board, move: chess.Move, policy_prob: float) -> float:
    score = float(policy_prob) * 1000.0
    moving_piece = board.piece_at(move.from_square)
    material_gain = _material_gain_for_move(board, move)
    score += material_gain

    candidate = board.copy(stack=False)
    candidate.push(move)
    score -= _fast_principle_penalty(board, move, candidate) * 1400.0
    if _is_opening_minor_development(board, move):
        score += 45.0

    if candidate.is_checkmate():
        return score + 100000.0
    if find_mate_in_one(candidate) is not None:
        score -= 50000.0
    if _side_can_create_promotion_threat(candidate):
        score -= 1200.0
    if _side_can_capture_queen(candidate):
        score -= 3600.0
    hanging_value = _max_valuable_capture_value(candidate, min_value=_piece_value(chess.KNIGHT))
    net_hanging_value = max(0, hanging_value - material_gain)
    if net_hanging_value >= _piece_value(chess.ROOK):
        score -= net_hanging_value * 2.0
    elif net_hanging_value >= _piece_value(chess.KNIGHT):
        score -= net_hanging_value * 1.25
    if candidate.is_check():
        score += 60.0

    mover = not candidate.turn
    destination = move.to_square
    is_attacked = candidate.is_attacked_by(candidate.turn, destination)
    is_defended = candidate.is_attacked_by(mover, destination)
    if is_attacked and moving_piece is not None:
        moved_value = _piece_value(move.promotion or moving_piece.piece_type)
        score -= moved_value * (0.15 if is_defended else 0.45)

    file_index = chess.square_file(destination)
    rank_index = chess.square_rank(destination)
    if file_index in (3, 4) and rank_index in (3, 4):
        score += 15.0

    return score


def _captured_value_for_move(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return _piece_value(chess.PAWN)

    captured_piece = board.piece_at(move.to_square)
    if captured_piece is None:
        return 0
    return _piece_value(captured_piece.piece_type)


def _material_gain_for_move(board: chess.Board, move: chess.Move) -> int:
    material_gain = _captured_value_for_move(board, move)
    if move.promotion:
        material_gain += _piece_value(move.promotion)
    return material_gain


def _is_decisive_fast_choice(board: chess.Board, candidates: list[dict], reasons: list[str]) -> bool:
    # Score hanging pieces by net material so winning exchanges remain eligible.
    reason_set = set(reasons)
    if {
        'king_in_check',
        'king_exposed',
        'best_fast_move_allows_mate',
        'best_fast_move_allows_mate_two',
        'best_fast_move_allows_promotion_threat',
        'best_fast_move_allows_queen_capture',
    }.intersection(reason_set):
        return False
    if len(candidates) < 2:
        return False

    move = chess.Move.from_uci(candidates[0]['uci'])
    if move not in board.legal_moves or _move_allows_mate_in_one(board, move.uci()):
        return False

    material_gain = _captured_value_for_move(board, move)
    if move.promotion:
        material_gain += _piece_value(move.promotion)
    if material_gain < _piece_value(chess.BISHOP):
        return False

    moving_piece = board.piece_at(move.from_square)
    moved_value = _piece_value(move.promotion or (moving_piece.piece_type if moving_piece else None))
    candidate = board.copy(stack=False)
    candidate.push(move)

    destination_attacked = candidate.is_attacked_by(candidate.turn, move.to_square)
    destination_defended = candidate.is_attacked_by(not candidate.turn, move.to_square)
    clearly_profitable = (
        not destination_attacked
        or material_gain >= moved_value
        or (destination_defended and material_gain >= moved_value + 200)
    )
    if not clearly_profitable:
        return False

    top_gap = float(candidates[0]['score']) - float(candidates[1]['score'])
    if material_gain >= _piece_value(chess.QUEEN):
        return top_gap >= 35.0
    if material_gain >= _piece_value(chess.ROOK):
        return top_gap >= 80.0
    return top_gap >= 140.0


def _move_allows_mate_in_one(board: chess.Board, move_uci: str) -> bool:
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return True

    candidate = board.copy(stack=False)
    candidate.push(move)
    return find_mate_in_one(candidate) is not None


def _move_allows_forced_mate_in_two(board: chess.Board, move_uci: str) -> bool:
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return True

    candidate = board.copy(stack=False)
    candidate.push(move)
    return has_forcing_mate_in_two(candidate)


def _promotion_distance(color: chess.Color, square: chess.Square) -> int:
    rank = chess.square_rank(square)
    return 7 - rank if color == chess.WHITE else rank


def _is_passed_pawn(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    direction = 1 if color == chess.WHITE else -1
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)

    for adjacent_file in range(max(0, file_index - 1), min(7, file_index + 1) + 1):
        check_rank = rank_index + direction
        while 0 <= check_rank <= 7:
            piece = board.piece_at(chess.square(adjacent_file, check_rank))
            if piece is not None and piece.color != color and piece.piece_type == chess.PAWN:
                return False
            check_rank += direction
    return True


def _is_dangerous_passed_pawn(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    piece = board.piece_at(square)
    if piece is None or piece.color != color or piece.piece_type != chess.PAWN:
        return False
    return _promotion_distance(color, square) <= 2 and _is_passed_pawn(board, square, color)


def _side_can_create_promotion_threat(board: chess.Board) -> bool:
    color = board.turn
    for move in board.legal_moves:
        moving_piece = board.piece_at(move.from_square)
        if moving_piece is None or moving_piece.color != color or moving_piece.piece_type != chess.PAWN:
            continue
        if move.promotion:
            return True

        candidate = _board_after_move(board, move)
        if _is_dangerous_passed_pawn(candidate, move.to_square, color):
            return True
    return False


def _move_allows_promotion_threat(board: chess.Board, move_uci: str) -> bool:
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return True

    candidate = _board_after_move(board, move)
    return _side_can_create_promotion_threat(candidate)


def _captured_piece_for_move(board: chess.Board, move: chess.Move) -> chess.Piece | None:
    if board.is_en_passant(move):
        offset = -8 if board.turn == chess.WHITE else 8
        return board.piece_at(move.to_square + offset)
    return board.piece_at(move.to_square)


def _max_valuable_capture_value(board: chess.Board, min_value: int = 0) -> int:
    defender = not board.turn
    max_value = 0

    for move in board.legal_moves:
        if not board.is_capture(move):
            continue

        captured_piece = _captured_piece_for_move(board, move)
        if captured_piece is None or captured_piece.color != defender or captured_piece.piece_type == chess.KING:
            continue

        captured_value = _piece_value(captured_piece.piece_type)
        if captured_value < min_value:
            continue

        attacker_piece = board.piece_at(move.from_square)
        attacker_value = _piece_value(attacker_piece.piece_type if attacker_piece else None)
        target_defended = board.is_attacked_by(defender, move.to_square)
        bad_exchange = not target_defended or captured_value >= attacker_value + 100
        if bad_exchange:
            max_value = max(max_value, captured_value)

    return max_value


def _move_allows_valuable_piece_capture(board: chess.Board, move_uci: str, min_value: int | None = None) -> bool:
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return True

    candidate = _board_after_move(board, move)
    threshold = _piece_value(chess.KNIGHT) if min_value is None else int(min_value)
    hanging_value = _max_valuable_capture_value(candidate, min_value=threshold)
    net_hanging_value = max(0, hanging_value - _material_gain_for_move(board, move))
    return net_hanging_value >= min(threshold, MIN_BAD_EXCHANGE_LOSS)


def _side_can_capture_queen(board: chess.Board) -> bool:
    return _max_valuable_capture_value(board, min_value=_piece_value(chess.QUEEN)) >= _piece_value(chess.QUEEN)


def _move_allows_queen_capture(board: chess.Board, move_uci: str) -> bool:
    return _move_allows_valuable_piece_capture(board, move_uci, min_value=_piece_value(chess.QUEEN))


def _king_exposure_score(board: chess.Board, color: chess.Color) -> int:
    king_square = board.king(color)
    if king_square is None:
        return 0

    enemy = not color
    score = len(board.attackers(enemy, king_square)) * 2
    safe_squares = 0
    ring_attackers: set[chess.Square] = set()

    for square in chess.SquareSet(chess.BB_KING_ATTACKS[king_square]):
        piece = board.piece_at(square)
        if piece is not None and piece.color == color:
            continue
        attackers = board.attackers(enemy, square)
        ring_attackers.update(attackers)
        if not attackers:
            safe_squares += 1

    if len(ring_attackers) >= 2:
        score += 1

    enemy_queens = board.pieces(chess.QUEEN, enemy)
    queen_near_king = any(chess.square_distance(king_square, queen_square) <= 3 for queen_square in enemy_queens)
    if queen_near_king:
        score += 2
        if safe_squares <= 4:
            score += 1

    return score + max(0, 2 - safe_squares)


def _is_king_exposed(board: chess.Board, color: chess.Color) -> bool:
    return _king_exposure_score(board, color) >= 3


def _move_safety_flags(board: chess.Board, move_uci: str) -> dict[str, bool]:
    return {
        'mate_one': _move_allows_mate_in_one(board, move_uci),
        'mate_two': _move_allows_forced_mate_in_two(board, move_uci),
        'promotion_threat': _move_allows_promotion_threat(board, move_uci),
        'queen_capture': _move_allows_queen_capture(board, move_uci),
        'valuable_piece_capture': _move_allows_valuable_piece_capture(board, move_uci),
    }


def _has_safety_risk(flags: dict[str, bool]) -> bool:
    return any(flags.values())


def _has_critical_safety_risk(flags: dict[str, bool]) -> bool:
    return any(flags.get(key, False) for key in ('mate_one', 'mate_two', 'queen_capture'))


def _safe_candidate_fallback(board: chess.Board, candidates: list[dict]) -> tuple[str, str, dict[str, bool]] | None:
    seen: set[str] = set()
    promotion_fallback: tuple[str, str, dict[str, bool]] | None = None
    material_fallback: tuple[str, str, dict[str, bool]] | None = None

    for candidate in candidates:
        move_uci = candidate.get('uci')
        if not move_uci or move_uci in seen:
            continue
        seen.add(move_uci)
        move = chess.Move.from_uci(move_uci)
        if move not in board.legal_moves:
            continue
        flags = _move_safety_flags(board, move_uci)
        if not _has_safety_risk(flags):
            return move_uci, board.san(move), flags
        if _has_critical_safety_risk(flags):
            continue
        fallback = (move_uci, board.san(move), flags)
        if flags.get('promotion_threat') and not flags.get('valuable_piece_capture'):
            if promotion_fallback is None:
                promotion_fallback = fallback
        elif material_fallback is None:
            material_fallback = fallback

    preferred_fallback = promotion_fallback or material_fallback
    if preferred_fallback is not None:
        return preferred_fallback

    remaining = [move for move in board.legal_moves if move.uci() not in seen]
    remaining.sort(key=lambda move: _score_fast_candidate(board, move, 0.0), reverse=True)
    promotion_fallback = None
    material_fallback = None
    for move in remaining:
        move_uci = move.uci()
        flags = _move_safety_flags(board, move_uci)
        if not _has_safety_risk(flags):
            return move_uci, board.san(move), flags
        if _has_critical_safety_risk(flags):
            continue
        fallback = (move_uci, board.san(move), flags)
        if flags.get('promotion_threat') and not flags.get('valuable_piece_capture'):
            if promotion_fallback is None:
                promotion_fallback = fallback
        elif material_fallback is None:
            material_fallback = fallback
    return promotion_fallback or material_fallback


def _board_after_move(board: chess.Board, move: chess.Move) -> chess.Board:
    candidate = board.copy(stack=False)
    candidate.push(move)
    return candidate


def _is_forcing_move(board: chess.Board, move: chess.Move) -> bool:
    if board.is_capture(move) or move.promotion:
        return True

    candidate = board.copy(stack=False)
    candidate.push(move)
    return candidate.is_check()


def _fastmove_complexity(board: chess.Board, candidates: list[dict]) -> tuple[int, list[str]]:
    legal_moves = list(board.legal_moves)
    complexity = 0
    reasons: list[str] = []

    if board.is_check():
        complexity += 3
        reasons.append('king_in_check')
    elif _is_king_exposed(board, board.turn):
        complexity += 1
        reasons.append('king_exposed')

    if len(legal_moves) <= 8:
        complexity += 2
        reasons.append('few_legal_moves')
    elif len(legal_moves) <= 14:
        complexity += 1
        reasons.append('limited_legal_moves')

    forcing_count = sum(1 for move in legal_moves if _is_forcing_move(board, move))
    if forcing_count >= 5:
        complexity += 2
        reasons.append('many_forcing_moves')
    elif forcing_count >= 2:
        complexity += 1
        reasons.append('forcing_moves_available')

    if len(candidates) >= 2:
        top_gap = float(candidates[0]['score']) - float(candidates[1]['score'])
        if top_gap <= 35.0:
            complexity += 3
            reasons.append('top_moves_very_close')
        elif top_gap <= 80.0:
            complexity += 2
            reasons.append('top_moves_close')
        elif top_gap <= 160.0:
            complexity += 1
            reasons.append('top_moves_competitive')

    if candidates:
        best_move = chess.Move.from_uci(candidates[0]['uci'])
        candidate = board.copy(stack=False)
        candidate.push(best_move)
        if find_mate_in_one(candidate) is not None:
            complexity += 4
            reasons.append('best_fast_move_allows_mate')
        elif has_forcing_mate_in_two(candidate):
            complexity += 4
            reasons.append('best_fast_move_allows_mate_two')
        elif _side_can_create_promotion_threat(candidate):
            complexity += 3
            reasons.append('best_fast_move_allows_promotion_threat')

        if _side_can_capture_queen(candidate):
            complexity += 4
            reasons.append('best_fast_move_allows_queen_capture')
        else:
            hanging_value = _max_valuable_capture_value(candidate, min_value=_piece_value(chess.KNIGHT))
            if hanging_value >= _piece_value(chess.ROOK):
                complexity += 3
                reasons.append('best_fast_move_allows_rook_capture')
            elif hanging_value >= _piece_value(chess.KNIGHT):
                complexity += 2
                reasons.append('best_fast_move_allows_minor_capture')

    high_value_capture = False
    for move in legal_moves:
        captured_piece = board.piece_at(move.to_square)
        if captured_piece is not None and _piece_value(captured_piece.piece_type) >= _piece_value(chess.ROOK):
            high_value_capture = True
            break
    if high_value_capture:
        complexity += 1
        reasons.append('high_value_capture')

    return complexity, reasons


def _is_light_adaptive_search(complexity: int, reasons: list[str], depth: int | None) -> bool:
    reason_set = set(reasons)
    if int(depth or 6) > 7:
        return False
    if complexity > 4:
        return False
    if reason_set.intersection({
        'king_in_check',
        'king_exposed',
        'best_fast_move_allows_mate',
        'best_fast_move_allows_mate_two',
        'best_fast_move_allows_promotion_threat',
        'best_fast_move_allows_queen_capture',
        'best_fast_move_allows_rook_capture',
        'few_legal_moves',
    }):
        return False
    triggers = reason_set.intersection({
        'forcing_moves_available',
        'many_forcing_moves',
        'top_moves_competitive',
        'top_moves_close',
        'top_moves_very_close',
        'high_value_capture',
        'best_fast_move_allows_minor_capture',
    })
    if not triggers:
        return False
    if triggers == {'top_moves_competitive'} and complexity <= 2:
        return False
    return True


def _adaptive_simulations(
    depth: int | None,
    complexity: int,
    max_simulations: int | None = None,
    light: bool = False,
) -> int:
    depth = max(1, min(10, int(depth or 6)))

    if light:
        base = MIN_ADAPTIVE_SIMULATIONS
    elif complexity >= 8:
        base = 96
    elif complexity >= 6:
        base = 76
    elif complexity >= 4:
        base = 64
    elif complexity >= 3:
        base = 30
    else:
        base = MIN_ADAPTIVE_SIMULATIONS

    depth_factor = {
        1: 0.25,
        2: 0.35,
        3: 0.50,
        4: 0.65,
        5: 0.80,
        6: 1.00,
        7: 1.15,
        8: 1.30,
        9: 1.45,
        10: 1.60,
    }[depth]
    simulations = int(round(base * depth_factor))

    cap = 120 if max_simulations is None else max(MIN_ADAPTIVE_SIMULATIONS, min(180, int(max_simulations)))
    if light:
        cap = min(cap, 48)
    return min(cap, max(MIN_ADAPTIVE_SIMULATIONS, simulations))


def _adaptive_simulation_steps(
    depth: int | None,
    complexity: int,
    max_simulations: int | None = None,
    light: bool = False,
) -> list[int]:
    target = _adaptive_simulations(depth, complexity, max_simulations, light=light)
    if target <= 0:
        return []

    # Progressive rung ladder: build up from minimum through mid/high rungs.
    # 76 is deliberately omitted from the static rungs so that when 76 is the
    # final target it gets appended naturally by the logic below, but when the
    # target is higher (e.g. 96) there is no extra 76 intermediate step.
    RUNGS = [MIN_ADAPTIVE_SIMULATIONS, MID_PROBE_RUNG, HIGH_PROBE_RUNG]
    steps = [r for r in RUNGS if r < target]
    if not steps or steps[-1] != target:
        steps.append(target)
    return steps


def _has_later_simulation_step(current_simulations: int, simulation_steps: list[int]) -> bool:
    current = int(current_simulations)
    return any(int(step) > current for step in simulation_steps)


def _mcts_confident_enough(
    *,
    fast_move: str,
    mcts_move: str,
    root_debug: list[dict],
    safety_flags: dict[str, bool],
    light: bool,
    current_simulations: int,
) -> bool:
    if _has_safety_risk(safety_flags):
        return False
    if light and mcts_move == fast_move and current_simulations >= LIGHT_MIN_CONFIDENCE_SIMS:
        return True
    if not light and current_simulations < 32:
        return False
    if not root_debug:
        return mcts_move == fast_move and current_simulations >= 48

    by_visits = sorted(root_debug, key=lambda item: int(item.get('visits', 0)), reverse=True)
    top = by_visits[0]
    if top.get('uci') != mcts_move:
        return False

    top_visits = int(top.get('visits', 0))
    second_visits = int(by_visits[1].get('visits', 0)) if len(by_visits) > 1 else 0
    total_visits = max(1, sum(int(item.get('visits', 0)) for item in by_visits))
    visit_share = top_visits / total_visits
    visit_gap = top_visits - second_visits

    if current_simulations >= 48 and mcts_move == fast_move and visit_gap >= 2:
        return True
    if current_simulations >= 48 and visit_share >= 0.55 and visit_gap >= 3:
        return True
    if current_simulations >= 76 and visit_share >= 0.45 and visit_gap >= 4:
        return True
    return False


def _should_use_adaptive_search(complexity: int, reasons: list[str], depth: int | None) -> bool:
    reason_set = set(reasons)

    if (
        'king_in_check' in reason_set
        or 'king_exposed' in reason_set
        or 'best_fast_move_allows_mate' in reason_set
        or 'best_fast_move_allows_mate_two' in reason_set
        or 'best_fast_move_allows_promotion_threat' in reason_set
        or 'best_fast_move_allows_queen_capture' in reason_set
        or 'best_fast_move_allows_rook_capture' in reason_set
    ):
        return True
    if complexity >= 6:
        return True
    if 'few_legal_moves' in reason_set and reason_set.intersection({
        'forcing_moves_available',
        'many_forcing_moves',
        'top_moves_close',
        'top_moves_very_close',
        'high_value_capture',
    }):
        return True
    if 'top_moves_very_close' in reason_set and reason_set.intersection({
        'many_forcing_moves',
        'high_value_capture',
    }):
        return True
    if complexity >= 4 and 'many_forcing_moves' in reason_set and reason_set.intersection({
        'top_moves_close',
        'top_moves_very_close',
        'high_value_capture',
    }):
        return True
    if complexity >= 4 and 'high_value_capture' in reason_set and reason_set.intersection({
        'many_forcing_moves',
        'top_moves_competitive',
        'top_moves_close',
        'top_moves_very_close',
    }):
        return True
    if complexity >= 4 and 'top_moves_very_close' in reason_set and 'forcing_moves_available' in reason_set:
        return True
    if int(depth or 6) >= 8 and complexity >= 4:
        return True
    return False


def _fast_policy_move(
    board: chess.Board,
    logits,
    topk: int,
    legal_policy_moves: list[dict] | None = None,
) -> tuple[str, str, list[dict]]:
    scored: list[dict] = []

    policy_moves = legal_policy_moves if legal_policy_moves is not None else _legal_moves_with_probs(board, logits, topk)
    for item in policy_moves:
        move = chess.Move.from_uci(item['uci'])
        if move not in board.legal_moves:
            continue
        scored.append({
            **item,
            'score': _score_fast_candidate(board, move, item['prob']),
        })

    if not scored:
        legal_move = next(iter(board.legal_moves), None)
        if legal_move is None:
            raise ValueError('No legal moves')
        return legal_move.uci(), board.san(legal_move), []

    scored.sort(key=lambda item: item['score'], reverse=True)
    best = chess.Move.from_uci(scored[0]['uci'])
    return best.uci(), board.san(best), scored
