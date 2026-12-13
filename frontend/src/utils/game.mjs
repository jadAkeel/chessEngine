const PIECE_POINTS = { p: 1, n: 3, b: 3, r: 5, q: 9 };

function materialGain(move) {
  return (PIECE_POINTS[move.captured] || 0) + (move.promotion ? PIECE_POINTS[move.promotion] - 1 : 0);
}

// A promoted piece changes the balance but does not count as a captured pawn.
export function materialInfo(game) {
  const takenBy = { w: [], b: [] };
  let balance = 0;
  for (const move of game.history({ verbose: true })) {
    if (move.captured) takenBy[move.color].push(move.captured);
    balance += (move.color === "w" ? 1 : -1) * materialGain(move);
  }
  return { takenBy, balance };
}

function isEnPassantMove(move) {
  return typeof move?.flags === "string" && move.flags.includes("e");
}

export function enPassantCapturedSquare(move) {
  if (!isEnPassantMove(move)) return null;
  return `${move.to[0]}${move.from[1]}`;
}

export function formatHistoryMove(move) {
  if (!isEnPassantMove(move)) return move.san;
  return move.san.includes("e.p.") ? move.san : `${move.san} e.p.`;
}

export function findKingSquare(game, color) {
  return game.board().flat().find((piece) => piece?.type === "k" && piece.color === color)?.square ?? null;
}

function getDrawReason(game) {
  if (game.isStalemate?.()) return "Stalemate: the side to move has no legal move and is not in check.";
  if (game.isInsufficientMaterial?.()) return "Insufficient material: neither side can force checkmate.";
  if (game.isThreefoldRepetition?.()) return "Threefold repetition: the same position occurred three times.";
  if (game.isDrawByFiftyMoves?.()) return "Fifty-move rule: 50 moves without a pawn move or capture.";
  return "The game ended in a draw.";
}

export function getGameEndInfo(game, playerColor, isMultiplayer) {
  if (!game.isGameOver()) return null;

  if (game.isCheckmate()) {
    const winnerColor = game.turn() === "w" ? "b" : "w";
    const winnerName = winnerColor === "w" ? "White" : "Black";
    const playerWon = winnerColor === playerColor;
    return {
      tone: playerWon ? "win" : "loss",
      title: isMultiplayer ? `${winnerName} wins` : playerWon ? "You won" : "You lost",
      reason: `Checkmate. ${winnerName} trapped the king.`,
      icon: playerWon ? "trophy" : "alert",
    };
  }

  return { tone: "draw", title: "Draw", reason: getDrawReason(game), icon: "draw" };
}

// Game history for the engine: with it the server sees repetitions and keeps its
// search tree from one move to the next (moves are UCI from the history's start).
export function historyPayload(game) {
  const history = game.history({ verbose: true });
  if (history.length === 0) return {};
  return { start_fen: history[0].before, moves: history.map((move) => move.lan) };
}

// A separate, opt-in opponent for cold starts or outages. It never calls the API.
export function practiceMove(game) {
  let best = null;
  let bestScore = -Infinity;
  for (const move of game.moves({ verbose: true })) {
    if (move.san.endsWith("#")) return move.lan;
    const center = ["d4", "d5", "e4", "e5"].includes(move.to) ? 0.25 : 0;
    const score = materialGain(move) + center + (move.san.endsWith("+") ? 0.5 : 0);
    if (score > bestScore) {
      best = move.lan;
      bestScore = score;
    }
  }
  return best;
}
