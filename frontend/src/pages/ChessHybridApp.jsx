import React, { useEffect, useMemo, useRef, useState } from "react";
import { Chess } from "chess.js";
import { Chessboard } from "react-chessboard";
import {
  ArrowUpDown,
  Check,
  Copy,
  Globe,
  Loader2,
  LogIn,
  RotateCcw,
  Share2,
  Undo2,
  Users,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { initSound, playMoveSoundFor, setSoundEnabled } from "@/utils/sound";

import { ActionButton, EndIcon, Panel, PlayerStrip, Segmented, PIECE_GLYPHS } from "@/components/GameControls";
import { enPassantCapturedSquare, findKingSquare, formatHistoryMove, getGameEndInfo, historyPayload, materialInfo, practiceMove } from "@/utils/game.mjs";

const DEFAULT_API_BASE_URL = import.meta.env.PROD
  ? "https://chessengine-2.onrender.com"
  : "http://localhost:8000";
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL).replace(/\/$/, "");
const ENGINE_NAME = "ChessNet";
const LEVELS = ["1", "2", "3", "4", "5", "6"];
const SOUND_KEY = "chessnet.sound";

function buildWebSocketUrl(roomId) {
  if (!roomId) return "";

  if (import.meta.env.VITE_WS_BASE_URL) {
    return `${String(import.meta.env.VITE_WS_BASE_URL).replace(/\/$/, "")}/ws/${roomId}`;
  }

  try {
    const api = new URL(API_BASE_URL);
    const wsProtocol = api.protocol === "https:" ? "wss:" : "ws:";
    return `${wsProtocol}//${api.host}/ws/${roomId}`;
  } catch {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${window.location.host}/ws/${roomId}`;
  }
}

function normalizeFen(fen) {
  return String(fen || "").trim().split(/\s+/).join(" ");
}

function readStoredSound() {
  try {
    return window.localStorage.getItem(SOUND_KEY) !== "off";
  } catch {
    return true;
  }
}

function roomLink(roomId) {
  return `${window.location.origin}${window.location.pathname}?room=${encodeURIComponent(roomId)}`;
}

function clearRoomFromUrl() {
  const url = new URL(window.location.href);
  if (!url.searchParams.has("room")) return;
  url.searchParams.delete("room");
  window.history.replaceState(null, "", url.toString());
}

function createGameId() {
  return globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

export default function ChessHybridApp() {
  const gameRef = useRef(new Chess());
  const boardAreaRef = useRef(null);
  const desktopMovesRef = useRef(null);
  const mobileMovesRef = useRef(null);
  const wsRef = useRef(null);
  const engineWarmupPromiseRef = useRef(null);
  const engineRequestRef = useRef(0);
  const moveController = useRef(null);
  const gameIdRef = useRef(null);
  const confirmTimerRef = useRef(null);

  const [fen, setFen] = useState(gameRef.current.fen());
  const [boardWidth, setBoardWidth] = useState(360);
  const [moveHistory, setMoveHistory] = useState([]);
  const [playerColor, setPlayerColor] = useState("w");
  const [nextColor, setNextColor] = useState("w");
  const [flipped, setFlipped] = useState(false);
  const [depth, setDepth] = useState("6");
  const [practice, setPractice] = useState(false);
  const [engineThinking, setEngineThinking] = useState(false);
  const [engineWarmupStatus, setEngineWarmupStatus] = useState("idle");
  const [warmupStartedAt, setWarmupStartedAt] = useState(0);
  const [now, setNow] = useState(Date.now());
  const [lastMoveSquares, setLastMoveSquares] = useState({});
  const [notice, setNotice] = useState(null);
  const [moveFrom, setMoveFrom] = useState("");
  const [optionSquares, setOptionSquares] = useState({});
  const [endDismissed, setEndDismissed] = useState(false);
  const [confirmNewGame, setConfirmNewGame] = useState(false);
  const [soundOn, setSoundOn] = useState(readStoredSound);

  const [isMultiplayer, setIsMultiplayer] = useState(false);
  const [roomId, setRoomId] = useState("");
  const [roomStatus, setRoomStatus] = useState("idle");
  const [joinOpen, setJoinOpen] = useState(false);
  const [joinCode, setJoinCode] = useState("");
  const [copied, setCopied] = useState(false);

  const [promotionMoveDetail, setPromotionMoveDetail] = useState(null);

  const game = gameRef.current;
  const playerTurn = game.turn() === playerColor;
  const gameOver = game.isGameOver();
  const opponentName = practice ? "Practice bot" : ENGINE_NAME;
  const engineWaking = !isMultiplayer && !practice && engineWarmupStatus === "waking";
  const warmupSeconds = warmupStartedAt ? Math.max(0, Math.round((now - warmupStartedAt) / 1000)) : 0;
  const canMove = !gameOver && playerTurn && (isMultiplayer ? roomStatus === "open" : !engineThinking);
  const playerHasMoved = moveHistory.length > (playerColor === "b" ? 1 : 0);

  const boardOrientation = (playerColor === "w") !== flipped ? "white" : "black";
  const bottomColor = boardOrientation === "white" ? "w" : "b";
  const topColor = bottomColor === "w" ? "b" : "w";

  const checkedKingSquare = useMemo(() => (game.isCheck() ? findKingSquare(game, game.turn()) : null), [fen, game]);
  const gameEndInfo = useMemo(() => getGameEndInfo(game, playerColor, isMultiplayer), [fen, playerColor, isMultiplayer, game]);
  const material = useMemo(() => materialInfo(game), [fen, game]);

  useEffect(() => {
    setSoundEnabled(soundOn);
    try {
      window.localStorage.setItem(SOUND_KEY, soundOn ? "on" : "off");
    } catch {
      // storage can be unavailable (private mode); the toggle still works for this visit
    }
  }, [soundOn]);

  useEffect(() => {
    initSound();
    const code = new URLSearchParams(window.location.search).get("room");
    if (code) joinRoom(code);
    else void warmupEngineServer();
    return () => {
      window.clearTimeout(confirmTimerRef.current);
      moveController.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (engineWarmupStatus !== "waking") return undefined;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [engineWarmupStatus]);

  // The board fills the column on phones; on laptops it is also capped by the window
  // height so the whole board and both player strips fit without scrolling.
  useEffect(() => {
    const area = boardAreaRef.current;
    if (!area) return undefined;

    const update = () => {
      const width = Math.floor(area.getBoundingClientRect().width);
      if (width <= 0) return;
      const desktop = window.matchMedia("(min-width: 1024px)").matches;
      const byHeight = window.innerHeight - (desktop ? 190 : 150);
      const cap = Math.min(720, desktop ? byHeight : Math.max(byHeight, 320));
      setBoardWidth(Math.min(width, Math.max(240, cap)));
    };
    const observer = new ResizeObserver(update);
    observer.observe(area);
    window.addEventListener("resize", update);
    update();
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", update);
    };
  }, []);

  useEffect(() => {
    const desktop = desktopMovesRef.current;
    if (desktop) desktop.scrollTop = desktop.scrollHeight;
    const mobile = mobileMovesRef.current;
    if (mobile) mobile.scrollLeft = mobile.scrollWidth;
  }, [moveHistory]);

  useEffect(() => {
    if (!isMultiplayer || !roomId) return undefined;

    setRoomStatus("connecting");
    const socket = new WebSocket(buildWebSocketUrl(roomId));
    wsRef.current = socket;

    socket.onopen = () => setRoomStatus("open");
    socket.onclose = () => setRoomStatus((status) => (status === "left" ? status : "closed"));
    socket.onerror = () => setRoomStatus("closed");
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.type === "move") {
        applyRoomMove(data.move, data.fen);
      } else if ((data.type === "init" || data.type === "error") && data.fen) {
        if (normalizeFen(data.fen) !== normalizeFen(game.fen())) loadAuthoritativeFen(data.fen, data.type);
        if (data.type === "error") setNotice({ tone: "error", text: data.error || "Move rejected by the room" });
      }
    };

    return () => {
      socket.onopen = socket.onerror = socket.onclose = socket.onmessage = null;
      socket.close();
      if (wsRef.current === socket) wsRef.current = null;
    };
  }, [isMultiplayer, roomId]);

  const customSquareStyles = useMemo(() => {
    const styles = { ...lastMoveSquares, ...optionSquares };
    if (moveFrom) {
      styles[moveFrom] = { ...styles[moveFrom], background: "rgba(255, 255, 0, 0.4)" };
    }
    if (checkedKingSquare) {
      styles[checkedKingSquare] = {
        ...styles[checkedKingSquare],
        background: "radial-gradient(circle, rgba(248, 113, 113, 0.95) 0%, rgba(220, 38, 38, 0.75) 45%, transparent 75%)",
      };
    }
    return styles;
  }, [checkedKingSquare, lastMoveSquares, moveFrom, optionSquares]);

  function syncGame() {
    setFen(game.fen());
    setMoveHistory(game.history({ verbose: true }).map(formatHistoryMove));
  }

  function clearSelection() {
    setMoveFrom("");
    setOptionSquares({});
  }

  function loadAuthoritativeFen(nextFen, context) {
    if (!nextFen) return false;
    try {
      game.load(nextFen);
      setLastMoveSquares({});
      syncGame();
      return true;
    } catch (err) {
      console.error("Failed to load authoritative FEN", { context, nextFen, err });
      return false;
    }
  }

  function highlightLastMove(move) {
    if (!move) {
      setLastMoveSquares({});
      return;
    }
    const styles = {
      [move.from]: { background: "rgba(250, 204, 21, 0.35)" },
      [move.to]: { background: "rgba(250, 204, 21, 0.35)" },
    };
    const capturedSquare = enPassantCapturedSquare(move);
    if (capturedSquare) {
      styles[capturedSquare] = {
        background: "rgba(239, 68, 68, 0.38)",
        boxShadow: "inset 0 0 0 3px rgba(248, 113, 113, 0.75)",
      };
      setNotice({ tone: "info", text: `${formatHistoryMove(move)}: captured en passant on ${capturedSquare}` });
    }
    setLastMoveSquares(styles);
  }

  function playLocalMove(details) {
    const move = game.move(details);
    clearSelection();
    setNotice(null);
    highlightLastMove(move);
    syncGame();
    playMoveSoundFor(move, game);

    if (isMultiplayer) {
      wsRef.current?.send(JSON.stringify({ type: "move", move: `${move.from}${move.to}${move.promotion || ""}` }));
    } else {
      void maybePlayEngine();
    }
    return move;
  }

  // Room broadcasts include our own moves; replaying the move (instead of loading the
  // FEN) keeps the move list, which a FEN load would wipe.
  function applyRoomMove(uci, roomFen) {
    if (normalizeFen(game.fen()) === normalizeFen(roomFen)) return;
    let move = null;
    try {
      move = uci ? game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] }) : null;
    } catch {
      move = null;
    }
    if (move && normalizeFen(game.fen()) === normalizeFen(roomFen)) {
      highlightLastMove(move);
      syncGame();
      playMoveSoundFor(move, game);
      return;
    }
    loadAuthoritativeFen(roomFen, "room-move");
  }

  function applyEngineMove(uci, authoritativeFen) {
    const moveDetails = { from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci.length === 5 ? uci[4] : "q" };

    let move;
    try {
      move = game.move(moveDetails);
    } catch (err) {
      if (loadAuthoritativeFen(authoritativeFen, "engine-move-error")) return;
      throw err;
    }

    if (!move) {
      loadAuthoritativeFen(authoritativeFen, "engine-move-null");
      return;
    }

    highlightLastMove(move);
    syncGame();
    playMoveSoundFor(move, game);

    if (authoritativeFen && normalizeFen(game.fen()) !== normalizeFen(authoritativeFen)) {
      console.warn("Frontend/backend FEN mismatch after engine move", { uci, localFen: game.fen(), authoritativeFen });
      loadAuthoritativeFen(authoritativeFen, "engine-move-mismatch");
    }
  }

  async function warmupEngineServer() {
    if (engineWarmupStatus === "ready") return true;
    if (engineWarmupPromiseRef.current) return engineWarmupPromiseRef.current;

    setEngineWarmupStatus("waking");
    setWarmupStartedAt(Date.now());
    setNow(Date.now());
    const warmupPromise = fetch(`${API_BASE_URL}/ready`, { cache: "no-store", signal: AbortSignal.timeout(120000) })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
        const data = await res.json();
        if (!data.model || !data.checkpoint_sha256) throw new Error(`${ENGINE_NAME} model is not loaded`);
        setEngineWarmupStatus("ready");
        return true;
      })
      .catch(() => {
        setEngineWarmupStatus("error");
        return false;
      })
      .finally(() => {
        engineWarmupPromiseRef.current = null;
      });

    engineWarmupPromiseRef.current = warmupPromise;
    return warmupPromise;
  }

  async function maybePlayEngine(activePlayerColor = playerColor, local = practice) {
    if (game.isGameOver()) return;
    if (game.turn() === activePlayerColor) return;

    const requestId = ++engineRequestRef.current;
    const requestFen = game.fen();
    setEngineThinking(true);
    setNotice((current) => current?.retry ? null : current);
    try {
      if (local) {
        await new Promise((resolve) => window.setTimeout(resolve, 250));
        if (requestId === engineRequestRef.current) applyEngineMove(practiceMove(game));
        return;
      }
      const serverReady = await warmupEngineServer();
      if (requestId !== engineRequestRef.current) return;
      if (!serverReady) throw new Error("ChessNet is unavailable. Retry or play locally.");

      const engineDepth = Number(depth);
      if (!gameIdRef.current) gameIdRef.current = createGameId();
      const controller = new AbortController();
      moveController.current = controller;
      const res = await fetch(`${API_BASE_URL}/fastmove`, {
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(35000)]),
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          fen: requestFen,
          game_id: gameIdRef.current,
          topk: Math.max(10, Math.min(16, engineDepth * 3)),
          depth: engineDepth,
          adaptive: true,
          ...historyPayload(game),
        }),
      });
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || `Engine request failed (${res.status})`);
      }
      const data = await res.json();
      if (requestId !== engineRequestRef.current) return;

      const uci = data.move;
      if (!uci) throw new Error("The engine returned no move");
      if (normalizeFen(game.fen()) !== normalizeFen(requestFen)) {
        console.warn("Ignoring stale engine response", { uci, requestFen, currentFen: game.fen() });
        return;
      }
      applyEngineMove(uci, data.fen_after);
    } catch {
      if (requestId !== engineRequestRef.current) return;
      if (!local) setEngineWarmupStatus("error");
      setNotice({ tone: "error", text: "Move request failed. Your position is saved on the board.", retry: true });
    } finally {
      if (requestId === engineRequestRef.current) {
        moveController.current = null;
        setEngineThinking(false);
      }
    }
  }

  function cancelEngineRequest() {
    engineRequestRef.current += 1;
    moveController.current?.abort();
    setEngineThinking(false);
  }

  function switchOpponent(local) {
    cancelEngineRequest();
    setPractice(local);
    setNotice(null);
    if (!local) void warmupEngineServer();
    if (!playerTurn) void maybePlayEngine(playerColor, local);
  }

  function getMoveOptions(square) {
    const moves = game.moves({ square, verbose: true });
    const options = {};
    moves.forEach((m) => {
      options[m.to] = {
        background: game.get(m.to)
          ? "radial-gradient(circle, transparent 58%, rgba(0,0,0,.28) 59%, rgba(0,0,0,.28) 78%, transparent 79%)"
          : "radial-gradient(circle, rgba(0,0,0,.28) 24%, transparent 25%)",
      };
    });
    setOptionSquares(options);
    return moves;
  }

  // Dropping or tapping the king on its own rook means castling.
  function castlingTarget(from, to) {
    const source = game.get(from);
    const target = game.get(to);
    if (source?.type !== "k" || target?.type !== "r" || source.color !== target.color) return to;
    return { e1h1: "g1", e1a1: "c1", e8h8: "g8", e8a8: "c8" }[`${from}${to}`] || to;
  }

  function tryMove(from, rawTo) {
    const to = castlingTarget(from, rawTo);
    const legal = game.moves({ square: from, verbose: true }).filter((m) => m.to === to);
    if (!legal.length) return false;
    if (legal.some((m) => m.promotion)) {
      clearSelection();
      setPromotionMoveDetail({ from, to });
      return "promotion";
    }
    playLocalMove({ from, to });
    return true;
  }

  function onDrop(sourceSquare, targetSquare) {
    if (!canMove) return false;
    // A promotion returns false so the pawn snaps back while the piece is chosen.
    return tryMove(sourceSquare, targetSquare) === true;
  }

  function onSquareClick(square) {
    if (!canMove) return;
    if (square === moveFrom) {
      clearSelection();
      return;
    }
    if (moveFrom && tryMove(moveFrom, square)) return;

    const piece = game.get(square);
    if (piece && piece.color === playerColor) {
      setMoveFrom(square);
      getMoveOptions(square);
    } else {
      clearSelection();
    }
  }

  function handlePromotionSelect(pieceType) {
    const detail = promotionMoveDetail;
    setPromotionMoveDetail(null);
    if (!detail) return;
    try {
      playLocalMove({ ...detail, promotion: pieceType });
    } catch {
      clearSelection();
    }
  }

  function resetBoardState() {
    cancelEngineRequest();
    gameIdRef.current = null;
    game.reset();
    syncGame();
    setLastMoveSquares({});
    setNotice(null);
    clearSelection();
    setPromotionMoveDetail(null);
    setEndDismissed(false);
    setConfirmNewGame(false);
  }

  function newGame(choice = nextColor) {
    const color = choice === "random" ? (Math.random() < 0.5 ? "w" : "b") : choice;
    resetBoardState();
    setPlayerColor(color);
    setFlipped(false);
    if (color === "b") void maybePlayEngine(color);
  }

  function requestNewGame() {
    if (isMultiplayer) return;
    if (!playerHasMoved || gameOver || confirmNewGame) {
      newGame();
      return;
    }
    setConfirmNewGame(true);
    window.clearTimeout(confirmTimerRef.current);
    confirmTimerRef.current = window.setTimeout(() => setConfirmNewGame(false), 3000);
  }

  function chooseColor(choice) {
    setNextColor(choice);
    if (!playerHasMoved && !isMultiplayer) newGame(choice);
  }

  function takeBack() {
    if (isMultiplayer || !playerHasMoved) return;
    cancelEngineRequest();
    do {
      game.undo();
    } while (game.turn() !== playerColor && game.history().length > 0);
    const history = game.history({ verbose: true });
    highlightLastMove(history[history.length - 1] || null);
    setNotice(null);
    clearSelection();
    setEndDismissed(false);
    syncGame();
  }

  function hostRoom() {
    const code = createGameId().slice(0, 8);
    resetBoardState();
    setPlayerColor("w");
    setFlipped(false);
    setRoomId(code);
    setIsMultiplayer(true);
    setJoinOpen(false);
  }

  function joinRoom(rawCode) {
    const code = String(rawCode || "").trim().toLowerCase();
    if (!/^[a-z0-9]{1,32}$/.test(code)) {
      setNotice({ tone: "error", text: "Use a room code containing only letters and numbers." });
      return;
    }
    resetBoardState();
    setPlayerColor("b");
    setFlipped(false);
    setRoomId(code);
    setIsMultiplayer(true);
    setJoinOpen(false);
    setJoinCode("");
  }

  function leaveRoom() {
    setRoomStatus("left");
    setIsMultiplayer(false);
    setRoomId("");
    clearRoomFromUrl();
    void warmupEngineServer();
    newGame();
  }

  async function shareRoom() {
    const link = roomLink(roomId);
    if (navigator.share) {
      try {
        await navigator.share({ title: "Play chess with me", url: link });
        return;
      } catch {
        // cancelled or unsupported: fall back to copying
      }
    }
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setNotice({ tone: "info", text: `Room link: ${link}` });
    }
  }

  const status = (() => {
    if (gameEndInfo) return gameEndInfo.title;
    if (isMultiplayer && roomStatus === "connecting") return "Connecting to the room…";
    if (isMultiplayer && roomStatus === "closed") return "Disconnected from the room";
    if (!isMultiplayer && engineThinking) return engineWaking ? `Waking up ${ENGINE_NAME}…` : `${opponentName} is thinking…`;
    const check = game.isCheck() ? " · check!" : "";
    if (playerTurn) return `Your move${check}`;
    return `${isMultiplayer ? "Opponent's" : `${opponentName}'s`} move${check}`;
  })();

  const endTheme = gameEndInfo?.tone === "win"
    ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-100"
    : gameEndInfo?.tone === "loss"
      ? "border-red-400/40 bg-red-500/15 text-red-100"
      : "border-amber-400/40 bg-amber-500/15 text-amber-100";

  const movePairs = [];
  for (let i = 0; i < moveHistory.length; i += 2) {
    movePairs.push({ white: moveHistory[i], black: moveHistory[i + 1] || "" });
  }
  const lastPly = moveHistory.length - 1;

  function stripProps(color) {
    const isPlayer = color === playerColor;
    const advantage = color === "w" ? material.balance : -material.balance;
    return {
      color,
      name: isPlayer ? "You" : isMultiplayer ? "Opponent" : opponentName,
      detail: !practice && !isPlayer && !isMultiplayer ? `Level ${depth}` : "",
      isEngine: !isPlayer && !isMultiplayer,
      active: !gameOver && game.turn() === color,
      thinking: !isPlayer && !isMultiplayer && engineThinking,
      taken: material.takenBy[color],
      advantage,
    };
  }

  const engineBadge = (() => {
    if (isMultiplayer) {
      const live = roomStatus === "open";
      return { dot: live ? "bg-emerald-400" : "bg-amber-400", text: live ? "Room live" : roomStatus === "closed" ? "Room offline" : "Connecting", spin: roomStatus === "connecting" };
    }
    if (practice) return { dot: "bg-sky-400", text: "Local practice" };
    if (engineWarmupStatus === "ready") return { dot: "bg-emerald-400", text: "Engine online" };
    if (engineWarmupStatus === "waking") return { dot: "bg-amber-400", text: `Waking up · ${warmupSeconds}s`, spin: true };
    if (engineWarmupStatus === "error") return { dot: "bg-red-400", text: "Engine offline · retry", retry: true };
    return { dot: "bg-zinc-500", text: "Engine" };
  })();

  return (
    <div className="min-h-dvh bg-zinc-950 text-zinc-100 antialiased" style={{ paddingBottom: "env(safe-area-inset-bottom)" }}>
      <header className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-3 pb-2 pt-3 sm:px-6 lg:pt-5" style={{ paddingTop: "max(0.75rem, env(safe-area-inset-top))" }}>
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-500/15 text-xl text-emerald-300">♞{"︎"}</div>
          <div className="min-w-0">
            <div className="text-base font-semibold leading-tight">{ENGINE_NAME}</div>
            <div className="truncate text-xs text-zinc-500">Neural chess engine</div>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={() => engineBadge.retry && void warmupEngineServer()}
            className={`flex h-9 items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900 px-3 text-xs font-medium text-zinc-300 ${engineBadge.retry ? "hover:border-zinc-600" : "cursor-default"}`}
            title={engineWarmupStatus === "waking" ? "The server may take a minute or more to start after inactivity." : undefined}
          >
            {engineBadge.spin ? <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-300" /> : <span className={`h-2 w-2 rounded-full ${engineBadge.dot}`} />}
            <span className="whitespace-nowrap">{engineBadge.text}</span>
          </button>
          <button
            type="button"
            onClick={() => setSoundOn((on) => !on)}
            aria-label={soundOn ? "Mute sounds" : "Unmute sounds"}
            className="flex h-9 w-9 items-center justify-center rounded-full border border-zinc-800 bg-zinc-900 text-zinc-400 transition-colors hover:border-zinc-600 hover:text-zinc-100"
          >
            {soundOn ? <Volume2 className="h-4 w-4" /> : <VolumeX className="h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl gap-4 px-3 pb-6 sm:px-6 lg:grid-cols-[minmax(0,1fr)_360px] lg:gap-6">
        <section className="min-w-0">
          <div ref={boardAreaRef} className="w-full">
            <div className="mx-auto space-y-2" style={{ width: boardWidth }}>
              <PlayerStrip {...stripProps(topColor)} />

              <div className="relative touch-none select-none" style={{ width: boardWidth, height: boardWidth }}>
                <Chessboard
                  id="HybridBoard"
                  position={fen}
                  boardWidth={boardWidth}
                  onPieceDrop={onDrop}
                  onPieceDragBegin={(piece, square) => {
                    setMoveFrom(square);
                    getMoveOptions(square);
                  }}
                  onPieceDragEnd={clearSelection}
                  onSquareClick={onSquareClick}
                  boardOrientation={boardOrientation}
                  customSquareStyles={customSquareStyles}
                  arePiecesDraggable={canMove}
                  isDraggablePiece={({ piece }) => canMove && piece[0] === playerColor}
                  animationDuration={200}
                  customDarkSquareStyle={{ backgroundColor: "#769656" }}
                  customLightSquareStyle={{ backgroundColor: "#eeeed2" }}
                  customBoardStyle={{ borderRadius: "10px", boxShadow: "0 12px 32px rgba(0,0,0,0.45)" }}
                />

                {engineThinking && engineWaking && (
                  <div className="absolute inset-0 z-40 flex flex-col items-center justify-center gap-3 rounded-[10px] bg-zinc-950/80 p-6 text-center backdrop-blur-sm">
                    <Loader2 className="h-9 w-9 animate-spin text-emerald-300" />
                    <div>
                      <div className="text-base font-semibold text-zinc-100">Waking up {ENGINE_NAME}… {warmupSeconds}s</div>
                      <div className="mt-1 max-w-xs text-sm text-zinc-400">The server is starting. You can wait for ChessNet or play against a simpler bot in your browser.</div>
                      <button type="button" className="mt-4 rounded-lg bg-emerald-300 px-4 py-2 text-sm font-medium text-zinc-950" onClick={() => switchOpponent(true)}>Play locally</button>
                    </div>
                  </div>
                )}

                {gameEndInfo && !endDismissed && (
                  <div className="absolute inset-0 z-40 flex items-center justify-center rounded-[10px] bg-zinc-950/70 p-4 text-center backdrop-blur-[2px]">
                    <div className={`w-full max-w-xs rounded-2xl border p-5 shadow-2xl ${endTheme}`}>
                      <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-white/10">
                        <EndIcon icon={gameEndInfo.icon} className="h-7 w-7" />
                      </div>
                      <div className="text-2xl font-bold">{gameEndInfo.title}</div>
                      <div className="mt-1.5 text-sm leading-6 opacity-90">{gameEndInfo.reason}</div>
                      <div className="mt-4 grid grid-cols-2 gap-2">
                        <ActionButton className="bg-white/10 text-current hover:bg-white/20" onClick={() => setEndDismissed(true)}>
                          View board
                        </ActionButton>
                        {isMultiplayer ? (
                          <ActionButton className="bg-zinc-50 font-semibold text-zinc-950 hover:bg-white" onClick={leaveRoom}>
                            Leave room
                          </ActionButton>
                        ) : (
                          <ActionButton className="bg-zinc-50 font-semibold text-zinc-950 hover:bg-white" onClick={() => newGame()}>
                            Play again
                          </ActionButton>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {promotionMoveDetail && (
                  <div className="absolute inset-0 z-50 flex items-center justify-center rounded-[10px] bg-black/55" onClick={() => setPromotionMoveDetail(null)}>
                    <div className="rounded-2xl border border-zinc-700 bg-zinc-900 p-3 shadow-2xl" onClick={(e) => e.stopPropagation()}>
                      <div className="mb-2 text-center text-xs font-medium uppercase tracking-wider text-zinc-400">Promote to</div>
                      <div className="flex gap-2">
                        {["q", "r", "b", "n"].map((piece) => (
                          <button
                            key={piece}
                            type="button"
                            aria-label={{ q: "Queen", r: "Rook", b: "Bishop", n: "Knight" }[piece]}
                            className={`flex h-16 w-16 items-center justify-center rounded-xl text-5xl leading-none transition-transform hover:scale-105 active:scale-95 ${
                              playerColor === "w" ? "bg-zinc-700 text-white hover:bg-zinc-600" : "bg-zinc-200 text-zinc-950 hover:bg-white"
                            }`}
                            onClick={() => handlePromotionSelect(piece)}
                          >
                            {PIECE_GLYPHS[piece]}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <PlayerStrip {...stripProps(bottomColor)} />
            </div>
          </div>

          <div
            ref={mobileMovesRef}
            className="no-scrollbar mx-auto mt-3 flex items-center gap-1 overflow-x-auto whitespace-nowrap rounded-xl bg-zinc-900/80 px-2 py-2 text-sm lg:hidden"
            style={{ maxWidth: boardWidth }}
          >
            {movePairs.length === 0 ? (
              <span className="px-1 text-zinc-500">Moves will appear here</span>
            ) : (
              movePairs.map((pair, index) => (
                <span key={index} className="flex items-center gap-1">
                  <span className="pl-1 text-zinc-600">{index + 1}.</span>
                  <span className={`rounded-md px-1.5 py-0.5 ${index * 2 === lastPly ? "bg-zinc-700 text-white" : "text-zinc-300"}`}>{pair.white}</span>
                  {pair.black && <span className={`rounded-md px-1.5 py-0.5 ${index * 2 + 1 === lastPly ? "bg-zinc-700 text-white" : "text-zinc-300"}`}>{pair.black}</span>}
                </span>
              ))
            )}
          </div>
        </section>

        <aside className="mx-auto w-full min-w-0 max-w-xl space-y-4 lg:max-w-none">
          <Panel>
            <div className="flex items-center gap-2 text-base font-semibold" aria-live="polite">
              {(engineThinking || (isMultiplayer && roomStatus === "connecting")) && <Loader2 className="h-4 w-4 animate-spin text-emerald-300" />}
              <span>{status}</span>
            </div>
            {gameEndInfo && <div className="mt-1 text-sm text-zinc-400">{gameEndInfo.reason}</div>}

            {!isMultiplayer && (practice || engineWarmupStatus === "error") && (
              <div className="mt-2 text-sm text-zinc-400">
                {practice ? "Playing a simple local bot without neural search." : "ChessNet is offline."}{" "}
                <button type="button" className="font-medium text-emerald-300 hover:underline" onClick={() => switchOpponent(!practice)}>
                  {practice ? "Switch to ChessNet" : "Play locally"}
                </button>
              </div>
            )}

            {notice && (
              <div
                className={`mt-3 flex items-center gap-2 rounded-xl border px-3 py-2 text-sm ${
                  notice.tone === "error" ? "border-red-500/30 bg-red-500/10 text-red-200" : "border-sky-500/30 bg-sky-500/10 text-sky-200"
                }`}
              >
                <span className="min-w-0 flex-1 break-words">{notice.text}</span>
                {notice.retry && !engineThinking && (
                  <button type="button" className="shrink-0 rounded-lg bg-red-500/20 px-2.5 py-1 font-medium hover:bg-red-500/30" onClick={() => void maybePlayEngine()}>
                    Try again
                  </button>
                )}
                <button type="button" aria-label="Dismiss" className="shrink-0 rounded-md p-1 opacity-70 hover:opacity-100" onClick={() => setNotice(null)}>
                  <X className="h-4 w-4" />
                </button>
              </div>
            )}

            <div className="mt-4 grid grid-cols-3 gap-2">
              <ActionButton
                className={confirmNewGame ? "bg-amber-400 text-zinc-950 hover:bg-amber-300" : "bg-zinc-100 text-zinc-900 hover:bg-white"}
                disabled={isMultiplayer}
                onClick={requestNewGame}
              >
                <RotateCcw className="h-4 w-4" />
                {confirmNewGame ? "Sure?" : "New"}
              </ActionButton>
              <ActionButton className="bg-zinc-800 text-zinc-100 hover:bg-zinc-700" disabled={isMultiplayer || !playerHasMoved} onClick={takeBack}>
                <Undo2 className="h-4 w-4" /> Undo
              </ActionButton>
              <ActionButton className="bg-zinc-800 text-zinc-100 hover:bg-zinc-700" onClick={() => setFlipped((value) => !value)}>
                <ArrowUpDown className="h-4 w-4" /> Flip
              </ActionButton>
            </div>
          </Panel>

          {!isMultiplayer && (
            <Panel title="Game setup">
              <div className="space-y-4">
                <div>
                  <div className="mb-1.5 flex items-baseline justify-between text-sm">
                    <span className="text-zinc-300">Play as</span>
                    {playerHasMoved && !gameOver && <span className="text-xs text-zinc-500">applies to your next game</span>}
                  </div>
                  <Segmented
                    label="Play as"
                    value={nextColor}
                    onChange={chooseColor}
                    options={[
                      { value: "w", label: "White" },
                      { value: "b", label: "Black" },
                      { value: "random", label: "Random" },
                    ]}
                  />
                </div>
                <div>
                  <div className="mb-1.5 flex items-baseline justify-between text-sm">
                    <span className="text-zinc-300">Engine level</span>
                    <span className="text-xs text-zinc-500">more time at higher levels</span>
                  </div>
                  <Segmented label="Engine level" value={depth} onChange={setDepth} disabled={practice || engineThinking} options={LEVELS.map((level) => ({ value: level, label: level }))} />
                </div>
              </div>
            </Panel>
          )}

          <Panel title="Moves" className="hidden lg:block">
            <div ref={desktopMovesRef} className="max-h-64 overflow-y-auto rounded-xl bg-zinc-950 ring-1 ring-zinc-800">
              {movePairs.length === 0 ? (
                <div className="p-4 text-center text-sm text-zinc-500">No moves yet</div>
              ) : (
                movePairs.map((pair, index) => (
                  <div key={index} className={`grid grid-cols-[2.5rem_1fr_1fr] px-3 py-1 text-sm ${index % 2 ? "bg-zinc-900/40" : ""}`}>
                    <span className="text-zinc-600">{index + 1}.</span>
                    <span className={index * 2 === lastPly ? "font-semibold text-white" : "text-zinc-300"}>{pair.white}</span>
                    <span className={index * 2 + 1 === lastPly ? "font-semibold text-white" : "text-zinc-300"}>{pair.black}</span>
                  </div>
                ))
              )}
            </div>
          </Panel>

          <Panel title="Play a friend" icon={<Users className="h-3.5 w-3.5" />}>
            {isMultiplayer ? (
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-3 rounded-xl bg-zinc-950 px-3 py-2.5 ring-1 ring-zinc-800">
                  <div>
                    <div className="text-xs text-zinc-500">Room code · you play {playerColor === "w" ? "White" : "Black"}</div>
                    <div className="font-mono text-lg font-semibold tracking-widest text-white">{roomId}</div>
                  </div>
                  <span className={`h-2.5 w-2.5 rounded-full ${roomStatus === "open" ? "bg-emerald-400" : roomStatus === "connecting" ? "bg-amber-400" : "bg-red-400"}`} />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <ActionButton className="bg-emerald-600 text-white hover:bg-emerald-500" onClick={shareRoom}>
                    {copied ? <Check className="h-4 w-4" /> : navigator.share ? <Share2 className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
                    {copied ? "Link copied" : "Invite link"}
                  </ActionButton>
                  <ActionButton className="bg-zinc-800 text-zinc-100 hover:bg-zinc-700" onClick={leaveRoom}>
                    <X className="h-4 w-4" /> Leave
                  </ActionButton>
                </div>
              </div>
            ) : joinOpen ? (
              <form
                className="flex gap-2"
                onSubmit={(event) => {
                  event.preventDefault();
                  joinRoom(joinCode);
                }}
              >
                <input
                  autoFocus
                  value={joinCode}
                  onChange={(event) => setJoinCode(event.target.value)}
                  placeholder="Room code"
                  autoCapitalize="none"
                  autoCorrect="off"
                  spellCheck={false}
                  className="h-11 min-w-0 flex-1 rounded-xl bg-zinc-950 px-3 font-mono text-base text-white ring-1 ring-zinc-700 placeholder:font-sans placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                />
                <ActionButton type="submit" className="bg-indigo-600 px-4 text-white hover:bg-indigo-500" disabled={!joinCode.trim()}>
                  Join
                </ActionButton>
                <ActionButton className="w-11 bg-zinc-800 text-zinc-300 hover:bg-zinc-700" aria-label="Cancel" onClick={() => setJoinOpen(false)}>
                  <X className="h-4 w-4" />
                </ActionButton>
              </form>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <ActionButton className="bg-emerald-600 text-white hover:bg-emerald-500" onClick={hostRoom}>
                  <Globe className="h-4 w-4" /> Create room
                </ActionButton>
                <ActionButton className="bg-indigo-600 text-white hover:bg-indigo-500" onClick={() => setJoinOpen(true)}>
                  <LogIn className="h-4 w-4" /> Join room
                </ActionButton>
              </div>
            )}
          </Panel>
        </aside>
      </main>
    </div>
  );
}
