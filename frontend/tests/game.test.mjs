import assert from "node:assert/strict";
import test from "node:test";
import { Chess } from "chess.js";
import { enPassantCapturedSquare, findKingSquare, getGameEndInfo, historyPayload, materialInfo, practiceMove } from "../src/utils/game.mjs";

test("a local reply is legal and does not mutate the board", () => {
  const game = new Chess();
  game.move("e4");
  const before = game.fen();
  const reply = practiceMove(game);
  assert.equal(game.fen(), before);
  assert.ok(game.moves({ verbose: true }).some((move) => move.lan === reply));
  game.move(reply);
  assert.deepEqual(historyPayload(game).moves, ["e2e4", reply]);
});

test("the practice bot takes mate in one", () => {
  const game = new Chess();
  for (const move of ["f3", "e5", "g4"]) game.move(move);
  game.move(practiceMove(game));
  assert.equal(findKingSquare(game, "w"), "e1");
  assert.equal(getGameEndInfo(game, "w", false).tone, "loss");
  assert.equal(practiceMove(game), null);
});

test("promotion changes material without adding a captured pawn", () => {
  const game = new Chess("7k/P7/8/8/8/8/8/7K w - - 0 1");
  game.move("a8=Q+");
  assert.deepEqual(materialInfo(game), { takenBy: { w: [], b: [] }, balance: 8 });
  assert.deepEqual(historyPayload(game).moves, ["a7a8q"]);
});

test("en passant records the captured square and the material change", () => {
  const game = new Chess();
  for (const move of ["e4", "a6", "e5", "d5"]) game.move(move);
  const move = game.move("exd6");
  assert.equal(enPassantCapturedSquare(move), "d5");
  assert.deepEqual(materialInfo(game), { takenBy: { w: ["p"], b: [] }, balance: 1 });
});
