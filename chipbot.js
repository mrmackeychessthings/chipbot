
"use strict";

const readline = require("readline");
const { performance } = require("perf_hooks");

const PIECES = {
  K:'♔', Q:'♕', R:'♖', B:'♗', N:'♘', P:'♙',
  k:'♚', q:'♛', r:'♜', b:'♝', n:'♞', p:'♟'
};

const VALUES = {
  p:100,
  n:320,
  b:335,
  r:500,
  q:900,
  k:20000
};

const MATE = 30000;
const INF = 32000;
const FILES = 'abcdefgh';
const KNIGHT_OFFSETS = [
  [-2,-1],[-2,1],[-1,-2],[-1,2],
  [1,-2],[1,2],[2,-1],[2,1]
];
const KING_OFFSETS = [
  [-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]
];
const SLIDER_RAYS = [
  [-1,0,'r'],[1,0,'r'],[0,-1,'r'],[0,1,'r'],
  [-1,-1,'b'],[-1,1,'b'],[1,-1,'b'],[1,1,'b']
];

// Precompute leaper targets and directional slider rays once. The hot move
// generator then follows compact square lists instead of allocating offset
// tuples and checking board edges at every node.
const KNIGHT_TARGETS = Array.from({length:64}, (_, sq) => {
  const r = sq >> 3, f = sq & 7, out = [];
  for (let i = 0; i < KNIGHT_OFFSETS.length; i++) {
    const nr = r + KNIGHT_OFFSETS[i][0], nf = f + KNIGHT_OFFSETS[i][1];
    if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) out.push(nr * 8 + nf);
  }
  return out;
});
const KING_TARGETS = Array.from({length:64}, (_, sq) => {
  const r = sq >> 3, f = sq & 7, out = [];
  for (let dr = -1; dr <= 1; dr++) for (let df = -1; df <= 1; df++) {
    if (!dr && !df) continue;
    const nr = r + dr, nf = f + df;
    if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) out.push(nr * 8 + nf);
  }
  return out;
});
const SLIDER_TARGETS = Array.from({length:64}, (_, sq) =>
  SLIDER_RAYS.map(([dr, df]) => {
    const out = [];
    let r = (sq >> 3) + dr, f = (sq & 7) + df;
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
      out.push(r * 8 + f);
      r += dr; f += df;
    }
    return out;
  })
);

// The search uses a compact 64-square mailbox board. Avoid per-node bitboard
// copies: move generation and evaluation are already mailbox-based, so those
// copies added overhead without accelerating the hot path.
const START_BOARD = [
  'r','n','b','q','k','b','n','r',
  'p','p','p','p','p','p','p','p',
  null,null,null,null,null,null,null,null,
  null,null,null,null,null,null,null,null,
  null,null,null,null,null,null,null,null,
  null,null,null,null,null,null,null,null,
  'P','P','P','P','P','P','P','P',
  'R','N','B','Q','K','B','N','R'
];

const $ = () => null; // Browser UI is not used by the UCI engine.

/* -----------------------------
   UI STATE
----------------------------- */

let playerColor = 'w';
let visualFlip = false;

let started = false;
let paused = false;
let thinking = false;
let selected = null;

let lastMove = null;
let gameOver = false;
let gameMessage = '';

let legalMovesNow = [];
let moveHistory = [];
let positionHistory = [];

let searchToken = 0;

let position = newPosition();

// Fixed-size, direct-mapped transposition table. A Map of 150k JS objects
// consumed substantially more memory and caused garbage-collection spikes in
// long middlegames. Typed arrays keep the same full 53-bit position key and
// all chess/search semantics; only expendable cached entries are replaced.
class CompactTranspositionTable {
  constructor(size = 1 << 18) {
    this.capacity = size;
    this.mask = size - 1;
    this.keys = new Float64Array(size);
    this.depths = new Int8Array(size);
    this.scores = new Int16Array(size);
    this.bounds = new Uint8Array(size);
    this.moves = new Uint16Array(size);
    this.used = new Uint8Array(size);
    this.count = 0;
  }
  index(key) { return (key % this.capacity) | 0; }
  // Hot-path probe returns a slot index; callers read typed arrays directly.
  // This avoids allocating a temporary JS object at every searched node.
  probe(key) {
    const i = this.index(key);
    return this.used[i] && this.keys[i] === key ? i : -1;
  }
  decodeMoveCode(i) {
    const packed = this.moves[i];
    return packed || null;
  }
  decodeMove(i) {
    const packed = this.moves[i];
    return packed ? `${packed & 63}-${(packed >>> 6) & 63}-${['','q','r','b','n'][(packed >>> 12) & 7] || ''}` : null;
  }
  get(key) {
    const i = this.probe(key);
    if (i < 0) return undefined;
    return { depth:this.depths[i], score:this.scores[i], bound:this.bounds[i], move:this.decodeMove(i) };
  }
  set(key, entry) {
    const i = this.index(key);
    if (this.used[i] && this.keys[i] !== key && this.depths[i] > entry.depth + 1) return this;
    if (!this.used[i]) this.count++;
    this.used[i] = 1;
    this.keys[i] = key;
    this.depths[i] = Math.max(-1, Math.min(127, entry.depth | 0));
    this.scores[i] = Math.max(-32768, Math.min(32767, entry.score | 0));
    this.bounds[i] = entry.bound | 0;
    if (Number.isInteger(entry.move)) {
      this.moves[i] = entry.move & 0xffff;
    } else if (entry.move) {
      const parts = entry.move.split('-');
      const promo = parts[2] === 'q' ? 1 : parts[2] === 'r' ? 2 : parts[2] === 'b' ? 3 : parts[2] === 'n' ? 4 : 0;
      this.moves[i] = (Number(parts[0]) & 63) + ((Number(parts[1]) & 63) << 6) + (promo << 12);
    } else this.moves[i] = 0;
    return this;
  }
  clear() {
    this.used.fill(0);
    this.count = 0;
  }
  get size() { return this.count; }
}
let engineTable = new CompactTranspositionTable();

let killerMoves =
  Array.from({length:96}, () => [null,null]);

let historyHeuristic =
  new Int32Array(4096);

// Per-ply move-order scratch avoids allocating wrapper objects and score
// arrays at every node. A parent keeps its ordering while child plies use
// their own independent slot.
const MOVE_ORDER_SCRATCH = Array.from({ length: 160 }, () => ({
  moves: new Array(256),
  scores: new Float64Array(256)
}));

let engineStats = {
  depth:0,
  nodes:0,
  time:0
};

let pendingPromotion = null;

let gameMode = 'player';
let analysisResults = [];
let analysisExpanded = false;
let analysisBusy = false;
let analysisPositionKey = '';

/*
 * SEARCH SETTINGS
 * Depth 11 is the normal target. No automatic clock cutoff is imposed;
 * explicit UCI movetime/stop commands are still respected. Search uses
 * iterative deepening, transposition caching, PVS, quiescence, LMR and
 * null-move pruning.
 */
const MAX_DEPTH = 11;
const ANALYSIS_DEPTH = MAX_DEPTH; // Gameplay and Analyze share the depth-11 search.

/* -----------------------------
   BASIC BOARD HELPERS
----------------------------- */

function newPosition() {
  return {
    board:START_BOARD.slice(),
    side:'w',
    castle:15,
    ep:-1,
    halfmove:0,
    fullmove:1,
    kingW:60,
    kingB:4
  };
}

function colorOf(piece) {
  if (!piece) return null;
  return piece === piece.toUpperCase() ? 'w' : 'b';
}

function typeOf(piece) {
  return piece ? piece.toLowerCase() : '';
}

function other(side) {
  return side === 'w' ? 'b' : 'w';
}

function rowOf(square) {
  return square >> 3;
}

function fileOf(square) {
  return square & 7;
}

function inside(r,f) {
  return r >= 0 && r < 8 && f >= 0 && f < 8;
}

function squareName(square) {
  return FILES[fileOf(square)] + (8 - rowOf(square));
}

function moveKey(move) {
  return `${move.from}-${move.to}-${move.promotion || ''}`;
}

// Search-only compact move identity avoids allocating strings at every node.
function moveCode(move) {
  const promotion = move.promotion ? typeOf(move.promotion) : '';
  const promoCode = promotion === 'q' ? 1 : promotion === 'r' ? 2 :
    promotion === 'b' ? 3 : promotion === 'n' ? 4 : 0;
  return (move.from & 63) | ((move.to & 63) << 6) | (promoCode << 12);
}

/* -----------------------------
   ATTACK DETECTION
----------------------------- */

function isSquareAttacked(board,square,bySide) {
  const r = rowOf(square);
  const f = fileOf(square);
  const pawnSourceRow = r + (bySide === 'w' ? 1 : -1);

  for (let i = 0; i < 2; i++) {
    const pf = f + (i === 0 ? -1 : 1);
    if (inside(pawnSourceRow,pf)) {
      const p = board[pawnSourceRow * 8 + pf];
      if (p && colorOf(p) === bySide && typeOf(p) === 'p') return true;
    }
  }

  for (let i = 0; i < KNIGHT_OFFSETS.length; i++) {
    const nr = r + KNIGHT_OFFSETS[i][0];
    const nf = f + KNIGHT_OFFSETS[i][1];
    if (!inside(nr,nf)) continue;
    const p = board[nr * 8 + nf];
    if (p && colorOf(p) === bySide && typeOf(p) === 'n') return true;
  }

  for (let i = 0; i < KING_OFFSETS.length; i++) {
    const nr = r + KING_OFFSETS[i][0];
    const nf = f + KING_OFFSETS[i][1];
    if (!inside(nr,nf)) continue;
    const p = board[nr * 8 + nf];
    if (p && colorOf(p) === bySide && typeOf(p) === 'k') return true;
  }

  for (let i = 0; i < SLIDER_RAYS.length; i++) {
    const dr = SLIDER_RAYS[i][0];
    const df = SLIDER_RAYS[i][1];
    const lineType = SLIDER_RAYS[i][2];
    let nr = r + dr;
    let nf = f + df;
    while (inside(nr,nf)) {
      const p = board[nr * 8 + nf];
      if (p) {
        if (colorOf(p) === bySide) {
          const t = typeOf(p);
          if (t === 'q' || t === lineType) return true;
        }
        break;
      }
      nr += dr;
      nf += df;
    }
  }
  return false;
}

const EVAL_ATTACK_MAP_W = new Uint8Array(64);
const EVAL_ATTACK_MAP_B = new Uint8Array(64);
// Evaluation is synchronous and non-reentrant, so reuse these small buffers
// instead of allocating pawn/rook lists and file counters at every leaf.
const EVAL_PAWN_FILES_W = new Uint8Array(8);
const EVAL_PAWN_FILES_B = new Uint8Array(8);
const EVAL_PAWNS_W = [];
const EVAL_PAWNS_B = [];
const EVAL_ROOKS_W = [];
const EVAL_ROOKS_B = [];

function buildAttackMaps(board) {
  const white = EVAL_ATTACK_MAP_W;
  const black = EVAL_ATTACK_MAP_B;
  white.fill(0);
  black.fill(0);
  for (let sq = 0; sq < 64; sq++) {
    const piece = board[sq];
    if (!piece) continue;
    const side = colorOf(piece);
    const map = side === 'w' ? white : black;
    const type = typeOf(piece);
    const r = rowOf(sq);
    const f = fileOf(sq);

    if (type === 'p') {
      const targetRow = r + (side === 'w' ? -1 : 1);
      if (targetRow >= 0 && targetRow < 8) {
        if (f > 0) map[targetRow * 8 + f - 1] = 1;
        if (f < 7) map[targetRow * 8 + f + 1] = 1;
      }
      continue;
    }

    if (type === 'n' || type === 'k') {
      const offsets = type === 'n' ? KNIGHT_OFFSETS : KING_OFFSETS;
      for (let i = 0; i < offsets.length; i++) {
        const nr = r + offsets[i][0];
        const nf = f + offsets[i][1];
        if (inside(nr,nf)) map[nr * 8 + nf] = 1;
      }
      continue;
    }

    for (let i = 0; i < SLIDER_RAYS.length; i++) {
      const dr = SLIDER_RAYS[i][0];
      const df = SLIDER_RAYS[i][1];
      const lineType = SLIDER_RAYS[i][2];
      if (type !== 'q' && type !== lineType) continue;
      let nr = r + dr;
      let nf = f + df;
      while (inside(nr,nf)) {
        const target = nr * 8 + nf;
        map[target] = 1;
        if (board[target]) break;
        nr += dr;
        nf += df;
      }
    }
  }
}

function kingSquare(board,side) {
  return board.indexOf(side === 'w' ? 'K' : 'k');
}

function inCheck(board,side,kingHint = -1) {
  const king = kingHint >= 0 ? kingHint : kingSquare(board,side);

  if (king < 0) return true;

  return isSquareAttacked(
    board,
    king,
    other(side)
  );
}

/* -----------------------------
   MOVE GENERATION
----------------------------- */

function addPromotionMoves(
  moves,
  from,
  to,
  side,
  extra={}
) {

  for (const promotion of ['q','r','b','n']) {

    moves.push({
      from,
      to,
      promotion:
        side === 'w'
          ? promotion.toUpperCase()
          : promotion,
      ...extra
    });
  }
}

function generatePseudo(pos, capturesOnly = false) {
  const board = pos.board;
  const side = pos.side;
  const castle = pos.castle;
  const ep = pos.ep;
  const moves = [];
  const forward = side === 'w' ? -1 : 1;
  const startRow = side === 'w' ? 6 : 1;
  const lastRow = side === 'w' ? 0 : 7;
  const enemy = other(side);

  for (let from = 0; from < 64; from++) {
    const piece = board[from];
    if (!piece || colorOf(piece) !== side) continue;
    const type = typeOf(piece);
    const row = from >> 3;
    const file = from & 7;

    if (type === 'p') {
      const nextRow = row + forward;
      if (nextRow >= 0 && nextRow < 8) {
        const one = nextRow * 8 + file;
        // Quiet promotions are tactical too, so retain them in capture-only mode.
        if (!board[one] && (!capturesOnly || nextRow === lastRow)) {
          if (nextRow === lastRow) addPromotionMoves(moves, from, one, side);
          else {
            moves.push({ from, to: one });
            if (!capturesOnly) {
              const twoRow = row + 2 * forward;
              const two = twoRow * 8 + file;
              if (row === startRow && !board[two]) moves.push({ from, to: two, doublePawn: true });
            }
          }
        }
        for (let df = -1; df <= 1; df += 2) {
          const nf = file + df;
          if (nf < 0 || nf > 7) continue;
          const to = nextRow * 8 + nf;
          const target = board[to];
          if (target && colorOf(target) === enemy && typeOf(target) !== 'k') {
            if (nextRow === lastRow) addPromotionMoves(moves, from, to, side);
            else moves.push({ from, to });
          } else if (to === ep) {
            moves.push({ from, to, enPassant: true });
          }
        }
      }
      continue;
    }

    if (type === 'n' || type === 'k') {
      const targets = type === 'n' ? KNIGHT_TARGETS[from] : KING_TARGETS[from];
      for (let i = 0; i < targets.length; i++) {
        const to = targets[i];
        const target = board[to];
        if (target && colorOf(target) === enemy && typeOf(target) !== 'k') {
          moves.push({ from, to });
        } else if (!capturesOnly && !target) {
          moves.push({ from, to });
        }
      }

      if (!capturesOnly && type === 'k') {
        if (side === 'w' && from === 60 && !inCheck(board, 'w', pos.kingW)) {
          if ((castle & 1) && board[63] === 'R' && !board[61] && !board[62] &&
              !isSquareAttacked(board, 61, enemy) && !isSquareAttacked(board, 62, enemy)) {
            moves.push({ from, to: 62, castle: 'K' });
          }
          if ((castle & 2) && board[56] === 'R' && !board[59] && !board[58] && !board[57] &&
              !isSquareAttacked(board, 59, enemy) && !isSquareAttacked(board, 58, enemy)) {
            moves.push({ from, to: 58, castle: 'Q' });
          }
        } else if (side === 'b' && from === 4 && !inCheck(board, 'b', pos.kingB)) {
          if ((castle & 4) && board[7] === 'r' && !board[5] && !board[6] &&
              !isSquareAttacked(board, 5, enemy) && !isSquareAttacked(board, 6, enemy)) {
            moves.push({ from, to: 6, castle: 'k' });
          }
          if ((castle & 8) && board[0] === 'r' && !board[3] && !board[2] && !board[1] &&
              !isSquareAttacked(board, 3, enemy) && !isSquareAttacked(board, 2, enemy)) {
            moves.push({ from, to: 2, castle: 'q' });
          }
        }
      }
      continue;
    }

    const firstDir = type === 'b' ? 4 : 0;
    const lastDir = type === 'r' ? 4 : 8;
    for (let dir = firstDir; dir < lastDir; dir++) {
      if (type === 'q' || (type === 'b' && dir >= 4) || (type === 'r' && dir < 4)) {
        const ray = SLIDER_TARGETS[from][dir];
        for (let i = 0; i < ray.length; i++) {
          const to = ray[i];
          const target = board[to];
          if (!target) {
            if (!capturesOnly) moves.push({ from, to });
          } else {
            if (colorOf(target) === enemy && typeOf(target) !== 'k') moves.push({ from, to });
            break;
          }
        }
      }
    }
  }
  return moves;
}

function applyMove(pos,move) {

  const board = pos.board.slice();

  const piece =
    board[move.from];

  const side = pos.side;
  const originalCaptured = board[move.to];

  let captured = board[move.to];
  let capturedSquare = move.to;
  let rookMove = null;

  board[move.from] = null;

  if (move.enPassant) {
    capturedSquare = move.to + (side === 'w' ? 8 : -8);
    captured = board[capturedSquare];
    board[capturedSquare] = null;
  }

  board[move.to] =
    move.promotion || piece;

  if (move.castle) {
    if (move.to === 62) rookMove = {from:63,to:61,piece:board[63]};
    else if (move.to === 58) rookMove = {from:56,to:59,piece:board[56]};
    else if (move.to === 6) rookMove = {from:7,to:5,piece:board[7]};
    else if (move.to === 2) rookMove = {from:0,to:3,piece:board[0]};
    if (rookMove) {
      board[rookMove.to] = rookMove.piece;
      board[rookMove.from] = null;
    }
  }

  let castle = pos.castle;

  if (piece === 'K') castle &= ~3;
  if (piece === 'k') castle &= ~12;

  if (move.from === 63 || move.to === 63)
    castle &= ~1;

  if (move.from === 56 || move.to === 56)
    castle &= ~2;

  if (move.from === 7 || move.to === 7)
    castle &= ~4;

  if (move.from === 0 || move.to === 0)
    castle &= ~8;

  const ep = move.doublePawn ? (move.from + move.to) >> 1 : -1;
  const next = {
    board,
    side:other(side),
    castle,
    ep,
    halfmove:typeOf(piece) === 'p' || captured ? 0 : pos.halfmove + 1,
    fullmove:pos.fullmove + (side === 'b' ? 1 : 0),
    kingW:piece === 'K' ? move.to : pos.kingW,
    kingB:piece === 'k' ? move.to : pos.kingB
  };

  // Avoid hashing on every legality-test child; generateLegal often creates
  // short-lived positions. When the parent is already hashed for search,
  // update the child key in O(1).
  if (Number.isInteger(pos._hashLo) && Number.isInteger(pos._hashHi)) {
    Object.assign(next, incrementalMoveHash(
      pos, move, piece, captured, capturedSquare, castle, ep, rookMove
    ));
  }
  return next;
}

/*
 * Search-time make/unmake. The game/UI path keeps using applyMove() so
 * immutable child positions remain available where useful. Recursive search
 * instead mutates one position and restores it exactly after each branch,
 * avoiding a 64-square board copy and a position-object allocation per node.
 *
 * updateHash is enabled only in search nodes that already have a cached key.
 * Legal-move generation uses the same board mutation without changing hashes.
 */
const SEARCH_UNDO_STACK = Array.from({ length: 160 }, () => ({}));
const LEGAL_MOVE_UNDO = {};

function makeMoveInPlace(pos, move, updateHash = false, reusableUndo = null) {
  const board = pos.board;
  const movingPiece = board[move.from];
  const capturedOnTo = board[move.to];
  const capturedSquare = move.enPassant
    ? move.to + (pos.side === 'w' ? 8 : -8)
    : move.to;
  const capturedPiece = move.enPassant ? board[capturedSquare] : capturedOnTo;
  const movingSide = pos.side;
  const oldCastle = pos.castle;
  const oldEp = pos.ep;
  const oldHalfmove = pos.halfmove;
  const oldFullmove = pos.fullmove;

  let rookFrom = -1;
  let rookTo = -1;
  let rookPiece = null;
  if (move.castle) {
    if (move.to === 62) { rookFrom = 63; rookTo = 61; }
    else if (move.to === 58) { rookFrom = 56; rookTo = 59; }
    else if (move.to === 6) { rookFrom = 7; rookTo = 5; }
    else if (move.to === 2) { rookFrom = 0; rookTo = 3; }
    if (rookFrom >= 0) rookPiece = board[rookFrom];
  }

  let nextCastle = oldCastle;
  if (movingPiece === 'K') nextCastle &= ~3;
  if (movingPiece === 'k') nextCastle &= ~12;
  if (move.from === 63 || move.to === 63) nextCastle &= ~1;
  if (move.from === 56 || move.to === 56) nextCastle &= ~2;
  if (move.from === 7 || move.to === 7) nextCastle &= ~4;
  if (move.from === 0 || move.to === 0) nextCastle &= ~8;

  const nextEp = move.doublePawn ? (move.from + move.to) >> 1 : -1;
  const undo = reusableUndo || {};
  undo.movingPiece = movingPiece;
  undo.capturedOnTo = capturedOnTo;
  undo.capturedPiece = capturedPiece;
  undo.capturedSquare = capturedSquare;
  undo.castle = oldCastle;
  undo.ep = oldEp;
  undo.halfmove = oldHalfmove;
  undo.fullmove = oldFullmove;
  undo.side = movingSide;
  undo.kingW = pos.kingW;
  undo.kingB = pos.kingB;
  undo.rookFrom = rookFrom;
  undo.rookTo = rookTo;
  undo.rookPiece = rookPiece;
  undo.hashUpdated = updateHash;

  let nextHashLo = 0;
  let nextHashHi = 0;
  if (updateHash) {
    // Search positions are already hashed at node entry. Update the Zobrist
    // lanes directly instead of allocating temporary objects per searched ply.
    let lo = pos._hashLo >>> 0;
    let hi = pos._hashHi >>> 0;
    undo.hashLo = lo;
    undo.hashHi = hi;
    undo.hash = pos._hash;

    let z = Z_PIECES[move.from][PIECE_INDEX[movingPiece]];
    lo ^= z[0]; hi ^= z[1];
    if (capturedPiece) {
      z = Z_PIECES[capturedSquare][PIECE_INDEX[capturedPiece]];
      lo ^= z[0]; hi ^= z[1];
    }
    z = Z_PIECES[move.to][PIECE_INDEX[move.promotion || movingPiece]];
    lo ^= z[0]; hi ^= z[1];
    if (rookFrom >= 0 && rookPiece) {
      z = Z_PIECES[rookFrom][PIECE_INDEX[rookPiece]];
      lo ^= z[0]; hi ^= z[1];
      z = Z_PIECES[rookTo][PIECE_INDEX[rookPiece]];
      lo ^= z[0]; hi ^= z[1];
    }
    z = Z_CASTLE[oldCastle];
    const nz = Z_CASTLE[nextCastle];
    lo ^= z[0] ^ nz[0] ^ Z_SIDE[0];
    hi ^= z[1] ^ nz[1] ^ Z_SIDE[1];
    if (oldEp >= 0) {
      z = Z_EP[fileOf(oldEp)];
      lo ^= z[0]; hi ^= z[1];
    }
    if (nextEp >= 0) {
      z = Z_EP[fileOf(nextEp)];
      lo ^= z[0]; hi ^= z[1];
    }
    nextHashLo = lo >>> 0;
    nextHashHi = hi >>> 0;
  }

  board[move.from] = null;
  if (move.enPassant) board[capturedSquare] = null;
  board[move.to] = move.promotion || movingPiece;
  if (rookFrom >= 0) {
    board[rookTo] = rookPiece;
    board[rookFrom] = null;
  }

  pos.side = other(movingSide);
  pos.castle = nextCastle;
  pos.ep = nextEp;
  pos.halfmove = typeOf(movingPiece) === 'p' || capturedPiece ? 0 : oldHalfmove + 1;
  pos.fullmove = oldFullmove + (movingSide === 'b' ? 1 : 0);
  if (movingPiece === 'K') pos.kingW = move.to;
  else if (movingPiece === 'k') pos.kingB = move.to;
  if (updateHash) {
    pos._hashLo = nextHashLo;
    pos._hashHi = nextHashHi;
    pos._hash = hashKeyFromParts(nextHashLo, nextHashHi);
  }
  return undo;
}

function unmakeMoveInPlace(pos, move, undo) {
  const board = pos.board;
  if (undo.rookFrom >= 0) {
    board[undo.rookFrom] = undo.rookPiece;
    board[undo.rookTo] = null;
  }
  board[move.from] = undo.movingPiece;
  board[move.to] = undo.capturedOnTo;
  if (move.enPassant) board[undo.capturedSquare] = undo.capturedPiece;

  pos.side = undo.side;
  pos.castle = undo.castle;
  pos.ep = undo.ep;
  pos.halfmove = undo.halfmove;
  pos.fullmove = undo.fullmove;
  pos.kingW = undo.kingW;
  pos.kingB = undo.kingB;

  if (undo.hashUpdated) {
    pos._hashLo = undo.hashLo;
    pos._hashHi = undo.hashHi;
    pos._hash = undo.hash;
  }
}

function generateLegal(pos, capturesOnly = false) {
  const pseudo = generatePseudo(pos, capturesOnly);
  const legal = [];
  const movingSide = pos.side;

  for (const move of pseudo) {
    const undo = makeMoveInPlace(pos, move, false, LEGAL_MOVE_UNDO);
    const king = movingSide === 'w' ? pos.kingW : pos.kingB;
    const safe = !inCheck(pos.board, movingSide, king);
    unmakeMoveInPlace(pos, move, undo);
    if (safe) legal.push(move);
  }
  return legal;
}

function hasAnyLegalMove(pos) {
  const pseudo = generatePseudo(pos);
  const movingSide = pos.side;
  for (const move of pseudo) {
    const undo = makeMoveInPlace(pos, move, false, LEGAL_MOVE_UNDO);
    const king = movingSide === 'w' ? pos.kingW : pos.kingB;
    const safe = !inCheck(pos.board, movingSide, king);
    unmakeMoveInPlace(pos, move, undo);
    if (safe) return true;
  }
  return false;
}

/* ============================================================
   FAST HASHING
   ============================================================ */

let seed = 0x9e3779b9;

function random32() {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return seed >>> 0;
}

// Two independent 32-bit lanes are combined into an exact 53-bit integer.
// This stays fast with Map<number,...> while making accidental TT collisions
// vastly less likely than the old 32-bit key.
function randomPair() { return [random32(), random32()]; }
const Z_PIECES = Array.from(
  {length:64},
  () => Array.from({length:12}, randomPair)
);
const Z_SIDE = randomPair();
const Z_CASTLE = Array.from({length:16}, randomPair);
const Z_EP = Array.from({length:8}, randomPair);

const PIECE_INDEX = {
  P:0,N:1,B:2,R:3,Q:4,K:5,
  p:6,n:7,b:8,r:9,q:10,k:11
};

function hashKeyFromParts(lo, hi) {
  return (hi & 0x1fffff) * 4294967296 + (lo >>> 0);
}

function getHashParts(pos) {
  if (Number.isInteger(pos._hashLo) && Number.isInteger(pos._hashHi)) {
    return {lo:pos._hashLo >>> 0, hi:pos._hashHi >>> 0};
  }

  let lo = Z_CASTLE[pos.castle][0];
  let hi = Z_CASTLE[pos.castle][1];
  if (pos.side === 'b') {
    lo ^= Z_SIDE[0];
    hi ^= Z_SIDE[1];
  }
  if (pos.ep >= 0) {
    const ep = Z_EP[fileOf(pos.ep)];
    lo ^= ep[0];
    hi ^= ep[1];
  }

  const board = pos.board;
  for (let square = 0; square < 64; square++) {
    const piece = board[square];
    if (!piece) continue;
    const z = Z_PIECES[square][PIECE_INDEX[piece]];
    lo ^= z[0];
    hi ^= z[1];
  }

  pos._hashLo = lo >>> 0;
  pos._hashHi = hi >>> 0;
  return {lo:pos._hashLo, hi:pos._hashHi};
}

function hashPosition(pos) {
  if (Number.isSafeInteger(pos._hash)) return pos._hash;
  const parts = getHashParts(pos);
  const key = hashKeyFromParts(parts.lo, parts.hi);
  pos._hash = key;
  return key;
}

function togglePieceHash(parts, square, piece) {
  if (!piece) return;
  const z = Z_PIECES[square][PIECE_INDEX[piece]];
  parts.lo ^= z[0];
  parts.hi ^= z[1];
}

function incrementalMoveHash(pos, move, movingPiece, capturedPiece, capturedSquare, newCastle, newEp, rookMove) {
  const base = getHashParts(pos);
  const parts = {lo:base.lo, hi:base.hi};

  togglePieceHash(parts, move.from, movingPiece);
  if (capturedPiece) togglePieceHash(parts, capturedSquare, capturedPiece);
  togglePieceHash(parts, move.to, move.promotion || movingPiece);

  if (rookMove) {
    togglePieceHash(parts, rookMove.from, rookMove.piece);
    togglePieceHash(parts, rookMove.to, rookMove.piece);
  }

  const oldCastle = Z_CASTLE[pos.castle];
  const nextCastle = Z_CASTLE[newCastle];
  parts.lo ^= oldCastle[0] ^ nextCastle[0] ^ Z_SIDE[0];
  parts.hi ^= oldCastle[1] ^ nextCastle[1] ^ Z_SIDE[1];

  if (pos.ep >= 0) {
    const oldEp = Z_EP[fileOf(pos.ep)];
    parts.lo ^= oldEp[0];
    parts.hi ^= oldEp[1];
  }
  if (newEp >= 0) {
    const nextEp = Z_EP[fileOf(newEp)];
    parts.lo ^= nextEp[0];
    parts.hi ^= nextEp[1];
  }

  parts.lo >>>= 0;
  parts.hi >>>= 0;
  return {
    _hashLo:parts.lo,
    _hashHi:parts.hi,
    _hash:hashKeyFromParts(parts.lo, parts.hi)
  };
}

// Compact, verified opening book. It is used only for move ordering: the
// search still examines every legal move and can reject book moves tactically.
const OPENING_BOOK = new Map();
function buildOpeningBook() {
  const lines = [
    ['e2e4','e7e5','g1f3','b8c6','f1c4','f8c5','c2c3','g8f6','d2d3','d7d6'], // Italian
    ['e2e4','c7c5','g1f3','d7d6','d2d4','c5d4','f3d4','g8f6','b1c3'], // Sicilian
    ['d2d4','d7d5','c2c4','e7e6','b1c3','g8f6','c1g5','f8e7'], // Queen's Gambit Declined
    ['d2d4','g8f6','c2c4','g7g6','b1c3','f8g7','e2e4','d7d6'], // King's Indian
    ['c2c4','e7e5','b1c3','g8f6','g2g3','d7d5'] // English
  ];
  // Nimzo-Indian Defence: Classical, Rubinstein and Sämisch-style continuations.
  const nimzoLines = [
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5", "g1f3", "c7c5", "e1g1", "b8c6"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "a2a3", "b4c3", "b2c3"],
    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "g1f3", "e8g8", "c1g5", "h7h6"]
  ];
  const extraLines = [["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"], ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"], ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3"], ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"], ["e2e4", "e7e5", "f2f4", "e5f4"], ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4"], ["e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4"], ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3"], ["e2e4", "c7c5", "b1c3"], ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3"], ["e2e4", "e7e6", "d2d4", "d7d5", "e4d5"], ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"], ["e2e4", "c7c6", "d2d4", "d7d5", "e4e5"], ["e2e4", "d7d5", "e4d5", "d8d5"], ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3"], ["e2e4", "g8f6", "e4e5", "f6d5"], ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"], ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"], ["d2d4", "d7d5", "c2c4", "d5c4"], ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"], ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"], ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"], ["d2d4", "g8f6", "c2c4", "c7c5", "d4d5", "e7e6"], ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"], ["d2d4", "f7f5", "c2c4"], ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4"], ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3"], ["d2d4", "g8f6", "c1g5"], ["c2c4", "e7e5", "b1c3", "g8f6"], ["c2c4", "c7c5", "b1c3"], ["c2c4", "g8f6", "b1c3", "e7e6"], ["g1f3", "d7d5", "d2d4", "g8f6"], ["g1f3", "g8f6", "c2c4"], ["g2g3", "d7d5", "f1g2"], ["b2b3", "e7e5", "c1b2"]];

  for (const line of lines.concat(extraLines, nimzoLines)) {
    let p = newPosition();
    for (const uci of line) {
      const key = hashPosition(p);
      const move = parseUciMove(p, uci);
      const list = OPENING_BOOK.get(key) || [];
      if (!list.includes(moveKey(move))) list.push(moveKey(move));
      OPENING_BOOK.set(key, list);
      p = applyMove(p, move);
    }
  }
}
buildOpeningBook();

/* ============================================================
   FAST POSITIONAL EVALUATION
   ============================================================ */

/*
 * IMPORTANT:
 *
 * The old engine did this:
 *
 * evaluate -> generateLegal -> evaluate -> generateLegal...
 *
 * That is insanely expensive.
 *
 * ChipBot's evaluation NEVER generates legal moves.
 */

const PST = {

  p:[
    0,0,0,0,0,0,0,0,
    5,8,10,12,12,10,8,5,
    4,5,7,10,10,7,5,4,
    2,3,5,8,8,5,3,2,
    0,1,3,6,6,3,1,0,
    2,2,2,-2,-2,2,2,2,
    4,4,4,-8,-8,4,4,4,
    0,0,0,0,0,0,0,0
  ],

  n:[
    -20,-12,-8,-8,-8,-8,-12,-20,
    -10,-3,4,7,7,4,-3,-10,
    -8,3,12,15,15,12,3,-8,
    -7,5,15,20,20,15,5,-7,
    -7,5,15,20,20,15,5,-7,
    -8,3,12,15,15,12,3,-8,
    -10,-3,4,7,7,4,-3,-10,
    -20,-12,-8,-8,-8,-8,-12,-20
  ],

  b:[
    -10,-5,-5,-5,-5,-5,-5,-10,
    -4,2,0,0,0,0,2,-4,
    -4,0,4,8,8,4,0,-4,
    -4,4,7,10,10,7,4,-4,
    -4,4,7,10,10,7,4,-4,
    -4,0,4,8,8,4,0,-4,
    -4,2,0,0,0,0,2,-4,
    -10,-5,-5,-5,-5,-5,-5,-10
  ],

  r:[
    0,0,0,4,4,0,0,0,
    2,4,4,6,6,4,4,2,
    -2,0,0,0,0,0,0,-2,
    -2,0,0,0,0,0,0,-2,
    -2,0,0,0,0,0,0,-2,
    -2,0,0,0,0,0,0,-2,
    2,4,4,6,6,4,4,2,
    0,0,0,4,4,0,0,0
  ],

  q:[
    -8,-4,-4,-2,-2,-4,-4,-8,
    -4,0,2,0,0,2,0,-4,
    -4,2,3,3,3,3,2,-4,
    -2,0,3,3,3,3,0,-2,
    0,0,3,3,3,3,0,0,
    -4,2,3,3,3,3,2,-4,
    -4,0,2,0,0,2,0,-4,
    -8,-4,-4,-2,-2,-4,-4,-8
  ],

  k:[
    20,25,15,0,0,15,25,20,
    18,18,8,0,0,8,18,18,
    8,5,-8,-15,-15,-8,5,8,
    0,-5,-15,-25,-25,-15,-5,0,
    -5,-10,-18,-28,-28,-18,-10,-5,
    -8,-8,-12,-20,-20,-12,-8,-8,
    -12,-5,0,0,0,0,-5,-12,
    -20,-10,0,8,8,0,-10,-20
  ]
};

function evaluateWhite(pos) {
  let score = 0;
  let whiteBishops = 0;
  let blackBishops = 0;
  const pawnFilesW = EVAL_PAWN_FILES_W;
  const pawnFilesB = EVAL_PAWN_FILES_B;
  const pawnsW = EVAL_PAWNS_W;
  const pawnsB = EVAL_PAWNS_B;
  const rooksW = EVAL_ROOKS_W;
  const rooksB = EVAL_ROOKS_B;
  pawnFilesW.fill(0);
  pawnFilesB.fill(0);
  pawnsW.length = 0;
  pawnsB.length = 0;
  rooksW.length = 0;
  rooksB.length = 0;
  let whiteKnightsDeveloped = 0;
  let blackKnightsDeveloped = 0;
  let whiteBishopsDeveloped = 0;
  let blackBishopsDeveloped = 0;
  let nonPawnMaterial = 0;
  let queenCount = 0;
  let rookCount = 0;
  let whiteKing = -1;
  let blackKing = -1;
  buildAttackMaps(pos.board);
  const attackMapsW = EVAL_ATTACK_MAP_W;
  const attackMapsB = EVAL_ATTACK_MAP_B;

  for (let sq = 0; sq < 64; sq++) {
    const piece = pos.board[sq];
    if (!piece) continue;

    const side = colorOf(piece);
    const type = typeOf(piece);
    const file = fileOf(sq);
    const row = rowOf(sq);
    const idx = side === 'w' ? sq : (7 - row) * 8 + file;
    let value = VALUES[type];

    if (PST[type]) value += PST[type][idx];
    score += side === 'w' ? value : -value;

    if (type !== 'p' && type !== 'k') nonPawnMaterial += VALUES[type];
    if (type === 'q') queenCount++;
    if (type === 'r') rookCount++;

    if (type === 'b') {
      if (side === 'w') whiteBishops++; else blackBishops++;
      if (side === 'w' ? sq !== 61 && sq !== 58 : sq !== 5 && sq !== 2) {
        if (side === 'w') whiteBishopsDeveloped++;
        else blackBishopsDeveloped++;
      }
    }

    if (type === 'n') {
      if (side === 'w' ? sq !== 57 && sq !== 62 : sq !== 1 && sq !== 6) {
        if (side === 'w') whiteKnightsDeveloped++;
        else blackKnightsDeveloped++;
      }
    }

    if (type === 'p') {
      if (side === 'w') {
        pawnFilesW[file]++;
        pawnsW.push(sq);
      } else {
        pawnFilesB[file]++;
        pawnsB.push(sq);
      }
    }
    if (type === 'r') (side === 'w' ? rooksW : rooksB).push(sq);
    if (type === 'k') {
      if (side === 'w') whiteKing = sq;
      else blackKing = sq;
    }
  }

  // Bishop pair.
  if (whiteBishops >= 2) score += 28;
  if (blackBishops >= 2) score -= 28;

  // Doubled and isolated pawns.
  for (let f = 0; f < 8; f++) {
    if (pawnFilesW[f] > 1) score -= 14 * (pawnFilesW[f] - 1);
    if (pawnFilesB[f] > 1) score += 14 * (pawnFilesB[f] - 1);

    if (pawnFilesW[f] && (f === 0 ? !pawnFilesW[f + 1] :
        f === 7 ? !pawnFilesW[f - 1] :
        !pawnFilesW[f - 1] && !pawnFilesW[f + 1])) score -= 13 * pawnFilesW[f];

    if (pawnFilesB[f] && (f === 0 ? !pawnFilesB[f + 1] :
        f === 7 ? !pawnFilesB[f - 1] :
        !pawnFilesB[f - 1] && !pawnFilesB[f + 1])) score += 13 * pawnFilesB[f];
  }

  // Passed pawns: no enemy pawn can stop the pawn on its file or adjacent files.
  for (const sq of pawnsW) {
    const r = rowOf(sq), f = fileOf(sq);
    let passed = true;
    for (const enemySq of pawnsB) {
      const er = rowOf(enemySq), ef = fileOf(enemySq);
      if (Math.abs(ef - f) <= 1 && er < r) { passed = false; break; }
    }
    if (passed) score += [0, 65, 40, 24, 14, 8, 0, 0][r];
  }
  for (const sq of pawnsB) {
    const r = rowOf(sq), f = fileOf(sq);
    let passed = true;
    for (const enemySq of pawnsW) {
      const er = rowOf(enemySq), ef = fileOf(enemySq);
      if (Math.abs(ef - f) <= 1 && er > r) { passed = false; break; }
    }
    if (passed) score -= [0, 65, 40, 24, 14, 8, 0, 0][r];
  }

  // Center occupation and pressure.
  for (const sq of [27, 28, 35, 36]) {
    const piece = pos.board[sq];
    if (piece && typeOf(piece) === 'p') score += colorOf(piece) === 'w' ? 12 : -12;
    if (attackMapsW[sq]) score += 5;
    if (attackMapsB[sq]) score -= 5;
  }

  // Central pawn chains and space: supported central pawns are valuable,
  // while unsupported advanced pawns can become targets in the middlegame.
  for (const sq of pawnsW) {
    const r = rowOf(sq), f = fileOf(sq);
    const supported = pawnsW.some(psq => Math.abs(fileOf(psq) - f) === 1 && rowOf(psq) === r + 1);
    if (f >= 2 && f <= 5 && r <= 4) score += supported ? 7 : 3;
  }
  for (const sq of pawnsB) {
    const r = rowOf(sq), f = fileOf(sq);
    const supported = pawnsB.some(psq => Math.abs(fileOf(psq) - f) === 1 && rowOf(psq) === r - 1);
    if (f >= 2 && f <= 5 && r >= 3) score -= supported ? 7 : 3;
  }

  // Opening development and king safety. These taper away as material is traded.
  const openingWeight = Math.max(0, Math.min(1, (nonPawnMaterial - 1800) / 2200));
  score += openingWeight * (
    whiteKnightsDeveloped * 13 +
    whiteBishopsDeveloped * 11 -
    blackKnightsDeveloped * 13 -
    blackBishopsDeveloped * 11
  );

  // Castling is valuable early; a king stranded in the center is a liability.
  if (openingWeight > 0) {
    if (whiteKing === 62 || whiteKing === 58) score += 32 * openingWeight;
    else if (whiteKing === 60) score += 5 * openingWeight;
    else score -= 22 * openingWeight;

    if (blackKing === 6 || blackKing === 2) score -= 32 * openingWeight;
    else if (blackKing === 4) score -= 5 * openingWeight;
    else score += 22 * openingWeight;

    // Premature queen adventures while several minor pieces remain undeveloped.
    const whiteQueen = pos.board.indexOf('Q');
    const blackQueen = pos.board.indexOf('q');
    if (whiteQueen !== 59 && whiteKnightsDeveloped + whiteBishopsDeveloped < 2) score -= 15 * openingWeight;
    if (blackQueen !== 3 && blackKnightsDeveloped + blackBishopsDeveloped < 2) score += 15 * openingWeight;
  }

  // King shelter: keep the three pawns in front of a castled/central king.
  // A pawn pushed too far or traded away leaves a lasting hole around the king.
  function shelterScore(kingSq, side) {
    if (kingSq < 0 || openingWeight <= 0) return 0;

    const homeRow = side === 'w' ? 6 : 1;
    const oneStepRow = side === 'w' ? 5 : 2;
    const ownPawns = side === 'w' ? pawnsW : pawnsB;
    const kingSideCastle = side === 'w'
      ? kingSq === 62
      : kingSq === 6;
    const queenSideCastle = side === 'w'
      ? kingSq === 58
      : kingSq === 2;

    // Once castled, assess the actual three-pawn shield on that flank.
    // This specifically protects a/b/c after queenside castling and
    // f/g/h after kingside castling, rather than looking only beside the king.
    let shieldFiles;
    if (queenSideCastle) shieldFiles = [0, 1, 2];
    else if (kingSideCastle) shieldFiles = [5, 6, 7];
    else {
      const kf = fileOf(kingSq);
      shieldFiles = [kf - 1, kf, kf + 1].filter(f => f >= 0 && f <= 7);
    }

    let shelter = 0;
    for (const f of shieldFiles) {
      let best = -1;
      for (const sq of ownPawns) {
        if (fileOf(sq) !== f) continue;
        const r = rowOf(sq);
        if (r === homeRow) best = Math.max(best, 12);
        else if (r === oneStepRow) best = Math.max(best, 7);
      }
      if (best >= 0) shelter += best;
      else shelter -= 16;
    }

    // For a castled king, a/b/c or f/g/h pawn advances beyond the
    // first safe step are treated as potential shelter damage. The penalty
    // is modest, so a tactically necessary pawn move can still be chosen.
    if (queenSideCastle || kingSideCastle) {
      for (const f of shieldFiles) {
        for (const sq of ownPawns) {
          if (fileOf(sq) !== f) continue;
          const r = rowOf(sq);
          const pushedPastOneStep = side === 'w' ? r < oneStepRow : r > oneStepRow;
          if (pushedPastOneStep) shelter -= 10;
        }
      }
    }

    const castled = kingSideCastle || queenSideCastle;
    return shelter * openingWeight * (castled ? 1.35 : 0.75);
  }
  score += shelterScore(whiteKing, 'w');
  score -= shelterScore(blackKing, 'b');

  // Rooks prefer open and semi-open files.
  for (const sq of rooksW) {
    const f = fileOf(sq);
    if (!pawnFilesW[f] && !pawnFilesB[f]) score += 19;
    else if (!pawnFilesW[f]) score += 10;
    if (rowOf(sq) === 1) score += 12; // Seventh rank.
  }
  for (const sq of rooksB) {
    const f = fileOf(sq);
    if (!pawnFilesB[f] && !pawnFilesW[f]) score -= 19;
    else if (!pawnFilesB[f]) score -= 10;
    if (rowOf(sq) === 6) score -= 12;
  }

  // Knight outposts: a knight supported by a friendly pawn and not
  // challengeable by an enemy pawn is a durable strong square.
  for (let sq = 0; sq < 64; sq++) {
    const piece = pos.board[sq];
    if (!piece || typeOf(piece) !== 'n') continue;
    const side = colorOf(piece);
    const r = rowOf(sq), f = fileOf(sq);
    const friendlyPawns = side === 'w' ? pawnsW : pawnsB;
    const enemyPawns = side === 'w' ? pawnsB : pawnsW;
    const supported = friendlyPawns.some(psq =>
      Math.abs(fileOf(psq) - f) === 1 &&
      rowOf(psq) === r + (side === 'w' ? 1 : -1)
    );
    const challengeable = enemyPawns.some(psq =>
      Math.abs(fileOf(psq) - f) === 1 &&
      (side === 'w' ? rowOf(psq) < r : rowOf(psq) > r)
    );
    const advanced = side === 'w' ? r <= 3 : r >= 4;
    if (supported && !challengeable && advanced) {
      score += side === 'w' ? 18 : -18;
    }
  }

  // Rooks belong behind passed pawns, whether the passer is friendly or enemy.
  for (const sq of rooksW) {
    const f = fileOf(sq), r = rowOf(sq);
    for (const pawnSq of pawnsW) {
      if (fileOf(pawnSq) === f && r > rowOf(pawnSq)) {
        score += 13;
        break;
      }
    }
    for (const pawnSq of pawnsB) {
      if (fileOf(pawnSq) === f && r < rowOf(pawnSq)) {
        score += 8;
        break;
      }
    }
  }
  for (const sq of rooksB) {
    const f = fileOf(sq), r = rowOf(sq);
    for (const pawnSq of pawnsB) {
      if (fileOf(pawnSq) === f && r < rowOf(pawnSq)) {
        score -= 13;
        break;
      }
    }
    for (const pawnSq of pawnsW) {
      if (fileOf(pawnSq) === f && r > rowOf(pawnSq)) {
        score -= 8;
        break;
      }
    }
  }

  // A bishop obstructed by its own central pawns is less effective.
  for (let sq = 0; sq < 64; sq++) {
    const piece = pos.board[sq];
    if (!piece || typeOf(piece) !== 'b') continue;
    const side = colorOf(piece);
    const bishopColor = (rowOf(sq) + fileOf(sq)) & 1;
    const ownPawns = side === 'w' ? pawnsW : pawnsB;
    let blockers = 0;
    for (const psq of ownPawns) {
      if (((rowOf(psq) + fileOf(psq)) & 1) === bishopColor &&
          Math.abs(fileOf(psq) - fileOf(sq)) <= 2) blockers++;
    }
    const penalty = Math.min(15, blockers * 3);
    score += side === 'w' ? -penalty : penalty;
  }

  // Preserve active bishops: enemy pawns on the opposite colour do not
  // obstruct the bishop's diagonals. Reward usable diagonals, not just material.
  // This is a positional preference, never a prohibition on tactical trades.
  for (let sq = 0; sq < 64; sq++) {
    const piece = pos.board[sq];
    if (!piece || typeOf(piece) !== 'b') continue;
    const side = colorOf(piece);
    const enemyPawns = side === 'w' ? pawnsB : pawnsW;
    const ownPawns = side === 'w' ? pawnsW : pawnsB;
    const colour = ((sq >> 3) + (sq & 7)) & 1;
    let sameEnemy = 0, oppositeEnemy = 0, sameOwn = 0, mobility = 0;
    for (const ps of enemyPawns) {
      if ((((ps >> 3) + (ps & 7)) & 1) === colour) sameEnemy++;
      else oppositeEnemy++;
    }
    for (const ps of ownPawns)
      if ((((ps >> 3) + (ps & 7)) & 1) === colour) sameOwn++;
    for (let d = 4; d < 8; d++) {
      const ray = SLIDER_TARGETS[sq][d];
      for (const target of ray) {
        const occupant = pos.board[target];
        if (occupant) {
          if (colorOf(occupant) !== side) mobility++;
          break;
        }
        mobility++;
      }
    }
    // Good bishops thrive with enemy pawns on the other colour; the
    // bonus disappears in sparse endgames and is capped to avoid overvaluing.
    const activity = Math.min(24, mobility * 2);
    const colourComplex = Math.max(-12, Math.min(20,
      (oppositeEnemy - sameEnemy) * 3 - sameOwn));
    const bonus = activity + colourComplex;
    score += side === 'w' ? bonus : -bonus;
  }

  // Middlegame: reward central control, active pieces and useful pressure.
  // Taper these terms as material leaves the board.
  const middleWeight = Math.max(0, Math.min(1, (nonPawnMaterial - 1200) / 2600));
  if (middleWeight > 0) {
    let positional = 0;
    for (const sq of [27, 28, 35, 36]) {
      positional += (attackMapsW[sq] ? 4 : 0) - (attackMapsB[sq] ? 4 : 0);
    }
    // Rooks on the seventh and central knights are already rewarded above.
    // Reward connected rooks and pressure on enemy pawns.
    for (const side of ['w','b']) {
      const sign = side === 'w' ? 1 : -1;
      const rooks = side === 'w' ? rooksW : rooksB;
      const enemyPawns = side === 'w' ? pawnsB : pawnsW;
      const attacks = side === 'w' ? attackMapsW : attackMapsB;
      const enemyAttacks = side === 'w' ? attackMapsB : attackMapsW;
      for (const ps of enemyPawns)
        if (attacks[ps] && !enemyAttacks[ps]) positional += sign * 5;
      for (let i = 0; i < rooks.length; i++) {
        for (let j = i + 1; j < rooks.length; j++) {
          const a = rooks[i], b = rooks[j];
          if ((a >> 3) !== (b >> 3) && (a & 7) !== (b & 7)) continue;
          const step = (b >> 3) === (a >> 3) ? (b > a ? 1 : -1) : (b > a ? 8 : -8);
          let clear = true;
          for (let x = a + step; x !== b; x += step)
            if (pos.board[x]) { clear = false; break; }
          if (clear) positional += sign * 12;
        }
      }
    }
    score += positional * middleWeight;
  }

  // King danger: count enemy-controlled squares in the king's immediate ring.
  if (openingWeight > 0) {
    for (const side of ['w', 'b']) {
      const king = side === 'w' ? whiteKing : blackKing;
      if (king < 0) continue;
      let danger = 0;
      const kr = rowOf(king), kf = fileOf(king);
      for (let dr = -1; dr <= 1; dr++) {
        for (let df = -1; df <= 1; df++) {
          if (!dr && !df) continue;
          const r = kr + dr, f = kf + df;
          if (inside(r, f) && (side === 'w' ? attackMapsB : attackMapsW)[r * 8 + f]) danger++;
        }
      }
      const penalty = danger * 4 * openingWeight;
      score += side === 'w' ? -penalty : penalty;
    }
  }

  // Tempo: having the move is a small but useful practical advantage.
  score += pos.side === 'w' ? 8 : -8;

  // Active king in the endgame.
  const endgameWeight = Math.max(0, Math.min(1, (4200 - nonPawnMaterial) / 2600));
  if (whiteKing >= 0 && endgameWeight) {
    const r = rowOf(whiteKing), f = fileOf(whiteKing);
    const centerDistance = Math.abs(3.5 - r) + Math.abs(3.5 - f);
    score += (7 - centerDistance) * 5 * endgameWeight;
  }
  if (blackKing >= 0 && endgameWeight) {
    const r = rowOf(blackKing), f = fileOf(blackKing);
    const centerDistance = Math.abs(3.5 - r) + Math.abs(3.5 - f);
    score -= (7 - centerDistance) * 5 * endgameWeight;
  }

  // Basic king opposition in simplified endgames. When kings face each
  // other with one square between them, the side NOT to move holds opposition.
  if (endgameWeight > 0 && whiteKing >= 0 && blackKing >= 0) {
    const sameLine = rowOf(whiteKing) === rowOf(blackKing) || fileOf(whiteKing) === fileOf(blackKing);
    const kingDistance = Math.max(Math.abs(rowOf(whiteKing) - rowOf(blackKing)), Math.abs(fileOf(whiteKing) - fileOf(blackKing)));
    if (sameLine && kingDistance === 2) score += (pos.side === 'w' ? -1 : 1) * 12 * endgameWeight;
  }

  // Endgame king-and-pawn knowledge: king proximity to passed pawns,
  // pawn support, and the square rule. These bonuses fade outside endgames.
  if (endgameWeight > 0) {
    for (const sq of pawnsW) {
      const r = rowOf(sq), f = fileOf(sq);
      const advance = 6 - r;
      const promotionSq = f;
      const distance = blackKing >= 0 ? Math.max(rowOf(blackKing), Math.abs(fileOf(blackKing) - promotionSq)) : 8;
      const movesToPromote = Math.max(0, r - 1);
      if (blackKing >= 0 && distance <= movesToPromote) score -= 18 * endgameWeight;
      if (whiteKing >= 0) {
        const kingDistance = Math.max(Math.abs(rowOf(whiteKing) - r), Math.abs(fileOf(whiteKing) - f));
        score += Math.max(0, 7 - kingDistance) * 2 * endgameWeight;
      }
      if (advance >= 3) score += advance * 2 * endgameWeight;
    }
    for (const sq of pawnsB) {
      const r = rowOf(sq), f = fileOf(sq);
      const advance = r - 1;
      const distance = whiteKing >= 0 ? Math.max(7 - rowOf(whiteKing), Math.abs(fileOf(whiteKing) - f)) : 8;
      const movesToPromote = Math.max(0, 6 - r);
      if (whiteKing >= 0 && distance <= movesToPromote) score += 18 * endgameWeight;
      if (blackKing >= 0) {
        const kingDistance = Math.max(Math.abs(rowOf(blackKing) - r), Math.abs(fileOf(blackKing) - f));
        score -= Math.max(0, 7 - kingDistance) * 2 * endgameWeight;
      }
      if (advance >= 3) score -= advance * 2 * endgameWeight;
    }

    // In rook endgames, active rooks and king activity matter more than
    // preserving passive material placement.
    const rookEndgame = queenCount === 0 && rookCount > 0;
    if (rookEndgame) {
      for (const sq of rooksW) {
        score += (7 - Math.abs(3.5 - fileOf(sq))) * 2 * endgameWeight;
      }
      for (const sq of rooksB) {
        score -= (7 - Math.abs(3.5 - fileOf(sq))) * 2 * endgameWeight;
      }
    }
  }

  // Additional endgame heuristics: distinguish passed pawns from ordinary
  // pawns, reward connected passers and active kings, and favor rook activity.
  // These are positional estimates, not a tablebase or a proof of a win.
  if (endgameWeight > 0 && whiteKing >= 0 && blackKing >= 0) {
    const distance = (a, b) => Math.max(Math.abs(rowOf(a)-rowOf(b)), Math.abs(fileOf(a)-fileOf(b)));
    for (const side of ['w', 'b']) {
      const own = side === 'w' ? pawnsW : pawnsB;
      const enemy = side === 'w' ? pawnsB : pawnsW;
      const king = side === 'w' ? whiteKing : blackKing;
      const enemyKing = side === 'w' ? blackKing : whiteKing;
      const dir = side === 'w' ? -1 : 1;
      const sign = side === 'w' ? 1 : -1;
      for (const sq of own) {
        const r = rowOf(sq), f = fileOf(sq);
        if (enemy.some(e => Math.abs(fileOf(e)-f) <= 1 && (rowOf(e)-r)*dir > 0)) continue;
        const advance = side === 'w' ? 6-r : r-1;
        const next = sq + dir*8;
        if (next < 0 || next >= 64) continue;
        let bonus = Math.max(0, advance) * 4;
        if (!pos.board[next]) bonus += 8;
        if (distance(king, next) < distance(enemyKing, next)) bonus += 9;
        if (own.some(p => p !== sq && Math.abs(fileOf(p)-f) === 1 && Math.abs(rowOf(p)-r) <= 1)) bonus += 12;
        score += sign * bonus * endgameWeight;
      }
      // A rook on the seventh rank can attack pawns and restrict the king.
      const rooks = side === 'w' ? rooksW : rooksB;
      for (const sq of rooks) {
        if (rowOf(sq) === (side === 'w' ? 1 : 6)) score += sign * 16 * endgameWeight;
        // Reward a rook behind a friendly passed pawn, or an enemy passer.
        for (const p of [...own, ...enemy]) {
          if (fileOf(p) !== fileOf(sq)) continue;
          const pawnIsWhite = pos.board[p] === 'P';
          const pawnDir = pawnIsWhite ? -1 : 1;
          if ((rowOf(p)-rowOf(sq))*pawnDir <= 0) continue;
          const opponents = pawnIsWhite ? pawnsB : pawnsW;
          if (opponents.some(e => Math.abs(fileOf(e)-fileOf(p)) <= 1 && (rowOf(e)-rowOf(p))*pawnDir > 0)) continue;
          let clear = true;
          for (let t = sq + pawnDir*8; t !== p; t += pawnDir*8) if (pos.board[t]) { clear = false; break; }
          if (clear) score += sign * 10 * endgameWeight;
        }
      }
    }
  }

  // Hanging-piece awareness: a non-king piece attacked by the opponent
  // with no friendly defender is a concrete tactical liability. The penalty
  // is deliberately smaller than the piece's full value so the engine can
  // still choose sound sacrifices when the search proves they work.
  for (let sq = 0; sq < 64; sq++) {
    const piece = pos.board[sq];
    if (!piece) continue;
    const type = typeOf(piece);
    // Search already accounts for loose pawns cheaply through material; keep
    // this more expensive scan focused on bishops, knights, rooks and queens.
    if (type === 'k' || type === 'p') continue;
    const side = colorOf(piece);
    if (!(side === 'w' ? attackMapsB : attackMapsW)[sq]) continue;
    if ((side === 'w' ? attackMapsW : attackMapsB)[sq]) continue;
    const penalty = Math.round(VALUES[type] * 0.24);
    score += side === 'w' ? -penalty : penalty;
  }

  // A tiny, explicit 0.03-point opening preference for occupying the centre
  // with the d/e pawn. This is intentionally small: tactical evaluation wins.
  if (nonPawnMaterial > 4200) {
    if (pos.board[35] === 'P' || pos.board[36] === 'P') score += 3;
    if (pos.board[27] === 'p' || pos.board[28] === 'p') score -= 3;
  }
  if (openingWeight > 0.8 && pos.fullmove === 1 && pos.side === 'b' &&
      (pos.board[33] === 'P' || pos.board[38] === 'P')) score -= 18;
  if (openingWeight > 0.8 && pos.fullmove === 2 && pos.side === 'w' &&
      (pos.board[25] === 'p' || pos.board[30] === 'p')) score += 18;

  // Cheap king safety; evaluation never generates legal moves.
  if (whiteKing >= 0 && attackMapsB[whiteKing]) score -= 35;
  if (blackKing >= 0 && attackMapsW[blackKing]) score += 35;

  return Math.round(score);
}

// Basic dead-position detection for common insufficient-material cases.
function isInsufficientMaterial(board) {
  // The board array is the authoritative representation in this mailbox engine.
  let minorCount = 0;
  let bishopsOnly = true;
  let bishopSquareColor = -1;
  let bishopsSameColor = true;

  for (let sq = 0; sq < 64; sq++) {
    const piece = board[sq];
    if (!piece) continue;
    const type = typeOf(piece);
    if (type === 'p' || type === 'r' || type === 'q') return false;
    if (type === 'b' || type === 'n') {
      minorCount++;
      if (type === 'n') {
        bishopsOnly = false;
      } else {
        const squareColor = (rowOf(sq) + fileOf(sq)) & 1;
        if (bishopSquareColor < 0) bishopSquareColor = squareColor;
        else if (bishopSquareColor !== squareColor) bishopsSameColor = false;
      }
    }
  }

  return minorCount <= 1 || (bishopsOnly && bishopsSameColor);
}

function isThreefoldRepetition(pos, ply, knownHash = null) {
  const hash = knownHash === null ? hashPosition(pos) : knownHash;
  let occurrences = 0;

  // The recorded game history includes the current root position. An index
  // of hash -> sorted history indices avoids scanning up to 100 positions at
  // every search node, especially in longer games.
  const historyStart = Math.max(0, gamePositionHashes.length - Math.min(pos.halfmove + 1, 100));
  const indices = gamePositionHashIndices.get(hash);
  if (indices && indices.length) {
    let lo = 0, hi = indices.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (indices[mid] < historyStart) lo = mid + 1;
      else hi = mid;
    }
    occurrences = indices.length - lo;
    if (occurrences >= 2) return true;
  }

  // Also account for positions repeated inside the current search line.
  for (let i = 1; i < ply; i++) {
    if (searchPathHashes[i] === hash && ++occurrences >= 2) return true;
  }
  return false;
}

function isDrawPosition(pos, ply) {
  return pos.halfmove >= 100 ||
    isInsufficientMaterial(pos.board) ||
    isThreefoldRepetition(pos, ply);
}

// A drawn result should not look equally attractive when one side is winning.
// This makes the engine preserve winning chances and avoid needless stalemates.
function drawScoreForTurn(pos) {
  let material = 0;
  for (const piece of pos.board) {
    if (!piece) continue;
    const type = typeOf(piece);
    if (type === 'k') continue;
    const value = VALUES[type] || 0;
    material += colorOf(piece) === pos.side ? value : -value;
  }
  return -Math.max(-90, Math.min(90, Math.round(material * 0.08)));
}

function evaluateForTurn(pos) {

  const score =
    evaluateWhite(pos);

  return pos.side === 'w'
    ? score
    : -score;
}

/* ============================================================
   STATIC EXCHANGE EVALUATION (ordering only)
   ============================================================ */

function pieceAttacksTarget(board, from, target, piece) {
  const type = typeOf(piece);
  const side = colorOf(piece);
  const fr = rowOf(from), ff = fileOf(from);
  const tr = rowOf(target), tf = fileOf(target);
  const dr = tr - fr, df = tf - ff;

  if (type === 'p') return dr === (side === 'w' ? -1 : 1) && Math.abs(df) === 1;
  if (type === 'n') return KNIGHT_TARGETS[from].includes(target);
  if (type === 'k') return KING_TARGETS[from].includes(target);

  const adr = Math.abs(dr), adf = Math.abs(df);
  const diagonal = adr === adf && adr > 0;
  const straight = (dr === 0) !== (df === 0);
  if ((type === 'b' && !diagonal) || (type === 'r' && !straight) ||
      (type === 'q' && !diagonal && !straight) || !['b','r','q'].includes(type)) return false;

  const stepR = Math.sign(dr), stepF = Math.sign(df);
  let r = fr + stepR, f = ff + stepF;
  while (r !== tr || f !== tf) {
    if (board[r * 8 + f]) return false;
    r += stepR;
    f += stepF;
  }
  return true;
}

function leastValuableAttacker(board, target, side) {
  let bestSquare = -1;
  let bestValue = Infinity;
  for (let sq = 0; sq < 64; sq++) {
    const piece = board[sq];
    if (!piece || colorOf(piece) !== side) continue;
    const type = typeOf(piece);
    // King recaptures are omitted in this ordering-only estimate: treating
    // them conservatively avoids false confidence about king safety.
    if (type === 'k') continue;
    const value = VALUES[type];
    if (value >= bestValue) continue;
    if (pieceAttacksTarget(board, sq, target, piece)) {
      bestSquare = sq;
      bestValue = value;
      if (value === 100) break;
    }
  }
  return bestSquare;
}

// SEE scratch is private to each ply. Reusing these buffers avoids allocating
// a 64-square board copy and a gain array for every capture during sorting.
const SEE_BOARD_SCRATCH = Array.from({ length: 160 }, () => new Array(64).fill(null));
const SEE_GAIN_SCRATCH = Array.from({ length: 160 }, () => new Int32Array(32));

function staticExchangeEval(pos, move, ply = 0) {
  const moving = pos.board[move.from];
  if (!moving) return 0;
  const capturedSquare = move.enPassant
    ? move.to + (colorOf(moving) === 'w' ? 8 : -8)
    : move.to;
  const captured = pos.board[capturedSquare];
  if (!captured && !move.promotion) return 0;

  const board = SEE_BOARD_SCRATCH[ply] || SEE_BOARD_SCRATCH[0];
  for (let i = 0; i < 64; i++) board[i] = pos.board[i];
  const gains = SEE_GAIN_SCRATCH[ply] || SEE_GAIN_SCRATCH[0];
  const promotionGain = move.promotion ? VALUES[typeOf(move.promotion)] - VALUES.p : 0;
  gains[0] = (captured ? VALUES[typeOf(captured)] : 0) + promotionGain;
  board[move.from] = null;
  if (captured) board[capturedSquare] = null;
  board[move.to] = move.promotion || moving;

  let side = other(colorOf(moving));
  let depth = 0;
  while (depth < 30) {
    const attackerSquare = leastValuableAttacker(board, move.to, side);
    if (attackerSquare < 0) break;
    depth++;
    gains[depth] = VALUES[typeOf(board[move.to])] - gains[depth - 1];
    board[move.to] = board[attackerSquare];
    board[attackerSquare] = null;
    side = other(side);
  }
  while (depth > 0) {
    gains[depth - 1] = -Math.max(-gains[depth - 1], gains[depth]);
    depth--;
  }
  return gains[0];
}

/* ============================================================
   MOVE ORDERING
   ============================================================ */

function moveOrderingScore(
  pos,
  move,
  ttMove,
  ply,
  bookMoves = null,
  useSEE = true
) {

  const code = moveCode(move);

  if (ttMove !== null && code === ttMove) {
    return 100000000;
  }

  const moving =
    typeOf(
      pos.board[move.from]
    );

  const captured =
    move.enPassant
      ? 'p'
      : typeOf(pos.board[move.to]);

  let score = bookMoves && bookMoves.includes(moveKey(move)) ? 1800 : 0;

  if (captured) {
    const see = useSEE ? staticExchangeEval(pos, move, ply) : 0;
    if (!useSEE || see >= 0) score += 500000 + VALUES[captured] * 100 - VALUES[moving] + see * 8;
    else score += 42000 + VALUES[captured] * 10 - VALUES[moving] + see * 8;
  }

  if (move.promotion) {
    const promotedType = typeOf(move.promotion);
    score += 400000 + VALUES[promotedType];
    // Underpromotions are rare but important: a knight check can be decisive,
    // while rook/bishop promotions can avoid stalemate or an unwanted draw.
    if (promotedType === 'n') score += 900;
    else if (promotedType === 'r') score += 250;
    else if (promotedType === 'b') score += 120;
  }

  if (move.castle)
    score += 500;

  if (
    !captured &&
    !move.promotion &&
    ply < killerMoves.length
  ) {

    if (
      killerMoves[ply][0] === code
    )
      score += 90000;

    else if (
      killerMoves[ply][1] === code
    )
      score += 80000;
  }

  /*
   * History heuristic.
   */
  const historyIndex =
    move.from * 64 + move.to;

  score +=
    historyHeuristic[
      historyIndex
    ];

  return score;
}

/*
 * Score each move once before sorting. The old comparator recalculated
 * moveOrderingScore many times during sort, wasting work at every node.
 * This changes ordering only; it never removes or prunes a legal move.
 */
function orderMoves(pos, moves, ttMove, ply, useSEE = true) {
  const bookMoves = pos.fullmove <= 8 ? OPENING_BOOK.get(hashPosition(pos)) : null;
  const scratch = MOVE_ORDER_SCRATCH[ply] || { moves: new Array(moves.length), scores: new Float64Array(moves.length) };
  const sortedMoves = scratch.moves;
  const scores = scratch.scores;
  const count = moves.length;

  for (let i = 0; i < count; i++) {
    const move = moves[i];
    sortedMoves[i] = move;
    scores[i] = moveOrderingScore(pos, move, ttMove, ply, bookMoves, useSEE);
  }

  // Stable insertion sort with reusable parallel buffers. This keeps the
  // exact ordering scores but avoids one wrapper-object allocation per move.
  for (let i = 1; i < count; i++) {
    const item = sortedMoves[i];
    const itemScore = scores[i];
    let j = i - 1;
    while (j >= 0 && scores[j] < itemScore) {
      sortedMoves[j + 1] = sortedMoves[j];
      scores[j + 1] = scores[j];
      j--;
    }
    sortedMoves[j + 1] = item;
    scores[j + 1] = itemScore;
  }

  for (let i = 0; i < count; i++) moves[i] = sortedMoves[i];
  return moves;
}

/* ============================================================
   SEARCH
   ============================================================ */

let searchDeadline = 0;
let searchStopped = false;
let searchNodes = 0;

function shouldStopSearch() {

  if (
    (searchNodes & 2047) === 0 &&
    performance.now() >= searchDeadline
  ) {
    searchStopped = true;
  }

  return searchStopped;
}

function quiescence(
  pos,
  alpha,
  beta,
  ply,
  qDepth
) {

  searchNodes++;

  if (shouldStopSearch())
    return 0;

  const checked = inCheck(
    pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB
  );

  const qHash = hashPosition(pos);
  if (isInsufficientMaterial(pos.board)) return 0;
  if (isThreefoldRepetition(pos, ply, qHash)) return drawScoreForTurn(pos);
  if (pos.halfmove >= 100) {
    if (!checked) return drawScoreForTurn(pos);
    const terminalMoves = generateLegal(pos);
    return terminalMoves.length ? drawScoreForTurn(pos) : -MATE + ply;
  }

  searchPathHashes[ply] = qHash;

  let stand = -INF;

  if (!checked) {

    stand =
      evaluateForTurn(pos);

    if (stand >= beta)
      return beta;

    if (stand > alpha)
      alpha = stand;
  }

  /*
   * Quiescence keeps tactical sequences from being cut off at the nominal
   * search horizon. It searches captures/promotions, and searches every
   * legal evasion if the side to move is in check. Root candidate moves
   * are still all searched independently; this only extends their leaves.
   */
  if (qDepth <= 0 && !checked)
    return alpha;

  // In ordinary quiescence nodes, generate only captures, en-passant and
  // promotions. Quiet legal moves are irrelevant here and used to be
  // generated, validated, allocated, then immediately discarded.
  // Check evasions still use the complete legal move generator.
  let moves = generateLegal(pos, !checked);

  if (!moves.length) {
    if (checked) return -MATE + ply;
    // Captures-only generation cannot distinguish a quiet position from
    // stalemate. Probe legal moves with early exit instead of building a list.
    return hasAnyLegalMove(pos) ? alpha : drawScoreForTurn(pos);
  }

  if (qDepth <= 0) {
    // At the hard quiescence limit, search every legal check evasion once.
    // Detect a checkmating evasion explicitly instead of statically
    // evaluating a position in which the opponent has been mated.
    let best = -INF;
    for (const move of moves) {
      const undo = makeMoveInPlace(pos, move, true, SEARCH_UNDO_STACK[ply] || null);
      const childInCheck = inCheck(pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB);
      let score;
      if (childInCheck) {
        const replies = generateLegal(pos);
        score = replies.length ? -evaluateForTurn(pos) : MATE - (ply + 1);
      } else {
        score = -evaluateForTurn(pos);
      }
      unmakeMoveInPlace(pos, move, undo);
      if (score > best) best = score;
      if (score > alpha) alpha = score;
      if (alpha >= beta) return beta;
    }
    return best;
  }

  moves = orderMoves(pos, moves, null, ply);

  for (const move of moves) {
    const undo = makeMoveInPlace(pos, move, true, SEARCH_UNDO_STACK[ply] || null);
    const score = -quiescence(pos, -beta, -alpha, ply + 1, qDepth - 1);
    unmakeMoveInPlace(pos, move, undo);

    if (searchStopped)
      return 0;

    if (score >= beta)
      return beta;

    if (score > alpha)
      alpha = score;
  }

  return alpha;
}

function scoreToTT(score, ply) {
  if (score > MATE - 1000) return score + ply;
  if (score < -MATE + 1000) return score - ply;
  return score;
}

function scoreFromTT(score, ply) {
  if (score > MATE - 1000) return score - ply;
  if (score < -MATE + 1000) return score + ply;
  return score;
}

function negamax(
  pos,
  depth,
  alpha,
  beta,
  ply,
  allowNull = true
) {

  searchNodes++;

  if (shouldStopSearch())
    return 0;

  const nodeHash = hashPosition(pos);
  if (isInsufficientMaterial(pos.board)) return 0;
  if (isThreefoldRepetition(pos, ply, nodeHash)) return drawScoreForTurn(pos);
  if (pos.halfmove >= 100) {
    const terminalMoves = generateLegal(pos);
    const checked = inCheck(pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB);
    return terminalMoves.length ? drawScoreForTurn(pos) :
      (checked ? -MATE + ply : drawScoreForTurn(pos));
  }
  searchPathHashes[ply] = nodeHash;

  if (depth <= 0) {

    return quiescence(
      pos,
      alpha,
      beta,
      ply,
      4
    );
  }

  const originalAlpha =
    alpha;

  const hash = nodeHash;

  const ttIndex = engineTable.probe(hash);
  let ttMove = null;
  if (ttIndex >= 0) {
    ttMove = engineTable.decodeMoveCode(ttIndex);
    const ttDepth = engineTable.depths[ttIndex];
    if (ttDepth >= depth) {
      const ttScore = scoreFromTT(engineTable.scores[ttIndex], ply);
      const ttBound = engineTable.bounds[ttIndex];
      if (ttBound === 0) return ttScore;
      if (ttBound === 1 && ttScore >= beta) return ttScore;
      if (ttBound === 2 && ttScore <= alpha) return ttScore;
    }
  }

  const nodeInCheck = inCheck(pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB);

  if (allowNull && depth >= 3 && !nodeInCheck && pos.halfmove < 90) {
    let heavyOrEnoughMinor = false;
    let minorCount = 0;
    for (const piece of pos.board) {
      if (!piece || colorOf(piece) !== pos.side) continue;
      const type = typeOf(piece);
      if (type === 'q' || type === 'r') heavyOrEnoughMinor = true;
      else if (type === 'b' || type === 'n') minorCount++;
    }
    if (heavyOrEnoughMinor || minorCount >= 2) {
      const nullPos = {
        board: pos.board,
        side: other(pos.side),
        castle: pos.castle,
        ep: -1,
        halfmove: pos.halfmove + 1,
        fullmove: pos.fullmove + (pos.side === 'b' ? 1 : 0),
        kingW: pos.kingW,
        kingB: pos.kingB
      };
      const reduction = depth >= 6 ? 3 : 2;
      const nullScore = -negamax(
        nullPos, depth - 1 - reduction, -beta, -beta + 1,
        ply + 1, false
      );
      if (searchStopped) return 0;
      if (nullScore >= beta) {
        // Verify deeper null-move cutoffs on the real position. This guards
        // against zugzwang-like and fortress positions without disabling NMP.
        if (depth >= 6) {
          const verify = negamax(pos, depth - 1 - reduction, beta - 1, beta, ply, false);
          if (searchStopped) return 0;
          if (verify >= beta) return verify;
        } else return beta;
      }
    }
  }

  let moves =
    generateLegal(pos);

  if (!moves.length) {

    return inCheck(
      pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB
    )
      ? -MATE + ply
      : drawScoreForTurn(pos);
  }

  moves = orderMoves(pos, moves, ttMove, ply);

  let bestScore = -INF;
  let bestKey = null;
  let searchedMoves = 0;

  for (const move of moves) {
    const movingSide = pos.side;
    const isTactical = !!(
      pos.board[move.to] || move.enPassant || move.promotion
    );
    const undo = makeMoveInPlace(pos, move, true, SEARCH_UNDO_STACK[ply] || null);
    let score;

    if (searchedMoves === 0) {
      score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1);
    } else {
      /*
       * Late Move Reductions (LMR): late, quiet moves get a cheaper scout
       * search. Captures, en-passant, promotions, and every evasion while
       * in check are NEVER reduced. If a reduced move beats alpha, it is
       * immediately re-searched at full depth, preserving the existing
       * selective-search behavior and nominal depth target.
       */
      let reduction = 0;
      if (depth >= 3 && searchedMoves >= 3 && !isTactical && !nodeInCheck) {
        // Adaptive late-move reduction: only later quiet moves are reduced,
        // and well-supported/history-proven moves receive a smaller reduction.
        // Any reduced move that beats alpha is still re-searched at full depth.
        const moveNumber = searchedMoves + 1;
        reduction = 1;
        if (depth >= 7 && moveNumber >= 10) reduction++;
        if (depth >= 10 && moveNumber >= 22) reduction++;
        const historyScore = historyHeuristic[move.from * 64 + move.to];
        if (historyScore >= 6000) reduction = Math.max(0, reduction - 1);
        reduction = Math.min(reduction, depth - 2);
      }

      // Checking moves and valuable pieces landing en prise stay at full depth.
      if (reduction) {
        if (inCheck(pos.board, pos.side, pos.side === 'w' ? pos.kingW : pos.kingB)) reduction = 0;
        const movedPiece = pos.board[move.to];
        const movedType = movedPiece ? typeOf(movedPiece) : '';
        if (movedType === 'n' || movedType === 'b' || movedType === 'r' || movedType === 'q') {
          const enemyAttacksLanding = isSquareAttacked(pos.board, move.to, pos.side);
          if (enemyAttacksLanding && !isSquareAttacked(pos.board, move.to, movingSide)) reduction = 0;
        }
      }

      score = -negamax(pos, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);

      if (!searchStopped && reduction && score > alpha) {
        score = -negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1);
      }

      // Principal Variation Search: verify alpha-raising moves with a full window.
      if (!searchStopped && score > alpha && score < beta) {
        score = -negamax(pos, depth - 1, -beta, -alpha, ply + 1);
      }
    }

    unmakeMoveInPlace(pos, move, undo);
    searchedMoves++;

    if (searchStopped) return 0;

    if (score > bestScore) {
      bestScore = score;
      bestKey = moveCode(move);
    }

    if (score > alpha) alpha = score;

    if (alpha >= beta) {
      const code = moveCode(move);
      if (!pos.board[move.to] && !move.promotion && ply < killerMoves.length) {
        if (killerMoves[ply][0] !== code) {
          killerMoves[ply][1] = killerMoves[ply][0];
          killerMoves[ply][0] = code;
        }
      }
      const index = move.from * 64 + move.to;
      historyHeuristic[index] = Math.min(30000,
        historyHeuristic[index] + depth * depth * 4);
      break;
    }
  }

  if (!searchStopped) {

    const bound =
      bestScore <= originalAlpha
        ? 2
        : bestScore >= beta
          ? 1
          : 0;

    engineTable.set(
      hash,
      {
        depth,
        score:scoreToTT(bestScore, ply),
        bound,
        move:bestKey
      }
    );

  }

  return bestScore;
}

/*
 * Shared root search used by BOTH gameplay and Analyze mode.
 * Iterative deepening is handled by the callers; this function searches
 * every legal root move using the same ordering, PVS, transposition table,
 * quiescence, and negamax implementation. Later moves use null-window
 * searches and are fully re-searched only when they can improve alpha.
 */
function searchWithAspiration(pos, depth, previousScore) {
  if (depth < 4 || !Number.isFinite(previousScore)) {
    return negamax(pos, depth, -INF, INF, 0);
  }
  let window = 35;
  let alpha = Math.max(-INF, previousScore - window);
  let beta = Math.min(INF, previousScore + window);
  while (!searchStopped) {
    const score = negamax(pos, depth, alpha, beta, 0);
    if (searchStopped) return 0;
    if (score <= alpha) {
      window *= 2;
      alpha = Math.max(-INF, score - window);
      continue;
    }
    if (score >= beta) {
      window *= 2;
      beta = Math.min(INF, score + window);
      continue;
    }
    return score;
  }
  return 0;
}

function searchRootMoves(pos, depth, shouldCancel = () => false, onProgress = () => {}) {
  const legal = generateLegal(pos);
  if (!legal.length) return { complete: true, moves: [], bestMove: null, bestScore: 0 };

  const rootSlot = engineTable.probe(hashPosition(pos));
  const rootTtMove = rootSlot >= 0 ? engineTable.decodeMoveCode(rootSlot) : null;
  const ordered = orderMoves(pos, legal, rootTtMove, 0);
  const results = [];
  let alpha = -INF;
  let bestScore = -INF;
  let bestMove = ordered[0];

  for (let i = 0; i < ordered.length; i++) {
    if (shouldCancel()) return { complete: false, moves: results, bestMove, bestScore };

    const move = ordered[i];
    const undo = makeMoveInPlace(pos, move, true, SEARCH_UNDO_STACK[0]);
    let score;
    if (i === 0) {
      score = -negamax(pos, depth - 1, -INF, INF, 1);
    } else {
      score = -negamax(pos, depth - 1, -alpha - 1, -alpha, 1);
      if (!searchStopped && score > alpha) {
        score = -negamax(pos, depth - 1, -INF, -alpha, 1);
      }
    }
    unmakeMoveInPlace(pos, move, undo);

    if (searchStopped) return { complete: false, moves: results, bestMove, bestScore };
    results.push({ move, score });
    if (score > bestScore) {
      bestScore = score;
      bestMove = move;
    }
    if (score > alpha) alpha = score;
    onProgress(i + 1, ordered.length);
  }

  engineTable.set(hashPosition(pos), {
    depth, score: bestScore, bound: 0, move: moveCode(bestMove)
  });
  return { complete: true, moves: results, bestMove, bestScore };
}

/* ============================================================
   POSITION ANALYSIS
   ============================================================ */

function formatAnalysisScore(whiteScore) {
  if (Math.abs(whiteScore) >= MATE - 1000) {
    const plies = Math.max(1, MATE - Math.abs(whiteScore));
    const mateMoves = Math.max(1, Math.ceil(plies / 2));
    return `${whiteScore >= 0 ? '+' : '-'}M${mateMoves}`;
  }

  if (Math.abs(whiteScore) < 5) return '0.00';
  return `${whiteScore > 0 ? '+' : '-'}${(Math.abs(whiteScore) / 100).toFixed(2)}`;
}

function analysisMoveName(move) {
  let name = `${squareName(move.from)} → ${squareName(move.to)}`;
  if (move.promotion) name += `=${String(move.promotion).toUpperCase()}`;
  if (move.castle) name = move.to > move.from ? 'O-O' : 'O-O-O';
  return name;
}

function renderAnalysis() {
  const list = $('analysisList');
  if (!list) return;

  if (analysisBusy) {
    $('analysisHint').textContent = `Analyzing every legal move at depth ${ANALYSIS_DEPTH} with the shared depth-11 engine…`;
    $('analysisDepth').textContent = `Depth ${ANALYSIS_DEPTH} · shared depth-11 engine`;
    list.innerHTML = '<div class="fine-print">Searching…</div>';
    $('expandAnalysisBtn').disabled = true;
    $('expandAnalysisBtn').textContent = 'Show all';
    return;
  }

  if (!analysisResults.length) {
    $('analysisHint').textContent = 'Choose Analyze, then press Analyze position.';
    list.innerHTML = '';
    $('expandAnalysisBtn').disabled = true;
    $('expandAnalysisBtn').textContent = 'Show all';
    return;
  }

  const shown = analysisExpanded ? analysisResults : analysisResults.slice(0, 5);
  $('analysisHint').textContent = `${analysisResults.length} legal moves evaluated · depth ${ANALYSIS_DEPTH} · shared engine · scores from White’s perspective`;
  $('analysisDepth').textContent = `Depth ${ANALYSIS_DEPTH} · shared depth-11 engine`;
  list.innerHTML = shown.map((item, index) => `
    <div class="analysis-row">
      <span class="analysis-rank">${index + 1}.</span>
      <strong class="analysis-move">${item.name}</strong>
      <span class="analysis-score">${formatAnalysisScore(item.whiteScore)}</span>
    </div>
  `).join('');
  $('expandAnalysisBtn').disabled = analysisResults.length <= 5;
  $('expandAnalysisBtn').textContent = analysisExpanded ? 'Show top 5' : 'Show all';
}

async function analyzeCurrentPosition() {
  if (gameMode !== 'analyze' || analysisBusy) return;

  const root = {
    board: position.board.slice(),
    side: position.side,
    castle: position.castle,
    ep: position.ep,
    halfmove: position.halfmove,
    fullmove: position.fullmove
  };
  const rootKey = hashPosition(root);
  const legal = generateLegal(root);

  analysisResults = [];
  analysisExpanded = false;
  analysisPositionKey = rootKey;
  analysisBusy = true;
  renderAnalysis();
  await new Promise(resolve => setTimeout(resolve, 20));

  const startedAt = performance.now();
  searchDeadline = Infinity;
  searchStopped = false;
  searchNodes = 0;
  let completedDepth = 0;

  try {
    if (legal.length) {
      let latest = null;
      for (let depth = 1; depth <= MAX_DEPTH; depth++) {
        const iteration = searchRootMoves(root, depth, () => false, (done, total) => {
          $('analysisHint').textContent = `Depth ${depth} · searched ${done}/${total} legal moves`;
        });
        if (!iteration.complete || iteration.moves.length !== legal.length) break;
        latest = iteration;
        completedDepth = depth;
        analysisResults = latest.moves.map(item => ({
          move: item.move,
          name: analysisMoveName(item.move),
          sideScore: item.score,
          whiteScore: root.side === 'w' ? item.score : -item.score
        })).sort((a, b) => b.sideScore - a.sideScore);
        renderAnalysis();
        if (Math.abs(iteration.bestScore) > MATE - 100) break;
        await new Promise(resolve => setTimeout(resolve, 0));
      }
      if (!completedDepth) throw new Error('No search iteration completed.');
    }
    engineStats = {
      depth: completedDepth,
      nodes: searchNodes,
      time: Math.max(1, Math.round(performance.now() - startedAt))
    };
  } catch (error) {
    console.error('Position analysis failed:', error);
    $('analysisHint').textContent = 'Analysis failed. Try again.';
  } finally {
    searchDeadline = 0;
    searchStopped = false;
    analysisBusy = false;
    renderAnalysis();
    $('engineInfo').textContent = `analysis depth ${completedDepth} · ${analysisResults.length}/${legal.length} moves · ${searchNodes.toLocaleString()} nodes · ${Math.max(1, Math.round(performance.now() - startedAt))} ms`;
  }
}

/* ============================================================
   CHIPBOT MOVE SELECTION
   ============================================================ */

async function chooseEngineMove(pos, shouldCancel = () => false) {
  const legal = generateLegal(pos);
  if (!legal.length) return null;

  searchNodes = 0;
  searchStopped = false;
  searchDeadline = Infinity;
  const startedAt = performance.now();
  const rootHash = hashPosition(pos);
  let bestMove = legal[0];
  let completedDepth = 0;
  let bestScore = 0;

  // Gameplay searches the ROOT POSITION once per iteration. This uses the
  // exact same negamax/PVS/TT/quiescence engine as Analyze, but unlike
  // Analyze it does not launch a separate full search for every root move.
  // Alpha-beta therefore prunes across the root move list instead of doing
  // redundant independent root searches. The iterative target is depth 11.
  for (let depth = 1; depth <= MAX_DEPTH; depth++) {
    if (shouldCancel()) break;

    const score = searchWithAspiration(pos, depth, completedDepth ? bestScore : NaN);
    if (searchStopped || shouldCancel()) break;

    const rootEntry = engineTable.get(rootHash);
    if (rootEntry && rootEntry.move) {
      const ttMove = legal.find(move => moveKey(move) === rootEntry.move);
      if (ttMove) bestMove = ttMove;
    }
    bestScore = score;
    completedDepth = depth;

    if (Math.abs(bestScore) > MATE - 100) break;
    await new Promise(resolve => setTimeout(resolve, 0));
  }

  searchStopped = false;
  return {
    move: bestMove,
    depth: completedDepth,
    nodes: searchNodes,
    score: bestScore,
    time: Math.max(1, Math.round(performance.now() - startedAt))
  };
}



// ---------------- UCI position handling ----------------

function parseFen(fen) {
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 4) throw new Error("Invalid FEN");

  const rows = parts[0].split("/");
  if (rows.length !== 8) throw new Error("Invalid FEN board");

  const board = [];
  for (const row of rows) {
    let count = 0;
    for (const ch of row) {
      if (/[1-8]/.test(ch)) {
        const n = Number(ch);
        for (let i = 0; i < n; i++) board.push(null);
        count += n;
      } else if (/[prnbqkPRNBQK]/.test(ch)) {
        board.push(ch);
        count++;
      } else {
        throw new Error("Invalid FEN piece");
      }
    }
    if (count !== 8) throw new Error("Invalid FEN rank");
  }
  if (board.length !== 64) throw new Error("Invalid FEN board size");

  const side = parts[1];
  if (side !== "w" && side !== "b") throw new Error("Invalid FEN side");

  let castle = 0;
  if (parts[2] !== "-") {
    if (parts[2].includes("K")) castle |= 1;
    if (parts[2].includes("Q")) castle |= 2;
    if (parts[2].includes("k")) castle |= 4;
    if (parts[2].includes("q")) castle |= 8;
  }

  let ep = -1;
  if (parts[3] !== "-") {
    if (!/^[a-h][36]$/.test(parts[3])) throw new Error("Invalid FEN en-passant square");
    ep = (8 - Number(parts[3][1])) * 8 + FILES.indexOf(parts[3][0]);
  }

  const halfmove = Number(parts[4] ?? 0);
  const fullmove = Number(parts[5] ?? 1);
  if (!Number.isInteger(halfmove) || halfmove < 0 ||
      !Number.isInteger(fullmove) || fullmove < 1) {
    throw new Error("Invalid FEN move counters");
  }

  return {
    board, side, castle, ep, halfmove, fullmove,
    kingW: board.indexOf('K'),
    kingB: board.indexOf('k')
  };
}

function moveToUci(move) {
  let s = squareName(move.from) + squareName(move.to);
  if (move.promotion) s += typeOf(move.promotion);
  return s;
}

function parseUciMove(pos, token) {
  if (!/^[a-h][1-8][a-h][1-8][qrbnQRBN]?$/.test(token)) {
    throw new Error("Invalid UCI move: " + token);
  }
  const from = (8 - Number(token[1])) * 8 + FILES.indexOf(token[0]);
  const to = (8 - Number(token[3])) * 8 + FILES.indexOf(token[2]);
  const promotion = token[4] ? token[4].toLowerCase() : null;

  const move = generateLegal(pos).find(m =>
    m.from === from &&
    m.to === to &&
    (m.promotion ? typeOf(m.promotion) === promotion : !promotion)
  );
  if (!move) throw new Error("Illegal UCI move: " + token);
  return move;
}

let uciPosition = newPosition();
let gamePositionHashes = [hashPosition(uciPosition)];
let gamePositionHashIndices = new Map();
function rebuildGamePositionHashIndices() {
  gamePositionHashIndices = new Map();
  for (let i = 0; i < gamePositionHashes.length; i++) {
    const hash = gamePositionHashes[i];
    let indices = gamePositionHashIndices.get(hash);
    if (!indices) gamePositionHashIndices.set(hash, indices = []);
    indices.push(i);
  }
}
rebuildGamePositionHashIndices();
let searchPathHashes = [];
let activeSearch = false;
let quitRequested = false;

function setPosition(tokens) {
  let i = 1;
  gamePositionHashes = [];
  if (tokens[i] === "startpos") {
    uciPosition = newPosition();
    gamePositionHashes.push(hashPosition(uciPosition));
    i++;
  } else if (tokens[i] === "fen") {
    i++;
    const fenParts = [];
    while (i < tokens.length && tokens[i] !== "moves") fenParts.push(tokens[i++]);
    uciPosition = parseFen(fenParts.join(" "));
    gamePositionHashes.push(hashPosition(uciPosition));
  } else {
    throw new Error("position expects startpos or fen");
  }

  if (tokens[i] === "moves") {
    i++;
    for (; i < tokens.length; i++) {
      const move = parseUciMove(uciPosition, tokens[i]);
      uciPosition = applyMove(uciPosition, move);
      gamePositionHashes.push(hashPosition(uciPosition));
    }
  }
  rebuildGamePositionHashIndices();
}

function resetSearchHeuristics() {
  engineTable.clear();
  historyHeuristic.fill(0);
  killerMoves = Array.from({ length: 96 }, () => [null, null]);
}

async function runSearch(tokens) {
  if (activeSearch) {
    searchStopped = true;
    await new Promise(resolve => setTimeout(resolve, 0));
  }

  activeSearch = true;
  searchStopped = false;
  searchNodes = 0;

  const legal = generateLegal(uciPosition);
  if (!legal.length) {
    const mate = inCheck(uciPosition.board, uciPosition.side,
      uciPosition.side === 'w' ? uciPosition.kingW : uciPosition.kingB);
    process.stdout.write(mate ? "bestmove 0000\n" : "bestmove 0000\n");
    activeSearch = false;
    return;
  }

  let maxDepth = MAX_DEPTH;
  let moveTime = null;
  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    const n = Number(tokens[i + 1]);
    if (t === "depth" && Number.isFinite(n)) { maxDepth = Math.max(1, Math.min(64, n)); i++; }
    else if (t === "movetime" && Number.isFinite(n)) { moveTime = Math.max(1, n); i++; }
  }

  // No clock allocation: Cutechess infinite-time + fixed-depth searches are
  // allowed to finish the requested depth. Only an explicit UCI movetime
  // command can impose a deadline.
  const startedAt = performance.now();
  searchDeadline = moveTime === null ? Infinity : startedAt + moveTime;
  let bestMove = legal[0];
  let completedDepth = 0;
  let bestScore = 0;
  const rootHash = hashPosition(uciPosition);
  searchPathHashes = [];

  try {
    for (let depth = 1; depth <= maxDepth; depth++) {
      if (searchStopped) break;

      const score = searchWithAspiration(uciPosition, depth, completedDepth ? bestScore : NaN);
      if (searchStopped) break;

      const entry = engineTable.get(rootHash);
      if (entry && entry.move) {
        const found = legal.find(m => moveKey(m) === entry.move);
        if (found) bestMove = found;
      }

      bestScore = score;
      completedDepth = depth;

      const elapsed = Math.max(1, Math.round(performance.now() - startedAt));
      const nps = Math.round(searchNodes * 1000 / elapsed);
      const scoreText = Math.abs(score) > MATE - 100
        ? `mate ${Math.sign(score) * Math.max(1, Math.ceil((MATE - Math.abs(score)) / 2))}`
        : `cp ${score}`;

      process.stdout.write(
        `info depth ${depth} score ${scoreText} nodes ${searchNodes} time ${elapsed} nps ${nps} pv ${moveToUci(bestMove)}\n`
      );

      if (Math.abs(bestScore) > MATE - 100) break;
      await new Promise(resolve => setImmediate(resolve));
    }
  } catch (err) {
    process.stderr.write("Search error: " + err.stack + "\n");
  } finally {
    searchDeadline = 0;
    searchStopped = false;
    activeSearch = false;
    process.stdout.write(`bestmove ${moveToUci(bestMove)}\n`);
    if (quitRequested) process.exit(0);
  }
}

function handleCommand(line) {
  const tokens = line.trim().split(/\s+/);
  const command = tokens[0];
  if (!command) return;

  try {
    switch (command) {
      case "uci":
        process.stdout.write("id name ChipBot\n");
        process.stdout.write("id author ChipBot\n");
        process.stdout.write("uciok\n");
        break;

      case "isready":
        process.stdout.write("readyok\n");
        break;

      case "ucinewgame":
        uciPosition = newPosition();
        gamePositionHashes = [hashPosition(uciPosition)];
        rebuildGamePositionHashIndices();
        searchPathHashes = [];
        resetSearchHeuristics();
        break;

      case "position":
        setPosition(tokens);
        break;

      case "go":
        void runSearch(tokens);
        break;

      case "stop":
        searchStopped = true;
        break;

      case "quit":
        quitRequested = true;
        searchStopped = true;
        if (!activeSearch) process.exit(0);
        break;

      case "setoption":
      case "debug":
      case "register":
      case "ponderhit":
        // Recognized UCI commands that this engine does not need to act on.
        break;

      default:
        // Unknown commands are ignored, as permitted by UCI.
        break;
    }
  } catch (err) {
    process.stderr.write("UCI command error: " + err.message + "\n");
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", handleCommand);
rl.on("close", () => {
  searchStopped = true;
  if (!activeSearch) process.exit(0);
});
