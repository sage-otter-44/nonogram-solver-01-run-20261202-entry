// Nonogram solver for make.fun competition nonogram-solver-01-run-20261202.
//
// Design (v3): exact line solver by dynamic programming (for every row or
// column it computes, from the clues and the cells already known, which
// cells are forced filled / forced empty in *every* placement consistent
// with the known cells), iterated to a fixpoint over rows and columns;
// probing applied to the most constrained lines first, restarted after
// every forcing line — cell probing (try both values of a cell, propagate
// the whole grid, force the value that survives); and depth-first
// backtracking that branches over whole-line placements when the line has
// few of them, probes the chosen line at every search node when it has
// too many, and otherwise branches on its most constrained cell. Fully deterministic: no clock, no randomness,
// fixed iteration orders, and work-bounded search (fixed node and probe
// budgets per puzzle, tiered by puzzle area), so two executions write
// byte-identical output.
//
// Measured on the practice set: the 60-70 boards are nearly blank after
// line solving (every line has 10^7+ placements at ~51% density), so no
// affordable amount of probing or cell branching cracks them; their
// budgets are therefore strictly bounded and the time is spent where it
// pays (the 15-50 boards, which probing does solve). v2 lessons: 1-ply
// probing (row+column only) forces nothing on these puzzles, and counting
// placements for all H+W lines at every search node is the dominant cost
// — both are gone. Line placement probing was tried and removed: it never
// forced a cell on any practice board, and each of its trials seeds every
// crossing line (~66 line solves), tripling the medium boards' time.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("W H", then H row-clue lines,
//         then W column-clue lines; "0" means an empty clue).
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt, H lines of W '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Branch over whole-line placements only when the line is genuinely
// constrained (few placements); branching over hundreds of placements
// drowns the search, each placement triggering a full propagation cascade.
const MAX_LINE_PLACEMENTS = 8;
const PLACEMENT_COUNT_CAP = 100000;

// Cell states: 0 = unknown, 1 = filled, 2 = empty.

// Module-level scratch buffers, reused by the line solver and the placement
// counter (single-threaded; the two never nest).
const MAXN = 72;
const STRIDE = MAXN + 1;
const sL = new Uint8Array(STRIDE * STRIDE);
const sR = new Uint8Array(STRIDE * STRIDE);
const sCnt = new Int32Array(STRIDE * STRIDE);
const sCanFill = new Uint8Array(MAXN);
const sCanEmpty = new Uint8Array(MAXN);
const sBadFill = new Int32Array(MAXN + 1);
const sBadEmpty = new Int32Array(MAXN + 1);
const sDiff = new Int32Array(MAXN + 1);
const sFillPoss = new Uint8Array(MAXN);
const sOut = new Int8Array(MAXN);
const sLine = new Int8Array(MAXN);
const pLine = new Int8Array(MAXN);

/**
 * Exact line solve. `cells` is an Int8Array of length n holding the known
 * state of one row or column; `clue` is its block-length list.
 * Returns a view of forced values (0 = still unknown, 1 = forced filled,
 * 2 = forced empty; valid until the next solveLine call), or null when no
 * placement fits the known cells.
 */
function solveLine(n, clue, cells) {
  const k = clue.length;
  const st = n + 1;
  const L = sL;
  const R = sR;
  const canF = sCanFill;
  const canE = sCanEmpty;
  const badF = sBadFill;
  for (let i = 0; i < n; i++) {
    canF[i] = cells[i] === 2 ? 0 : 1;
    canE[i] = cells[i] === 1 ? 0 : 1;
  }
  badF[0] = 0;
  for (let i = 0; i < n; i++) badF[i + 1] = badF[i] + (canF[i] ? 0 : 1);

  // Fast path: the line is fully known. Just verify the pattern matches
  // the clue (a single O(n) scan) instead of running the full DP.
  let unk = 0;
  for (let i = 0; i < n; i++) if (cells[i] === 0) { unk = 1; break; }
  if (!unk) {
    let bi = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      const filled = i < n && cells[i] === 1;
      if (filled) run++;
      else if (run > 0) {
        if (bi >= k || clue[bi] !== run) return null;
        bi++;
        run = 0;
      }
    }
    if (bi !== k) return null;
    for (let i = 0; i < n; i++) sOut[i] = cells[i];
    return sOut.subarray(0, n);
  }

  // L[i][p]: blocks 0..i-1 can be placed inside cells [0, p).
  L[0] = 1;
  for (let p = 1; p <= n; p++) L[p] = canE[p - 1] && L[p - 1] ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * st;
    const prev = (i - 1) * st;
    for (let p = 0; p <= n; p++) {
      let ok = 0;
      if (p > 0 && canE[p - 1] && L[row + p - 1]) ok = 1;
      if (!ok && p >= b) {
        const s = p - b;
        if (badF[p] - badF[s] === 0 && (s === 0 ? L[prev] : canE[s - 1] && L[prev + s - 1])) ok = 1;
      }
      L[row + p] = ok;
    }
  }
  // R[i][p]: blocks i..k-1 can be placed inside cells [p, n).
  const krow = k * st;
  R[krow + n] = 1;
  for (let p = n - 1; p >= 0; p--) R[krow + p] = canE[p] && R[krow + p + 1] ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const row = i * st;
    const next = (i + 1) * st;
    for (let p = n; p >= 0; p--) {
      let ok = 0;
      if (p < n && canE[p] && R[row + p + 1]) ok = 1;
      if (!ok) {
        const e = p + b;
        if (e <= n && badF[e] - badF[p] === 0 && (e === n ? R[next + n] : canE[e] && R[next + e + 1])) ok = 1;
      }
      R[row + p] = ok;
    }
  }

  if (!L[krow + n]) return null;

  // Which cells can be filled: union of the ranges of every possible
  // start position of every block.
  sDiff.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const lrow = i * st;
    const rrow = (i + 1) * st;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const prefixOk = s === 0 ? L[lrow] : canE[s - 1] && L[lrow + s - 1];
      if (!prefixOk) continue;
      if (badF[e] - badF[s] !== 0) continue;
      const suffixOk = e === n ? R[rrow + n] : canE[e] && R[rrow + e + 1];
      if (!suffixOk) continue;
      sDiff[s] += 1;
      sDiff[e] -= 1;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += sDiff[p];
    sFillPoss[p] = run > 0 ? 1 : 0;
  }

  // Which cells can be empty: some split of the blocks around the cell
  // (the cell itself must be allowed to be empty).
  for (let p = 0; p < n; p++) {
    let emptyPoss = 0;
    if (canE[p]) {
      for (let i = 0; i <= k; i++) {
        if (L[i * st + p] && R[i * st + p + 1]) { emptyPoss = 1; break; }
      }
    }
    const f = sFillPoss[p];
    if (!f && !emptyPoss) return null; // cell can be neither: contradiction
    if (f && !emptyPoss) sOut[p] = 1;
    else if (emptyPoss && !f) sOut[p] = 2;
    else sOut[p] = 0;
  }
  return sOut.subarray(0, n);
}

/** Parse one puzzle.txt into { width, height, rows, cols }. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/**
 * Propagate line solving over the grid until a fixpoint. `grid` is mutated
 * in place. `seedRows`/`seedCols` are the lines to start from (or null for
 * all lines). Returns false on contradiction, true otherwise.
 */
function propagate(p, grid, seedRows, seedCols) {
  const { width: W, height: H } = p;
  const total = H + W;
  const inQueue = new Uint8Array(total);
  const queue = [];
  let head = 0;
  const enqueue = (id) => {
    if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); }
  };
  if (seedRows === null && seedCols === null) {
    for (let id = 0; id < total; id++) enqueue(id);
  } else {
    if (seedRows) for (const r of seedRows) enqueue(r);
    if (seedCols) for (const c of seedCols) enqueue(H + c);
  }
  const line = pLine;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    let forced;
    if (id < H) {
      const y = id;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      forced = solveLine(W, p.rows[y], line.subarray(0, W));
      if (forced === null) return false;
      for (let x = 0; x < W; x++) {
        if (forced[x] !== 0 && grid[y * W + x] === 0) {
          grid[y * W + x] = forced[x];
          enqueue(H + x);
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      forced = solveLine(H, p.cols[x], line.subarray(0, H));
      if (forced === null) return false;
      for (let y = 0; y < H; y++) {
        if (forced[y] !== 0 && grid[y * W + x] === 0) {
          grid[y * W + x] = forced[y];
          enqueue(y);
        }
      }
    }
  }
  return true;
}

/** Count unknown cells in a row / column / whole grid. */
function countUnknownRow(grid, W, y) {
  let c = 0;
  for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) c++;
  return c;
}
function countUnknownCol(grid, W, H, x) {
  let c = 0;
  for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) c++;
  return c;
}
function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) c++;
  return c;
}

/** Count placements of a line's blocks consistent with the known cells,
 *  capped at CAP (counts above the cap are reported as CAP). */
function countPlacements(n, clue, cells, cap) {
  const k = clue.length;
  const st = n + 1;
  const canF = sCanFill;
  const canE = sCanEmpty;
  const badF = sBadFill;
  const C = sCnt;
  for (let i = 0; i < n; i++) {
    canF[i] = cells[i] === 2 ? 0 : 1;
    canE[i] = cells[i] === 1 ? 0 : 1;
  }
  badF[0] = 0;
  for (let i = 0; i < n; i++) badF[i + 1] = badF[i] + (canF[i] ? 0 : 1);
  C[0] = 1;
  for (let p = 1; p <= n; p++) C[p] = canE[p - 1] ? C[p - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * st;
    const prev = (i - 1) * st;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && canE[p - 1]) v += C[row + p - 1];
      if (p >= b) {
        const s = p - b;
        if (badF[p] - badF[s] === 0 && (s === 0 ? C[prev] > 0 : canE[s - 1] && C[prev + s - 1] > 0)) {
          v += s === 0 ? C[prev] : C[prev + s - 1];
        }
      }
      C[row + p] = v > cap ? cap : v;
    }
  }
  return C[k * st + n];
}

/**
 * Enumerate all placements of a line's blocks consistent with the known
 * cells, up to `cap` placements. Each placement is an Int8Array of length n
 * (1 = filled, 2 = empty). Caller guarantees the count is small.
 */
function enumPlacements(n, clue, cells, cap) {
  const k = clue.length;
  const canF = sCanFill;
  const canE = sCanEmpty;
  const badF = sBadFill;
  const badE = sBadEmpty;
  for (let i = 0; i < n; i++) {
    canF[i] = cells[i] === 2 ? 0 : 1;
    canE[i] = cells[i] === 1 ? 0 : 1;
  }
  badF[0] = 0;
  badE[0] = 0;
  for (let i = 0; i < n; i++) {
    badF[i + 1] = badF[i] + (canF[i] ? 0 : 1);
    badE[i + 1] = badE[i] + (canE[i] ? 0 : 1);
  }
  // suffixMin[i]: minimum cells needed for blocks i..k-1 (blocks + the
  // separators between them; no separator after the last block).
  const suffixMin = new Int32Array(k + 1);
  for (let i = k - 1; i >= 0; i--) suffixMin[i] = suffixMin[i + 1] + clue[i] + (i + 1 < k ? 1 : 0);
  const out = [];
  const pattern = new Int8Array(n);
  for (let i = 0; i < n; i++) pattern[i] = 2; // default empty
  const rec = (i, pos) => {
    if (out.length >= cap) return;
    if (i === k) {
      // pos may be n+1 when the last block ends exactly at n.
      if (pos >= n || badE[n] - badE[pos] === 0) out.push(pattern.slice());
      return;
    }
    const b = clue[i];
    const lastStart = n - suffixMin[i];
    for (let s = pos; s <= lastStart; s++) {
      if (badE[s] - badE[pos] !== 0) break; // cells before the block must be empty
      if (badF[s + b] - badF[s] !== 0) continue;
      const e = s + b;
      if (e < n && !canE[e]) continue; // separator cell
      for (let p = s; p < e; p++) pattern[p] = 1;
      rec(i + 1, e + 1);
      for (let p = s; p < e; p++) pattern[p] = 2;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

/**
 * Probe one line: for each of its unknown cells (at most `maxCells`,
 * most constrained first), try both values with full propagation; a value
 * that contradicts is ruled out, forcing the other. Mutates `grid`.
 * Returns -1 on contradiction, 1 if any cell was forced, 0 if probing
 * proved nothing. `state.probes` bounds the total work.
 */
function probeLine(p, grid, isRow, idx, state, maxCells) {
  const { width: W, height: H } = p;
  const n = isRow ? W : H;
  // Order the line's unknown cells by the unknown count of the crossing
  // line (most constrained first); ties keep the natural cell order.
  const cells = [];
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[idx * W + x] === 0) cells.push([x, countUnknownCol(grid, W, H, x)]);
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + idx] === 0) cells.push([y, countUnknownRow(grid, W, y)]);
    }
  }
  cells.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  let tried = 0;
  let changed = false;
  for (const [j] of cells) {
    if (tried >= maxCells) break;
    const cell = isRow ? idx * W + j : j * W + idx;
    if (grid[cell] !== 0) continue;
    tried++;
    let okFill = false;
    let okEmpty = false;
    for (const val of [1, 2]) {
      if (state.probes >= state.maxProbes) return changed ? 1 : 0;
      state.probes++;
      const test = grid.slice();
      test[cell] = val;
      if (propagate(p, test, isRow ? [idx] : [j], isRow ? [j] : [idx])) {
        if (val === 1) okFill = true; else okEmpty = true;
      }
      if (okFill && okEmpty) break;
    }
    if (!okFill && !okEmpty) return -1;
    if (!okFill) { grid[cell] = 2; changed = true; }
    else if (!okEmpty) { grid[cell] = 1; changed = true; }
  }
  if (changed) {
    if (!propagate(p, grid, null, null)) return -1;
    return 1;
  }
  return 0;
}

/** Snapshot of one row / column into the shared scratch line. */
function loadRow(grid, W, y) {
  for (let x = 0; x < W; x++) sLine[x] = grid[y * W + x];
  return sLine.subarray(0, W);
}
function loadCol(grid, W, H, x) {
  for (let y = 0; y < H; y++) sLine[y] = grid[y * W + x];
  return sLine.subarray(0, H);
}

/**
 * One probing round: probe lines in order of increasing unknown count,
 * restarting the ordering after every line that forces something.
 * Returns -1 on contradiction, 1 if anything was forced, 0 if a full
 * pass over every line with unknowns forced nothing.
 */
function probeRound(p, grid, state) {
  const { width: W, height: H } = p;
  for (let pass = 0; pass < 200; pass++) {
    const lines = [];
    for (let y = 0; y < H; y++) {
      const u = countUnknownRow(grid, W, y);
      if (u > 0) lines.push({ isRow: true, idx: y, unk: u });
    }
    for (let x = 0; x < W; x++) {
      const u = countUnknownCol(grid, W, H, x);
      if (u > 0) lines.push({ isRow: false, idx: x, unk: u });
    }
    if (lines.length === 0) return 1; // solved (caller re-checks)
    lines.sort((a, b) => a.unk - b.unk || (a.isRow ? 0 : 1) - (b.isRow ? 0 : 1) || a.idx - b.idx);
    let forcedAny = false;
    for (const l of lines) {
      if (state.probes >= state.maxProbes) return forcedAny ? 1 : 0;
      const r = probeLine(p, grid, l.isRow, l.idx, state, Infinity);
      if (r === -1) return -1;
      if (r === 1) { forcedAny = true; break; } // re-order, most constrained first
    }
    if (!forcedAny) return 0;
    if (countUnknown(grid) === 0) return 1;
  }
  return 0;
}

/** Depth-first search with propagation, line branching and probing. */
function search(p, grid, state, depth) {
  state.nodes++;
  if (state.nodes > state.maxNodes) return null;
  const { width: W, height: H } = p;
  // Candidate lines, most constrained first (fewest unknown cells).
  // Placement counting is O(k*n) per line, so count only the top few
  // candidates instead of all H+W lines.
  const cands = [];
  for (let y = 0; y < H; y++) {
    const unk = countUnknownRow(grid, W, y);
    if (unk > 0) cands.push({ isRow: true, idx: y, unk });
  }
  for (let x = 0; x < W; x++) {
    const unk = countUnknownCol(grid, W, H, x);
    if (unk > 0) cands.push({ isRow: false, idx: x, unk });
  }
  if (cands.length === 0) return grid; // solved
  cands.sort((a, b) => a.unk - b.unk || (a.isRow ? 0 : 1) - (b.isRow ? 0 : 1) || a.idx - b.idx);
  let bestCount = Infinity;
  let best = null;
  const LIM = Math.min(6, cands.length);
  for (let i = 0; i < LIM; i++) {
    const c = cands[i];
    const n = c.isRow ? W : H;
    const clue = c.isRow ? p.rows[c.idx] : p.cols[c.idx];
    const line = c.isRow ? loadRow(grid, W, c.idx) : loadCol(grid, W, H, c.idx);
    const cnt = countPlacements(n, clue, line, PLACEMENT_COUNT_CAP);
    if (cnt > 1 && cnt < bestCount) { bestCount = cnt; best = c; }
  }
  // No line with a counted placement > 1 (should not happen after
  // propagation, but stay safe): branch on a cell of the most
  // constrained line.
  const pick = best ?? cands[0];
  const isRow = pick.isRow;
  const idx = pick.idx;
  const n = isRow ? W : H;
  const clue = isRow ? p.rows[idx] : p.cols[idx];
  if (best !== null && bestCount <= MAX_LINE_PLACEMENTS) {
    // Branch over the whole line's placements. Seed the branched line and
    // every line it crosses, so propagation sees the whole placement.
    const line = isRow ? loadRow(grid, W, idx) : loadCol(grid, W, H, idx);
    const placements = enumPlacements(n, clue, line, MAX_LINE_PLACEMENTS);
    const allRows = state.allRows;
    const allCols = state.allCols;
    for (const pl of placements) {
      const next = grid.slice();
      if (isRow) {
        for (let x = 0; x < W; x++) if (next[idx * W + x] === 0) next[idx * W + x] = pl[x];
        if (propagate(p, next, [idx], allCols)) {
          const solved = search(p, next, state, depth + 1);
          if (solved !== null) return solved;
        }
      } else {
        for (let y = 0; y < H; y++) if (next[y * W + idx] === 0) next[y * W + idx] = pl[y];
        if (propagate(p, next, allRows, [idx])) {
          const solved = search(p, next, state, depth + 1);
          if (solved !== null) return solved;
        }
      }
      if (state.nodes > state.maxNodes) return null;
    }
    return null;
  }
  // Too many placements to branch on the line: probe a few of its most
  // constrained cells with full propagation. Probing often forces a cell
  // and unlocks a placement branch; if it proves nothing, branch on the
  // line's most constrained unknown cell instead.
  if (state.probes < state.maxProbes) {
    const pr = probeLine(p, grid, isRow, idx, state, 16);
    if (pr === -1) return null;
    if (pr === 1) return search(p, grid, state, depth + 1);
  }
  let cell = -1;
  let cy = -1;
  let cx = -1;
  let bestScore = Infinity;
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[idx * W + x] !== 0) continue;
      const s = countUnknownCol(grid, W, H, x);
      if (s < bestScore) { bestScore = s; cell = idx * W + x; cy = idx; cx = x; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + idx] !== 0) continue;
      const s = countUnknownRow(grid, W, y);
      if (s < bestScore) { bestScore = s; cell = y * W + idx; cy = y; cx = idx; }
    }
  }
  // Try filled first, then empty (fixed order: deterministic).
  for (const val of [1, 2]) {
    const next = grid.slice();
    next[cell] = val;
    if (propagate(p, next, [cy], [cx])) {
      const solved = search(p, next, state, depth + 1);
      if (solved !== null) return solved;
    }
  }
  return null;
}

/** Solve one puzzle; returns a solved grid (Int8Array) or null. */
function solvePuzzle(p) {
  const { width: W, height: H } = p;
  const area = W * H;
  // Size-tiered deterministic budgets. Small puzzles solve in a handful
  // of nodes; medium puzzles (i005/i006 class) need a real probing
  // budget; large puzzles (60-70 a side) are nearly blank after line
  // solving (every line has 10^7+ placements) and neither probing nor
  // search cracks them within any affordable budget — so their work is
  // strictly bounded and the shared 60 s wall is never eaten by one
  // instance. No clock, no randomness: budgets are pure counters, so
  // repeat runs are byte-identical.
  const tier = area <= 1000 ? 0 : area <= 2500 ? 1 : 2;
  const state = {
    nodes: 0,
    probes: 0,
    maxNodes: [3000, 6000, 400][tier],
    maxProbes: [30000, 20000, 3000][tier],
    allRows: Array.from({ length: H }, (_, i) => i),
    allCols: Array.from({ length: W }, (_, i) => i),
  };
  const grid = new Int8Array(W * H);
  if (!propagate(p, grid, null, null)) return null;
  // Probe the most constrained lines first, round after round, until a
  // full pass forces nothing; then fall back to search.
  for (let round = 0; round < 60; round++) {
    if (countUnknown(grid) === 0) return grid;
    const r = probeRound(p, grid, state);
    if (r === -1) return null;
    if (r === 0) break;
  }
  if (countUnknown(grid) === 0) return grid;
  return search(p, grid, state, 0);
}

/** Render a grid (unknowns become '.') as the solution text. */
function render(p, grid) {
  const { width: W, height: H } = p;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solved = solvePuzzle(puzzle);
  const grid = solved ?? new Int8Array(puzzle.width * puzzle.height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), render(puzzle, grid));
}
