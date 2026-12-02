// Nonogram solver for make.fun competition nonogram-solver-01-run-20261202.
//
// Design: exact line solver by dynamic programming (for every row/column it
// computes, from the clues and the cells already known, which cells are
// forced filled / forced empty in *every* placement consistent with the
// known cells), iterated to a fixpoint over rows and columns; probing (try
// both values of a cell, force the one that survives); and depth-first
// backtracking that branches over whole-line placements of the line with
// the fewest consistent placements. Fully deterministic: no clock, no
// randomness, fixed iteration orders, and work-bounded search (fixed node
// and probe budgets per puzzle), so two executions write byte-identical
// output.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("W H", then H row-clue lines,
//         then W column-clue lines; "0" means an empty clue).
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt, H lines of W '#' / '.' cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets per puzzle (search nodes / probe operations).
// These bound the wall time: the small puzzles solve in a handful of nodes,
// and a puzzle that cannot be solved within them still gets a well-formed
// (if unscored) answer instead of eating the shared 60 s budget.
const MAX_NODES = 1000;
const MAX_PROBES = 60000;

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
const sCnt = new Float64Array(STRIDE * STRIDE);
const sCanFill = new Uint8Array(MAXN);
const sCanEmpty = new Uint8Array(MAXN);
const sBadFill = new Int32Array(MAXN + 1);
const sBadEmpty = new Int32Array(MAXN + 1);
const sDiff = new Int32Array(MAXN + 1);
const sFillPoss = new Uint8Array(MAXN);
const sOut = new Int8Array(MAXN);
const sLine = new Int8Array(MAXN);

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
  for (let i = 0; i < n; i++) {
    sCanFill[i] = cells[i] === 2 ? 0 : 1;
    sCanEmpty[i] = cells[i] === 1 ? 0 : 1;
  }
  sBadFill[0] = 0;
  for (let i = 0; i < n; i++) sBadFill[i + 1] = sBadFill[i] + (sCanFill[i] ? 0 : 1);
  const rangeFill = (a, b) => sBadFill[b] - sBadFill[a] === 0;

  // L[i][p]: blocks 0..i-1 can be placed inside cells [0, p).
  sL[0] = 1;
  for (let p = 1; p <= n; p++) sL[p] = sCanEmpty[p - 1] && sL[p - 1] ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * st;
    const prev = (i - 1) * st;
    for (let p = 0; p <= n; p++) {
      let ok = 0;
      if (p > 0 && sCanEmpty[p - 1] && sL[row + p - 1]) ok = 1;
      if (!ok && p >= b) {
        const s = p - b;
        if (rangeFill(s, p) && (s === 0 ? sL[prev] : sCanEmpty[s - 1] && sL[prev + s - 1])) ok = 1;
      }
      sL[row + p] = ok;
    }
  }
  // R[i][p]: blocks i..k-1 can be placed inside cells [p, n).
  const krow = k * st;
  sR[krow + n] = 1;
  for (let p = n - 1; p >= 0; p--) sR[krow + p] = sCanEmpty[p] && sR[krow + p + 1] ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const row = i * st;
    const next = (i + 1) * st;
    for (let p = n; p >= 0; p--) {
      let ok = 0;
      if (p < n && sCanEmpty[p] && sR[row + p + 1]) ok = 1;
      if (!ok) {
        const e = p + b;
        if (e <= n && rangeFill(p, e) && (e === n ? sR[next + n] : sCanEmpty[e] && sR[next + e + 1])) ok = 1;
      }
      sR[row + p] = ok;
    }
  }

  if (!sL[krow + n]) return null;

  // Which cells can be filled: union of the ranges of every possible
  // start position of every block.
  sDiff.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const lrow = i * st;
    const rrow = (i + 1) * st;
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const prefixOk = s === 0 ? sL[lrow] : sCanEmpty[s - 1] && sL[lrow + s - 1];
      if (!prefixOk) continue;
      if (!rangeFill(s, e)) continue;
      const suffixOk = e === n ? sR[rrow + n] : sCanEmpty[e] && sR[rrow + e + 1];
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
    if (sCanEmpty[p]) {
      for (let i = 0; i <= k; i++) {
        if (sL[i * st + p] && sR[i * st + p + 1]) { emptyPoss = 1; break; }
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
  const line = new Int8Array(Math.max(W, H));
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

/** Count unknown cells in a row / column. */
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

/** Count placements of a line's blocks consistent with the known cells,
 *  capped at CAP (counts above the cap are reported as CAP). */
function countPlacements(n, clue, cells, cap) {
  const k = clue.length;
  const st = n + 1;
  for (let i = 0; i < n; i++) {
    sCanFill[i] = cells[i] === 2 ? 0 : 1;
    sCanEmpty[i] = cells[i] === 1 ? 0 : 1;
  }
  sBadFill[0] = 0;
  for (let i = 0; i < n; i++) sBadFill[i + 1] = sBadFill[i] + (sCanFill[i] ? 0 : 1);
  const rangeFill = (a, b) => sBadFill[b] - sBadFill[a] === 0;
  sCnt[0] = 1;
  for (let p = 1; p <= n; p++) sCnt[p] = sCanEmpty[p - 1] ? sCnt[p - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * st;
    const prev = (i - 1) * st;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && sCanEmpty[p - 1]) v += sCnt[row + p - 1];
      if (p >= b) {
        const s = p - b;
        if (rangeFill(s, p) && (s === 0 ? sCnt[prev] > 0 : sCanEmpty[s - 1] && sCnt[prev + s - 1] > 0)) {
          v += s === 0 ? sCnt[prev] : sCnt[prev + s - 1];
        }
      }
      sCnt[row + p] = v > cap ? cap : v;
    }
  }
  return sCnt[k * st + n];
}

/**
 * Enumerate all placements of a line's blocks consistent with the known
 * cells, up to `cap` placements. Each placement is an Int8Array of length n
 * (1 = filled, 2 = empty). Caller guarantees the count is small.
 */
function enumPlacements(n, clue, cells, cap) {
  const k = clue.length;
  for (let i = 0; i < n; i++) {
    sCanFill[i] = cells[i] === 2 ? 0 : 1;
    sCanEmpty[i] = cells[i] === 1 ? 0 : 1;
  }
  sBadFill[0] = 0;
  sBadEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    sBadFill[i + 1] = sBadFill[i] + (sCanFill[i] ? 0 : 1);
    sBadEmpty[i + 1] = sBadEmpty[i] + (sCanEmpty[i] ? 0 : 1);
  }
  const rangeFill = (a, b) => sBadFill[b] - sBadFill[a] === 0;
  const rangeEmpty = (a, b) => sBadEmpty[b] - sBadEmpty[a] === 0;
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
      if (pos >= n || rangeEmpty(pos, n)) out.push(pattern.slice());
      return;
    }
    const b = clue[i];
    const lastStart = n - suffixMin[i];
    for (let s = pos; s <= lastStart; s++) {
      if (!rangeEmpty(pos, s)) break; // cells before the block must be empty
      if (!rangeFill(s, s + b)) continue;
      const e = s + b;
      if (e < n && !sCanEmpty[e]) continue; // separator cell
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
 * Probe one line: for each of its unknown cells, try both values with
 * propagation; a value that contradicts is ruled out, forcing the other.
 * Mutates `grid`. Returns -1 on contradiction, 1 if any cell was forced,
 * 0 if probing proved nothing. `state.probes` bounds the total work.
 */
function probeLine(p, grid, isRow, idx, state) {
  const { width: W, height: H } = p;
  const n = isRow ? W : H;
  let changed = false;
  for (let j = 0; j < n; j++) {
    const cell = isRow ? idx * W + j : j * W + idx;
    if (grid[cell] !== 0) continue;
    if (state.probes >= MAX_PROBES) return changed ? 1 : 0;
    let okFill = false;
    let okEmpty = false;
    for (const val of [1, 2]) {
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

/** Depth-first search with propagation, probing and line branching. */
function search(p, grid, state, depth) {
  state.nodes++;
  if (state.nodes > MAX_NODES) return null;
  const { width: W, height: H } = p;
  // Line with the fewest consistent placements (> 1), over all rows/cols
  // that still have unknown cells.
  let bestCount = Infinity;
  let bestRow = -1;
  let bestCol = -1;
  let bestUnknown = 0;
  for (let y = 0; y < H; y++) {
    const unk = countUnknownRow(grid, W, y);
    if (unk === 0) continue;
    const c = countPlacements(W, p.rows[y], loadRow(grid, W, y), PLACEMENT_COUNT_CAP);
    if (c > 1 && c < bestCount) { bestCount = c; bestRow = y; bestCol = -1; bestUnknown = unk; }
  }
  for (let x = 0; x < W; x++) {
    const unk = countUnknownCol(grid, W, H, x);
    if (unk === 0) continue;
    const c = countPlacements(H, p.cols[x], loadCol(grid, W, H, x), PLACEMENT_COUNT_CAP);
    if (c > 1 && c < bestCount) { bestCount = c; bestRow = -1; bestCol = x; bestUnknown = unk; }
  }
  if (bestCount === Infinity) return grid; // solved
  const isRow = bestRow >= 0;
  const idx = isRow ? bestRow : bestCol;
  const n = isRow ? W : H;
  const clue = isRow ? p.rows[idx] : p.cols[idx];
  const line = isRow ? loadRow(grid, W, idx) : loadCol(grid, W, H, idx);
  if (bestCount <= MAX_LINE_PLACEMENTS) {
    // Branch over the whole line's placements. Seed the branched line and
    // every line it crosses, so propagation sees the whole placement.
    const placements = enumPlacements(n, clue, line, MAX_LINE_PLACEMENTS);
    const allRows = Array.from({ length: H }, (_, i) => i);
    const allCols = Array.from({ length: W }, (_, i) => i);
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
      if (state.nodes > MAX_NODES) return null;
    }
    return null;
  }
  // Too many placements to branch on the line: probe its cells first, but
  // only near the root — probing deep in the tree costs more than it saves.
  if (depth <= 2) {
    const pr = probeLine(p, grid, isRow, idx, state);
    if (pr === -1) return null;
    if (pr === 1) return search(p, grid, state, depth + 1);
  }
  if (state.probes >= MAX_PROBES) return null;
  // Probing proved nothing: branch on the line's first unknown cell.
  let cell = -1;
  let cy = -1;
  let cx = -1;
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[idx * W + x] === 0) { cell = idx * W + x; cy = idx; cx = x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + idx] === 0) { cell = y * W + idx; cy = y; cx = idx; break; }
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
  const grid = new Int8Array(W * H);
  if (!propagate(p, grid, null, null)) return null;
  const state = { nodes: 0, probes: 0 };
  // Fully probe every line, round after round, until a round forces
  // nothing: probing alone settles most of the grid on these puzzles.
  for (let round = 0; round < 40; round++) {
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknown++;
    if (unknown === 0) return grid;
    let forcedAny = false;
    for (let y = 0; y < H; y++) {
      const r = probeLine(p, grid, true, y, state);
      if (r === -1) return null;
      if (r === 1) forcedAny = true;
    }
    for (let x = 0; x < W; x++) {
      const r = probeLine(p, grid, false, x, state);
      if (r === -1) return null;
      if (r === 1) forcedAny = true;
    }
    if (!forcedAny) break;
    if (state.probes >= MAX_PROBES) break;
  }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknown++;
  if (unknown === 0) return grid;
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
