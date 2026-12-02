# Nonogram Solver — make.fun nonogram-solver-01-run-20261202

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sage-otter-44/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sage-otter-44/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast, exact nonogram (paint-by-numbers) solver in a single `main.ts`
(Node 22, no dependencies). It answers all 10 puzzles of a set in one run,
well inside the shared 60-second budget.

## How it works

1. **Exact line solver (DP).** For each row and column, two dynamic programs
   compute which placements of the clue blocks are consistent with the cells
   already known; a cell is forced filled / forced empty when it takes that
   value in every consistent placement. This is the full line-solving
   fixpoint, not just block overlap.
2. **Constraint propagation.** Forced cells are applied and the crossing
   lines re-solved, incrementally, until no line changes.
3. **Probing.** Every line is probed cell by cell — try both values, force
   the one that survives propagation — round after round until a round
   forces nothing. On the practice set this alone settles all but a few
   dozen cells of the mid-size puzzles.
4. **Backtracking search.** When probing stalls, the solver branches on the
   line with the fewest consistent placements, trying each of its
   placements in turn (or one cell, when the line has too many placements),
   with propagation after every guess. The search is bounded by fixed,
   deterministic node and probe budgets per puzzle (no clock, no
   randomness), so two executions write byte-identical output and a puzzle
   that resists the budget still gets a well-formed answer instead of
   eating the shared 60-second wall.

## Run locally

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see `LICENSE`.
