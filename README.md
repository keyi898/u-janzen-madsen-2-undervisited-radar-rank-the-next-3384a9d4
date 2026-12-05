# Undervisited Radar — breakout forecaster

`main.py` (Python 3.13, standard library only) reads one snapshot JSON from
`$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and writes
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`):
at most 10 eligible game ids (total visits < 25,000), likeliest breakout
first. A breakout means visits + next-30-days visits >= 100,000.

## Approach

The model was fitted on the 12 public practice snapshots (which ship with
breakout labels and 30-day outcomes) and validated leave-one-case-out.

Per game, from its 14 daily visit counts and summary fields:

- **Level**: median of nonzero days in the last 3 / 7 days (robust to a
  one-day spike and to zero-padding before release).
- **Growth**: least-squares slope of log daily visits, with spike days
  winsorized at 3x the median nonzero day; the slope is shrunk toward 0 for
  short histories, plus a 7-day slope, half-vs-half level ratio, day-to-day
  consistency, and a post-peak fade measure (spikes that fade and fading
  launches score poorly).
- **Staying power**: favorites share and average session length, alone and
  interacted with growth.
- **Projection margins**: 30-day visit projections (flat level, growth with
  staying-power-dependent decay, and fully persistent growth) added to
  current visits, logged against the 100,000 breakout line — i.e. how far
  the game is projected to land from breaking out.
- Age, total visits, number of nonzero days, new-launch / day-1 / old-game
  flags (in practice data, games older than ~60 days never broke out).

A logistic regression over these features (weights embedded in `main.py`)
gives each eligible game a breakout probability.

**Week kind and pick count.** Platform drift — the median log change in
daily visits among established games (>= 25,000 visits) — separates the
simulated week kinds cleanly in practice data (viral ~ +0.16..+0.23,
normal ~ 0.00..+0.03, quiet ~ -0.02..-0.08, nothing-breaks-out ~
-0.15..-0.17). The entry returns an empty list when drift < -0.115 (with a
guard: a single game above 0.40 probability overrides to quiet picks),
otherwise picks 3 (quiet), 5 (normal) or 10 (viral) games, keeping only
probabilities above 0.02. Pick counts follow the scoring rule: extra picks
beyond the number of breakouts dilute the score, so quiet weeks get short
lists.

Leave-one-case-out on the 12 practice snapshots: 10/12 score >= 0.4 and
11/12 score >= 0.2 (mean 0.69); all three nothing-breaks-out weeks return
empty. Known misses are the simulation's unpredictable cases (games flat
at the snapshot that only start rising afterwards, and noisy 3-day-old
launches).

Deterministic (ties broken by id), no network, ~0.06 s per snapshot.
Malformed or empty input yields `{"ranked": []}` with exit code 0.
