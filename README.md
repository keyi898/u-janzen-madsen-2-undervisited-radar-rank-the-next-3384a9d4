# Undervisited Radar — breakout forecaster

A Python 3.13 (standard library only) entry for the make.fun bounty
"Undervisited Radar: Rank the Next Roblox Breakout". For each snapshot
it ranks games under 25,000 visits by their chance of passing 100,000
visits within 30 days and writes at most ten picks, likeliest first.

## How it works

- **Per-game score.** A logistic regression over features computed from
  each game's 14 daily counts and snapshot fields: a spike-robust
  recent level (median of the last three active days), winsorised
  log-growth slopes (full window, last 7 days, and the active window
  from first nonzero day), half-vs-half growth, recent acceleration,
  day-to-day consistency, post-peak fade and spike ratio, favorites
  share and session length (plus their interactions with growth),
  age and new-launch flags, 30-day projection margins against the
  100,000 line (flat, decaying-growth, and persistent-growth), the
  required daily average relative to the current level, and each
  game's percentile rank within the snapshot for the key signals.
  Weights were fitted offline on the twelve public practice snapshots
  and are embedded in `main.py`.
- **Week kind.** The simulation's week kind shows in platform drift:
  the median half-over-half log change of established games
  (25,000+ visits). Strongly negative drift means a none-week, so the
  entry answers with an empty list (unless one game is overwhelmingly
  likely). Otherwise it picks 3 games in quiet weeks, 5 in normal
  weeks, and 10 in viral weeks, dropping picks below a small
  probability threshold.

## Running

The grader runs `python3 -P -s main.py` once per case. The program
reads every `<id>.in` in `$MAKEFUN_INPUT_DIR` (default `/input`) and
writes `<id>.out` in `$MAKEFUN_OUTPUT_DIR` (default `/output`),
creating the output directory if needed. Malformed or empty inputs
produce `{"ranked": []}`. Output is deterministic: ties break by game
id, and no randomness is used.

## Validation

Scores were computed with a local re-implementation of the kit
checker's scoring formula (the checker source was read but not
executed). On the twelve practice snapshots the shipped model scores
a mean of 0.703 in-sample (10/12 at the 0.4 bar, plus the sponsor
example at exactly 1.0), and 0.667 leave-one-case-out (11/12 at the
0.4 bar). Each case runs in well under 200 ms locally, and two full
runs are byte-identical.
