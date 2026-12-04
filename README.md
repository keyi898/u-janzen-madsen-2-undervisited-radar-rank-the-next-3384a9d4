# Undervisited Radar — breakout forecaster

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads one snapshot of game records from
`/input/<id>.in` (or `$MAKEFUN_INPUT_DIR`) and writes a ranked shortlist of at
most 10 eligible game ids (under 25,000 visits) to `/output/<id>.out`
(or `$MAKEFUN_OUTPUT_DIR`): the games likeliest to reach 100,000 visits within
30 days. Python 3 standard library only, no network, deterministic.

## Approach

Breakouts in the simulated snapshots are driven by *sustained growth*, not by
current level: a typical breakout's recent daily visits are still well below
the average it needs over the next 30 days, but it is compounding. One-day
spikes that fade, fading launches, and flat games rarely break out, while a
game's staying power (favorites share, session length) and the week's overall
drift separate the growers that keep going from those that stall.

For every eligible game the program computes 46 features:

- **Level**: medians/means of the last 3/5/7 active days, launch level for
  new games, robust regression endpoint, level relative to the daily average
  still needed to reach 100k.
- **Growth**: Theil–Sen and least-squares log-slopes (whole window, recent,
  early, spike-day-excluded, last 3 days), slope reliability and excess over
  the week drift, log-linear fit R², half-over-half ratio, acceleration.
- **Spike shape**: peak vs pre-recent baseline, decline since peak, days since
  peak, last-day jump/drop, sustained-days share, peak share of the window,
  and an explicit spike-then-fade flag (old game, peak > 4× baseline, already
  declining) that also caps the projection below.
- **Staying power**: favorites rate (raw and shrunk toward the mean for small
  games), average session minutes, and a composite of the two.
- **Age/launch**: log age, young-game flag (≤ 5 days) with interactions
  between youth, level, staying power and week drift — strong launches break
  out mainly in drifting-up weeks.
- **30-day projection**: simulate daily visits forward from the sustained
  level with the shrunk robust growth rate decaying toward the week drift
  (two decay rates), and take log(projected 30-day visits / visits still
  needed). This single feature already reaches AUC ≈ 0.93 on practice data.
- **Week context**: platform drift = median log-slope of established
  (≥ 25,000-visit) games, plus within-snapshot percentile ranks of the
  projection, slope, level and staying power.

Two models fitted on the 12 public practice snapshots (2,325 eligible games,
68 breakouts) are averaged: an L2-regularised logistic regression on
standardised features, and 120 depth-2 gradient-boosted trees. Weights and
trees are embedded in `main.py`. Leave-one-snapshot-out cross-validation:
oracle pick-count score 0.763 (vs 0.661 for the projection alone).

## How many to pick

Wrong picks cost score, and an empty list is the only pass in a week where
nothing broke out, so the count matters as much as the ranking:

- If the week drift is at the nothing-broke-out level (≤ −0.0168; practice
  weeks cluster at −0.022…−0.025 vs ≥ −0.012 for every breakout week), the
  answer is an empty list.
- Otherwise the count maximises the expected score under the predicted
  probabilities (fixed-seed Monte Carlo over independent Bernoulli outcomes,
  including a Poisson tail for breakouts outside the top 40), capped by the
  rounded expected breakout count `round(sum p)`, which matched the optimum
  on held-out practice weeks (mean held-out score 0.747, 11/12 at the 0.4
  bar). At least one pick is emitted when the top game has p ≥ 0.20, since an
  empty list scores 0 whenever anything broke out.

## Verification (public examples)

All 13 dev examples pass the kit checker, each run takes ~55–100 ms
(including interpreter start, cap is 2 s), and two runs produce identical
bytes. Practice scores are in-sample for the final fit; held-out
(leave-one-snapshot-out) estimates are quoted above. Known weak spots:
quiet weeks (few, partly unpredictable breakouts — one practice breakout was
a flat game that only started rising after the snapshot) and very young
launches whose first days dip before they take off.
