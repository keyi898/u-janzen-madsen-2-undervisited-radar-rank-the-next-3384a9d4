"""Undervisited Radar entry: rank sub-25k-visit games likeliest to pass 100k visits in 30 days.

Approach (fitted on the 12 public practice snapshots, validated leave-one-case-out):
- Per-game features from the 14 daily counts: spike-robust recent level (median of
  nonzero days), winsorized log-growth slope (shrunk for short histories), growth
  consistency, post-peak fade, favorites share and session length (staying power),
  age, and 30-day projection margins (flat / decaying-growth / persistent-growth
  projections of total visits vs the 100,000 breakout line).
- A logistic model (weights below, fitted offline on practice data) scores each
  eligible game.
- Week kind is estimated from platform drift (median log change of established
  games' daily visits): strong negative drift -> empty list (nothing-breaks-out
  weeks), otherwise the pick count follows the kind (quiet 3, normal 5, viral 10),
  keeping only picks above a small probability threshold.
Stdlib only, no network, deterministic.
"""
import json
import math
import os
import statistics
import sys

# Fitted on practice snapshots p01-p12 (eligible games, breakout label).
# Feature order is FEATS below; values are (weight, mean, sd) per feature.
FEATS = [
    "loglev3", "loglev7", "logmin3", "slope", "slope7", "slope_shrunk",
    "slope_est", "ratio", "favr", "sess", "logvis", "logage", "nnz",
    "spike3_log", "cons", "fade", "drift", "stay", "margin_flat",
    "margin_grow", "margin_persist", "need_mult", "newlaunch", "old",
    "day1", "lev_x_slope", "favr_x_slope", "sess_x_slope",
]
W = [0.119169, 0.124719, 0.149927, 0.033566, -0.004528, 0.08072, 0.10741,
     0.083595, 0.127939, 0.085855, 0.036115, -0.052248, -0.012333, -0.063119,
     0.129614, 0.205101, 0.273686, 0.119854, 0.108115, 0.169831, 0.18331,
     -0.116609, 0.06724, -0.140483, 0.16501, 0.196082, 0.122592, 0.089555]
MEANS = [4.699264, 4.647748, 4.508267, 0.009257, 0.008898, 0.007516, 0.01008,
         0.096155, 0.052467, 13.89871, 8.060291, 3.651685, 11.931613,
         0.365746, 0.626442, -0.404807, -0.003071, 0.069579, -2.544727,
         -2.42786, -2.313844, 3.428173, 0.143656, 0.373333, 0.022366,
         0.047404, 0.004187, 0.114373]
SDS = [1.531144, 1.4911, 1.504204, 0.077609, 0.097901, 0.053438, 0.065476,
       0.505562, 0.029847, 7.748136, 1.31499, 1.480906, 4.02776, 0.725177,
       0.202017, 0.441001, 0.132915, 1.755793, 1.189609, 1.259942, 1.389053,
       1.564089, 0.35074, 0.48369, 0.147869, 0.29625, 0.031817, 0.830236]
BIAS = -4.490118

NONE_DRIFT = -0.115   # below this, treat as a nothing-breaks-out week
QUIET_DRIFT = -0.02   # below this (and above NONE_DRIFT): quiet week
VIRAL_DRIFT = 0.10    # above this: viral week
K_QUIET = 3
K_NORMAL = 5
K_VIRAL = 10
PROB_THRESHOLD = 0.02
# Insurance: if drift says "nothing breaks out" but one game still looks very
# likely (never seen in practice none-weeks, whose top prob was <= 0.30),
# fall back to quiet-week picks instead of returning empty.
NONE_MAX_PROB = 0.40


def med(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def slope_of(xs, ys):
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def project(level, slope, decay, days=30):
    total = 0.0
    cur = level
    g = slope
    for _ in range(days):
        cur = cur * math.exp(g)
        total += cur
        g *= decay
        if cur > 1e9:
            break
    return total


def num(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def game_feats(game, drift):
    daily_raw = game.get("daily_visits") or []
    d = []
    for v in daily_raw:
        d.append(max(0.0, num(v)))
    n = len(d)
    vis = num(game.get("visits", 0))
    fav = num(game.get("favorites", 0))
    sess = num(game.get("avg_session_min", 0))
    age = num(game.get("days_since_release", 0))
    nzvals = [v for v in d if v > 0]
    nnz = len(nzvals)
    last3 = d[-3:] if n >= 3 else d
    last7 = d[-7:] if n >= 7 else d
    nz3 = [v for v in last3 if v > 0]
    nz7 = [v for v in last7 if v > 0]
    lev3 = med(nz3) if nz3 else 0.0
    lev7 = med(nz7) if nz7 else 0.0
    min3 = min(nz3) if nz3 else 0.0
    mednz = med(nzvals) if nzvals else 0.0
    cap = 3 * mednz if mednz > 0 else float("inf")
    dw = [min(v, cap) for v in d]
    xs = [i for i, v in enumerate(dw) if v > 0]
    ys = [math.log(dw[i] + 1) for i in xs]
    sl = slope_of(xs, ys)
    sl7 = slope_of(xs[-7:], ys[-7:])
    sl_shrunk = sl * nnz / (nnz + 4) if nnz else 0.0
    sl_est = sl if nnz >= 6 else 0.0
    half = max(1, n // 2)
    fh = [v for v in d[:half] if v > 0]
    sh = [v for v in d[half:] if v > 0]
    ratio = math.log((med(sh) + 1) / (med(fh) + 1)) if (fh and sh) else 0.0
    favr = fav / vis if vis > 0 else 0.0
    ups = 0
    tot = 0
    for i in range(max(1, n - 7), n):
        if d[i] > 0 and d[i - 1] > 0:
            tot += 1
            if d[i] >= d[i - 1] * 0.9:
                ups += 1
    cons = ups / tot if tot else 0.5
    peak = max(d) if d else 0.0
    pi = d.index(peak) if d else 0
    after = [v for v in d[pi + 1:] if v > 0]
    after_med = med(after) if after else (d[-1] if d else 0.0)
    fade = math.log((after_med + 1) / (peak + 1)) if peak > 0 else 0.0
    spike3 = (max(last3) / mednz) if (last3 and mednz > 0) else 1.0
    stay = (favr - 0.05) / 0.03 + (sess - 14) / 8.0
    decay = 0.90 + 0.09 / (1 + math.exp(-stay))
    lev = max(lev7, 1.0)
    slc = max(-0.05, min(0.30, sl_shrunk))
    proj_flat = lev * 30
    proj_grow = project(lev, slc, decay)
    proj_persist = project(lev, max(-0.05, min(0.20, sl_shrunk)), 1.0)
    margin_flat = math.log((vis + proj_flat + 1) / 100000)
    margin_grow = math.log((vis + proj_grow + 1) / 100000)
    margin_persist = math.log((vis + proj_persist + 1) / 100000)
    need_mult = math.log((100000 - vis) / (30 * lev + 1)) if vis < 100000 else -3.0
    return {
        "loglev3": math.log(lev3 + 1),
        "loglev7": math.log(lev7 + 1),
        "logmin3": math.log(min3 + 1),
        "slope": sl,
        "slope7": sl7,
        "slope_shrunk": sl_shrunk,
        "slope_est": sl_est,
        "ratio": ratio,
        "favr": favr,
        "sess": sess,
        "logvis": math.log(vis + 1),
        "logage": math.log(age + 1),
        "nnz": float(nnz),
        "spike3_log": math.log(spike3 + 0.01),
        "cons": cons,
        "fade": fade,
        "drift": drift,
        "stay": stay,
        "margin_flat": margin_flat,
        "margin_grow": margin_grow,
        "margin_persist": margin_persist,
        "need_mult": need_mult,
        "newlaunch": 1.0 if age <= 5 else 0.0,
        "old": 1.0 if age > 60 else 0.0,
        "day1": 1.0 if nnz <= 1 else 0.0,
        "lev_x_slope": math.log(lev3 + 1) * sl_shrunk,
        "favr_x_slope": favr * sl_shrunk * 10,
        "sess_x_slope": sess * sl_shrunk,
    }


def case_drift(games):
    ratios = []
    for game in games:
        if num(game.get("visits", 0)) >= 25000:
            d = [max(0.0, num(v)) for v in (game.get("daily_visits") or [])]
            if len(d) >= 14:
                a = med([v for v in d[:7] if v > 0])
                b = med([v for v in d[-7:] if v > 0])
                if a > 10:
                    ratios.append(math.log((b + 1) / (a + 1)))
    return statistics.median(ratios) if ratios else 0.0


def breakout_prob(feats):
    z = BIAS
    for j, key in enumerate(FEATS):
        z += W[j] * ((feats[key] - MEANS[j]) / SDS[j])
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = case_drift([g for g in games if isinstance(g, dict)])
    scored = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if num(game.get("visits", 0)) >= 25000:
            continue
        prob = breakout_prob(game_feats(game, drift))
        scored.append((prob, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift < NONE_DRIFT and (not scored or scored[0][0] < NONE_MAX_PROB):
        return []
    if drift < QUIET_DRIFT:
        k = K_QUIET
    elif drift < VIRAL_DRIFT:
        k = K_NORMAL
    else:
        k = K_VIRAL
    picks = [gid for prob, gid in scored[:k] if prob > PROB_THRESHOLD]
    return picks[:10]


def solve_one(in_path, out_path):
    picks = []
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))
            fh.write("\n")
    except Exception:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        names = []
    for name in names:
        if name.endswith(".in"):
            solve_one(os.path.join(in_dir, name),
                      os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
