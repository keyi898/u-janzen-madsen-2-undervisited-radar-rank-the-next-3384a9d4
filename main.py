"""Undervisited Radar forecaster.

Reads each snapshot in the input directory, scores every game under
25,000 visits with a logistic model fitted offline on the twelve public
practice snapshots, and writes a ranked list of at most ten picks.

Week kind is inferred from platform drift (the median log change of
established games' daily visits): strongly negative drift means a
none-week and an empty answer; otherwise the number of picks grows
with drift (quiet 3, normal 4, viral 10).

Standard library only, no network, deterministic output.
"""

import json
import math
import os
import statistics
import sys

# Logistic parameters fitted offline on the twelve practice snapshots
# (eligible games, breakout label; L2 = 1.0, positives weighted x3).
WEIGHTS = [
    -0.26294, 0.09961, -0.018061, -0.043126,
    0.154234, -0.172906, -0.161185, -0.085452,
    0.536667, -0.090971, -0.495111, 0.088156,
    0.725675, -0.200442, -0.603997, 0.405308,
    0.110733, 0.260106, 0.587438, -0.146128,
    0.174971, 0.107641, -0.280988, -0.489941,
    0.080019, -0.665442, 0.077449, 0.699105,
    0.088957, -0.005341, -0.336942, 0.193583,
    -0.122335, 0.409661, 0.435233, 0.497211,
    0.255789, -0.131794,
]
BIAS = -4.845171
MEANS = [
    0.671691, 0.524672, 0.694935, 0.730337,
    0.52214, 0.594907, 0.366076, 0.46724,
    0.074725, 0.755272, 0.374004, 0.026824,
    -0.515982, 0.3902, 0.667311, 0.464593,
    -2.508389, -2.240381, -1.816342, 3.318658,
    0.190856, 1.967448, 0.433911, 0.267957,
    0.056344, 0.373333, 0.852258, -0.017795,
    0.049109, 0.525232, 0.043176, 0.52528,
    0.504143, 0.504306, 0.502595, 0.504505,
    0.502602, 0.51648,
]
STDS = [
    0.109583, 0.29847, 0.387407, 0.296181,
    0.170127, 0.139944, 0.601051, 1.090568,
    0.429808, 1.215981, 1.061228, 0.370796,
    0.626254, 0.336585, 0.801776, 0.520005,
    1.20234, 1.455004, 1.99855, 1.506836,
    0.377277, 3.859083, 0.42145, 0.442895,
    0.230585, 0.48369, 0.287697, 0.666487,
    0.476697, 0.168092, 0.36077, 0.174557,
    0.288748, 0.286906, 0.288664, 0.288283,
    0.288635, 0.30872,
]


def clip(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def median_of(values):
    return statistics.median(values) if values else 0.0


def line_slope(values):
    count = len(values)
    if count < 2:
        return 0.0
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    denom = sum((i - mean_x) ** 2 for i in range(count))
    if denom == 0:
        return 0.0
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom


def platform_drift(games):
    """Median half-over-half log change among established games."""
    changes = []
    for game in games:
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits < 25000:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) >= 8:
            half = len(daily) // 2
            first = sum(daily[:half])
            second = sum(daily[half:])
            if first > 0 and second > 0:
                changes.append(math.log((second + 1) / (first + 1)))
    if len(changes) < 5:
        return 0.0
    return statistics.median(changes)


def base_features(game, drift):
    daily = list(game.get("daily_visits") or [])
    visits = float(game.get("visits", 0) or 0)
    favorites = float(game.get("favorites", 0) or 0)
    session = float(game.get("avg_session_min", 0) or 0)
    age = float(game.get("days_since_release", 1) or 1)
    count = len(daily)
    active = [x for x in daily if x > 0]
    active_count = len(active)
    fav_share = favorites / max(visits, 1.0)
    last3 = daily[-3:] if count >= 3 else daily
    last7 = daily[-7:] if count >= 7 else daily
    prev3 = daily[-6:-3] if count >= 6 else daily[:3]
    med_active = median_of(active)
    recent = [x for x in last3 if x > 0]
    level = median_of(recent) if recent else med_active
    logs = [math.log(x + 1) for x in daily]
    first_active = next((i for i, x in enumerate(daily) if x > 0), 0)
    if count - first_active >= 3:
        slope_active = clip(line_slope(logs[first_active:]), -0.5, 0.5)
    else:
        slope_active = 0.0
    if active_count > 0:
        slope = clip(line_slope(logs), -0.5, 0.5) * (active_count / (active_count + 3.0))
    else:
        slope = 0.0
    slope7 = clip(line_slope(logs[-7:]), -0.5, 0.5) if count >= 4 else slope
    if count >= 4:
        half_ratio = clip(math.log((sum(daily[count // 2:]) + 1) / (sum(daily[:count // 2]) + 1)), -3, 3)
    else:
        half_ratio = 0.0
    accel = clip(math.log((sum(last3) + 1) / (sum(prev3) + 1)), -3, 3) if prev3 else 0.0
    ups = 0
    pairs = 0
    for i in range(1, count):
        if daily[i - 1] > 0 and daily[i] > 0:
            pairs += 1
            if daily[i] >= daily[i - 1]:
                ups += 1
    consistency = (ups / pairs) if pairs > 0 else 0.5
    peak = max(daily) if daily else 0
    peak_index = daily.index(peak) if daily else 0
    last_day = daily[-1] if daily else 0
    fade = clip(math.log((last_day + 1) / (peak + 1)), -4, 0) if peak > 0 else 0.0
    since_peak = (count - 1 - peak_index) if daily else 0
    spike = clip(math.log((peak + 1) / (med_active + 1)), 0, 5) if med_active > 0 else 0.0
    mean7 = sum(last7) / len(last7) if last7 else 0.0
    var7 = sum((x - mean7) ** 2 for x in last7) / len(last7) if last7 else 0.0
    cv = (math.sqrt(var7) / (mean7 + 1)) if last7 else 0.0
    need = max(100000 - visits, 0)
    req_ratio = clip(math.log((need / 30.0 + 1) / (level + 1)), -4, 6)
    growth = clip(slope_active if active_count >= 4 else slope, -0.2, 0.35)
    decaying_total = 0.0
    current = max(level, 0.0)
    for t in range(30):
        current = current * math.exp(growth * (0.92 ** t))
        decaying_total += current
    persistent_total = 0.0
    current = max(level, 0.0)
    for _ in range(30):
        current = current * math.exp(growth)
        persistent_total += current
    margin_flat = clip(math.log((visits + level * 30 + 1) / 100000.0), -6, 3)
    margin_growth = clip(math.log((visits + decaying_total + 1) / 100000.0), -6, 3)
    margin_persist = clip(math.log((visits + persistent_total + 1) / 100000.0), -6, 3)
    active_mean = (sum(active) / len(active)) if active else 0.0
    return {
        "logvis": math.log1p(visits) / 12.0,
        "favshare": fav_share * 10,
        "sess": session / 20.0,
        "logage": math.log1p(age) / 5.0,
        "level": math.log1p(level) / 9.0,
        "sum7": math.log1p(sum(last7)) / 11.0,
        "slope": slope * 5,
        "slope7": slope7 * 5,
        "slope_act": slope_active * 5,
        "half": half_ratio,
        "accel": accel,
        "consist": consistency * 2 - 1,
        "fade": fade,
        "sincepeak": since_peak / 14.0,
        "spike": spike,
        "cv": clip(cv, 0, 3),
        "mflat": margin_flat,
        "mgrow": margin_growth,
        "mpersist": margin_persist,
        "reqratio": req_ratio,
        "sl_fav": slope * fav_share * 50,
        "sl_sess": slope * session * 2,
        "fav_sess": fav_share * session / 2.0,
        "new": 1.0 if age <= 14 else 0.0,
        "day1": 1.0 if age <= 2 else 0.0,
        "old": 1.0 if age > 60 else 0.0,
        "nnz": active_count / 14.0,
        "drift": drift * 5,
        "sl_drift": slope * drift * 25,
        "actmean": math.log1p(active_mean) / 9.0,
        "smallgrow": (slope_active * 5) if level < 600 else 0.0,
        "lastday": math.log1p(last_day) / 9.0,
    }


FEATURE_ORDER = [
    "logvis", "favshare", "sess", "logage", "level", "sum7", "slope",
    "slope7", "slope_act", "half", "accel", "consist", "fade",
    "sincepeak", "spike", "cv", "mflat", "mgrow", "mpersist",
    "reqratio", "sl_fav", "sl_sess", "fav_sess", "new", "day1", "old",
    "nnz", "drift", "sl_drift", "actmean", "smallgrow", "lastday",
]
RANKED_KEYS = ["slope_act", "level", "favshare", "sess", "mgrow", "half"]


def percentile(sorted_values, value):
    if not sorted_values:
        return 0.5
    below = sum(1 for v in sorted_values if v <= value)
    return below / len(sorted_values)


def probability(features):
    total = BIAS
    for index, value in enumerate(features):
        total += WEIGHTS[index] * ((value - MEANS[index]) / STDS[index])
    return 1.0 / (1.0 + math.exp(-clip(total, -30, 30)))


def choose_picks(drift, ranked):
    """ranked: list of (game id, probability), best first."""
    if not ranked:
        return []
    if drift < -0.115:
        return [ranked[0][0]] if ranked[0][1] >= 0.85 else []
    if drift < -0.015:
        limit = 3
    elif drift <= 0.10:
        limit = 4
    else:
        limit = 10
    return [game_id for game_id, _prob in ranked[:limit]]


def solve_snapshot(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list) or not games:
        return []
    drift = platform_drift(games)
    eligible = []
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if isinstance(game_id, str) and visits < 25000:
            eligible.append(game)
    if not eligible:
        return []
    base = {g["id"]: base_features(g, drift) for g in eligible}
    columns = {key: sorted(base[g["id"]][key] for g in eligible) for key in RANKED_KEYS}
    scored = []
    for game in eligible:
        feats = base[game["id"]]
        vector = [feats[key] for key in FEATURE_ORDER]
        vector.extend(percentile(columns[key], feats[key]) for key in RANKED_KEYS)
        scored.append((game["id"], probability(vector)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return choose_picks(drift, scored)


def solve_file(input_path, output_path):
    picks = []
    try:
        with open(input_path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        picks = solve_snapshot(snapshot)
    except Exception:
        picks = []
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        solve_file(os.path.join(input_dir, name), os.path.join(output_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
