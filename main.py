#!/usr/bin/env python3
"""Undervisited Radar entry: rank sub-25k-visit games likeliest to pass 100k visits in 30 days.

Reads one snapshot JSON from the input directory (MAKEFUN_INPUT_DIR or /input, file <id>.in)
and writes {"ranked": [...]} to the output directory (MAKEFUN_OUTPUT_DIR or /output, <id>.out).
Optional argv: main.py [input_file_or_dir] [output_file_or_dir] for local runs.

Model: per-game features (sustained level, robust growth, spike shape, staying power,
30-day growth projection, week drift from established games) scored by a logistic
regression fitted on the 12 public practice snapshots. Pick count is chosen by
maximising the expected DCG-style score under the predicted probabilities, with an
empty list when the week's platform drift is at the nothing-broke-out level.
Standard library only. Deterministic (fixed-seed simulation for the pick count).
"""

import bisect
import json
import math
import os
import random
import statistics
import sys

# --------------------------------------------------------------------------
# Fitted logistic model (standardised features). Replaced with final weights
# fitted on all 12 practice snapshots; see README.md.
FEATURES = [
    "log_level5", "log_level3", "log_last7", "log_launch",
    "slope_ts", "slope_rec", "slope_early", "slope_excl",
    "slope_rel", "slope_excess", "r2",
    "proj96", "proj93", "proj_x_drift",
    "fav", "fav_shrunk", "sess", "stay",
    "log_age", "young", "young_lvl", "young_fav", "young_sess",
    "young_drift", "young_lvl_drift",
    "log_visits", "log_need_ratio",
    "spike_log", "decline", "dsp", "jump_last", "half_ratio",
    "sust", "maxshare", "drift", "na", "last_drop", "spike_fade",
    "pct_proj96", "pct_slope_ts", "pct_log_level5", "pct_stay",
    "accel", "last7_share", "slope3", "log_endpoint",
]
MEANS = [4.684679, 4.699264, 4.767969, 4.767969, 0.0081, 0.015292, 0.014093, 0.014922, 0.007511, 0.009143, 0.384771, -3.380142, -3.407118, 0.09267, 0.052467, 0.051361, 13.89871, 0.273752, 3.651685, 0.143656, 0.840288, 0.072459, 0.192133, -0.003354, -0.019637, 8.060291, -3.361427, 1.038555, 0.664495, 5.462796, 0.130765, 0.094554, 0.105806, 0.205903, -0.001043, 11.931613, 0.062796, 0.086022, 0.502581, 0.508879, 0.504278, 0.502581, 0.001199, 0.396416, 0.00924, 4.638675]
SDS = [1.51408, 1.531144, 1.549517, 1.549517, 0.093, 0.151009, 0.109839, 0.103885, 0.069976, 0.089415, 0.33523, 1.736393, 1.674672, 0.684172, 0.029847, 0.024163, 7.748136, 1.708729, 1.480906, 0.35074, 2.088886, 0.190885, 0.551369, 0.068443, 0.406259, 1.31499, 1.54425, 0.709853, 0.267728, 4.712191, 0.517485, 0.521092, 0.251252, 0.183199, 0.01847, 4.02776, 0.242595, 0.280396, 0.288671, 0.288525, 0.286988, 0.288671, 0.15929, 0.349632, 0.292384, 1.489553]
WEIGHTS = [0.083919, 0.086241, 0.007729, 0.007729, 0.078515, -0.133484, -0.116619, -0.055103, 0.514799, 0.017055, -0.079906, 0.467862, 0.420243, 0.15548, 0.096515, 0.109936, 0.000628, 0.052227, 0.057885, -0.059834, -0.079631, 0.141093, 0.145024, 0.178791, 0.10941, 0.108056, 0.076528, -0.126796, 0.208632, 0.063077, -0.024471, 0.193111, 0.36918, 0.329084, 0.312774, 0.175048, -0.287487, -0.517025, -0.181096, -0.109736, 0.303747, 0.44482, -0.04613, -0.208355, -0.163207, 0.211159]
BIAS = -5.36606
GBDT_BASE = -3.502284
GBDT_LR = 0.08
# Gradient-boosted depth-2 trees: leaf = float; split = [feature_idx, threshold, left, right].
TREES = [
[12, -2.002751, [14, 0.073326, -0.938365, -0.308873], [11, -0.417819, 0.407585, 8.680198]],
[38, 0.802263, [17, 1.657241, -0.930909, -0.285139], [11, -0.417819, 0.391174, 5.394106]],
[11, -1.958976, [14, 0.0729, -0.922411, -0.271261], [12, -0.624402, 0.382502, 3.955283]],
[38, 0.802263, [17, 1.657241, -0.914523, -0.248398], [32, 0.6, 0.590789, 3.676356]],
[12, -2.002751, [14, 0.073326, -0.905743, -0.237368], [17, -0.648588, -0.306559, 2.200788]],
[38, 0.802263, [17, 1.657241, -0.89766, -0.219317], [34, -0.003126, -0.240177, 2.032814]],
[38, 0.802263, [17, 1.657241, -0.887997, -0.20784], [4, 0.10397, -0.047385, 1.875223]],
[11, -1.958976, [14, 0.0729, -0.879706, -0.182204], [12, -0.624402, 0.0792, 1.78017]],
[38, 0.802263, [13, -0.632263, -0.087011, -0.847196], [32, 0.6, 0.217323, 1.824848]],
[12, -2.002751, [14, 0.073326, -0.861853, -0.138203], [17, -0.648588, -0.456696, 1.244287]],
[11, -1.958976, [13, -0.632263, -0.042968, -0.827143], [12, -1.474205, -0.642615, 0.991355]],
[38, 0.802263, [17, 1.657241, -0.843442, -0.086633], [34, 0.000152, -0.103921, 1.160191]],
[11, -1.958976, [14, 0.0729, -0.833089, -0.074499], [41, 0.357388, -0.408333, 0.907308]],
[34, 0.000152, [13, 0.010123, 0.154661, -0.823297], [28, 0.646396, -0.727689, 0.894114]],
[40, 0.653079, [10, 0.239696, -0.383676, -0.883308], [8, 0.089175, -0.238295, 1.085765]],
[11, -2.685513, [13, -0.754371, -0.224935, -0.836622], [17, 0.260657, -0.30862, 0.829419]],
[34, 0.000152, [13, 0.010123, 0.118098, -0.80024], [14, 0.047251, -0.277415, 0.962845]],
[40, 0.653079, [10, 0.239696, -0.32798, -0.869388], [8, 0.089175, -0.234713, 0.904139]],
[11, -2.685513, [13, -0.754371, -0.204268, -0.811856], [17, -0.554896, -0.471139, 0.59711]],
[34, 0.000152, [10, 0.777809, -0.733554, 0.183636], [28, 0.646396, -0.708722, 0.653563]],
[40, 0.653079, [10, 0.239696, -0.267271, -0.856869], [8, 0.089175, -0.225767, 0.75274]],
[14, 0.046925, [2, 6.170857, -0.838243, -0.024761], [11, -2.632444, -0.552719, 0.648099]],
[34, 0.000152, [13, 0.010123, 0.097356, -0.759174], [41, 0.652927, -0.137715, 0.847861]],
[40, 0.653079, [10, 0.239696, -0.213323, -0.840841], [9, 0.105031, -0.227924, 0.654174]],
[14, 0.046925, [2, 6.170857, -0.818912, -0.018331], [31, -0.089612, -0.667396, 0.52311]],
[34, 0.000152, [10, 0.777809, -0.695716, 0.18332], [28, 0.646396, -0.683678, 0.5128]],
[41, 0.653079, [2, 6.124371, -0.774181, 0.089916], [34, -0.021783, -0.696208, 0.553777]],
[34, -0.003126, [10, 0.761939, -0.741285, 0.019046], [14, 0.027144, -0.587925, 0.389397]],
[40, 0.653079, [10, 0.239696, -0.15191, -0.826721], [31, -0.073081, -0.650659, 0.370116]],
[14, 0.046925, [2, 6.170857, -0.787072, -0.017897], [10, 0.815732, -0.147673, 0.715889]],
[18, 4.271072, [34, -0.021783, -0.770023, 0.265234], -0.790646],
[31, -0.105361, [44, -0.143841, -0.155681, -0.793755], [14, 0.04733, -0.35563, 0.385753]],
[18, 4.271072, [41, 0.650526, -0.251214, 0.439645], -0.778554],
[28, 0.571429, [33, 0.105921, -0.08736, -0.783888], [2, 6.141605, -0.251963, 0.461399]],
[34, -0.021783, -0.78803, [17, 0.808179, -0.248835, 0.417526]],
[34, 0.000152, [10, 0.777809, -0.641566, 0.156073], [28, 0.646396, -0.657955, 0.38739]],
[31, -0.105361, [44, -0.143841, -0.120811, -0.770938], [39, 0.571429, 0.722903, -0.065184]],
[18, 4.271072, [34, -0.021783, -0.730964, 0.213719], -0.758729],
[2, 4.239063, -0.751061, [34, -0.021783, -0.717155, 0.199379]],
[31, -0.105361, [44, -0.143841, -0.107433, -0.754599], [14, 0.026368, -0.598243, 0.232445]],
[18, 4.271072, [14, 0.026367, -0.585768, 0.210453], -0.739997],
[28, 0.571429, [33, 0.105921, -0.029539, -0.750056], [2, 6.141605, -0.252503, 0.390695]],
[2, 4.239063, -0.727266, [34, -0.021783, -0.70288, 0.173304]],
[31, -0.105361, [44, -0.143841, -0.085512, -0.736856], [39, 0.571429, 0.682366, -0.093168]],
[18, 4.271072, [14, 0.026367, -0.570524, 0.191021], -0.718549],
[2, 4.239063, -0.711051, [34, -0.021783, -0.687276, 0.156981]],
[28, 0.571429, [33, 0.105921, -0.003716, -0.72991], [41, 0.648274, -0.253277, 0.352641]],
[34, 0.000152, [10, 0.777809, -0.600598, 0.166957], [10, 0.22483, 0.709474, -0.063237]],
[2, 4.239063, -0.696521, [39, 0.851429, -0.205476, 0.317849]],
[31, -0.105361, [44, -0.143841, -0.052799, -0.711991], [39, 0.571429, 0.650182, -0.100126]],
[18, 4.271072, [14, 0.026367, -0.545146, 0.173041], -0.690709],
[10, 0.803708, [10, 0.200069, 0.201135, -0.726355], [38, 0.90742, -0.608678, 0.65292]],
[34, -0.021783, -0.69011, [17, 0.808179, -0.230196, 0.298076]],
[2, 4.239063, -0.67536, [34, -0.021783, -0.645796, 0.133557]],
[18, 4.271072, [14, 0.026367, -0.52827, 0.156137], -0.668137],
[28, 0.571429, [33, 0.105921, 0.040537, -0.696309], [2, 6.141605, -0.23489, 0.306604]],
[34, 0.000152, [10, 0.777809, -0.562666, 0.144048], [10, 0.22483, 0.618484, -0.070781]],
[31, -0.105361, [44, -0.143841, -0.013936, -0.686213], [6, 0.024758, 0.580346, -0.116881]],
[10, 0.803708, [9, 0.003126, 0.28127, -0.599176], [38, 0.90742, -0.579941, 0.597401]],
[14, 0.026303, [18, 2.397895, -0.014406, -0.678336], [10, 0.804101, -0.18542, 0.364532]],
[2, 4.239063, -0.648437, [14, 0.047016, -0.280559, 0.206132]],
[31, -0.105361, [44, -0.143841, -0.008256, -0.672162], [6, 0.024758, 0.549506, -0.115261]],
[18, 4.271072, [39, 0.861702, -0.181677, 0.278469], -0.642559],
[34, -0.021783, -0.643953, [14, 0.026364, -0.49482, 0.141784]],
[2, 4.239063, -0.631401, [39, 0.851429, -0.179407, 0.25745]],
[41, 0.653079, [2, 6.124371, -0.653395, 0.103655], [39, 0.535299, 0.702846, -0.073272]],
[28, 0.571429, [2, 4.328373, 0.085169, -0.666572], [34, 0.003067, -0.202832, 0.276529]],
[18, 4.271072, [14, 0.026367, -0.476304, 0.134715], -0.620473],
[34, -0.021783, -0.625222, [28, 0.6, -0.528228, 0.121136]],
[2, 4.239063, -0.611038, [39, 0.851429, -0.172573, 0.238763]],
[41, 0.653079, [2, 6.124371, -0.634368, 0.093187], [39, 0.535299, 0.672551, -0.083038]],
[31, -0.105361, [44, -0.143841, 0.025051, -0.647768], [6, 0.024758, 0.549976, -0.126149]],
[10, 0.803708, [10, 0.200069, 0.184709, -0.670088], [38, 0.90742, -0.558263, 0.527246]],
[14, 0.026303, [18, 2.397895, 0.029336, -0.634246], [10, 0.804101, -0.165278, 0.312492]],
[34, -0.021783, -0.605578, [14, 0.026364, -0.452876, 0.122707]],
[40, 0.354022, -0.59558, [39, 0.569149, 0.365006, -0.091727]],
[18, 4.271072, [7, -0.020032, -0.47513, 0.120947], -0.589466],
[34, -0.021783, -0.590832, [28, 0.6, -0.49505, 0.104369]],
[41, 0.653079, [2, 6.124371, -0.611753, 0.083975], [39, 0.535299, 0.620639, -0.088911]],
[31, -0.105361, [44, -0.143841, 0.048996, -0.628352], [6, 0.024758, 0.498463, -0.124726]],
[18, 4.271072, [39, 0.861702, -0.169143, 0.239157], -0.579207],
[26, -3.88831, -0.571471, [38, 0.463415, 0.783273, -0.02718]],
[34, -0.021783, -0.576296, [14, 0.026364, -0.434621, 0.113652]],
[13, -0.41421, [10, 0.229324, 1.109052, -0.548049], [45, 6.143034, -0.530727, 0.111594]],
[10, 0.803708, [13, -0.523317, 0.654061, -0.377178], [38, 0.90742, -0.530034, 0.482817]],
[18, 4.271072, [39, 0.547486, 0.358855, -0.091499], -0.563187],
[14, 0.026303, [13, 0.109388, -0.648201, 0.008128], [10, 0.804101, -0.153514, 0.289776]],
[31, -0.105361, [44, -0.143841, 0.059945, -0.609562], [6, 0.024758, 0.483646, -0.121159]],
[40, 0.354022, -0.557935, [38, 0.465753, 0.747853, -0.022356]],
[6, -0.019789, [14, 0.073734, -0.702354, 0.227008], [4, 0.0, 0.819354, -0.078709]],
[18, 4.271072, [39, 0.861702, -0.159056, 0.239345], -0.550947],
[34, -0.021783, -0.553124, [14, 0.026364, -0.40973, 0.111226]],
[26, -3.88831, -0.544067, [38, 0.673913, 0.51487, -0.045718]],
[18, 4.271072, [7, -0.020032, -0.442521, 0.111268], -0.538683],
[41, 0.653079, [2, 6.124371, -0.581383, 0.086101], [39, 0.535299, 0.556175, -0.079731]],
[10, 0.803708, [13, -0.523317, 0.610132, -0.355372], [39, 0.850523, -0.545247, 0.442154]],
[38, 0.352214, -0.533608, [16, 16.3, -0.169935, 0.260395]],
[34, -0.021783, -0.535636, [28, 0.6, -0.456255, 0.096798]],
[14, 0.026303, [18, 2.397895, 0.099379, -0.576308], [10, 0.804101, -0.14017, 0.261064]],
[6, 0.020756, [10, 0.224593, 0.607082, -0.522511], [39, 0.874059, -0.615391, 0.198808]],
[2, 4.239063, -0.520275, [38, 0.458101, 0.69095, -0.026548]],
[34, 0.000152, [10, 0.777809, -0.442911, 0.11949], [28, 0.646396, -0.544675, 0.190995]],
[6, 0.020756, [25, 8.269757, 0.742614, -0.292816], [39, 0.874059, -0.590534, 0.180229]],
[14, 0.026303, [13, 0.109388, -0.61183, 0.024886], [27, 0.813838, -0.219486, 0.195604]],
[38, 0.352214, -0.514725, [16, 16.3, -0.163327, 0.239242]],
[13, -0.41421, [10, 0.229324, 0.906236, -0.524167], [0, 6.206979, -0.421077, 0.151428]],
[6, -0.019789, [15, 0.068115, -0.675367, 0.217367], [4, 0.0, 0.760044, -0.08283]],
[34, -0.021783, -0.516608, [13, 0.244989, -0.031481, 0.485973]],
[27, 0.813835, [6, 0.003741, 0.283649, -0.612391], [39, 0.871476, -0.297535, 0.442662]],
[14, 0.026303, [18, 2.397895, 0.098428, -0.558583], [27, 0.813838, -0.202245, 0.187727]],
[31, -0.105361, [44, -0.143841, 0.113714, -0.575913], [6, 0.024758, 0.428643, -0.117047]],
[40, 0.354022, -0.504631, [38, 0.465753, 0.68497, -0.024736]],
[6, -0.019789, [14, 0.073734, -0.665039, 0.212109], [4, 0.0, 0.674673, -0.071556]],
[18, 4.271072, [33, 0.103758, 0.493759, -0.033683], -0.50294],
[34, 0.000152, [10, 0.777809, -0.422424, 0.114153], [28, 0.646396, -0.526632, 0.186521]],
[38, 0.352214, -0.494554, [16, 16.3, -0.153653, 0.230431]],
[34, -0.021783, -0.497547, [13, 0.244989, -0.029712, 0.464181]],
[14, 0.026303, [18, 2.397895, 0.092524, -0.536574], [27, 0.813838, -0.192712, 0.177577]],
[26, -1.952294, [6, 0.016368, 0.406627, -0.491222], [8, 0.09491, -0.221195, 0.466379]],
[38, 0.352214, -0.486317, [16, 16.3, -0.144806, 0.216596]],
]

# Week drift (median log-slope of established games) at/below this level means
# a nothing-broke-out week on the practice snapshots: answer with an empty list.
DRIFT_EMPTY = -0.0168


def slope_log(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def theil_sen(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in vals]
    slopes = [(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    return statistics.median(slopes)


def r2_log(vals):
    n = len(vals)
    if n < 3:
        return 0.0
    ys = [math.log(v + 1) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    b = sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den
    a = my - b * mx
    ss_res = sum((y - (a + b * i)) ** 2 for i, y in enumerate(ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def week_drift(games):
    slopes = [slope_log(g["daily_visits"]) for g in games if g["visits"] >= 25000]
    return statistics.median(slopes) if slopes else 0.0


def project(level, g_eff, drift, decay, visits):
    total = 0.0
    cur = max(level, 0.0)
    gg = g_eff
    for _ in range(30):
        cur = min(cur * math.exp(gg), 2000000.0)
        total += cur
        gg = drift + (gg - drift) * decay
    return math.log((total + 1.0) / (max(1.0, 100000 - visits) + 1.0))


def extract(g, drift):
    d = g["daily_visits"]
    age = g["days_since_release"]
    v = g["visits"]
    n = len(d)
    start = max(0, n - age) if age < n else 0
    act = d[start:] or d
    na = len(act)
    last3med = statistics.median(act[-3:])
    last5med = statistics.median(act[-5:])
    last7mean = sum(act[-7:]) / len(act[-7:])
    baseline = statistics.median(act[: max(1, na - 5)]) if na > 5 else statistics.median(act)
    peak = max(act)
    pk_idx = act.index(peak)
    dsp = na - 1 - pk_idx
    decline = act[-1] / (peak + 1) if dsp > 0 else 1.0
    spike_ratio = peak / (baseline + 10)
    sl_ts = theil_sen(act)
    sl_rec = slope_log(act[-7:]) if na >= 4 else slope_log(act)
    sl_early = slope_log(act[:-4]) if na >= 7 else slope_log(act)
    excl = [x for i, x in enumerate(act) if i != pk_idx]
    sl_excl = slope_log(excl) if len(excl) >= 2 else sl_ts
    fav = g["favorites"] / max(1, v)
    sess = g["avg_session_min"]
    fav_shrunk = (g["favorites"] + 500 * 0.047) / (v + 500)
    need_daily = max(1.0, (100000 - v) / 30.0)
    spike_fade = spike_ratio > 4 and dsp >= 1 and decline < 0.75 and age >= 7
    level = last5med
    if spike_fade:
        level = min(level, baseline * 1.5 + 20)
    w = na / (na + 3.0)
    g_eff = drift + (sl_ts - drift) * w
    if spike_fade:
        g_eff = min(g_eff, drift + 0.01)
    g_eff = max(-0.15, min(0.35, g_eff))
    proj96 = project(level, g_eff, drift, 0.96, v)
    proj93 = project(level, g_eff, drift, 0.93, v)
    jump_last = (act[-1] + 1) / (statistics.median(act[-4:-1]) + 1) if na >= 4 else 1.0
    half = max(1, na // 2)
    half_ratio = (
        math.log((statistics.median(act[half:]) + 1) / (statistics.median(act[:half]) + 1))
        if na >= 2
        else 0.0
    )
    sust = sum(1 for x in act[-5:] if x > 2 * baseline + 20) / len(act[-5:])
    maxshare = peak / max(1, sum(act))
    young = 1.0 if age <= 5 else 0.0
    launch_level = sum(act) / na if na <= 6 else last7mean
    rel = min(1.0, na / 7.0)
    accel = sl_rec - sl_early
    last7_share = sum(act[-7:]) / max(1, v)
    sl3 = slope_log(act[-3:]) if na >= 3 else 0.0
    if na >= 2:
        ys = [math.log(x + 1) for x in act]
        inter = statistics.median([ys[i] - sl_ts * i for i in range(na)])
        endpoint = math.exp(inter + sl_ts * (na - 1)) - 1
    else:
        endpoint = act[-1]
    return {
        "log_level5": math.log(last5med + 1),
        "log_level3": math.log(last3med + 1),
        "log_last7": math.log(last7mean + 1),
        "log_launch": math.log(launch_level + 1),
        "slope_ts": sl_ts,
        "slope_rec": sl_rec,
        "slope_early": sl_early,
        "slope_excl": sl_excl,
        "slope_rel": sl_ts * rel,
        "slope_excess": sl_ts - drift,
        "r2": r2_log(act),
        "proj96": proj96,
        "proj93": proj93,
        "proj_x_drift": proj96 * drift * 10,
        "fav": fav,
        "fav_shrunk": fav_shrunk,
        "sess": sess,
        "stay": (fav_shrunk - 0.047) / 0.03 + (sess - 13.0) / 7.0,
        "log_age": math.log(age + 1),
        "young": young,
        "young_lvl": young * math.log(last5med + 1),
        "young_fav": young * fav_shrunk * 10,
        "young_sess": young * sess / 10,
        "young_drift": young * drift * 10,
        "young_lvl_drift": young * math.log(last5med + 1) * drift * 10,
        "log_visits": math.log(v + 1),
        "log_need_ratio": math.log((last5med + 1) / (need_daily + 1)),
        "spike_log": math.log(spike_ratio + 1),
        "decline": decline,
        "dsp": float(dsp),
        "jump_last": math.log(jump_last + 0.1),
        "half_ratio": half_ratio,
        "sust": sust,
        "maxshare": maxshare,
        "drift": drift,
        "na": float(na),
        "last_drop": 1.0 if jump_last <= 0.6 else 0.0,
        "spike_fade": 1.0 if spike_fade else 0.0,
        "accel": accel,
        "last7_share": last7_share,
        "slope3": sl3,
        "log_endpoint": math.log(max(0.0, endpoint) + 1),
    }


def add_ranks(rows):
    for key in ("proj96", "slope_ts", "log_level5", "stay"):
        vals = sorted(r[key] for r in rows)
        m = len(vals)
        for r in rows:
            r["pct_" + key] = bisect.bisect_right(vals, r[key]) / m if m else 0.0


def tree_value(node, vec):
    while isinstance(node, list):
        node = node[2] if vec[node[0]] <= node[1] else node[3]
    return node


def predict(feats):
    vec = [feats[name] for name in FEATURES]
    z = BIAS
    for i in range(len(FEATURES)):
        sd = SDS[i] if SDS[i] != 0 else 1.0
        z += WEIGHTS[i] * (vec[i] - MEANS[i]) / sd
    z = max(-30.0, min(30.0, z))
    p_log = 1.0 / (1.0 + math.exp(-z))
    f = GBDT_BASE
    for tree in TREES:
        f += GBDT_LR * tree_value(tree, vec)
    f = max(-30.0, min(30.0, f))
    p_gbdt = 1.0 / (1.0 + math.exp(-f))
    return 0.5 * p_log + 0.5 * p_gbdt


def choose_k(probs_sorted, drift):
    """Pick count maximising expected score under independent Bernoulli(probs)."""
    if drift < DRIFT_EMPTY or not probs_sorted:
        return 0
    pool = probs_sorted[:40]
    tail = max(0.0, sum(probs_sorted) - sum(pool))
    rng = random.Random(12345)
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    ideal = [sum(weights[:n]) for n in range(11)]
    nsim = 600
    # Pre-draw simulations once, reuse for every k.
    sims = []
    for _ in range(nsim):
        hits = [1 if rng.random() < p else 0 for p in pool]
        # Poisson tail (Knuth) for breakouts outside the pool.
        extra = 0
        if tail > 0:
            limit = math.exp(-tail)
            prod = 1.0
            while True:
                prod *= rng.random()
                if prod <= limit:
                    break
                extra += 1
                if extra > 30:
                    break
        sims.append((hits, extra))
    best_k, best_e = 0, -1.0
    for k in range(0, min(10, len(pool)) + 1):
        tot = 0.0
        for hits, extra in sims:
            nbo = sum(hits) + extra
            if k == 0:
                tot += 1.0 if nbo == 0 else 0.0
            else:
                gain = sum(weights[i] for i in range(k) if hits[i])
                nn = max(k, min(nbo, 10))
                tot += gain / ideal[nn] if ideal[nn] > 0 else 0.0
        e = tot / nsim
        if e > best_e:
            best_e, best_k = e, k
    # Cap by the expected breakout count, which on held-out practice weeks
    # matched the simulation optimum and avoids over-picking in quiet weeks.
    k_sum = max(0, min(10, round(sum(probs_sorted))))
    k = min(best_k, k_sum)
    # Never answer empty outside a nothing-broke-out week when the top game
    # has a real chance: an empty list scores 0 whenever anything broke out.
    if k == 0 and probs_sorted and probs_sorted[0] >= 0.20:
        k = 1
    return k


def solve(snapshot):
    games = snapshot["games"]
    drift = week_drift(games)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    rows = [extract(g, drift) for g in eligible]
    add_ranks(rows)
    scored = [(predict(r), g["id"]) for r, g in zip(rows, eligible)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    k = choose_k(probs, drift)
    return [gid for _, gid in scored[:k]]


def run_one(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = solve(snapshot)
        # Final safety pass: unique, at most 10, all eligible ids of this snapshot.
        visits = {g["id"]: g["visits"] for g in snapshot["games"]}
        seen = set()
        clean = []
        for pid in picks:
            if pid in seen or pid not in visits or visits[pid] >= 25000:
                continue
            seen.add(pid)
            clean.append(pid)
        picks = clean[:10]
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    in_arg = argv[1] if len(argv) > 1 else None
    out_arg = argv[2] if len(argv) > 2 else None
    in_dir = in_arg or os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = out_arg or os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isfile(in_dir):
        if os.path.isdir(out_dir):
            stem = os.path.splitext(os.path.basename(in_dir))[0]
            run_one(in_dir, os.path.join(out_dir, stem + ".out"))
        else:
            run_one(in_dir, out_dir)
        return 0
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[: -len(".in")]
        run_one(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
