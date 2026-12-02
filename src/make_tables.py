"""Regenerate every table, figure, statistical test and in-text number of the paper from result JSONs.
Usage (from src/):  python make_tables.py [results_dir]     default results_dir = ../results/v1_tennis/final
Writes ../out/tables/*.tex, ../out/figs/*.pdf, ../out/stats.json, ../out/numbers.tex. No GPU needed.
The constant-guess baseline needs the prepared dataset (data/tennis_256x144.npz); it is skipped if missing.
Statistics: per-clip errors averaged over seeds, paired two-sided Wilcoxon, Holm over the 14 conditions, 95% bootstrap CI."""
import glob, json, os, re, sys, zlib
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "v1_tennis", "final")
OUT = os.path.join(HERE, "..", "out")
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)

runs, meta = defaultdict(list), defaultdict(list)
for f in sorted(glob.glob(os.path.join(R, "*.json"))):
    d = json.load(open(f))
    if "test" not in d:
        continue
    name = re.sub(r"_s\d+$", "", d["tag"]) if "tag" in d else d["model"]
    runs[name].append(d["test"]); meta[name].append(d)
ORDER = ["frame", "frame_ema", "featlstm", "ar_tf", "ar_fr", "ar_ss", "orig_ss", "tracknet", "ours"]
models = [m for m in ORDER if m in runs] + sorted(m for m in runs if m not in ORDER)
conds = list(runs["hintNL"][0].keys())
PROPOSED = "hintNL"

NAME = {"frame": "Per-frame", "frame_ema": "Per-frame + EMA", "tracknet": "TrackNet-style",
        "tracknetv2": "TrackNetV2", "hintNLTF": "Hint-TF", "hintNLCT": "Hint-Noise", "hintNL": "Hint-SS",
        "hint": "Hint-SS + LSTM"}
CNAME = {"clean_0": "Clean", "down_2": r"Down $\times$2", "down_4": r"Down $\times$4", "down_8": r"Down $\times$8",
         "noise_0.05": r"Noise $\sigma{=}0.05$", "noise_0.1": r"Noise $\sigma{=}0.1$", "noise_0.2": r"Noise $\sigma{=}0.2$",
         "blur_1.0": r"Blur $\sigma{=}1$", "blur_2.0": r"Blur $\sigma{=}2$", "blur_4.0": r"Blur $\sigma{=}4$",
         "jpeg_20": r"JPEG $q{=}20$$^\dagger$", "jpeg_8": r"JPEG $q{=}8$$^\dagger$",
         "lowlight_0.3": r"Low light $\times0.3$$^\dagger$", "lowlight_0.12": r"Low light $\times0.12$$^\dagger$"}
UNSEEN = [c for c in conds if c.startswith(("jpeg", "lowlight"))]
SEEN_DEG = [c for c in conds if c not in UNSEEN and c != "clean_0"]


def stat(m, c, key="mean_px"):
    v = [r[c][key] for r in runs[m]]
    return float(np.mean(v)), float(np.std(v, ddof=1))  # sample SD over seeds


def seed_avgs(m, cs):  # per-seed average over conditions -> mean, sample SD over seeds
    v = [np.mean([r[c]["mean_px"] for c in cs]) for r in runs[m]]
    return float(np.mean(v)), float(np.std(v, ddof=1)), [float(x) for x in v]


# chance level: always predict the mean visible ball position of the training games
DATA = os.path.join(HERE, "data", "tennis_256x144.npz")
if os.path.exists(DATA):
    _d = np.load(DATA, mmap_mode="r")
    _g, _l = _d["game"], np.asarray(_d["labels"])
    _u = sorted(set(_g.tolist()), key=lambda s: int("".join(ch for ch in s if ch.isdigit())))
    _v = _l[:, 2] > 0.5; _tr = np.isin(_g, _u[:-3]); _te = np.isin(_g, _u[-2:])
    _c = _l[_tr & _v, :2].mean(0)
    CHANCE = float(np.sqrt(((_l[_te & _v, 0] - _c[0]) * 1280) ** 2 + ((_l[_te & _v, 1] - _c[1]) * 720) ** 2).mean())
else:
    CHANCE = 157.1  # value computed from the prepared dataset; prepare the data to recompute it


def per_clip(m, c):
    return np.mean([r[c]["per_clip"] for r in runs[m]], axis=0)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j]); adj[j] = min(1, run)
    return adj


# ---- statistics, identical procedure and RNG order to analyze.py
tests = {}
for m in models:
    if m == PROPOSED:
        continue
    rng = np.random.default_rng(zlib.crc32(m.encode()))  # bootstrap seed fixed per compared model
    rows, ps = [], []
    for c in conds:
        d = per_clip(PROPOSED, c) - per_clip(m, c)
        boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        rows.append([float(d.mean()), *map(float, np.percentile(boots, [2.5, 97.5]))])
        ps.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
    adj = holm(np.array(ps))
    tests[m] = {c: dict(diff=r[0], lo=r[1], hi=r[2], p=float(p)) for c, r, p in zip(conds, rows, adj)}


def verdict(m, c):  # +1: Hint-SS significantly better, -1: significantly worse, 0: n.s.
    t = tests[m][c]
    if t["p"] < 0.05 and t["hi"] < 0:
        return 1
    if t["p"] < 0.05 and t["lo"] > 0:
        return -1
    return 0


def tally(m):
    v = [verdict(m, c) for c in conds]
    return v.count(1), v.count(0), v.count(-1)


json.dump(dict(tests=tests, n_clips=len(per_clip(PROPOSED, "clean_0"))), open(os.path.join(OUT, "stats.json"), "w"), indent=1)

# ---- Table 1: main comparison (the two questions of Section 6.1-6.2: no-hint twin and TrackNetV2)
main = ["tracknet", "tracknetv2", "hintNL"]
L = [r"\begin{tabular}{lccccc}", r"\toprule",
     r" & \multicolumn{3}{c}{Mean error (px) $\downarrow$} & \multicolumn{2}{c}{$\Delta$ = Hint-SS $-$ baseline} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
     r"Condition & TrackNet-style & TrackNetV2 & Hint-SS & vs.\ TrackNet-style & vs.\ TrackNetV2 \\", r"\midrule"]
for c in conds:
    best = min(main, key=lambda m: stat(m, c)[0])
    cells = []
    for m in main:
        mu, sd = stat(m, c)
        s = f"{mu:.1f}" + r"{\scriptsize$\pm$" + f"{sd:.1f}" + "}"
        cells.append(r"\textbf{" + s + "}" if m == best else s)
    for b in ["tracknet", "tracknetv2"]:
        t = tests[b][c]; v = verdict(b, c)
        cells.append(f"{t['diff']:+.1f}" + (r"$^\ast$" if v != 0 else ""))
    L.append(CNAME[c] + " & " + " & ".join(cells) + r" \\")
    if c == "clean_0":
        L.append(r"\midrule")
L.append(r"\midrule")
cells = []
avgs = {m: seed_avgs(m, conds) for m in main}
bestm = min(main, key=lambda m: avgs[m][0])
for m in main:
    s = f"{avgs[m][0]:.1f}" + r"{\scriptsize$\pm$" + f"{avgs[m][1]:.1f}" + "}"
    cells.append(r"\textbf{" + s + "}" if m == bestm else s)
for b in ["tracknet", "tracknetv2"]:
    w, n, l = tally(b)
    cells.append(f"{w} / {n} / {l}")
L.append(r"Average of 14 & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "main.tex"), "w").write("\n".join(L) + "\n")

# ---- Table 5 (appendix): all baselines, mean +- SD, and Hint-SS significance tally per model
full = ["frame", "frame_ema", "tracknet", "tracknetv2", "hint", "hintNL"]
L = [r"\begin{tabular}{l" + "c" * len(full) + "}", r"\toprule",
     r"Condition & " + " & ".join(NAME[m] for m in full) + r" \\", r"\midrule"]
for c in conds:
    best = min(full, key=lambda m: stat(m, c)[0])
    cells = []
    for m in full:
        mu, sd = stat(m, c)
        s = f"{mu:.1f}" + r"{\scriptsize$\pm$" + f"{sd:.1f}" + "}"
        cells.append(r"\textbf{" + s + "}" if m == best else s)
    L.append(CNAME[c] + " & " + " & ".join(cells) + r" \\")
    if c == "clean_0":
        L.append(r"\midrule")
L.append(r"\midrule")
avgs = {m: seed_avgs(m, conds) for m in full}
bestm = min(full, key=lambda m: avgs[m][0])
cells = []
for m in full:
    s = f"{avgs[m][0]:.1f}" + r"{\scriptsize$\pm$" + f"{avgs[m][1]:.1f}" + "}"
    cells.append(r"\textbf{" + s + "}" if m == bestm else s)
L.append(r"Average of 14 & " + " & ".join(cells) + r" \\")
L.append(r"Hint-SS: better / n.s. / worse & " + " & ".join("{} / {} / {}".format(*tally(m)) if m != PROPOSED else "---" for m in full) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "main_full.tex"), "w").write("\n".join(L) + "\n")

# ---- Table 2: ablation (how the hint is trained)
abl = ["tracknet", "hintNLTF", "hintNLCT", "hintNL"]
DESC = {"tracknet": "none (no hint channel)", "hintNLTF": "teacher forcing: always ground truth",
        "hintNLCT": "ground truth + CenterTrack-style noise", "hintNL": "scheduled sampling (ours)",
        "hint": "scheduled sampling, + LSTM and causal refiner"}
L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r"Model & Hint fed during training & Clean & Seen deg. & Unseen deg. & All 14 (seed SD) & Hint-SS: better / n.s. / worse \\", r"\midrule"]
for m in abl:
    cl = stat(m, "clean_0")[0]
    sd_ = seed_avgs(m, SEEN_DEG)[0]; un = seed_avgs(m, UNSEEN)[0]; a = seed_avgs(m, conds)
    if m == PROPOSED:
        tv = "---"
    else:
        w_, n_, l_ = tally(m)
        tv = f"{w_} / {n_} / {l_}"
    L.append(f"{NAME[m]} & {DESC[m]} & {cl:.1f} & {sd_:.1f} & {un:.1f} & {a[0]:.1f} ({a[1]:.1f}) & {tv}" + r" \\")
    if m == "tracknet":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "ablation.tex"), "w").write("\n".join(L) + "\n")

# ---- Table 3: precision vs. reliability (secondary metrics)
sec = ["tracknet", "tracknetv2", "hintNL"]
DEG = [c for c in conds if c != "clean_0"]
L = [r"\begin{tabular}{l cccc cccc}", r"\toprule",
     r" & \multicolumn{4}{c}{Clean} & \multicolumn{4}{c}{Average of 13 degraded conditions} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
     r"Model & Mean$\downarrow$ & Median$\downarrow$ & Acc@10$\uparrow$ & Jitter$\downarrow$ & Mean$\downarrow$ & Median$\downarrow$ & Acc@10$\uparrow$ & Jitter$\downarrow$ \\",
     r"\midrule"]
SEC = {}
for m in sec:
    f = lambda cs, k: float(np.mean([stat(m, c, k)[0] for c in cs]))
    vals = [f(["clean_0"], "mean_px"), f(["clean_0"], "median_px"), 100 * f(["clean_0"], "acc10"), f(["clean_0"], "accel_err"),
            f(DEG, "mean_px"), f(DEG, "median_px"), 100 * f(DEG, "acc10"), f(DEG, "accel_err")]
    SEC[m] = vals
for j in range(8):
    col = [SEC[m][j] for m in sec]
    best = max(col) if j in (2, 6) else min(col)
    for m in sec:
        SEC[m].append(SEC[m][j] == best)
for m in sec:
    v = SEC[m]
    cells = []
    for j in range(8):
        s = f"{v[j]:.1f}"
        cells.append(r"\textbf{" + s + "}" if v[8 + j] else s)
    L.append(NAME[m] + " & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "secondary.tex"), "w").write("\n".join(L) + "\n")

# ---- Table 4 (appendix): tuning budget and compute
tm = lambda m: float(np.mean([d["log"][-1]["min"] for d in meta[m] if d.get("log")])) if any(d.get("log") for d in meta[m]) else float("nan")
TUNE = [("Per-frame", "frame", "none (LR $3\\times10^{-4}$, default)", 0, "3,000"),
        ("Per-frame + EMA", "frame", "$\\alpha\\in\\{0.3,0.5,0.7,0.9\\}$ (evaluation only)", 4, "(same model)"),
        ("TrackNet-style", "tracknet", "LR $\\in\\{1.5,3,6\\}\\times10^{-4}$", 3, "3,000"),
        ("TrackNetV2", "tracknetv2", "LR $\\in\\{0.3,1,3\\}\\times10^{-3}$; steps $\\in\\{3\\text{k},12\\text{k}\\}$", 4, "12,000"),
        ("Hint-SS + LSTM", "hint", "LR $\\in\\{3,6\\}\\times10^{-4}$", 2, "3,000"),
        ("Hint-SS / -TF / -Noise", "hintNL", "LR reused from Hint-SS + LSTM", 0, "3,000"),
        ("Earlier LSTM design (App.~D)", "ours", "LR, refiner, coin, schedule, feedback noise, \\dots", 12, "3,000")]
L = [r"\begin{tabular}{lllcc}", r"\toprule", r"Model & Search (validation game only) & Selected & Trials & Steps \\", r"\midrule"]
SEL = {"frame": "$3\\times10^{-4}$", "tracknet": "$6\\times10^{-4}$", "tracknetv2": "$10^{-3}$, 12k",
       "hint": "$6\\times10^{-4}$", "hintNL": "$6\\times10^{-4}$", "ours": "LR $6\\times10^{-4}$"}
for nm, m, grid, k, st in TUNE:
    sel = "$\\alpha=0.5$" if nm == "Per-frame + EMA" else SEL[m]
    L.append(f"{nm} & {grid} & {sel} & {k} & {st}" + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tables", "tuning.tex"), "w").write("\n".join(L) + "\n")

# ---- Figures (Okabe-Ito palette, vector PDF)
OI = {"frame_ema": "#999999", "tracknet": "#56B4E9", "tracknetv2": "#E69F00", "hintNLTF": "#CC79A7", "hintNL": "#0072B2"}
MK = {"frame_ema": "s", "tracknet": "^", "tracknetv2": "D", "hintNLTF": "v", "hintNL": "o"}
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
fams = [("down", "Downsampling factor", ["1", "2", "4", "8"]), ("noise", r"Gaussian noise $\sigma$", ["0", ".05", ".1", ".2"]),
        ("blur", r"Blur $\sigma$ (px)", ["0", "1", "2", "4"]), ("jpeg", "JPEG quality*", ["clean", "20", "8"]),
        ("lowlight", "Low-light gain*", ["1", ".3", ".12"])]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.4), sharey=True)
for ax, (k, xl, ticks) in zip(axes, fams):
    cs = ["clean_0"] + [c for c in conds if c.startswith(k)]
    for m in ["tracknet", "tracknetv2", "hintNL"]:
        mu = np.array([stat(m, c)[0] for c in cs]); sd = np.array([stat(m, c)[1] for c in cs])
        lab = {"tracknet": "No hint (TrackNet-style)", "tracknetv2": "TrackNetV2", "hintNL": "Hint-SS (ours)"}[m]
        ax.plot(range(len(cs)), mu, marker=MK[m], ms=3.5 if m == "hintNL" else 3, lw=2.0 if m == "hintNL" else 1.0, color=OI[m], label=lab,
                zorder=3 if m == "hintNL" else 2)
        ax.fill_between(range(len(cs)), mu - sd, mu + sd, color=OI[m], alpha=0.15, lw=0)
    ax.axhline(CHANCE, color="k", ls="--", lw=0.7)
    ax.axhspan(CHANCE, 400, color="#d6604d", alpha=0.08, lw=0)
    ax.set_ylim(30, 345)
    ax.set_xticks(range(len(cs))); ax.set_xticklabels(ticks); ax.set_xlabel(xl); ax.grid(alpha=0.25, lw=0.5)
axes[0].set_ylabel("Mean error (px)")
fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, fontsize=7.5, frameon=False, loc="upper center")
axes[0].text(0.05, 330, "worse than a\nconstant guess", fontsize=6.5, color="#b2182b", va="top")
plt.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0, 1, 0.9))
plt.savefig(os.path.join(OUT, "figs", "severity.pdf"))
plt.close()

fig, ax = plt.subplots(figsize=(3.4, 2.6))
for i, c in enumerate(conds):
    t = tests["tracknetv2"][c]; v = verdict("tracknetv2", c)
    col = "#0072B2" if v == 1 else ("#D55E00" if v == -1 else "#999999")
    ax.errorbar(t["diff"], i, xerr=[[t["diff"] - t["lo"]], [t["hi"] - t["diff"]]], fmt="o", ms=3, color=col, capsize=2, lw=0.9)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(range(len(conds)))
LAB = {"clean_0": "Clean", "down_2": "Down ×2", "down_4": "Down ×4", "down_8": "Down ×8", "noise_0.05": "Noise σ=0.05",
       "noise_0.1": "Noise σ=0.1", "noise_0.2": "Noise σ=0.2", "blur_1.0": "Blur σ=1", "blur_2.0": "Blur σ=2",
       "blur_4.0": "Blur σ=4", "jpeg_20": "JPEG q=20*", "jpeg_8": "JPEG q=8*", "lowlight_0.3": "Low light ×0.3*",
       "lowlight_0.12": "Low light ×0.12*"}
ax.set_yticklabels([LAB[c] for c in conds], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Hint-SS − TrackNetV2 (px)")
ax.grid(alpha=0.25, lw=0.5, axis="x")
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, "figs", "delta_tnv2.pdf"))
plt.close()

# Figure: ablation of how the hint is trained -- one dot per seed, bar = mean over seeds
ABL = [("tracknet", "No hint"), ("hintNLTF", "Hint-TF"), ("hintNLCT", "Hint-Noise"), ("hintNL", "Hint-SS")]
ABL = [(m, l) for m, l in ABL if m in runs]
ACOL = {"tracknet": "#56B4E9", "hintNLTF": "#CC79A7", "hintNLCT": "#009E73", "hintNL": "#0072B2", "hint": "#999999"}
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=True)
for ax, (title, cs) in zip(axes, [("Clean", ["clean_0"]), ("Average of 14", conds)]):
    for i, (m, _) in enumerate(ABL):
        v = seed_avgs(m, cs)[2]
        ax.scatter([i] * len(v), v, s=14, color=ACOL[m], zorder=3, edgecolor="white", lw=0.4)
        ax.hlines(np.mean(v), i - 0.3, i + 0.3, color=ACOL[m], lw=1.6)
    ax.axhline(CHANCE, color="k", ls="--", lw=0.7)
    ax.set_xticks(range(len(ABL))); ax.set_xticklabels([l for _, l in ABL], rotation=60, ha="right", fontsize=7)
    ax.set_title(title, fontsize=8); ax.grid(alpha=0.25, lw=0.5, axis="y")
    ax.axhspan(CHANCE, 300, color="#d6604d", alpha=0.08, lw=0); ax.set_ylim(30, 290)
    if title != "Clean":
        for i, (m, _) in enumerate(ABL):
            note = {"hintNLTF": "all seeds\nfail", "hintNLCT": "1 seed\nfails", "hintNL": "best,\nstable"}.get(m)
            if note:
                lo = m == "hintNL"; v = seed_avgs(m, cs)[2]
                ax.text(i, (min(v) - 9) if lo else (max(v) + 9), note, fontsize=5.5, ha="center", va="top" if lo else "bottom", color=ACOL[m])
axes[0].set_ylabel("Mean error (px)", fontsize=8)
axes[0].text(-0.4, CHANCE + 6, "constant guess", fontsize=6.5)
plt.tight_layout(pad=0.3, w_pad=0.4)
plt.savefig(os.path.join(OUT, "figs", "ablation.pdf"))
plt.close()

# ---- numbers.tex: every number quoted in the text, as macros
N = {}
def put(k, v, fmt="{:.1f}"):
    N[k] = fmt.format(v)
for m, tag in [("hintNL", "D"), ("tracknetv2", "A"), ("hintNLTF", "B"), ("hintNLCT", "C"), ("tracknet", "TN"),
               ("frame", "F"), ("frame_ema", "E"), ("hint", "L")]:
    a = seed_avgs(m, conds)
    put(f"avg{tag}", a[0]); put(f"sd{tag}", a[1])
    put(f"clean{tag}", stat(m, "clean_0")[0])
    put(f"unseen{tag}", seed_avgs(m, UNSEEN)[0]); put(f"seen{tag}", seed_avgs(m, SEEN_DEG)[0])
    put(f"cleanmed{tag}", stat(m, "clean_0", "median_px")[0])
    put(f"cleanacc{tag}", 100 * stat(m, "clean_0", "acc10")[0])
    put(f"degjit{tag}", float(np.mean([stat(m, c, "accel_err")[0] for c in DEG])))
    for i, s in enumerate(a[2]):
        put(f"seed{tag}{'abc'[i]}", s)
for m, tag in [("tracknetv2", "A"), ("hintNLTF", "B"), ("hintNLCT", "C"), ("tracknet", "TN"), ("hint", "L"),
               ("frame_ema", "E"), ("frame", "F")]:
    w_, n_, l_ = tally(m)
    put(f"win{tag}", w_, "{}"); put(f"ns{tag}", n_, "{}"); put(f"loss{tag}", l_, "{}")
for c in conds:
    t = tests["tracknetv2"][c]
    k = re.sub(r"[^a-z]", "", c.replace("0.", "p").replace(".0", "")) + re.sub(r"[^0-9]", "", c).replace("0", "z")
for c in ["clean_0", "lowlight_0.12", "blur_4.0", "blur_2.0", "jpeg_20", "noise_0.2", "down_8", "down_4"]:
    t = tests["tracknetv2"][c]; key = {"clean_0": "Clean", "lowlight_0.12": "Lowb", "blur_4.0": "Blurd", "blur_2.0": "Blurb",
                                       "jpeg_20": "Jpega", "noise_0.2": "Noised", "down_8": "Downd", "down_4": "Downb"}[c]
    put(f"dA{key}", t["diff"], "{:+.1f}"); put(f"dA{key}lo", t["lo"], "{:+.1f}"); put(f"dA{key}hi", t["hi"], "{:+.1f}")
    put(f"pA{key}", t["p"], "{:.2g}")
for c, key in [("lowlight_0.12", "Lowb"), ("blur_2.0", "Blurb"), ("blur_4.0", "Blurd")]:
    put(f"dL{key}", tests["hint"][c]["diff"], "{:+.1f}")
put("avgO", seed_avgs("ours", conds)[0]); put("cleanO", stat("ours", "clean_0")[0])
put("cleanTFall", stat("hintNLTF", "clean_0")[0])
put("chance", CHANCE)
TRACK = [c for c in conds if stat("tracknetv2", c)[0] < CHANCE]  # conditions where TrackNetV2 beats the constant guess
put("ntrackA", len(TRACK), "{}")
put("trackavgA", float(np.mean([stat("tracknetv2", c)[0] for c in TRACK])))
put("trackavgD", float(np.mean([stat("hintNL", c)[0] for c in TRACK])))
put("trackwinA", sum(verdict("tracknetv2", c) != 0 for c in TRACK), "{}")
put("failwinA", sum(verdict("tracknetv2", c) == 1 for c in conds if c not in TRACK), "{}")
for m, tag in [("hintNL", "D"), ("tracknetv2", "A")]:
    put(f"degmed{tag}", float(np.mean([stat(m, c, "median_px")[0] for c in DEG])))
for c, key in [("down_4", "Downb"), ("blur_2.0", "Blurb"), ("lowlight_0.3", "Lowa")]:
    put(f"dTN{key}", tests["tracknet"][c]["diff"], "{:+.1f}")
put("ratioBD", seed_avgs("hintNLTF", conds)[0] / seed_avgs("hintNL", conds)[0])
for m, tag in [("hintNL", "D"), ("tracknetv2", "A"), ("frame_ema", "E")]:
    put(f"abovechance{tag}", sum(stat(m, c)[0] >= CHANCE for c in conds), "{}")
put("cleanCone", runs["hintNLCT"][1]["clean_0"]["mean_px"]); put("cleanCzero", runs["hintNLCT"][0]["clean_0"]["mean_px"])
for c, key in [("clean_0", "Clean"), ("down_2", "Downa"), ("down_8", "Downd"), ("blur_1.0", "Blura"), ("blur_4.0", "Blurd"),
               ("jpeg_20", "Jpega"), ("lowlight_0.12", "Lowb")]:
    put(f"dTN{key}", tests["tracknet"][c]["diff"], "{:+.1f}")
put("unseenwinTN", sum(verdict("tracknet", c) == 1 for c in UNSEEN), "{}")
put("nclips", len(per_clip(PROPOSED, "clean_0")), "{}")
for m, tag in [("hintNL", "D"), ("tracknetv2", "A"), ("tracknet", "TN"), ("hint", "L")]:
    put(f"time{tag}", tm(m), "{:.0f}")
put("lowEmin", stat("frame_ema", "lowlight_0.12")[0]); put("lowDmin", stat("hintNL", "lowlight_0.12")[0])
put("valCtwo", meta["hintNLCT"][2]["best_val_px"]); put("cleanCtwo", runs["hintNLCT"][2]["clean_0"]["mean_px"])
put("valCzero", meta["hintNLCT"][0]["best_val_px"]); put("valCone", meta["hintNLCT"][1]["best_val_px"])
lines = [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in N.items()]
open(os.path.join(OUT, "numbers.tex"), "w").write("% generated by make_tables.py from results_final/*.json\n" + "\n".join(lines) + "\n")
print("\n".join(f"{k} = {v}" for k, v in N.items()))
for m in ["tracknetv2", "hintNLTF", "hintNLCT", "tracknet", "hint", "frame_ema"]:
    print(m, "W/N/L", tally(m))
