"""Significance map (from stats.json) and trajectory plot (from out/predictions.npz written by dump_predictions.py, or the released results/predictions_s0.npz; seed 0, median-error clip under blur 2)."""
import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "figs"), exist_ok=True); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
T = json.load(open("stats.json"))["tests"]
C = list(T["tracknet"]); M = [("tracknet","No hint"),("tracknetv2","TrackNetV2"),("hintNLTF","Hint-TF"),("hintNLCT","Hint-Noise"),("frame","Per-frame"),("frame_ema","Per-frame + EMA"),("hint","Hint-SS + LSTM")]
GROUPS = [(0, 0, "Q1"), (1, 1, "Q2"), (2, 3, "Q3"), (4, 6, "App. B")]
def v(t): return 1 if t["p"]<.05 and t["hi"]<0 else -1 if t["p"]<.05 and t["lo"]>0 else 0
G = np.array([[v(T[m][c]) for c in C] for m,_ in M])
def nice(c):
    k, l = c.split("_"); l = l[:-2] if l.endswith(".0") else l
    return {"clean": "Clean", "down": f"Down ×{l}", "noise": f"Noise {l}", "blur": f"Blur {l}", "jpeg": f"JPEG q{l}*", "lowlight": f"Low light ×{l}*"}[k] if k != "clean" else "Clean"
lab = [nice(c) for c in C]
fig, ax = plt.subplots(figsize=(5.5, 2.4))
ax.imshow(G, cmap=ListedColormap(["#d6604d","#e0e0e0","#4393c3"]), vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(C))); ax.set_xticklabels([l.replace(" ", chr(10), 1).replace("Low" + chr(10) + "light ", "Low" + chr(10) + "light" + chr(10)) for l in lab], fontsize=5.5); ax.set_yticks(range(len(M))); ax.set_yticklabels([n for _,n in M])
ax.set_xticks(np.arange(-.5,len(C)), minor=True); ax.set_yticks(np.arange(-.5,len(M)), minor=True); ax.grid(which="minor", color="w", lw=1.5); ax.tick_params(which="minor", length=0)
ax.tick_params(which="major", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
for i, row in enumerate(G):
    ax.text(len(C) - .3, i, f"{int((row == 1).sum())}/14", va="center", fontsize=7, color="#2166ac", fontweight="bold")
for a, b, q in GROUPS:
    ax.plot([len(C) + 1.25] * 2, [a - .35, b + .35], color="k", lw=.8, clip_on=False)
    ax.text(len(C) + 1.45, (a + b) / 2, q, va="center", fontsize=7)
ax.axhline(3.5, color="k", lw=.6)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#4393c3", label="Hint-SS significantly better"), Patch(color="#e0e0e0", label="no significant difference"),
                   Patch(color="#d6604d", label="Hint-SS significantly worse")],
          ncol=3, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(.45, -0.42), handlelength=1)
plt.tight_layout(); plt.savefig("figs/sigmap.pdf", bbox_inches="tight", pad_inches=.02); plt.close()
PRED = "predictions.npz" if os.path.exists("predictions.npz") else os.path.join("..", "results", "v1_tennis", "predictions_s0.npz")  # released copy
d = np.load(PRED); CL = d["clips"]; k = 3; s, n = CL[k]
off = sum(m for _, m in CL[:k]); L = d["labels"][s:s+n]; vis = L[:,2] > .5
fig, axs = plt.subplots(2, 1, figsize=(5.5, 2.1), sharex=True)
for j, (ax, sc, nm) in enumerate(zip(axs, (1280, 720), ("x (px)", "y (px)"))):
    g = np.where(vis, L[:,j]*sc, np.nan)
    ps = d["hintNL|blur_2.0"][off:off+n]; err = np.hypot((ps[:,0]-L[:,0])*1280, (ps[:,1]-L[:,1])*720)
    lost = vis & (err > 100)
    edges = np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0]))
    for a0, a1 in zip(edges[::2], edges[1::2]): ax.axvspan(a0 - .5, a1 - .5, color="#fddbc7", lw=0, zorder=0)
    ax.plot(g, "k-", lw=2.2, label="Ground truth")
    for tag, col, name in [("tracknet","#f4a582","No hint"),("hintNLTF","#d6604d","Hint-TF"),("hintNL","#2166ac","Hint-SS")]:
        p = d[f"{tag}|blur_2.0"][off:off+n]; ax.plot(p[:,j]*sc, color=col, lw=1.6 if tag == "hintNL" else 1, ls="--" if tag == "hintNLTF" else "-", label=name)
    ax.set_ylabel(nm)
from matplotlib.patches import Patch
h, l = axs[0].get_legend_handles_labels(); h.append(Patch(color="#fddbc7")); l.append("Hint-SS > 100 px off")
fig.legend(h, l, ncol=5, loc="upper center", frameon=False, fontsize=7, handlelength=1.6); axs[1].set_xlabel("frame")
plt.tight_layout(rect=(0, 0, 1, .9)); plt.savefig("figs/trajectory.pdf", bbox_inches="tight", pad_inches=.02); plt.close(); print("ok")
