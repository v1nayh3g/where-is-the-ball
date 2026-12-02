"""Teaser (Figure 1): consecutive blur-2 test frames of the median-error clip with each model's prediction (seed 0).
    python make_teaser.py [path/to/tennis_256x144.npz]   (uses out/predictions.npz from dump_predictions.py, else results/predictions_s0.npz)"""
import sys, os, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tennis_256x144.npz")
import os; os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "figs"), exist_ok=True); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
import exp
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
PRED = "predictions.npz" if os.path.exists("predictions.npz") else os.path.join("..", "results", "v1_tennis", "predictions_s0.npz")  # released copy
P = np.load(PRED); C = P["clips"]; K = 3; s, n = C[K]; off = sum(m for _, m in C[:K]); L = P["labels"]
F = np.load(DATA)["frames"]
T = [176, 182, 194, 206]; X0, X1, Y0, Y1 = 50, 160, 0, 96; W, H = 256, 144
M = [("tracknet", "#f4a582", "s", "No hint"), ("hintNLTF", "#d6604d", "^", "Hint-TF"), ("hintNL", "#2166ac", "o", "Hint-SS")]
yy, xx = np.mgrid[0:H, 0:W]
fig, axs = plt.subplots(1, len(T), figsize=(5.5, 1.55))
for ax, t in zip(axs, T):
    x = torch.from_numpy(F[s + t]).permute(2, 0, 1)[None].float() / 255
    img = exp.degrade(x, "blur", 2.0)[0].permute(1, 2, 0).clamp(0, 1).numpy()
    ax.imshow(img, extent=(0, W, H, 0))
    px, py = P["hintNL|blur_2.0"][off + t - 1, :2] * [W, H]          # hint = own previous prediction
    g = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 4.0 ** 2))
    ax.imshow(np.dstack([np.full_like(g, .13), np.full_like(g, .4), np.full_like(g, .67), .55 * g]), extent=(0, W, H, 0))
    gx, gy = L[s + t, :2] * [W, H]
    ax.plot(gx, gy, "o", ms=9, mfc="none", mec="w", mew=1.3, label="Ground truth")
    for tag, col, mk, name in M:
        qx, qy = P[f"{tag}|blur_2.0"][off + t, :2] * [W, H]
        ax.plot(np.clip(qx, X0 + 2, X1 - 2), np.clip(qy, Y0 + 2, Y1 - 2), mk, ms=4.5, color=col, mec="k", mew=.4, label=name)
    ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"frame {t}", fontsize=7, pad=2)
h, l = axs[0].get_legend_handles_labels()
h[0] = plt.Line2D([], [], marker="o", ls="", ms=7, mfc="none", mec="k", mew=1)
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.02), frameon=False, handletextpad=.3)
plt.subplots_adjust(left=.01, right=.99, top=.88, bottom=.17, wspace=.04)
plt.savefig("figs/teaser.pdf", dpi=300); plt.close()
# thumbnails for the method diagram (Figure 2): frames t-2..t and the hint channel at t = 194
t = 194
for k in range(3):
    x = torch.from_numpy(F[s + t - 2 + k]).permute(2, 0, 1)[None].float() / 255
    img = exp.degrade(x, "blur", 2.0)[0].permute(1, 2, 0).clamp(0, 1).numpy()[Y0:Y1, X0:X1]
    plt.imsave(f"figs/thumb_f{k}.png", img)
px, py = P["hintNL|blur_2.0"][off + t - 1, :2] * [W, H]
g = np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 4.0 ** 2))[Y0:Y1, X0:X1]
plt.imsave("figs/thumb_hint.png", g, cmap="magma")
print("ok")
