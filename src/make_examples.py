"""Figure: one test frame under each degradation family at its strongest level (input to every model, 256x144).
Run from src/:  python make_examples.py   (needs src/data/tennis_256x144.npz; CPU is enough). Writes ../out/figs/examples.pdf."""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = HERE
sys.path.insert(0, CODE)
from exp import degrade  # noqa: E402  (same degradation code as the experiments)

d = np.load(os.path.join(CODE, "data", "tennis_256x144.npz"), mmap_mode="r")
g, lab = d["game"], np.asarray(d["labels"])
games = sorted(set(g.tolist()), key=lambda s: int("".join(c for c in s if c.isdigit())))
test = np.nonzero(np.isin(g, games[-2:]) & (lab[:, 2] > 0.5) & (lab[:, 1] > 0.35) & (lab[:, 1] < 0.65)
                  & (lab[:, 0] > 0.3) & (lab[:, 0] < 0.7))[0]
i = int(test[len(test) // 3])  # a fixed, unremarkable test frame with the ball near the middle of the court
x = torch.from_numpy(np.asarray(d["frames"][i])).permute(2, 0, 1)[None].float() / 255
conds = [("clean", 0, "Clean"), ("down", 8, "Down ×8"), ("noise", 0.2, "Noise σ=0.2"), ("blur", 4.0, "Blur σ=4"),
         ("jpeg", 8, "JPEG q=8*"), ("lowlight", 0.12, "Low light ×0.12*")]
bx, by = lab[i, 0] * 256, lab[i, 1] * 144
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.05))
gen = torch.Generator().manual_seed(0)
for ax, (k, s, name) in zip(axes, conds):
    y = degrade(x.clone(), k, s, gen=gen)[0].permute(1, 2, 0).numpy()
    ax.imshow(y[int(by) - 27:int(by) + 27, int(bx) - 48:int(bx) + 48], interpolation="nearest")
    ax.add_patch(Circle((bx - int(bx) + 48, by - int(by) + 27), 5, fill=False, ec="#E69F00", lw=0.8))
    ax.set_title(name, fontsize=7); ax.axis("off")
plt.tight_layout(pad=0.2, w_pad=0.3)
OUT = os.path.join(HERE, "..", "out", "figs")
os.makedirs(OUT, exist_ok=True)
plt.savefig(os.path.join(OUT, "examples.pdf"), dpi=300)
print("frame", i, "ball at", round(bx, 1), round(by, 1))
