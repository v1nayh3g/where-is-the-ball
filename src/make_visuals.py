"""Generate all open-source visuals for Where Is The Ball?:
  1. Hero animation (assets/hero_rally.gif + .mp4) with live 10th Hint Channel & Predicted Heatmap insets
  2. Dual-theme (dark + light) GitHub-native figures (assets/{crossover,sigmap,why_ss}_{dark,light}.png)
  3. Interactive GitHub Pages data bundle (docs/data/{metrics,rally_clip3}.json + WebP sprite sheets)

Fixed clip rule (zero cherry-picking): median-error test clip (#3, identical to Figures 1 & 7 of the paper),
seed-0 checkpoints, exact degradation RNG seeds from exp.py.

Usage (from src/):
    python make_visuals.py --data /path/to/tennis_256x144.npz
    python make_visuals.py --static-only   # plots + metrics.json only (CPU, no dataset/GPU needed)
"""
import argparse
import glob
import json
import os
import re
import sys

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp  # noqa: E402

ASSETS = os.path.join(ROOT, "assets")
DOCS_DATA = os.path.join(ROOT, "docs", "data")
RESULTS_FINAL = os.path.join(ROOT, "results", "v1_tennis", "final")
PRED_FILE = os.path.join(ROOT, "results", "v1_tennis", "predictions_s0.npz")
STATS_FILE = os.path.join(ROOT, "out", "stats.json")
CKPT_DIR = os.path.join(ROOT, "checkpoints")

CLIP_IDX = 3          # median-error test clip from the paper (316 frames, all visible)
EXPLORER_T0 = 135     # 96-frame rally segment covering paper teaser frames 176, 182, 194, 206
EXPLORER_LEN = 96     # 12x8 WebP sprite grid
HERO_T0 = 152         # 76-frame focused rally loop for compact, punchy README Hero GIF
HERO_LEN = 76
SPRITE_COLS = 12
SPRITE_ROWS = 8

EXPLORER_CONDS = [
    ("clean", 0, "clean", "Clean"),
    ("blur", 2.0, "blur", "Blur σ=2.0"),
    ("jpeg", 20, "jpeg", "JPEG q=20 (unseen)"),
    ("lowlight", 0.12, "lowlight", "Low light ×0.12 (unseen)"),
]

MODEL_META = {
    "hintNL":     ("Hint-SS (ours)",   "#38bdf8", "#0284c7", "o"),
    "tracknetv2": ("TrackNetV2",       "#c084fc", "#7c3aed", "D"),
    "tracknet":   ("No-Hint",          "#fbbf24", "#d97706", "s"),
    "hintNLTF":   ("Hint-TF",          "#fb7185", "#e11d48", "^"),
    "hintNLCT":   ("Hint-Noise",       "#f97316", "#c2410c", "v"),
    "hint":       ("Hint-SS + LSTM",   "#34d399", "#059669", "P"),
    "frame_ema":  ("Per-frame + EMA",  "#94a3b8", "#475569", "X"),
    "frame":      ("Per-frame",        "#64748b", "#64748b", "."),
}

COND_LABELS = {
    "clean_0": "Clean",
    "down_2": "Down ×2", "down_4": "Down ×4", "down_8": "Down ×8",
    "noise_0.05": "Noise 0.05", "noise_0.1": "Noise 0.10", "noise_0.2": "Noise 0.20",
    "blur_1.0": "Blur 1", "blur_2.0": "Blur 2", "blur_4.0": "Blur 4",
    "jpeg_20": "JPEG q20*", "jpeg_8": "JPEG q8*",
    "lowlight_0.3": "Low light ×0.3*", "lowlight_0.12": "Low light ×0.12*",
}


def load_font(size, bold=False, mono=False):
    candidates = []
    if mono:
        candidates += [
            r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates += [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    mpl_dir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    candidates.append(os.path.join(mpl_dir, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_results():
    runs = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_FINAL, "*.json"))):
        d = json.load(open(p))
        if "test" not in d:
            continue
        tag = d.get("tag", os.path.splitext(os.path.basename(p))[0])
        m = re.sub(r"_s\d+$", "", tag)
        runs.setdefault(m, []).append(d["test"])
    conds = list(runs["hintNL"][0].keys())
    stats = json.load(open(STATS_FILE))["tests"]
    return runs, conds, stats


def export_metrics_json(runs, conds, stats):
    os.makedirs(DOCS_DATA, exist_ok=True)
    order = ["hintNL", "tracknetv2", "tracknet", "hintNLTF", "hintNLCT", "hint", "frame_ema", "frame"]
    out = {
        "conditions": [
            {
                "key": c,
                "label": COND_LABELS[c],
                "unseen": c.startswith(("jpeg", "lowlight")),
                "group": c.split("_")[0],
            }
            for c in conds
        ],
        "chance_px": 157.1,
        "models": [],
    }
    for m in order:
        if m not in runs:
            continue
        per_cond = {}
        for c in conds:
            vals = [r[c]["mean_px"] for r in runs[m]]
            meds = [r[c]["median_px"] for r in runs[m]]
            a10 = [r[c]["acc10"] * 100 for r in runs[m]]
            a20 = [r[c]["acc20"] * 100 for r in runs[m]]
            jit = [r[c]["accel_err"] for r in runs[m] if r[c].get("accel_err") is not None]
            t = stats.get(m, {}).get(c)
            verdict = 0
            if t:
                if t["p"] < 0.05 and t["hi"] < 0:
                    verdict = 1   # Hint-SS sig better
                elif t["p"] < 0.05 and t["lo"] > 0:
                    verdict = -1  # Hint-SS sig worse
            per_cond[c] = {
                "mean_px": round(float(np.mean(vals)), 2),
                "sd_px": round(float(np.std(vals, ddof=1)), 2),
                "median_px": round(float(np.mean(meds)), 2),
                "acc10": round(float(np.mean(a10)), 1),
                "acc20": round(float(np.mean(a20)), 1),
                "jitter": round(float(np.mean(jit)), 1) if jit else None,
                "vs_hint_verdict": verdict,
                "vs_hint_p": round(t["p"], 5) if t else None,
            }
        seed_avgs = [float(np.mean([r[c]["mean_px"] for c in conds])) for r in runs[m]]
        deg_conds = [c for c in conds if c != "clean_0"]
        deg_jit = [float(np.mean([r[c]["accel_err"] for c in deg_conds])) for r in runs[m]]
        deg_a10 = [float(np.mean([r[c]["acc10"] * 100 for c in deg_conds])) for r in runs[m]]
        verdicts = [per_cond[c]["vs_hint_verdict"] for c in conds]
        out["models"].append({
            "key": m,
            "name": MODEL_META[m][0],
            "color_dark": MODEL_META[m][1],
            "color_light": MODEL_META[m][2],
            "clean_px": per_cond["clean_0"]["mean_px"],
            "avg14_px": round(float(np.mean(seed_avgs)), 1),
            "avg14_sd": round(float(np.std(seed_avgs, ddof=1)), 1),
            "deg_acc10": round(float(np.mean(deg_a10)), 1),
            "deg_jitter": round(float(np.mean(deg_jit)), 1),
            "wins_vs_hint": verdicts.count(-1),
            "ties_vs_hint": verdicts.count(0),
            "losses_vs_hint": verdicts.count(1),
            "per_cond": per_cond,
        })
    with open(os.path.join(DOCS_DATA, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("wrote docs/data/metrics.json")


def theme_palette(dark):
    if dark:
        return dict(
            bg="#0d1117", panel="#161b22", fg="#e6edf3", muted="#8b949e",
            grid="#262c36", spine="#30363d", chance="#6e7681",
            win="#38bdf8", tie="#30363d", loss="#fb7185",
            c_idx=1,
        )
    return dict(
        bg="#ffffff", panel="#f6f8fa", fg="#1f2328", muted="#59636e",
        grid="#e5e7eb", spine="#d0d7de", chance="#6e7781",
        win="#0284c7", tie="#e2e8f0", loss="#e11d48",
        c_idx=2,
    )


def make_static_figures(runs, conds, stats):
    os.makedirs(ASSETS, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})

    # 1. Degradation Crossover (4 clean panels: Downscale, Noise, Blur, Unseen JPEG & Low-light)
    groups = [
        ("Downscaling", ["clean_0", "down_2", "down_4", "down_8"], ["Clean", "×2", "×4", "×8"]),
        ("Gaussian Noise", ["clean_0", "noise_0.05", "noise_0.1", "noise_0.2"], ["Clean", "0.05", "0.10", "0.20"]),
        ("Gaussian Blur", ["clean_0", "blur_1.0", "blur_2.0", "blur_4.0"], ["Clean", "σ=1", "σ=2", "σ=4"]),
        ("Unseen Corruptions*", ["jpeg_20", "jpeg_8", "lowlight_0.3", "lowlight_0.12"], ["JPEG\nq20", "JPEG\nq8", "Low\n×0.3", "Low\n×0.12"]),
    ]
    plot_models = ["tracknetv2", "tracknet", "hintNL"]

    for dark in (True, False):
        th = theme_palette(dark)
        fig, axs = plt.subplots(1, 4, figsize=(12.2, 3.45), sharey=True)
        fig.patch.set_facecolor(th["bg"])
        for ax, (title, keys, xlabels) in zip(axs, groups):
            ax.set_facecolor(th["panel"])
            xs = np.arange(len(keys))
            ax.axhline(157.1, color=th["chance"], ls=":", lw=1.2, zorder=1)
            for m in plot_models:
                col = MODEL_META[m][th["c_idx"]]
                mk = MODEL_META[m][3]
                mu = np.array([np.mean([r[k]["mean_px"] for r in runs[m]]) for k in keys])
                sd = np.array([np.std([r[k]["mean_px"] for r in runs[m]], ddof=1) for k in keys])
                lw = 2.6 if m == "hintNL" else 1.8
                zo = 4 if m == "hintNL" else 3
                ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.14 if dark else 0.16, lw=0, zorder=2)
                ax.plot(xs, mu, color=col, lw=lw, marker=mk, ms=6.2, mec=th["bg"], mew=0.8,
                        label=MODEL_META[m][0], zorder=zo)
            ax.set_title(title, fontsize=10.5, fontweight="bold", color=th["fg"], pad=8)
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=8.8, color=th["fg"])
            ax.grid(axis="y", color=th["grid"], lw=0.8)
            ax.tick_params(colors=th["muted"], length=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(th["spine"])
            ax.set_ylim(0, 315)
        axs[0].set_ylabel("Mean Error (px at 1280×720) ↓", fontsize=9.8, fontweight="bold", color=th["fg"])
        axs[0].text(0.05, 163, "constant guess (157 px)", fontsize=7.6, color=th["muted"])
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3,
                   frameon=False, fontsize=9.8, labelcolor=th["fg"])
        fig.suptitle("Degradation Crossover — Hint-SS Ties TrackNetV2 on Clean, Wins as Video Degrades",
                     y=1.08, fontsize=11.5, fontweight="bold", color=th["fg"])
        fig.text(0.5, -0.02, "Mean ± 1 SD over 3 seeds on TrackNet tennis test games (21 clips). *Unseen corruption types never applied during training.",
                 ha="center", fontsize=8.2, color=th["muted"])
        plt.tight_layout(rect=(0, 0.02, 1, 0.94))
        suffix = "dark" if dark else "light"
        fig.savefig(os.path.join(ASSETS, f"crossover_{suffix}.png"), dpi=220, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)

    # 2. 14-Condition Significance Matrix
    rows_m = [
        ("tracknetv2", "vs. TrackNetV2"),
        ("tracknet",   "vs. No-Hint"),
        ("hintNLTF",   "vs. Hint-TF"),
        ("hintNLCT",   "vs. Hint-Noise"),
        ("frame_ema",  "vs. Per-frame + EMA"),
        ("hint",       "vs. Hint-SS + LSTM"),
    ]

    def verdict_val(m, c):
        t = stats[m][c]
        if t["p"] < 0.05 and t["hi"] < 0:
            return 1
        if t["p"] < 0.05 and t["lo"] > 0:
            return -1
        return 0

    G = np.array([[verdict_val(m, c) for c in conds] for m, _ in rows_m])
    for dark in (True, False):
        th = theme_palette(dark)
        fig, ax = plt.subplots(figsize=(11.6, 3.3))
        fig.patch.set_facecolor(th["bg"])
        ax.set_facecolor(th["bg"])
        cmap = ListedColormap([th["loss"], th["tie"], th["win"]])
        ax.imshow(G, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([
            COND_LABELS[c].replace("Low light ", "Low\nlight\n").replace(" ", "\n", 1) if "Low light" in COND_LABELS[c]
            else COND_LABELS[c].replace(" ", "\n", 1)
            for c in conds
        ], fontsize=8.0, color=th["fg"])
        ax.set_yticks(range(len(rows_m)))
        ax.set_yticklabels([nm for _, nm in rows_m], fontsize=9.5, fontweight="bold", color=th["fg"])
        ax.set_xticks(np.arange(-0.5, len(conds)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows_m)), minor=True)
        ax.grid(which="minor", color=th["bg"], lw=3.0)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i, (m, _) in enumerate(rows_m):
            w = int((G[i] == 1).sum())
            l = int((G[i] == -1).sum())
            txt = f"{w}/14 wins" if l == 0 else f"{w}W / {l}L"
            ax.text(len(conds) - 0.35, i, txt, va="center", ha="left", fontsize=9.2,
                    fontweight="bold", color=th["win"] if l == 0 else th["muted"])
        ax.axvline(9.5, color=th["fg"], ls="--", lw=1.2, alpha=0.6)
        ax.text(11.5, -0.75, "Unseen corruptions*", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color=th["muted"])
        legend_handles = [
            Patch(color=th["win"], label="Hint-SS significantly better (Holm p < 0.05)"),
            Patch(color=th["tie"], label="No significant difference"),
            Patch(color=th["loss"], label="Baseline significantly better"),
        ]
        ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.48, -0.28),
                  ncol=3, frameon=False, fontsize=8.8, labelcolor=th["fg"])
        ax.set_title("Paired Wilcoxon + Holm Significance Map Across All 14 Conditions (21 Test Clips, 3 Seeds)",
                     fontsize=11.0, fontweight="bold", color=th["fg"], pad=22)
        plt.tight_layout()
        suffix = "dark" if dark else "light"
        fig.savefig(os.path.join(ASSETS, f"sigmap_{suffix}.png"), dpi=220, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)

    # 3. Why Training the Hint Matters (Grouped regime comparison + seed-spread dots)
    ab_models = ["hintNLTF", "hintNLCT", "tracknet", "hintNL"]
    regimes = [
        ("Clean", ["clean_0"]),
        ("Seen Degraded\n(9 conds)", [c for c in conds if c != "clean_0" and not c.startswith(("jpeg", "lowlight"))]),
        ("Unseen Corruptions*\n(JPEG + Low light)", [c for c in conds if c.startswith(("jpeg", "lowlight"))]),
        ("14-Condition\nAverage", conds),
    ]
    for dark in (True, False):
        th = theme_palette(dark)
        fig, ax = plt.subplots(figsize=(10.5, 3.9))
        fig.patch.set_facecolor(th["bg"])
        ax.set_facecolor(th["panel"])
        x = np.arange(len(regimes))
        width = 0.19
        ax.axhline(157.1, color=th["chance"], ls=":", lw=1.3, zorder=1)
        ax.text(-0.42, 162, "constant guess (157 px)", ha="left", fontsize=8.2, color=th["muted"])
        for idx, m in enumerate(ab_models):
            col = MODEL_META[m][th["c_idx"]]
            offset = (idx - 1.5) * width
            means, sds, all_seeds = [], [], []
            for _, cs in regimes:
                sv = [float(np.mean([r[c]["mean_px"] for c in cs])) for r in runs[m]]
                means.append(np.mean(sv))
                sds.append(np.std(sv, ddof=1))
                all_seeds.append(sv)
            bars = ax.bar(x + offset, means, width * 0.9, color=col, alpha=0.88 if m == "hintNL" else 0.74,
                          edgecolor=th["bg"], lw=0.8, label=MODEL_META[m][0], zorder=3)
            # Individual seed dots (truth-first: shows Hint-Noise's huge 59.4 px seed variance!)
            for j, sv in enumerate(all_seeds):
                ax.scatter([x[j] + offset] * len(sv), sv, color=th["fg"], edgecolor=th["bg"], lw=0.5, s=22, zorder=5, alpha=0.92)
            for bar, val, sv in zip(bars, means, all_seeds):
                top_y = max(val, max(sv)) + 7
                ax.text(bar.get_x() + bar.get_width() / 2, top_y, f"{val:.0f}",
                        ha="center", va="bottom", fontsize=8.2, fontweight="bold" if m == "hintNL" else "normal",
                        color=th["fg"])
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in regimes], fontsize=9.5, fontweight="bold", color=th["fg"])
        ax.set_ylabel("Mean Error (px at 1280×720) ↓", fontsize=9.8, fontweight="bold", color=th["fg"])
        ax.set_ylim(0, 285)
        ax.grid(axis="y", color=th["grid"], lw=0.8)
        ax.tick_params(colors=th["muted"], length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color(th["spine"])
        ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=9.2, labelcolor=th["fg"])
        ax.set_title("How You Train the Hint Decides Everything (Dots = Individual Seeds)",
                     fontsize=11.2, fontweight="bold", color=th["fg"], pad=12)
        fig.text(0.5, -0.02, "Teacher forcing (Hint-TF) collapses at test time; CenterTrack noise (Hint-Noise) suffers huge seed spread (SD 59.4 px); Hint-SS stays tight (SD 4.6 px).",
                 ha="center", fontsize=8.3, color=th["muted"])
        plt.tight_layout(rect=(0, 0.02, 1, 1))
        suffix = "dark" if dark else "light"
        fig.savefig(os.path.join(ASSETS, f"why_ss_{suffix}.png"), dpi=220, facecolor=th["bg"], bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)

    print("wrote dark & light static figures in assets/")


def infer_clip_brain(data_path):
    """Run hintNL_s0 on Clip #3 across the 4 explorer conditions to capture genuine
    10th-channel hint blobs and 36x64 predicted heatmaps (takes ~2s on GPU)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp.DATA = data_path
    frames, labels, clips, _ = exp.load_data(dev)
    s, n = clips["test"][CLIP_IDX]

    exp.CFG.update(no_lstm=1, refiner=0, floor=0.0, ct_noise=0)
    model = exp.Tracker("hint").to(dev)
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "hintNL_s0.pt"), map_location=dev, weights_only=True))
    model.eval()

    brain = {}
    mean = exp.MEAN.to(dev)
    std = exp.STD.to(dev)

    with torch.no_grad():
        for kind, lvl, slug, _ in EXPLORER_CONDS:
            ci = exp.TEST_CONDITIONS.index((kind, lvl))
            seed = 0 * 1000 + ci * 100 + CLIP_IDX  # exact test RNG seed in exp.py
            gen = torch.Generator(device=dev).manual_seed(seed)
            raw_deg = exp.degrade(frames[s:s + n].float() / 255.0, kind, lvl, gen=gen)  # N,3,H,W in [0,1]
            x = ((raw_deg - mean) / std)[None]  # 1,N,3,H,W
            # Run causal free-running forward pass and record logits + exact hint fed at each t
            out, logits = model.hint_forward(x, gt=None, p=0.0)
            out_np = out[0].cpu().numpy()  # N,3 (x, y, vis_logit)
            probs = logits[0].softmax(-1).view(n, 36, 64).cpu().numpy()  # N,36,64
            deg_rgb = (raw_deg.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()  # N,144,256,3

            # Reconstruct exact feedback vector fed at step t (matches exp.py:hint_forward)
            start_fb = model.start[0].detach().cpu().numpy()  # (3,)
            prev_fb = np.zeros((n, 3), dtype=np.float32)
            prev_fb[0] = start_fb
            vis_sig = 1.0 / (1.0 + np.exp(-np.clip(out_np[:, 2], -20, 20)))
            prev_fb[1:, 0] = np.clip(out_np[:-1, 0], 0.0, 1.0)
            prev_fb[1:, 1] = np.clip(out_np[:-1, 1], 0.0, 1.0)
            prev_fb[1:, 2] = vis_sig[:-1]

            brain[slug] = dict(
                frames=deg_rgb,
                out=out_np,
                prev_fb=prev_fb,
                probs=probs,
                cond_key=f"{kind}_{lvl}",
            )
            print(f"inferred clip #{CLIP_IDX} brain for {slug} ({kind}_{lvl}) on {dev}", flush=True)
    return brain, labels[s:s + n].cpu().numpy()


def colorize_map(arr2d, cmap_name):
    cm = matplotlib.colormaps[cmap_name]
    mx = float(arr2d.max())
    norm = arr2d / mx if mx > 1e-8 else arr2d
    rgba = (cm(np.clip(norm, 0, 1)) * 255).astype(np.uint8)
    return rgba[:, :, :3]


def render_hero_animation(brain, labels_clip, preds_npz):
    """Build sleek dark-HUD Hero GIF + MP4 with live Hint channel & Predicted Heatmap Brain View."""
    os.makedirs(ASSETS, exist_ok=True)
    C = preds_npz["clips"]
    off = sum(int(m) for _, m in C[:CLIP_IDX])
    n = int(C[CLIP_IDX][1])

    cond_key = "blur_2.0"
    b = brain["blur"]
    deg_rgb = b["frames"]      # N,144,256,3
    prev_fb = b["prev_fb"]     # N,3
    probs = b["probs"]         # N,36,64

    # Use official released predictions_s0.npz for consistency with paper numbers
    P_models = {
        "hintNL":   preds_npz[f"hintNL|{cond_key}"][off:off + n],
        "tracknet": preds_npz[f"tracknet|{cond_key}"][off:off + n],
        "hintNLTF": preds_npz[f"hintNLTF|{cond_key}"][off:off + n],
    }
    vis = labels_clip[:, 2] > 0.5
    errs = {
        k: np.hypot((p[:, 0] - labels_clip[:, 0]) * 1280, (p[:, 1] - labels_clip[:, 1]) * 720)
        for k, p in P_models.items()
    }

    # Canvas geometry (MP4 at 960x536, GIF downscaled cleanly to 768x429)
    CW, CH = 960, 536
    HDR_H = 44
    HUD_H = 120
    PAD = 14
    MAIN_W, MAIN_H = 608, 342   # exact 16:9
    MAIN_X, MAIN_Y = PAD, HDR_H + 8
    SIDE_X = MAIN_X + MAIN_W + PAD
    SIDE_W = CW - SIDE_X - PAD  # 310 px
    INSET_H = 146               # ~16:9 inset inside 310px panel

    f_title = load_font(15, bold=True)
    f_sub = load_font(12, bold=False)
    f_lbl = load_font(11, bold=True)
    f_mono = load_font(12, bold=True, mono=True)
    f_tiny = load_font(10, bold=False, mono=True)

    yy, xx = np.mgrid[0:144, 0:256]
    t_slice = list(range(HERO_T0, HERO_T0 + HERO_LEN))
    ymax = 260.0

    mp4_frames = []
    gif_frames = []

    COL_BG = (13, 17, 23)
    COL_PANEL = (22, 27, 34)
    COL_BORDER = (48, 54, 61)
    COL_CYAN = (56, 189, 248)
    COL_AMBER = (251, 191, 36)
    COL_ROSE = (251, 113, 133)
    COL_WHITE = (240, 246, 252)
    COL_MUTED = (139, 148, 158)

    model_draw = [
        ("hintNLTF", "Hint-TF",  COL_ROSE),
        ("tracknet", "No-Hint",  COL_AMBER),
        ("hintNL",   "Hint-SS",  COL_CYAN),
    ]

    for idx, t in enumerate(t_slice):
        canvas = Image.new("RGB", (CW, CH), COL_BG)
        draw = ImageDraw.Draw(canvas, "RGBA")

        # --- Header bar ---
        draw.rectangle([0, 0, CW, HDR_H], fill=(18, 23, 31))
        draw.line([0, HDR_H, CW, HDR_H], fill=COL_BORDER, width=1)
        draw.text((PAD, 12), "WHERE IS THE BALL?", fill=COL_WHITE, font=f_title)
        draw.text((190, 14), f"Median-error test clip (#3)  •  Blur σ=2.0  •  Frame {t}", fill=COL_MUTED, font=f_sub)

        # Header legend (right side)
        lx = 590
        for label, col, shape in [
            ("GT", COL_WHITE, "ring"),
            ("Hint-SS", COL_CYAN, "dot"),
            ("No-Hint", COL_AMBER, "dot"),
            ("Hint-TF", COL_ROSE, "dot"),
        ]:
            if shape == "ring":
                draw.ellipse([lx, 16, lx + 10, 26], outline=col, width=2)
            else:
                draw.ellipse([lx, 16, lx + 10, 26], fill=col)
            draw.text((lx + 15, 14), label, fill=COL_WHITE, font=f_lbl)
            lx += 86 if label != "GT" else 56

        # --- Main degraded video frame + translucent cyan hint glow ---
        px_h, py_h, pv_h = prev_fb[t, 0] * 256.0, prev_fb[t, 1] * 144.0, float(np.clip(prev_fb[t, 2], 0, 1))
        hint_2d = np.exp(-((xx - px_h) ** 2 + (yy - py_h) ** 2) / (2.0 * 4.0 ** 2)) * pv_h
        base_img = Image.fromarray(deg_rgb[t]).resize((MAIN_W, MAIN_H), Image.Resampling.BILINEAR)
        # Overlay subtle cyan hint aura directly on the court
        aura_alpha = Image.fromarray((np.clip(hint_2d, 0, 1) * 145).astype(np.uint8)).resize((MAIN_W, MAIN_H), Image.Resampling.BILINEAR)
        aura_rgba = Image.new("RGBA", (MAIN_W, MAIN_H), (*COL_CYAN, 0))
        aura_rgba.putalpha(aura_alpha)
        main_comp = Image.alpha_composite(base_img.convert("RGBA"), aura_rgba).convert("RGB")
        canvas.paste(main_comp, (MAIN_X, MAIN_Y))
        draw.rectangle([MAIN_X - 1, MAIN_Y - 1, MAIN_X + MAIN_W, MAIN_Y + MAIN_H], outline=COL_BORDER, width=1)

        # Draw fading comet trails (last 10 frames) + current markers
        for mkey, _, col in model_draw:
            pts = []
            for j in range(max(HERO_T0, t - 10), t + 1):
                mx = MAIN_X + float(np.clip(P_models[mkey][j, 0], 0, 1)) * MAIN_W
                my = MAIN_Y + float(np.clip(P_models[mkey][j, 1], 0, 1)) * MAIN_H
                pts.append((mx, my))
            for k in range(len(pts) - 1):
                frac = (k + 1) / max(len(pts) - 1, 1)
                alpha = int(35 + 190 * (frac ** 1.6))
                w = 3 if mkey == "hintNL" else 2
                draw.line([pts[k], pts[k + 1]], fill=(*col, alpha), width=w)
            cx, cy = pts[-1]
            if mkey == "hintNL":
                draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(*col, 70))
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, outline=(10, 15, 22), width=1)
            elif mkey == "tracknet":
                draw.polygon([(cx, cy - 6), (cx - 5.5, cy + 4.5), (cx + 5.5, cy + 4.5)], fill=col, outline=(10, 15, 22))
            else:
                draw.line([cx - 5, cy - 5, cx + 5, cy + 5], fill=col, width=2)
                draw.line([cx - 5, cy + 5, cx + 5, cy - 5], fill=col, width=2)

        # Ground truth hollow white ring
        if vis[t]:
            gx = MAIN_X + float(labels_clip[t, 0]) * MAIN_W
            gy = MAIN_Y + float(labels_clip[t, 1]) * MAIN_H
            draw.ellipse([gx - 10, gy - 10, gx + 10, gy + 10], outline=(0, 0, 0, 180), width=4)
            draw.ellipse([gx - 10, gy - 10, gx + 10, gy + 10], outline=COL_WHITE, width=2)

        # Subtle badge inside main viewport bottom-left
        draw.rounded_rectangle([MAIN_X + 10, MAIN_Y + MAIN_H - 28, MAIN_X + 322, MAIN_Y + MAIN_H - 8],
                               radius=5, fill=(13, 17, 23, 205))
        draw.text((MAIN_X + 18, MAIN_Y + MAIN_H - 24), "Cyan glow = previous prediction fed back as hint",
                  fill=COL_CYAN, font=f_tiny)

        # --- Right Brain View: Panel 1 (10th Channel Self-Hint) + Panel 2 (Predicted Heatmap) ---
        p1_y = MAIN_Y
        p2_y = MAIN_Y + 174
        for py_box, title_txt, sub_txt, img_arr in [
            (p1_y, "10th INPUT CHANNEL: SELF-HINT (t-1 -> t)",
             f"vis={pv_h:.2f}  pos=({prev_fb[t,0]*1280:.0f}, {prev_fb[t,1]*720:.0f})",
             colorize_map(hint_2d, "magma")),
            (p2_y, "PREDICTED HEATMAP  P(x, y | t)",
             f"peak={probs[t].max()*100:.1f}%  err={errs['hintNL'][t]:.0f} px",
             colorize_map(probs[t], "inferno")),
        ]:
            draw.rounded_rectangle([SIDE_X, py_box, SIDE_X + SIDE_W, py_box + INSET_H + 22],
                                   radius=6, fill=COL_PANEL, outline=COL_BORDER, width=1)
            draw.text((SIDE_X + 8, py_box + 4), title_txt, fill=COL_WHITE, font=f_tiny)
            im = Image.fromarray(img_arr).resize((SIDE_W - 12, INSET_H - 12), Image.Resampling.BILINEAR)
            canvas.paste(im, (SIDE_X + 6, py_box + 20))
            draw.rounded_rectangle([SIDE_X + 10, py_box + INSET_H - 12, SIDE_X + SIDE_W - 10, py_box + INSET_H + 4],
                                   radius=3, fill=(13, 17, 23, 195))
            draw.text((SIDE_X + 16, py_box + INSET_H - 10), sub_txt, fill=COL_MUTED, font=f_tiny)

        # --- Bottom Telemetry HUD: Scrolling Error Sparkline + Running Mean Badges ---
        hud_y = MAIN_Y + MAIN_H + 12
        draw.rounded_rectangle([PAD, hud_y, CW - PAD, CH - 10], radius=8, fill=COL_PANEL, outline=COL_BORDER, width=1)
        draw.text((PAD + 12, hud_y + 8), "FRAME-BY-FRAME TRACKING ERROR (px at 1280×720, lower is better)",
                  fill=COL_MUTED, font=f_tiny)

        gx0, gx1 = PAD + 44, CW - PAD - 235
        gy0, gy1 = hud_y + 28, CH - 22
        # Gridlines
        for val in (0, 100, 200):
            yy_g = gy1 - (val / ymax) * (gy1 - gy0)
            draw.line([gx0, yy_g, gx1, yy_g], fill=(38, 44, 54), width=1)
            draw.text((PAD + 10, yy_g - 6), f"{val:>3}", fill=COL_MUTED, font=f_tiny)

        for mkey, _, col in model_draw:
            poly = []
            for j in range(idx + 1):
                tt = t_slice[j]
                px_g = gx0 + (j / max(HERO_LEN - 1, 1)) * (gx1 - gx0)
                py_g = gy1 - (min(float(errs[mkey][tt]), ymax) / ymax) * (gy1 - gy0)
                poly.append((px_g, py_g))
            if len(poly) > 1:
                draw.line(poly, fill=col, width=2 if mkey == "hintNL" else 1)
            # Current dot
            draw.ellipse([poly[-1][0] - 3, poly[-1][1] - 3, poly[-1][0] + 3, poly[-1][1] + 3], fill=col)

        # Vertical playhead
        cur_x = gx0 + (idx / max(HERO_LEN - 1, 1)) * (gx1 - gx0)
        draw.line([cur_x, gy0, cur_x, gy1], fill=(240, 246, 252, 90), width=1)

        # Running average readout cards (right side of HUD)
        bx = gx1 + 18
        draw.text((bx, hud_y + 8), "RUNNING CLIP AVG", fill=COL_MUTED, font=f_tiny)
        for row_i, (mkey, name, col) in enumerate([
            ("hintNL", "Hint-SS", COL_CYAN),
            ("tracknet", "No-Hint", COL_AMBER),
            ("hintNLTF", "Hint-TF", COL_ROSE),
        ]):
            avg_so_far = float(np.mean(errs[mkey][HERO_T0:t + 1]))
            ry = hud_y + 28 + row_i * 25
            draw.rounded_rectangle([bx, ry, CW - PAD - 12, ry + 21], radius=4, fill=(13, 17, 23))
            draw.ellipse([bx + 8, ry + 6, bx + 16, ry + 14], fill=col)
            draw.text((bx + 24, ry + 4), f"{name:<8} {avg_so_far:5.1f} px", fill=COL_WHITE if mkey == "hintNL" else COL_MUTED, font=f_mono)

        arr = np.asarray(canvas)
        mp4_frames.append(arr)
        gif_img = canvas.resize((768, 429), Image.Resampling.LANCZOS)
        gif_frames.append(gif_img)

        if t == 194:
            canvas.save(os.path.join(ASSETS, "hero_preview.png"))

    # Write MP4
    mp4_path = os.path.join(ASSETS, "hero_rally.mp4")
    vw = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (CW, CH))
    for fr in mp4_frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()

    # Write compact, crisp GIF (global adaptive palette for small size + zero flicker)
    gif_path = os.path.join(ASSETS, "hero_rally.gif")
    q_frames = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in gif_frames]
    q_frames[0].save(
        gif_path,
        save_all=True,
        append_images=q_frames[1:],
        duration=100,  # 10 fps slow-mo
        loop=0,
        optimize=True,
    )
    print(f"wrote {mp4_path} ({os.path.getsize(mp4_path)/1e6:.2f} MB) and {gif_path} ({os.path.getsize(gif_path)/1e6:.2f} MB)")


def export_explorer_bundle(brain, labels_clip, preds_npz):
    """Export lightweight WebP sprite sheets + rally JSON for docs/index.html (< 2 MB total)."""
    os.makedirs(DOCS_DATA, exist_ok=True)
    C = preds_npz["clips"]
    off = sum(int(m) for _, m in C[:CLIP_IDX])
    n = int(C[CLIP_IDX][1])
    t0, t1 = EXPLORER_T0, EXPLORER_T0 + EXPLORER_LEN

    gt_xyv = labels_clip[t0:t1]
    bundle = {
        "clip_index": CLIP_IDX,
        "start_frame": t0,
        "num_frames": EXPLORER_LEN,
        "sprite_cols": SPRITE_COLS,
        "sprite_rows": SPRITE_ROWS,
        "frame_w": 256,
        "frame_h": 144,
        "heat_w": 64,
        "heat_h": 36,
        "gt": [[round(float(x), 4), round(float(y), 4), int(v > 0.5)] for x, y, v in gt_xyv],
        "conditions": {},
    }

    for kind, lvl, slug, label in EXPLORER_CONDS:
        b = brain[slug]
        cond_key = f"{kind}_{lvl}"
        # Build 12x8 WebP sprite sheet for degraded video frames (256x144 each -> 3072x1152)
        sheet = Image.new("RGB", (SPRITE_COLS * 256, SPRITE_ROWS * 144))
        hsheet = Image.new("RGB", (SPRITE_COLS * 64, SPRITE_ROWS * 36))
        for i in range(EXPLORER_LEN):
            r, c = divmod(i, SPRITE_COLS)
            sheet.paste(Image.fromarray(b["frames"][t0 + i]), (c * 256, r * 144))
            hm_rgb = colorize_map(b["probs"][t0 + i], "inferno")
            hsheet.paste(Image.fromarray(hm_rgb), (c * 64, r * 36))

        f_path = os.path.join(DOCS_DATA, f"frames_{slug}.webp")
        h_path = os.path.join(DOCS_DATA, f"heat_{slug}.webp")
        sheet.save(f_path, "WEBP", quality=82, method=4)
        hsheet.save(h_path, "WEBP", quality=85, method=4)

        preds_dict = {}
        for m in ("hintNL", "tracknet", "hintNLTF", "hintNLCT"):
            arr = preds_npz[f"{m}|{cond_key}"][off + t0:off + t1]
            preds_dict[m] = [[round(float(x), 4), round(float(y), 4)] for x, y in arr[:, :2]]

        fb = b["prev_fb"][t0:t1]
        peaks = [round(float(b["probs"][t0 + i].max()), 4) for i in range(EXPLORER_LEN)]
        bundle["conditions"][slug] = {
            "label": label,
            "cond_key": cond_key,
            "frames_sprite": f"data/frames_{slug}.webp",
            "heat_sprite": f"data/heat_{slug}.webp",
            "hint_prev": [[round(float(x), 4), round(float(y), 4), round(float(v), 3)] for x, y, v in fb],
            "heat_peak": peaks,
            "preds": preds_dict,
        }
        print(f"wrote {slug} sprites: frames={os.path.getsize(f_path)/1e3:.0f} KB, heat={os.path.getsize(h_path)/1e3:.0f} KB")

    r_path = os.path.join(DOCS_DATA, "rally_clip3.json")
    with open(r_path, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    print(f"wrote {r_path} ({os.path.getsize(r_path)/1e3:.0f} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "tennis_256x144.npz"))
    ap.add_argument("--static-only", action="store_true")
    args = ap.parse_args()

    runs, conds, stats = load_results()
    export_metrics_json(runs, conds, stats)
    make_static_figures(runs, conds, stats)

    if args.static_only:
        return
    if not os.path.exists(args.data):
        sys.exit(f"Dataset not found at {args.data}. Pass --data /path/to/tennis_256x144.npz or --static-only.")

    preds_npz = np.load(PRED_FILE)
    brain, labels_clip = infer_clip_brain(args.data)
    render_hero_animation(brain, labels_clip, preds_npz)
    export_explorer_bundle(brain, labels_clip, preds_npz)


if __name__ == "__main__":
    main()
