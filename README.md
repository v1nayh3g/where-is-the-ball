<div align="center">

# Where Is The Ball?

### Feeding a Causal Ball Tracker Its Own Predictions in Degraded Video

[![Interactive Explorer](https://img.shields.io/badge/Interactive-Web%20Explorer-38bdf8?style=for-the-badge)](https://v1nayh3g.github.io/where-is-the-ball/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-f43f5e?style=for-the-badge)](docs/paper.pdf)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-fbbf24?style=for-the-badge)](https://huggingface.co/v1nayh3g/where-is-the-ball)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=for-the-badge)](LICENSE)

*When video gets blurry, noisy, or heavily compressed, a ball tracker forgets where the ball was.<br/>Draw its own previous prediction back onto the next frame as a faint Gaussian dot — and train it on its own mistakes.*

<br/>

<img src="assets/hero_rally.gif" alt="Hint-SS tracking a blurred tennis rally with live 10th hint channel and predicted heatmap" width="100%"/>

<sub>Fixed median-error test clip (#3, zero cherry-picking) under Blur &sigma;=2.0. Left: degraded video with fading motion trails and glowing cyan self-hint aura. Right: the actual 10th input channel (<code>magma</code>) and predicted 36&times;64 probability heatmap (<code>inferno</code>). <a href="https://v1nayh3g.github.io/where-is-the-ball/"><b>Try the interactive frame scrubber &rarr;</b></a></sub>

</div>

---

## The Whole Idea in 12 Lines of PyTorch

Most sports ball trackers feed a stack of frames into a U-Net and decode each frame independently. When blur, compression, or low light wipes out the ball for a few frames, the heatmap flattens and the prediction jumps wildly across the court.

**Hint-SS** makes one minimal change to a 3-frame ResNet-18 U-Net: render the model's own previous prediction as a Gaussian blob (&sigma; = 4 px at 256&times;144, scaled by predicted visibility) and feed it as a **zero-initialized 10th input channel**. No LSTM, no Kalman filter, no post-processing.

```python
for t in range(T):
    # 1. Draw the previous prediction (or GT early in training) as a Gaussian hint channel
    px, py, pv = prev[:, 0:1, None] * W, prev[:, 1:2, None] * H, prev[:, 2:3, None].clamp(0, 1)
    hint = torch.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * 4.0 ** 2)) * pv

    # 2. Concatenate [frame_{t-2}, frame_{t-1}, frame_t, hint] -> 10-channel ResNet-18 U-Net
    coords, logits, feat = encoder(torch.cat([frames_3[:, t], hint[:, None]], dim=1))
    pred = refine(coords, feat)

    # 3. Scheduled sampling: decay p linearly 1 -> 0 over the first 75% of training
    use_gt = (torch.rand(B, 1, device=x.device) < p).float() if training else 0.0
    prev = use_gt * gt[:, t] + (1.0 - use_gt) * pred
```

The catch — and the main empirical finding — is **how you train the hint**:
- **Always feed ground truth (`Hint-TF`)**: the detector learns to blindly copy the dot, then collapses at test time (`208.4 px` avg error — worse than guessing the center of the court).
- **Feed noisy ground truth (`Hint-Noise`, CenterTrack-style)**: synthetic jitter doesn't match real drift geometry, causing massive seed instability (`165.1 ± 59.4 px`).
- **Feed the model's own predictions via scheduled sampling (`Hint-SS`)**: the detector learns when to trust the hint and when to recover from its own errors (`117.1 ± 4.6 px`).

---

## Honest Results at a Glance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/crossover_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/crossover_light.png">
    <img alt="Degradation crossover across downscaling, noise, blur, and unseen corruptions" src="assets/crossover_dark.png" width="100%">
  </picture>
</p>

All numbers below are means over **3 random seeds** on the TrackNet tennis test games (Games 9–10, 21 clips, 3,625 visible frames, px at 1280&times;720; lower is better). Every number is generated directly from [`results/v1_tennis/final/`](results/v1_tennis/final) by [`src/make_tables.py`](src/make_tables.py).

| Model | Clean (px &darr;) | 14-Cond Avg (px &darr;) | Degraded Jitter &darr; | Hint-SS vs. Baseline (W / T / L)* |
|---|---:|---:|---:|:---:|
| **Hint-SS (ours, no LSTM)** | 49.4 | **117.1 &plusmn; 4.6** | 38.1 | — |
| Hint-SS + LSTM | 55.0 | 120.5 &plusmn; 10.6 | **24.8** | 1 / 11 / 2 |
| TrackNet-style (same detector, no hint) | 84.4 | 138.7 &plusmn; 9.0 | 102.2 | 7 / 7 / 0 |
| Per-frame + EMA | 92.1 | 146.9 &plusmn; 1.9 | 29.4 | 7 / 7 / 0 |
| Per-frame | 91.3 | 150.0 &plusmn; 2.8 | 72.6 | 7 / 7 / 0 |
| **TrackNetV2** | **46.2** | 151.9 &plusmn; 9.2 | 232.3 | **8 / 6 / 0** |
| Hint-Noise (CenterTrack-style) | 112.7 | 165.1 &plusmn; 59.4 | 51.6 | 14 / 0 / 0 |
| Hint-TF (teacher forcing) | 126.3 | 208.4 &plusmn; 0.5 | 27.7 | 14 / 0 / 0 |
| *Constant guess (train mean)* | *157.1* | *157.1* | — | — |

<sub>*Paired two-sided Wilcoxon test over the 21 test clips with Holm correction across all 14 conditions (p &lt; 0.05 and 95% bootstrap CI excluding 0).</sub>

> **Where Hint-SS wins — and where it doesn't:**
> - **Wins:** Ties TrackNetV2 on clean & mild corruptions (6/14 n.s., 0 losses) and beats it significantly in **8/14** severe and unseen conditions (down &times;8, noise 0.1/0.2, blur 4, JPEG q20/q8, low light &times;0.3/&times;0.12), while cutting degraded tracking jitter by **~6&times;** (`38.1` vs `232.3`).
> - **Honest caveat:** When TrackNetV2 *does* lock onto the ball, its full-resolution 256&times;144 heatmap is sharper than our 64&times;36 soft-argmax head: TrackNetV2 keeps higher **Acc@10** on both clean (`72.0%` vs `52.7%`) and degraded clips (`24.5%` vs `18.2%`). Hint-SS's gain comes from eliminating catastrophic misses and erratic jumps — not sharper sub-pixel precision. In extreme low light (&times;0.12), simple Per-frame + EMA (`163.7 px`) still edges out Hint-SS (`167.8 px`).

### Why Training the Hint Matters

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/why_ss_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/why_ss_light.png">
    <img alt="Ablation comparing Hint-TF, Hint-Noise, No-Hint, and Hint-SS across regimes" src="assets/why_ss_dark.png" width="96%">
  </picture>
</p>

<details>
<summary><b>View full 14-condition significance matrix (Holm-corrected Wilcoxon)</b></summary>
<br/>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sigmap_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/sigmap_light.png">
    <img alt="14-condition paired Wilcoxon + Holm significance map" src="assets/sigmap_dark.png" width="100%">
  </picture>
</p>
</details>

---

## Reproduce in 3 Tiers

Checkpoints are hosted on **GitHub Releases (`v1.0-cs652`)** and **Hugging Face (`v1nayh3g/where-is-the-ball`)** so this repo stays lightweight (&lt; 10 MB). `src/reproduce.py` downloads and SHA-256-verifies weights automatically.

| Tier | What It Reproduces | Needs | Time (RTX 4070 Laptop) |
|---|---|---|---|
| **0 — Browse** | Interactive rally scrubber, live hint/heatmap view, 14-cond explorer | Browser only | Instant ([launch](https://v1nayh3g.github.io/where-is-the-ball/)) |
| **1 — Instant** | Every paper table, statistical test, figure, and `numbers.tex` from shipped JSONs | CPU only | &lt; 1 min |
| **2 — Eval** | Re-evaluate the 12 released checkpoints across all 14 test conditions | GPU + dataset | ~3.5 min / checkpoint |
| **3 — Retrain** | Train all 8 models &times; 3 seeds from scratch | GPU + dataset | ~23–27 min / run (TrackNetV2: ~44 min) |

### Setup

```bash
git clone https://github.com/v1nayh3g/where-is-the-ball.git
cd where-is-the-ball
pip install -r requirements.txt
pytest tests/test_invariants.py -v   # 5 fast CPU invariant checks (< 5 s)
```

### Tier 1: Regenerate All Paper Numbers & Plots (CPU, &lt; 1 min)

```bash
cd src
python make_tables.py                # reads ../results/v1_tennis/final -> writes ../out/
python make_qualitative.py           # significance map + trajectory plot (uses shipped predictions_s0.npz)
python make_visuals.py --static-only # regenerates README dark/light figures + docs/data/metrics.json
```

### Data Preparation (Tiers 2 & 3)

We use the **TrackNet tennis dataset** (Huang et al., AVSS 2019: 10 games, 95 clips, 19,835 frames at 1280&times;720). We do not redistribute the dataset; download `Dataset.zip` (~2.6 GB) via the mirror linked in [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet) and respect its original terms of use.

```bash
cd src
python prep.py /path/to/Dataset      # writes src/data/tennis_256x144.npz (~2.2 GB)
python verify_data.py                # checks exact 19,835 frames / 95 clips / 65-9-21 game split
```

### Tier 2 & Tier 3: Auto-Download Weights, Evaluate, or Retrain

```bash
cd src
python reproduce.py eval             # auto-downloads 12 checkpoints (GitHub Release / HF fallback) & evaluates
python reproduce.py train hintNL     # retrain Hint-SS (3 seeds) from scratch
python reproduce.py --dry-run train  # preview exact commands for all 8 models
python make_visuals.py               # regenerate Hero GIF/MP4 + interactive web explorer sprites
```

<details>
<summary><b>Exact model flags &amp; paper-to-code recipe map</b></summary>

| Paper Name | Result Tag | Exact `src/exp.py` Flags (+ `--seed 0/1/2`) |
|---|---|---|
| **Hint-SS (proposed)** | `hintNL` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4` |
| Hint-TF | `hintNLTF` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0` |
| Hint-Noise | `hintNLCT` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0 --ct_noise 1` |
| Hint-SS + LSTM | `hint` | `--model hint --lr 6e-4` |
| TrackNet-style | `tracknet` | `--model tracknet --lr 6e-4 --eval_every 750` |
| TrackNetV2 | `tracknetv2` | `--model tracknetv2 --batch 16 --lr 1e-3 --steps 12000 --eval_every 2000` |
| Per-frame / + EMA | `frame` / `frame_ema` | `--model frame --lr 3e-4` |
| Earlier LSTM design | `ours` | `--model orig_ss --lr 6e-4 --eval_every 750` |

Shared defaults: 3,000 steps, batch 8 windows &times; 32 frames, AdamW (`wd=1e-4`), one-cycle LR (5% warm-up), `bf16` autocast (with `float32` coords/loss/metrics), grad clip 1.0. Validation-only checkpoint selection after the scheduled sampling schedule finishes decaying (75% of training).

</details>

---

## Living Research Roadmap

This repository is actively maintained as the project expands beyond the initial v1 study. All v1 results are frozen under [`results/v1_tennis/`](results/v1_tennis) and tracked in [`results/ledger.tsv`](results/ledger.tsv).

- [x] **v1 (`v1.0-cs652`)**: TrackNet tennis, 14 test conditions (4 unseen), Hint-SS vs. TrackNetV2 / No-Hint / Hint-TF / Hint-Noise / LSTM / Per-frame + EMA (3 seeds each), interactive explorer.
- [ ] **v2 — Multi-Sport & Real Compression**: Badminton & WASB multi-sport datasets, real H.264/FFmpeg codec degradation, pure free-running (`eps=0`) control, higher-res heatmap head to close the clean Acc@10 gap, TrackNetV3 / WASB baselines, ViT/Swin backbone-agnosticism check.
- [ ] **v3 — Cross-Domain Self-Feedback**: Comparing scheduled sampling, DAgger, and noise injection across degraded pose tracking, MOT, and noisy sequential state estimation.

---

## Repository Layout

```text
where-is-the-ball/
├── src/                    # Flat, readable PyTorch code (exp.py, reproduce.py, make_tables.py, make_visuals.py)
├── tests/                  # Fast CPU invariant tests (causal leak, zero-init hint, split disjointness, JSON parity)
├── results/v1_tennis/      # Frozen v1 result JSONs (27 runs), tuning logs, seed-0 predictions
├── results/ledger.tsv      # Append-only experiment log across milestones
├── weights_manifest.json   # SHA-256 checksums + GitHub Release & Hugging Face URLs for checkpoints
├── assets/                 # Hero GIF/MP4 & dual-theme dark/light README plots
├── docs/                   # Zero-install GitHub Pages interactive explorer (index.html + WebP sprites)
├── AGENTS.md / CLAUDE.md   # Scientific & coding invariants for human/agent contributors
└── .claude/skills/         # 3 focused repo workflows (run-experiment, make-visual, release-check)
```

---

## Citation & License

Code is released under the [MIT License](LICENSE). The TrackNet tennis dataset is not redistributed and retains its original license.

```bibtex
@misc{vinay2026whereistheball,
  title  = {Where Was the Ball? Feeding a Tracker Its Own Predictions in Degraded Video},
  author = {Vinay},
  year   = {2026},
  url    = {https://github.com/v1nayh3g/where-is-the-ball}
}
```
