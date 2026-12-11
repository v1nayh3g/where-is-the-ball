<div align="center">

# Where Is The Ball?

### Feeding a causal ball tracker its own predictions in degraded video

[![Interactive Explorer](https://img.shields.io/badge/Interactive-Web%20Explorer-38bdf8?style=for-the-badge)](https://v1nayh3g.github.io/where-is-the-ball/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-f43f5e?style=for-the-badge)](docs/paper.pdf)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-fbbf24?style=for-the-badge)](https://huggingface.co/v1nayh3g/where-is-the-ball)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399?style=for-the-badge)](LICENSE)

*In blurry, noisy or heavily compressed video, a ball tracker loses track of where the ball was.<br/>Hint-SS draws the tracker's previous prediction onto the next frame as a faint Gaussian dot, and trains it on its own mistakes.*

<br/>

<img src="assets/hero_rally.gif" alt="Hint-SS tracking a blurred tennis rally with live 10th hint channel and predicted heatmap" width="100%"/>

<sub>Test clip #3, chosen because it has the median error (not hand-picked), under blur &sigma;=2.0. Left: degraded video with motion trails and the hint drawn in cyan. Right: the 10th input channel (<code>magma</code>) and the predicted 36&times;64 heatmap (<code>inferno</code>). <a href="https://v1nayh3g.github.io/where-is-the-ball/">Interactive frame scrubber</a></sub>

</div>


## The idea in 12 lines of PyTorch

Most sports ball trackers feed a stack of frames into a U-Net and decode each frame on its own. When blur, compression or low light hides the ball for a few frames, the heatmap goes flat and the prediction jumps across the court.

Hint-SS changes one thing in a 3-frame ResNet-18 U-Net. It draws the model's previous prediction as a Gaussian blob (&sigma; = 4 px at 256&times;144, scaled by predicted visibility) and feeds it in as a 10th input channel whose weights start at zero. There is no LSTM, Kalman filter or post-processing.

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

The main finding is that what you put in the hint during training decides whether it helps:
- Ground truth every time (`Hint-TF`): the detector learns to copy the dot and fails at test time, with 208.4 px mean error. Guessing the training-set mean position scores 157.1 px.
- Ground truth plus noise (`Hint-Noise`, as in CenterTrack): random jitter does not look like the drift a real tracker makes, and results swing widely across seeds (165.1 ± 59.4 px).
- The model's own predictions, phased in by scheduled sampling (`Hint-SS`): the detector learns when to trust the hint and when to ignore it (117.1 ± 4.6 px).


## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/crossover_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/crossover_light.png">
    <img alt="Degradation crossover across downscaling, noise, blur, and unseen corruptions" src="assets/crossover_dark.png" width="100%">
  </picture>
</p>

All numbers are means over 3 seeds on the TrackNet tennis test games (Games 9–10, 21 clips, 3,625 visible frames, px at 1280&times;720; lower is better). They are generated from [`results/v1_tennis/final/`](results/v1_tennis/final) by [`src/make_tables.py`](src/make_tables.py).

| Model | Clean (px &darr;) | 14-Cond Avg (px &darr;) | Degraded Jitter &darr; | Hint-SS vs. Baseline (W / T / L)* |
|---|---:|---:|---:|:---:|
| Hint-SS (ours, no LSTM) | 49.4 | 117.1 &plusmn; 4.6 | 38.1 | — |
| Hint-SS + LSTM | 55.0 | 120.5 &plusmn; 10.6 | 24.8 | 1 / 11 / 2 |
| TrackNet-style (same detector, no hint) | 84.4 | 138.7 &plusmn; 9.0 | 102.2 | 7 / 7 / 0 |
| Per-frame + EMA | 92.1 | 146.9 &plusmn; 1.9 | 29.4 | 7 / 7 / 0 |
| Per-frame | 91.3 | 150.0 &plusmn; 2.8 | 72.6 | 7 / 7 / 0 |
| TrackNetV2 | 46.2 | 151.9 &plusmn; 9.2 | 232.3 | 8 / 6 / 0 |
| Hint-Noise (CenterTrack-style) | 112.7 | 165.1 &plusmn; 59.4 | 51.6 | 14 / 0 / 0 |
| Hint-TF (teacher forcing) | 126.3 | 208.4 &plusmn; 0.5 | 27.7 | 14 / 0 / 0 |
| *Constant guess (train mean)* | *157.1* | *157.1* | — | — |

<sub>*Paired two-sided Wilcoxon test over the 21 test clips with Holm correction across all 14 conditions (p &lt; 0.05 and 95% bootstrap CI excluding 0).</sub>

Against TrackNetV2, Hint-SS shows no significant difference on clean video and mild corruptions (6 of 14 conditions) and is significantly better on the other 8, the severe and unseen ones (downscale &times;8, noise 0.1 and 0.2, blur 4, JPEG q20 and q8, low light &times;0.3 and &times;0.12). Its jitter on degraded video is about 6&times; lower (38.1 vs 232.3).

TrackNetV2 is more precise when it does find the ball. Its 256&times;144 heatmap is finer than our 64&times;36 soft-argmax head, and it has higher Acc@10 on clean clips (72.0% vs 52.7%) and degraded clips (24.5% vs 18.2%). Hint-SS lowers mean error by avoiding large misses and jumps. In the darkest setting (&times;0.12), per-frame + EMA (163.7 px) is slightly better than Hint-SS (167.8 px).

### How the hint is trained

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/why_ss_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/why_ss_light.png">
    <img alt="Ablation comparing Hint-TF, Hint-Noise, No-Hint, and Hint-SS across regimes" src="assets/why_ss_dark.png" width="96%">
  </picture>
</p>

<details>
<summary>Full 14-condition significance matrix (Holm-corrected Wilcoxon)</summary>
<br/>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sigmap_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/sigmap_light.png">
    <img alt="14-condition paired Wilcoxon + Holm significance map" src="assets/sigmap_dark.png" width="100%">
  </picture>
</p>
</details>


## Reproducing

Checkpoints live on GitHub Releases (`v1.0-cs652`) and Hugging Face (`v1nayh3g/where-is-the-ball`), which keeps the repo under 10 MB. `src/reproduce.py` downloads them and checks their SHA-256 hashes.

| Tier | What it reproduces | Needs | Time (RTX 4070 Laptop) |
|---|---|---|---|
| 0, browse | Rally scrubber, hint and heatmap view, 14-condition explorer | Browser | [open](https://v1nayh3g.github.io/where-is-the-ball/) |
| 1, tables | Every paper table, statistical test, figure, and `numbers.tex` from shipped JSONs | CPU only | &lt; 1 min |
| 2, evaluate | Re-evaluate the 12 released checkpoints across all 14 test conditions | GPU + dataset | ~3.5 min / checkpoint |
| 3, retrain | Train all 8 models &times; 3 seeds from scratch | GPU + dataset | ~23–27 min / run (TrackNetV2: ~44 min) |

### Setup

```bash
git clone https://github.com/v1nayh3g/where-is-the-ball.git
cd where-is-the-ball
pip install -r requirements.txt
pytest tests/test_invariants.py -v   # 5 fast CPU invariant checks (< 5 s)
```

### Tier 1: paper numbers and plots (CPU, under 1 min)

```bash
cd src
python make_tables.py                # reads ../results/v1_tennis/final -> writes ../out/
python make_qualitative.py           # significance map + trajectory plot (uses shipped predictions_s0.npz)
python make_visuals.py --static-only # regenerates README dark/light figures + docs/data/metrics.json
```

### Data (tiers 2 and 3)

We use the TrackNet tennis dataset (Huang et al., AVSS 2019: 10 games, 95 clips, 19,835 frames at 1280&times;720). We do not redistribute the dataset; download `Dataset.zip` (~2.6 GB) via the mirror linked in [yastrebksv/TrackNet](https://github.com/yastrebksv/TrackNet) and respect its original terms of use.

```bash
cd src
python prep.py /path/to/Dataset      # writes src/data/tennis_256x144.npz (~2.2 GB)
python verify_data.py                # checks exact 19,835 frames / 95 clips / 65-9-21 game split
```

### Tiers 2 and 3: evaluate or retrain

```bash
cd src
python reproduce.py eval             # auto-downloads 12 checkpoints (GitHub Release / HF fallback) & evaluates
python reproduce.py train hintNL     # retrain Hint-SS (3 seeds) from scratch
python reproduce.py --dry-run train  # preview exact commands for all 8 models
python make_visuals.py               # regenerate hero GIF/MP4 and explorer sprites
```

<details>
<summary>Model flags for each paper result</summary>

| Paper name | Result tag | `src/exp.py` flags (+ `--seed 0/1/2`) |
|---|---|---|
| Hint-SS (proposed) | `hintNL` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4` |
| Hint-TF | `hintNLTF` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0` |
| Hint-Noise | `hintNLCT` | `--model hint --no_lstm 1 --refiner 0 --lr 6e-4 --floor 1.0 --ct_noise 1` |
| Hint-SS + LSTM | `hint` | `--model hint --lr 6e-4` |
| TrackNet-style | `tracknet` | `--model tracknet --lr 6e-4 --eval_every 750` |
| TrackNetV2 | `tracknetv2` | `--model tracknetv2 --batch 16 --lr 1e-3 --steps 12000 --eval_every 2000` |
| Per-frame / + EMA | `frame` / `frame_ema` | `--model frame --lr 3e-4` |
| Earlier LSTM design | `ours` | `--model orig_ss --lr 6e-4 --eval_every 750` |

Shared defaults: 3,000 steps, batch 8 windows &times; 32 frames, AdamW (`wd=1e-4`), one-cycle LR (5% warm-up), `bf16` autocast (with `float32` coords/loss/metrics), grad clip 1.0. Validation-only checkpoint selection after the scheduled sampling schedule finishes decaying (75% of training).

</details>


## Roadmap

The v1 results are frozen under [`results/v1_tennis/`](results/v1_tennis) and tracked in [`results/ledger.tsv`](results/ledger.tsv).

- [x] v1 (`v1.0-cs652`): TrackNet tennis, 14 test conditions (4 unseen), Hint-SS vs. TrackNetV2 / No-Hint / Hint-TF / Hint-Noise / LSTM / Per-frame + EMA (3 seeds each), interactive explorer.
- [ ] v2, more sports and real compression: badminton and the WASB multi-sport data, real H.264 degradation through FFmpeg, a free-running (`eps=0`) control, a higher-resolution heatmap head to close the clean Acc@10 gap, TrackNetV3 and WASB baselines, and a check with ViT/Swin backbones.
- [ ] v3, other tasks: scheduled sampling vs DAgger vs noise injection on degraded pose tracking, multi-object tracking and noisy state estimation.


## Layout

```text
where-is-the-ball/
├── src/                    # PyTorch code (exp.py, reproduce.py, make_tables.py, make_visuals.py)
├── tests/                  # CPU invariant tests (causal leak, zero-init hint, split disjointness, JSON parity)
├── results/v1_tennis/      # Frozen v1 result JSONs (27 runs), tuning logs, seed-0 predictions
├── results/ledger.tsv      # Append-only experiment log across milestones
├── weights_manifest.json   # SHA-256 checksums + GitHub Release & Hugging Face URLs for checkpoints
├── assets/                 # Hero GIF/MP4 and dark/light README plots
├── docs/                   # GitHub Pages explorer (index.html + WebP sprites)
├── AGENTS.md / CLAUDE.md   # Rules for contributors and coding agents
└── .claude/skills/         # 3 repo workflows (run-experiment, make-visual, release-check)
```


## Citation and license

Code is released under the [MIT License](LICENSE). The TrackNet tennis dataset is not redistributed and retains its original license.

```bibtex
@misc{vinay2026whereistheball,
  title  = {Where Was the Ball? Feeding a Tracker Its Own Predictions in Degraded Video},
  author = {Vinay},
  year   = {2026},
  url    = {https://github.com/v1nayh3g/where-is-the-ball}
}
```
