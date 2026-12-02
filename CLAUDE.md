# CLAUDE.md — Where Is The Ball?

Read `AGENTS.md` first — it holds the hard scientific and coding invariants for this repo.

## Current State
- **v1 (`results/v1_tennis/`) is frozen:** TrackNet tennis (10 games, 95 clips, 19,835 frames; 65/9/21 split; 14 test conditions incl. 4 unseen).
  - Proposed model: **Hint-SS** (`hintNL`, ResNet-18 U-Net + 10th Gaussian hint channel trained with linear scheduled sampling, **no LSTM**).
  - Headline test numbers (mean over 3 seeds, px at 1280x720, lower is better): Hint-SS **49.4** clean / **117.1** 14-cond avg vs. TrackNet-style **84.4 / 138.7** (7/7/0), TrackNetV2 **46.2 / 151.9** (8/6/0), Hint-TF **126.3 / 208.4** (14/0/0), Hint-Noise **112.7 / 165.1** (14/0/0).
- **Weights:** Hosted on GitHub Release `v1.0-cs652` and Hugging Face `v1nayh3g/where-is-the-ball` (verified via `weights_manifest.json`).

## Planned v2 / v3 Experiments
- **v2 (Multi-sport & real compression):** Badminton & WASB datasets, real H.264/FFmpeg codec degradation, `eps=0` (pure free-running) control, TrackNetV3 / WASB baselines, backbone-agnostic test (ViT / Swin).
- **v3 (General self-feedback):** Cross-domain scheduled-sampled spatial/state feedback (pose, MOT, noisy time series, DAgger comparison).

## Workflow Skills
Use the focused skills in `.claude/skills/` when relevant:
- `run-experiment` — before designing/launching any v2/v3 run.
- `make-visual` — when creating or updating README/paper/web figures or animations.
- `release-check` — before tagging a new release or updating `README.md` numbers.
