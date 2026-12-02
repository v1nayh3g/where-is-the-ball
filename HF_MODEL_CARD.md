---
license: mit
tags:
  - computer-vision
  - object-tracking
  - sports-analytics
  - pytorch
  - scheduled-sampling
  - robustness
datasets:
  - tracknet-tennis
library_name: pytorch
---

# Where Is The Ball? — Pretrained Checkpoints (v1 Tennis)

Pretrained PyTorch checkpoints for **Where Is The Ball? Feeding a Tracker Its Own Predictions in Degraded Video**.

- **GitHub Repo:** https://github.com/v1nayh3g/where-is-the-ball
- **Interactive Web Explorer:** https://v1nayh3g.github.io/where-is-the-ball/
- **Author:** Vinay
- **License:** MIT

## Model Summary

**Hint-SS (`hintNL`)** is a causal 3-frame ResNet-18 U-Net ball tracker that renders its own previous predicted position as a Gaussian blob (&sigma; = 4 px at 256&times;144, scaled by predicted visibility) into a zero-initialized 10th input channel, trained with linear scheduled sampling (decaying teacher forcing probability from 1 to 0 over the first 75% of training). No LSTM is used.

## Released Checkpoints (`v1_tennis/`, 12 files, ~14.5 MB each)

| Files | Paper Model | Clean Error (px &darr;) | 14-Cond Avg (px &darr;) | Notes |
|---|---|---:|---:|---|
| `hintNL_s{0,1,2}.pt` | **Hint-SS (proposed)** | 49.4 | **117.1 &plusmn; 4.6** | Main model (beats TrackNetV2 in 8/14, 0 losses) |
| `tracknet_s{0,1,2}.pt` | TrackNet-style (no hint) | 84.4 | 138.7 &plusmn; 9.0 | Identical detector without the 10th hint channel |
| `hintNLCT_s{0,1,2}.pt` | Hint-Noise | 112.7 | 165.1 &plusmn; 59.4 | CenterTrack-style synthetic hint noise ablation |
| `hintNLTF_s{0,1,2}.pt` | Hint-TF | 126.3 | 208.4 &plusmn; 0.5 | Teacher-forced hint ablation (collapses at test time) |

## Quick Download & Evaluation

```bash
git clone https://github.com/v1nayh3g/where-is-the-ball.git
cd where-is-the-ball/src
python reproduce.py --source hf download
python reproduce.py --source hf eval
```

All files are SHA-256 verified against `weights_manifest.json` in the GitHub repository.
