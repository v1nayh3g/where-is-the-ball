---
name: run-experiment
description: Design, sanity-check, run, and log new ML experiments in Where Is The Ball? with strict validation-only tuning, invariant tests, and append-only ledger tracking.
---

# Skill: run-experiment

Use before proposing, coding, or launching any v2/v3 training or ablation run.

## 1. Pre-Run Contract (Write Before Touching Code)
State these four items clearly before editing or launching a GPU job:
- **Hypothesis:** One falsifiable sentence predicting what changes and why.
- **Kill Criterion:** Exact validation threshold that kills the idea.
- **Cheapest Test:** Minimal 300-step smoke test or single-seed validation check first.
- **Equal Budget Check:** Confirm baselines get the same LR/tuning budget and identical data splits.

## 2. Mandatory Pre-Flight Checks
1. Run `pytest tests/test_invariants.py` (causal leak, zero-init hint channel, split disjointness).
2. Run a 300-step smoke test (`--steps 300 --no_test`) to verify loss drops, no NaNs, and VRAM fits.
3. Verify `--no_test` is set for ALL tuning trials. Never look at test metrics during model/LR selection.

## 3. Running Full Comparisons
1. Use >= 3 seeds (`--seed 0`, `1`, `2`) into a new folder `results/v2_<experiment>/` (never overwrite `results/v1_tennis/`).
2. Register the exact flags in `src/reproduce.py`.
3. Keep `bf16` autocast scoped to the forward pass; compute losses, feedback coords, and evaluation metrics in `float32`.

## 4. Post-Run Logging & Audit
1. Run `python src/make_tables.py results/v2_<experiment>` to compute paired Wilcoxon + Holm-corrected p-values and 95% bootstrap CIs.
2. Append one row per run/model to `results/ledger.tsv` (never delete failed or unfavourable runs — log NaNs and losses honestly).
3. If promoting new checkpoints, add them to `weights_manifest.json` (with SHA-256) and upload to GitHub Releases + Hugging Face Hub — never commit `.pt` files to Git.
