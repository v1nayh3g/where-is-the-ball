# AGENTS.md — Where Is The Ball?

Compact rules for any human contributor or coding agent (Claude Code, Cursor, Codex, Antigravity) working in this repository.

## 1. Scientific Invariants (Non-Negotiable)
- **Never tune on the test set.** All hyperparameter, checkpoint, and architecture choices happen strictly on validation (Game 8 in v1; dedicated val split in v2+).
- **Every number traces to a file.** Never type or round numbers from memory in `README.md`, papers, or plots. Generate tables and stats from `results/*/final/*.json` via `src/make_tables.py`.
- **Report honestly.** Always report losses and trade-offs alongside wins (e.g., TrackNetV2's higher clean/Acc@10 precision vs. Hint-SS's degradation robustness and 6x lower jitter). Never cherry-pick seeds or clips.
- **Statistical bar.** Final comparisons require >= 3 seeds (report mean +/- SD across seeds) plus paired two-sided Wilcoxon tests with Holm correction and 95% bootstrap CIs (`src/make_tables.py`).
- **Pre-run gate.** Before launching any new GPU experiment, state: (1) Hypothesis, (2) Kill criterion, (3) Cheapest test. Log every completed run in `results/ledger.tsv`.

## 2. Code & Engineering Discipline
- **Keep it flat and readable.** Prefer plain PyTorch in `src/exp.py` over deep abstraction layers. Do not introduce Hydra, Lightning, or factory hierarchies unless a real multi-dataset/backbone pain point justifies a small module.
- **Frozen v1 reproducibility.** Never mutate `results/v1_tennis/`. New experiments go into `results/v2_<name>/` with their own config entry in `src/reproduce.py`.
- **Weights never go in Git.** Store `.pt` files in `checkpoints/` (gitignored) and publish via GitHub Releases + Hugging Face Hub, registered in `weights_manifest.json` with SHA-256 checksums.
- **No precision bleed.** Keep `torch.autocast("cuda", dtype=torch.bfloat16)` strictly scoped; convert coordinates/logits to `float32` before loss, feedback, or metric math.
- **Run invariant tests first.** After any model, data, or degradation change, run `pytest tests/test_invariants.py` (< 5 s on CPU) and a 300-step smoke test before full training.

## 3. Repository Map
- `src/exp.py` — core models (`Hint-SS`, `Hint-TF`, `Hint-Noise`, `TrackNet-style`, `TrackNetV2`, `Per-frame`), degradations, training & evaluation.
- `src/reproduce.py` — Tier 2/3 runner with automatic checkpoint download + SHA-256 check.
- `src/make_tables.py` — Tier 1 CPU regeneration of all paper tables, Holm-corrected tests, and `out/stats.json`.
- `src/make_visuals.py` — Hero GIF/MP4, dark+light README SVGs/PNGs, and `docs/data/` explorer bundle.
- `tests/test_invariants.py` — causal-leak, zero-init hint, split-disjointness, and result-JSON parity checks.
- `.claude/skills/` — focused workflows (`run-experiment`, `make-visual`, `release-check`).
