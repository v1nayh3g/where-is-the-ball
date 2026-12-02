---
name: release-check
description: Verify reproducibility, README-to-JSON parity, clean git history (no weights/paths/PII), and release readiness before pushing or tagging a new version.
---

# Skill: release-check

Run before pushing a release, tagging `vX.Y`, or updating headline numbers in `README.md`.

## Checklist
1. **Invariant tests:** `pytest tests/test_invariants.py` passes with 0 failures.
2. **Clean-room Tier 1 check:** Run `python src/make_tables.py` from a fresh working state and confirm `out/stats.json`, `out/tables/*.tex`, and `out/numbers.tex` regenerate cleanly on CPU in < 60s.
3. **Number parity:** Verify every number quoted in `README.md`, `CLAUDE.md`, and `docs/data/metrics.json` matches `results/*/final/*.json` to display precision.
4. **Git hygiene:** Confirm `git status` and `git ls-files` contain **zero** `.pt`/`.pth` weights, **zero** dataset `.npz` files (only `predictions_s0.npz`), and total repo size stays under 15 MB.
5. **Portability & PII grep:** Search tracked files for local Windows/Linux paths (`C:\Users`, `/home/`, `OneDrive`) or stray temporary logs.
6. **Weights manifest:** Confirm every checkpoint in `checkpoints/` has a matching SHA-256 entry in `weights_manifest.json` and is attached to both GitHub Releases and Hugging Face Hub.
