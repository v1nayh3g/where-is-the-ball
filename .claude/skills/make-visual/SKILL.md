---
name: make-visual
description: Generate truthful, publication-grade, human-connecting figures, animated GIFs/MP4s, and interactive explorer assets for Where Is The Ball?.
---

# Skill: make-visual

Use when creating or updating README visuals, paper figures, animations, or `docs/index.html` interactive assets.

## 1. Truth-First Rules (Non-Negotiable)
- **No cherry-picking:** Fix clip selection by an objective rule (e.g., median-error test clip #3 under `blur 2.0`, or first test clip #0) and state that rule in the caption/code.
- **No deceptive encoding:** Never hide outliers, smooth error curves without saying so, truncate axes misleadingly, or drop conditions where a baseline wins.
- **Data provenance:** Every plotted number must come directly from `results/*/final/*.json`, `out/stats.json`, or `predictions_s0.npz`.

## 2. Visual Polish Standards
- **Matplotlib OO API:** Always use `fig, ax = plt.subplots(...)` — never pyplot globals.
- **Accessible & dual-theme:** Use colorblind-safe palettes (`#38bdf8` / `#2166ac` Hint-SS, `#f59e0b` / `#f4a582` No-Hint, `#ef4444` / `#d6604d` Hint-TF, `#a855f7` TrackNetV2) plus distinct markers/linestyles. Export both light and dark variants (`assets/*_light.png`, `assets/*_dark.png`) for GitHub `<picture>` embeds.
- **Animations (`hero_rally.gif`):** Show the closed loop visually — degraded video with fading comet trails + live 10th hint channel + live predicted probability heatmap + scrolling error HUD. Keep GIF size compact (< 4 MB) so GitHub renders it fast.
- **Inspect every output:** Visually open and inspect every generated PNG/GIF/HTML page before committing; fix clipped labels, overlaps, or low contrast immediately.
