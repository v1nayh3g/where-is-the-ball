# Results Directory

Results are organized by milestone so earlier paper numbers stay frozen as new experiments are added.

| Folder | Milestone | Dataset & Scope | Release Tag |
|---|---|---|---|
| `v1_tennis/` | **v1 (CS 652 Paper)** | TrackNet tennis (10 games, 95 clips, 65/9/21 split), 14 test conditions (4 unseen), 8 models x 3 seeds (`final/` = 27 JSONs + `tuning/` + `predictions_s0.npz`) | `v1.0-cs652` |
| `ledger.tsv` | **All versions** | Append-only experiment log across v1, v2, and v3 runs (generated from result JSONs) | — |

Upcoming milestones (`v2_multisport/`, `v2_h264/`, `v3_crossdomain/`) will be added as sibling folders without touching `v1_tennis/`.
