# Training handoff archive (2026-12-02)

Everything produced while training on the remote platform, kept as-is. The live
repo (root `src/`, `outputs/`, `data/`) is the `badminton-shot-prediction-handoff` export.

| Folder | What it is |
| --- | --- |
| `scripts/` | Scripts run on the training platform: CPU/GPU parity checks, inference diagnosis, single-seed ablation, demo pixel export, README regeneration, handoff verification. Several import the platform's `qualia` module and won't run locally. |
| `runs/badminton-campaign-check`, `runs/badminton-campaign-check2` | Early short campaign runs: small checkpoints, curves, results, figures, demo predictions for one match. `check2` adds the player-style and counterfactual analysis. |
| `runs/badminton-cpu-handoff-smoke` | Smoke-test campaign output used to check the end-to-end pipeline. |
| `audit-verification/` | Dataset audit tables (coverage, missing values, timing checks, video inventory). Same as `outputs/audit/` minus the write-up. |
| `snapshots/badminton-shot-prediction` | Full repo export including `outputs/smoke/checkpoint.pt`. |
| `snapshots/badminton-cpu-handoff-clone` | Repo clone used for the fresh-CPU verification (`scripts/verify_badminton_fresh_cpu.py`); older `src/analysis.py`. |

Nested `.gitignore` files in the snapshots were renamed to `.gitignore.original` so every file is tracked.
The raw ShuttleSet source (`shuttle-source.zip`) is unpacked at `data/raw/shuttle-source/`.
