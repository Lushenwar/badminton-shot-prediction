# Badminton next-shot prediction

[![Next-shot predictions on held-out match footage](assets/demo/match13_1191.gif)](outputs/videos/match13_1191_final.mp4)

*Live predictions on a held-out match. Click for the full 1080p clip.*

## Headline

On held-out test matches, the three-seed ensemble improves:
- **Top-1 shot-type accuracy** from 48.3% (frequency baseline) to 53.3%.
- **Landing-zone accuracy** from 19.5% to 29.0%.

These gains are real but modest. Next-shot prediction is a noisy task: players disguise their shots on purpose, and even the best model's top guess is wrong almost half the time.

This model predicts the next shot type, annotated landing area (codes 1–16), and whether that recorded shot ends the rally. It uses past stroke types, area codes, player identity, score and rally order. Raw screen coordinates are excluded from model inputs. It does not estimate a 12×24 heatmap or meter distances.

## Evaluation

Matches, not strokes, were split into train, validation, test and demo groups. Shared match folders were deduplicated before splitting. Model selection uses validation shot NLL; test and demo were not used to select configurations. A prediction is evaluated for a stroke only when a preceding recorded stroke exists; landing metrics exclude missing area labels and end AUC excludes terminal rows with unknown point winner. Frequency baselines use smoothed previous-shot frequencies; the player baseline also conditions on the next player's training vocabulary ID. The no-player ablation removes both past and next-player embeddings. `single_seed` uses the same architecture, optimization settings and seed as the ablation, making it the more controlled identity comparison; `ensemble` averages three seeds.

| Population | Method | Top-1 | Top-3 | Shot NLL | Zone NLL | Zone accuracy | End AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test | global | 0.483 | 0.902 | 1.195 | 2.182 | 0.195 | 0.548 |
| demo | global | 0.481 | 0.937 | 1.190 | 2.200 | 0.201 | 0.564 |
| test | per_player | 0.498 | 0.897 | 1.226 | 2.243 | 0.207 | 0.580 |
| demo | per_player | 0.485 | 0.932 | 1.179 | 2.205 | 0.203 | 0.568 |
| test | ablation | 0.511 | 0.922 | 1.139 | 2.094 | 0.282 | 0.596 |
| demo | ablation | 0.510 | 0.940 | 1.150 | 2.098 | 0.289 | 0.618 |
| test | ensemble | 0.533 | 0.926 | 1.112 | 2.065 | 0.290 | 0.633 |
| demo | ensemble | 0.519 | 0.944 | 1.114 | 2.048 | 0.304 | 0.628 |
| test | single_seed | 0.526 | 0.923 | 1.130 | 2.083 | 0.284 | 0.629 |
| demo | single_seed | 0.522 | 0.944 | 1.124 | 2.065 | 0.306 | 0.620 |

Demo matches 13 and 19 number left/right zones on the near half from the camera's view while most training matches mirror them, so their near-half zone codes are mirrored into the training convention before prediction and scoring (`tools/fix_demo_zones.py`). Full population counts and metrics are in `outputs/results.csv`; the split and demo URLs are in `data/splits.json`. On the demo matches the ensemble has the lowest landing-zone NLL (2.048, vs 2.098–2.205 for the others) and ties `single_seed` for the best shot top-3 accuracy (0.944, vs 0.940 for the no-player ablation). The demo frames were checked for strictly increasing order within rallies, and annotation-to-video alignment was verified for demo match 13 (offset 0 s, `config/matches.yaml`); video reuse rights require separate verification. The audit is in `outputs/audit/shuttleset_data_audit.md`.

## CPU inference

Use Python 3.11+ and install `pip install -r requirements.txt`. The model weights are under `outputs/checkpoints/`. Each completed past stroke must have an English `shot_type` or Chinese `type`, `player_name`, `ball_round`, `self_score`, `opp_score`, `landing_area`, `player_location_area`, and `opponent_location_area`. The scores are the striker's and their opponent's at that stroke. Unknown area may be `0` or `None`. Use real player names as in the source; an unseen or rare player maps to `<other>`. No current or future target fields belong in the context.

```python
from src.inference import predict_next
rally = [{"shot_type": "serve", "player_name": "Kento MOMOTA", "ball_round": 1,
          "self_score": 0, "opp_score": 0, "landing_area": 3,
          "player_location_area": 8, "opponent_location_area": 8}]
result = predict_next(rally, "Viktor AXELSEN")
print(result["shot_type_probs"], result["landing_zone_probs"], result["rally_end_prob"])
```

`predict_next` averages ensemble checkpoint probabilities on CPU. Zone IDs refer to the dataset's raw area codes, not a pixel-space court map. Stored demo predictions are in `outputs/demo_predictions/`; they cover observed next-stroke transitions, not an unobserved stroke after the rally. The prediction for each transition uses only preceding strokes and the identity of the next player. `outputs/best_calls.csv` ranks actual shot probabilities without claiming all moments are smashes. Demo-only raw screen coordinates are in `outputs/demo_predictions/demo_pixel_coordinates.csv`; source homographies are in `data/demo_homographies.csv`. The demo overlay (`overlay/`) uses them; the homography and synchronization were checked against the broadcast video for match 13.

Figures in `outputs/figures/` cover test calibration, test model comparisons, a player style map and a selected demo counterfactual. `outputs/player_style_stats.csv` and `outputs/cluster_style_stats.csv` report training-only style statistics. Counterfactual distributions are in `outputs/counterfactuals.json`, with the largest selected probability shift in `outputs/counterfactual_highlight.json`; a swap can be outside the range of plausible real-match contexts.

## Reproduction and limitations

The ShuttleSet source (CoachAI-Projects revision `45517f7d4cb936b03f3eabf939cc7959d39226fe`) is included at `data/raw/shuttle-source/`. For a new CUDA run, choose a fresh output directory, for example `python -m src.campaign --source data/raw/shuttle-source --output outputs/reproduction-run`; add `--quick --device cpu` for a short CPU check. The command refuses to overwrite existing campaign results. `--max-hours` limits training wall time; checkpoints, progress logs and curves are saved in the selected output directory. `--record` optionally logs results to the original training platform and is not needed to reproduce anything. The UMAP map uses one seed's learned player embeddings and its cluster statistics use training matches. A player swap changes only the query identity while retaining observed history; it is a model counterfactual, not evidence of causal player behavior.

Folders: `src/` contains loading, model, training, evaluation, inference and analysis; `data/` contains the mapping and split; `config/` contains defaults; `outputs/` contains checkpoints, audit, metrics, figures and demo predictions. The raw ShuttleSet source used for training is included under `data/raw/shuttle-source/`. The source repository's MIT license is copied to `data/upstream_LICENSE.txt`; broadcast-video rights require separate verification.

## Demo video overlay

The model's next-shot predictions are drawn over broadcast footage of held-out demo match 13 (Momota vs Axelsen, Malaysia Masters 2020). The match was never used for training or model selection. Final clips, at 0.75x speed and 1080p:

- [`outputs/videos/match13_695_final.mp4`](outputs/videos/match13_695_final.mp4)
- [`outputs/videos/match13_3238_final.mp4`](outputs/videos/match13_3238_final.mp4)
- [`outputs/videos/match13_1191_final.mp4`](outputs/videos/match13_1191_final.mp4)

**Card:** a card under the score bug shows the next player's top three predicted shot types. Each prediction uses only the strokes before it. When the shot happens, a green check marks a correct top call and a grey cross marks a miss. If the actual shot is outside the top three, it appears in a fourth row. The header keeps a running tally of correct calls.

**Floor glow:** a soft glow shows the predicted landing depth (front, mid or back) and leans toward the more likely side of the court. Its position comes from the model's landing-zone probabilities times P(zone | top shot type), which is computed from the training matches (`data/zone_given_shot.csv`). Players are cut out of the glow using cached YOLOv8n-seg person masks.

Each element was added only after it beat a majority baseline on match 13 (678 predictions):

| Call | Model | Always guessing the most common answer |
| --- | ---: | ---: |
| Depth (front / mid / back) | 56.2% | 38.3% |
| Court side, all calls | 65.5% | 54.3% |
| Court side, model leans at least 60% (56% of calls) | 77.9% | 53.9% |

Direction relative to the hitter (straight / middle / cross) was tried and dropped: at 25% it was worse than always guessing straight.

**Pipeline:**
- `tools/align.py`: syncs the annotations to the video.
- `overlay/court.py`: court geometry, zones and camera-cut detection.
- `overlay/people.py`: player segmentation.
- `overlay/render.py`: draws the overlay.

Render a clip with `python -m overlay.render --match 13 --start 695 --duration 10 --out outputs/videos/clip.mp4`. This needs the broadcast video at `videos/match13.mp4`, which is not in the repo (`videos/` is gitignored). Download it yourself from the BWF TV link in `data/splits.json`, for example `yt-dlp -f "bv*[height<=1080]+ba/b" --merge-output-format mp4 -o videos/match13.mp4 https://www.youtube.com/watch?v=boQC4J4E1ZQ`. Broadcast footage belongs to BWF and is shown for demonstration only.

## Dataset and citation

This project uses **ShuttleSet** (KDD 2023), a human-annotated, stroke-level badminton singles dataset from the CoachAI Projects repository by the Advanced Database System Laboratory, National Yang Ming Chiao Tung University:

- Repository: https://github.com/wywyWang/CoachAI-Projects (dataset folder: [`ShuttleSet`](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet), revision `45517f7d4cb936b03f3eabf939cc7959d39226fe`)
- Paper: Wei-Yao Wang, Yung-Chang Huang, Tsi-Ui Ik, Wen-Chih Peng, "ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis", KDD 2023, https://arxiv.org/abs/2306.04948

The dataset is MIT-licensed; the license is copied to `data/upstream_LICENSE.txt`. If you use this work, please cite ShuttleSet:

```bibtex
@inproceedings{ShuttleSet,
  author       = {Wei{-}Yao Wang and
                  Yung{-}Chang Huang and
                  Tsi{-}Ui Ik and
                  Wen{-}Chih Peng},
  title        = {ShuttleSet: {A} Human-Annotated Stroke-Level Singles Dataset for Badminton
                  Tactical Analysis},
  booktitle    = {{KDD}},
  pages        = {5126--5136},
  publisher    = {{ACM}},
  year         = {2023}
}
```
