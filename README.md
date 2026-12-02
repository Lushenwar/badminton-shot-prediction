# Badminton next-shot prediction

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

Demo matches 13 and 19 number left/right zones on the near half from the camera's view while most training matches mirror them, so their near-half zone codes are mirrored into the training convention before prediction and scoring (`tools/fix_demo_zones.py`). Full population counts and metrics are in `outputs/results.csv`; the split and demo URLs are in `data/splits.json`. On the demo matches the ensemble's landing-zone NLL is higher than each baseline's. Its shot top-3 accuracy is lower than the no-player ablation's. The demo frames were checked for strictly increasing order within rallies, but playback, synchronization and video reuse rights require separate verification. The audit is in `outputs/audit/shuttleset_data_audit.md`.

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

`predict_next` averages ensemble checkpoint probabilities on CPU. Zone IDs refer to the dataset's raw area codes, not a pixel-space court map. Stored demo predictions are in `outputs/demo_predictions/`; they cover observed next-stroke transitions, not an unobserved stroke after the rally. The prediction for each transition uses only preceding strokes and the identity of the next player. `outputs/best_calls.csv` ranks actual shot probabilities without claiming all moments are smashes. Demo-only raw screen coordinates are in `outputs/demo_predictions/demo_pixel_coordinates.csv`; source homographies are in `data/demo_homographies.csv`. These are supplied for a future overlay, but their inverse geometry and video synchronization have not been validated.

Figures in `outputs/figures/` cover test calibration, test model comparisons, a player style map and a selected demo counterfactual. `outputs/player_style_stats.csv` and `outputs/cluster_style_stats.csv` report training-only style statistics. Counterfactual distributions are in `outputs/counterfactuals.json`, with the largest selected probability shift in `outputs/counterfactual_highlight.json`; a swap can be outside the range of plausible real-match contexts.

## Reproduction and limitations

Clone `https://github.com/wywyWang/CoachAI-Projects` beside this repository and check out revision `45517f7d4cb936b03f3eabf939cc7959d39226fe`. For a new CUDA run, choose a fresh output directory, for example `python -m src.campaign --source ../shuttle-source --output outputs/reproduction-run --no-record`. The command refuses to overwrite existing campaign results. `--max-hours` limits training wall time; checkpoints, progress logs and curves are saved in the selected output directory. Omit `--no-record` when recording evidence in Qualia. The UMAP map uses one seed's learned player embeddings and its cluster statistics use training matches. A player swap changes only the query identity while retaining observed history; it is a model counterfactual, not evidence of causal player behavior.

Folders: `src/` contains loading, model, training, evaluation, inference and analysis; `data/` contains the mapping and split; `config/` contains defaults; `outputs/` contains checkpoints, audit, metrics, figures and demo predictions. Only demo-match pixel coordinates and homography metadata are retained from the raw spatial data. The source repository's MIT license is copied to `data/upstream_LICENSE.txt`; broadcast-video rights require separate verification.
