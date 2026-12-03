# Evaluation details

## Splits and metrics

Matches, not strokes, were split into train, validation, test and demo groups. Shared match folders were deduplicated before splitting, and the split is in `data/splits.json`. Model selection uses validation shot NLL; test and demo were never used to select configurations.

A stroke is evaluated only when a preceding recorded stroke exists. Landing metrics exclude missing area labels, and end AUC excludes terminal rows with an unknown point winner. Population counts are in `outputs/results.csv`.

## Baselines and comparisons

- **Frequency baselines:** both use smoothed previous-shot frequencies. The `per_player` baseline also conditions on the next player's training vocabulary ID.
- **No-player ablation:** removes both the past-player and next-player embeddings.
- **`single_seed`:** uses the same architecture, optimization settings and seed as the ablation, so it is the more controlled comparison for the effect of player identity.
- **`ensemble`:** averages three seeds.

On the demo matches, the ensemble has the lowest landing-zone NLL: 2.048, against 2.098–2.205 for the others. It ties `single_seed` for the best shot top-3 accuracy at 0.944, against 0.940 for the no-player ablation.

## Demo-match zone numbering

Demo matches 13 and 19 number the left/right zones on the near half from the camera's view, while most training matches mirror them. Their near-half zone codes are mirrored into the training convention before prediction and scoring (`tools/fix_demo_zones.py`).

## Demo predictions and video alignment

Stored demo predictions in `outputs/demo_predictions/` cover only observed next-stroke transitions, never a stroke after the rally ended. Each prediction uses only the preceding strokes and the identity of the next player. `outputs/best_calls.csv` ranks the probability the model gave to the shot that actually happened.

Raw screen coordinates for the demo matches are in `outputs/demo_predictions/demo_pixel_coordinates.csv`, and the source homographies are in `data/demo_homographies.csv`. The demo frames were checked for strictly increasing order within rallies. Annotation-to-video alignment and the homography were verified against the broadcast video for match 13, with an offset of 0 s (`config/matches.yaml`). Video reuse rights require separate verification.

## Analysis outputs

Figures in `outputs/figures/` cover test calibration, test model comparisons, a player style map and a selected demo counterfactual. `outputs/player_style_stats.csv` and `outputs/cluster_style_stats.csv` hold style statistics computed from the training matches only.

The UMAP map uses one seed's learned player embeddings. Counterfactual distributions are in `outputs/counterfactuals.json`, and the largest selected probability shift is in `outputs/counterfactual_highlight.json`. A player swap changes only the query identity and keeps the observed history. It is a model counterfactual, not evidence of causal player behavior, and a swapped context can fall outside what is plausible in a real match.
