# Badminton next-shot prediction

[![Next-shot predictions on held-out match footage](assets/demo/match13_1191.gif)](outputs/videos/match13_1191_final.mp4)

*Live predictions on a held-out match. Click for the full 1080p clip.*

A small transformer (`src/model.py`) trained on the ShuttleSet dataset of professional badminton rallies. Given the strokes so far in a rally, it predicts the next player's shot type, where the shuttle will land (16 court zones), and whether that shot ends the rally. Its inputs are past shot types, court-area codes, player identity, score and rally order. Three seeds are ensembled. The predictions are drawn over broadcast footage of a match the model never saw during training or model selection.

## Headline

On held-out test matches, the three-seed ensemble improves:
- **Top-1 shot-type accuracy** from 48.3% (frequency baseline) to 53.3%.
- **Landing-zone accuracy** from 19.5% to 29.0%.

These gains are real but modest. Next-shot prediction is a noisy task: players disguise their shots on purpose, and even the best model's top guess is wrong almost half the time.

## How the overlay works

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

## Evaluation

Matches, not individual strokes, were split into train, validation, test and demo sets, and configurations were selected on validation shot NLL only. `global` and `per_player` are smoothed frequency baselines, `ablation` is the model without player embeddings, `single_seed` is one seed of the selected model, and `ensemble` averages three seeds.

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

All metrics are in `outputs/results.csv`. The data audit is in `outputs/audit/shuttleset_data_audit.md`. Methodology, caveats and the demo-match zone fix are described in [`docs/evaluation.md`](docs/evaluation.md).

## Usage

Python 3.11+.

**Predict the next shot on CPU.** Install with `pip install -r requirements.txt`; the weights are in `outputs/checkpoints/`.

```python
from src.inference import predict_next
rally = [{"shot_type": "serve", "player_name": "Kento MOMOTA", "ball_round": 1,
          "self_score": 0, "opp_score": 0, "landing_area": 3,
          "player_location_area": 8, "opponent_location_area": 8}]
result = predict_next(rally, "Viktor AXELSEN")
print(result["shot_type_probs"], result["landing_zone_probs"], result["rally_end_prob"])
```

Each past stroke needs `shot_type` (English) or `type` (Chinese), `player_name`, `ball_round`, `self_score`, `opp_score`, `landing_area`, `player_location_area` and `opponent_location_area`. Scores are the striker's and their opponent's at that stroke. An unknown area may be `0` or `None`. Use player names as they appear in the source; an unseen or rare player maps to `<other>`. Zone IDs are the dataset's raw area codes.

**Render the overlay.** The overlay also needs `pip install opencv-python pillow ultralytics` and `ffmpeg` on the PATH. The broadcast video goes in `videos/match13.mp4`; it isn't in the repo because `videos/` is gitignored. Download it from the BWF TV link in `data/splits.json`, for example:

```
yt-dlp -f "bv*[height<=1080]+ba/b" --merge-output-format mp4 -o videos/match13.mp4 https://www.youtube.com/watch?v=boQC4J4E1ZQ
python -m overlay.render --match 13 --start 695 --duration 10 --out outputs/videos/clip.mp4
```

Broadcast footage belongs to BWF and is shown for demonstration only.

**Retrain.** The ShuttleSet source is included at `data/raw/shuttle-source/`. Run `python -m src.campaign --source data/raw/shuttle-source --output outputs/reproduction-run` on CUDA, or add `--quick --device cpu` for a short check. It refuses to overwrite existing results. `--max-hours` limits training time.

**Repo layout:**
- `src/`: data loading, model, training, evaluation, inference and analysis.
- `data/`: shot-type mapping, split, and the raw ShuttleSet source.
- `config/`: model defaults and the video alignment.
- `outputs/`: checkpoints, metrics, figures, demo predictions and the final clips.
- `overlay/` and `tools/`: the video overlay.
- `handoff/`: the archive from the training platform.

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
