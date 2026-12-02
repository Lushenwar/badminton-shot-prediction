"""Mirror zone codes for camera_fixed demo matches, re-predict, and re-score the demo population.

Matches whose annotators numbered the near half camera-fixed (ShuttleSet 9-20; demo 13 and 19) use the
opposite left/right convention to most training matches. Mirroring every area field (inputs and target
labels) on the near half maps them into the training convention. No retraining.

    python tools/fix_demo_zones.py           # print before/after, nothing written
    python tools/fix_demo_zones.py --write   # also rewrite demo_predictions/*.json, best_calls.csv, results.csv demo rows
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import prepare, examples
from src.baselines import FrequencyBaseline
from src.evaluate import metrics
from src.campaign import ensemble_probabilities, write_predictions
from overlay.court import FLIP, NET, apply, pixel_to_meters

AREAS = ['landing_area', 'player_location_area', 'opponent_location_area']
XY = [('landing_x', 'landing_y'), ('player_location_x', 'player_location_y'), ('opponent_location_x', 'opponent_location_y')]
CKPT = ROOT / 'outputs/checkpoints'


def mirrored_matches():
    """Demo matches flagged camera_fixed in config/matches.yaml, plus 19 (same annotation batch, ids 9-20)."""
    cfg = yaml.safe_load((ROOT / 'config/matches.yaml').read_text()) or {}
    found = {k for k, v in cfg.items() if v.get('zone_convention') == 'camera_fixed'}
    return sorted(found | {'ShuttleSet:13', 'ShuttleSet:19'})


def mirror(data, matches):
    """Flip left/right codes only where the point is on the near half: that is the one place the two
    conventions differ. Half comes from the demo pixel coordinates via the court homography."""
    data = data.copy()
    for m in matches:
        rows = data.match_id.eq(m)
        H = pixel_to_meters(m)
        for col, (x, y) in zip(AREAS, XY):
            d = data.loc[rows, [col, x, y]].dropna()
            near = apply(H, d[[x, y]].values)[:, 1] >= NET
            data.loc[d.index[near], col] = d[col][near].map(lambda v: FLIP.get(int(v), int(v)))
    return data


def evaluate(data):
    groups = {p: examples(data, p) for p in ['train', 'demo']}
    cpu = torch.device('cpu')
    probs = {kind: FrequencyBaseline(per_player=kind == 'per_player').fit(groups['train']).probabilities(groups['demo'])
             for kind in ['global', 'per_player']}
    ens = sorted(CKPT.glob('ensemble_seed*.pt'))
    for name, paths in [('ablation', [CKPT / 'ablation_best.pt']), ('ensemble', ens), ('single_seed', [CKPT / 'ensemble_seed17.pt'])]:
        probs[name] = ensemble_probabilities(paths, groups['demo'], cpu)
    return groups['demo'], probs


def by_match(rows, probs, match):
    idx = [i for i, r in enumerate(rows) if r['target']['match_id'] == match]
    return metrics([rows[i] for i in idx], tuple(p[idx] for p in probs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(8)
    data, _, _ = prepare(ROOT / 'data/raw/shuttle-source')
    matches = mirrored_matches()
    before_rows, before = evaluate(data)
    after_rows, after = evaluate(mirror(data, matches))
    worse = False
    for m in sorted({r['target']['match_id'] for r in before_rows}):
        b, f = by_match(before_rows, before['ensemble'], m), by_match(after_rows, after['ensemble'], m)
        print(f"{m}: shot top-1 {b['top1']:.3f} -> {f['top1']:.3f} | zone top-1 {b['zone_accuracy']:.3f} -> {f['zone_accuracy']:.3f}")
        worse |= m in matches and (f['zone_accuracy'] < b['zone_accuracy'] or f['top1'] < b['top1'] - 0.01)
    if worse:
        print('Fix makes a mirrored match worse; nothing written.')
        return
    if a.write:
        write_predictions(after_rows, after['ensemble'], ROOT / 'outputs')
        res = pd.read_csv(ROOT / 'outputs/results.csv')
        for name, p in after.items():
            for k, v in metrics(after_rows, p).items():
                res.loc[(res.model == name) & (res.partition == 'demo'), k] = v
        res.to_csv(ROOT / 'outputs/results.csv', index=False)
        print('Rewrote demo predictions, best_calls.csv and demo rows of results.csv')


if __name__ == '__main__':
    main()
