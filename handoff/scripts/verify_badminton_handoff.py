"""Consumer-side checks for the saved badminton ensemble and demo predictions."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--source', type=Path, required=True)
args = parser.parse_args()
repo = args.repo.resolve()
sys.path.insert(0, str(repo))
from src.data import prepare, examples
from src.inference import Predictor

torch.set_num_threads(4)
checkpoints = sorted((repo / 'outputs/checkpoints').glob('ensemble_seed*.pt'))
if len(checkpoints) != 3:
    raise AssertionError(f'Expected 3 ensemble weights; found {len(checkpoints)}')
predictor = Predictor(checkpoints)
data, split, _ = prepare(args.source.resolve(), split_path=repo/'data/splits.json')
sets = [set(split[x]) for x in ['train','validation','test','demo']]
assert sum(map(len, sets)) == len(set.union(*sets))
assert data.loc[data.partition.ne('demo'), 'landing_x'].isna().all()
rows = examples(data, 'demo')
index = {(x['target']['match_id'], int(x['target']['set_num']), int(x['target']['rally']), int(x['target']['ball_round'])): x for x in rows}
all_records = []
for match in split['demo']:
    path = repo / 'outputs/demo_predictions' / (match.replace(':','_')+'.json')
    records = json.loads(path.read_text())
    assert records and all(r['match_id'] == match for r in records)
    all_records.extend(records)
assert len(all_records) == len(rows)
for idx in np.linspace(0, len(all_records)-1, min(9,len(all_records)), dtype=int):
    item = all_records[idx]
    key = (item['match_id'], int(item['set']), int(item['rally']), int(item['ball_round']))
    example = index[key]
    assert item['true_shot_type'] == example['target']['shot_type']
    observed = predictor.predict(example['context'], example['target']['player_name'])
    for field in ['shot_type_probs','landing_zone_probs']:
        assert np.isclose(sum(item[field].values()), 1.0, atol=1e-5)
        assert np.allclose(list(item[field].values()), list(observed[field].values()), atol=1e-3, rtol=0)
    assert np.isclose(item['rally_end_prob'], observed['rally_end_prob'], atol=1e-3, rtol=0)
print('Verified 3 CPU ensemble checkpoints, disjoint splits, demo coverage and 9 prediction replays.')
print('Total checkpoint bytes:', sum(p.stat().st_size for p in checkpoints))
