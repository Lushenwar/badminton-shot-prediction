"""Add a same-seed identity comparison and export demo-only pixel coordinates."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import pandas as pd
import torch
import qualia

parser = argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--device', default='cpu')
args = parser.parse_args()
repo = args.repo.resolve()
sys.path.insert(0, str(repo))
from src.data import prepare, examples
from src.campaign import load_model
from src.evaluate import metrics, model_probabilities
from src.handoff import write_readme

torch.set_num_threads(4)
data, split, _ = prepare(args.source.resolve(), split_path=repo/'data/splits.json')
checkpoint = repo/'outputs/checkpoints/ensemble_seed17.pt'
model = load_model(checkpoint, torch.device(args.device))
records = []
for partition in ['test', 'demo']:
    population = examples(data, partition)
    record = {'model':'single_seed', 'partition':partition, **metrics(population, model_probabilities(model, population, torch.device(args.device)))}
    records.append(record)
async def record_metrics():
    table = qualia.table('badminton-area-evaluation')
    receipt = await table.write(records, row_ids=[f"single_seed:{r['partition']}" for r in records])
    await table.flush()
    return receipt
print('Evidence:', asyncio.run(record_metrics()))
path = repo/'outputs/results.csv'
old = pd.read_csv(path)
if (old.model == 'single_seed').any():
    raise RuntimeError('Single-seed rows already exist; refusing duplicates')
all_results = pd.concat([old, pd.DataFrame(records)], ignore_index=True)
all_results.to_csv(path, index=False)
columns = ['match_id','set_num','rally','ball_round','time','frame_num','landing_x','landing_y','player_location_x','player_location_y','opponent_location_x','opponent_location_y']
data[data.partition.eq('demo')][columns].to_csv(repo/'outputs/demo_predictions/demo_pixel_coordinates.csv', index=False)
source_h = pd.read_csv(args.source.resolve()/'ShuttleSet/set/homography.csv')
demo_ids = [int(match.split(':')[1]) for match in split['demo']]
demo_h = source_h[source_h.id.isin(demo_ids)]
if len(demo_h) != len(demo_ids):
    raise RuntimeError('Missing demo homography metadata')
demo_h.to_csv(repo/'data/demo_homographies.csv', index=False)
write_readme(all_results.to_dict('records'), split, repo/'outputs')
print('Added single-seed test/demo evaluation and demo-only pixel coordinates.')
