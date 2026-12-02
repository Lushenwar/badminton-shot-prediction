"""Check CPU/GPU prediction parity on held-out contexts, without training."""
import asyncio
from pathlib import Path
import sys
import numpy as np
import torch
import qualia
sys.path.insert(0, 'badminton-shot-prediction')
from src.data import prepare, examples
from src.campaign import ensemble_probabilities
from src.inference import Predictor

torch.set_num_threads(4)
root = Path('badminton-shot-prediction')
data, _, _ = prepare(Path('shuttle-source'))
contexts = []
for partition in ['test','demo']:
    population = examples(data, partition)
    contexts.extend(population[i] for i in np.linspace(0, len(population)-1, 50, dtype=int))
paths = [root/'outputs/checkpoints'/f'ensemble_seed{seed}.pt' for seed in [17,29,43]]
gpu = ensemble_probabilities(paths, contexts, 'cuda')
predictor = Predictor(paths)
cpu = [predictor.predict(item['context'], item['target']['player_name']) for item in contexts]
differences = {'shot_max_abs': float(np.max(np.abs(gpu[0] - np.array([list(x['shot_type_probs'].values()) for x in cpu])))),
               'zone_max_abs': float(np.max(np.abs(gpu[1] - np.array([list(x['landing_zone_probs'].values()) for x in cpu])))),
               'end_max_abs': float(np.max(np.abs(gpu[2] - np.array([x['rally_end_prob'] for x in cpu])))), 'contexts':len(contexts)}
async def main():
    receipt = await qualia.table('badminton-device-parity', title='CPU and GPU inference parity').write([differences])
    print(differences, receipt)
asyncio.run(main())
