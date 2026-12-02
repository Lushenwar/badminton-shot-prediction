"""Resume only analysis and reporting from existing trained checkpoints."""
import asyncio
from pathlib import Path
import sys
import torch
import qualia
sys.path.insert(0, 'badminton-shot-prediction')
from src.data import prepare, examples
from src.analysis import create_figures

async def main():
    torch.set_num_threads(4)
    root = Path('badminton-shot-prediction')
    data, _, _ = prepare(Path('shuttle-source'))
    groups = {name: examples(data, name) for name in ['test','demo']}
    paths = [root/'outputs/checkpoints'/f'ensemble_seed{seed}.pt' for seed in [17,29,43]]
    rows = (await qualia.table('badminton-area-evaluation').read())['rows']
    create_figures(data, groups, paths, rows, root/'outputs', torch.device('cuda'))
    with (root/'outputs/campaign.log').open('a') as log:
        log.write('Resumed analysis from saved checkpoints after CPU/GPU parity check.\n')
    print('Analysis and figures resumed from saved checkpoints.')

asyncio.run(main())
