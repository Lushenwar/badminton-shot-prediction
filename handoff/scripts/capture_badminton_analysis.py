"""Recover structured evidence from the saved post-training analysis artifacts."""
import asyncio
import json
from pathlib import Path
import pandas as pd
import qualia

async def main():
    root = Path('badminton-shot-prediction/outputs')
    swaps = json.loads((root/'counterfactuals.json').read_text())
    rows = []
    for item in swaps:
        for shot, probability in item['shot_type_probs'].items():
            rows.append({'match_id':item['match_id'], 'set_num':int(item['set_num']), 'rally':int(item['rally']), 'ball_round':int(item['ball_round']), 'actual_player':item['actual_player'], 'player':item['player'], 'shot_type':shot, 'probability':float(probability)})
    table = qualia.table('badminton-demo-player-swaps', title='Selected demo player-swap probabilities')
    receipt = await table.write(rows)
    await table.flush()
    print('Player swaps:', receipt)
    clusters = pd.read_csv(root/'cluster_style_stats.csv').to_dict('records')
    stats = qualia.table('badminton-style-clusters', title='Training-match player cluster statistics')
    receipt = await stats.write(clusters)
    await stats.flush()
    print('Cluster statistics:', receipt)

asyncio.run(main())
