"""Generate held-out calibration, comparisons, counterfactuals, and style map."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from .data import LABELS
from .evaluate import model_probabilities
from .inference import Predictor


def create_figures(data, groups, checkpoints, results, output, device, quick=False):
    figs = output / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    probs = [model_probabilities(load_cpu_or_gpu(path, device), groups['test'], device) for path in checkpoints]
    shot = np.mean([x[0] for x in probs], axis=0)
    actual = np.array([x['target']['shot_id'] for x in groups['test']])
    confidence, correct = shot.max(axis=1), shot.argmax(axis=1) == actual
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    points = []
    for i in range(10):
        mask = (confidence >= i/10) & (confidence < (i+1)/10 if i < 9 else confidence <= 1)
        if mask.any(): points.append((confidence[mask].mean(), correct[mask].mean()))
    ax.plot([0,1], [0,1], '--', color='gray', label='Perfect calibration')
    if points: ax.plot(*np.array(points).T, marker='o', color='#1f77b4', label='Test predictions')
    ax.set(xlabel='Mean predicted probability', ylabel='Observed accuracy', title='Shot-type calibration', xlim=(0,1), ylim=(0,1))
    ax.legend(loc='upper left'); fig.savefig(figs/'calibration.png', dpi=160); plt.close(fig)
    frame = pd.DataFrame(results).query("partition == 'test'")
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ensemble_label = 'Three-seed ensemble' if len(checkpoints) == 3 else f'{len(checkpoints)}-seed ensemble'
    display_names = frame.model.map({'global':'Previous-shot frequency', 'per_player':'Per-player frequency', 'ablation':'No-player transformer', 'ensemble':ensemble_label, 'single_seed':'Player transformer, seed 17'})
    ax.barh(display_names, frame.top1, color='#1f77b4')
    ax.set(xlabel='Top-1 accuracy', ylabel='Method', title='Next-shot accuracy on held-out test matches', xlim=(0,1))
    ax.invert_yaxis()
    fig.savefig(figs/'model_comparison.png', dpi=160); plt.close(fig)
    style_map(data, checkpoints[0], figs, output, quick)
    counterfactuals(groups['demo'], checkpoints, figs, output)


def load_cpu_or_gpu(path, device):
    import torch
    from .model import ShotTransformer
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ShotTransformer(**ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['state_dict']); model.eval()
    return model


def style_map(data, checkpoint, figs, output, quick):
    import torch
    import umap
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    players = ckpt['players'][1:]
    vectors = ckpt['state_dict']['player.weight'].numpy()[1:]
    if len(players) < 5:
        raise ValueError('Too few player embeddings for style map')
    coords = umap.UMAP(n_neighbors=min(10, len(players)-1), n_components=2, random_state=42).fit_transform(vectors)
    clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(vectors)
    train = data[data.partition == 'train'].copy()
    lengths = train.groupby(['match_id','set_num','rally']).size().rename('rally_length')
    train = train.join(lengths, on=['match_id','set_num','rally'])
    player_stats = train[train.player_name.isin(players)].groupby('player_name').agg(strokes=('shot_type','size'), smash_fraction=('shot_type',lambda x: (x=='smash').mean()), net_fraction=('shot_type',lambda x: (x=='net shot').mean()))
    player_rallies = train[['player_name','match_id','set_num','rally','rally_length']].drop_duplicates().groupby('player_name').rally_length.agg(['mean','count']).rename(columns={'mean':'mean_rally_length','count':'rally_count'})
    player_stats = player_stats.join(player_rallies)
    defenses = []
    for _, rally in train.groupby(['match_id','set_num','rally'], sort=False):
        records = rally.to_dict('records')
        if not records or pd.isna(records[-1]['getpoint_player']): continue
        winner = records[-1]['getpoint_player']
        for prev, current in zip(records, records[1:]):
            if prev['shot_type'] == 'smash' and current['shot_type'] == 'defensive return':
                defenses.append((current['player_name'], int(current['player'] == winner)))
    if defenses:
        defense_stats = pd.DataFrame(defenses, columns=['player_name','won']).groupby('player_name').won.agg(['mean','count']).rename(columns={'mean':'win_fraction_after_defending_smash','count':'defense_opportunities'})
        player_stats = player_stats.join(defense_stats)
    frame = pd.DataFrame({'player':players,'x':coords[:,0],'y':coords[:,1],'cluster':clusters}).join(player_stats, on='player')
    frame.to_csv(output/'player_style_stats.csv', index=False)
    cluster_rows = []
    for cluster, group in frame.groupby('cluster'):
        defense_count = group['defense_opportunities'].fillna(0).sum() if 'defense_opportunities' in group else 0
        defense_wins = (group['win_fraction_after_defending_smash'].fillna(0) * group['defense_opportunities'].fillna(0)).sum() if defense_count else 0
        cluster_rows.append({'cluster': int(cluster)+1, 'players': len(group), 'strokes': int(group.strokes.sum()), 'smash_fraction': np.average(group.smash_fraction, weights=group.strokes), 'net_fraction': np.average(group.net_fraction, weights=group.strokes), 'mean_rally_length': np.average(group.mean_rally_length, weights=group.rally_count), 'defense_opportunities': int(defense_count), 'win_fraction_after_defending_smash': defense_wins / defense_count if defense_count else np.nan})
    pd.DataFrame(cluster_rows).to_csv(output/'cluster_style_stats.csv', index=False)
    fig = plt.figure(figsize=(15, 8), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.5])
    ax = fig.add_subplot(grid[0]); labels = fig.add_subplot(grid[1]); labels.axis('off')
    colors = ['#1f77b4','#ff7f0e','#2ca02c']
    half = (len(frame) + 1) // 2
    for i, row in frame.reset_index(drop=True).iterrows():
        ax.scatter(row.x, row.y, color=colors[int(row.cluster)], s=30)
        ax.annotate(str(i+1), (row.x,row.y), xytext=(3,3), textcoords='offset points', fontsize=8)
        labels.text((i//half)*0.5, 1-(i%half+0.5)/half, f"{i+1:2d}. {row.player} (C{int(row.cluster)+1})", fontsize=9, color='black', transform=labels.transAxes)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title='Player embeddings: first ensemble seed')
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', linestyle='', color=color, label=f'C{i+1}') for i, color in enumerate(colors)]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3)
    fig.savefig(figs/'player_style_map.png', dpi=160); plt.close(fig)


def counterfactuals(rows, checkpoints, figs, output):
    predictor = Predictor(checkpoints)
    top = [x for x in predictor.players if x != '<other>'][:3]
    selected = [rows[i] for i in np.linspace(0, len(rows)-1, min(5,len(rows)), dtype=int)]
    all_rows = []
    for sample in selected:
        actual = sample['target']['player_name']
        alternatives = [x for x in top if x != actual][:2]
        for name in [actual] + alternatives:
            result = predictor.predict(sample['context'], name)
            all_rows.append({'match_id':sample['target']['match_id'], 'set_num':sample['target']['set_num'], 'rally':sample['target']['rally'], 'ball_round':sample['target']['ball_round'], 'time':sample['target']['time'], 'frame_num':sample['target']['frame_num'], 'player':name, 'actual_player':actual, **result})
    (output/'counterfactuals.json').write_text(json.dumps(all_rows, indent=2))
    grouped = [all_rows[i:i+3] for i in range(0, len(all_rows), 3)]
    ranked = []
    for group in grouped:
        for alternative in group[1:]:
            for label in LABELS:
                actual_p = group[0]['shot_type_probs'][label]
                alternate_p = alternative['shot_type_probs'][label]
                ranked.append((abs(actual_p-alternate_p), label, group[0], alternative))
    gap, label, actual_row, alternative = max(ranked, key=lambda item: item[0])
    (output/'counterfactual_highlight.json').write_text(json.dumps({'absolute_gap':gap, 'shot_type':label, 'actual_player':actual_row, 'alternative_player':alternative}, indent=2))
    first = [actual_row, alternative]
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    x = np.arange(len(LABELS)); width = .8/max(1,len(first))
    for i,row in enumerate(first):
        ax.bar(x + (i-(len(first)-1)/2)*width, list(row['shot_type_probs'].values()), width=width, label=row['player'])
    ax.set_xticks(x, LABELS, rotation=35, ha='right'); ax.set(ylabel='Predicted probability', xlabel='Next-shot type', title='Player swap at one held-out rally moment', ylim=(0,1))
    ax.legend(loc='upper right', fontsize=8); fig.savefig(figs/'counterfactual.png', dpi=160); plt.close(fig)
