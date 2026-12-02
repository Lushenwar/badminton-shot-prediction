"""Load ShuttleSet, preserve match boundaries, and build causal examples."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['serve', 'smash', 'drop', 'clear/lift', 'net shot', 'push/rush', 'drive', 'defensive return', 'other']
AREA_COLUMNS = ['landing_area', 'player_location_area', 'opponent_location_area']


def load_matches(source: Path):
    roots = {'ShuttleSet': source / 'ShuttleSet/set', 'ShuttleSet22': source / 'CoachAI-Challenge-IJCAI2023/ShuttleSet22/set'}
    metadata = {name: pd.read_csv(root / 'match.csv') for name, root in roots.items()}
    shared = set(metadata['ShuttleSet'].video) & set(metadata['ShuttleSet22'].video)
    mapping = dict(pd.read_csv(ROOT / 'data/shot_type_mapping.csv').itertuples(index=False, name=None))
    rows, matches = [], []
    for dataset, root in roots.items():
        for meta in metadata[dataset].itertuples(index=False):
            if dataset == 'ShuttleSet22' and meta.video in shared:
                continue
            match_id = f'{dataset}:{meta.id}'
            matches.append({'match_id': match_id, 'folder': meta.video, 'winner': meta.winner, 'loser': meta.loser,
                            'url': getattr(meta, 'url', None), 'shared': meta.video in shared})
            for set_num in range(1, int(meta.set) + 1):
                path = root / meta.video / f'set{set_num}.csv'
                frame = pd.read_csv(path)
                frame['match_id'], frame['set_num'] = match_id, set_num
                frame['player_name'] = frame.player.map({'A': meta.winner, 'B': meta.loser})
                frame['shot_type'] = frame.type.map(mapping)
                if frame.shot_type.isna().any():
                    raise ValueError(f'Unmapped shot type in {path}')
                rows.append(frame)
    data = pd.concat(rows, ignore_index=True)
    return data, pd.DataFrame(matches)


def assign_splits(data: pd.DataFrame, matches: pd.DataFrame, seed=42):
    keys = ['match_id', 'set_num', 'rally']
    ordered = data.sort_values(keys + ['ball_round'], kind='stable')
    bad_key = ordered.duplicated(keys + ['ball_round'], keep=False)
    diff = ordered.groupby(keys, sort=False).frame_num.diff()
    bad_matches = set(ordered.loc[(diff <= 0) | bad_key | ordered.frame_num.isna(), 'match_id'])
    candidates = matches[(matches.match_id.str.startswith('ShuttleSet:')) & matches.url.notna() & ~matches.match_id.isin(bad_matches)].copy()
    counts = data.groupby('match_id').size()
    candidates['rows'] = candidates.match_id.map(counts)
    famous = ['Viktor AXELSEN', 'Kento MOMOTA', 'An Se Young', 'CHOU Tien Chen', 'LEE Zii Jia']
    candidates['famous_count'] = candidates.apply(lambda r: sum(p in [r.winner, r.loser] for p in famous), axis=1)
    candidates = candidates.sort_values(['famous_count', 'rows', 'match_id'], ascending=[False, False, True])
    if len(candidates) < 3:
        raise ValueError(f'Only {len(candidates)} matches have URLs and clean frame ordering')
    demo = candidates.head(3).match_id.tolist()
    rest = sorted(set(matches.match_id) - set(demo))
    train, holdout = train_test_split(rest, test_size=0.2, random_state=seed)
    validation, test = train_test_split(holdout, test_size=0.5, random_state=seed)
    split = {'seed': seed, 'train': sorted(train), 'validation': sorted(validation), 'test': sorted(test), 'demo': sorted(demo),
             'demo_metadata': matches[matches.match_id.isin(demo)].replace({np.nan: None}).to_dict('records')}
    groups = [set(split[name]) for name in ['train', 'validation', 'test', 'demo']]
    assert sum(map(len, groups)) == len(set.union(*groups)) == len(matches)
    return split


def prepare(source: Path, split_path=ROOT / 'data/splits.json'):
    data, matches = load_matches(source)
    if split_path.exists():
        split = json.loads(split_path.read_text())
    else:
        split = assign_splits(data, matches)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(split, indent=2, ensure_ascii=False) + '\n')
    expected = set(matches.match_id)
    assigned = [x for name in ['train','validation','test','demo'] for x in split[name]]
    if len(assigned) != len(set(assigned)) or set(assigned) != expected:
        raise ValueError('Split assignments do not cover unique matches exactly once')
    keys = ['match_id', 'set_num', 'rally']
    data = data.sort_values(keys + ['ball_round'], kind='stable').reset_index(drop=True)
    duplicate = data.duplicated(keys + ['ball_round'], keep=False)
    bad_rallies = set(map(tuple, data.loc[duplicate, keys].to_numpy()))
    data = data[[tuple(x) not in bad_rallies for x in data[keys].to_numpy()]].copy()
    for c in AREA_COLUMNS:
        values = pd.to_numeric(data[c], errors='coerce')
        if not values.dropna().between(1, 16).all():
            raise ValueError(f'Unexpected {c} values: {sorted(values.dropna().unique())}')
        data[c] = values.fillna(0).astype(int)
    data['shot_id'] = data.shot_type.map({name: i for i, name in enumerate(LABELS)})
    data['partition'] = data.match_id.map({match: name for name in ['train','validation','test','demo'] for match in split[name]})
    pixel_columns = ['hit_x', 'hit_y', 'landing_x', 'landing_y', 'player_location_x', 'player_location_y', 'opponent_location_x', 'opponent_location_y']
    data.loc[~data.partition.eq('demo'), pixel_columns] = np.nan
    counts = data[data.partition.eq('train')].player_name.value_counts()
    players = ['<other>'] + sorted(counts[counts >= 300].index.tolist())
    player_ids = {name: idx for idx, name in enumerate(players)}
    data['player_id'] = data.player_name.map(player_ids).fillna(0).astype(int)
    data['self_score'] = np.where(data.player.eq('A'), data.roundscore_A, data.roundscore_B)
    data['opp_score'] = np.where(data.player.eq('A'), data.roundscore_B, data.roundscore_A)
    data['is_last'] = ~data.duplicated(keys, keep='last')
    data['end_target'] = np.where(data.is_last & data.getpoint_player.isna(), -1, data.is_last.astype(int))
    return data, split, players


def examples(data: pd.DataFrame, partition: str, max_context=40):
    subset = data[data.partition.eq(partition)]
    result = []
    for _, rally in subset.groupby(['match_id','set_num','rally'], sort=False):
        records = rally.to_dict('records')
        for idx in range(1, len(records)):
            target = records[idx]
            context = records[max(0, idx-max_context):idx]
            result.append({'context': context, 'target': target})
    return result


def token_array(context):
    rows = []
    for row in context:
        rows.append([int(row['shot_id'])+1, int(row['landing_area']), int(row['player_location_area']),
                     int(row['opponent_location_area']), int(row['player_id']), int(row['ball_round']),
                     float(row['self_score']), float(row['opp_score'])])
    return np.asarray(rows, dtype=np.float32)
