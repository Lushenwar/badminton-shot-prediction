"""CPU inference for the saved player-conditioned ensemble."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
from .data import ROOT, LABELS, token_array
from .model import ShotTransformer


class Predictor:
    def __init__(self, checkpoint_paths):
        self.models = []
        self.players = None
        self.mapping = dict(pd.read_csv(ROOT / 'data/shot_type_mapping.csv').itertuples(index=False, name=None))
        for path in checkpoint_paths:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if self.players is not None and self.players != checkpoint['players']:
                raise ValueError('Ensemble checkpoints use different player vocabularies')
            self.players = checkpoint['players']
            model = ShotTransformer(**checkpoint['model_config'])
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            self.models.append(model)
        if not self.models:
            raise ValueError('No checkpoints supplied')
        self.player_ids = {name: idx for idx, name in enumerate(self.players)}

    def predict(self, rally_strokes, next_player):
        if not rally_strokes:
            raise ValueError('At least one completed stroke is required')
        rows = []
        limit = min(model.config['max_context'] for model in self.models)
        for index, stroke in enumerate(rally_strokes[-limit:]):
            label = stroke.get('shot_type', stroke.get('type'))
            label = self.mapping.get(label, label)
            if label not in LABELS:
                raise ValueError(f'Unrecognized shot type: {label}')
            row = {'shot_id': LABELS.index(label), 'player_id': self.player_ids.get(stroke.get('player_name', stroke.get('player')), 0),
                   'ball_round': int(stroke.get('ball_round', index+1)), 'self_score': float(stroke['self_score']), 'opp_score': float(stroke['opp_score'])}
            for field in ['landing_area', 'player_location_area', 'opponent_location_area']:
                value = stroke.get(field, 0)
                row[field] = int(value) if value is not None and not pd.isna(value) else 0
                if not 0 <= row[field] <= 16:
                    raise ValueError(f'Invalid {field}: {value}')
            rows.append(row)
        tokens = torch.from_numpy(token_array(rows)).unsqueeze(0)
        lengths = torch.tensor([len(rows)])
        player = torch.tensor([self.player_ids.get(next_player, 0)])
        with torch.no_grad():
            results = [model(tokens, lengths, player) for model in self.models]
            shot = np.mean([x[0].softmax(-1).numpy()[0] for x in results], axis=0)
            zone = np.mean([x[1].softmax(-1).numpy()[0] for x in results], axis=0)
            end = np.mean([x[2].sigmoid().item() for x in results])
        return {'shot_type_probs': {label: float(prob) for label, prob in zip(LABELS, shot)},
                'landing_zone_probs': {str(i+1): float(prob) for i, prob in enumerate(zone)}, 'rally_end_prob': float(end)}


def predict_next(rally_strokes: list[dict], next_player: str):
    paths = sorted(p for p in (ROOT / 'outputs/checkpoints').glob('ensemble_seed*.pt') if re.fullmatch(r'ensemble_seed\d+\.pt', p.name))
    return Predictor(paths).predict(rally_strokes, next_player)
