"""Evaluation on held-out next-shot transitions."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from .train import loader, to_device


def model_probabilities(model, examples, device, batch_size=128):
    model.eval()
    shot, zone, end = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader(examples, batch_size), desc='Evaluation', leave=False):
            batch = to_device(batch, device)
            a, b, c = model(batch['tokens'], batch['lengths'], batch['next_player'])
            shot.append(a.softmax(-1).cpu().numpy())
            zone.append(b.softmax(-1).cpu().numpy())
            end.append(c.sigmoid().cpu().numpy())
    return np.concatenate(shot), np.concatenate(zone), np.concatenate(end)


def metrics(examples, probabilities):
    shot, zone, end = probabilities
    target = [item['target'] for item in examples]
    shot_y = np.array([x['shot_id'] for x in target])
    zone_y = np.array([x['landing_area'] - 1 for x in target])
    end_y = np.array([x['end_target'] for x in target])
    valid_zone = zone_y >= 0
    valid_end = end_y >= 0
    clip = 1e-12
    return {'n': len(target), 'top1': float(np.mean(shot.argmax(1) == shot_y)),
            'top3': float(np.mean((np.argsort(shot, axis=1)[:, -3:] == shot_y[:,None]).any(1))),
            'shot_nll': float(-np.log(np.clip(shot[np.arange(len(shot_y)), shot_y], clip, 1)).mean()),
            'zone_nll': float(-np.log(np.clip(zone[valid_zone, zone_y[valid_zone]], clip, 1)).mean()),
            'zone_accuracy': float(np.mean(zone[valid_zone].argmax(1) == zone_y[valid_zone])),
            'end_auc': float(roc_auc_score(end_y[valid_end], end[valid_end])) if len(np.unique(end_y[valid_end])) == 2 else float('nan'),
            'zone_n': int(valid_zone.sum()), 'end_n': int(valid_end.sum())}
