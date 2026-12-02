"""Training primitives shared by the CPU smoke test and GPU campaign."""
from __future__ import annotations

import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import token_array
from .model import loss_terms


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate(batch):
    arrays = [token_array(item['context']) for item in batch]
    lengths = torch.tensor([len(x) for x in arrays], dtype=torch.long)
    tokens = torch.zeros(len(batch), int(lengths.max()), 8, dtype=torch.float32)
    for i, arr in enumerate(arrays):
        tokens[i, :len(arr)] = torch.from_numpy(arr)
    target = [item['target'] for item in batch]
    return {'tokens': tokens, 'lengths': lengths,
            'next_player': torch.tensor([x['player_id'] for x in target], dtype=torch.long),
            'shot': torch.tensor([x['shot_id'] for x in target], dtype=torch.long),
            'zone': torch.tensor([x['landing_area'] - 1 if x['landing_area'] else -1 for x in target], dtype=torch.long),
            'end': torch.tensor([x['end_target'] for x in target], dtype=torch.float32)}


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def step(model, batch, zone_weight=1.0, end_weight=0.3):
    outputs = model(batch['tokens'], batch['lengths'], batch['next_player'])
    loss, terms = loss_terms(outputs, batch['shot'], batch['zone'], batch['end'], zone_weight, end_weight)
    return outputs, loss, terms


def save_checkpoint(path, model, players, epoch, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({'model_config': model.config, 'state_dict': model.state_dict(), 'players': players, 'epoch': epoch, 'extra': extra or {}}, tmp)
    tmp.replace(path)


def loader(data, batch_size, shuffle=False):
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0)
