"""Smoothed conditional frequencies fitted only on training transitions."""
from collections import defaultdict
import numpy as np


class FrequencyBaseline:
    def __init__(self, per_player=False, alpha=1.0):
        self.per_player = per_player
        self.alpha = alpha
        self.shots = defaultdict(lambda: np.zeros(9))
        self.zones = defaultdict(lambda: np.zeros(16))
        self.ends = defaultdict(lambda: np.zeros(2))
        self.global_shots = np.zeros(9)
        self.global_zones = np.zeros(16)
        self.global_ends = np.zeros(2)

    def key(self, item):
        previous = item['context'][-1]['shot_id']
        return (previous, item['target']['player_id']) if self.per_player else (previous,)

    def fit(self, examples):
        for item in examples:
            key, target = self.key(item), item['target']
            self.shots[key][target['shot_id']] += 1
            self.global_shots[target['shot_id']] += 1
            if target['landing_area'] > 0:
                self.zones[key][target['landing_area'] - 1] += 1
                self.global_zones[target['landing_area'] - 1] += 1
            if target['end_target'] >= 0:
                self.ends[key][target['end_target']] += 1
                self.global_ends[target['end_target']] += 1
        return self

    def probabilities(self, examples):
        result = [[], [], []]
        for item in examples:
            key = self.key(item)
            for slot, table, prior in zip(result, [self.shots, self.zones, self.ends], [self.global_shots, self.global_zones, self.global_ends]):
                counts = table.get(key, np.zeros_like(prior))
                probs = (counts + self.alpha * (prior + 1) / (prior.sum() + len(prior))) / (counts.sum() + self.alpha)
                slot.append(probs)
        return np.stack(result[0]), np.stack(result[1]), np.stack(result[2])[:, 1]
