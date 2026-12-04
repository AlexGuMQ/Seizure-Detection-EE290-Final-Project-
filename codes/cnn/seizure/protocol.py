from collections import Counter
import json

import numpy as np
from scipy.special import expit, logit

from .evaluation import Prediction


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def folds(records):
    events = Counter()
    for rec in records:
        events[rec.patient] += len(rec.events)
    capacities = [4, 4, 4, 4, 3]
    groups, totals = [[] for _ in capacities], [0] * len(capacities)
    for subject in sorted(events, key=lambda subj: (-events[subj], subj)):
        idx = min((i for i in range(len(groups)) if len(groups[i]) < capacities[i]),
                  key=lambda i: (totals[i], len(groups[i]), i))
        groups[idx].append(subject)
        totals[idx] += events[subject]
    if len(events) != sum(capacities) or min(totals) == 0:
        raise ValueError("Expected 19 development patients and seizures in each fold")
    return groups


def save_predictions(path, predictions):
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, **{pred.record.name: pred.scores for pred in predictions})
    path.with_suffix(".tmp").replace(path)


def load_predictions(path, records):
    with np.load(path) as archive:
        return [Prediction(rec, archive[rec.name]) for rec in records]


def combine(predictions, adaptation, background_quantile=0.90, background_spread=0.0):
    out = []
    for items in zip(*predictions, strict=True):
        rec = items[0].record
        if any(p.record.name != rec.name for p in items):
            raise ValueError("Component predictions must use the same recording order")
        score = np.mean([p.scores for p in items], axis=0)
        if adaptation:
            x = logit(score.clip(1e-5, 1 - 1e-5))
            result = x.copy()
            for start in range(30, len(x), 30):
                earlier = x[max(0, start - 300):start]
                center = np.quantile(earlier, background_quantile)
                segment = result[start:start + 30]
                segment -= adaptation * center
                if background_spread:
                    segment /= 1 + background_spread * (center - np.median(earlier))
            score = expit(result)
        out.append(Prediction(rec, score))
    return out
