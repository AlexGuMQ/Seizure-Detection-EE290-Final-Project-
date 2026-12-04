"""Window metrics and causal seizure-alarm evaluation."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import LENGTH, WARMUP


@dataclass
class Prediction:
    record: object
    scores: np.ndarray


def discrimination(labels, scores, weights=None):
    prevalence = float(np.average(labels, weights=weights))
    return {
        "auroc": roc_auc_score(labels, scores, sample_weight=weights) if 0 < prevalence < 1 else None,
        "ap": average_precision_score(labels, scores, sample_weight=weights) if prevalence else None,
        "prevalence": prevalence,
    }


def window_metrics(predictions, threshold):
    y = np.concatenate([pred.record.labels() for pred in predictions])
    scores = np.concatenate([pred.scores for pred in predictions])
    positive = scores >= threshold
    tp = int(np.count_nonzero(positive & y))
    fp = int(np.count_nonzero(positive & ~y))
    tn = int(np.count_nonzero(~positive & ~y))
    fn = int(np.count_nonzero(~positive & y))
    return discrimination(y, scores) | dict(
        windows=len(y), ictal_windows=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
        sensitivity=tp / (tp + fn) if tp + fn else None,
        specificity=tn / (tn + fp) if tn + fp else None,
        accuracy=(tp + tn) / len(y),
        f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    )


def alarm_indices(scores, threshold):
    above = np.r_[False, scores >= threshold, False]
    edges = np.flatnonzero(above[1:] != above[:-1])
    return edges[::2], edges[1::2] - edges[::2]


def evaluate_record(rec, starts, lengths, persistence):
    first = WARMUP + LENGTH
    last = int(rec.seconds)
    alarm = starts[lengths >= persistence] + first + persistence - 1
    matched = np.zeros(len(alarm), dtype=bool)
    events, ictal = [], 0
    previous_end = first
    for onset, end in sorted(rec.events):
        left, right = max(onset, first), min(end, last)
        ictal += max(0, right - max(left, previous_end))
        previous_end = max(previous_end, right)
        start_idx, stop_idx = np.searchsorted(alarm, (left, end))
        eligible = left < end and left <= last
        match = eligible and start_idx < stop_idx
        if match:
            matched[start_idx:stop_idx] = True
        events.append((onset, end, eligible, int(alarm[start_idx] - onset) if match else None))
    return events, alarm, matched, max(0, last - first - ictal) / 3600


def event_metrics(predictions, threshold, persistence, details=False):
    events, alarms = [], []
    false_alarms = eligible = 0
    hours = 0.0
    delays = []
    for pred in predictions:
        starts, lengths = alarm_indices(pred.scores, threshold)
        rows, alarm, matched, duration = evaluate_record(pred.record, starts, lengths, persistence)
        hours += duration
        false_alarms += int((~matched).sum())
        for onset, end, assess, delay in rows:
            eligible += assess
            if delay is not None:
                delays.append(delay)
            if details:
                events.append((pred.record.name, pred.record.patient, onset, end, assess, delay))
        if details:
            alarms.extend((pred.record.name, pred.record.patient, int(at), bool(hit))
                          for at, hit in zip(alarm, matched))
    results = dict(
        eligible_events=eligible, detected_events=len(delays),
        event_sensitivity=len(delays) / eligible if eligible else None,
        false_alarms=false_alarms, nonictal_hours=hours,
        false_alarms_per_h=false_alarms / hours if hours else None,
        delay_q1_median_q3_s=np.percentile(delays, [25, 50, 75]).tolist() if delays else None,
    )
    if details:
        return results, pd.DataFrame(events, columns=[
            "recording", "patient", "onset_s", "end_s", "eligible", "delay_s",
        ]), pd.DataFrame(alarms, columns=["recording", "patient", "alarm_s", "ictal"])
    return results


def event_confusion(predictions, alarms, summary, block_seconds=60):
    """Pair annotated seizures with interictal control blocks, as in the project notebook."""
    false_by_record = {
        name: group.alarm_s.to_numpy()
        for name, group in alarms.loc[~alarms.ictal.astype(bool)].groupby("recording")
    }
    first = WARMUP + LENGTH
    blocks = flagged = 0
    for prediction in predictions:
        rec = prediction.record
        times = first + np.arange(len(prediction.scores))
        interictal = np.ones(len(times), dtype=bool)
        for onset, offset in rec.events:
            interictal &= (times < onset) | (times >= offset)
        edges = np.flatnonzero(np.diff(np.r_[False, interictal, False])) + first
        false_times = false_by_record.get(rec.name, np.array([], dtype=int))
        for start, stop in edges.reshape(-1, 2):
            blocks += int((stop - start + block_seconds - 1) // block_seconds)
            times_in_block = false_times[(start <= false_times) & (false_times < stop)]
            flagged += np.unique((times_in_block - start) // block_seconds).size
    tp = summary["detected_events"]
    fn = summary["eligible_events"] - tp
    tn = blocks - flagged
    return {
        "event_tp": tp, "event_tn": tn, "event_fp": flagged, "event_fn": fn,
        "event_specificity": tn / blocks if blocks else None,
        "event_precision": tp / (tp + flagged) if tp + flagged else None,
        "event_accuracy": (tp + tn) / (blocks + tp + fn) if blocks + tp + fn else None,
    }


def calibrate(predictions, target=1.0):
    scores = np.concatenate([pred.scores for pred in predictions])
    quantiles = np.r_[np.linspace(0.80, 0.98, 10), 1 - np.geomspace(0.01, 1e-6, 28)]
    thresholds = np.unique(np.r_[0.5, np.quantile(scores, quantiles), 1.000001])
    rows = []
    for threshold in thresholds:
        for persistence in (1, 2, 3, 5, 8):
            metrics = event_metrics(predictions, threshold, persistence)
            rows.append(dict(threshold=float(threshold), persistence=persistence) | metrics)
    valid = [row for row in rows if row["false_alarms_per_h"] <= target]
    rule = max(valid, key=lambda row: (
        row["detected_events"], -row["false_alarms_per_h"],
        -row["delay_q1_median_q3_s"][1] if row["delay_q1_median_q3_s"] else -np.inf,
    ))
    return rule, pd.DataFrame(rows)
