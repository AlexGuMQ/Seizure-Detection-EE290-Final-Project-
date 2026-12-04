from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import LENGTH, WARMUP, prepare
from .evaluation import alarm_indices
from .protocol import load_predictions, read_json

CONTROL_SECONDS = 60


def positive_runs(mask):
    starts, lengths = alarm_indices(mask, True)
    return list(zip(starts, starts + lengths))


def record_statistics(prediction, threshold, persistence):
    record, scores = prediction.record, prediction.scores
    labels = record.labels(first_start=0)
    positive = np.r_[np.zeros(WARMUP, dtype=bool), scores >= threshold]

    alarms = [(a, b) for a, b in positive_runs(positive) if b - a >= persistence]
    alarmed = np.zeros_like(labels)
    true_alarms = 0
    for start, end in alarms:
        alarmed[start:end] = True
        true_alarms += bool(labels[start:end].any())

    events = []
    for start, end in positive_runs(labels):
        onset = next(a for a, b in record.events if a < end + LENGTH and b > start)
        hit = next((a for a, b in alarms if a < end and b > start), None)
        fire = int(hit) + persistence - 1 + LENGTH if hit is not None else None
        events.append({
            "patient": record.patient, "file": Path(record.name).stem,
            "detected": fire is not None, "onset_s": onset, "fire_s": fire,
            "latency_s": fire - onset if fire is not None else None,
        })

    stop = len(labels) // CONTROL_SECONDS * CONTROL_SECONDS
    negative_blocks = ~labels[:stop].reshape(-1, CONTROL_SECONDS).any(1)
    clean_blocks = ~alarmed[:stop].reshape(-1, CONTROL_SECONDS).any(1)
    counts = Counter(
        tp=np.count_nonzero(positive & labels),
        tn=np.count_nonzero(~positive & ~labels),
        fp=np.count_nonzero(positive & ~labels),
        fn=np.count_nonzero(~positive & labels),
        n_windows=len(labels),
        n_seizures=len(events),
        n_detected=sum(event["detected"] for event in events),
        true_alarms=true_alarms,
        false_alarms=len(alarms) - true_alarms,
        n_free=np.count_nonzero(negative_blocks),
        n_free_clean=np.count_nonzero(negative_blocks & clean_blocks),
    )
    return counts, events


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def summarize(patient, counts):
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    events, detected = counts["n_seizures"], counts["n_detected"]
    alarms, true_alarms = counts["false_alarms"], counts["true_alarms"]
    clean, free = counts["n_free_clean"], counts["n_free"]
    hours = counts["n_windows"] / 3600
    return {
        "pt": patient,
        "win_sensitivity": ratio(tp, tp + fn), "win_specificity": ratio(tn, tn + fp),
        "win_precision": ratio(tp, tp + fp), "win_accuracy": ratio(tp + tn, counts["n_windows"]),
        "n_seizures": events, "n_detected": detected, "false_alarms": alarms,
        "scored_hours": hours, "fa_per_hr": ratio(alarms, hours),
        "event_sensitivity": ratio(detected, events), "event_specificity": ratio(clean, free),
        "event_precision": ratio(true_alarms, true_alarms + alarms),
        "event_accuracy": ratio(detected + clean, events + free),
    }


def export_metrics(archive):
    rule = read_json(archive / "selection.json")["alarm"]
    records = [r for r in prepare("test", (), 4) if not r.issue]
    predictions = load_predictions(archive / "test_scores.npz", records)
    patients = defaultdict(Counter)
    events = []
    for prediction in predictions:
        counts, rows = record_statistics(prediction, rule["threshold"], rule["persistence"])
        patients[prediction.record.patient].update(counts)
        events.extend(rows)
    metrics = pd.DataFrame([summarize(patient, patients[patient]) for patient in sorted(patients)])
    metrics.to_csv(archive / "test_per_patient.csv", index=False)
    pd.DataFrame(events).to_csv(archive / "latency.csv", index=False)
    return metrics
