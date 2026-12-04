"""Causal waveform CNN for the 18-lead CHB-MIT montage."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from .recordings import output_dir
from .data import LENGTH, MONTAGE, WARMUP, prepare
from .evaluation import Prediction, calibrate, event_confusion, event_metrics, window_metrics
from .protocol import combine, folds, load_predictions, read_json, save_predictions, write_json

BAND = "1-50"
SEED = 194
OFFSETS = np.array([0, 1, 2, 3, -12, -32, -64, -128])
OUT = output_dir() / "waveform_cnn"
RIGHT = [12, 13, 14, 15, 8, 9, 10, 11]


class WaveformCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.ModuleList(nn.Conv1d(1, 16, width, stride=16, bias=False)
                                     for width in (32, 128))
        self.leads = nn.Sequential(nn.Conv1d(128, 48, 1), nn.BatchNorm1d(48), nn.SiLU(),
                                   nn.Conv1d(48, 24, 1), nn.SiLU())
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(20 * 24, 1))

    def encode(self, seconds):
        outputs = []
        for conv in self.filters:
            patches = seconds.unfold(-1, conv.kernel_size[0], conv.stride[0])
            response = nn.functional.linear(patches, conv.weight[:, 0])
            outputs.append(torch.log1p(response.float().square().mean(-2)))
        return torch.cat(outputs, dim=-1)

    def classify(self, h):
        current = h[:, :LENGTH]
        level = current.mean(1)
        background = h[:, LENGTH:].mean(1)
        maps = torch.cat((level, current.amax(1) - level, level - background,
                          level - level.mean(1, keepdim=True)), dim=-1)
        leads = self.leads(maps.transpose(1, 2)).transpose(1, 2)
        left, right = leads[:, :8], leads[:, RIGHT]
        spatial = torch.cat(((left + right) * 0.5, (left - right).abs(), leads[:, 16:],
                             leads.amax(1, keepdim=True), leads.mean(1, keepdim=True)), dim=1)
        return self.classifier(spatial.flatten(1)).flatten().float()

    def forward(self, seconds):
        return self.classify(self.encode(seconds))


def amplitudes(seconds):
    return (np.asarray(seconds).transpose(0, 2, 1) / 24).clip(-32, 32).astype(np.float16)


def build_bank(records):
    rng = np.random.default_rng(SEED)
    samples, index, labels, subjects, weights = [], [], [], [], []
    offset = 0
    for rec in records:
        y = rec.labels()
        negative = np.flatnonzero(~y)
        rows = np.sort(np.r_[np.flatnonzero(y),
                             rng.choice(negative, min(len(negative), 144), replace=False)])
        ticks = np.maximum(WARMUP, WARMUP + rows[:, None] + OFFSETS)
        unique, inverse = np.unique(ticks, return_inverse=True)
        samples.append(amplitudes(rec.seconds_view(BAND)[unique]))
        index.append(offset + inverse.reshape(ticks.shape))
        offset += len(unique)
        labels.extend(y[rows])
        subjects.extend([rec.patient] * len(rows))
        weight = np.ones(len(y))
        for start, end in rec.events:
            lo = max(0, int(np.floor(start)) - LENGTH + 1 - WARMUP)
            hi = max(0, int(np.ceil(end)) - WARMUP)
            weight[lo:hi] = 1 / np.sqrt(max(1, end - start))
        weights.extend(weight[rows])
    return np.concatenate(samples), np.concatenate(index), np.array(labels), np.array(subjects), np.array(weights)


def train(bank, subjects, seed, steps, device):
    raw, ticks, y, patients, weights = bank
    chosen = np.isin(patients, list(subjects))
    pos, neg = np.flatnonzero(y & chosen), np.flatnonzero(~y & chosen)
    _, ids, counts = np.unique(patients[pos], return_inverse=True, return_counts=True)
    probs = weights[pos] / np.sqrt(counts[ids])
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = WaveformCNN().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    target = torch.arange(72, device=device) < 24
    hard = None

    def batch(rows):
        return torch.as_tensor(raw[ticks[rows]], device=device).float()

    for step in range(steps):
        if step in (steps // 2, 3 * steps // 4):
            anchors = rng.choice(neg, min(10000, len(neg)), replace=False)
            net.eval()
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                score = np.concatenate([net(batch(idx)).cpu().numpy() for idx in np.array_split(anchors, 125) if len(idx)])
            selected = []
            for patient in np.unique(patients[anchors]):
                group = np.flatnonzero(patients[anchors] == patient)
                selected.extend(anchors[group[np.argsort(score[group])[-max(8, len(group) // 12):]]])
            hard = np.array(selected)
        net.train()
        positive = rng.choice(pos, 24, p=probs)
        negative = rng.choice(neg, 48 if hard is None else 36)
        if hard is not None:
            negative = np.r_[negative, rng.choice(hard, 12)]
        x = batch(np.r_[positive, negative])
        gain = torch.randn((len(x), 1, len(MONTAGE), 1), device=device).mul_(0.18).exp_()
        gain *= (torch.rand_like(gain) > 0.07)
        x *= gain
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), target.float())
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def predict(net, records, device):
    predictions = []
    for rec in records:
        raw = rec.seconds_view(BAND)[WARMUP:]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = torch.cat([net.encode(torch.as_tensor(amplitudes(raw[i:i+256]), device=device).float())
                           for i in range(0, len(raw), 256)])
            scores = []
            for start in range(0, len(raw) - LENGTH + 1, 512):
                rows = np.arange(start, min(start + 512, len(raw) - LENGTH + 1))
                ticks = torch.as_tensor(np.maximum(0, rows[:, None] + OFFSETS), device=device)
                scores.append(net.classify(h[ticks]).sigmoid().cpu().numpy())
        score = np.concatenate(scores)
        predictions.append(Prediction(rec, score))
    return predictions


def evaluate(predictions, rule, directory):
    rows = []
    for subject in ["pooled", *sorted({p.record.patient for p in predictions})]:
        subset = predictions if subject == "pooled" else [p for p in predictions if p.record.patient == subject]
        cutoff = rule["threshold"]
        events, intervals, alarms = event_metrics(subset, cutoff, rule["persistence"], details=True)
        win = window_metrics(subset, cutoff)
        precision = win["tp"] / max(1, win["tp"] + win["fp"])
        rows.append(dict(patient=subject, precision=precision) | win | events | event_confusion(subset, alarms, events))
        if subject == "pooled":
            intervals.to_csv(directory / "test_events.csv", index=False)
            alarms.to_csv(directory / "test_alarms.csv", index=False)
    write_json(directory / "test_metrics.json", rows)
    print(pd.DataFrame(rows)[["patient", "detected_events", "eligible_events", "false_alarms_per_h", "auroc", "ap"]], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["cv", "test", "all"])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    steps = 900
    if args.stage in ("cv", "all"):
        records = [r for r in prepare("dev", (BAND,), 4) if not r.issue]
        groups = folds(records)
        patients = set().union(*groups)
        bank = build_bank(records)
        oof, fold_metrics = [], []
        for fold, held in enumerate(groups, 1):
            path = OUT / f"fold{fold}.npz"
            valid = [r for r in records if r.patient in held]
            if path.exists():
                prediction = load_predictions(path, valid)
            else:
                print(f"Training fold {fold} on {device}", flush=True)
                net = train(bank, patients - set(held), SEED + fold, steps, device)
                prediction = predict(net, valid, device)
                save_predictions(path, prediction)
            metrics = window_metrics(prediction, 0.5)
            fold_metrics.append(dict(fold=fold, patients=" ".join(held), auroc=metrics["auroc"], ap=metrics["ap"]))
            print(f"Fold {fold}: AP {metrics['ap']:.3f}, AUROC {metrics['auroc']:.3f}", flush=True)
            oof.extend(prediction)
        pd.DataFrame(fold_metrics).to_csv(OUT / "cv_folds.csv", index=False)
        candidates = []
        for adapt in (0.0, 0.5, 1.0):
            scores = combine([oof], adapt)
            rule, grid = calibrate(scores, target=0.32)
            grid.to_csv(OUT / f"dev_grid_{adapt:g}.csv", index=False)
            candidates.append(dict(adapt=adapt, alarm=rule))
        best = max(candidates, key=lambda c: (c["alarm"]["detected_events"], -c["alarm"]["false_alarms_per_h"]))
        selection = dict(best, folds=groups, steps=steps, seed=SEED, development_candidates=candidates)
        write_json(OUT / "selection.json", selection)
        print("Development rule", selection["alarm"], flush=True)
        net = train(bank, patients, SEED, steps, device)
        torch.save(net.state_dict(), OUT / "final.pt")
        del bank
    if args.stage in ("test", "all"):
        selection = read_json(OUT / "selection.json")
        net = WaveformCNN().to(device)
        net.load_state_dict(torch.load(OUT / "final.pt", map_location=device, weights_only=True))
        records = [r for r in prepare("test", (BAND,), 4) if not r.issue]
        scores = combine([predict(net.eval(), records, device)], selection["adapt"])
        save_predictions(OUT / "test_scores.npz", scores)
        evaluate(scores, selection["alarm"], OUT)


if __name__ == "__main__":
    main()
