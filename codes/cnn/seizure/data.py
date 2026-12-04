"""Montage, causal filtering, and window indexing."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy import signal

from .recordings import inventory_recordings, open_recording, output_dir

FS, LENGTH, WARMUP = 256, 4, 10
MONTAGE = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
)
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
BANDPASS = signal.butter(4, (1, 50), btype="bandpass", fs=FS, output="sos")
CACHE = output_dir() / "eeg_cache_v1"


@dataclass(frozen=True)
class Recording:
    name: str
    patient: str
    split: str
    events: list | None
    seconds: float | None
    issue: str = ""
    placed_t8: bool = False

    def path(self, variant):
        return CACHE / variant / Path(self.name).with_suffix(".npy")

    def labels(self, first_start=WARMUP):
        starts = np.arange(first_start, int(self.seconds) - LENGTH + 1)
        labels = np.zeros(len(starts), dtype=bool)
        for left, right in self.events:
            labels |= (starts < right) & (starts + LENGTH > left)
        return labels

    def seconds_view(self, variant):
        samples = np.load(self.path(variant), mmap_mode="r")
        return samples[:int(self.seconds) * FS].reshape(-1, FS, len(MONTAGE))


def read_montage(raw):
    names = defaultdict(list)
    ordered = []
    for item in raw._chbmit_channel_mapping:
        if item["kind"] == "eeg":
            ends = item["original_label"].upper().split("-")
            label = "-".join(ALIASES.get(end.strip(), end.strip()) for end in ends)
            names[label].append(item["mne_name"])
            ordered.append((label, item["mne_name"]))
    selections = []
    for lead in MONTAGE:
        left, right = lead.split("-")
        direct = [(name, 1) for name in names[lead]]
        reverse = [(name, -1) for name in names[f"{right}-{left}"]]
        candidates = direct or reverse
        if not candidates:
            raise ValueError(f"missing lead {lead}")
        selections.append(candidates)
    picks = list(dict.fromkeys(name for group in selections for name, _ in group))
    data = raw.get_data(picks=picks)
    lookup = dict(zip(picks, data))
    leads = []
    placed_t8 = False
    for lead, group in zip(MONTAGE, selections):
        name, sign = group[0]
        reference = lookup[name]
        if any(not np.allclose(lookup[copy], reference, atol=1e-10, rtol=0)
               for copy, _ in group[1:]):
            # The longitudinal T8-P8 sits between the other two lateral leads.
            # Some EDFs also repeat its label in an auxiliary derivation chain.
            neighbors = [mid for (before, _), (label, mid), (after, _) in
                         zip(ordered, ordered[1:], ordered[2:])
                         if (before, label, after) == ("F8-T8", "T8-P8", "P8-O2")]
            if lead != "T8-P8" or len(neighbors) != 1 or neighbors[0] not in dict(group):
                raise ValueError(f"ambiguous copies of {lead}")
            reference, sign = lookup[neighbors[0]], dict(group)[neighbors[0]]
            placed_t8 = True
        leads.append(reference * (1e6 * sign))
    eeg = np.asarray(leads, dtype=np.float32)
    if not np.isfinite(eeg).all():
        raise ValueError("nonfinite EEG")
    return eeg, placed_t8


def cache_recording(row, variants):
    manifest = CACHE / "manifest" / Path(row.relative_path).with_suffix(".json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        rec = Recording(**json.loads(manifest.read_text(encoding="utf-8")))
        if (rec.issue and rec.issue != "conflicting copies of T8-P8") or all(
                rec.path(v).exists() for v in variants):
            return rec
    issue = "" if row.seizure_intervals is not None else row.label_status
    seconds = None
    placed_t8 = False
    with open_recording(row.relative_path) as raw:
        seconds = raw.n_times / raw.info["sfreq"]
        if not issue:
            try:
                if raw.info["sfreq"] != FS or seconds < WARMUP + LENGTH:
                    raise ValueError("unsupported sample rate or duration")
                if any(end > seconds for _, end in row.seizure_intervals):
                    raise ValueError("annotation exceeds recording duration")
                eeg, placed_t8 = read_montage(raw)
            except ValueError as exc:
                issue = str(exc)

    rec = Recording(row.relative_path, row.patient_id, row.split,
                    row.seizure_intervals, seconds, issue, placed_t8)
    if not issue:
        for variant in variants:
            path = rec.path(variant)
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            target = np.lib.format.open_memmap(
                temp, mode="w+", dtype="float32", shape=(eeg.shape[1], len(MONTAGE))
            )
            sos = BANDPASS
            state = signal.sosfilt_zi(sos)[:, None, :] * eeg[None, :, :1]
            for start in range(0, eeg.shape[1], 60 * FS):
                stop = min(start + 60 * FS, eeg.shape[1])
                filtered, state = signal.sosfilt(sos, eeg[:, start:stop], zi=state)
                target[start:stop] = filtered.T
            target.flush()
            del target
            temp.replace(path)
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(vars(rec)), encoding="utf-8")
    temp.replace(manifest)
    return rec


def prepare(partition, variants, workers=3, allow_missing=False):
    if any(variant != "1-50" for variant in variants):
        raise ValueError("The CNN uses the 1–50 Hz bandpass.")
    frame = inventory_recordings(read_headers=False)
    expected = frame[frame.expected & (frame.split.eq("test") == (partition == "test"))]
    missing = expected[~expected.present]
    if len(missing) and not allow_missing:
        raise FileNotFoundError(f"{len(missing)} missing EDFs for {partition}")
    rows = list(expected[expected.present].itertuples(index=False))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = []
        for rec in pool.map(partial(cache_recording, variants=variants), rows):
            records.append(rec)
            if len(records) % 50 == 0 or len(records) == len(rows):
                print(f"{partition} cache: {len(records)}/{len(rows)}", flush=True)
    return records
