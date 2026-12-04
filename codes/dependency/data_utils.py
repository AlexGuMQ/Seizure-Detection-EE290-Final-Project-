from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
import hashlib
import json
import math
import re
import warnings
import pandas as pd

BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
SAMPLE = "chb01/chb01_03.edf"

def project_root() -> Path:
    return Path(__file__).resolve().parents[2]

def data_dir() -> Path:
    return project_root() / "data"

def output_dir() -> Path:
    return project_root() / "outputs"

def validate_recording_name(name: str) -> str:
    path = PurePosixPath(name)
    if "\\" in name or len(path.parts) != 2 or path.is_absolute() or ".." in path.parts:
        raise ValueError("Use a dataset-relative name, ex: chb01/chb01_03.edf")
    case, filename = path.parts
    case_info(case)
    if not re.fullmatch(re.escape(case) + r"[a-z]?_\d+\+?\.edf", filename):
        raise ValueError(f"Invalid recording name: {name}")
    return path.as_posix()

def recording_path(name: str, directory: Path | None = None) -> Path:
    directory = Path(directory) if directory is not None else data_dir()
    return directory / validate_recording_name(name)

def load_splits() -> dict:
    config = json.loads((project_root() / "splits.json").read_text(encoding="utf-8"))
    partitions = config["partitions"]
    cases = [case for group in partitions.values() for case in group]
    if len(cases) != 24 or set(cases) != {f"chb{i:02d}" for i in range(1, 25)}:
        raise ValueError("The split must assign each of the 24 cases exactly once")
    patient_sets = {
        split: {config["patient_aliases"].get(case, case) for case in group}
        for split, group in partitions.items()
    }
    if {key: len(value) for key, value in patient_sets.items()} != {"train": 16, "val": 3, "test": 4}:
        raise ValueError("Expected 16/3/4 distinct patients")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if patient_sets[left] & patient_sets[right]:
            raise ValueError("A patient is in multiple partitions")
    return config

def case_info(case_id: str) -> tuple[str, str]:
    config = load_splits()
    for split, cases in config["partitions"].items():
        if case_id in cases:
            return config["patient_aliases"].get(case_id, case_id), split
    raise ValueError(f"Unknown case: {case_id}")

@dataclass(frozen=True)
class SeizureInterval:
    start_s: float
    end_s: float

    def __post_init__(self):
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s)):
            raise ValueError("Seizure times must be finite")
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError(f"Invalid seizure interval: {self.start_s}, {self.end_s}")

@dataclass(frozen=True)
class RecordingAnnotation:
    filename: str
    intervals: tuple[SeizureInterval, ...]

def parse_summary(text: str) -> dict[str, RecordingAnnotation]:
    records = {}
    filename = None
    expected = None
    intervals = []
    pending_start = None

    def finish():
        if filename is None:
            return
        if expected is None or pending_start is not None or expected != len(intervals):
            raise ValueError(f"{filename}: missing/mismatched seizure count or start/end pairs")
        if filename in records:
            raise ValueError(f"Duplicate summary entry: {filename}")
        if any(a.end_s > b.start_s for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"{filename}: unordered or overlapping seizures")
        records[filename] = RecordingAnnotation(filename, tuple(intervals))

    for line in text.splitlines():
        line = line.strip()
        match = re.fullmatch(r"File Name:\s*(\S+\.edf)", line, re.I)
        if match:
            finish()
            filename = match[1]
            expected, intervals, pending_start = None, [], None
            continue
        if filename is None:
            continue
        match = re.fullmatch(r"Number of Seizures in File:\s*(\d+)", line, re.I)
        if match:
            if expected is not None:
                raise ValueError(f"{filename}: repeated seizure count")
            expected = int(match[1])
            continue
        match = re.fullmatch(r"Seizure\s*(?:\d+\s*)?(Start|End) Time:\s*([\d.]+)\s*seconds?", line, re.I)
        if match:
            value = float(match[2])
            if match[1].lower() == "start":
                if pending_start is not None:
                    raise ValueError(f"{filename}: repeated seizure start")
                pending_start = value
            else:
                if pending_start is None:
                    raise ValueError(f"{filename}: seizure end without start")
                intervals.append(SeizureInterval(pending_start, value))
                pending_start = None
        elif re.match(r"Seizure.*(?:Start|End) Time:", line, re.I):
            raise ValueError(f"{filename}: malformed seizure time: {line}")
    finish()
    if not records:
        raise ValueError("No recording annotations found in summary")
    return records

def _labels(path: Path) -> list[str]:
    with path.open("rb") as stream:
        header = stream.read(256)
        if len(header) != 256:
            raise ValueError(f"Truncated EDF header: {path.name}")
        try:
            count = int(header[252:256].decode("ascii").strip())
        except ValueError as exc:
            raise ValueError(f"Invalid EDF signal count: {path.name}") from exc
        if count < 1:
            raise ValueError(f"Invalid EDF signal count: {path.name}")
        labels = stream.read(16 * count)
        if len(labels) != 16 * count:
            raise ValueError(f"Truncated EDF labels: {path.name}")
    return [labels[i * 16:(i + 1) * 16].decode("latin-1").strip() for i in range(count)]

def channel_mapping(relative_path: str, directory: Path | None = None) -> list[dict]:
    with _open(relative_path, directory) as raw:
        return raw._chbmit_channel_mapping

def _open(relative_path: str, directory: Path | None = None):
    import mne

    path = recording_path(relative_path, directory)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local EDF: {path}. Copy it into data or run python codes/prepare_data.py fetch --sample.")
    original = [(index, name) for index, name in enumerate(_labels(path))
                if name not in {"EDF Annotations", "BDF Annotations"}]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Channel names are not unique.*", category=RuntimeWarning)
        raw = mne.io.read_raw_edf(path, preload=False, infer_types=False, stim_channel=None, verbose="ERROR")
    if len(original) != len(raw.ch_names):
        raw.close()
        raise ValueError("EDF label count does not match MNE channels")
    mapping = []
    types = {}
    for (index, label), unique in zip(original, raw.ch_names):
        upper = label.upper()
        kind = "dummy" if re.fullmatch(r"[-\s]*", label) else "eeg"
        if "ECG" in upper or "EKG" in upper:
            kind = "ecg"
        elif "VNS" in upper or "VAG" in upper:
            kind = "auxiliary"
        mapping.append({"signal_index": index, "original_label": label, "mne_name": unique, "kind": kind})
        if kind != "eeg":
            types[unique] = "ecg" if kind == "ecg" else "misc"
    if types:
        raw.set_channel_types(types, verbose="ERROR")
    raw._chbmit_channel_mapping = mapping
    return raw

def open_recording(relative_path: str, directory: Path | None = None):
    return _open(relative_path, directory)

def _manifest(path: Path) -> set[str] | None:
    if not path.is_file():
        return None
    return {validate_recording_name(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}

def inventory_recordings(directory: Path | None = None, *, read_headers: bool = True) -> pd.DataFrame:
    directory = Path(directory) if directory is not None else data_dir()
    expected = _manifest(directory / "RECORDS")
    seizure_records = _manifest(directory / "RECORDS-WITH-SEIZURES")
    if expected is not None and seizure_records is not None and not seizure_records <= expected:
        raise ValueError("RECORDS-WITH-SEIZURES contains files absent from RECORDS")
    local = {validate_recording_name(path.relative_to(directory).as_posix()) for path in directory.glob("chb??/*.edf")}
    annotations, annotation_errors = {}, {}
    for cases in load_splits()["partitions"].values():
        for case in cases:
            summary = directory / case / f"{case}-summary.txt"
            if summary.is_file():
                try:
                    annotations[case] = parse_summary(summary.read_text(encoding="utf-8-sig"))
                except ValueError as exc:
                    annotation_errors[case] = str(exc)
    rows = []
    for relative in sorted((expected or set()) | local):
        case, filename = relative.split("/")
        patient, split = case_info(case)
        annotation = annotations.get(case, {}).get(filename)
        is_expected = expected is not None and relative in expected
        known_seizure = seizure_records is not None and relative in seizure_records
        status, intervals, issue = "missing_annotation", None, annotation_errors.get(case, "")
        if annotation is not None:
            intervals = [[event.start_s, event.end_s] for event in annotation.intervals]
            status = "confirmed_seizure" if intervals else "confirmed_nonseizure"
            if seizure_records is not None and is_expected and bool(intervals) != known_seizure:
                status, intervals, issue = "conflicting_metadata", None, "Summary disagrees with RECORDS-WITH-SEIZURES"
        elif is_expected and seizure_records is not None and not known_seizure:
            status, intervals = "confirmed_nonseizure", []
        if expected is not None and not is_expected:
            status, intervals, issue = "unknown_recording", None, "Local EDF is absent from official RECORDS"
        row = {
            "relative_path": relative, "case_id": case, "patient_id": patient, "split": split,
            "expected": is_expected, "present": relative in local, "label_status": status,
            "seizure_count": len(intervals) if intervals is not None else None,
            "seizure_intervals": intervals, "duration_s": None, "sampling_rate_hz": None,
            "n_channels": None, "channels": None, "issue": issue,
        }
        if row["present"] and read_headers:
            try:
                with open_recording(relative, directory) as raw:
                    row.update(duration_s=raw.n_times / raw.info["sfreq"], sampling_rate_hz=raw.info["sfreq"],
                               n_channels=len(raw.ch_names), channels=raw._chbmit_channel_mapping)
                if intervals and any(end > row["duration_s"] for _, end in intervals):
                    row.update(label_status="invalid_annotation", seizure_intervals=None, seizure_count=None,
                               issue="Seizure extends beyond EDF duration")
            except (ValueError, OSError, RuntimeError) as exc:
                row["issue"] = "; ".join(filter(None, [row["issue"], f"EDF header: {exc}"]))
        rows.append(row)
    columns = ["relative_path", "case_id", "patient_id", "split", "expected", "present", "label_status",
               "seizure_count", "seizure_intervals", "duration_s", "sampling_rate_hz", "n_channels", "channels", "issue"]
    return pd.DataFrame(rows, columns=columns)

def coverage_table(inventory: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, cases in load_splits()["partitions"].items():
        group = inventory[inventory["split"] == split]
        present = group[group["present"] == True]  # noqa: E712
        rows.append({"split": split, "patients": len({case_info(case)[0] for case in cases}),
                     "cases": len(cases), "expected_files": int(group["expected"].sum()),
                     "local_files": len(present), "missing_files": int((group["expected"] & ~group["present"]).sum()),
                     "local_hours": pd.to_numeric(present["duration_s"]).sum() / 3600,
                     "known_local_seizures": pd.to_numeric(present["seizure_count"]).sum(),
                     "files_with_issues": int((group["issue"] != "").sum())})
    return pd.DataFrame(rows).set_index("split")

def save_inventory(inventory: pd.DataFrame, destination: Path) -> None:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serial = inventory.copy()
    for column in ("channels", "seizure_intervals"):
        serial[column] = serial[column].map(lambda value: json.dumps(value) if value is not None else "null")
    serial.to_csv(destination, index=False)

def _fetch(relative: str, directory: Path, *, max_bytes: int, expected_hash: str | None = None) -> bool:
    target = directory / relative
    if target.is_file():
        if expected_hash is None:
            return False
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected_hash:
                return False
        raise ValueError(f"Existing file failed SHA256 verification: {relative}; preserve it and investigate")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    total = 0
    request = Request(BASE_URL + relative, headers={"User-Agent": "brain-body-course-project/0.1"})
    try:
        with urlopen(request, timeout=60) as response, partial.open("wb") as stream:
            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError(f"Received HTML instead of dataset file: {relative}")
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded size limit: {relative}")
                digest.update(chunk)
                stream.write(chunk)
        if total == 0 or (expected_hash is not None and digest.hexdigest() != expected_hash):
            raise ValueError(f"Empty download or SHA256 mismatch: {relative}")
        partial.replace(target)
        return True
    finally:
        partial.unlink(missing_ok=True)

def fetch_metadata(directory: Path | None = None) -> list[str]:
    directory = Path(directory) if directory is not None else data_dir()
    names = ["RECORDS", "RECORDS-WITH-SEIZURES", "SUBJECT-INFO", "SHA256SUMS.txt"]
    names += [f"{case}/{case}-summary.txt" for cases in load_splits()["partitions"].values() for case in cases]
    downloaded = [name for name in names if _fetch(name, directory, max_bytes=2_000_000)]
    provenance = {"dataset": "CHB-MIT", "version": "1.0.0", "base_url": BASE_URL,
                  "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                  "files": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}}
    (directory / "metadata_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return downloaded

def fetch_sample(directory: Path | None = None) -> Path:
    # just chb01_03.edf
    directory = Path(directory) if directory is not None else data_dir()
    if not (directory / "SHA256SUMS.txt").is_file():
        fetch_metadata(directory)
    checksums = {}
    for line in (directory / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.strip().lstrip("*")] = digest
    if SAMPLE not in checksums:
        raise ValueError("Sample is absent from the official checksum manifest")
    _fetch(SAMPLE, directory, max_bytes=100_000_000, expected_hash=checksums[SAMPLE])
    return directory / SAMPLE
