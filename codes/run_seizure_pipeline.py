import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if (Path.cwd() / "codes" / "dependency").is_dir():
    sys.path.insert(0, str(Path.cwd() / "codes"))

import numpy as np
import pandas as pd
import scipy
import scipy.signal, scipy.stats
import pywt
import joblib
from numpy.lib.stride_tricks import sliding_window_view
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from dependency.data_utils import (
    project_root, output_dir, inventory_recordings, open_recording, channel_mapping,
)

# global vars
low_freq, high_freq = 1, 50
WIN_S = 4            
HOP_S = 1            
MIN_RUN = 5          
MIN_OVERLAP_S = 0    
SEG_S = 60           
CHUNK = 200          
N_JOBS = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
NEG_FRAC = 0.1       
FA_BUDGET = 0.5      
N_TREES = 300
eps = 1e-12
bands = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 50)}

feat_dir = output_dir() / 'features_hop1'
run_dir = output_dir() / 'run_hop1'
feat_dir.mkdir(exist_ok=True, parents=True)
run_dir.mkdir(exist_ok=True, parents=True)

inv = inventory_recordings()
inv = inv[inv.present & inv.label_status.isin(["confirmed_seizure", "confirmed_nonseizure"])]

channel_dict = {}
for chs in inv.channels:
    seen = set()
    for ch in chs:
        if ch['kind'] == 'eeg':
            name = ch['original_label']
            if name in seen:
                continue
            seen.add(name)
            if name not in channel_dict:
                channel_dict[name] = 0
            channel_dict[name] += 1
            
top = max(channel_dict.values())
common_set = set()
for name in channel_dict:
    if channel_dict[name] == top:
        common_set.add(name)
common = sorted(common_set)

keep = []
for idx, row in inv.iterrows():
    row_labels = set()
    for ch in row.channels:
        if ch['kind'] == 'eeg':
            row_labels.add(ch['original_label'])
    if common_set.issubset(row_labels):
        keep.append(row.relative_path)
inv = inv[inv.relative_path.isin(keep)]

def time_feats(X):
    f = {}
    f['mean'] = np.mean(X, axis=-1)
    f['std'] = np.std(X, axis=-1)
    f['rms'] = np.sqrt(np.mean(X**2, axis=-1))
    f['ptp'] = np.ptp(X, axis=-1)
    f['min'] = np.min(X, axis=-1)
    f['max'] = np.max(X, axis=-1)
    f['skew'] = scipy.stats.skew(X, axis=-1)
    f['kurt'] = scipy.stats.kurtosis(X, axis=-1)
    f['zcr'] = np.mean(np.diff(np.signbit(X), axis=-1) != 0, axis=-1)
    f['ll'] = np.sum(np.abs(np.diff(X, axis=-1)), axis=-1)
    return f

def freq_feats(X, fs, low_freq=1, high_freq=50):
    f = {}
    fr, P = scipy.signal.welch(X, fs=fs, nperseg=int(fs), axis=-1)
    k = (fr >= low_freq) & (fr < high_freq)
    fr, P = fr[k], P[:, :, k]
    total_p = np.sum(P, axis=-1) + eps
    for band, (lo, hi) in bands.items():
        kb = (fr >= lo) & (fr < hi)
        bp = np.sum(P[:, :, kb], axis=-1)
        f[f'log_bp_{band}'] = np.log10(bp + eps)
        f[f'rel_bp_{band}'] = bp / total_p
    f['entropy'] = scipy.stats.entropy(P, axis=-1) / np.log(P.shape[-1])
    f['peak_freq'] = fr[np.argmax(P, axis=-1)]
    return f

def time_freq_feats(X, fs):
    f = {}
    fr, _, Z = scipy.signal.stft(X, fs=fs, nperseg=int(fs), noverlap=int(fs) // 2,
                                 axis=-1, boundary=None, padded=False)
    S = np.abs(Z) ** 2
    for band, (lo, hi) in bands.items():
        kb = (fr >= lo) & (fr < hi)
        log_bp = np.log10(np.sum(S[:, :, kb, :], axis=-2) + eps)
        f[f'stft_std_{band}'] = np.std(log_bp, axis=-1)
        f[f'stft_range_{band}'] = np.max(log_bp, axis=-1) - np.min(log_bp, axis=-1)
    coefs = pywt.wavedec(X, 'db4', level=5, axis=-1)
    E = np.stack([np.sum(c**2, axis=-1) for c in coefs], axis=-1)
    Er = E / (np.sum(E, axis=-1, keepdims=True) + eps)
    for i, band in enumerate(['A5', 'D5', 'D4', 'D3', 'D2', 'D1']):
        f[f'dwt_relE_{band}'] = Er[:, :, i]
    f['dwt_entropy'] = scipy.stats.entropy(E, axis=-1)
    f['dwt_tot_logE'] = np.log10(np.sum(E, axis=-1) + eps)
    return f

def nonlinear_feats(X):
    f = {}
    f['hjorth_activity'] = np.log10(np.var(X, axis=-1) + eps)
    d1, d2 = np.diff(X, n=1, axis=-1), np.diff(X, n=2, axis=-1)
    mob = np.sqrt(np.var(d1, axis=-1) / (np.var(X, axis=-1) + eps))
    f['hjorth_mobility'] = mob
    f['hjorth_complexity'] = np.sqrt(np.var(d2, axis=-1) / (np.var(d1, axis=-1) + eps)) / (mob + eps)
    return f

def extract_feats(X, fs):
    feat_dict = {'time': time_feats(X), 'frequency': freq_feats(X, fs),
                 'time-frequency': time_freq_feats(X, fs), 'nonlinear': nonlinear_feats(X)}
    cols = []
    names = []
    for group, feats in feat_dict.items():
        for name, value in feats.items():
            cols.append(value.T.astype(np.float32))
            for ch in common:
                names.append(group + '/' + name + '/' + ch)
    F = np.concatenate(cols, axis=1)
    F = np.nan_to_num(F, nan=0, posinf=0, neginf=0)
    return F, names

def load_data(row):
    path = row.relative_path
    with open_recording(path) as raw:
        mapping = channel_mapping(path)
        label_to_mne = {}
        for ch in mapping:
            if ch['kind'] == 'eeg' and ch['original_label'] not in label_to_mne:
                label_to_mne[ch['original_label']] = ch['mne_name']
        raw.pick([label_to_mne[l] for l in common])
        raw.load_data()
        raw.filter(low_freq, high_freq, phase='minimum', verbose=False)
        return raw.get_data() * 1e6, raw.info['sfreq']   # uV, (ch, T)

def process_file(row):
    out = feat_dir / (Path(row.relative_path).stem + '.npz')
    if out.exists():
        return
    data, fs = load_data(row)
    w = int(WIN_S * fs)
    hop = int(HOP_S * fs)
    windows = sliding_window_view(data, w, axis=-1)[:, ::hop]
    n_windows = windows.shape[1]
    chunks = []
    for s in range(0, n_windows, CHUNK):
        piece = np.ascontiguousarray(windows[:, s:s + CHUNK])
        Ftmp, names = extract_feats(piece, fs)
        chunks.append(Ftmp)
    F = np.concatenate(chunks)

    # pos if any overlap w/ seizure
    starts = np.arange(n_windows) * HOP_S
    y = np.zeros(n_windows)
    for interval in row.seizure_intervals:
        onset = interval[0]
        offset = interval[1]
        overlap = np.minimum(starts + WIN_S, offset) - np.maximum(starts, onset)
        y[overlap > MIN_OVERLAP_S] = 1
    np.savez(out, F=F, y=y, names=names)

Parallel(n_jobs=N_JOBS)(delayed(process_file)(row) for _, row in inv.iterrows())

def baseline_norm(F, step=WIN_S // HOP_S, history=100, min_hist=10):
    out = np.zeros(F.shape, dtype=np.float32)
    for i0 in range(step * min_hist, len(F), step):
        past = F[i0 - step::-step][:history]
        med = np.median(past, axis=0)
        std = np.std(past, axis=0)
        out[i0:i0 + step] = (F[i0:i0 + step] - med) / (std + eps)
    return out

def file_matrix(stem):
    d = np.load(feat_dir / (stem + '.npz'))
    F = d['F']
    normed = baseline_norm(F)
    X = np.hstack([F, normed])
    return X, d['y']

with open(project_root() / 'splits.json') as f:
    splits = json.load(f)['partitions']
dev_pts = set(splits['train']) | set(splits['val'])
test_pts = set(splits['test'])

stem_to_pt = {}
for idx, r in inv.iterrows():
    stem_to_pt[Path(r.relative_path).stem] = r.case_id

stems_dev = []
stems_te = []
for s in stem_to_pt:
    if stem_to_pt[s] in dev_pts:
        stems_dev.append(s)
    if stem_to_pt[s] in test_pts:
        stems_te.append(s)

Y = {}
for s in stem_to_pt:
    Y[s] = np.load(feat_dir / (s + '.npz'))['y']

base_names = list(np.load(feat_dir / (stems_dev[0] + '.npz'))['names'])
feat_names = np.array(base_names + ['norm_' + n for n in base_names])
np.save(run_dir / 'feat_names.npy', feat_names)

if (run_dir / 'Xs.npy').exists():
    Xs = np.load(run_dir / 'Xs.npy')
    ys = np.load(run_dir / 'ys.npy')
    ps = np.load(run_dir / 'ps.npy', allow_pickle=True)
else:
    rng = np.random.default_rng(0)
    Xs = []
    ys = [] 
    ps = [] 
    fs_ = []
    for s in tqdm(stems_dev, mininterval=60):
        Xf, yf = file_matrix(s)
        keep_mask = (yf == 1) | (rng.random(len(yf)) < NEG_FRAC)
        n_kept = int(keep_mask.sum())
        Xs.append(Xf[keep_mask])
        ys.append(yf[keep_mask])
        ps += [stem_to_pt[s]] * n_kept
        fs_ += [s] * n_kept
    Xs = np.concatenate(Xs)
    ys = np.concatenate(ys)
    ps = np.array(ps)
    np.save(run_dir / 'Xs.npy', Xs)
    np.save(run_dir / 'ys.npy', ys)
    np.save(run_dir / 'ps.npy', ps)
    np.save(run_dir / 'fs.npy', np.array(fs_))

def rf(ratio):
    return RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=5, max_features='sqrt',
        class_weight={0: 1, 1: np.sqrt(ratio)}, n_jobs=-1, random_state=0)

def predict_files(model, stems, store):
    for s in stems:
        Xf, _ = file_matrix(s)
        probs = model.predict_proba(Xf)[:, 1]
        store[s] = probs.astype(np.float32)

def find_runs(preds):
    runs = []
    start = None
    for i in range(len(preds)):
        if preds[i] and start is None:
            start = i
        elif not preds[i] and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(preds)))
    return runs

# prevent divide by 0 err
def _div(a, b):
    if b > 0:
        return a / b
    else:
        return np.nan

def eval_all(stems, P, thr):
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    n_sz = 0
    n_det = 0
    true_alarms = 0
    false_alarms = 0
    n_free = 0
    n_free_clean = 0
    n_win = 0
    seg = int(SEG_S / HOP_S)
    for s in stems:
        truth = Y[s] == 1
        pred = P[s] >= thr
        n_win += len(truth)
        tp += (pred & truth).sum()
        fp += (pred & ~truth).sum()
        fn += (~pred & truth).sum()
        tn += (~pred & ~truth).sum()

        alarm = np.zeros(len(pred), bool)
        for a, b in find_runs(pred):
            if b - a >= MIN_RUN:
                alarm[a:b] = True
                if truth[a:b].any(): 
                    true_alarms += 1
                else: 
                    false_alarms += 1
        for a, b in find_runs(truth):
            n_sz += 1
            if alarm[a:b].any():
                n_det += 1
        for a in range(0, len(truth) - seg + 1, seg):
            if not truth[a:a + seg].any():
                n_free += 1
                if not alarm[a: a+seg].any():
                    n_free_clean += 1

    hours = n_win * HOP_S / 3600
    return {
        'win_sensitivity': _div(tp, tp + fn), 
        'win_specificity': _div(tn, tn + fp),
        'win_precision': _div(tp, tp + fp), 
        'win_accuracy': _div(tp + tn, tp + tn + fp + fn),
        'n_seizures': n_sz, 'n_detected': n_det, 
        'false_alarms': false_alarms,
        'fa_per_hr': false_alarms / hours,
        'event_sensitivity': _div(n_det, n_sz),
        'event_specificity': _div(n_free_clean, n_free),
        'event_precision': _div(true_alarms, true_alarms + false_alarms),
        'event_accuracy': _div(n_det + n_free_clean, n_sz + n_free),
    }

def pick_threshold(stems, P, budget):
    best = None 
    best_key = (-1, -1)
    for thr in np.arange(0.05, 1.0, 0.05):
        r = eval_all(stems, P, thr)
        if r['fa_per_hr'] <= budget:
            key = (r['event_sensitivity'], np.nan_to_num(r['event_precision']))
            if key > best_key:
                best = thr 
                best_key = key
    if best is None:
        return 0.95
    return float(best)

def pooled_auprc(stems, P):
    all_y = np.concatenate([Y[s] for s in stems])
    all_p = np.concatenate([P[s] for s in stems])
    return average_precision_score(all_y, all_p)

P_oof = {} 
folds = {}
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)

for k, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(ys)), ys, ps)):
    held_pts = sorted(set(ps[test_idx]))
    folds[k] = held_pts
    fold_stems = []
    for s in stems_dev:
        if stem_to_pt[s] in held_pts:
            fold_stems.append(s)
    n_neg = (ys[train_idx] == 0).sum()
    n_pos = (ys[train_idx] == 1).sum()
    model = rf(n_neg/n_pos)
    model.fit(Xs[train_idx], ys[train_idx])
    predict_files(model, fold_stems, P_oof)

    fold_score = pooled_auprc(fold_stems, P_oof)
    del model

json.dump(folds, open(run_dir / 'cv_folds.json', 'w'))     
np.savez_compressed(run_dir / 'P_oof.npz', **P_oof)

cv_auprc = pooled_auprc(stems_dev, P_oof)
thr = pick_threshold(stems_dev, P_oof, FA_BUDGET)
cv_metrics = pd.Series(eval_all(stems_dev, P_oof, thr))
cv_metrics.to_csv(run_dir / 'cv_metrics.csv', header=['value'])
print(cv_metrics.round(3))

final = rf((ys == 0).sum() / (ys == 1).sum())
final.fit(Xs, ys)
joblib.dump(final, run_dir / 'rf_final.joblib', compress=3)

P_te = {}
predict_files(final, stems_te, P_te)
np.savez_compressed(run_dir / 'P_te.npz', **P_te)

te_auprc = pooled_auprc(stems_te, P_te)
test_metrics = pd.Series(eval_all(stems_te, P_te, thr))
test_metrics.to_csv(run_dir / 'test_metrics.csv', header=['value'])
print(test_metrics.round(3))

rows = []
for p in sorted(test_pts):
    pt_stems = []
    for s in stems_te:
        if stem_to_pt[s] == p:
            pt_stems.append(s)
    row = {'pt': p}
    row.update(eval_all(pt_stems, P_te, thr))
    rows.append(row)
per_pt = pd.DataFrame(rows)
per_pt.to_csv(run_dir / 'test_per_patient.csv', index=False)
print(per_pt.round(3).to_string(index=False))

json.dump({'threshold': thr, 'cv_auprc': cv_auprc, 'test_auprc': te_auprc,
           'WIN_S': WIN_S, 'HOP_S': HOP_S, 'MIN_RUN': MIN_RUN, 'NEG_FRAC': NEG_FRAC,
           'FA_BUDGET': FA_BUDGET, 'N_TREES': N_TREES, 'SEG_S': SEG_S,
           'low_freq': low_freq, 'high_freq': high_freq},
          open(run_dir / 'config_results.json', 'w'))
