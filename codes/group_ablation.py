import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from dependency.data_utils import output_dir

N_TREES = 100
run_dir = output_dir() / 'run_hop1'

Xs = np.load(run_dir / 'Xs.npy')
ys = np.load(run_dir / 'ys.npy')
ps = np.load(run_dir / 'ps.npy', allow_pickle=True)
names = np.load(run_dir / 'feat_names.npy', allow_pickle=True)
folds = json.load(open(run_dir / 'cv_folds.json'))

base_names = []
for n in names:
    if n.startswith('norm_'):
        base_names.append(n[5:])
    else:
        base_names.append(n)

group = np.array([n.split('/')[0] for n in base_names])
groups = sorted(set(group))

def rf(ratio):
    return RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=5, max_features='sqrt',
        class_weight={0: 1, 1: np.sqrt(ratio)}, n_jobs=-1, random_state=0)

def run(cols):
    oof = np.full(len(ys), np.nan)
    per_fold = []
    for k, held in folds.items():
        is_test = np.isin(ps, held)
        train_idx = np.where(~is_test)[0]
        test_idx = np.where(is_test)[0]
        y_train = ys[train_idx]
        n_neg = (y_train==0).sum()
        n_pos = (y_train==1).sum()
        
        model = rf(n_neg/n_pos)
        model.fit(Xs[np.ix_(train_idx, cols)], y_train)
        
        probs = model.predict_proba(Xs[np.ix_(test_idx, cols)])[:, 1]
        oof[test_idx] = probs
        per_fold.append(average_precision_score(ys[test_idx], oof[test_idx]))
    return per_fold, average_precision_score(ys, oof)

configs = []
configs.append(('all features', np.arange(Xs.shape[1])))

for g in groups:
    configs.append(('without ' + g, np.where(group != g)[0]))
    configs.append(('only ' + g, np.where(group == g)[0]))

rows = []
for name, cols in configs:
    per_fold, pooled = run(cols)
    print(name, pooled)
    row = {}
    row['config'] = name
    row['n_cols'] = len(cols)
    row['pooled_auprc'] = pooled
    row['mean_fold_auprc'] = np.mean(per_fold)
    row['sem'] = np.std(per_fold, ddof=1) / np.sqrt(len(per_fold))
    for i in range(len(per_fold)):
        row['fold' + str(i)] = per_fold[i]
    rows.append(row)
    
    pd.DataFrame(rows).to_csv(run_dir / 'group_ablation.csv', index=False)

res = pd.DataFrame(rows).set_index('config')
baseline = res.loc['all features', 'mean_fold_auprc']
res['change_vs_all'] = res['mean_fold_auprc'] - baseline
res.to_csv(run_dir / 'group_ablation.csv')
