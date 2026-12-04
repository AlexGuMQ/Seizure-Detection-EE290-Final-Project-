import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from dependency.data_utils import output_dir

N_TREES = 100       
N_REPEATS = 3       
TOP_K = 10          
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
        
ftype_list = []
for n in base_names:
    parts = n.split('/')
    ftype_list.append(parts[0] + '/' + parts[1])
ftype = np.array(ftype_list)

types = sorted(set(ftype))
cols_of = {}
for t in types:
    cols_of[t] = np.where(ftype == t)[0]
    
def rf(ratio):
    return RandomForestClassifier(
        n_estimators=N_TREES, min_samples_leaf=5, max_features='sqrt',
        class_weight={0: 1, 1: np.sqrt(ratio)}, n_jobs=-1, random_state=0)

def split(held):
    is_test = np.isin(ps, held)
    return ~is_test, is_test

rng = np.random.default_rng(0)
oof_full = np.full(len(ys), np.nan)
fold_base = []
perm = {}

for k, held in folds.items():
    train_mask, test_mask = split(held)
    y_train = ys[train_mask]
    y_test = ys[test_mask]

    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    model = rf(n_neg / n_pos)
    model.fit(Xs[train_mask], y_train)

    X_test = Xs[test_mask]
    probs = model.predict_proba(X_test)[:, 1]
    oof_full[test_mask] = probs

    base_score = average_precision_score(y_test, probs)
    fold_base.append(base_score)

    X_perm = X_test.copy()
    for t in types:
        c = cols_of[t]
        drops = []
        for rep in range(N_REPEATS):
            order = rng.permutation(len(X_test))
            block = X_test[:, c]
            X_perm[:, c] = block[order]
            shuffled_probs = model.predict_proba(X_perm)[:, 1]
            shuffled_score = average_precision_score(y_test, shuffled_probs)
            drops.append(base_score - shuffled_score)
        X_perm[:, c] = X_test[:, c]

        if t not in perm:
            perm[t] = []
        perm[t].append(np.mean(drops))
        
perm_df = pd.DataFrame(perm, index=list(folds)).T 
perm_df.columns = [f'fold{k}' for k in perm_df.columns]
perm_df['mean'] = perm_df.filter(like='fold').mean(axis=1)
perm_df['sem'] = perm_df.filter(like='fold').std(axis=1, ddof=1) / np.sqrt(len(folds))
perm_df = perm_df.sort_values('mean', ascending=False)
perm_df.to_csv(run_dir / 'perm_importance.csv')

base_pooled = average_precision_score(ys, oof_full)
print(perm_df[['mean', 'sem']].head(15).round(4))

top = list(perm_df.index[:TOP_K])
drop_rows = []

for t in top:
    keep_mask = np.ones(Xs.shape[1], dtype=bool)
    keep_mask[cols_of[t]] = False
    keep_cols = np.where(keep_mask)[0]
    oof = np.full(len(ys), np.nan)

    for k, held in folds.items():
        train_mask, test_mask = split(held)
        y_train = ys[train_mask]
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]

        n_neg = (y_train == 0).sum()
        n_pos = (y_train == 1).sum()
        model = rf(n_neg / n_pos)
        model.fit(Xs[np.ix_(train_idx, keep_cols)], y_train)

        probs = model.predict_proba(Xs[np.ix_(test_idx, keep_cols)])[:, 1]
        oof[test_mask] = probs

    pooled = average_precision_score(ys, oof)

    row = {}
    row['feature'] = t
    row['auprc_without'] = pooled
    row['drop'] = base_pooled - pooled
    drop_rows.append(row)

    pd.DataFrame(drop_rows).to_csv(run_dir / 'drop_one.csv', index=False)

drop_df = pd.DataFrame(drop_rows)
