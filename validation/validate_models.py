"""Reproduce every validation number in the README from the saved outputs.

Inputs (default paths are relative to the repository root; override with arguments):
  data/train.csv                                       Kaggle training CSV
  outputs/weather_step1_output/features.npz            step 1 hand-made features
  outputs/weather_step1b_output/dark_features.npz      step 1b dark-cloud features
  outputs/weather_step2_output/cnn_oof.csv             CNN run 1 out-of-fold predictions
  outputs/weather_step2_output_run3/cnn_oof.csv        CNN run 3 out-of-fold predictions

Usage:  python validation/validate_models.py            (about 10-15 minutes on a laptop CPU)
Writes: results/validation_results.json
"""
import argparse, json, re, time
import numpy as np, pandas as pd
import lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument('--train', default='data/train.csv')
ap.add_argument('--step1', default='outputs/weather_step1_output/features.npz')
ap.add_argument('--dark', default='outputs/weather_step1b_output/dark_features.npz')
ap.add_argument('--cnn1', default='outputs/weather_step2_output/cnn_oof.csv')
ap.add_argument('--cnn3', default='outputs/weather_step2_output_run3/cnn_oof.csv')
ap.add_argument('--out', default='results/validation_results.json')
ap.add_argument('--threads', type=int, default=0)
args = ap.parse_args()

tr = pd.read_csv(args.train, encoding='utf-8-sig').rename(columns={'image': 'Image'})
NAME_RE = re.compile(r'^(.+)_r(\d+)_c(\d+)\.png$')
parts = tr.Image.map(lambda s: NAME_RE.match(s).groups())
tr['scene'] = [p[0] for p in parts]; tr['c'] = [int(p[2]) for p in parts]
tr['time'] = tr.scene.map(lambda s: pd.Timestamp(int(s[:4]), 1, 1) + pd.Timedelta(days=int(s[4:7]) - 1, hours=int(s[7:9]), minutes=int(s[9:11])))
y = tr.rain_amount.values

# ---- validation schemes (identical to the notebooks) ----
scenes = tr.scene.unique()
tr['fold'] = tr.scene.map(dict(zip(scenes, np.random.default_rng(0).integers(0, 5, len(scenes)))))
late = (tr.time >= pd.Timestamp('2026-05-01')).values          # check 2: train before May 2026, test May-June 2026
west, east = (tr.c <= 1280).values, (tr.c >= 1536).values      # check 3: unseen columns (256-px gap) AND unseen scenes
rmse = lambda p, t: float(np.sqrt(np.mean((p - t) ** 2)))

# ---- features ----
d = np.load(args.step1, allow_pickle=False)
S1 = pd.DataFrame(d['X'].astype(np.float32), columns=d['cols'], index=d['names']).loc[tr.Image].reset_index(drop=True)
dk = np.load(args.dark, allow_pickle=False)
DK = pd.DataFrame(dk['X'].astype(np.float32), columns=dk['cols'], index=dk['names']).loc[tr.Image].reset_index(drop=True)
KEY = ['c0_mean', 'c0_std', 'c0_min', 'c0_p1', 'c0_p5', 'c0_p10', 'c0_p25', 'c0_p50', 'c0_centre_mean', 'c0_grad_mean'] + [f'c0_hist{i:02d}' for i in range(6)]
g = pd.concat([S1[KEY], tr[['scene']]], axis=1).groupby('scene')
X = [S1]
for stat in ['mean', 'min', 'max']:
    a = g[KEY].transform(stat); a.columns = [f'scene_{stat}_{k}' for k in KEY]; X.append(a)
X = pd.concat(X + [DK], axis=1)
X['scene_tiles'] = g[KEY[0]].transform('size').values
for k in ['c0_mean', 'c0_p5', 'c0_hist00']:
    X[f'rel_{k}'] = X[k] - X[f'scene_mean_{k}']
tile = list(S1.columns); scene = [c for c in X.columns if c.startswith(('scene_', 'rel_'))]; dark = list(DK.columns)
SETS = {
    'A: hand features + scene context': tile + scene,
    "A': A + dark-cloud features": tile + scene + dark,
    "A' without tiles-per-scene (final feature model)": [c for c in tile + scene + dark if c != 'scene_tiles'],
}
P = dict(objective='tweedie', tweedie_variance_power=1.2, learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
if args.threads: P['num_threads'] = args.threads
ROUNDS = 600
def fit(cols, a, b):
    return lgb.train(P, lgb.Dataset(X.loc[a, cols], y[a]), ROUNDS).predict(X.loc[b, cols])

def three_checks(cols):
    oof = np.zeros(len(tr))
    for k in range(5):
        a, b = (tr.fold != k).values, (tr.fold == k).values
        oof[b] = fit(cols, a, b)
    p_late = fit(cols, ~late, late)
    area = np.full(len(tr), np.nan)
    for a_side, b_side in [(west, east), (east, west)]:
        for k in range(5):
            a = a_side & (tr.fold != k).values; b = b_side & (tr.fold == k).values
            area[b] = fit(cols, a, b)
    m = west | east
    return oof, {'scene_cv': rmse(oof, y), 'last_2_months': rmse(p_late, y[late]), 'unseen_columns': rmse(area[m], y[m]),
                 'may_june_tiles_of_scene_cv': rmse(oof[late], y[late])}

idx_of = pd.Series(np.arange(len(tr))).groupby(tr.scene.values).apply(np.array)
us = idx_of.index.values
def bootstrap(p, q, n=300):
    rng = np.random.default_rng(1); dd = []
    for _ in range(n):
        pick = np.concatenate(idx_of.loc[rng.choice(us, len(us))].values)
        dd.append(rmse(p[pick], y[pick]) - rmse(q[pick], y[pick]))
    return {'mean': float(np.mean(dd)), 'p05': float(np.percentile(dd, 5)), 'p95': float(np.percentile(dd, 95))}

res = {'constant (training mean)': {'scene_cv': rmse(np.full(len(y), y.mean()), y), 'last_2_months': rmse(np.full(late.sum(), y.mean()), y[late]),
                                    'unseen_columns': rmse(np.full((west | east).sum(), y.mean()), y[west | east])}}
oofs = {}
t0 = time.time()
for name, cols in SETS.items():
    oofs[name], res[name] = three_checks(cols)
    print(f'{name:50s} ' + '  '.join(f'{k}={v:.4f}' for k, v in res[name].items()), f'({time.time() - t0:.0f}s)', flush=True)
c1 = pd.read_csv(args.cnn1); c3 = pd.read_csv(args.cnn3)
assert (c1.Image.values == tr.Image.values).all() and (c3.Image.values == tr.Image.values).all()
c1, c3 = c1.cnn_amount.values, c3.cnn_amount.values
A, Ap, Af = oofs['A: hand features + scene context'], oofs["A': A + dark-cloud features"], oofs["A' without tiles-per-scene (final feature model)"]
blends = {
    'CNN run 1 alone (ResNet-18, 160 px)': c1,
    'CNN run 3 alone (ResNet-34, 256 px)': c3,
    'v2: 0.6 A + 0.4 CNN run 1': 0.6 * A + 0.4 * c1,
    'v3: 0.45 A\' + 0.55 CNN run 3': 0.45 * Ap + 0.55 * c3,
    'FINAL: 0.45 A\' (no tiles-per-scene) + 0.55 CNN run 3': 0.45 * Af + 0.55 * c3,
}
for name, p in blends.items():
    res[name] = {'scene_cv': rmse(p, y), 'may_june_tiles_of_scene_cv': rmse(p[late], y[late])}
    print(f'{name:50s} scene_cv={res[name]["scene_cv"]:.4f}  may_june_tiles={res[name]["may_june_tiles_of_scene_cv"]:.4f}')
# blend-weight grid for the final model
grid = []
for w in np.round(np.arange(0, 1.01, 0.05), 2):
    p = w * Af + (1 - w) * c3
    grid.append({'w_features': float(w), 'scene_cv': rmse(p, y), 'may_june': rmse(p[late], y[late])})
res['blend_weight_grid_final'] = grid
res['bootstrap'] = {
    "A' - A (scene CV)": bootstrap(Ap, A),
    'FINAL - v2 (scene CV)': bootstrap(blends['FINAL: 0.45 A\' (no tiles-per-scene) + 0.55 CNN run 3'], blends['v2: 0.6 A + 0.4 CNN run 1']),
    "A' without tiles-per-scene - A'": bootstrap(Af, Ap),
}
for k, v in res['bootstrap'].items():
    print(f'bootstrap {k}: {v["mean"]:+.4f} (90% range {v["p05"]:+.4f} to {v["p95"]:+.4f})')
import os
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
json.dump(res, open(args.out, 'w'), indent=1)
print('saved', args.out)
