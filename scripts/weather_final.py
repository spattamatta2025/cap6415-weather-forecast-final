# %% [markdown]
# # CAP6415 Weather: FINAL submission (one "Run all")
#
# Final model = 0.45 x feature model + 0.55 x CNN (run 3), chosen on 5-fold whole-scene validation (RMSE 0.472).
# 1. Computes the hand-made features (step 1, with its fixed histogram levels) and the dark-cloud features (step 1b)
#    for every tile, including the hidden test tiles once they are released.
# 2. Trains the feature model (LightGBM, Tweedie loss, 3 seeds) on all 40,000 training tiles.
# 3. Uses the five saved CNN run-3 models (Google Drive `weather_cnn_run3/`) to predict any test tiles they have not seen.
# 4. Blends, checks the file (10,993 rows, no gaps), and downloads it.
#
# Before running on the final day: put the released hidden test images (zip) in Google Drive `My Drive/weather_test_images/`.
# Runtime: about 20-25 min with a T4 GPU, about 45-60 min on CPU only (the CNN part is slower without a GPU).
# Without the hidden images it still runs and makes a PUBLIC-CHECK file (useful as a rehearsal).

# %%
# ---- Cell 1: settings ----
import os, sys, re, glob, json, time, zipfile, shutil, subprocess
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor

IN_COLAB = 'google.colab' in sys.modules
WORK = '/content' if IN_COLAB else os.path.abspath(os.environ.get('WORK', 'work'))
os.makedirs(WORK, exist_ok=True)
QUICK_TEST = os.environ.get('QUICK_TEST') == '1'          # only for Claude's offline check
CSV_DIR = os.path.join(WORK, 'competition_csv')
IMAGES_ZIP = os.path.join(WORK, 'images.zip')
IMAGES_DIR = os.path.join(WORK, 'images_raw')
CNN_DIR = '/content/drive/MyDrive/weather_cnn_run3' if IN_COLAB else os.path.join(WORK, 'weather_cnn_run3')
OUT_DIR = os.path.join(WORK, 'weather_final_output')
W_FEATURES, W_CNN = 0.45, 0.55
CNN_ARCH, CNN_SIZE, CNN_FOLDS, CNN_TTA = 'resnet34', 256, 5, 4
LGB_PARAMS = dict(objective='tweedie', tweedie_variance_power=1.2, learning_rate=0.02, num_leaves=31, min_data_in_leaf=50,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  num_threads=os.cpu_count() or 2)
LGB_ROUNDS, LGB_SEEDS = (900, [0, 1, 2]) if not QUICK_TEST else (30, [0])
if QUICK_TEST:
    CNN_ARCH, CNN_SIZE, CNN_TTA = 'resnet18', 64, 2      # matches the quick offline CNN test
for pkg, mod in [('lightgbm', 'lightgbm'), ('timm', 'timm')]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)
import lightgbm as lgb, torch, timm
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')

# %%
# ---- Cell 2: competition CSVs and all images ----
def find_csvs():
    hits = [h for h in glob.glob(os.path.join(WORK, '**', 'train.csv'), recursive=True) if '/drive/' not in h]
    return os.path.dirname(hits[0]) if hits else None
def unzip_competition_zips():
    for z in glob.glob(os.path.join(WORK, '*.zip')):
        if os.path.abspath(z) == IMAGES_ZIP:
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                if any(n.endswith('train.csv') for n in zf.namelist()):
                    zf.extractall(CSV_DIR)
        except zipfile.BadZipFile:
            pass
unzip_competition_zips()
csv_dir = find_csvs()
if csv_dir is None and IN_COLAB:
    from google.colab import files
    print('Choose cap6415-competition-weather-forecast-from-satellite-imager.zip (the small Kaggle zip).')
    for name, data in files.upload().items():
        open(os.path.join(WORK, name), 'wb').write(data)
    unzip_competition_zips()
    csv_dir = find_csvs()
assert csv_dir, 'train.csv not found: provide the Kaggle competition zip.'
train = pd.read_csv(os.path.join(csv_dir, 'train.csv'), encoding='utf-8-sig').rename(columns={'image': 'Image'})
test = pd.read_csv(os.path.join(csv_dir, 'test.csv'), encoding='utf-8-sig')[['Image']]

def big_zip(p):
    return os.path.exists(p) and os.path.getsize(p) > (1000 if QUICK_TEST else 100_000_000) and open(p, 'rb').read(2) == b'PK'
if not glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    if not big_zip(IMAGES_ZIP) and IN_COLAB:
        hits = [h for h in sorted(glob.glob('/content/drive/MyDrive/**/images*.zip', recursive=True), key=os.path.getsize, reverse=True) if big_zip(h)]
        assert hits, 'Put images.zip in My Drive and run again.'
        print('copying', hits[0]); shutil.copy(hits[0], IMAGES_ZIP)
    assert big_zip(IMAGES_ZIP), 'images.zip not found.'
    with zipfile.ZipFile(IMAGES_ZIP) as zf:
        zf.extractall(IMAGES_DIR)
extra_dirs = ['/content/drive/MyDrive/weather_test_images'] if IN_COLAB else [os.path.join(WORK, 'weather_test_images')]
for d in extra_dirs:
    for z in glob.glob(os.path.join(d, '*.zip')):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(IMAGES_DIR)
paths = {}
for p in glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    paths.setdefault(os.path.basename(p), p)
for d in extra_dirs:
    for p in glob.glob(os.path.join(d, '**', '*.png'), recursive=True):
        paths.setdefault(os.path.basename(p), p)
NAME_RE = re.compile(r'^(.+)_r(\d+)_c(\d+)\.png$')
test['hidden'] = test.Image.map(lambda s: not re.fullmatch(r'\d{14}', NAME_RE.match(s).group(1)))
test['found'] = test.Image.isin(paths)
if QUICK_TEST:
    train = train[train.Image.isin(paths)].reset_index(drop=True)
assert train.Image.isin(paths).all(), 'some training images are missing'
print(f'training tiles: {len(train)} | public test tiles found: {int((test.found & ~test.hidden).sum())} of {int((~test.hidden).sum())} '
      f'| HIDDEN test tiles found: {int((test.found & test.hidden).sum())} of {int(test.hidden.sum())}')

# %%
# ---- Cell 3: features for every tile (step 1 hand-made + step 1b dark-cloud) ----
EDGES = np.array([96.0, 114.0, 128.0, 139.0, 149.0, 156.0, 162.0, 167.0, 170.0, 174.0, 176.0, 179.0, 181.0, 183.0, 185.0, 187.0,
                  189.0, 191.0, 192.0, 193.0, 195.0, 197.0, 198.0, 200.0, 202.0, 203.0, 205.0, 208.0, 210.0, 213.0, 218.0])  # fixed in step 1
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
def step1_features(x):
    h, w = x.shape
    f = [x.mean(), x.std(), x.min(), x.max()] + list(np.percentile(x, PCTS))
    counts = np.bincount(np.searchsorted(EDGES, x.ravel(), side='right'), minlength=len(EDGES) + 1)
    f += list(counts / x.size)
    gy, gx = np.diff(x, axis=0), np.diff(x, axis=1)
    g = np.sqrt(gy[:, :-1] ** 2 + gx[:-1, :] ** 2)
    f += [g.mean(), g.std(), np.percentile(g, 90)]
    lap = x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    f += [np.abs(lap).mean()]
    ch0, cw0 = h // 4, w // 4
    centre = x[ch0:h - ch0, cw0:w - cw0]
    f += [centre.mean(), centre.std(), (x.sum() - centre.sum()) / max(x.size - centre.size, 1)]
    gh, gw = h // 8, w // 8
    f += list(x[:gh * 8, :gw * 8].reshape(8, gh, 8, gw).mean(axis=(1, 3)).ravel())
    return f
S1_COLS = (['c0_mean', 'c0_std', 'c0_min', 'c0_max'] + [f'c0_p{p}' for p in PCTS] + [f'c0_hist{i:02d}' for i in range(len(EDGES) + 1)] +
           ['c0_grad_mean', 'c0_grad_std', 'c0_grad_p90', 'c0_lap_absmean', 'c0_centre_mean', 'c0_centre_std', 'c0_border_mean'] +
           [f'c0_grid{i}_{j}' for i in range(8) for j in range(8)])

LEVELS = [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160, 180]
BLOB_LEVELS = [60, 80, 100, 120]
EIGHT = np.ones((3, 3), bool)
def blob_feats(x):
    f = []
    for t in BLOB_LEVELS:
        lab, n = ndimage.label(x < t, structure=EIGHT)
        if n == 0:
            f += [0.0, 0.0, 255.0, 0.0]; continue
        sizes = np.bincount(lab.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        f += [sizes.max() / x.size, float((sizes >= 16).sum()), float(x[lab == big].mean()), float((sizes >= 16).sum() and sizes[sizes >= 16].mean() / x.size)]
    return f
def block_feats(x, b):
    h, w = x.shape
    m = x[:h // b * b, :w // b * b].reshape(h // b, b, w // b, b).mean(axis=(1, 3)).ravel()
    s = np.sort(m); k = max(1, len(s) // 25)
    return [s[0], s[min(4, len(s) - 1)], s[:k].mean(), m.std()]
def texture_feats(x):
    gy, gx = np.gradient(x); g = np.hypot(gx, gy)
    dark10 = x <= np.percentile(x, 10); d100 = x < 100
    return [x[dark10].std(), g[dark10].mean(), g[d100].mean() if d100.any() else 0.0, float(d100.any() and x[d100].std())]
def dark_features(x):
    h, w = x.shape
    c = x[h // 4:h - h // 4, w // 4:w - w // 4]
    f = [(x < t).mean() for t in LEVELS] + [(c < t).mean() for t in LEVELS] + blob_feats(x)
    f += block_feats(x, max(2, h // 16)) + block_feats(x, max(2, h // 8))
    f += list(np.percentile(x, [0.1, 0.5, 2, 3])) + [c.min()] + list(np.percentile(c, [1, 5]))
    return f + texture_feats(x)
DK_COLS = ([f'dk_full_lt{t}' for t in LEVELS] + [f'dk_centre_lt{t}' for t in LEVELS] +
           [f'dk_blob{t}_{k}' for t in BLOB_LEVELS for k in ['largest', 'count', 'largest_mean', 'mean_size']] +
           [f'dk_blk16_{k}' for k in ['min', 'min5', 'darkest4pct', 'std']] + [f'dk_blk32_{k}' for k in ['min', 'min5', 'darkest4pct', 'std']] +
           ['dk_p0.1', 'dk_p0.5', 'dk_p2', 'dk_p3', 'dk_centre_min', 'dk_centre_p1', 'dk_centre_p5'] +
           ['dk_dark10_std', 'dk_dark10_grad', 'dk_lt100_grad', 'dk_lt100_std'])

def all_features(name):
    x = np.asarray(Image.open(paths[name]).convert('L'), dtype=np.float32)
    return np.asarray(step1_features(x) + dark_features(x), dtype=np.float32)

names = train.Image.tolist() + test.loc[test.found, 'Image'].tolist()
t0 = time.time()
FX = np.empty((len(names), len(S1_COLS) + len(DK_COLS)), dtype=np.float32)
with ThreadPoolExecutor(8) as ex:
    for i, f in enumerate(ex.map(all_features, names, chunksize=64)):
        FX[i] = f
        if i % 10000 == 0:
            el = time.time() - t0; print(f'  features: {i}/{len(names)} tiles, about {el / max(i, 1) * (len(names) - i) / 60:.0f} min left', flush=True)
assert np.isfinite(FX).all()
FEAT = pd.DataFrame(FX, columns=S1_COLS + DK_COLS, index=names)
print('features done in %.0f s' % (time.time() - t0))

# %%
# ---- Cell 4: feature model (scene context added; no tile position, no date, no tiles-per-scene count) ----
KEY = ['c0_mean', 'c0_std', 'c0_min', 'c0_p1', 'c0_p5', 'c0_p10', 'c0_p25', 'c0_p50',
       'c0_centre_mean', 'c0_grad_mean'] + [f'c0_hist{i:02d}' for i in range(6)]
def build(df):
    F = FEAT.loc[df['Image'], S1_COLS].reset_index(drop=True)
    scene = df['Image'].map(lambda s: NAME_RE.match(s).group(1)).reset_index(drop=True)
    g = pd.concat([F[KEY], scene.rename('scene')], axis=1).groupby('scene')
    parts = [F]
    for stat in ['mean', 'min', 'max']:
        agg = g[KEY].transform(stat); agg.columns = [f'scene_{stat}_{k}' for k in KEY]; parts.append(agg)
    F = pd.concat(parts, axis=1)
    for k in ['c0_mean', 'c0_p5', 'c0_hist00']:
        F[f'rel_{k}'] = F[k] - F[f'scene_mean_{k}']
    D = FEAT.loc[df['Image'], DK_COLS].reset_index(drop=True)
    return pd.concat([F, D], axis=1)
test_f = test[test.found].reset_index(drop=True)
Xtr, Xte = build(train), build(test_f)
y = train.rain_amount.values
t0 = time.time()
gbm = np.mean([lgb.train({**LGB_PARAMS, 'seed': s}, lgb.Dataset(Xtr, y), LGB_ROUNDS).predict(Xte) for s in LGB_SEEDS], axis=0)
print(f'feature model: {Xtr.shape[1]} features, trained in {time.time() - t0:.0f} s')

# %%
# ---- Cell 5: CNN run-3 predictions (saved models predict any test tile not predicted before) ----
DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available() else 'cpu')
print('CNN device:', DEVICE)
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model(CNN_ARCH, pretrained=False, in_chans=1, num_classes=0)
        self.head = torch.nn.Linear(self.body.num_features, 4)
    def forward(self, x):
        return self.head(self.body(x))
def read(name):
    im = Image.open(paths[name]).convert('L')
    if im.size != (CNN_SIZE, CNN_SIZE):
        im = im.resize((CNN_SIZE, CNN_SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)
first = np.stack([read(n) for n in train.Image.tolist()[:2000]])          # same normalisation as in training
PIX_MEAN, PIX_STD = float(first.mean()) / 255, float(first.std()) / 255
TTA = [lambda x: x, lambda x: x.flip(3), lambda x: x.flip(2), lambda x: torch.rot90(x, 2, (2, 3))][:CNN_TTA]
@torch.no_grad()
def cnn_predict(model, X):
    model.eval(); out = []
    for i in range(0, len(X), 64):
        x = (torch.from_numpy(X[i:i + 64]).to(DEVICE).float().unsqueeze(1) / 255.0 - PIX_MEAN) / PIX_STD
        acc = 0
        for t in TTA:
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                o = model(t(x)).float()
            acc = acc + torch.stack([torch.exp(o[:, 0].clamp(-12, 6)), torch.sigmoid(o[:, 1]), o[:, 2], o[:, 3]], 1)
        out.append((acc / len(TTA)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4), np.float32)
test_names = test_f.Image.tolist()
fold_amounts = []
for k in range(CNN_FOLDS):
    pk, ck = os.path.join(CNN_DIR, f'fold{k}_preds.npz'), os.path.join(CNN_DIR, f'fold{k}_{CNN_ARCH}.pt')
    assert os.path.exists(pk), f'missing {pk}: run weather_step2_cnn (run 3) first'
    res = dict(np.load(pk))
    old = dict(zip(list(res['test_names']), list(res['test'])))
    missing = [n for n in test_names if n not in old]
    if missing:
        assert os.path.exists(ck), f'missing {ck}'
        model = Net().to(DEVICE); model.load_state_dict(torch.load(ck, map_location=DEVICE))
        t0 = time.time()
        Xm = np.stack([read(n) for n in missing])
        for n, p in zip(missing, cnn_predict(model, Xm)):
            old[n] = p
        res['test_names'] = np.array(test_names); res['test'] = np.stack([old[n] for n in test_names])
        np.savez(pk, **res)
        print(f'  CNN fold {k}: predicted {len(missing)} new test tiles in {time.time() - t0:.0f} s')
    fold_amounts.append(np.array([old[n][0] for n in test_names]))
cnn = np.mean(fold_amounts, axis=0)
print('CNN predictions ready for', len(cnn), 'test tiles')

# %%
# ---- Cell 6: blend, check, save, download ----
# Safety cap: the hidden tiles come from a stormier area (some cloud tops colder than anything in training). The CNN's
# exponential output could overshoot on such unfamiliar inputs, so no model may predict more rain than the largest
# value ever observed in training (48.1). The feature model (trees) cannot exceed it anyway.
CAP = float(y.max())
n_capped = int((cnn > CAP).sum())
cnn_raw_max = float(cnn.max()) if len(cnn) else 0.0
cnn = np.minimum(cnn, CAP)
gbm = np.minimum(gbm, CAP)
test_f['Rain_amount'] = np.clip(W_FEATURES * gbm + W_CNN * cnn, 0, CAP)
sub = test[['Image']].merge(test_f[['Image', 'Rain_amount']], on='Image', how='left')
n_missing = int(sub.Rain_amount.isna().sum())
FINAL = n_missing == 0
if not FINAL:
    sub['Rain_amount'] = sub.Rain_amount.fillna(0.01)
assert len(sub) == len(test) == 10993 or QUICK_TEST, 'wrong number of rows'
assert (sub.Image.values == test.Image.values).all() and sub.Rain_amount.notna().all() and (sub.Rain_amount >= 0).all()
if os.path.isdir(OUT_DIR): shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)
fname = 'submission_FINAL.csv' if FINAL else 'submission_PUBLIC_CHECK_ONLY.csv'
sub.to_csv(os.path.join(OUT_DIR, fname), index=False, float_format='%.6f')
pd.DataFrame({'Image': test_names, 'feature_model': gbm, 'cnn_run3': cnn}).to_csv(os.path.join(OUT_DIR, 'parts.csv'), index=False, float_format='%.6f')
np.savez_compressed(os.path.join(OUT_DIR, 'diagnostics.npz'), names=np.array(names[:300]), X=FX[:300], cols=np.array(S1_COLS + DK_COLS))
hid = test_f.hidden.values
def stats(v):
    return dict(mean=round(float(v.mean()), 4), p90=round(float(np.percentile(v, 90)), 3), p99=round(float(np.percentile(v, 99)), 3), max=round(float(v.max()), 3)) if len(v) else None
checks = dict(cap=CAP, cnn_tiles_capped=n_capped, cnn_max_before_cap=round(cnn_raw_max, 3),
              hidden_feature_model=stats(gbm[hid]), hidden_cnn=stats(cnn[hid]), public_feature_model=stats(gbm[~hid]), public_cnn=stats(cnn[~hid]),
              hidden_corr_models=round(float(np.corrcoef(gbm[hid], cnn[hid])[0, 1]), 3) if hid.sum() > 2 else None)
summary = dict(final=FINAL, rows=len(sub), placeholders=n_missing, public_tiles=int((~hid).sum()), hidden_tiles=int(hid.sum()), checks=checks,
               public_mean=float(test_f.Rain_amount[~hid].mean()) if (~hid).any() else None,
               hidden_mean=float(test_f.Rain_amount[hid].mean()) if hid.any() else None,
               train_mean=float(y.mean()), weights=[W_FEATURES, W_CNN])
json.dump(summary, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=1)
print('\n==== SUMMARY ====\n' + json.dumps(summary, indent=1))
print('\n' + ('READY: this is the FINAL file (all 10,993 tiles predicted).' if FINAL else
              f'NOT FINAL: {n_missing} hidden tiles have no image yet, so they are placeholders. Public check only.'))
zp = shutil.make_archive(os.path.join(WORK, 'weather_final_output'), 'zip', OUT_DIR)
if IN_COLAB:
    os.makedirs('/content/drive/MyDrive/weather_final', exist_ok=True)
    shutil.copy(zp, '/content/drive/MyDrive/weather_final/')
    from google.colab import files
    files.download(zp)
print('output:', zp)
