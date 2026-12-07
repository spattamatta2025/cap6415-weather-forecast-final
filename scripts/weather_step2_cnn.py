# %% [markdown]
# # CAP6415 Weather: Step 2 (CNN on the satellite tiles)
#
# Fine-tunes an ImageNet-pretrained CNN on the infrared tiles (see the runs below), 5 folds split by whole scenes
# (the same folds as the feature models), and predicts:
# - rain amount (main target, Tweedie loss: right for "mostly zero, sometimes huge" values)
# - three helper targets from train.csv: rain yes/no, rain coverage, rain rate (multi-task learning)
#
# Outputs `weather_step2_output.zip` (out-of-fold predictions for every training tile + test predictions).
# Fold models are saved to Google Drive, so if Colab disconnects, Run all again: finished folds are skipped.
#
# Needs a GPU: on Colab, Runtime -> Change runtime type -> T4 GPU (about 20-30 minutes).
# Also runs on a MacBook with Apple silicon (uses the Apple GPU; about 2 hours) as a plain script:
#   caffeinate -i python3 weather_step2_cnn.py --run 2
#
# Runs (each saves to its own folder, so they never overwrite each other):
#   run 1: ResNet-18, 160 px, 6 epochs (the first CNN, Colab T4 ~20 min)
#   run 2: ResNet-18, 224 px, 6 epochs, other seed (MacBook Apple GPU ~3.5-4 h)
#   run 3: ResNet-34, 256 px, 7 epochs, 4-way TTA (Colab T4 ~40-50 min)
# On Colab, set RUN_DEFAULT in the first cell; as a script, add --run N.

# %%
# ---- Cell 1: settings ----
import os, sys, re, glob, json, time, zipfile, shutil, subprocess, math
import numpy as np, pandas as pd
from PIL import Image

IN_COLAB = 'google.colab' in sys.modules
WORK = '/content' if IN_COLAB else os.path.abspath(os.environ.get('WORK', 'work'))
os.makedirs(WORK, exist_ok=True)
QUICK_TEST = os.environ.get('QUICK_TEST') == '1'     # only for Claude's offline check
RUN_DEFAULT = 1          # <- on Colab, change to 3 for the third CNN
RUN = int(sys.argv[sys.argv.index('--run') + 1]) if '--run' in sys.argv else int(os.environ.get('RUN', RUN_DEFAULT))
PRESETS = {
    1: dict(arch='resnet18', img_size=160, epochs=6, seed=42, tta=2),
    2: dict(arch='resnet18', img_size=224, epochs=6, seed=7, tta=2),
    3: dict(arch='resnet34', img_size=256, epochs=7, seed=11, tta=4),
}
assert RUN in PRESETS, f'unknown run {RUN}'
CFG = dict(pretrained=not QUICK_TEST, batch=64, lr=5e-4, wd=1e-4, tweedie_p=1.2, aux_weight=0.3, n_folds=5, run=RUN)
CFG.update(PRESETS[RUN])
if QUICK_TEST:
    CFG.update(arch='resnet18', epochs=1, batch=16, img_size=64, tta=2)
SUFFIX = '' if RUN == 1 else f'_run{RUN}'          # run 1 keeps the original folder/file names
SAVE_DIR = ('/content/drive/MyDrive/weather_cnn' if IN_COLAB else os.path.join(WORK, 'weather_cnn')) + SUFFIX
OUT_DIR = os.path.join(WORK, 'weather_step2_output' + SUFFIX)
CSV_DIR = os.path.join(WORK, 'competition_csv')
IMAGES_ZIP = os.path.join(WORK, 'images.zip')
IMAGES_DIR = os.path.join(WORK, 'images_raw')
print(f'CNN run {RUN}:', json.dumps(CFG))

# %%
# ---- Cell 2: GPU check, packages, Google Drive ----
try:
    import timm
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm'], check=True)
    import timm
import torch, torch.nn as nn, torch.nn.functional as F
def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available() and not QUICK_TEST:
        try:
            torch.ones(2, device='mps').sum().item()
            return 'mps'
        except Exception:
            pass
    return 'cpu'
DEVICE = pick_device()
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
os.makedirs(SAVE_DIR, exist_ok=True)
ALL_TRAINED = all(os.path.exists(os.path.join(SAVE_DIR, f'fold{k}_{CFG["arch"]}.pt')) for k in range(CFG['n_folds']))
if DEVICE == 'cpu' and not QUICK_TEST:
    if not ALL_TRAINED:
        raise SystemExit('No GPU found. On Colab: Runtime -> Change runtime type -> T4 GPU, then Run all again. '
                         'On a Mac, this needs Apple silicon (M1 or newer).')
    print('No GPU, but all fold models are saved: only new test images will be predicted (on the processor).')
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(Apple GPU)' if DEVICE == 'mps' else '')

# %%
# ---- Cell 3: competition CSVs (upload the small Kaggle zip if asked) ----
def find_csvs():
    hits = glob.glob(os.path.join(WORK, '**', 'train.csv'), recursive=True)
    hits = [h for h in hits if '/drive/' not in h]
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
assert csv_dir, 'train.csv not found: upload the Kaggle competition zip and run again.'
train = pd.read_csv(os.path.join(csv_dir, 'train.csv'), encoding='utf-8-sig').rename(columns={'image': 'Image'})
test = pd.read_csv(os.path.join(csv_dir, 'test.csv'), encoding='utf-8-sig')[['Image']]
print('train', len(train), 'test', len(test))

# %%
# ---- Cell 4: images (from Google Drive, same as step 1) ----
def big_zip(p):
    return os.path.exists(p) and os.path.getsize(p) > (1000 if QUICK_TEST else 100_000_000) and open(p, 'rb').read(2) == b'PK'
if not glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    if not big_zip(IMAGES_ZIP) and IN_COLAB:
        hits = sorted(glob.glob('/content/drive/MyDrive/**/images*.zip', recursive=True), key=os.path.getsize, reverse=True)
        hits = [h for h in hits if big_zip(h)]
        assert hits, 'Put images.zip in My Drive (see step 1) and run again.'
        print('copying', hits[0]); shutil.copy(hits[0], IMAGES_ZIP)
    with zipfile.ZipFile(IMAGES_ZIP) as zf:
        zf.extractall(IMAGES_DIR)
# Test images released near the deadline: any extra zip of PNGs placed in My Drive/weather_test_images/ or uploaded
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
test['found'] = test.Image.isin(paths)
if QUICK_TEST:
    train = train[train.Image.isin(paths)].reset_index(drop=True)
assert train.Image.isin(paths).all(), 'some training images are missing'
print('PNG files:', len(paths), '| test images available:', int(test.found.sum()), 'of', len(test))

# %%
# ---- Cell 5: load all images into memory (uint8, resized to the run's image size: 1.3-3.3 GB) ----
from concurrent.futures import ThreadPoolExecutor
S = CFG['img_size']
def read(name):
    im = Image.open(paths[name]).convert('L')
    if im.size != (S, S):
        im = im.resize((S, S), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)
def load_many(names):
    out = np.empty((len(names), S, S), dtype=np.uint8)
    with ThreadPoolExecutor(8) as ex:
        for i, a in enumerate(ex.map(read, names, chunksize=64)):
            out[i] = a
    return out
t0 = time.time()
X_train = load_many(train.Image.tolist())
test_names = test.loc[test.found, 'Image'].tolist()
X_test = load_many(test_names)
print('loaded in %.0f s:' % (time.time() - t0), X_train.shape, X_test.shape)

# %%
# ---- Cell 6: targets and folds (identical scene folds to the feature models) ----
NAME_RE = re.compile(r'^(.+)_r(\d+)_c(\d+)\.png$')
train['scene'] = train.Image.map(lambda s: NAME_RE.match(s).group(1))
scenes = train.scene.unique()
fold_of = dict(zip(scenes, np.random.default_rng(0).integers(0, 5, len(scenes))))
train['fold'] = train.scene.map(fold_of)
Y = np.stack([
    train.rain_amount.values,                          # main target
    train.rain.values.astype(float),                   # helper: rain yes/no
    np.log1p(train.rain_coverage_pct.values),          # helper: coverage
    np.log1p(100 * train.rainfall_rate_mm_h.values),   # helper: rate
], 1).astype(np.float32)
AUX_MEAN, AUX_STD = Y[:, 2:].mean(0), Y[:, 2:].std(0) + 1e-6
Y[:, 2:] = (Y[:, 2:] - AUX_MEAN) / AUX_STD
PIX_MEAN, PIX_STD = float(X_train[:2000].mean()) / 255, float(X_train[:2000].std()) / 255
print('folds:', train.fold.value_counts().sort_index().tolist())

# %%
# ---- Cell 7: model, loss, augmentation ----
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model(CFG['arch'], pretrained=CFG['pretrained'], in_chans=1, num_classes=0)
        self.head = nn.Linear(self.body.num_features, 4)   # [log rain amount, rain logit, coverage, rate]
    def forward(self, x):
        return self.head(self.body(x))

def tweedie_loss(log_mu, y, p):
    log_mu = log_mu.clamp(-12, 6)
    return (-y * torch.exp(log_mu * (1 - p)) / (1 - p) + torch.exp(log_mu * (2 - p)) / (2 - p)).mean()

def total_loss(out, y):
    main = tweedie_loss(out[:, 0], y[:, 0], CFG['tweedie_p'])
    aux = F.binary_cross_entropy_with_logits(out[:, 1], y[:, 1]) + F.mse_loss(out[:, 2], y[:, 2]) + F.mse_loss(out[:, 3], y[:, 3])
    return main + CFG['aux_weight'] * aux

def to_tensor(batch_u8, train_mode):
    x = torch.from_numpy(batch_u8).to(DEVICE, non_blocking=True).float().unsqueeze(1) / 255.0
    if train_mode:
        if torch.rand(1).item() < 0.5: x = x.flip(3)
        if torch.rand(1).item() < 0.5: x = x.flip(2)
        k = int(torch.randint(0, 4, (1,)).item()); x = torch.rot90(x, k, (2, 3))
        b = x.shape[0]   # small brightness/contrast changes: helps with a new area's surface temperatures
        x = (x - 0.5) * (1 + 0.1 * (torch.rand(b, 1, 1, 1, device=DEVICE) - 0.5)) + 0.5 + 0.04 * (torch.rand(b, 1, 1, 1, device=DEVICE) - 0.5)
    return (x - PIX_MEAN) / PIX_STD

TTA = [lambda x: x, lambda x: x.flip(3), lambda x: x.flip(2), lambda x: torch.rot90(x, 2, (2, 3))][:CFG['tta']]

@torch.no_grad()
def predict(model, X):
    model.eval(); res = []
    for i in range(0, len(X), CFG['batch'] * 2):
        x = to_tensor(X[i:i + CFG['batch'] * 2], False)
        acc = 0
        for t in TTA:
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                o = model(t(x)).float()
            acc = acc + torch.stack([torch.exp(o[:, 0].clamp(-12, 6)), torch.sigmoid(o[:, 1]), o[:, 2], o[:, 3]], 1)
        res.append((acc / len(TTA)).cpu().numpy())
    out = np.concatenate(res)
    out[:, 2:] = out[:, 2:] * AUX_STD + AUX_MEAN
    return out

# %%
# ---- Cell 8: train 5 folds (skips folds already saved in Drive) ----
def run_fold(k):
    ck = os.path.join(SAVE_DIR, f'fold{k}_{CFG["arch"]}.pt'); pk = os.path.join(SAVE_DIR, f'fold{k}_preds.npz')
    if os.path.exists(pk) and not QUICK_TEST:
        res = dict(np.load(pk))
        if list(res['test_names']) == test_names:
            print(f'fold {k}: already done, loading'); return res
        if os.path.exists(ck):   # new test images (e.g. released near the deadline): predict only those with the saved model
            old = dict(zip(list(res['test_names']), list(res['test'])))
            new_idx = [i for i, n in enumerate(test_names) if n not in old]
            model = Net().to(DEVICE); model.load_state_dict(torch.load(ck, map_location=DEVICE))
            t0 = time.time()
            new_pred = predict(model, X_test[new_idx]) if new_idx else np.zeros((0, 4), np.float32)
            got = dict(zip([test_names[i] for i in new_idx], list(new_pred)))
            res['test'] = np.stack([old[n] if n in old else got[n] for n in test_names]) if test_names else np.zeros((0, 4))
            res['test_names'] = np.array(test_names)
            np.savez(pk, **res)
            print(f'fold {k}: saved model predicted {len(new_idx)} new test images in {time.time() - t0:.0f}s'); return res
    torch.manual_seed(CFG['seed'] + k); np.random.seed(CFG['seed'] + k)
    tr_idx = np.where(train.fold.values != k)[0]; va_idx = np.where(train.fold.values == k)[0]
    if QUICK_TEST: tr_idx = tr_idx[:64]
    model = Net().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    steps = CFG['epochs'] * math.ceil(len(tr_idx) / CFG['batch'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG['lr'], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler('cuda') if DEVICE == 'cuda' else None
    Yt = torch.from_numpy(Y).to(DEVICE)
    t0 = time.time()
    for ep in range(CFG['epochs']):
        model.train(); perm = np.random.permutation(tr_idx); run = 0.0
        for i in range(0, len(perm), CFG['batch']):
            idx = np.sort(perm[i:i + CFG['batch']])
            x = to_tensor(X_train[idx], True); yb = Yt[torch.from_numpy(idx).to(DEVICE)]
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                out = model(x)
            loss = total_loss(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            sched.step()
            run += loss.item() * len(idx)
        pv = predict(model, X_train[va_idx[:3000]])
        r = np.sqrt(np.mean((pv[:, 0] - Y[va_idx[:3000], 0]) ** 2))
        el = time.time() - t0; left_fold = el / (ep + 1) * (CFG['epochs'] - ep - 1)
        left_all = left_fold + el / (ep + 1) * CFG['epochs'] * (CFG['n_folds'] - k - 1)
        print(f'fold {k + 1}/{CFG["n_folds"]} epoch {ep + 1}/{CFG["epochs"]}: train loss {run / len(perm):.4f} | '
              f'val RMSE (3000 tiles) {r:.4f} | {el / 60:.0f} min so far, about {left_all / 60:.0f} min left in total', flush=True)
    oof = predict(model, X_train[va_idx]); tst = predict(model, X_test) if len(X_test) else np.zeros((0, 4))
    if not QUICK_TEST:
        torch.save(model.state_dict(), ck)
    res = dict(va_idx=va_idx, oof=oof, test=tst, test_names=np.array(test_names))
    np.savez(pk, **res)
    print(f'fold {k} done: val RMSE {np.sqrt(np.mean((oof[:, 0] - Y[va_idx, 0]) ** 2)):.4f}')
    return res

folds = [run_fold(k) for k in range(CFG['n_folds'])]

# %%
# ---- Cell 9: collect predictions and download ----
COLS = ['cnn_amount', 'cnn_rain_prob', 'cnn_log_coverage', 'cnn_log_rate']
oof = np.full((len(train), 4), np.nan, dtype=np.float32)
for r in folds:
    oof[r['va_idx']] = r['oof']
assert not np.isnan(oof).any() or QUICK_TEST
same_test = all(list(r['test_names']) == test_names for r in folds)
assert same_test, 'test images changed between folds: delete the fold*_preds.npz files in Drive/weather_cnn and run again'
tst = np.mean([r['test'] for r in folds], 0)
if os.path.isdir(OUT_DIR): shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)
pd.concat([train[['Image']], pd.DataFrame(oof, columns=COLS)], axis=1).to_csv(os.path.join(OUT_DIR, 'cnn_oof.csv'), index=False)
pd.concat([pd.DataFrame({'Image': test_names}), pd.DataFrame(tst, columns=COLS)], axis=1).to_csv(os.path.join(OUT_DIR, 'cnn_test.csv'), index=False)
ok = ~np.isnan(oof[:, 0])
summary = dict(cfg=CFG, oof_rmse=float(np.sqrt(np.mean((oof[ok, 0] - train.rain_amount.values[ok]) ** 2))),
               const_rmse=float(train.rain_amount.std()), test_images=len(test_names))
json.dump(summary, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=1)
print('\n==== SUMMARY ====\n' + json.dumps(summary, indent=1))
zp = shutil.make_archive(os.path.join(WORK, 'weather_step2_output' + SUFFIX), 'zip', OUT_DIR)
print('output:', zp, '%.1f MB' % (os.path.getsize(zp) / 1e6))
if IN_COLAB:
    from google.colab import files
    files.download(zp)
