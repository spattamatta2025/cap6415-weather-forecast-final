# %% [markdown]
# # CAP6415 Weather Forecast from Satellite Images: Step 1 (data check + image features)
#
# What this notebook does:
# 1. Gets the competition CSVs (upload the small Kaggle zip when asked).
# 2. Gets `images.zip` (tries the official SharePoint link first, then Google Drive, then asks you to upload).
# 3. Checks what is inside: image size, colour format, and which train / public-test / hidden-test images are present.
# 4. Computes hand-made image features for every tile (brightness statistics, histogram, texture, coarse 8x8 layout).
# 5. Packs the features plus ~40 example images into `weather_step1_output.zip` and downloads it.
#
# No GPU is needed. Runtime: about 10-20 minutes, most of it downloading and unzipping.

# %%
# ---- Cell 1: settings ----
import os, io, re, json, glob, zipfile, shutil, time, subprocess, sys
import numpy as np
import pandas as pd
from PIL import Image

WORK = '/content' if os.path.isdir('/content') else os.path.abspath('work')
os.makedirs(WORK, exist_ok=True)
SHAREPOINT_URL = ('https://fau-my.sharepoint.com/:u:/g/personal/vadzic_fau_edu1/'
                  'IQC50mgRGJxATr51FZWx5MijAdg8hQyJzaMrjnJSF_kHwNA?e=ar96U3')
IMAGES_ZIP = os.path.join(WORK, 'images.zip')
IMAGES_DIR = os.path.join(WORK, 'images_raw')
CSV_DIR = os.path.join(WORK, 'competition_csv')
OUT_DIR = os.path.join(WORK, 'weather_step1_output')
IN_COLAB = 'google.colab' in sys.modules
MIN_ZIP_BYTES = int(os.environ.get('MIN_ZIP_BYTES', 100_000_000))
print('working folder:', WORK, '| Colab:', IN_COLAB)

# %%
# ---- Cell 2: competition CSVs (train.csv, test.csv, sample-solution.csv) ----
def find_csvs():
    for root in [CSV_DIR, WORK]:
        hits = glob.glob(os.path.join(root, '**', 'train.csv'), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    return None

def unzip_competition_zips():
    for z in glob.glob(os.path.join(WORK, '*.zip')):
        if os.path.abspath(z) == IMAGES_ZIP:
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                if any(n.endswith('train.csv') for n in zf.namelist()):
                    zf.extractall(CSV_DIR)
                    print('unzipped competition CSVs from', os.path.basename(z))
        except zipfile.BadZipFile:
            pass

unzip_competition_zips()
csv_dir = find_csvs()
if csv_dir is None and IN_COLAB:
    from google.colab import files
    print('Please choose the small Kaggle competition zip (Data tab -> Download All, about 1 MB).')
    up = files.upload()
    for name, data in up.items():
        with open(os.path.join(WORK, name), 'wb') as f:
            f.write(data)
    unzip_competition_zips()
    csv_dir = find_csvs()
assert csv_dir is not None, 'Could not find train.csv. Upload the Kaggle competition zip and run this cell again.'

train = pd.read_csv(os.path.join(csv_dir, 'train.csv'), encoding='utf-8-sig')
test = pd.read_csv(os.path.join(csv_dir, 'test.csv'), encoding='utf-8-sig')
train = train.rename(columns={'image': 'Image'})
print('train rows:', len(train), '| test rows:', len(test))

NAME_RE = re.compile(r'^(.+)_r(\d+)_c(\d+)\.png$')
def is_hidden(name):
    m = NAME_RE.match(name)
    return m is not None and not re.fullmatch(r'\d{14}', m.group(1))
test['hidden'] = test['Image'].map(is_hidden)
print('test rows that look public:', int((~test.hidden).sum()), '| hidden-name rows:', int(test.hidden.sum()))

# %%
# ---- Cell 3: get images.zip ----
def looks_like_big_zip(path):
    if not os.path.exists(path) or os.path.getsize(path) < MIN_ZIP_BYTES:
        return False
    with open(path, 'rb') as f:
        return f.read(2) == b'PK'

def try_sharepoint():
    url = SHAREPOINT_URL + '&download=1'
    print('Trying the official SharePoint link ...')
    r = subprocess.run(['wget', '-q', '--show-progress', '-O', IMAGES_ZIP, url])
    ok = r.returncode == 0 and looks_like_big_zip(IMAGES_ZIP)
    if not ok and os.path.exists(IMAGES_ZIP):
        os.remove(IMAGES_ZIP)
    print('SharePoint download', 'worked' if ok else 'did not work (it may need your FAU sign-in)')
    return ok

def try_drive():
    if not IN_COLAB:
        return False
    from google.colab import drive
    drive.mount('/content/drive')
    hits = sorted(glob.glob('/content/drive/MyDrive/**/images*.zip', recursive=True),
                  key=os.path.getsize, reverse=True)
    for h in hits:
        if looks_like_big_zip(h):
            print('Copying from Google Drive:', h)
            shutil.copy(h, IMAGES_ZIP)
            return True
    print('No images zip (>100 MB) found in My Drive.')
    return False

if not looks_like_big_zip(IMAGES_ZIP):
    if not try_sharepoint():
        if not try_drive():
            raise SystemExit('Put images.zip (1.4 GB, from the SharePoint link on the Kaggle Data page) '
                             'in your Google Drive (My Drive), then run this cell again.')
print('images.zip size: %.2f GB' % (os.path.getsize(IMAGES_ZIP) / 1e9))

# %%
# ---- Cell 4: unzip and index every PNG ----
if not os.path.isdir(IMAGES_DIR) or not glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    t0 = time.time()
    with zipfile.ZipFile(IMAGES_ZIP) as zf:
        zf.extractall(IMAGES_DIR)
    print('unzipped in %.0f s' % (time.time() - t0))
paths = {}
for p in glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    paths.setdefault(os.path.basename(p), p)
print('PNG files found:', len(paths))

train['found'] = train['Image'].isin(paths)
test['found'] = test['Image'].isin(paths)
inventory = {
    'png_files': len(paths),
    'train_rows': len(train), 'train_found': int(train.found.sum()),
    'public_test_rows': int((~test.hidden).sum()), 'public_test_found': int(test[~test.hidden].found.sum()),
    'hidden_test_rows': int(test.hidden.sum()), 'hidden_test_found': int(test[test.hidden].found.sum()),
}
known = set(train['Image']) | set(test['Image'])
extra = [n for n in paths if n not in known]
inventory['pngs_not_in_any_csv'] = len(extra)
inventory['example_unlisted'] = extra[:10]

# %%
# ---- Cell 5: what do the images look like? ----
rng = np.random.default_rng(0)
all_names = sorted(paths)
probe = [all_names[i] for i in rng.choice(len(all_names), size=min(400, len(all_names)), replace=False)]

def load(name):
    im = Image.open(paths[name])
    mode = im.mode
    if mode == 'P':
        im = im.convert('RGBA' if 'transparency' in im.info else 'RGB')
    elif mode == 'LA':
        im = im.convert('L')
    a = np.asarray(im)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.shape[2] == 4 and a[:, :, 3].min() == a[:, :, 3].max():
        a = a[:, :, :3]          # drop a constant alpha channel
    return a.astype(np.float32), mode

modes, shapes, dtypes, vmin, vmax = {}, {}, {}, [], []
for n in probe:
    a, mode = load(n)
    raw = np.asarray(Image.open(paths[n]))
    modes[mode] = modes.get(mode, 0) + 1
    shapes[str(a.shape)] = shapes.get(str(a.shape), 0) + 1
    dtypes[str(raw.dtype)] = dtypes.get(str(raw.dtype), 0) + 1
    vmin.append(float(a.min())); vmax.append(float(a.max()))
inventory.update({'modes': modes, 'shapes': shapes, 'dtypes': dtypes,
                  'value_min': min(vmin), 'value_max': max(vmax)})
first, _ = load(probe[0])
N_CH = first.shape[2]
print(json.dumps(inventory, indent=1))
same_channels = all(load(n)[0].shape[2] == N_CH for n in probe[:100])
assert same_channels, 'Images have different channel counts; send the inventory above to Claude.'

# %%
# ---- Cell 6: fixed histogram edges per channel (equal-frequency bins from a sample) ----
N_BINS = 32
sample_px = [[] for _ in range(N_CH)]
for n in probe[:300]:
    a, _ = load(n)
    for ch in range(N_CH):
        sample_px[ch].append(a[:, :, ch].ravel()[::7])
EDGES = []
for ch in range(N_CH):
    v = np.concatenate(sample_px[ch])
    e = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    EDGES.append(e)
print('histogram edges per channel:', [len(e) for e in EDGES])

# %%
# ---- Cell 7: hand-made features for every image ----
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]

def channel_features(x, edges):
    h, w = x.shape
    f = [x.mean(), x.std(), x.min(), x.max()]
    f += list(np.percentile(x, PCTS))
    counts = np.bincount(np.searchsorted(edges, x.ravel(), side='right'), minlength=len(edges) + 1)
    f += list(counts / x.size)
    gy, gx = np.diff(x, axis=0), np.diff(x, axis=1)
    g = np.sqrt(gy[:, :-1] ** 2 + gx[:-1, :] ** 2)
    f += [g.mean(), g.std(), np.percentile(g, 90)]
    lap = x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    f += [np.abs(lap).mean()]
    ch0, cw0 = h // 4, w // 4
    centre = x[ch0:h - ch0, cw0:w - cw0]
    border_sum = x.sum() - centre.sum()
    f += [centre.mean(), centre.std(), border_sum / max(x.size - centre.size, 1)]
    gh, gw = h // 8, w // 8
    grid = x[:gh * 8, :gw * 8].reshape(8, gh, 8, gw).mean(axis=(1, 3))
    f += list(grid.ravel())
    return f

def feature_names(ch):
    names = ['mean', 'std', 'min', 'max'] + [f'p{p}' for p in PCTS]
    names += [f'hist{i:02d}' for i in range(len(EDGES[ch]) + 1)]
    names += ['grad_mean', 'grad_std', 'grad_p90', 'lap_absmean', 'centre_mean', 'centre_std', 'border_mean']
    names += [f'grid{i}_{j}' for i in range(8) for j in range(8)]
    return names

def image_features(name):
    try:
        a, _ = load(name)
        if a.shape[2] != N_CH:
            return None
        out = []
        for ch in range(N_CH):
            out += channel_features(a[:, :, ch], EDGES[ch])
        return np.asarray(out, dtype=np.float32)
    except Exception as e:  # unreadable file
        return None

wanted = sorted(set(train.loc[train.found, 'Image']) | set(test.loc[test.found, 'Image']))
print('images to process:', len(wanted))
t0 = time.time()
from concurrent.futures import ThreadPoolExecutor   # threads: works the same on Colab, macOS and Windows
with ThreadPoolExecutor(max_workers=8) as pool:
    feats = list(pool.map(image_features, wanted, chunksize=256))
bad = [n for n, f in zip(wanted, feats) if f is None]
good = [(n, f) for n, f in zip(wanted, feats) if f is not None]
print('features done in %.0f s | unreadable: %d' % (time.time() - t0, len(bad)))
names_ok = np.array([n for n, _ in good])
X = np.stack([f for _, f in good]).astype(np.float32)
cols = np.array([f'c{ch}_{n}' for ch in range(N_CH) for n in feature_names(ch)])
assert X.shape[1] == len(cols), (X.shape, len(cols))
inventory['unreadable'] = bad[:20]
inventory['n_unreadable'] = len(bad)
inventory['feature_count'] = int(X.shape[1])

# %%
# ---- Cell 8: example images + pack everything ----
if os.path.isdir(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(os.path.join(OUT_DIR, 'samples'))
edges_pad = np.full((N_CH, N_BINS), np.nan, dtype=np.float64)
for ch, e in enumerate(EDGES):
    edges_pad[ch, :len(e)] = e
np.savez_compressed(os.path.join(OUT_DIR, 'features.npz'), names=names_ok, X=X, cols=cols, edges=edges_pad)
tf = train[train.found].sort_values('rain_amount', ascending=False)
def pick(df, k):
    return df.sample(min(k, len(df)), random_state=0)['Image'].tolist()
picks = {
    'train_heaviest': tf.head(12)['Image'].tolist(),
    'train_medium': pick(tf[(tf.rain_amount > 0.05) & (tf.rain_amount < 0.5)], 6),
    'train_dry': pick(tf[tf.rain_amount == 0], 8),
    'test_public': test[test.found & ~test.hidden].head(6)['Image'].tolist(),
    'test_hidden': test[test.found & test.hidden].head(6)['Image'].tolist(),
}
for group, lst in picks.items():
    for n in lst:
        shutil.copy(paths[n], os.path.join(OUT_DIR, 'samples', f'{group}__{n}'))
inventory['samples'] = picks
with open(os.path.join(OUT_DIR, 'inventory.json'), 'w') as f:
    json.dump(inventory, f, indent=1)
zip_path = shutil.make_archive(os.path.join(WORK, 'weather_step1_output'), 'zip', OUT_DIR)
print('\n==== SUMMARY ====')
for k in ['png_files', 'train_found', 'public_test_found', 'hidden_test_found', 'n_unreadable',
          'modes', 'shapes', 'dtypes', 'feature_count']:
    print(f'{k}: {inventory[k]}')
print('output: %s (%.1f MB)' % (zip_path, os.path.getsize(zip_path) / 1e6))
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
