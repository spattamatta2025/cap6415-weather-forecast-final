# %% [markdown]
# # CAP6415 Weather: Step 1b (dark-cloud features)
#
# Heavy rain comes from thick, very cold cloud tops, which are the darkest pixels in these infrared tiles
# (the tile minimum alone has Spearman -0.85 with rain). This step measures the dark parts precisely:
# - fraction of pixels darker than fixed brightness levels (whole tile and the central 128x128),
# - dark "blobs" (connected dark regions): size of the largest one, how many there are, how dark it is,
# - the darkest 16- and 32-pixel blocks, very low percentiles, and the texture inside the darkest areas.
#
# Fixed levels (no data-dependent settings), so the hidden test tiles get exactly the same treatment later.
# Runs on a normal CPU in about 5-10 minutes. On a Mac:  python3 weather_step1b_dark_features.py
# Output: weather_step1b_output.zip (about 10 MB).

# %%
import os, sys, re, glob, json, time, zipfile, shutil
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor

IN_COLAB = 'google.colab' in sys.modules
WORK = '/content' if IN_COLAB else os.path.abspath(os.environ.get('WORK', 'work'))
os.makedirs(WORK, exist_ok=True)
QUICK_TEST = os.environ.get('QUICK_TEST') == '1'
CSV_DIR = os.path.join(WORK, 'competition_csv')
IMAGES_ZIP = os.path.join(WORK, 'images.zip')
IMAGES_DIR = os.path.join(WORK, 'images_raw')
OUT_DIR = os.path.join(WORK, 'weather_step1b_output')
LEVELS = [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 160, 180]
BLOB_LEVELS = [60, 80, 100, 120]
print('working folder:', WORK)

# %%
# ---- competition CSVs and images (same logic as the other steps) ----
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
assert csv_dir, 'train.csv not found: put the Kaggle competition zip in the work folder and run again.'
train = pd.read_csv(os.path.join(csv_dir, 'train.csv'), encoding='utf-8-sig').rename(columns={'image': 'Image'})
test = pd.read_csv(os.path.join(csv_dir, 'test.csv'), encoding='utf-8-sig')[['Image']]

def big_zip(p):
    return os.path.exists(p) and os.path.getsize(p) > (1000 if QUICK_TEST else 100_000_000) and open(p, 'rb').read(2) == b'PK'
if not glob.glob(os.path.join(IMAGES_DIR, '**', '*.png'), recursive=True):
    if not big_zip(IMAGES_ZIP) and IN_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
        hits = [h for h in sorted(glob.glob('/content/drive/MyDrive/**/images*.zip', recursive=True), key=os.path.getsize, reverse=True) if big_zip(h)]
        assert hits, 'Put images.zip in My Drive and run again.'
        shutil.copy(hits[0], IMAGES_ZIP)
    assert big_zip(IMAGES_ZIP), 'images.zip not found in the work folder.'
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
names = [n for n in pd.concat([train.Image, test.Image]).tolist() if n in paths]
print('tiles to process:', len(names), '(train', int(train.Image.isin(paths).sum()), '| test', int(test.Image.isin(paths).sum()), 'of', len(test), ')')

# %%
# ---- the features ----
EIGHT = np.ones((3, 3), bool)
def region_feats(x):
    f = [(x < t).mean() for t in LEVELS]
    return f

def blob_feats(x):
    f = []
    for t in BLOB_LEVELS:
        lab, n = ndimage.label(x < t, structure=EIGHT)
        if n == 0:
            f += [0.0, 0.0, 255.0, 0.0]
            continue
        sizes = np.bincount(lab.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        f += [sizes.max() / x.size, float((sizes >= 16).sum()), float(x[lab == big].mean()), float((sizes >= 16).sum() and sizes[sizes >= 16].mean() / x.size)]
    return f

def block_feats(x, b):
    h, w = x.shape
    m = x[:h // b * b, :w // b * b].reshape(h // b, b, w // b, b).mean(axis=(1, 3)).ravel()
    s = np.sort(m)
    k = max(1, len(s) // 25)
    return [s[0], s[min(4, len(s) - 1)], s[:k].mean(), m.std()]

def texture_feats(x):
    gy, gx = np.gradient(x)
    g = np.hypot(gx, gy)
    q10 = np.percentile(x, 10)
    dark10 = x <= q10
    d100 = x < 100
    return [x[dark10].std(), g[dark10].mean(), g[d100].mean() if d100.any() else 0.0, float(d100.any() and x[d100].std())]

def feats(name):
    x = np.asarray(Image.open(paths[name]).convert('L'), dtype=np.float32)
    h, w = x.shape
    c = x[h // 4:h - h // 4, w // 4:w - w // 4]
    f = region_feats(x) + region_feats(c) + blob_feats(x)
    f += block_feats(x, max(2, h // 16)) + block_feats(x, max(2, h // 8))
    f += list(np.percentile(x, [0.1, 0.5, 2, 3])) + [c.min()] + list(np.percentile(c, [1, 5]))
    f += texture_feats(x)
    return np.asarray(f, dtype=np.float32)

COLS = ([f'dk_full_lt{t}' for t in LEVELS] + [f'dk_centre_lt{t}' for t in LEVELS] +
        [f'dk_blob{t}_{k}' for t in BLOB_LEVELS for k in ['largest', 'count', 'largest_mean', 'mean_size']] +
        [f'dk_blk16_{k}' for k in ['min', 'min5', 'darkest4pct', 'std']] + [f'dk_blk32_{k}' for k in ['min', 'min5', 'darkest4pct', 'std']] +
        ['dk_p0.1', 'dk_p0.5', 'dk_p2', 'dk_p3', 'dk_centre_min', 'dk_centre_p1', 'dk_centre_p5'] +
        ['dk_dark10_std', 'dk_dark10_grad', 'dk_lt100_grad', 'dk_lt100_std'])

t0 = time.time()
out = np.empty((len(names), len(COLS)), dtype=np.float32)
with ThreadPoolExecutor(8) as ex:
    for i, f in enumerate(ex.map(feats, names, chunksize=64)):
        out[i] = f
        if i % 5000 == 0:
            el = time.time() - t0
            print(f'  {i}/{len(names)} tiles, {el:.0f}s, about {el / max(i, 1) * (len(names) - i) / 60:.0f} min left', flush=True)
assert out.shape[1] == len(COLS) and np.isfinite(out).all()
print('features done in %.0f s: %d tiles x %d features' % (time.time() - t0, *out.shape))

# %%
if os.path.isdir(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)
np.savez_compressed(os.path.join(OUT_DIR, 'dark_features.npz'), names=np.array(names), X=out, cols=np.array(COLS))
json.dump(dict(tiles=len(names), features=len(COLS), levels=LEVELS, blob_levels=BLOB_LEVELS,
               test_tiles=int(test.Image.isin(paths).sum())), open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=1)
zp = shutil.make_archive(os.path.join(WORK, 'weather_step1b_output'), 'zip', OUT_DIR)
print('output:', zp, '%.1f MB' % (os.path.getsize(zp) / 1e6))
if IN_COLAB:
    from google.colab import files
    files.download(zp)
