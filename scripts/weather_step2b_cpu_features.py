# %% [markdown]
# # CAP6415 Weather: Step 2b (pretrained CNN features, no GPU needed)
#
# Runs when Colab has no GPU. Two ImageNet-pretrained networks (ResNet-18 and EfficientNet-B0) look at every tile
# **without any training** and describe it with numbers taken from three depths of each network
# (average and maximum of each feature map). PCA shrinks them to 128 + 96 numbers per tile, fitted on training tiles only.
#
# Output: `weather_step2b_output.zip` (about 20 MB). Runtime: about 25-35 minutes on Colab's processor; a few minutes on a GPU or a MacBook's Apple GPU.
# Each network's results are saved as soon as they finish, so a re-run skips finished networks.
# %%
# ---- Cell 1: settings ----
import os, sys, re, glob, json, time, zipfile, shutil, subprocess, math
import numpy as np, pandas as pd
from PIL import Image

IN_COLAB = 'google.colab' in sys.modules
WORK = '/content' if IN_COLAB else os.path.abspath(os.environ.get('WORK', 'work'))
os.makedirs(WORK, exist_ok=True)
QUICK_TEST = os.environ.get('QUICK_TEST') == '1'     # only for Claude's offline check
CFG = dict(img_size=160, batch=64, pca=dict(resnet18=128, efficientnet_b0=96), pretrained=not QUICK_TEST)
if QUICK_TEST:
    CFG.update(img_size=64, pca=dict(resnet18=16, efficientnet_b0=8))
SAVE_DIR = '/content/drive/MyDrive/weather_cnn' if IN_COLAB else os.path.join(WORK, 'weather_cnn')
OUT_DIR = os.path.join(WORK, 'weather_step2b_output')
CSV_DIR = os.path.join(WORK, 'competition_csv')
IMAGES_ZIP = os.path.join(WORK, 'images.zip')
IMAGES_DIR = os.path.join(WORK, 'images_raw')
print(json.dumps(CFG))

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
            torch.ones(2, device='mps').sum().item()   # Apple-silicon GPU (MacBook M-series)
            return 'mps'
        except Exception:
            pass
    return 'cpu'
DEVICE = pick_device()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else ('(Apple GPU)' if DEVICE == 'mps' else '(processor only)'))
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
os.makedirs(SAVE_DIR, exist_ok=True)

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
# ---- Cell 5: load all images into memory at 160x160 (uint8, about 1.3 GB) ----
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
# ---- Cell 6: frozen multi-depth features from two pretrained networks ----
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
PIX_MEAN, PIX_STD = float(X_train[:2000].mean()) / 255, float(X_train[:2000].std()) / 255

@torch.no_grad()
def extract(arch, X):
    net = timm.create_model(arch, pretrained=CFG['pretrained'], in_chans=1, features_only=True, out_indices=(2, 3, 4)).to(DEVICE).eval()
    out, t0 = [], time.time()
    for i in range(0, len(X), CFG['batch']):
        x = torch.from_numpy(X[i:i + CFG['batch']]).to(DEVICE).float().unsqueeze(1) / 255.0
        x = (x - PIX_MEAN) / PIX_STD
        with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
            maps = net(x)
        out.append(torch.cat([torch.cat([m.float().mean((2, 3)), m.float().amax((2, 3))], 1) for m in maps], 1).cpu().numpy())
        if (i // CFG['batch']) % 50 == 0:
            done = i + len(x); el = time.time() - t0
            print(f'  {arch}: {done}/{len(X)} tiles, {el:.0f}s, about {el / done * (len(X) - done) / 60:.0f} min left for this part', flush=True)
    return np.concatenate(out).astype(np.float32)

blocks, cols = [], []
def extract_safe(arch, X):
    global DEVICE
    try:
        return extract(arch, X)
    except Exception as e:
        if DEVICE != 'mps':
            raise
        print(f'Apple GPU failed ({type(e).__name__}); continuing on the processor', flush=True)
        DEVICE = 'cpu'
        return extract(arch, X)

for arch, k in CFG['pca'].items():
    t0 = time.time()
    cache = os.path.join(WORK, f'step2b_cache_{arch}.npz')
    if os.path.exists(cache) and not QUICK_TEST:
        c = np.load(cache)
        if list(c['test_names']) == test_names and len(c['z_tr']) == len(train):
            blocks.append(np.vstack([c['z_tr'], c['z_te']]).astype(np.float32)); cols += [f'{arch}_pc{j:03d}' for j in range(k)]
            print(f'{arch}: already done earlier, re-using saved results', flush=True)
            continue
    f_tr = extract_safe(arch, X_train); f_te = extract_safe(arch, X_test) if len(X_test) else np.zeros((0, f_tr.shape[1]), np.float32)
    sc = StandardScaler().fit(f_tr)
    pca = PCA(n_components=k, random_state=0).fit(sc.transform(f_tr))
    z_tr, z_te = pca.transform(sc.transform(f_tr)), (pca.transform(sc.transform(f_te)) if len(f_te) else np.zeros((0, k)))
    blocks.append(np.vstack([z_tr, z_te]).astype(np.float32)); cols += [f'{arch}_pc{j:03d}' for j in range(k)]
    np.savez(cache, z_tr=z_tr, z_te=z_te, test_names=np.array(test_names))
    print(f'{arch}: {f_tr.shape[1]} raw numbers -> {k} PCA components '
          f'({pca.explained_variance_ratio_.sum():.0%} of variance) in {time.time() - t0:.0f}s', flush=True)

# %%
# ---- Cell 7: save and download ----
names = np.array(train.Image.tolist() + test_names)
Z = np.hstack(blocks)
if os.path.isdir(OUT_DIR): shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)
np.savez_compressed(os.path.join(OUT_DIR, 'cnn_frozen_features.npz'), names=names, X=Z.astype(np.float16), cols=np.array(cols))
summary = dict(cfg=CFG, train_tiles=len(train), test_tiles=len(test_names), features=int(Z.shape[1]), device=DEVICE)
json.dump(summary, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=1)
print('\n==== SUMMARY ====\n' + json.dumps(summary, indent=1))
zp = shutil.make_archive(os.path.join(WORK, 'weather_step2b_output'), 'zip', OUT_DIR)
print('output:', zp, '%.1f MB' % (os.path.getsize(zp) / 1e6))
if IN_COLAB:
    from google.colab import files
    files.download(zp)
