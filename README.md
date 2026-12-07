# CAP6415 Weather Forecast from Satellite Images

Estimating the rain amount (rain rate × rain coverage) for a region from a single GOES infrared satellite tile.
Solution for the FAU CAP6415 Kaggle competition *"CAP6415 Competition - Weather Forecast from Satellite Images"*
(solo entry, Kaggle account `sahiti0214`). Metric: RMSE, lower is better.

**Final model:** a blend of a gradient-boosted model on hand-made image features (45%) and a fine-tuned ResNet-34 CNN (55%).

| | Validation RMSE (5-fold, whole scenes) | Public leaderboard |
|---|---|---|
| Predict a constant | 1.092 | 0.52 (sample file) |
| **Final blend** | **0.472** | **0.20** (v3, Dec 4: rank 1 at the time) |

![Validation error by model](figures/validation_rmse.png)

---

## Contents
1. [The data and what it revealed](#1-the-data-and-what-it-revealed)
2. [Validation design](#2-validation-design)
3. [The solution](#3-the-solution)
4. [Results, including what did not work](#4-results-including-what-did-not-work)
5. [How to reproduce](#5-how-to-reproduce)
6. [Final-day procedure (hidden test tiles)](#6-final-day-procedure-hidden-test-tiles)
7. [Repository layout](#7-repository-layout)
8. [Use of AI](#8-use-of-ai)
9. [Limitations](#9-limitations)

---

## 1. The data and what it revealed

- **Training set:** 40,000 PNG tiles, 256×256 pixels, 8-bit greyscale infrared, values 32–255.
  `train.csv` gives `rain_amount` plus three extra columns. I checked that `rain_amount = rainfall_rate_mm_h × rain_coverage_pct`
  exactly, and `rain` = 1 whenever the amount is above zero. These became helper targets for the CNN.
- **Dark means rain.** In these images, cold cloud tops are dark. The heaviest rain sits under large, very dark, cold clouds,
  and the darkest pixels are the strongest single signal (tile minimum: Spearman −0.85 with rain; 5th percentile: −0.73).

  ![Sample tiles](figures/sample_tiles.png)

- **A very skewed target.** 49% of tiles have zero rain and the maximum is 48. The 1% of tiles with the most rain account for
  95% of the squared rain, so RMSE is decided almost entirely by how well the heaviest storms are predicted. This also makes
  RMSE noisy to compare, which shaped the validation (section 2).
- **Overlapping tiles.** File names are `YYYYDDDHHMMSSt_rROW_cCOL.png` (a GOES-style time stamp and the tile's pixel position).
  Tiles are 256 px crops taken every 128 px, so neighbouring tiles share half their pixels. I confirmed this by matching
  pixels between neighbours. Any validation that splits tiles of the same scene leaks information.
- **The test set has two very different parts.**
  - 10,000 tiles with normal names: the same area as training, later in time (Jun 20 – Aug 31 2026; training ends Jun 19 2026).
  - 993 tiles with scrambled names and no date (48 scenes, always 20–21 tiles each) from a **different part of the satellite
    picture** (rows 2257–4305 instead of 128–512). Their images are released only near the deadline. 993 of 10,993 is 9%,
    matching Kaggle's "public board uses ≈91% of the test data", so these hidden tiles almost certainly decide the private score.

  **Consequence:** the model must not depend on where or when a tile was taken. It uses **no tile position and no date**, and
  I also removed the number of tiles in a scene, which differs systematically for the hidden scenes (section 3.5).

## 2. Validation design

Three checks, each answering a different question. A change was kept only if it improved them beyond noise.

| Check | Train on | Validate on | Question it answers |
|---|---|---|---|
| **Scene CV** (main) | 4 of 5 folds | the 5th fold | General accuracy. Folds are made of **whole scenes** (`np.random.default_rng(0).integers(0, 5, n_scenes)` over `train.scene.unique()`), so overlapping tiles never cross folds. |
| **Last 2 months** | before May 2026 | May–June 2026 | Does it still work later in time (like the public test)? |
| **Unseen columns** | west columns (≤1280) | east columns (≥1536), and vice versa, also unseen scenes | Does it carry over to an area it never saw (like the hidden tiles)? A 256 px gap keeps tiles from overlapping. |

**Noise check:** because a handful of storms dominate RMSE, every comparison was repeated on 300 bootstrap resamples of whole
scenes. A change counts as real only if the 90% range of the difference excludes zero.

## 3. The solution

```mermaid
flowchart LR
    A[Infrared tile 256x256] --> B[Step 1: 116 hand-made features<br/>brightness stats, histogram, texture, 8x8 layout]
    A --> C[Step 1b: 61 dark-cloud features<br/>fixed brightness levels, dark blobs, darkest blocks]
    B --> D[Scene context<br/>mean/min/max over the other tiles of the same scene]
    B --> E[LightGBM, Tweedie loss<br/>3 seeds]
    C --> E
    D --> E
    A --> F[Step 2: ResNet-34 CNN, 256 px<br/>multi-task, 5 scene folds, 4-way TTA]
    E -->|x 0.45| G[Final blend]
    F -->|x 0.55| G
```

### 3.1 Hand-made features (`weather_step1_features`)
Per tile: mean, standard deviation, minimum, maximum and 9 percentiles; a 32-bin histogram with fixed edges
(equal-frequency edges from a training sample, hard-coded so the hidden tiles get identical treatment); gradient and Laplacian
texture; centre-versus-border brightness; and an 8×8 grid of block means (coarse layout). 116 features.

### 3.2 Dark-cloud features (`weather_step1b_dark_features`)
Heavy rain comes from cold, thick cloud tops, so these features measure the darkest parts precisely. 61 features:
- fraction of pixels darker than 13 fixed levels (40 to 180), for the whole tile and for its central 128×128;
- dark blobs (connected regions below 60, 80, 100 and 120): size of the largest one, number of blobs, darkness of the largest, mean blob size;
- the darkest 16 px and 32 px blocks; very low percentiles (0.1%, 0.5%, 2%, 3%); texture inside the darkest 10% of pixels.

### 3.3 Scene context
All tiles with the same time stamp (or the same scrambled prefix, for hidden tiles) belong to one satellite scene. For 16 key
features, the model also sees the mean, minimum and maximum over the scene, plus the tile's difference from the scene mean.
This tells it whether the tile is part of a large storm system. It works the same way for the hidden scenes.

### 3.4 Feature model
LightGBM with a **Tweedie loss** (variance power 1.2). This loss is designed for targets that are mostly zero but occasionally
very large, like rain. 31 leaves, at least 50 tiles per leaf, 70% of features and 80% of rows sampled per tree, L2 = 1,
learning rate 0.02, 900 rounds. The final prediction averages 3 seeds.

### 3.5 Robustness decisions for the hidden area
- No tile position, no date: they cannot carry over to a different area with hidden dates.
- **Tiles-per-scene removed.** Training scenes have 1–28 tiles, and scenes with more tiles had less rain (Spearman −0.12),
  but every hidden scene has 20–21 tiles. Keeping this input could make the model systematically under-predict on exactly the
  graded tiles. Removing it costs +0.005 in validation (90% range −0.003 to +0.014, i.e. within noise).
- Brightness and contrast jitter during CNN training, because a new area has different surface temperatures.
- **Safety cap at the largest rain amount seen in training (48.1).** The released hidden tiles turned out to be stormier than
  the training area: 15% of them contain cloud tops darker than 32 (only 12 of 40,000 training tiles do), down to pixel value 6.
  On such unfamiliar inputs the CNN's exponential output overshot, up to 217 on one tile, so each model's prediction is capped
  at 48.1 (7 hidden tiles were affected; the tree model never exceeds it). On the darkest training tiles, where the truth is
  known, the blend is well calibrated at the extreme end: where the CNN predicts 30–50, the true mean is 29.7, the CNN averages
  38.1 (too high), the feature model 18.4 (too low) and the 45/55 blend about 29.2.

### 3.6 CNN (`weather_step2_cnn`)
- ImageNet-pretrained ResNet (via `timm`) adapted to 1 input channel, fine-tuned on the tiles.
- **Multi-task heads:** log rain amount (Tweedie loss, the main target) plus three helpers from `train.csv`: rain yes/no
  (binary cross-entropy), log coverage and log rate (MSE), helper weight 0.3. The helpers teach the network where it rains and
  how hard, which steadies the main prediction.
- Augmentation: horizontal/vertical flips, 90° rotations, small brightness/contrast changes.
- AdamW (learning rate 5e-4, weight decay 1e-4) with a one-cycle schedule; mixed precision on CUDA.
- Trained on the same 5 scene folds, which gives out-of-fold predictions for every training tile (used to choose blend
  weights). Test predictions average the 5 fold models with test-time augmentation.

| Run | Network | Image size | Epochs | TTA | Out-of-fold RMSE | Hardware |
|---|---|---|---|---|---|---|
| 1 | ResNet-18 | 160 px | 6 | 2 | 0.614 | Colab T4, ~20 min |
| **3** | **ResNet-34** | **256 px** | **7** | **4** | **0.533** | Colab T4, ~45 min |

The final model uses run 3. Run 1 got at most 5% weight in a blend search, so it was dropped to keep the final pipeline simple.
The rain yes/no head of run 1 already reached AUC 0.976.

### 3.7 Final blend
`final = 0.45 × feature model + 0.55 × CNN run 3`, with each model capped at 48.1 and the result clipped to [0, 48.1]. The weight was chosen on out-of-fold predictions.
The curve is flat near the optimum, so the result is not sensitive to the exact value:

| Feature-model weight | 0.35 | 0.40 | **0.45** | 0.50 | 0.55 | 0.60 |
|---|---|---|---|---|---|---|
| Scene CV RMSE | 0.477 | 0.474 | **0.472** | 0.472 | 0.472 | 0.474 |
| May–June tiles | 0.373 | 0.371 | **0.372** | 0.375 | 0.380 | 0.387 |

## 4. Results, including what did not work

All numbers below are produced by `validation/validate_models.py` (saved in `results/validation_results.json`).

| Model | Scene CV | Last 2 months | Unseen columns | May–June tiles (scene CV) |
|---|---|---|---|---|
| Constant (training mean) | 1.092 | 0.781 | 1.097 | – |
| A: hand features + scene context | 0.555 | 0.611 | 0.830 | 0.524 |
| A′: A + dark-cloud features | 0.528 | 0.587 | 0.802 | 0.509 |
| A′ without tiles-per-scene (**final feature model**) | 0.533 | 0.595 | 0.807 | 0.502 |
| CNN run 1 (ResNet-18, 160 px) | 0.614 | – | – | 0.591 |
| CNN run 3 (ResNet-34, 256 px) | 0.533 | – | – | 0.438 |
| v2 blend: 0.6·A + 0.4·CNN run 1 | 0.508 | – | – | 0.464 |
| **Final blend: 0.45·A′ + 0.55·CNN run 3** | **0.472** | – | – | **0.372** |

(The CNNs were trained with scene folds only, so they have no clean "last 2 months" or "unseen columns" numbers.)

Noise checks (scene bootstrap, 90% range):
- Dark-cloud features, A′ − A: **−0.027** (−0.047 to −0.008), a real improvement.
- Final blend − v2 blend: **−0.035** (−0.069 to −0.006), a real improvement.
- Removing tiles-per-scene: +0.005 (−0.003 to +0.014), within noise; removed for robustness (3.5).

**Tried and rejected:**
- **Frozen ImageNet features** (`weather_step2b_cpu_features`): ResNet-18 + EfficientNet-B0 used without training, multi-depth
  pooled features, PCA to 128 + 96 numbers. Adding them made scene CV worse by +0.054 (90% range +0.033 to +0.080).
  Networks trained on ordinary photos do not describe infrared clouds well without fine-tuning.
- **Stacking** (feeding CNN outputs into LightGBM): 0.007 better than the plain blend on scene CV (within noise) but worse on
  May–June tiles. It was also riskier, because stacking trains on single-model out-of-fold predictions but is applied to
  fold-averaged test predictions.
- **CNN run 1 in the final blend:** best weight ≤ 0.05 once run 3 is included.

**Public leaderboard:** v3 (0.45·A′ + 0.55·CNN run 3, with tiles-per-scene still included) scored **0.20** on Dec 4, rank 1 at the
time (next best 0.23). The final file uses the same models without tiles-per-scene; its public predictions correlate 0.999 with v3.

**Hidden (private) tiles:** the final file predicts a mean rain amount of 1.37 on the 993 hidden tiles, against 0.06 on the public
tiles and 0.13 in training (feature model 0.77, CNN 1.87 after the cap; correlation between the two models 0.86). This is
consistent with the much colder cloud tops in that area. 49 hidden tiles are predicted above 10, and the maximum is 35.4.

*Final private score: to be added after the competition closes.*

## 5. How to reproduce

### 5.1 Get the data (not included in this repository, per the competition rules)
1. Join the competition on Kaggle, open the **Data** tab and click **Download All** →
   `cap6415-competition-weather-forecast-from-satellite-imager.zip` (CSVs, about 1 MB).
2. Download `images.zip` (1.4 GB) from the link on the Data tab (FAU SharePoint) and put it in **Google Drive → My Drive**.
3. Near the deadline, download the released hidden test images and put their zip in **My Drive/weather_test_images/**.

### 5.2 Run the notebooks in Google Colab (in this order)
Every notebook asks for the small Kaggle zip when it starts, and finds `images.zip` in your Drive automatically.

| # | Notebook | Runtime | Time | Produces |
|---|---|---|---|---|
| 1 | `notebooks/weather_step1_features.ipynb` | CPU | ~15 min | `weather_step1_output.zip` (features, inventory, sample tiles) |
| 2 | `notebooks/weather_step1b_dark_features.ipynb` | CPU | ~10–15 min | `weather_step1b_output.zip` |
| 3 | `notebooks/weather_step2_cnn.ipynb` with `RUN_DEFAULT = 3` in the first cell | **T4 GPU** | ~45 min | fold models in `My Drive/weather_cnn_run3/` + `weather_step2_output_run3.zip` |
| 4 | `notebooks/weather_final.ipynb` | T4 or CPU | ~20–60 min | `weather_final_output.zip` with `submission_FINAL.csv` (or `submission_PUBLIC_CHECK_ONLY.csv` before the hidden images are released) |

- Steps 1–2 are only needed for the validation script. `weather_final` recomputes all features itself, using the same fixed settings.
- Optional: `RUN_DEFAULT = 1` reproduces CNN run 1, and `weather_step2b_cpu_features.ipynb` reproduces the rejected frozen-feature experiment.
- If Colab disconnects, run the same notebook again: finished CNN folds are saved in Drive and skipped.

### 5.3 Or run locally (tested on a MacBook with Apple silicon)
```bash
pip install -r requirements.txt
mkdir -p work   # put images.zip and the Kaggle zip inside work/
python scripts/weather_step1b_dark_features.py
caffeinate -i python scripts/weather_step2_cnn.py --run 3     # uses the Apple GPU (mps) or CUDA; slower than a T4
```
The scripts in `scripts/` are the same code as the notebooks (`# %%` cells). They read and write in `work/`.

### 5.4 Reproduce the validation numbers
Unzip the step outputs into `outputs/` (the versions used for this README are already included) and the Kaggle CSVs into `data/`, then:
```bash
python validation/validate_models.py     # ~10-15 min on CPU; writes results/validation_results.json
python validation/make_figures.py        # redraws figures/validation_rmse.png
```
This reproduces every number in section 4 exactly from the included outputs.

**Determinism.** Features and LightGBM are deterministic (fixed seeds), and `weather_final` reproduces the step 1 and step 1b
features bit-for-bit (checked on real tiles). CNN training on a GPU is not bit-exact between runs (cuDNN), so retraining
gives slightly different CNN predictions. The included out-of-fold predictions let anyone reproduce the reported validation
exactly, and the fold models in Drive reproduce the submitted test predictions.

## 6. Final-day procedure (hidden test tiles)
1. Download the released test images and put the zip in **My Drive/weather_test_images/**. If Kaggle updated the CSVs, download them again too.
2. Open `notebooks/weather_final.ipynb` (T4 if available; CPU works, just slower) → **Run all** → upload the Kaggle zip.
3. The log must say `HIDDEN test tiles found: 993 of 993` and end with `READY: this is the FINAL file`. The summary also
   reports how many CNN predictions hit the safety cap and the prediction ranges for public and hidden tiles.
4. Submit `submission_FINAL.csv` on Kaggle. Then in **My Submissions**, select it as the **only** final submission.
   Earlier public-check files contain placeholder rows for the hidden tiles and must never be selected.

The notebook predicts only the new tiles with the saved CNN models, checks that the file has all 10,993 rows in the official
order with no gaps or negative values, and also saves a copy to `My Drive/weather_final/`.

## 7. Repository layout
```
notebooks/      Colab notebooks (steps 1, 1b, 2, 2b and final)
scripts/        the same code as plain Python scripts (for local / Mac runs)
validation/     validate_models.py (all reported numbers), make_figures.py
outputs/        saved outputs of each step: features, dark features, CNN out-of-fold + test predictions
results/        validation_results.json
figures/        README figures
```

## 8. Use of AI
I independently led the project, including running and testing all notebooks and scripts on Google Colab and my Mac, analyzing the results, making implementation and experimental decisions, designing and validating the approach, and completing all Kaggle submissions. I used Claude as an AI-assisted development tool for coding suggestions, reviewing intermediate results, discussing experimental approaches, and helping refine the README. All execution, verification, and final project decisions were handled by me.

## 9. Limitations
- None of the checks can fully copy the change of area for the hidden tiles. The unseen-columns check is the closest, and it
  shows a larger error than the scene CV (0.81 vs 0.53 for the feature model), so the private score may well be higher than the public one.
- RMSE on 993 tiles is driven by a few storms, so the private ranking has real luck in it.
- The CNNs were validated with scene folds only. Their benefit for later months and new areas is supported by the public score
  and the May–June tiles, not by a clean held-out test.
