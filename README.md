# cnn-doordash

A from-scratch convolutional neural network (PyTorch) that predicts the
**price in dollars** of a restaurant menu item from a single photo of the
food. Trained on the public DoorDash menu-changes dataset.

The motivating use case: give a restaurant operator instant feedback on how
"premium" a candidate menu photo looks, so they can pick the most appetizing
shot before publishing it.

> **Task type:** image regression (one scalar output, dollars).
> **Backbone:** custom 5-block CNN (~4.8M parameters, no pretraining).
> **Result:** ~**$4.59 test MAE** vs **$5.88 naive baseline** after just 3 epochs on a M-series Mac (MPS).

---

## Repository layout

```
cnn-doordash/
├── cnn_eda.ipynb              # exploratory notebook (EDA)

├── train.py                   # CLI entry point: trains and evaluates the CNN
├── cnn_doordash/
│   ├── __init__.py
│   ├── data.py                # CSV cleaning, image cache, Dataset, transforms, splits
│   └── model.py               # PriceCNN architecture + device picker
├── restaurantmenuchanges.csv  # raw data (5,000 menu-change events)
├── images/                    # local image cache (gitignored, populated on first run)
├── runs/<name>/               # updates locally (gitigrnoed to size when pushing)
│   ├── best.pt                # best-on-val checkpoint + training history
│   └── training_curves.png    # loss + MAE curves
├── pyproject.toml             # uv-managed dependencies
└── uv.lock
```

---

## Quickstart

The project uses [uv](https://docs.astral.sh/uv/) for environment management.

```bash
# install / sync dependencies into .venv
uv sync

# train with sensible defaults (15 epochs, batch size 32, AdamW + cosine LR)
uv run python train.py

# quick smoke test for 3 epochs
uv run python train.py --epochs 3

# see all knobs
uv run python train.py --help
```

The first run downloads ~2,000 menu-item images into `images/` (cached, so
subsequent runs are instant). Training writes `runs/default/best.pt` and
`runs/default/training_curves.png`.

To work in the notebook instead, the kernel `Python (cnn-doordash)` is
already registered against `.venv/bin/python` — just open `cnn_eda.ipynb` and
pick that kernel.

---

## Data processing & augmentation

### Source data

`restaurantmenuchanges.csv` is a 5,000-row log of DoorDash menu-change events
(create, update, delete) covering items in several US cities. Each row has
19 columns; for the CNN we use only:


| column                 | role                            |
| ---------------------- | ------------------------------- |
| `menuItemImageUrl`     | input — points at a hosted JPEG |
| `menuItemCurrentPrice` | target — string like `"$2.19"`  |

For the PCA , we use more columns that are easily quantified and the thing. 


| column                 | role                            |
| ---------------------- | ------------------------------- |
|`menuItemAverageRating` | Used in `PCA` to find structure in the data correlated with price. |
| `menuItemRatingCount`  | Used in `PCA` to find structure in the data correlated with price. |
| `restaurantPriceRange` | Used in `PCA` to find structure in the data correlated with price.  |
|   `restaurantName` | Used in `PCA` to find structure in the data correlated with price.  |


### Cleaning pipeline (`cnn_doordash.data.load_and_clean`)

1. Drop rows with no image URL or no price.
2. Strip the `$` and `,`, cast to `float`.
3. **Dedupe by image URL using the median price per URL.** Many items
  appear repeatedly in the changelog at slightly different prices; the
   median is robust to promotional `$0` rows and one-off typos.
4. Drop rows priced ≤ `$0` or ≥ `$150` (data glitches and outliers that
  would dominate a regression loss).

After cleaning we keep ~**1,975 unique image/price pairs**.

### Image cache (`cnn_doordash.data.cache_images`)

- Filename = `md5(url).hex + ".jpg"` so the same URL always maps to the same
file (idempotent re-runs).
- 16-thread `ThreadPoolExecutor` with a 10-second timeout per request.
- Re-encoded to JPEG (`quality=90`, `RGB` mode) so every cached file has a
known format and color space.
- Failures (404s, timeouts, corrupted bytes) are silently dropped from the
returned DataFrame. ~3% of rows fail to download.

### Splits (`cnn_doordash.data.stratified_split`)

- **70% train / 15% val / 15% test**, fixed seed (`42`).
- Stratified on price **quintiles** so all three splits have a similar price
distribution. This matters for regression: an unlucky split could put
every >$50 item in the test set and make the model look much worse than
it is.
- Dedupe-by-URL upstream guarantees **no image leakage** across splits.

### Transforms (`cnn_doordash.data.build_transforms`)


| stage               | transforms                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **train**           | `Resize(256)` → `RandomCrop(224)` → `RandomHorizontalFlip()` → `ColorJitter(0.2, 0.2, 0.2)` → `ToTensor()` → `Normalize(ImageNet mean/std)` |
| **eval (val/test)** | `Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize(ImageNet mean/std)`                                                           |


- **Input size 224×224** matches the standard `torchvision` pretrained
backbones, so we can swap in ResNet/EfficientNet later with no other
changes.
- **ImageNet normalization** for the same reason.
- **Augmentation** (random crop / flip / mild color jitter) is intentionally
conservative — extreme distortion would change the visual cues that
correlate with price (portion size, plating, garnishes).

---

## Performance evaluation

### Metrics

- **Huber loss (delta=1.0)** — what we minimize. Reported per-epoch.
- **MAE in dollars** — the human-interpretable metric. Reported per-epoch
and on the test set.
- **Naive baseline:** always predict `train_df["menuItemCurrentPrice"].mean()`.
The CNN has to beat this MAE to be useful at all.

### Result snapshot (3-epoch smoke test, seed 42, MPS)

```
epoch 01/3  train MAE $5.40   val MAE $5.83
epoch 02/3  train MAE $5.01   val MAE $4.92
epoch 03/3  train MAE $4.81   val MAE $4.77
Test MAE: $4.59
Naive baseline (predict $10.49): MAE $5.88
```

- Train and val MAE stay within ~$1 of each other → no obvious overfitting
yet at 3 epochs.
- CNN beats the naive baseline by **$1.29 / item** on held-out test data.
- `runs/default/training_curves.png` plots both Huber loss and MAE for both
splits.

---

## Installation (full)

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
# 1. clone
git clone <this-repo>
cd cnn-doordash

# 2. install deps into .venv (reads pyproject.toml + uv.lock)
uv sync

# 3. (optional) register a Jupyter kernel for the notebook
uv run python -m ipykernel install --user --name cnn-doordash --display-name "Python (cnn-doordash)"

# 4. train
uv run python train.py
```

### Adding / updating dependencies

```bash
uv add <pkg>           # add a new dependency, updates pyproject.toml + uv.lock
uv remove <pkg>        # remove one
uv sync                # reinstall exactly what's in uv.lock (CI / fresh clones)
uv run <cmd>           # run any command inside the project venv
```

