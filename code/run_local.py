"""
Runs the same model comparison on a local set of images that were already
preprocessed, together with a label CSV that has one row per image and a
column for each of the 6 classes.

Keep this file in the same folder as models.py, train.py and metrics.py,
change the settings below to point to your images and labels, and run
python run_local.py.

Images can be .png or .jpg (grayscale or 3 channels), .npy arrays shaped
(H, W) or (H, W, 3), or raw .dcm files, which go through the windowing in
preprocessing.py. The format is picked from the file extension.
"""

import os
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

from models import build_model
from train import train_model, compute_pos_weight
from config import CFG
from preprocessing import make_3channel, normalize_imagenet, WINDOWS
from augment import augment_image

# Settings. Change these to match your own data.
IMAGES_DIR = "./my_subset/images"  # folder with the images
LABELS_CSV = "./my_subset/labels.csv"  # one row per image
ID_COL     = "image_id"  # column with the image name
IMAGES_EXT = ".png"  # .png, .jpg, .npy or .dcm

# Set to True if the images are already windowed 3-channel images. Set to
# False if they still hold raw Hounsfield values, and windowing will be done here.
ALREADY_WINDOWED = True

# The CSV must have these 6 label columns. If yours are named differently,
# map your names to the expected ones here.
RENAME_COLUMNS = {
    # "any_hemorrhage": "any",  # example
}
CLASSES = CFG.classes

# Hyperparameters for a small dataset
CFG.sample_size = None  # use every image
CFG.epochs = 8
CFG.batch_size = 16
CFG.image_size = 224
CFG.val_fraction = 0.15
# For a quick test you can train fewer architectures:
# CFG.architectures = ["resnet50", "efficientnet_b0"]


def _read_image_file(path):
    """Load a .png, .jpg or .npy file as a float array in [0, 1]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path).astype(np.float32)
        if arr.max() > 1.5:  # looks like 0-255, so rescale
            arr = arr / 255.0
        return arr
    # matplotlib can read png and jpg, so no extra dependency is needed
    import matplotlib.image as mpimg
    arr = mpimg.imread(path).astype(np.float32)
    if arr.max() > 1.5:  # jpg comes back as 0-255
        arr = arr / 255.0
    if arr.ndim == 3 and arr.shape[2] == 4:  # drop the alpha channel
        arr = arr[:, :, :3]
    return arr


def load_prepared_image(path, already_windowed=True, windows=None):
    """
    Load an image and return it as an (H, W, 3) float32 array in [0, 1],
    applying windowing first if the image still holds raw HU values.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dcm":
        # DICOM files are always raw, so they always get windowed.
        from preprocessing import preprocess_dicom
        return preprocess_dicom(path, windows or WINDOWS)

    arr = _read_image_file(path)

    if already_windowed:
        # Already windowed, so just make sure there are 3 channels.
        if arr.ndim == 2:  # grayscale, copy into 3 channels
            arr = np.stack([arr] * 3, axis=-1)
        return arr.astype(np.float32)
    else:
        # Raw HU values, so apply the windows here.
        if arr.ndim == 3:
            arr = arr[:, :, 0]  # use the first channel as HU
        # Values are used as they are, so raw HU images should be saved as
        # unscaled .npy files.
        return make_3channel(arr, windows or WINDOWS)


def _resize(img, size):
    from scipy.ndimage import zoom
    h, w = img.shape[:2]
    return zoom(img, (size / h, size / w, 1), order=1)


class LocalImageDataset(Dataset):
    def __init__(self, df, images_dir, classes, image_size=224,
                 ext=".png", already_windowed=True, augment=False, id_col="image_id"):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.classes = classes
        self.image_size = image_size
        self.ext = ext
        self.already_windowed = already_windowed
        self.augment = augment
        self.id_col = id_col

    def __len__(self):
        return len(self.df)

    def _path(self, fid):
        fid = str(fid)
        # the ID may already include the extension
        if os.path.splitext(fid)[1]:
            return os.path.join(self.images_dir, fid)
        return os.path.join(self.images_dir, fid + self.ext)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self._path(row[self.id_col])
        try:
            img = load_prepared_image(path, self.already_windowed)
        except Exception as e:
            print("Error loading", path, ":", e)
            img = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)

        img = _resize(img, self.image_size)
        if self.augment:
            img = augment_image(img)
        x = normalize_imagenet(img)
        y = row[self.classes].values.astype(np.float32)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def main():
    np.random.seed(CFG.seed)
    os.makedirs(CFG.output_dir, exist_ok=True)

    # Load labels.
    df = pd.read_csv(LABELS_CSV)
    if RENAME_COLUMNS:
        df = df.rename(columns=RENAME_COLUMNS)
    missing = [c for c in CLASSES if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV is missing label columns: {missing}. "
                         f"Existing columns: {list(df.columns)}")
    print(f"Loaded {len(df)} images from {LABELS_CSV}")

    # Split into training and validation.
    n_val = max(1, int(len(df) * CFG.val_fraction))
    perm = np.random.permutation(len(df))
    val_df = df.iloc[perm[:n_val]].reset_index(drop=True)
    train_df = df.iloc[perm[n_val:]].reset_index(drop=True)
    print(f"Train: {len(train_df)}  Validation: {len(val_df)}")

    def make_ds(d, aug):
        return LocalImageDataset(d, IMAGES_DIR, CLASSES, CFG.image_size,
                                 ext=IMAGES_EXT, already_windowed=ALREADY_WINDOWED,
                                 augment=aug, id_col=ID_COL)
    train_ds, val_ds = make_ds(train_df, True), make_ds(val_df, False)

    # Class weights are computed from the training set only.
    pos_weight = compute_pos_weight(train_df, CLASSES)

    # Train each architecture.
    rows = []
    for arch in CFG.architectures:
        print("\n" + "=" * 60, "\nArchitecture:", arch, "\n" + "=" * 60)
        model = build_model(arch, num_classes=len(CLASSES), pretrained=True)
        res = train_model(model, train_ds, val_ds, CFG, log_prefix=arch,
                          pos_weight=pos_weight)
        best = res["best"]
        auc_any = best["aucs"].get(CLASSES.index("any"), float("nan"))
        rows.append({"architecture": arch,
                     "best_val_logloss": round(best["val_loss"], 4),
                     "AUC_any": round(auc_any, 4),
                     "best_epoch": best["epoch"] + 1})

    out = pd.DataFrame(rows).sort_values("best_val_logloss")
    print("\nCOMPARISON RESULTS\n", out.to_string(index=False))
    out.to_csv(os.path.join(CFG.output_dir, "comparison_local.csv"), index=False)
    print("\nSaved to", CFG.output_dir)


if __name__ == "__main__":
    main()
