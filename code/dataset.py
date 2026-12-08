"""
PyTorch Dataset that loads DICOM slices, preprocesses them and returns the
image tensor together with its 6 labels.

The official stage_2_train.csv has one row per image and class, with IDs like
ID_63eb1e259_epidural. build_label_frame() turns it into one row per image
with a column for each class.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import preprocess_dicom, normalize_imagenet, WINDOWS
from augment import augment_image
from config import CFG


def build_label_frame(csv_path, classes):
    """Turn the official label CSV into a table with one row per image."""
    df = pd.read_csv(csv_path)
    # The last part of the ID is the class name, the rest is the image ID.
    df[["prefix", "img", "cls"]] = df["ID"].str.rsplit("_", n=2, expand=True)
    df["image_id"] = df["prefix"] + "_" + df["img"]
    wide = df.pivot(index="image_id", columns="cls", values="Label").reset_index()
    wide = wide[["image_id"] + classes]
    return wide


class RSNADataset(Dataset):
    def __init__(self, label_frame, images_dir, image_size=224,
                 windows=None, augment=False, classes=None):
        self.df = label_frame.reset_index(drop=True)
        self.images_dir = images_dir
        self.image_size = image_size
        self.windows = windows if windows is not None else WINDOWS
        self.augment = augment
        self.classes = classes if classes is not None else CFG.classes

    def __len__(self):
        return len(self.df)

    def _resize(self, img):
        """Resize to image_size x image_size using scipy."""
        from scipy.ndimage import zoom
        h, w = img.shape[:2]
        fy, fx = self.image_size / h, self.image_size / w
        return zoom(img, (fy, fx, 1), order=1)

    def _augment(self, img):
        """Light augmentation, see augment.py for details."""
        return augment_image(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.images_dir, row["image_id"] + ".dcm")

        try:
            img = preprocess_dicom(path, self.windows)
        except Exception:
            # A few files in the dataset are broken. Use a black image so
            # training keeps going instead of crashing.
            img = np.zeros((self.image_size, self.image_size, 3), dtype=np.float32)

        img = self._resize(img)
        if self.augment:
            img = self._augment(img)
        x = normalize_imagenet(img)

        y = row[self.classes].values.astype(np.float32)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()
