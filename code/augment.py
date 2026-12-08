"""
Light augmentation for 3-channel CT images with values in [0, 1].

Only small changes that still look like a real scan are used: a random
left-right flip, rotation up to 10 degrees, zoom between 0.9 and 1.1, a shift
of up to 8% and small gamma and brightness changes. There is no vertical flip
because an upside-down axial slice makes no anatomical sense, and no shear or
elastic deformation.
"""

import numpy as np
from scipy.ndimage import rotate, shift, zoom


def _zoom_keep_size(img, z):
    """Zoom by factor z and bring the image back to its original size,
    cropping the center when zooming in and padding when zooming out."""
    h, w = img.shape[:2]
    zimg = zoom(img, (z, z, 1), order=1)
    zh, zw = zimg.shape[:2]
    out = np.zeros((h, w, img.shape[2]), dtype=img.dtype)
    if z >= 1.0:
        y0, x0 = (zh - h) // 2, (zw - w) // 2
        out = zimg[y0:y0 + h, x0:x0 + w, :]
    else:
        y0, x0 = (h - zh) // 2, (w - zw) // 2
        out[y0:y0 + zh, x0:x0 + zw, :] = zimg
    # Rounding in zoom can be off by a pixel, so fix the size if needed.
    if out.shape[:2] != (h, w):
        out = zoom(out, (h / out.shape[0], w / out.shape[1], 1), order=1)
    return out


def augment_image(img, rng=None, p_hflip=0.5, max_rotate=10.0,
                  max_shift=0.08, zoom_range=(0.9, 1.1),
                  gamma_range=(0.85, 1.18), brightness=0.08):
    """Return an augmented copy of an (H, W, 3) image in [0, 1]."""
    if rng is None:
        rng = np.random
    out = img.astype(np.float32)

    if rng.rand() < p_hflip:
        out = out[:, ::-1, :]

    if max_rotate > 0:
        ang = rng.uniform(-max_rotate, max_rotate)
        out = rotate(out, ang, axes=(0, 1), reshape=False, order=1, mode="nearest")

    z = rng.uniform(*zoom_range)
    if abs(z - 1.0) > 1e-3:
        out = _zoom_keep_size(out, z)

    if max_shift > 0:
        h, w = out.shape[:2]
        sy = rng.uniform(-max_shift, max_shift) * h
        sx = rng.uniform(-max_shift, max_shift) * w
        out = shift(out, (sy, sx, 0), order=1, mode="nearest")

    # Small gamma and brightness changes.
    out = np.clip(out, 0, 1) ** rng.uniform(*gamma_range)
    if brightness > 0:
        out = out + rng.uniform(-brightness, brightness)

    return np.clip(out, 0, 1).astype(np.float32).copy()


if __name__ == "__main__":
    x = np.random.RandomState(0).rand(64, 64, 3).astype(np.float32)
    y = augment_image(x, rng=np.random.RandomState(1))
    print("input", x.shape, "output", y.shape, "range", round(float(y.min()), 3),
          round(float(y.max()), 3))
