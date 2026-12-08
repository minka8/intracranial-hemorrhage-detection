"""
Preprocessing of DICOM CT images for intracranial hemorrhage detection (RSNA).

This is the main module of the project. It reads a DICOM file, converts the
pixels to Hounsfield units, fixes the intercept problem that some scanners in
the RSNA dataset have, applies the brain, subdural and bone windows, and stacks
the three windows into a 3-channel image that pretrained networks can take.

The window values are standard radiology settings (Goldman, 2007). The idea of
using three windows as three channels comes from the top RSNA solutions, for
example SeuTao's first-place entry.
"""

import numpy as np
import pydicom


# Windows as (level, width) in Hounsfield units. The level is the center of
# the window and the width is how wide a range of densities it shows.
WINDOWS = {
    "brain":    (40, 80),  # brain tissue, where most bleeds show up
    "subdural": (80, 200),  # thin blood collections next to the skull
    "bone":     (600, 2800),  # skull and fractures
}

# A soft tissue window that is sometimes used in place of the bone window.
SOFT_TISSUE = (40, 380)


def _get_dicom_value(dcm, attr, default):
    """Read a DICOM attribute that may be missing or stored as a list."""
    val = getattr(dcm, attr, default)
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        return val[0]
    return val


def correct_intercept(dcm, hu):
    """
    Fix the wrap-around problem found in part of the RSNA data.

    On some scanners the stored pixel values overflow 12 bits, so after
    applying slope and intercept they turn into very negative HU values.
    If the intercept is around -1000 and the image has values below -2000,
    we treat it as wrapped and add 4096 to the affected pixels.

    Takes the DICOM dataset and the HU image and returns the corrected image.
    """
    intercept = float(_get_dicom_value(dcm, "RescaleIntercept", -1024))
    # A wrapped image has very low values where there should be dense tissue.
    if intercept > -1100 and (hu.min() < -2000):
        hu = hu.copy()
        hu[hu < -1000] += 4096
    return hu


def dicom_to_hu(dcm):
    """
    Convert the DICOM pixel array to Hounsfield units using
    HU = pixel * RescaleSlope + RescaleIntercept, then apply the intercept fix.
    Returns a float32 array.
    """
    pixels = dcm.pixel_array.astype(np.float32)
    slope = float(_get_dicom_value(dcm, "RescaleSlope", 1.0))
    intercept = float(_get_dicom_value(dcm, "RescaleIntercept", -1024.0))
    hu = pixels * slope + intercept
    hu = correct_intercept(dcm, hu)
    return hu


def apply_window(hu, window_level, window_width):
    """
    Apply one window to an HU image and scale the result to [0, 1].

    Anything below the bottom of the window becomes 0, anything above the top
    becomes 1, and values in between are scaled linearly.
    """
    lo = window_level - window_width / 2.0
    hi = window_level + window_width / 2.0
    windowed = (hu - lo) / (hi - lo)
    return np.clip(windowed, 0.0, 1.0)


def make_3channel(hu, windows=None):
    """
    Apply three windows and stack them as the three channels of an image, so
    it has the same shape as the ImageNet input of pretrained networks.
    Returns an (H, W, 3) float32 array with values in [0, 1].
    """
    if windows is None:
        windows = WINDOWS
    channels = [apply_window(hu, wl, ww) for (wl, ww) in windows.values()]
    return np.stack(channels, axis=-1).astype(np.float32)


def preprocess_dicom(path, windows=None):
    """
    Run the whole preprocessing on one .dcm file: read it, convert to HU,
    fix the intercept and build the 3-channel image. If no windows are given,
    the default WINDOWS are used. Returns an (H, W, 3) float32 array.
    """
    dcm = pydicom.dcmread(path)
    hu = dicom_to_hu(dcm)
    return make_3channel(hu, windows)


def normalize_imagenet(img_3ch):
    """
    Normalize with the ImageNet mean and std, which pretrained networks expect.
    Takes an (H, W, 3) image in [0, 1] and returns it as (3, H, W) for PyTorch.
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    out = (img_3ch - mean) / std
    return np.transpose(out, (2, 0, 1))  # channels first


if __name__ == "__main__":
    # Quick check that the pipeline runs on a made-up DICOM, so it can be
    # tested without downloading the dataset.
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    import datetime

    arr = (np.random.rand(64, 64) * 2000).astype(np.int16)
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.PixelData = arr.tobytes()
    ds.Rows, ds.Columns = 64, 64
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 1
    ds.RescaleSlope = 1
    ds.RescaleIntercept = -1024
    hu = dicom_to_hu(ds)
    img3 = make_3channel(hu)
    print("HU range:", hu.min(), hu.max())
    print("3-channel image shape:", img3.shape, "range:", img3.min(), img3.max())
    print("Preprocessing test passed.")
