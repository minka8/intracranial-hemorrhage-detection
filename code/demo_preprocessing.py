"""
Shows the preprocessing on a made-up CT slice, so it can be tried without
the RSNA dataset. The script draws a simple head with a bleed in Hounsfield
units, saves it as a DICOM file, runs it through the preprocessing and saves
a picture of the three windows next to the combined RGB image.

Run it with: python demo_preprocessing.py
"""

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import dicom_to_hu, apply_window, make_3channel, WINDOWS


def make_synthetic_dicom(path):
    """Draw a simple axial head slice with a bleed and save it as DICOM."""
    N = 256
    yy, xx = np.mgrid[0:N, 0:N]
    cx, cy = N / 2, N / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    hu = np.full((N, N), -1000.0)
    hu[r < 120] = 18  # soft tissue
    hu[(r >= 108) & (r < 120)] = 1300  # skull
    hu[r < 105] = 35  # brain
    hem = (((xx - (cx + 35)) / 18) ** 2 + ((yy - cy) / 14) ** 2) < 1
    hu[hem & (r < 105)] = 68  # bleed, slightly brighter than brain
    hu += np.random.RandomState(0).randn(N, N) * 2

    # Go back from HU to stored pixel values, the reverse of slope and intercept.
    intercept, slope = -1024.0, 1.0
    px = ((hu - intercept) / slope).astype(np.int16)

    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    ds.preamble = b"\x00" * 128
    ds.PixelData = px.tobytes()
    ds.Rows, ds.Columns = N, N
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 1
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(path, enforce_file_format=False)
    return path


def main():
    path = "synthetic_slice.dcm"
    make_synthetic_dicom(path)
    print("Saved synthetic DICOM:", path)

    dcm = pydicom.dcmread(path)
    hu = dicom_to_hu(dcm)
    print("HU range:", round(hu.min(), 1), "to", round(hu.max(), 1))

    img3 = make_3channel(hu, WINDOWS)
    print("3-channel image:", img3.shape, "range", img3.min(), img3.max())

    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    for a, (name, (wl, ww)) in zip(ax[:3], WINDOWS.items()):
        a.imshow(apply_window(hu, wl, ww), cmap="gray", vmin=0, vmax=1)
        a.set_title(f"{name} ({wl}/{ww})"); a.axis("off")
    ax[3].imshow(img3); ax[3].set_title("RGB composite"); ax[3].axis("off")
    plt.tight_layout()
    plt.savefig("demo_preprocessing_output.png", dpi=110, bbox_inches="tight")
    print("Saved image: demo_preprocessing_output.png")


if __name__ == "__main__":
    main()
