# Intracranial Hemorrhage Detection on CT Scans

DICOM preprocessing and a comparison of pretrained CNN architectures for detecting
intracranial hemorrhage on non-contrast head CT.

Project for the course **Biomedical Image Analysis (13E054ABS)**, School of Electrical
Engineering, University of Belgrade, June 2026.

**Authors:** Lazar Tanasković, Mina Miletić, Natalija Stanić
**Supervisor:** Prof. Dr. Milica Janković

## Overview

Intracranial hemorrhage is bleeding inside the skull, and even a small bleed can be fatal
if it isn't caught in time. Radiologists find it by reading a non-contrast head CT slice by
slice, which takes several minutes per patient. Automatic detection could speed up triage
and reduce missed cases.

The project has two parts:

1. **Preprocessing of DICOM slices** (the main focus). Raw pixels are converted to Hounsfield
   units, a known intercept artifact in the RSNA data is corrected, three standard CT windows
   are applied and stacked into a 3-channel image that pretrained networks can use.
2. **Classification.** A pretrained CNN (transfer learning) predicts six probabilities per slice:
   any hemorrhage and five subtypes. Five architectures are compared. The design follows the
   first-place solution of the RSNA 2019 challenge [5], which adds a sequence model over the
   slices of a scan.

![Block diagram of the system](figures/fig_block_diagram.png)

## Dataset

[RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection)
(Kaggle, 2019). It contains more than 25,000 head CT exams from several institutions, annotated
by over 60 neuroradiologists [1]. Each slice is labeled for any hemorrhage and five subtypes:
epidural, subdural, subarachnoid, intraparenchymal and intraventricular.

The data is not included in this repository. Downloading it requires accepting the competition
rules on Kaggle. Because of limited compute, the experiments below used a subset of 1,312 CT scans
with stronger augmentation.

## Preprocessing

Pixel values are converted to Hounsfield units with `HU = pixel * RescaleSlope + RescaleIntercept`.
Air is around -1000 HU, water 0 HU, bone above +1000 HU and fresh blood around 60 to 80 HU.

Three windows are then applied, each highlighting different tissue:

| Window | Level (HU) | Width (HU) | Shows |
|--------|-----------:|-----------:|-------|
| Brain | 40 | 80 | brain tissue and fresh blood |
| Subdural | 80 | 200 | subdural collections |
| Bone | 600 | 2800 | skull |

The three windowed images are scaled to [0, 1] and stacked as the channels of one RGB image,
which matches the ImageNet input of pretrained networks.

![The same slice through the three windows and the RGB composite](figures/fig_windowing_ct.png)

The HU histogram of a real slice shows that most pixels fall around soft tissue and blood,
which is the range the brain and subdural windows cover.

![HU histogram with window ranges](figures/fig_hu_histogram.png)

## Architectures

| Architecture | Main idea |
|--------------|-----------|
| ResNet50 [8] | Residual connections make very deep networks trainable |
| DenseNet121 [9] | Each layer is connected to all previous layers in its block |
| EfficientNet-B0 / B3 [10] | Depth, width and resolution are scaled together |
| SE-ResNeXt50 [11], [12] | Grouped convolutions plus squeeze-and-excitation channel weighting |

Each network starts from ImageNet weights, and its last layer is replaced with a 6-output layer
with a sigmoid, since this is multi-label classification.

## Results

Models were evaluated with the official challenge metric, weighted log loss (lower is better,
"any" counts twice), and with AUC for detecting any hemorrhage (higher is better).

| Architecture | Weighted log loss | AUC (any) |
|--------------|------------------:|----------:|
| SE-ResNeXt50 | **0.2159** | 0.846 |
| DenseNet121 | 0.2836 | **0.881** |
| EfficientNet-B3 | 0.3152 | 0.755 |
| ResNet50 | 0.3843 | 0.833 |
| EfficientNet-B0 | 0.4299 | 0.779 |

![Architecture comparison](figures/fig_comparison.png)

SE-ResNeXt50 had the lowest loss and was picked as the main model, while DenseNet121 had the
highest AUC. The two metrics disagree because log loss also penalizes poorly calibrated
probabilities, while AUC only measures ranking.

For SE-ResNeXt50, intraventricular bleeds were the easiest to detect (AUC 0.929) and subdural
(0.769) and subarachnoid (0.776) the hardest. Those bleeds are thin and spread along the surface
of the brain with weak contrast, which matches what other studies report [2].

![AUC per hemorrhage type](figures/fig_auc_per_class.png)

Training loss falls steadily over eight epochs. Validation loss levels off instead of rising,
so with augmentation and class weighting the model did not overfit.

![Learning curves for SE-ResNeXt50](figures/fig_learning_curves.png)

These numbers are well below the original winning solution [5], which was expected. That
solution used the full dataset and an ensemble of networks, while this project used a small
subset, heavier augmentation and single models. The relative behavior of the models and the
difficulty of each hemorrhage type still agree with the literature.

## Repository structure

| Path | Description |
|------|-------------|
| `code/preprocessing.py` | DICOM to HU, intercept correction, three windows, RGB image |
| `code/dataset.py` | PyTorch `Dataset` and conversion of the label CSV to one row per image |
| `code/models.py` | Pretrained models from timm with a 6-output head, and a feature extractor |
| `code/metrics.py` | Weighted log loss and per-class AUC |
| `code/augment.py` | Light augmentation (no vertical flip, no strong deformations) |
| `code/train.py` | Training and validation, with `compute_pos_weight` for class balancing |
| `code/sequence_model.py` | BiLSTM over per-slice features |
| `code/run_comparison.py` | Trains and compares all architectures on the Kaggle data |
| `code/run_local.py` | Same comparison on a local, already preprocessed set of images |
| `code/demo_preprocessing.py` | Preprocessing demo on a synthetic DICOM, no dataset needed |
| `code/config.py` | Paths and hyperparameters |
| `figures/` | Figures used in this README |

## Getting started

Quick check without the dataset:

```bash
cd code
pip install -r requirements.txt
python demo_preprocessing.py   # builds a synthetic CT slice and shows the 3 windows
python preprocessing.py        # preprocessing self-test
python metrics.py              # metric check
```

Running on the full dataset on Kaggle:

1. Add the *rsna-intracranial-hemorrhage-detection* dataset to a notebook and enable the GPU.
2. Check the paths in `code/config.py` (`data_dir`, `train_images`, `train_labels`).
3. Run `python run_comparison.py` from the `code` folder.

The results go to `output/comparison.csv`, with a `*_history.json` file per architecture for
plotting learning curves. `config.sample_size` limits how many images are used so training fits
on one GPU. Set it to `None` to use the whole dataset (about 750,000 slices).

Running on your own preprocessed images: edit the settings at the top of `code/run_local.py`
(image folder, label CSV, file extension and whether the images are already windowed) and run
`python run_local.py`. The label CSV needs one row per image and a column for each of the six
classes.

## Training details

Class imbalance is handled with `pos_weight` in `BCEWithLogitsLoss`. For each class it is the
number of negatives divided by the number of positives in the training set, capped at 50, so rare
subtypes like epidural get more weight. This is separate from the metric weights
`[1, 1, 1, 1, 1, 2]`, where "any" counts twice, and both are applied together.

Augmentation is applied to the training set only: horizontal flip, rotation up to 10 degrees,
zoom between 0.9 and 1.1, shift up to 8% and small gamma and brightness changes. There is no
vertical flip, since an upside-down axial slice has no anatomical meaning.

## Disclaimer

This is a student project made for educational purposes. It is not a medical device and must not
be used for clinical diagnosis.

## References

1. A. E. Flanders et al., "Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge," *Radiology: Artificial Intelligence*, vol. 2, no. 3, e190211, 2020.
2. P. D. Chang et al., "Hybrid 3D/2D Convolutional Neural Network for Hemorrhage Evaluation on Head CT," *American Journal of Neuroradiology*, vol. 39, no. 9, pp. 1609–1616, 2018.
3. H. Lee et al., "An explainable deep-learning algorithm for the detection of acute intracranial haemorrhage from small datasets," *Nature Biomedical Engineering*, vol. 3, no. 3, pp. 173–182, 2019.
4. M. R. Arbabshirani et al., "Advanced machine learning in action: identification of intracranial hemorrhage on computed tomography scans of the head with clinical workflow integration," *npj Digital Medicine*, vol. 1, art. 9, 2018.
5. X. Wang et al., "A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans," *NeuroImage: Clinical*, vol. 32, art. 102785, 2021.
6. M. Burduja, R. T. Ionescu, and N. Verga, "Accurate and Efficient Intracranial Hemorrhage Detection and Subtype Classification in 3D CT Scans with Convolutional and Long Short-Term Memory Neural Networks," *Sensors*, vol. 20, no. 19, art. 5611, 2020.
7. N. T. Nguyen et al., "A CNN-LSTM Architecture for Detection of Intracranial Hemorrhage on CT Scans," in *Proc. MIDL*, 2020, arXiv:2005.10992.
8. K. He et al., "Deep Residual Learning for Image Recognition," in *Proc. CVPR*, 2016, pp. 770–778.
9. G. Huang et al., "Densely Connected Convolutional Networks," in *Proc. CVPR*, 2017, pp. 2261–2269.
10. M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in *Proc. ICML*, 2019, pp. 6105–6114.
11. J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks," in *Proc. CVPR*, 2018, pp. 7132–7141.
12. S. Xie et al., "Aggregated Residual Transformations for Deep Neural Networks," in *Proc. CVPR*, 2017, pp. 1492–1500.
13. J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," in *Proc. CVPR*, 2009, pp. 248–255.
14. D. Mason, "SU-E-T-33: Pydicom: An Open Source DICOM Library," *Medical Physics*, vol. 38, no. 6, p. 3493, 2011.
