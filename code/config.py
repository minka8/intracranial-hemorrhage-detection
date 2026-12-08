"""
Project settings. Paths, hyperparameters and the list of architectures to
compare are all kept here so experiments are easy to repeat and adjust.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # Paths, set up for Kaggle by default.
    data_dir: str = "/kaggle/input/rsna-intracranial-hemorrhage-detection"
    train_images: str = "stage_2_train"  # folder with the .dcm files
    train_labels: str = "stage_2_train.csv"
    output_dir: str = "./output"

    # The 6 labels. "any" means any kind of bleed.
    classes: List[str] = field(default_factory=lambda: [
        "epidural", "intraparenchymal", "intraventricular",
        "subarachnoid", "subdural", "any",
    ])
    # Class weights from the official metric, where "any" counts twice.
    class_weights: List[float] = field(default_factory=lambda: [1, 1, 1, 1, 1, 2])

    # Preprocessing
    image_size: int = 224  # 224 or 512
    use_3_windows: bool = True  # brain, subdural and bone windows

    # Training
    batch_size: int = 32
    epochs: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 4
    val_fraction: float = 0.1
    # Number of images to sample so training fits on one GPU.
    # Set to None to use the whole dataset.
    sample_size: int = 60000
    seed: int = 42

    # Architectures to compare, using timm model names.
    architectures: List[str] = field(default_factory=lambda: [
        "resnet50",
        "densenet121",
        "efficientnet_b0",
        "efficientnet_b3",
        "seresnext50_32x4d",
    ])

    # Sequence model settings
    seq_hidden: int = 256
    seq_layers: int = 2


CFG = Config()
