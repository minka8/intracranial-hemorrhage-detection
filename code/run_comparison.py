"""
Main script of the project. It loads the labels, splits off a validation set,
then trains every architecture listed in the config and records its best
weighted log loss and AUC. At the end it prints a comparison table and saves
it as a CSV file.

Run it on Kaggle with a GPU enabled: python run_comparison.py
"""

import os
import json
import numpy as np
import pandas as pd

from config import CFG
from dataset import build_label_frame, RSNADataset
from models import build_model
from train import train_model, compute_pos_weight


def main():
    np.random.seed(CFG.seed)
    os.makedirs(CFG.output_dir, exist_ok=True)

    # Load labels.
    csv_path = os.path.join(CFG.data_dir, CFG.train_labels)
    labels = build_label_frame(csv_path, CFG.classes)

    # Use a random subset so training doesn't take too long.
    if CFG.sample_size is not None and len(labels) > CFG.sample_size:
        labels = labels.sample(CFG.sample_size, random_state=CFG.seed)
    labels = labels.reset_index(drop=True)

    # Split into training and validation.
    n_val = int(len(labels) * CFG.val_fraction)
    perm = np.random.permutation(len(labels))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_df = labels.iloc[train_idx].reset_index(drop=True)
    val_df = labels.iloc[val_idx].reset_index(drop=True)
    print(f"Train: {len(train_df)}  Validation: {len(val_df)}")

    images_dir = os.path.join(CFG.data_dir, CFG.train_images)
    train_ds = RSNADataset(train_df, images_dir, CFG.image_size,
                           augment=True, classes=CFG.classes)
    val_ds = RSNADataset(val_df, images_dir, CFG.image_size,
                         augment=False, classes=CFG.classes)

    # Class weights are computed from the training set only.
    pos_weight = compute_pos_weight(train_df, CFG.classes)

    # Train each architecture.
    rows = []
    for arch in CFG.architectures:
        print("\n" + "=" * 60)
        print("Architecture:", arch)
        print("=" * 60)
        model = build_model(arch, num_classes=len(CFG.classes), pretrained=True)
        result = train_model(model, train_ds, val_ds, CFG, log_prefix=arch,
                             pos_weight=pos_weight)

        best = result["best"]
        auc_any = best["aucs"].get(CFG.classes.index("any"), float("nan"))
        rows.append({
            "architecture": arch,
            "best_val_logloss": round(best["val_loss"], 4),
            "best_epoch": best["epoch"] + 1,
            "AUC_any": round(auc_any, 4),
        })
        # Keep the loss history for the learning curve plots.
        with open(os.path.join(CFG.output_dir, f"{arch}_history.json"), "w") as f:
            json.dump(result["history"], f)

    # Print and save the comparison table.
    df = pd.DataFrame(rows).sort_values("best_val_logloss")
    print("\n\nCOMPARISON RESULTS")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(CFG.output_dir, "comparison.csv"), index=False)
    print("\nResults saved to", CFG.output_dir)


if __name__ == "__main__":
    main()
