"""
Training and validation of a single model. run_comparison.py calls
train_model() once for every architecture in the comparison.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from metrics import weighted_log_loss, auc_per_class
from config import CFG


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_pos_weight(label_df, classes, cap=50.0):
    """
    Compute pos_weight for each class from the training set, so that rare
    positive cases get more weight in BCEWithLogitsLoss.

    For each class the weight is the number of negatives divided by the
    number of positives. Epidural bleeds, for example, are very rare and end
    up with a large weight. The value is capped so a nearly empty class
    can't make training unstable.
    """
    n = len(label_df)
    pos = label_df[classes].sum().values.astype(np.float64)
    pos = np.clip(pos, 1.0, None)  # avoid dividing by zero
    neg = n - pos
    pw = np.clip(neg / pos, 0.0, cap)
    return pw.astype(np.float32)


@torch.no_grad()
def evaluate(model, loader, device, weights):
    """Run the model on the validation set and return the loss and per-class AUC."""
    model.eval()
    all_t, all_p = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_p.append(probs)
        all_t.append(y.numpy())
    y_true = np.concatenate(all_t)
    y_pred = np.concatenate(all_p)
    loss = weighted_log_loss(y_true, y_pred, weights)
    aucs = auc_per_class(y_true, y_pred)
    return loss, aucs


def train_model(model, train_ds, val_ds, cfg=CFG, log_prefix="", pos_weight=None):
    """
    Train a model with BCEWithLogitsLoss and Adam and return its loss history
    and the best validation result.

    pos_weight is the per-class array from compute_pos_weight. Pass None to
    train without class balancing.
    """
    device = _device()
    model = model.to(device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    # The loss uses two kinds of weights. metric_weight matches the official
    # metric, where "any" counts twice. pos_weight gives more weight to the
    # positive examples of rare classes.
    metric_weight = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device)
    pw_tensor = None
    if pos_weight is not None:
        pw_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
        print(f"[{log_prefix}] pos_weight per class:",
              {c: round(float(w), 2) for c, w in zip(cfg.classes, pos_weight)})
    criterion = nn.BCEWithLogitsLoss(weight=metric_weight, pos_weight=pw_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "val_auc_any": []}
    best = {"val_loss": float("inf"), "epoch": -1, "aucs": {}}

    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)

        train_loss = running / len(train_ds)
        val_loss, aucs = evaluate(model, val_loader, device, cfg.class_weights)
        auc_any = aucs.get(cfg.classes.index("any"), float("nan"))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc_any"].append(auc_any)

        if val_loss < best["val_loss"]:
            best.update(val_loss=val_loss, epoch=epoch, aucs=aucs)
            os.makedirs(cfg.output_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(cfg.output_dir, f"{log_prefix}_best.pt"))

        print(f"[{log_prefix}] epoch {epoch+1}/{cfg.epochs}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"AUC(any)={auc_any:.4f}  ({time.time()-t0:.0f}s)")

    return {"history": history, "best": best}
