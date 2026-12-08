"""
Pretrained models for the 6-output classification task.

Models come from the timm library with ImageNet weights. The original
classifier is replaced with a new one that has 6 outputs and the whole
network is then fine-tuned.
"""

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None


def build_model(arch_name, num_classes=6, pretrained=True):
    """
    Create a pretrained network with a new 6-output classifier.
    There is no sigmoid at the end because BCEWithLogitsLoss applies it
    internally, which is more numerically stable.
    """
    if timm is None:
        raise ImportError("The 'timm' library is required (pip install timm).")
    model = timm.create_model(arch_name, pretrained=pretrained,
                              num_classes=num_classes)
    return model


def freeze_backbone(model, freeze=True):
    """
    Freeze everything except the classifier, so only the new head is trained.
    Handy for comparing a frozen backbone against full fine-tuning.
    """
    classifier = model.get_classifier()
    for p in model.parameters():
        p.requires_grad = not freeze
    for p in classifier.parameters():
        p.requires_grad = True
    return model


class CNNFeatureExtractor(nn.Module):
    """
    Pretrained network that returns a feature vector instead of predictions.
    The sequence model in sequence_model.py uses these features for every
    slice of a scan and passes them through a BiLSTM.
    """
    def __init__(self, arch_name, pretrained=True):
        super().__init__()
        if timm is None:
            raise ImportError("The 'timm' library is required.")
        self.backbone = timm.create_model(arch_name, pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        self.feat_dim = self.backbone.num_features

    def forward(self, x):
        return self.backbone(x)  # shape (batch, feat_dim)
