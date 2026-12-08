"""
Sequence model over the slices of a scan, based on the idea from SeuTao's
winning RSNA solution.

A bleed usually shows up on several neighboring slices, so looking at the
slices around the current one helps. A CNN first turns every slice into a
feature vector, and a bidirectional LSTM then reads those vectors in order
and predicts the 6 labels for each slice. This usually gives a noticeably
lower log loss than classifying each slice on its own.
"""

import torch
import torch.nn as nn


class SequenceClassifier(nn.Module):
    def __init__(self, feat_dim, hidden=256, num_layers=2, num_classes=6,
                 dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=feat_dim, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, feats, lengths=None):
        """
        feats has shape (scans, slices, features). Returns logits with shape
        (scans, slices, 6). Pass lengths when scans have different numbers
        of slices and were padded.
        """
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                feats, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        else:
            out, _ = self.lstm(feats)
        return self.head(out)


if __name__ == "__main__":
    # Check the output shape on random features.
    B, T, F = 4, 30, 512
    m = SequenceClassifier(feat_dim=F)
    x = torch.randn(B, T, F)
    print("Output shape:", m(x).shape)  # should be (4, 30, 6)
