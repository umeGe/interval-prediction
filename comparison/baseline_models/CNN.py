import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, enc_in, pred_len, channels=64, kernel_size=3, dropout=0.1, seq_len=48, prob=False):
        super().__init__()
        self.pred_len = pred_len
        self.prob = prob
        padding = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(enc_in, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        out_dim = pred_len if not prob else pred_len * 7
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, out_dim),
        )

    def forward(self, x):
        x = x.transpose(2, 1)
        out = self.features(x)
        out = self.head(out)
        if self.prob:
            out = out.view(out.size(0), self.pred_len, 7)
        return out
