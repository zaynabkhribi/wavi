import numpy as np
import torch
from torch import nn
from .config import N_FEATURES, SIGNS
from .features import mirror


class SignGRU(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, len(SIGNS)))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))


def augment(seq, rng):
    s = seq.copy()
    if rng.random() < 0.5:
        s = mirror(s)
    a, b = rng.integers(0, 4), len(s) - rng.integers(0, 4)    # recadrage temporel
    t = np.linspace(a, b - 1, len(s))
    s = np.stack([np.interp(t, np.arange(len(s)), s[:, j])
                  for j in range(s.shape[1])], axis=1)
    s += rng.normal(0, 0.02, s.shape) * (s != 0)              # bruit
    return s.astype(np.float32)