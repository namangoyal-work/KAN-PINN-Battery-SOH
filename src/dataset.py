"""PyTorch dataset wrapping preprocessed per-cycle features."""

import numpy as np
import torch
from torch.utils.data import Dataset


class BatterySOHDataset(Dataset):
    """Holds feature vectors, capacity-loss targets and normalized cycle time.

    Args:
        feature_matrix: (N, 2050) per-cycle feature vectors.
        true_soh: (N,) state of health in [0, 1]; converted to capacity
            loss ``u = 1 - SOH`` internally.
        cycle_norm: (N,) normalized cycle index used as physics time ``t``.
    """

    def __init__(
        self,
        feature_matrix: np.ndarray,
        true_soh: np.ndarray,
        cycle_norm: np.ndarray,
    ):
        self.X = torch.tensor(feature_matrix, dtype=torch.float32)
        self.U_true = torch.tensor(1.0 - true_soh, dtype=torch.float32).unsqueeze(1)
        self.t = torch.tensor(cycle_norm, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.t[idx], self.U_true[idx], idx
