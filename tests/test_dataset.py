import numpy as np
import torch

from src.dataset import BatterySOHDataset


def test_dataset_converts_soh_to_capacity_loss():
    features = np.zeros((4, 2050))
    soh = np.array([1.0, 0.95, 0.9, 0.8])
    t_norm = np.array([0.0, 0.1, 0.2, 0.3])

    dataset = BatterySOHDataset(features, soh, t_norm)

    assert len(dataset) == 4
    x, t, u_true, idx = dataset[1]
    assert x.shape == (2050,)
    assert t.shape == (1,)
    assert u_true.shape == (1,)
    assert idx == 1
    assert torch.isclose(u_true, torch.tensor([0.05]))
