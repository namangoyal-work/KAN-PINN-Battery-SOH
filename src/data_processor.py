"""Per-cycle signal preprocessing: resampling, scaling and feature assembly."""

import numpy as np
from scipy.interpolate import interp1d


class BatteryDataProcessor:
    """Resamples raw voltage/temperature curves onto a fixed grid.

    Each discharge cycle becomes a 2050-dim vector:
    1024 voltage samples + 1024 temperature samples (both min-max scaled and
    clipped to [0, 1]) + discharge time + normalized cycle index.
    """

    def __init__(self):
        self.v_min, self.v_max = 2.0, 3.6
        self.t_min, self.t_max = 26.0, 42.0
        self.target_length = 1024

    def interpolate_and_scale(
        self,
        time_raw: np.ndarray,
        voltage_raw: np.ndarray,
        temp_raw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        time_uniform = np.linspace(time_raw[0], time_raw[-1], self.target_length)
        f_voltage = interp1d(time_raw, voltage_raw, kind="linear", fill_value="extrapolate")
        f_temp = interp1d(time_raw, temp_raw, kind="linear", fill_value="extrapolate")
        v_scaled = (f_voltage(time_uniform) - self.v_min) / (self.v_max - self.v_min)
        t_scaled = (f_temp(time_uniform) - self.t_min) / (self.t_max - self.t_min)
        return np.clip(v_scaled, 0.0, 1.0), np.clip(t_scaled, 0.0, 1.0)

    def build_feature_vector(
        self,
        v_scaled: np.ndarray,
        t_scaled: np.ndarray,
        discharge_time: float,
        cycle_norm: float,
    ) -> np.ndarray:
        scalars = np.array([discharge_time, cycle_norm])
        return np.concatenate([v_scaled, t_scaled, scalars])
