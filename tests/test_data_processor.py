import numpy as np

from src.data_processor import BatteryDataProcessor


def test_interpolate_and_scale_shapes_and_range():
    processor = BatteryDataProcessor()
    n = 500
    time = np.arange(n, dtype=float)
    voltage = np.linspace(3.6, 2.0, n)
    temp = np.linspace(30.0, 40.0, n)

    v_scaled, t_scaled = processor.interpolate_and_scale(time, voltage, temp)

    assert v_scaled.shape == (processor.target_length,)
    assert t_scaled.shape == (processor.target_length,)
    assert v_scaled.min() >= 0.0 and v_scaled.max() <= 1.0
    assert t_scaled.min() >= 0.0 and t_scaled.max() <= 1.0


def test_out_of_range_signals_are_clipped():
    processor = BatteryDataProcessor()
    time = np.arange(20, dtype=float)
    voltage = np.full(20, 5.0)  # above v_max
    temp = np.full(20, 10.0)  # below t_min

    v_scaled, t_scaled = processor.interpolate_and_scale(time, voltage, temp)

    assert np.all(v_scaled == 1.0)
    assert np.all(t_scaled == 0.0)


def test_feature_vector_is_2050_dimensional():
    processor = BatteryDataProcessor()
    v = np.zeros(processor.target_length)
    t = np.zeros(processor.target_length)

    features = processor.build_feature_vector(v, t, discharge_time=10.0, cycle_norm=0.5)

    assert features.shape == (2 * processor.target_length + 2,)
    assert features[-2] == 10.0
    assert features[-1] == 0.5
