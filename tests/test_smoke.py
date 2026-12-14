import numpy as np


def test_csm_scaling_formula():
    sigma_c = np.array([50.0, 100.0])
    T, p, s = np.array([13.0, 13.0]), np.array([5.0, 5.0]), np.array([75.0, 75.0])
    fn = 0.1 * sigma_c * T * p * ((s / p) ** 0.5)
    fr = 0.12 * fn
    se = (2 * np.pi * T * fr) / (s * p)
    assert np.all(fn > 0) and np.all(se > 0) and se[1] > se[0]
