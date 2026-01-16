# src/utils.py
import numpy as np

def normalize_array(x, mean=None, std=None):
    x = np.array(x, dtype=float)
    if mean is None:
        mean = x.mean(axis=0)
    if std is None:
        std = x.std(axis=0) + 1e-8
    return (x - mean) / std, mean, std

def prob_to_text(p, threshold=0.5):
    return "CALIBRATE" if p >= threshold else "HOLD"