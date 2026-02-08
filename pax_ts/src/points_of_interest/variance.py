import numpy as np


def get_variance(time_series):
    return None, np.var(time_series, axis=-1)


def change_variance(time_series, scale_parameter):
    mean = np.mean(time_series, axis=-1, keepdims=True)
    return (time_series - mean) * np.sqrt(scale_parameter + 1) + mean


def get_variance_difference_percentual(time_series_a, time_series_b):
    return None, np.var(time_series_b, axis=-1) / (
        np.var(time_series_a, axis=-1) + np.finfo(float).eps
    )


def get_variance_difference(time_series_a, time_series_b):
    return None, np.var(time_series_b, axis=-1) - np.var(time_series_a, axis=-1)
