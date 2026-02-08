import numpy as np


def get_mean(time_series):
    return None, np.mean(time_series, axis=-1)


def change_mean(time_series, scale_parameter):
    mean = np.mean(time_series, axis=-1, keepdims=True)
    return time_series + scale_parameter * np.abs(mean)


def get_mean_difference_percentual(time_series_a, time_series_b):
    return None, np.mean(time_series_b, axis=-1) / (
        np.mean(time_series_a, axis=-1) + np.finfo(float).eps
    )


def get_mean_difference(time_series_a, time_series_b):
    return None, np.mean(time_series_b, axis=-1) - np.mean(time_series_a, axis=-1)
