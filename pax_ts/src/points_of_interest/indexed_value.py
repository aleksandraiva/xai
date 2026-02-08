import numpy as np


def get_indexed_value(time_series, index):
    if time_series.ndim == 1:
        i = index
    else:
        i = np.full(time_series.shape[:-1], index)
    return i, time_series[..., index]


def change_indexed_value(time_series, scale_parameter, index, width=2, softness=1):
    M = time_series[..., index : index + 1]  # keep dims
    M_prime = M + np.abs(M) * scale_parameter

    # Region around the peak
    start, end = max(0, index - width), min(time_series.shape[-1], index + width + 1)
    # Compute a smooth transition in this region
    positional_weight = np.exp(
        -softness * np.linspace(-1, 1, 2 * width + 1) ** 2
    )  # Gaussian-like weight function, needs to be truncated accordingly
    if end - start != 2 * width + 1:
        # Need to truncate positional_weight
        if end == time_series.shape[-1]:  # Truncate end
            positional_weight = positional_weight[: end - start]
        elif start == 0:  # Truncate start
            positional_weight = positional_weight[start - end :]
    amplitude_weight = np.minimum(np.abs(M), np.abs(time_series[..., start:end])) / (
        np.maximum(np.abs(M), np.abs(time_series[..., start:end])) + np.finfo(float).eps
    )
    weight = positional_weight * amplitude_weight

    out = time_series.copy()
    out[..., start:end] += (M_prime - M) * weight
    return out


def get_indexed_value_difference_percentual(time_series_a, time_series_b, index):
    if time_series_a.ndim == 1:
        i = 0
    else:
        i = np.zeros(time_series_a.shape[:-1])
    return i, (time_series_b[..., index] + np.finfo(float).eps) / (
        time_series_a[..., index] + np.finfo(float).eps
    )


def get_indexed_value_difference(time_series_a, time_series_b, index):
    if time_series_a.ndim == 1:
        i = 0
    else:
        i = np.zeros(time_series_a.shape[:-1])
    return i, time_series_b[..., index] - time_series_a[..., index]
