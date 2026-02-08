import numpy as np


def get_maximum(time_series):
    """
    Get the maximum value and its index from a time series.
    Assumes the last dimension of the input is the time dimension.

    Args:
        time_series (np.ndarray): The input time series data.
    Returns:
        tuple: A tuple containing the index of the maximum value and the maximum value itself.
    """
    return np.argmax(time_series, axis=-1), np.max(time_series, axis=-1)


def change_maximum(time_series, scale_parameter, width=2, softness=1):
    """
    Change the maximum value of a time series by a given rate.
    The change is applied in a region around the maximum, defined by the width parameter.
    The transition is smoothed using a Gaussian-like weight function.
    Assumes the last dimension of the input is the time dimension.

    Args:
        time_series (np.ndarray): The input time series data.
        scale_parameter (float): The rate at which to change the maximum value.
        width (int): The width of the region around the maximum to apply the change.
        softness (float): The softness of the transition.
    Returns:
        np.ndarray: The modified time series with the maximum value changed.
    """
    input_shape = time_series.shape
    time_series_flat = time_series.reshape(-1, input_shape[-1])
    # Find the highest positive peak index
    peak = np.argmax(time_series_flat, axis=-1)
    M = np.max(time_series_flat, axis=-1)
    M_prime = M + np.abs(M) * scale_parameter

    # Region around the peak
    start, end = np.where(peak - width < 0, 0, peak - width), np.where(
        peak + width + 1 >= time_series_flat.shape[-1],
        time_series_flat.shape[-1],
        peak + width + 1,
    )
    # Compute a smooth transition in this region
    positional_weight = np.exp(
        -softness * np.linspace(-1, 1, 2 * width + 1) ** 2
    )  # Gaussian-like weight function, needs to be truncated accordingly

    out = time_series_flat.copy()
    for i, (s, e) in enumerate(zip(start, end)):
        pos = positional_weight
        if e - s != 2 * width + 1:
            # Need to truncate positional_weight
            if e == time_series_flat.shape[-1]:  # Truncate end
                pos = positional_weight[: e - s]
            elif s == 0:  # Truncate start
                pos = positional_weight[s - e :]
        amplitude_weight = np.minimum(
            np.abs(M[i]), np.abs(time_series_flat[i][s:e])
        ) / (
            np.maximum(np.abs(M[i]), np.abs(time_series_flat[i][s:e]))
            + np.finfo(float).eps
        )
        # amplitude_weight = np.clip((time_series_flat[i][s:e]+np.finfo(float).eps) / (M[i]+np.finfo(float).eps), 0.0, 1.0)
        weight = pos * amplitude_weight
        # Scale only the max region
        out[i][s:e] += (M_prime[i] - M[i]) * weight
    # Reshape back to original shape
    out = out.reshape(input_shape)
    return out


def get_maximum_difference_percentual(time_series_a, time_series_b):
    """
    Get the difference in position of the maximum values and the percentual difference of maximum values between two time series.
    Assumes the last dimension of the input is the time dimension.
    Args:
        time_series_a (np.ndarray): The first time series data.
        time_series_b (np.ndarray): The second time series data.
    Returns:
        tuple: A tuple containing the difference in position of the maximum values and the percentual difference of maximum values.
    """
    argmax_difference = np.argmax(time_series_b, axis=-1) - np.argmax(
        time_series_a, axis=-1
    )
    max_a = np.max(time_series_a, axis=-1)
    max_difference = 1 + (np.max(time_series_b, axis=-1) - max_a) / (
        np.abs(max_a) + np.finfo(float).eps
    )
    return argmax_difference, max_difference


def get_maximum_difference(time_series_a, time_series_b):
    """
    Get the difference in position and value of the maximum values between two time series.
    Assumes the last dimension of the input is the time dimension.
    Args:
        time_series_a (np.ndarray): The first time series data.
        time_series_b (np.ndarray): The second time series data.
    Returns:
        tuple: A tuple containing the difference in position of the maximum values and the percentual difference of maximum values.
    """
    argmax_difference = np.argmax(time_series_b, axis=-1) - np.argmax(
        time_series_a, axis=-1
    )
    max_difference = np.max(time_series_b, axis=-1) - np.max(time_series_a, axis=-1)
    return argmax_difference, max_difference
