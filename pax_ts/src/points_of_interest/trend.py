import numpy as np
from scipy.ndimage import convolve1d
from pax_ts.src.utility import slim_acf


def get_trend(time_series, seasonality=None):
    if seasonality is None:
        print("[INFO] no seasonality provided, estimating seasonality based on acf")
        sample = time_series[(0,) * (time_series.ndim - 1)]
        seasonalities = _get_seasonality(sample)
        if len(seasonalities) == 0:
            print("[WARN] no seasonalities found, using default kernel size of 5")
            kernel_size = 5  # Default value
        else:
            # Highest frequency seasonality is kernel size
            kernel_size = seasonalities[0]
    else:
        kernel_size = seasonality
    kernel = np.ones(kernel_size) / kernel_size
    trend = convolve1d(time_series, kernel, axis=-1, mode="nearest")
    # X values for linear fit
    x = np.arange(trend.shape[-1], dtype=np.float64)

    # Fit poly1 for each "row" along the last axis
    def fit_poly1(data, x):
        Y = data.reshape(-1, x.size)  # flatten all leading dims
        N = x.size
        Sx = x.sum()
        Sxx = np.dot(x, x)
        den = N * Sxx - Sx * Sx

        Sy = Y.sum(axis=1)  # shape (rows,)
        Sxy = Y @ x  # matrix‑vector product (rows,)

        slopes = (N * Sxy - Sx * Sy) / den  # shape (rows,)
        return slopes.reshape(data.shape[:-1])

    # Apply to each row depending on ndim
    if trend.ndim == 1:
        slope = fit_poly1(trend, x)
    else:
        # Apply fit_poly1 along axis=-1
        slope = np.apply_along_axis(fit_poly1, axis=-1, arr=trend, x=x)

    return None, slope


def change_trend(time_series, scale_parameter, seasonality=None, fixation="left"):
    n = time_series.shape[-1]
    if seasonality is None:
        print("[INFO] no seasonality provided, estimating seasonality based on acf")
        sample = time_series[(0,) * (time_series.ndim - 1)]
        seasonalities = _get_seasonality(sample)
        if len(seasonalities) == 0:
            print("[WARN] no seasonalities found, using default kernel size of 5")
            kernel_size = 5
        else:
            kernel_size = seasonalities[
                0
            ]  # Highest frequency seasonality is kernel size
    else:
        kernel_size = seasonality

    kernel = np.ones(kernel_size) / kernel_size
    trend = convolve1d(time_series, kernel, axis=-1, mode="nearest")

    # X values for linear fit
    x = np.arange(trend.shape[-1])

    # Fit poly1 for each "row" along the last axis
    def fit_poly1(data, x):
        Y = data.reshape(-1, x.size)  # flatten all leading dims
        N = x.size
        Sx = x.sum()
        Sxx = np.dot(x, x)
        den = N * Sxx - Sx * Sx

        Sy = Y.sum(axis=1)  # shape (rows,)
        Sxy = Y @ x  # matrix‑vector product (rows,)

        slopes = (N * Sxy - Sx * Sy) / den  # shape (rows,)
        intercepts = (Sy - slopes * Sx) / N
        return slopes.reshape(data.shape[:-1]), intercepts.reshape(data.shape[:-1])

    # Apply to each row depending on ndim
    if trend.ndim == 1:
        slope, intercept = fit_poly1(trend, x)
    else:
        out = np.apply_along_axis(fit_poly1, axis=-1, arr=trend, x=x)
        slope = out[..., 0:1]
        intercept = out[..., 1:]

    if fixation == "left":
        new_intercept, new_slope = _change_trend_left_fixed(
            intercept, slope, n, scale_parameter
        )
    elif fixation == "right":
        new_intercept, new_slope = _change_trend_right_fixed(
            intercept, slope, n, scale_parameter
        )
    elif fixation == "symmetric":
        new_intercept, new_slope = _change_trend_symmetric(
            intercept, slope, n, scale_parameter
        )
    else:
        print("[ERROR] Unrecognized fixation type")
        return None

    return (
        time_series
        - (slope * np.arange(n) + intercept)
        + (new_slope * np.arange(n) + new_intercept)
    )


def get_trend_difference_percentual(time_series_a, time_series_b, seasonality=None):
    slope_a = get_trend(time_series_a, seasonality)[1]
    slope_b = get_trend(time_series_b, seasonality)[1]
    return None, 1 + (slope_b - slope_a) / (np.abs(slope_a) + np.finfo(float).eps)


def get_trend_difference(time_series_a, time_series_b, seasonality=None):
    slope_a = get_trend(time_series_a, seasonality)[1]
    slope_b = get_trend(time_series_b, seasonality)[1]
    return None, slope_b - slope_a


## Helper functions


def _get_seasonality(time_series):
    """
    Estimate the seasonality of a time series using autocorrelation.
    The function computes the autocorrelation of the time series and identifies
    the points where the autocorrelation changes from positive to negative.
    Args:
        time_series (np.ndarray): The input time series data.
    Returns:
        list: A list of seasonality points.
    """

    autocorrelation = slim_acf(time_series, nlags=int(len(time_series) * 0.8))
    grad = np.gradient(autocorrelation)
    seasonality_points = []
    for index, a, b in zip(np.arange(len(grad) - 1) + 1, grad[:-1], grad[1:]):
        if a > 0 and b <= 0:
            # Check for multiple
            is_multiple = False
            for s in seasonality_points:
                if index % s == 0:
                    is_multiple = True
            if not is_multiple:
                seasonality_points.append(index)
    return seasonality_points


def _change_trend_symmetric(intercept, slope, n, scale_parameter):
    """
    Change the trend of a time series symmetrically.
    The change is applied to both the intercept and the end value.
    Args:
        intercept (float): The intercept of the trend.
        slope (float): The slope of the trend.
        n (int): The length of the time series.
        scale_parameter (float): The rate at which to change the trend.
    Returns:
        tuple: A tuple containing the new intercept and end value.
    """
    c_rates = np.full_like(slope, scale_parameter, dtype=np.float64)
    # flip sign for all negative slopes
    c_rates[slope < 0] = -scale_parameter
    sc = slope * c_rates
    new_intercept = intercept - (n - 1) * sc / 2
    new_slope = slope + sc
    return new_intercept, new_slope


def _change_trend_right_fixed(intercept, slope, n, scale_parameter):
    """
    Change the trend of a time series to the left.
    The change is applied to the intercept only.
    Args:
        intercept (float): The intercept of the trend.
        slope (float): The slope of the trend.
        n (int): The length of the time series.
        scale_parameter (float): The rate at which to change the trend.
    Returns:
        tuple: A tuple containing the new intercept and end value.
    """
    c_rates = np.full_like(slope, scale_parameter, dtype=np.float64)
    # flip sign for all negative slopes
    c_rates[slope < 0] = -scale_parameter
    sc = slope * c_rates
    new_intercept = intercept - (n - 1) * sc
    new_slope = slope + sc
    return new_intercept, new_slope


def _change_trend_left_fixed(intercept, slope, n, scale_parameter):
    """
    Change the trend of a time series to the right.
    The change is applied to the end value only.
    Args:
        intercept (float): The intercept of the trend.
        slope (float): The slope of the trend.
        n (int): The length of the time series.
        scale_parameter (float): The rate at which to change the trend.
    Returns:
        tuple: A tuple containing the new intercept and end value.
    """
    c_rates = np.full_like(slope, scale_parameter, dtype=np.float64)
    # flip sign for all negative slopes
    c_rates[slope < 0] = -scale_parameter
    new_slope = slope + (slope * c_rates)
    return intercept, new_slope
