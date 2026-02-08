import numba as nb
from numba import njit
import numpy as np
from scipy.signal import find_peaks


def find_peaks_padded(time_series, prominence_factor=1, pad_width=3, numba=True):
    """
    Find peaks in a time series using reflection padding to mitigate edge effects.

    This function pads the time series along the last axis with a reflection
    of the adjacent values, applies peak detection on the padded data, adjusts
    the detected indices, and returns peaks in a structure that matches the input.

    Parameters
    ----------
    time_series : array-like
        The input time series data. Can be 1D or have additional dimensions,
        with the last axis representing the time domain.
    prominence_factor : float, optional
        The factor multiplied by the standard deviation of the original (unpadded)
        data to determine the prominence threshold for peak detection.
    pad_width : int, optional
        The number of elements to pad on each side of the time series.

    Returns
    -------
    peaks : numpy.ndarray or object array
        If the input is 1D, an array of detected peak indices is returned.
        For higher dimensions, an object array is returned where each element
        contains the peak indices for that slice.
    """
    # Build pad configuration to pad only the last axis.
    pad_config = [(0, 0)] * (time_series.ndim - 1) + [(pad_width, pad_width)]
    time_series_padded = np.pad(time_series, pad_config, mode="reflect")

    @njit
    def process_slice_numba(slice_1d, prominence_factor):
        """
        Process a single 1D padded time series slice to detect peaks.
        """
        # Compute standard deviation from the original (unpadded) section.
        original_slice = slice_1d[pad_width:-pad_width]
        std_val = np.std(original_slice)
        prominence = prominence_factor * std_val

        # Detect peaks in the padded slice.
        peaks = find_peaks_numba(slice_1d, prominence=prominence)
        while len(peaks) == 0:

            if prominence_factor < 0.1:
                # fallback, just return the max
                out = np.zeros(1, dtype=nb.int64)
                out[0] = np.argmax(original_slice)
                return out
            else:
                prominence_factor *= 0.5
                prominence = prominence_factor * std_val
                peaks = find_peaks_numba(slice_1d, prominence=prominence)

        # Adjust indices by subtracting the left padding.
        adjusted_peaks = peaks - pad_width
        # Filter out any peaks that fall outside the original slice bounds.
        adjusted_peaks = adjusted_peaks[
            (adjusted_peaks >= 0) & (adjusted_peaks < len(original_slice))
        ]
        return adjusted_peaks

    def process_slice(slice_1d, prominence_factor):
        """
        Process a single 1D padded time series slice to detect and adjust peaks.
        """
        # Compute standard deviation from the original (unpadded) section.
        original_slice = slice_1d[pad_width:-pad_width]
        std_val = np.std(original_slice)
        prominence = prominence_factor * std_val

        # Detect peaks in the padded slice.
        width = 3  # Peak width
        peaks = find_peaks(slice_1d, prominence=prominence, wlen=2 * width + 1)[0]
        while len(peaks) == 0:
            if prominence_factor < 0.1:
                # fallback, just return the max
                return [np.argmax(original_slice)]
            else:
                prominence_factor *= 0.5
                prominence = prominence_factor * std_val
                peaks = find_peaks(slice_1d, prominence=prominence, wlen=2 * width + 1)[
                    0
                ]

        # Adjust indices by subtracting the left padding.
        adjusted_peaks = peaks - pad_width
        # Filter out any peaks that fall outside the original slice bounds.
        adjusted_peaks = adjusted_peaks[
            (adjusted_peaks >= 0) & (adjusted_peaks < len(original_slice))
        ]
        return adjusted_peaks

    # If the padded time series is 1D, process it directly.
    if time_series_padded.ndim == 1:
        if numba:
            return process_slice_numba(time_series_padded, prominence_factor)
        else:
            return process_slice(time_series_padded, prominence_factor)

    # For higher dimensions, iterate over all slices along the last axis.
    # Create an output array that matches the structure of time_series (excluding the time axis).
    out_shape = time_series_padded.shape[:-1]
    peaks_output = np.empty(out_shape, dtype=object)
    # Iterate over all indices in the non-time dimensions.
    for index in np.ndindex(out_shape):
        slice_1d = time_series_padded[index]
        if numba:
            peaks_output[index] = process_slice_numba(slice_1d, prominence_factor)
        else:
            peaks_output[index] = process_slice(slice_1d, prominence_factor)

    return peaks_output


@njit
def find_peaks_numba(ts, prominence):
    width = 3  # Peak width
    pad_width = 3
    n = len(ts)

    # count peaks to size the output array
    peaks = np.zeros(n, dtype=nb.int64)
    count = 0
    for i in range(pad_width, n - pad_width):
        if ts[i] <= prominence:
            continue
        # define window bounds
        left = i - width if i - width > 0 else 0
        right = i + width if i + width < n else n - 1
        is_peak = True
        for j in range(left, right + 1):
            if ts[j] > ts[i]:
                is_peak = False
                break
        if is_peak:
            # Check for prominence
            left_min = np.min(ts[left:i]) if left < i else -1
            right_min = np.min(ts[i + 1 : right + 1]) if i + 1 < right else -1
            if ts[i] - max(left_min, right_min) > prominence:
                peaks[count] = i
                count += 1
    return peaks[:count]
