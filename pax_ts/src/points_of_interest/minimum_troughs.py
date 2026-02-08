import numpy as np
from pax_ts.src.points_of_interest.utility import find_peaks_padded

import numpy as np
from numba import njit, prange


def get_minimum_troughs(time_series, numba=True):
    troughs = find_peaks_padded(-time_series, numba=numba)
    if type(troughs[0]) not in [list, np.ndarray]:
        return troughs, time_series[troughs]
    elif type(troughs[0][0]) not in [list, np.ndarray]:
        return troughs, [row[p] for row, p in zip(time_series, troughs)]
    elif type(troughs[0][0][0]) not in [list, np.ndarray]:
        # for each row, return the troughs and their values
        return troughs, [
            [row[p] for row, p in zip(time_series[i], troughs[i])]
            for i in range(len(troughs))
        ]
    else:
        print("[ERROR] troughs returned in unexpected format")


def change_minimum_troughs(
    time_series, scale_parameter, width=2, softness=1, numba=True
):
    """
    Modify the time series data by adjusting its troughs based on a change rate.

    For each detected trough, this function calculates a smooth adjustment
    over a region defined by 'width' using a Gaussian-like weight (controlled by 'softness').
    The amplitude at the trough is modified by 'scale_parameter', and the adjustment
    is applied such that positive rates increase the trough value and negative rates decrease it.

    The function supports nested time series data by processing each element recursively.

    Parameters
    ----------
    time_series : array-like
        The input time series data. Can be a 1D array or a nested structure.
    scale_parameter : float
        The rate at which the trough is modified (e.g., 0.1 for a 10% increase).
    width : int, optional
        The number of data points to each side of the trough to adjust (default is 2).
    softness : int or float, optional
        Controls the smoothness of the transition around the trough (default is 1).

    Returns
    -------
    array-like
        The modified time series with adjusted troughs, preserving the input's structure.

    """

    @njit
    def _change_troughs_numba(troughs, ts):
        """
        Adjust the troughs in a flat (1D) time series.

        Parameters
        ----------
        troughs : array-like
            Indices of detected troughs in the time series.
        ts : 1D array-like
            The corresponding time series data.

        Returns
        -------
        numpy.ndarray
            The time series after applying the trough modifications.
        """
        n = ts.shape[0]
        offsets = np.zeros_like(ts)

        for i in prange(len(troughs)):
            trough = troughs[i]
            P = ts[trough]
            P_prime = P * (1 - scale_parameter)
            start = max(0, trough - width)
            end = min(n, trough + width + 1)
            L = end - start
            # build positional weights on the fly
            for j in range(L):
                x = -1 + 2 * j / (L - 1)
                positional_weight = np.exp(-softness * x * x)
                t = ts[start + j]
                amplitude_weight = min(P, t) / (max(P, t) + np.finfo(np.float64).eps)
                envelope = (P - P_prime) * (positional_weight * amplitude_weight)
                if scale_parameter > 0:
                    offsets[start + j] = max(offsets[start + j], envelope)
                else:
                    offsets[start + j] = min(offsets[start + j], envelope)
        return ts + offsets

    def _change_troughs(troughs, ts):
        """
        Adjust the troughs in a flat (1D) time series.

        Parameters
        ----------
        troughs : array-like
            Indices of detected troughs in the time series.
        ts : 1D array-like
            The corresponding time series data.

        Returns
        -------
        numpy.ndarray
            The time series after applying the trough modifications.
        """
        offsets = np.zeros_like(ts)
        for trough in troughs:
            P = ts[trough]
            P_prime = P * (1 - scale_parameter)
            # NOTE: negative time series is passed here for convenience
            #  So P_prime is P*(1-c) instead of the logical P*(1+c) for a positive ts

            # Define region around the trough
            start = max(0, trough - width)
            end = min(len(ts), trough + width + 1)

            # Create a symmetric scaling around the trough
            local_x = np.linspace(-1, 1, end - start)
            positional_weight = np.exp(-softness * local_x**2)

            # Compute amplitude weights from the original data (clipped to [0, 1])
            amplitude_weight = np.minimum(P, ts[start:end]) / (
                np.maximum(P, ts[start:end]) + np.finfo(float).eps
            )
            # amplitude_weight = np.clip((P+np.finfo(float).eps) / (ts[start:end] + np.finfo(float).eps), 0.0, 1.0)
            weight = positional_weight * amplitude_weight

            envelope = (P - P_prime) * weight

            # Apply the envelope based on the sign of scale_parameter
            if scale_parameter < 0:
                offsets[start:end] = np.minimum(offsets[start:end], envelope)
            else:
                offsets[start:end] = np.maximum(offsets[start:end], envelope)
        return ts + offsets

    def recursive_change(all_troughs, ts):
        """
        Recursively process the time series and its troughs to support nested structures.

        Parameters
        ----------
        all_troughs : list or np.ndarray
            Detected troughs indices. Its structure is assumed to match that of ts.
        ts : array-like
            The time series data corresponding to the current level.

        Returns
        -------
        array-like
            The time series with modified troughs for the current level.
        """
        # Base case: if troughs are flat (list of indices), apply the change directly.
        if not isinstance(all_troughs, (list, np.ndarray)):
            raise ValueError("Expected all_troughs to be a list or numpy array.")
        if len(all_troughs) == 0 or not isinstance(all_troughs[0], (list, np.ndarray)):
            if numba:
                return _change_troughs_numba(all_troughs, ts)
            else:
                return _change_troughs(all_troughs, ts)

        # Recursive case: process each nested element.
        # Build a list of modified time series at the current level.
        modified = []
        for sub_troughs, sub_ts in zip(all_troughs, ts):
            modified.append(recursive_change(sub_troughs, sub_ts))
        return np.array(modified)

    all_troughs = find_peaks_padded(-time_series, numba=numba)

    return recursive_change(all_troughs, time_series)


def get_minimum_troughs_difference_percentual(
    time_series_a, time_series_b, position_tolerance=1, numba=True
):
    """
    Compute the difference in positions and the ratio of values for matching troughs in two time series.

    For each detected trough in time_series_a and time_series_b, if the troughs occur within
    `position_tolerance` of each other, the function calculates:
      - The difference in positions (pos_b - pos_a)
      - The ratio of the values (val_b / val_a)

    If the troughs do not match within the tolerance, NaN values are returned for that pair.
    The function supports nested lists/arrays of troughs by applying the computation recursively.

    Parameters
    ----------
    time_series_a : array-like
        The first time series data.
    time_series_b : array-like
        The second time series data.
    position_tolerance : int or float, optional
        The tolerance within which troughs are considered matching (default is 1).

    Returns
    -------
    tuple
        A tuple containing:
         - The differences in trough positions (or nested structure of differences)
         - The average ratio of matching trough values (or nested structure of ratios)
    """

    @njit
    def _get_trough_difference_numba(troughs_a, troughs_b, values_a, values_b):
        """
        Compute the difference in positions and values for matching troughs in flat arrays.
        """
        position_tolerance = 1
        differences = np.full((len(troughs_a) + len(troughs_b)), np.nan)
        ratios = np.full((len(troughs_a) + len(troughs_b)), np.nan)
        index_a, index_b = 0, 0

        i = 0
        while index_a < len(troughs_a) and index_b < len(troughs_b):
            pos_a = troughs_a[index_a]
            pos_b = troughs_b[index_b]
            val_a = values_a[index_a]
            val_b = values_b[index_b]

            if abs(pos_a - pos_b) <= position_tolerance:
                differences[i] = pos_b - pos_a
                if val_a == 0:  # ignore if value is 0
                    ratios[i] = np.nan
                else:
                    ratios[i] = val_b / val_a
                index_a += 1
                index_b += 1
                i += 1
            elif pos_a < pos_b:
                index_a += 1
            else:  # pos_a > pos_b
                index_b += 1
        if (
            np.isnan(ratios).sum() == len(ratios)
            and len(values_a) > 0
            and len(values_b) > 0
        ):
            # Fallback to mean of all values if no matches found
            mean_ratio = np.mean(values_b) / np.mean(values_a)
            # TODO: Maybe have to add position difference of 0 as well
        else:
            mean_ratio = np.nanmean(ratios)
        return differences[:i], mean_ratio

    def _get_trough_difference(troughs_a, troughs_b, values_a, values_b):
        """
        Compute the difference in positions and ratio of values for matching troughs in flat arrays.
        """
        differences = []
        ratios = []
        index_a, index_b = 0, 0

        while index_a < len(troughs_a) and index_b < len(troughs_b):
            pos_a = troughs_a[index_a]
            pos_b = troughs_b[index_b]
            val_a = values_a[index_a]
            val_b = values_b[index_b]

            if abs(pos_a - pos_b) <= position_tolerance:
                differences.append(pos_b - pos_a)
                if val_a == 0:  # ignore if value is 0
                    ratios.append(np.nan)
                else:
                    ratios.append(val_b / val_a)
                index_a += 1
                index_b += 1
            elif pos_a < pos_b:
                differences.append(np.nan)
                ratios.append(np.nan)
                index_a += 1
            else:  # pos_a > pos_b
                differences.append(np.nan)
                ratios.append(np.nan)
                index_b += 1
        if index_a < len(troughs_a):
            differences.extend([np.nan] * (len(troughs_a) - index_a))
            ratios.extend([np.nan] * (len(troughs_a) - index_a))
        if index_b < len(troughs_b):
            differences.extend([np.nan] * (len(troughs_b) - index_b))
            ratios.extend([np.nan] * (len(troughs_b) - index_b))

        if (
            np.isnan(ratios).sum() == len(ratios)
            and len(values_a) > 0
            and len(values_b) > 0
        ):
            # Fallback to mean of all values if no matches found
            if values_a.sum() == 0:
                mean_ratio = 1
            else:
                mean_ratio = np.mean(values_b) / np.mean(values_a)
            # TODO: Maybe have to add position difference of 0 as well
        else:
            mean_ratio = np.nanmean(ratios)
        return np.array(differences), mean_ratio

    def recursive_difference(troughs_a, troughs_b, values_a, values_b):
        """
        Recursively apply _get_trough_difference to handle nested trough structures.
        """
        if not isinstance(troughs_a, (list, np.ndarray)):
            raise ValueError("Expected troughs_a to be a list or numpy array")

        # Base case: treat as a flat list if the first element is not a list/array.
        if len(troughs_a) == 0 or not isinstance(troughs_a[0], (list, np.ndarray)):
            if numba:
                return _get_trough_difference_numba(
                    troughs_a, troughs_b, values_a, values_b
                )
            else:
                return _get_trough_difference(troughs_a, troughs_b, values_a, values_b)

        # Recursive case: apply element-wise.
        out_pos = []
        out_values = []
        for pa, pb, va, vb in zip(troughs_a, troughs_b, values_a, values_b):
            pos, val = recursive_difference(pa, pb, va, vb)
            out_pos.append(pos)
            out_values.append(val)
        return out_pos, np.array(out_values)

    troughs_a, values_a = get_minimum_troughs(time_series_a, numba=numba)
    troughs_b, values_b = get_minimum_troughs(time_series_b, numba=numba)

    out_pos, out_values = recursive_difference(troughs_a, troughs_b, values_a, values_b)
    return out_pos, np.array(out_values)


def get_minimum_troughs_difference(
    time_series_a, time_series_b, position_tolerance=1, numba=True
):
    """
    Compute the difference in positions and value for matching troughs in two time series.

    For each detected trough in time_series_a and time_series_b, if the troughs occur within
    `position_tolerance` of each other, the function calculates:
      - The difference in positions (pos_b - pos_a)
      - The difference in value (val_b - val_a)

    If the troughs do not match within the tolerance, NaN values are returned for that pair.
    The function supports nested lists/arrays of troughs by applying the computation recursively.

    Parameters
    ----------
    time_series_a : array-like
        The first time series data.
    time_series_b : array-like
        The second time series data.
    position_tolerance : int or float, optional
        The tolerance within which troughs are considered matching (default is 1).

    Returns
    -------
    tuple
        A tuple containing:
         - The differences in trough positions (or nested structure of differences)
         - The average difference of matching trough values (or nested structure of ratios)
    """

    @njit
    def _get_trough_difference_numba(troughs_a, troughs_b, values_a, values_b):
        """
        Compute the difference in positions and values for matching troughs in flat arrays.
        """
        position_tolerance = 1
        differences = np.full((len(troughs_a) + len(troughs_b)), np.nan)
        ratios = np.full((len(troughs_a) + len(troughs_b)), np.nan)
        index_a, index_b = 0, 0

        i = 0
        while index_a < len(troughs_a) and index_b < len(troughs_b):
            pos_a = troughs_a[index_a]
            pos_b = troughs_b[index_b]
            val_a = values_a[index_a]
            val_b = values_b[index_b]

            if abs(pos_a - pos_b) <= position_tolerance:
                differences[i] = pos_b - pos_a
                if val_a == 0:  # ignore if value is 0
                    ratios[i] = np.nan
                else:
                    ratios[i] = val_b - val_a
                index_a += 1
                index_b += 1
                i += 1
            elif pos_a < pos_b:
                index_a += 1
            else:  # pos_a > pos_b
                index_b += 1
        if (
            np.isnan(ratios).sum() == len(ratios)
            and len(values_a) > 0
            and len(values_b) > 0
        ):
            # Fallback to mean of all values if no matches found
            mean_ratio = np.mean(values_b) - np.mean(values_a)
            # TODO: Maybe have to add position difference of 0 as well
        else:
            mean_ratio = np.nanmean(ratios)
        return differences[:i], mean_ratio

    def _get_trough_difference(troughs_a, troughs_b, values_a, values_b):
        """
        Compute the difference in positions and ratio of values for matching troughs in flat arrays.
        """
        differences = []
        ratios = []
        index_a, index_b = 0, 0

        while index_a < len(troughs_a) and index_b < len(troughs_b):
            pos_a = troughs_a[index_a]
            pos_b = troughs_b[index_b]
            val_a = values_a[index_a]
            val_b = values_b[index_b]

            if abs(pos_a - pos_b) <= position_tolerance:
                differences.append(pos_b - pos_a)
                ratios.append(val_b - val_a)
                index_a += 1
                index_b += 1
            elif pos_a < pos_b:
                differences.append(np.nan)
                ratios.append(np.nan)
                index_a += 1
            else:  # pos_a > pos_b
                differences.append(np.nan)
                ratios.append(np.nan)
                index_b += 1
        if index_a < len(troughs_a):
            differences.extend([np.nan] * (len(troughs_a) - index_a))
            ratios.extend([np.nan] * (len(troughs_a) - index_a))
        if index_b < len(troughs_b):
            differences.extend([np.nan] * (len(troughs_b) - index_b))
            ratios.extend([np.nan] * (len(troughs_b) - index_b))

        if (
            np.isnan(ratios).sum() == len(ratios)
            and len(values_a) > 0
            and len(values_b) > 0
        ):
            # Fallback to mean of all values if no matches found
            mean_ratio = np.mean(values_b) - np.mean(values_a)
            # TODO: Maybe have to add position difference of 0 as well
        else:
            mean_ratio = np.nanmean(ratios)
        return np.array(differences), mean_ratio

    def recursive_difference(troughs_a, troughs_b, values_a, values_b):
        """
        Recursively apply _get_trough_difference to handle nested trough structures.
        """
        if not isinstance(troughs_a, (list, np.ndarray)):
            raise ValueError("Expected troughs_a to be a list or numpy array")

        # Base case: treat as a flat list if the first element is not a list/array.
        if len(troughs_a) == 0 or not isinstance(troughs_a[0], (list, np.ndarray)):
            if numba:
                return _get_trough_difference_numba(
                    troughs_a, troughs_b, values_a, values_b
                )
            else:
                return _get_trough_difference(troughs_a, troughs_b, values_a, values_b)

        # Recursive case: apply element-wise.
        out_pos = []
        out_values = []
        for pa, pb, va, vb in zip(troughs_a, troughs_b, values_a, values_b):
            pos, val = recursive_difference(pa, pb, va, vb)
            out_pos.append(pos)
            out_values.append(val)
        return out_pos, np.array(out_values)

    troughs_a, values_a = get_minimum_troughs(time_series_a, numba=numba)
    troughs_b, values_b = get_minimum_troughs(time_series_b, numba=numba)

    out_pos, out_values = recursive_difference(troughs_a, troughs_b, values_a, values_b)
    return out_pos, np.array(out_values)
