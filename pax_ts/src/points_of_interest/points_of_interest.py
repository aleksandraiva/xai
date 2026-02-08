from typing import Tuple
import numpy as np

from pax_ts.src.points_of_interest.indexed_value import (
    change_indexed_value,
    get_indexed_value,
    get_indexed_value_difference,
    get_indexed_value_difference_percentual,
)
from pax_ts.src.points_of_interest.maximum import (
    change_maximum,
    get_maximum,
    get_maximum_difference,
    get_maximum_difference_percentual,
)
from pax_ts.src.points_of_interest.maximum_peaks import (
    change_maximum_peaks,
    get_maximum_peaks,
    get_maximum_peaks_difference,
    get_maximum_peaks_difference_percentual,
)
from pax_ts.src.points_of_interest.minimum import (
    change_minimum,
    get_minimum,
    get_minimum_difference,
    get_minimum_difference_percentual,
)
from pax_ts.src.points_of_interest.minimum_troughs import (
    change_minimum_troughs,
    get_minimum_troughs,
    get_minimum_troughs_difference,
    get_minimum_troughs_difference_percentual,
)
from pax_ts.src.points_of_interest.trend import (
    change_trend,
    get_trend,
    get_trend_difference,
    get_trend_difference_percentual,
)
from pax_ts.src.points_of_interest.mean import (
    change_mean,
    get_mean,
    get_mean_difference,
    get_mean_difference_percentual,
)
from pax_ts.src.points_of_interest.variance import (
    change_variance,
    get_variance,
    get_variance_difference,
    get_variance_difference_percentual,
)


POI_NAMES = [
    "IndexedValue",
    "Max",
    "MaxPeaks",
    "Min",
    "MinTroughs",
    "Trend",
    "Mean",
    "Variance",
]


def change_poi(
    x: np.ndarray, poi_name: str, alpha: float, seasonality: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a modified time series by changing a point of interest (POI) in the time series based on a scale parameter alpha.

    Parameters
    ----------
    x : np.ndarray of shape (L), (N,L) or (N,C,L)
        The original time series.
    poi_name : str
        The name of the point of interest to change.
    alpha : float
        The scale parameter, representing the rate of change to apply to the POI. E.g. 0.1 for a 10% increase, or -0.1 for a 10% decrease.
    seasonality : int, optional
        The seasonality of the time series.
    Returns
    -------
        change_amount: np.ndarray of float, the amount of change applied to the POI.
        x_prime: np.ndarray of the same shape as x, the modified time series with the mutated POI.
    """
    if poi_name.startswith("IndexedValue"):
        index = int(poi_name.split("_")[1])
        x_prime = change_indexed_value(x, alpha, index=index)
    elif poi_name == "MaxPeaks":
        x_prime = change_maximum_peaks(x, alpha)
    elif poi_name == "Max":
        x_prime = change_maximum(x, alpha)
    elif poi_name == "MinTroughs":
        x_prime = change_minimum_troughs(x, alpha)
    elif poi_name == "Min":
        x_prime = change_minimum(x, alpha)
    elif poi_name == "Trend":
        x_prime = change_trend(x, alpha, seasonality=seasonality)
    elif poi_name == "Mean":
        x_prime = change_mean(x, alpha)
    elif poi_name == "Variance":
        x_prime = change_variance(x, alpha)
    else:
        print("Unrecognized POI name")
        return None, None
    change_amount = np.linalg.norm(x_prime - x)
    return change_amount, x_prime


def get_poi(
    x: np.ndarray, poi_name: str, seasonality: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get the value of a point of interest (POI) in the time series.

    Parameters
    ----------
    x : np.ndarray of shape (L), (N,L) or (N,C,L)
        The time series.
    poi_name : str
        The name of the point of interest to get.
    seasonality : int, optional
        The seasonality of the time series.
    Returns
    -------
        index : np.array of int, the index of the point of interest if applicable, otherwise None.
        poi_value: np.array of float, the value of the point of interest.
    """
    if poi_name.startswith("IndexedValue"):
        index = int(poi_name.split("_")[1])
        return get_indexed_value(x, index=index)
    elif poi_name == "Max":
        return get_maximum(x)
    elif poi_name == "MaxPeaks":
        return get_maximum_peaks(x)
    elif poi_name == "Min":
        return get_minimum(x)
    elif poi_name == "MinTroughs":
        return get_minimum_troughs(x)
    elif poi_name == "Trend":
        return get_trend(x, seasonality=seasonality)
    elif poi_name == "Mean":
        return get_mean(x)
    elif poi_name == "Variance":
        return get_variance(x)
    else:
        print("Unrecognized POI name")
        return None


# All absolute difference functions
def get_poi_difference(
    x1: np.ndarray, x2: np.ndarray, poi_name: str, seasonality: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get the absolute difference of a point of interest (POI) between two time series.

    Parameters
    ----------
    x1 : np.ndarray of shape (L), (N,L) or (N,C,L)
        The first time series.
    x2 : np.ndarray of shape (L), (N,L) or (N,C,L)
        The second time series.
    poi_name : str
        The name of the point of interest to get the difference for.
    seasonality : int, optional
        The seasonality of the time series.
    Returns
    -------
        index : np.ndarray of int, difference in index of the point of interest if applicable, otherwise None.
        poi_difference: np.ndarray of float, the absolute difference of the point of interest.
    """
    if poi_name.startswith("IndexedValue"):
        index = int(poi_name.split("_")[1])
        return get_indexed_value_difference(x1, x2, index=index)
    elif poi_name == "Max":
        return get_maximum_difference(x1, x2)
    elif poi_name == "MaxPeaks":
        return get_maximum_peaks_difference(x1, x2)
    elif poi_name == "Min":
        return get_minimum_difference(x1, x2)
    elif poi_name == "MinTroughs":
        return get_minimum_troughs_difference(x1, x2)
    elif poi_name == "Trend":
        return get_trend_difference(x1, x2, seasonality=seasonality)
    elif poi_name == "Mean":
        return get_mean_difference(x1, x2)
    elif poi_name == "Variance":
        return get_variance_difference(x1, x2)
    else:
        print("Unrecognized POI name")
        return None, None


# All percentual difference functions
def get_poi_difference_percentual(
    x1: np.ndarray, x2: np.ndarray, poi_name: str, seasonality: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get the percentual difference of a point of interest (POI) between two time series.

    Parameters
    ----------
    x1 : np.ndarray of shape (L), (N,L) or (N,C,L)
        The first time series.
    x2 : np.ndarray of shape (L), (N,L) or (N,C,L)
        The second time series.
    poi_name : str
        The name of the point of interest to get the difference for.
    seasonality : int, optional
        The seasonality of the time series.
    Returns
    -------
        index : np.ndarray of int, difference in index of the point of interest if applicable, otherwise None.
        poi_difference: np.ndarray of float, the percentual difference of the point of interest.
    """
    if poi_name.startswith("IndexedValue"):
        index = int(poi_name.split("_")[1])
        return get_indexed_value_difference_percentual(x1, x2, index=index)
    elif poi_name == "Max":
        return get_maximum_difference_percentual(x1, x2)
    elif poi_name == "MaxPeaks":
        return get_maximum_peaks_difference_percentual(x1, x2)
    elif poi_name == "Min":
        return get_minimum_difference_percentual(x1, x2)
    elif poi_name == "MinTroughs":
        return get_minimum_troughs_difference_percentual(x1, x2)
    elif poi_name == "Trend":
        return get_trend_difference_percentual(x1, x2, seasonality=seasonality)
    elif poi_name == "Mean":
        return get_mean_difference_percentual(x1, x2)
    if poi_name == "Variance":
        return get_variance_difference_percentual(x1, x2)
    else:
        print("Unrecognized POI name")
        return None, None
