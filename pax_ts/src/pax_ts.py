from itertools import product
from time import time
from typing import Union, List, Tuple
from collections.abc import Callable

from joblib import Parallel, delayed
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from pax_ts.src.points_of_interest.points_of_interest import (
    change_poi,
    get_poi_difference,
    get_poi_difference_percentual,
)
from pax_ts.src.utility import _make_3d, _scale_reshape


class PaxTS:
    _OVERALL_CHANGE_DISTANCES = ["euclidean", "manhattan"]
    """
        PAX-TS: A method designed to explain time series forecasting models and their predictions.
    """

    def __init__(
        self,
        forecast: Callable[[np.ndarray], Union[np.ndarray, torch.Tensor]],
    ):
        self.forecast = forecast
        self.parallelize = True

    def _forecast(self, X: Union[np.ndarray, torch.Tensor]) -> np.array:
        y_pred = self.forecast(X)
        if type(y_pred) == torch.Tensor:
            y_pred = y_pred.detach().cpu().numpy()
        return y_pred

    def _get_overall_change(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
        relative: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        For each sample in X, mutate the specified POIs by each value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs.
        Finally, compute and return the change ratios (overall) (relative or absolute) and the inference time.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : str or list of strings, which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: float or list of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is calculated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.
        relative        : bool, If True, returns change ratio normalized by distance. If False, returns raw change ratio.

        Returns
        -------
            change_ratios: np.ndarray of shape (P, A, D, N, C)
            inference_time: float
        """
        if type(change_pois) == str:
            change_pois = [change_pois]
        if type(scale_parameters) == float:
            scale_parameters = [scale_parameters]
        X = _make_3d(X)

        N, C, L = X.shape
        P = len(change_pois)
        A = len(scale_parameters)
        D = len(self._OVERALL_CHANGE_DISTANCES)

        # Forecast y_pred
        y_pred = self._forecast(X)
        y_pred = _scale_reshape(y_pred, scaler, inverse=True)

        def _get_overall_change_single(
            change_poi_,
        ):
            out = np.zeros((A, D, N, C))
            for a, alpha in enumerate(scale_parameters):
                X_inverse = _scale_reshape(X, scaler, inverse=True)
                change_amount, X_prime = change_poi(
                    X_inverse, change_poi_, alpha, seasonality
                )
                X_prime = _scale_reshape(X_prime, scaler, inverse=False)

                t0 = time()
                # Forecast y_pred_prime
                y_pred_prime = self._forecast(X_prime)
                inference_time = time() - t0

                y_pred_prime = _scale_reshape(y_pred_prime, scaler, inverse=True)

                # Distances are of shape (N, C)
                d_euclidean = np.sqrt(np.sum((y_pred_prime - y_pred) ** 2, axis=2))
                d_manhattan = np.sum(np.abs(y_pred_prime - y_pred), axis=2)

                if relative and change_amount != 0:
                    d_euclidean = d_euclidean / change_amount
                    d_manhattan = d_manhattan / change_amount
                out[a][0] = d_euclidean
                out[a][1] = d_manhattan

            return out, inference_time

        if self.parallelize:
            res = Parallel(n_jobs=len(change_pois), verbose=10)(
                delayed(_get_overall_change_single)(change_poi_)
                for change_poi_ in change_pois
            )
        else:
            res = [
                _get_overall_change_single(change_poi_) for change_poi_ in change_pois
            ]

        change, inference_times = zip(*res)
        # Change_ratios is of shape (P,A,D,N,C)
        change_ratios = np.array(change)
        assert change_ratios.shape == (P, A, D, N, C)
        return change_ratios, np.sum(inference_times)

    def get_absolute_overall_change(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Get absolute overall change for the specified POIs in the dataset.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : str or list of strings, which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: float or list of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is calculated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            target_change_ratios: np.ndarray of shape (P, A, D, N, C)
            inference_time: float

        """
        return self._get_overall_change(
            X,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=False,
        )

    def get_relative_overall_change(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Get relative overall change for the specified POIs in the dataset.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : str or list of strings, which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: float or list of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is calculated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
        target_change_ratios: np.ndarray of shape (P, A, D, N, C)
        inference_time: float

        """
        return self._get_overall_change(
            X,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=True,
        )

    def _get_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        target_pois: Union[str, List[str]],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
        relative: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        For each sample in X, mutate the specified change POIs by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs.
        Finally, compute and return the change ratios (relative or absolute) for all target POIs and the inference time.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        target_pois     : str or list of str, which POI(s) in the output we want to measure changes on.
        change_pois     : str or list of str, which POI(s) in the input to mutate.
        scale_parameters: float or list of floats to apply as the mutation scale.
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.
        relative        : bool, If True, returns normalized change ratio. If False, returns raw ratio.

        Returns
        -------
            change_ratios: np.ndarray of shape (P, A, T, N, C)
            inference_time: float
        """
        print(X.dtype)
        if type(change_pois) == str:
            change_pois = [change_pois]
        if type(target_pois) == str:
            target_pois = [target_pois]
        if type(scale_parameters) == float:
            scale_parameters = [scale_parameters]
        X = _make_3d(X)

        N, C, L = X.shape
        P = len(change_pois)
        A = len(scale_parameters)
        T = len(target_pois)

        # Forecast y_pred
        y_pred = self._forecast(X)
        y_pred = _scale_reshape(y_pred, scaler, inverse=True)

        def _get_change_ratio_single(
            change_poi_,
        ):
            out = np.zeros((A, T, N, C))
            for a, alpha in enumerate(scale_parameters):
                X_inverse = _scale_reshape(X, scaler, inverse=True)
                change_amount, X_prime = change_poi(
                    X_inverse, change_poi_, alpha, seasonality
                )
                X_prime = _scale_reshape(X_prime, scaler, inverse=False)

                t0 = time()
                # Forecast y_pred_prime
                y_pred_prime = self._forecast(X_prime)
                inference_time = time() - t0

                y_pred_prime = _scale_reshape(y_pred_prime, scaler, inverse=True)
                for t, target_poi in enumerate(target_pois):
                    if relative:
                        change_location, change_ratio = get_poi_difference(
                            y_pred,
                            y_pred_prime,
                            poi_name=target_poi,
                            seasonality=seasonality,
                        )
                    else:
                        change_location, change_ratio = get_poi_difference_percentual(
                            y_pred,
                            y_pred_prime,
                            poi_name=target_poi,
                            seasonality=seasonality,
                        )
                    # Change ratios are of shape (N, C)
                    if relative and change_amount != 0:
                        change_ratio = change_ratio / change_amount
                    out[a][t] = change_ratio
            return out, inference_time

        if self.parallelize:
            res = Parallel(n_jobs=len(change_pois), verbose=10)(
                delayed(_get_change_ratio_single)(change_poi_)
                for change_poi_ in change_pois
            )
        else:
            res = [_get_change_ratio_single(change_poi_) for change_poi_ in change_pois]

        change, inference_times = zip(*res)
        # Change_ratios is of shape (P,A,T,N,C)
        change_ratios = np.array(change)
        assert change_ratios.shape == (P, A, T, N, C)
        return change_ratios, np.sum(inference_times)

    def get_absolute_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        target_pois: Union[str, List[str]],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> Tuple[np.ndarray, float]:
        """
        For each sample in X, mutate the specified change POIs by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs.
        Finally, compute and return the absolute change ratios for all target POIs and the inference time.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        target_pois     : str or list of str, which POI(s) in the output we want to measure changes on.
        change_pois     : str or list of str, which POI(s) in the input to mutate.
        scale_parameters: float or list of floats to apply as the mutation scale.
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (P, A, T, N, C)
            inference_time: float
        """
        return self._get_change_ratio(
            X,
            target_pois,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=False,
        )

    def get_relative_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        target_pois: Union[str, List[str]],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> Tuple[np.ndarray, float]:
        """
        For each sample in X, mutate the specified change POIs by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs.
        Finally, compute and return the relative change ratios (normalized by distance between X and X prime) for all target POIs and the inference time.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (L), (N,L) or (N, C, L)
                        The original input features for each sample.
        target_pois     : str or list of str, which POI(s) in the output we want to measure changes on.
        change_pois     : str or list of str, which POI(s) in the input to mutate.
        scale_parameters: float or list of floats to apply as the mutation scale.
        seasonality     : int, Seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (P, A, T, N, C)
            inference_time: float
        """
        return self._get_change_ratio(
            X,
            target_pois,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=True,
        )

    def get_multivariate_change_ratio_low_level(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_channel: int,
        target_channel: int,
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> np.ndarray:
        """
        For each sample in X, mutate all indexed values of change_channel by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs and observe change ratios for all timesteps of target_channel.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (C,L) or (N, C, L)
                        The original input features for each sample.
        change_channel  : int, channel index of the channel to be perturbed.
        target_channel  : int, channel index of the channel to be observed.
        scale_parameters: List of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (L, A, H, N), where H is the forecasting horizon.
        """
        if type(scale_parameters) == float:
            scale_parameters = [scale_parameters]
        if len(X.shape) == 2:  # (C, L)
            X = X.reshape(1, X.shape[0], X.shape[1])

        N, C, L = X.shape
        assert (
            C > change_channel and C > target_channel
        ), "The provided channels are out of range"
        A = len(scale_parameters)

        # Forecast y_pred
        y_pred = self._forecast(X)
        y_pred = _scale_reshape(y_pred, scaler, inverse=True)

        H = y_pred.shape[-1]

        change_pois = ["IndexedValue_" + str(i) for i in range(L)]
        target_pois = ["IndexedValue_" + str(i) for i in range(H)]

        def _get_multivariate_change_ratio_single(
            change_channel, target_channel, change_poi_
        ):
            out = np.zeros((A, H, N))
            for a, alpha in enumerate(scale_parameters):
                X_inverse = _scale_reshape(X, scaler, inverse=True)
                change_amount, X_p = change_poi(
                    X_inverse[:, change_channel : change_channel + 1, :],
                    change_poi_,
                    alpha,
                    seasonality,
                )  # Isolate one channel and mutate
                X_inverse[:, change_channel : change_channel + 1, :] = (
                    X_p  # Put mutated channel back
                )
                X_prime = _scale_reshape(X_inverse, scaler, inverse=False)
                # Forecast y_pred_prime
                y_pred_prime = self._forecast(X_prime)

                y_pred_prime = _scale_reshape(
                    y_pred_prime, scaler, inverse=True
                )  # (N,C,H)
                y_pred_target = y_pred[:, target_channel, :]  # (N,H)
                y_pred_prime_target = y_pred_prime[:, target_channel, :]  # (N,H)

                poi_differences = [
                    get_poi_difference(
                        y_pred_target, y_pred_prime_target, poi_name=poi
                    )[1]
                    for poi in target_pois
                ]  # (H,N) shape
                poi_differences = np.array(poi_differences)
                if change_amount != 0:
                    poi_differences = poi_differences / change_amount
                out[a] = poi_differences
            return out

        if self.parallelize:
            res = Parallel(n_jobs=-1, verbose=10)(
                delayed(_get_multivariate_change_ratio_single)(
                    change_channel, target_channel, poi
                )
                for poi in change_pois
            )
        else:
            res = [
                _get_multivariate_change_ratio_single(
                    change_channel, target_channel, poi
                )
                for poi in change_pois
            ]

        # shape: (change_poi (timestep), scale_parameter, target_poi (timestep), sample)
        return res

    def get_multivariate_change_ratio_high_level(
        self,
        X: Union[np.ndarray, torch.Tensor],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> np.ndarray:
        """
        For each sample in X, mutate all indexed values of all channels individually by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs and observe normalized absolute change ratios for all channels individually.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (C,L) or (N, C, L)
                        The original input features for each sample.
        scale_parameters: List of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (C, C, A, N).
        """
        if type(scale_parameters) == float:
            scale_parameters = [scale_parameters]
        if len(X.shape) == 2:  # (C, L)
            X = X.reshape(1, X.shape[0], X.shape[1])

        N, C, L = X.shape
        assert C > 1, "X must have more than one channel"
        A = len(scale_parameters)

        # Forecast y_pred
        y_pred = self._forecast(X)
        y_pred = _scale_reshape(y_pred, scaler, inverse=True)

        H = y_pred.shape[-1]

        change_pois = ["IndexedValue_" + str(i) for i in range(L)]
        target_pois = ["IndexedValue_" + str(i) for i in range(H)]

        def _get_multivariate_change_ratio_single(change_channel, change_poi_):
            out = np.zeros((C, A, N))
            for a, alpha in enumerate(scale_parameters):
                X_inverse = _scale_reshape(X, scaler, inverse=True)
                change_amount, X_p = change_poi(
                    X_inverse[:, change_channel : change_channel + 1, :],
                    change_poi_,
                    alpha,
                    seasonality,
                )  # Isolate one channel and mutate
                X_inverse[:, change_channel : change_channel + 1, :] = (
                    X_p  # Put mutated channel back
                )

                X_prime = _scale_reshape(X_inverse, scaler, inverse=False)
                # Forecast y_pred_prime
                y_pred_prime = self._forecast(X_prime)
                y_pred_prime = _scale_reshape(y_pred_prime, scaler, inverse=True)

                poi_differences = [
                    get_poi_difference(y_pred, y_pred_prime, poi_name=poi)[1]
                    for poi in target_pois
                ]  # (H,N,C) shape
                if change_amount != 0:
                    poi_differences = poi_differences / change_amount
                change_ratio = np.mean(
                    np.abs(np.array(poi_differences)),
                    axis=0,
                    # np.array(poi_differences), axis=0
                ).T  # (C,N) shape
                out[:, a, :] = change_ratio
            return out

        pairs = list(product(range(C), change_pois))

        if self.parallelize:
            res = Parallel(n_jobs=-1, verbose=10)(
                delayed(_get_multivariate_change_ratio_single)(c, poi)
                for c, poi in pairs
            )
        else:
            res = [_get_multivariate_change_ratio_single(c, poi) for c, poi in pairs]
        # res shape: (C*L, C, A, N)

        # shape: (change_channel, change_timestep, target_channel, scale_parameter, sample)
        change_ratios = np.zeros((C, L, C, A, N))

        for (c, poi), ratio in zip(pairs, res):
            p = change_pois.index(poi)
            change_ratios[c, p] = ratio
        # Average across L axis
        change_ratios = np.mean(np.abs(change_ratios), axis=1)
        # change_ratios = np.mean(change_ratios, axis=1)

        return change_ratios

    # OLD, maybe delete
    def _get_multivariate_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
        relative: bool = True,
    ) -> np.ndarray:
        """
        For each sample in X, mutate the specified change POIs of each channel individually by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs and observe output changes for all channels individually.
        Finally, compute and return the relative or absolute change ratios for all output channels.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (C,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : Which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: List of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.
        relative        : bool, If True, returns normalized change ratio. If False, returns raw ratio.

        Returns
        -------
            change_ratios: np.ndarray of shape (C, P, A, D, C, N), where D is the number of distance metrics.
        """
        if type(change_pois) == str:
            change_pois = [change_pois]
        if type(scale_parameters) == float:
            scale_parameters = [scale_parameters]
        if len(X.shape) == 2:  # (C, L)
            X = X.reshape(1, X.shape[0], X.shape[1])

        N, C, L = X.shape
        assert C > 1, "X must have more than one channel"
        P = len(change_pois)
        A = len(scale_parameters)
        D = len(self._OVERALL_CHANGE_DISTANCES)

        # Forecast y_pred
        y_pred = self._forecast(X)
        y_pred = _scale_reshape(y_pred, scaler, inverse=True)

        def _get_multivariate_change_ratio_single(
            change_channel,
            change_poi_,
        ):
            out = np.zeros((A, D, C, N))
            for a, alpha in enumerate(scale_parameters):
                X_inverse = _scale_reshape(X, scaler, inverse=True)
                change_amount, X_p = change_poi(
                    X_inverse[:, change_channel : change_channel + 1, :],
                    change_poi_,
                    alpha,
                    seasonality,
                )  # Isolate one channel and mutate
                X_inverse[:, change_channel : change_channel + 1, :] = (
                    X_p  # Put mutated channel back
                )
                X_prime = _scale_reshape(X_inverse, scaler, inverse=False)
                # Forecast y_pred_prime
                y_pred_prime = self._forecast(X_prime)

                y_pred_prime = _scale_reshape(y_pred_prime, scaler, inverse=True)
                # Distances are of shape (C, N)
                euclidean_distance = np.sqrt(
                    np.sum((y_pred_prime - y_pred) ** 2, axis=2)
                ).T  # Transpose to have (C, N) shape
                manhattan_distance = np.sum(np.abs(y_pred_prime - y_pred), axis=2).T
                if relative and change_amount != 0:
                    euclidean_distance = euclidean_distance / change_amount
                    manhattan_distance = manhattan_distance / change_amount
                out[a][0] = euclidean_distance
                out[a][1] = manhattan_distance
            return out

        pairs = list(product(range(C), change_pois))

        if self.parallelize:
            res = Parallel(n_jobs=-1, verbose=10)(
                delayed(_get_multivariate_change_ratio_single)(ch, poi)
                for ch, poi in pairs
            )
        else:
            res = [_get_multivariate_change_ratio_single(ch, poi) for ch, poi in pairs]

        # shape: (change_input_channel, change_poi, scale_parameter, distance_metric, target_channel, sample)
        change_ratios = np.zeros((C, P, A, D, C, N))

        for (c, poi), ratio in zip(pairs, res):
            p = change_pois.index(poi)
            change_ratios[c, p] = ratio

        return change_ratios

    def get_multivariate_absolute_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> np.ndarray:
        """
        For each sample in X, mutate the specified change POIs of each channel individually by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs and observe output changes for all channels individually.
        Finally, compute and return the absolute change ratios for all output channels.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (C,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : Which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: List of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (C, P, A, D, C, N), where D is the number of distance metrics.
        """
        return self._get_multivariate_change_ratio(
            X,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=False,
        )

    def get_multivariate_relative_change_ratio(
        self,
        X: Union[np.ndarray, torch.Tensor],
        change_pois: Union[str, List[str]],
        scale_parameters: Union[float, List[float]],
        seasonality: int = None,
        scaler: StandardScaler = None,
    ) -> np.ndarray:
        """
        For each sample in X, mutate the specified change POIs of each channel individually by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs and observe output changes for all channels individually.
        Finally, compute and return the relative change ratios (normalized by distance) for all output channels.

        Parameters
        ----------
        X               : np.ndarray or torch.Tensor of shape (C,L) or (N, C, L)
                        The original input features for each sample.
        change_pois     : Which POI(s) in the input to mutate. |change_pois| = P
        scale_parameters: List of floats to apply as the mutation scale. |scale_parameters| = A
        seasonality     : int, seasonality of the data.
                        If None, seasonality is estimated based on autocorrelation.
        scaler          : StandardScaler to inverse transform the data (if data are scaled).
                        If None, no inverse transformation is applied.

        Returns
        -------
            change_ratios: np.ndarray of shape (C, P, A, D, C, N), where D is the number of distance metrics.
        """
        return self._get_multivariate_change_ratio(
            X,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=True,
        )
