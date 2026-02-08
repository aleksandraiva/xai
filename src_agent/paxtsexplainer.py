import sys
import os

from darts import TimeSeries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pax_ts
from pax_ts.src.pax_ts import PaxTS
from pax_ts.src.pax_ts_visualizer import PaxTSVisualizer


class PaxTSExplainer:
    def __init__(
        self,
        model,
        data,
        scaler=None,
        backhorizon: int = 10,
        horizon: int = 24,
        historical_series=None,
    ):
        self.model = model
        self.data = data
        self.historical_series = historical_series
        self.backhorizon = backhorizon
        self.horizon = horizon
        self.seasonality = 12
        self.scaler = None

        self.pax_ts_explainer = PaxTS(self._forecast)
        self.pax_ts_explainer.parallelize = False
        self.pax_ts_visualizer = PaxTSVisualizer(self.pax_ts_explainer)

        self.convert_data_to_numpy(data)
        if scaler is not None:
            self.load_scaler(scaler)
            print("Scaler loaded successfully.")
        else:
            print("No scaler provided; proceeding without scaling.")

    def _forecast(self, X):
        """
        Predict using Darts model.
        X: np.ndarray of shape (N, C, L) where N=batch, C=channels, L=timesteps
        Returns: predictions of shape (N, horizon, C)
        """
        # Convert to numpy if it's a TimeSeries
        if isinstance(X, TimeSeries):
            X = X.values()  # Extract numpy array
            if X.ndim == 2:  # (L, C)
                X = X.T[np.newaxis, :, :]  # Convert to (1, C, L)

        N, C, L = X.shape
        predictions = []

        for i in range(N):
            # X[i] has shape (C, L) - channels x timesteps
            sample = X[i].T  # Transpose to (L, C) - timesteps x channels

            # Convert to TimeSeries for Darts
            ts = TimeSeries.from_values(sample)

            # Predict the next horizon steps from this series
            pred = self.model.predict(n=self.horizon, series=ts)

            # pred is a TimeSeries, extract values: (horizon, C)
            pred_values = pred.values()
            predictions.append(pred_values)

        # Stack predictions: (N, horizon, C)
        predictions = np.array(predictions)

        # PaxTS expects shape (N, C, horizon) NOT (N, horizon, C)
        predictions = predictions.transpose(0, 2, 1)  # Swap axes to (N, C, horizon)

        return predictions

    def convert_data_to_numpy(self, data):
        if isinstance(data, TimeSeries):
            self.data_array = data.values()
        elif hasattr(data, "values"):
            self.data_array = data.values
        elif isinstance(data, np.ndarray):
            self.data_array = data
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        # Debug: Check shape before reshaping
        print(f"Original data shape: {self.data_array.shape}")

        # Ensure proper shape for PaxTS: (N, C, L)
        # data_array should be (timesteps, features)
        if self.data_array.ndim == 2:  # (L, C) where L=timesteps, C=features
            # Don't transpose! Keep it as (timesteps, features) then reshape to (1, features, timesteps)
            self.data_array = self.data_array.T[np.newaxis, :, :]  # (1, C, L)

        print(f"Reshaped data for PaxTS: {self.data_array.shape}")
        print(
            f"This means: 1 sample, {self.data_array.shape[1]} features/channels, {self.data_array.shape[2]} timesteps"
        )

        if self.data_array.shape[2] < 96:
            raise ValueError(
                f"Data has only {self.data_array.shape[2]} timesteps but model needs 96. "
                f"Your data has {self.data_array.shape[1]} features."
            )

    def load_scaler(self, scaler):
        skl_caler = pd.read_pickle(scaler)
        self.scaler = skl_caler._fitted_params[0]
        return self.scaler

    def get_data_array(self):
        return self.data_array

    def get_sample(self, sample_index: int):
        return self.data_array[sample_index : sample_index + 1]

    def get_multivariate_graph_plot(
        self,
        data=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
        seasonality=None,
        safe_path: str = None,
    ):
        # Convert data to numpy array if it's a TimeSeries
        if data is not None:
            if isinstance(data, TimeSeries):
                data = data.values()
                if data.ndim == 2:  # (L, C)
                    data = data.T[np.newaxis, :, :]  # Convert to (1, C, L)
            elif isinstance(data, np.ndarray) and data.ndim == 2:
                data = data.T[np.newaxis, :, :]
        self.pax_ts_visualizer.plot_multivariate_graph(
            X=self.data_array if data is None else data,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
            plot_all=True,
            plot_reflexive=True,
            normalize_reflexive=True,
            filename=safe_path,
        )
        fig = plt.gcf()
        return fig

    def get_multivariate_change_ratio_plot(
        self,
        data=None,
        seasonality=None,
        target_channel=1,
        change_channel=4,
        safe_path: str = None,
    ):
        self.pax_ts_visualizer.plot_multivariate_change_ratios(
            X=self.data_array if data is None else data,
            target_channel=target_channel,
            change_channel=change_channel,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
            filename=safe_path,
        )
        fig = plt.gcf()
        return fig

    def get_change_ratios_heatmap_poi(
        self,
        data=None,
        seasonality=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
        change_pois=["Max", "Min", "Mean", "Trend"],
        target_pois=["Max", "Min", "Mean", "Trend"],
        safe_path: str = None,
    ):
        self.pax_ts_visualizer.plot_change_ratios_heatmap(
            X=self.data_array if data is None else data,
            change_pois=change_pois,
            target_pois=target_pois,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
            xlabel="Change POI ($p(\cdot)$)",
            ylabel="Target POI ($\pi(\cdot)$)",
            filename=safe_path,
        )
        fig = plt.gcf()
        return fig

    def get_change_ratios_heatmap_channels(
        self,
        data=None,
        seasonality=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
        safe_path: str = None,
    ):
        # Convert data to numpy array if it's a TimeSeries
        if data is not None:
            if isinstance(data, TimeSeries):
                data = data.values()
                if data.ndim == 2:  # (L, C)
                    data = data.T[np.newaxis, :, :]  # Convert to (1, C, L)
            elif isinstance(data, np.ndarray) and data.ndim == 2:
                data = data.T[np.newaxis, :, :]
        change_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.backhorizon)
        ]
        target_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.horizon)
        ]

        self.pax_ts_visualizer.plot_change_ratios_heatmap(
            X=self.data_array if data is None else data,
            change_pois=change_pois_indexed_value,
            target_pois=target_pois_indexed_value,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
            filename=safe_path,
            xlabel="Changed: Backhorizon Timesteps",
            ylabel="Target: Horizon Timesteps",
        )
        fig = plt.gcf()
        return fig

    def get_timestep_importance_plot(
        self,
        data=None,
        seasonality=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
        target_poi="Trend",
        safe_path: str = None,
        show_data: bool = False,
    ):
        change_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.backhorizon)
        ]
        self.pax_ts_visualizer.plot_timestep_importance(
            X=self.data_array if data is None else data,
            target_poi=target_poi,
            index_change_pois=change_pois_indexed_value,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
            show_data=show_data,
            filename=safe_path,
        )
        fig = plt.gcf()
        return fig

    def get_rel_change_ratio(
        self,
        data=None,
        seasonality=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
    ):
        """
        For each sample in X, mutate the specified change POIs by each alpha value in `scale_parameters`,
        then forecast with self.forecast to get y_pred_prime for all mutated inputs.
        Finally, compute and return the relative change ratios (normalized by distance between X and X prime) for all target POIs and the inference time.
        """
        if data is None:
            data = self.data_array
        change_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.backhorizon)
        ]
        target_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.horizon)
        ]
        return self.pax_ts_explainer.get_relative_change_ratio(
            X=data,
            target_pois=target_pois_indexed_value,
            change_pois=change_pois_indexed_value,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler,
        )

    def get_mult_change_ratio(
        self,
        data=None,
        seasonality=None,
        scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
        scaler=None,
    ):
        if data is not None:
            if isinstance(data, TimeSeries):
                data = data.values()
                if data.ndim == 2:  # (L, C)
                    data = data.T[np.newaxis, :, :]  # Convert to (1, C, L)
            elif isinstance(data, np.ndarray) and data.ndim == 2:
                data = data.T[np.newaxis, :, :]
        change_ratios = self.pax_ts_explainer.get_multivariate_change_ratio_high_level(
            X=self.data_array if data is None else data,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality if seasonality is None else seasonality,
            scaler=self.scaler if scaler is None else scaler,
        )
        return np.mean(change_ratios, axis=1)


    def explain_global(self, scale_parameters=[-0.1, -0.05, -0.01, 0.01, 0.05, 0.1]):
        """
        GLOBAL explanation: Explain model behavior across ALL test samples.

        Returns
        -------
        dict : Global explanation with aggregated importance scores
        """
        print(f"Computing global explanation for {self.data_array.shape[0]} samples...")

        # ===== TEMPORAL IMPORTANCE =====
        # Compute change ratios for ALL test samples
        change_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.backhorizon)
        ]
        target_pois_indexed_value = [
            "IndexedValue_" + str(i) for i in range(self.horizon)
        ]

        change_ratios, inference_time = self.pax_ts_explainer.get_relative_change_ratio(
            X=self.data_array,  # All test data
            target_poi=target_pois_indexed_value,  # Fixed: target_poi not target_pois
            change_poi=change_pois_indexed_value,  # Fixed: change_poi not change_pois
            scale_parameters=scale_parameters,
            seasonality=self.seasonality,
            scaler=self.scaler,  # Fixed: use self.scaler not self.sklearn_scaler
        )

        # Aggregate temporal importance across ALL samples
        # change_ratios shape: (P, A, T, N, C)
        # P=change_pois (backhorizon timesteps), A=alphas, T=target_pois (horizon), N=samples, C=channels

        # Average over: alphas (A), target_pois (T), samples (N), channels (C)
        global_temporal_importance = np.abs(change_ratios).mean(
            axis=(1, 2, 3, 4)
        )  # (P,)

        # Get top influential timesteps
        top_indices = np.argsort(global_temporal_importance)[-10:][::-1]
        top_temporal_global = [
            (int(idx), float(global_temporal_importance[idx])) for idx in top_indices
        ]

        # ===== FEATURE IMPORTANCE =====
        # Get multivariate change ratios for feature-level importance
        feature_change_ratios = self.pax_ts_explainer.get_multivariate_change_ratio_high_level(
            X=self.data_array,
            scale_parameters=scale_parameters,
            seasonality=self.seasonality,
            scaler=self.scaler,
        )  # Shape: (C, C, A, N)

        # Average over: target channels (axis 1), alphas (axis 2), samples (axis 3)
        # This gives importance of each change channel
        global_feature_importance = np.abs(feature_change_ratios).mean(
            axis=(1, 2, 3)
        )  # (C,)

        # Create feature names
        n_features = len(global_feature_importance)
        if hasattr(self, "feature_names") and self.feature_names is not None:
            feature_names = self.feature_names
        else:
            feature_names = [f"Feature_{i}" for i in range(n_features)]

        top_features_global = sorted(
            zip(feature_names, global_feature_importance),
            key=lambda x: x[1],
            reverse=True,
        )

        # Interpret results
        interpretation = self._interpret_global_results(
            top_temporal_global, top_features_global
        )

        return {
            "n_samples": self.data_array.shape[0],
            "global_temporal_importance": top_temporal_global,
            "global_feature_importance": top_features_global,
            "interpretation": interpretation,
            "inference_time": inference_time,
        }

    def _interpret_global_results(self, temporal, features):
        """Generate human-readable interpretation"""
        lines = []

        # Analyze temporal patterns
        if temporal:
            top_timestep = temporal[0][0]
            recent_steps = [
                idx for idx, score in temporal if idx >= self.backhorizon - 10
            ]
            old_steps = [idx for idx, score in temporal if idx < 10]

            lines.append(
                f"Most important timestep globally: {top_timestep} (score: {temporal[0][1]:.4f})"
            )

            if len(recent_steps) > len(old_steps):
                lines.append(
                    "→ Model relies heavily on RECENT data (last 10 timesteps)"
                )
            elif len(old_steps) > len(recent_steps):
                lines.append("→ Model relies on HISTORICAL data (first 10 timesteps)")
            else:
                lines.append("→ Model balances recent and historical data")

        # Analyze feature patterns
        if features:
            top_3 = features[:3]
            lines.append(f"\nMost important features:")
            for feat, score in top_3:
                lines.append(f"  {feat}: {score:.4f}")

        return "\n".join(lines)
