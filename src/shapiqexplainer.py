
from colour import Color
import numpy as np
import pandas as pd
import os
import importlib
import shapiq.plot._config


def my_custom_color(value):
    if value >= 0:
        return "#FB5409"
    return "#888888"

#shapiq.plot._config.get_color = my_custom_color
shapiq.plot._config.RED = Color("#FB5409")    # orange
shapiq.plot._config.BLUE = Color("#888888")   # gray
import shapiq
importlib.reload(shapiq.plot.si_graph) 
importlib.reload(shapiq.plot.upset) 

class ShapIQExplainer:
    def __init__(
        self,
        model,
        background_data,
        max_order: int,
        index: str = "k-SII",
        budget: int = 1000,
    ):
        """
        Initialize the ShapIQExplainer with a model and background data.

        Parameters:
        model: The machine learning model to explain.
        background_data: The background dataset used for SHAP value computation.
        max_order: int, maximum interaction order to consider.
        index: str, the index method to use (default: "SII").
        budget: int, computational budget for SHAP value estimation (default: 2048).
        """
        self.model = model
        self.background_data = self._to_numpy(background_data)
        self.index = index
        self.max_order = max_order
        self.budget = budget
        self.explainer = shapiq.Explainer(
            model, self.background_data, index=index, max_order=max_order
        )
        self.global_explanation = None
        self.instance_explanation = None


        

    def _to_numpy(self, data):
        """Accept pandas DataFrame / Series or numpy array"""
        if isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
            return data.to_numpy()
        elif isinstance(data, np.ndarray):
            return data
        else:
            raise TypeError(
                f"Unsupported data type {type(data)}. "
                "Expected pandas DataFrame or numpy ndarray."
            )

    def explain_instance(self, data):
        """
        Generate SHAP explanations for the provided data instance.

        Parameters:
        data: The input data for which to generate explanations.

        Returns:
        SHAP values for the input data.
        """
        data_np = self._to_numpy(data)
        shap_values = self.explainer.explain(data_np, budget=self.budget)
        self.instance_explanation = shap_values
        return shap_values

    def explain_global(self, data, n_jobs=None):
        """
        Generate global SHAP explanations for the provided dataset.

        Parameters:
        data: The input dataset for which to generate global explanations.
        n_jobs: int, number of parallel jobs to use for computation.

        Returns:
        Global SHAP values for the input dataset.
        """
        data_np = self._to_numpy(data)
        n_jobs = os.cpu_count()
        shap_values = self.explainer.explain_X(data_np, n_jobs=n_jobs)
        self.global_explanation = shap_values
        return shap_values

    def get_upset_plot(self, explanation=None, feature_names=None):
        """
        Generate an upset plot for the SHAP values.

        Parameters:
        explanation: The SHAP explanation object to visualize.
        feature_names: List of feature names corresponding to the explanation.

        Returns:
        An upset plot visualization.
        """
        shapiq.plot._config.get_color = self.custom_color
        plot = self.instance_explanation.plot_upset(
            feature_names=feature_names, all_features=False, color_matrix=True
        )
        return plot

    def get_si_graph(self, explanation=None, feature_names=None):
        """
        Generate a SHAP Interaction graph for the SHAP values.

        Parameters:
        explanation: The SHAP explanation object to visualize.

        Returns:
        A SHAP Interaction graph visualization.
        """
        shapiq.plot._config.get_color = self.custom_color
        plot = self.instance_explanation.plot_si_graph(feature_names=feature_names)
        return plot

    def get_waterfall_plot(self, explanation, feature_names):
        """
        Generate a waterfall plot for a specific instance's SHAP values.

        Parameters:
        explanation: The SHAP explanation object to visualize.
        feature_names: List of feature names corresponding to the explanation.

        Returns:
        A waterfall plot visualization.
        """
        plot = explanation.plot_waterfall(feature_names=feature_names)
        return plot

    def get_force_plot(self, explanation, feature_names):
        """
        Generate a force plot for a specific instance's SHAP values.

        Parameters:
        explanation: The SHAP explanation object to visualize.
        feature_names: List of feature names corresponding to the explanation.

        Returns:
        A force plot visualization.
        """
        plot = explanation.plot_force(feature_names=feature_names)
        return plot

    def aggregate_interaction_values(self, explanation, aggregation="mean"):
        """
        Aggregate interaction values into a global explanation.

        Parameters:
        explanation: The SHAP explanation object to aggregate.
        aggregation: str, method of aggregation (default: "mean").

        Returns:
        Aggregated global SHAP explanation.
        """
        global_explanation = shapiq.interaction_values.aggregate_interaction_values(
            interaction_values=explanation, aggregation=aggregation
        )
        return global_explanation
