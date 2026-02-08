from time import time
from typing import Union, List, Optional

import numpy as np
import matplotlib.colors as mcolors
from matplotlib import colormaps as cmaps
from matplotlib.cm import ScalarMappable
import matplotlib.lines as mlines
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler

from pax_ts.src.pax_ts import PaxTS
from pax_ts.src.points_of_interest.points_of_interest import change_poi as change_poi_fn
from pax_ts.src.utility import format_poi_name, _make_3d, _scale_reshape


class PaxTSVisualizer:
    """
    Class to visualize the change ratios of PaxTS.
    """

    DEFAULT_SCALE_PARAMETERS = [
        -0.1,
        -0.09,
        -0.08,
        -0.07,
        -0.06,
        -0.05,
        -0.04,
        -0.03,
        -0.02,
        -0.01,
        0.01,
        0.02,
        0.03,
        0.04,
        0.05,
        0.06,
        0.07,
        0.08,
        0.09,
        0.1,
    ]

    PWC_COLORS = ["#888888",  # gray
           "#B4B4B4",  # Light gray
           "#f7f7f7",  # Off-white
           "#F8AB75",  # Light orange
           "#FB5409"]  # orange

    def __init__(self, pax_ts: PaxTS) -> None:
        """Initialize the visualizer with a :class:`PaxTS` model."""
        self.pax_ts = pax_ts

    def plot_changed_input(
        self,
        X: np.ndarray,
        change_poi: str,
        scale_parameters: Union[float, List[float]],
        seasonality: Optional[int] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the original input (X) and changed input (X_prime) for a given point of interest (POI) and multiple scale parameters.
        The plot shows the original input in black and the changed inputs in different colors based on the scale parameters.
        Optionally, save the plot to a file.

        Parameters
        ----------
        X : np.ndarray of shape (L)
            The time series data.
        change_poi : str
            The name of the point of interest to change.
        scale_parameters : Union[float, List[float]]
            The scale parameters for the change. If a single float is provided, the plot is made only for one scale parameter.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        assert len(X.shape) == 1, "X should be a 1D array"
        if isinstance(scale_parameters, float):
            scale_parameters = [scale_parameters]
        scale_parameters = np.array(scale_parameters)
        max_alpha = np.max(np.abs(scale_parameters))

        all_colors = []
        all_labels = []
        fig, ax = plt.subplots(figsize=(10, 4))
        for alpha in scale_parameters:
            t = np.abs(alpha) / max_alpha
            color = (
                _adjust_color_intensity("tab:blue", t)
                if alpha > 0
                else _adjust_color_intensity("tab:red", t)
            )
            all_colors.append(color)

            _, X_prime = change_poi_fn(
                X,
                change_poi,
                alpha,
                seasonality,
            )
            label = (
                f"Perturbed input (+{int(100*alpha)}%) ($\mathbf{{x}}^\prime, \\alpha={alpha}$)"
                if alpha > 0
                else f"Perturbed input ({int(100*alpha)}%) ($\mathbf{{x}}^\prime, \\alpha={alpha}$)"
            )
            all_labels.append(label)
            ax.plot(X_prime, label=label, color=color, lw=3)

        color_x = "black"
        label_x = "Input ($\mathbf{x}$)"
        ax.plot(X.squeeze(), label=label_x, color=color_x, lw=3)
        all_colors.append(color_x)
        all_labels.append(label_x)

        sort_order_negative = np.argsort(scale_parameters[scale_parameters < 0])
        x_location = [-1]
        sort_order_positive = np.argsort(scale_parameters[scale_parameters > 0])[
            ::-1
        ] + len(sort_order_negative)
        sort_order = np.concatenate(
            [sort_order_positive, x_location, sort_order_negative]
        )
        all_labels = [all_labels[i] for i in sort_order]
        all_colors = [all_colors[i] for i in sort_order]

        legend_handles = [
            mlines.Line2D([0], [0], color=color, lw=3) for color in all_colors
        ]

        ax.legend(
            legend_handles,
            all_labels,
            bbox_to_anchor=(0, 1.12),
            loc="upper left",
            labelspacing=0.5,
            ncols=len(scale_parameters) + 1,
        )

        ax.set_xlabel("Time step")
        ax.set_ylabel("Value")
        ax.set_xticks(np.arange(0, len(X)), np.arange(1, len(X) + 1))

        _save_show_plot(fig, filename)

    def _plot_change_ratio(
        self,
        X: np.ndarray,
        target_poi: str,
        change_pois: Union[str, List[str]],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        relative: bool = True,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the change ratios for a given target point of interest (POI) and multiple change points of interest (POIs).
        The plot shows the change ratios for each change POI with respect to the target POI across all scale parameters.
        The x-axis represents the scale parameters, and the y-axis represents the change ratios.
        Positive change ratios indicate a positive correlation between change POI and target POI, and negative change ratios indicate a negative correlation.
        Optionally, save the plot to a file.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        target_poi : str
            The name of the target point of interest.
        change_pois : Union[str, List[str]]
            The names of the change points of interest. If a single string is passed, only one line will be plotted.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        relative : bool, optional
            Whether to plot the relative change ratios. Default is True.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        if isinstance(change_pois, str):
            change_pois = [change_pois]

        fig, ax = plt.subplots(figsize=(4, 4))
        if not relative:  # Plot reference line
            ax.plot(
                scale_parameters,
                1 + np.array(scale_parameters),
                linestyle="--",
                color=("black", 0.7),
                label="",
            )
            ax.axhline(1, linestyle="--", color="lightgrey", lw=1)
        else:
            ax.axhline(0, linestyle="--", color="lightgrey", lw=1)
        ax.axvline(0, linestyle="--", color="lightgrey", lw=1)
        # target_change_ratios is of shape (P, A, T, N, C)
        target_change_ratios, _ = self.pax_ts._get_change_ratio(
            X, target_poi, change_pois, scale_parameters, seasonality, scaler, relative
        )
        # In this plot T=1
        # Average across (N,C) if multiple samples and channels are provided
        target_change_ratios = np.mean(target_change_ratios, axis=(2, 3, 4))

        for change_poi, change_ratio in zip(
            change_pois, target_change_ratios
        ):  # Iterate over P axis
            ax.plot(
                scale_parameters,
                change_ratio,
                label=f"Change {change_poi} ($p(\cdot)={change_poi}$)",
            )  # Plot all values of A axis
        legend = ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_xlabel("Scale parameter ($\\alpha$)")
        ax.set_ylabel(
            "Normalized absolute change ratio $r_{\pi\\alpha}$"
            if relative
            else "Percentual change ratio $r_{\pi\\alpha}$"
        )

        # Get position of text relative to legend
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox_pixel = legend.get_window_extent(renderer=renderer)
        bbox_fig = bbox_pixel.transformed(fig.transFigure.inverted())
        x_center = (bbox_fig.x0 + bbox_fig.x1) / 2
        y_below = bbox_fig.y0 - 0.02

        fig.text(
            x_center,
            y_below,
            f"Target: {target_poi} ($\pi(\cdot)={target_poi}$),",
            fontsize=10,
            ha="center",
            va="top",
        )
        equation_text = (
            "where $r_{\pi\\alpha}=\\frac{\pi(\mathbf{\hat{y}}^{\prime}) -\pi(\mathbf{\hat{y}})}{d}$"
            if relative
            else "where $r_{\pi\\alpha}=\\frac{\pi(\mathbf{\hat{y}}^{\prime})}{\pi(\mathbf{\hat{y}})}$"
        )

        fig.text(
            x_center,
            y_below - 0.05,
            equation_text,
            fontsize=10,
            ha="center",
            va="top",
        )

        _save_show_plot(fig, filename)

    def plot_absolute_change_ratio(
        self,
        X: np.ndarray,
        target_poi: str,
        change_pois: Union[str, List[str]],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the absolute change ratios for a given target point of interest (POI) and multiple change points of interest (POIs).
        The plot shows the absolute change ratios for each change POI with respect to the target POI across all scale parameters.
        The x-axis represents the scale parameters, and the y-axis represents the change ratios.
        Positive change ratios indicate a positive correlation between change POI and target POI, and negative change ratios indicate a negative correlation.
        Optionally, save the plot to a file.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        target_poi : str
            The name of the target point of interest.
        change_pois : Union[str, List[str]]
            The names of the change points of interest. If a single string is passed, only one line will be plotted.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        self._plot_change_ratio(
            X,
            target_poi,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=False,
            filename=filename,
        )

    def plot_relative_change_ratio(
        self,
        X: np.ndarray,
        target_poi: str,
        change_pois: Union[str, List[str]],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the relative change ratios for a given target point of interest (POI) and multiple change points of interest (POIs).
        The plot shows the relative change ratios (normalized by amount of change) for each change POI with respect to the target POI across all scale parameters.
        The x-axis represents the scale parameters, and the y-axis represents the change ratios.
        Positive change ratios indicate a positive correlation between change POI and target POI, and negative change ratios indicate a negative correlation.
        Optionally, save the plot to a file.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        target_poi : str
            The name of the target point of interest.
        change_pois : Union[str, List[str]]
            The names of the change points of interest. If a single string is passed, only one line will be plotted.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        self._plot_change_ratio(
            X,
            target_poi,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
            relative=True,
            filename=filename,
        )

    def plot_relative_poi_importance(
        self,
        X: np.ndarray,
        target_poi: str,
        change_pois: List[str],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the relative importance of each change point of interest (POI) for a given target POI.
        The plot shows the average change ratios for each change POI with respect to the target POI across all scale parameters.
        The x-axis represents the change ratio, and the y-axis represents categorical points of interest.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        target_poi : str
            The name of the target point of interest.
        change_pois : List[str]
            The names of the change points of interest.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        positive_indices = np.where(np.array(scale_parameters) > 0)[0]
        negative_indices = np.where(np.array(scale_parameters) < 0)[0]

        # target_change_ratios is of shape (P, A, T, N, C)
        target_change_ratios, _ = self.pax_ts.get_relative_change_ratio(
            X,
            target_poi,
            change_pois,
            scale_parameters,
            seasonality,
            scaler,
        )

        # In this plot, T=1
        # average across (T,N,C) axis if multiple samples and channels are provided
        array = np.mean(target_change_ratios, axis=(2, 3, 4))
        # Mean change ratios for negative and positive separately, average across (A) axis by sign
        mean_negative_change_ratio = np.mean(
            -array[:, negative_indices], axis=1
        )  # Shape (P)
        mean_positive_change_ratio = np.mean(
            array[:, positive_indices], axis=1
        )  # Shape (P)
        mean_change_ratio = np.mean(
            np.stack([mean_positive_change_ratio, mean_negative_change_ratio], axis=1),
            axis=1,
        )

        fig, ax = plt.subplots(figsize=(10, 4))
        bars = ax.barh(change_pois, mean_change_ratio, color="tab:blue")

        ax.set_xlabel(f"Relative importance for {target_poi} ($\\bar{{r}}_\pi$)")
        ax.set_ylabel("Change POI ($p(\cdot)$)")

        # Annotate bars
        for bar in bars:
            width = bar.get_width()
            offset = (-5, 0) if width > 0 else (5, 0)
            ha = "right" if width > 0 else "left"
            ax.annotate(
                "{:.2g}".format(width),
                xy=(0, bar.get_y() + bar.get_height() / 2),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                color="black",
                va="center",
            )

        # Add a vertical line at x=0
        ax.axvline(x=0, color="black", linestyle="--", lw=1)

        _save_show_plot(fig, filename)

    def plot_timestep_importance(
        self,
        X: np.ndarray,
        target_poi: str,
        index_change_pois: List[str],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        show_data: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the change ratios for a given single target point of interest (POI) over multiple index points of interest to change.
        The plot shows the change ratios for each index change POI at each time step.
        The x-axis represents the time steps, and the y-axis represents the change ratios.
        Optionally, the original data can be plotted in the background.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        target_poi : str
            The name of the target point of interest.
        index_change_pois : List[str]
            The names of the change points of interest. All points of interest should be indexed values, similar to "IndexedValue_N".
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        show_data : bool, optional
            Whether to show the original data in the background. Default is False.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        # check index_change_pois
        indices = []
        for poi_name in index_change_pois:
            assert poi_name.startswith("IndexedValue")
            indices.append(int(poi_name.split("_")[1]))

        # change_ratios is of shape (P, A, T, N, C)
        change_ratios, _ = self.pax_ts.get_relative_change_ratio(
            X, target_poi, index_change_pois, scale_parameters, seasonality, scaler
        )

        # In this plot, T=1
        # Average across (A, T, N, C) axis
        means = np.mean(change_ratios, axis=(1, 2, 3, 4))

        fig, ax = plt.subplots(figsize=(8, 4), dpi=600)
        lw_px = fig.dpi / 72

        # horizontal reference line at 0
        ax.axhline(0, linewidth=1, linestyle="--")

        # plot lines + scatter points on top
        ax.vlines(indices, 0, means, colors="tab:blue", linewidth=1)
        ax.scatter(
            np.array(indices) + 1e-3 * lw_px,
            means,
            s=60,
            facecolors="none",
            edgecolors="tab:blue",
            zorder=3,
        )

        if show_data:
            assert X.ndim == 1, "X should be a 1D array to plot the data"
            ax2 = ax.twinx()
            ax2.plot(
                np.arange(len(X)),
                _scale_reshape(X[np.newaxis, np.newaxis, :], scaler, inverse=True)[
                    0, 0, :
                ],
                color="tab:orange",
                alpha=0.3,
                linewidth=3,
            )
            ax2.set_ylabel("Value")

        ax.set_xlabel("Time step")
        ax.set_ylabel("Relative Importance $\\bar{r}_\pi$")
        ax.set_xticks(np.arange(len(X)), np.arange(len(X)) + 1)
        # ax.grid(True, linewidth=0.3)

        legend_actors = [
            mlines.Line2D([0], [0], color="tab:blue", lw=3),
            mlines.Line2D([0], [0], color=("tab:orange", 0.3), lw=3),
        ]
        labels = ["Relative Importance ($\\bar{r}_\pi$)", "Data ($\mathbf{x}$)"]
        legend = ax.legend(
            legend_actors,
            labels,
            bbox_to_anchor=(0, 1.12),
            loc="upper left",
            ncols=2,
        )

        # Get position of text relative to legend
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox_pixel = legend.get_window_extent(renderer=renderer)
        bbox_fig = bbox_pixel.transformed(fig.transFigure.inverted())
        y_center = (bbox_fig.y0 + bbox_fig.y1) / 2
        x_end = bbox_fig.x1 + 0.01

        fig.text(
            x_end,
            y_center,
            f"Target: {target_poi} ($\pi(\cdot)={target_poi}$)",
            fontsize=10,
            ha="left",
            va="center",
        )

        _save_show_plot(fig, filename)

    def plot_change_ratios_heatmap(
        self,
        X: np.ndarray,
        change_pois: List[str],
        target_pois: List[str],
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        change_ratios: Optional[np.ndarray] = None,
        scaler: Optional[StandardScaler] = None,
        normalize_rows: bool = True,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot a heatmap of the change ratios for multiple target points of interest (POIs) and change POIs.
        The heatmap shows the average change ratios for each target POI with respect to each change POI.
        The color intensity indicates the strength of the relationship.

        Parameters
        ----------
        X : np.ndarray of shape (L), (N,L), or (N,C,L)
            The time series data.
        change_pois : List[str]
            The names of the change points of interest.
        target_pois : List[str]
            The names of the target points of interest.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        change_ratios : np.ndarray, optional
            The change ratios to plot. If provided, they do not need to be calculated. Note that,
            if change ratios are provided, the passed scale_parameters need to match.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        normalize_rows : bool, optional
            Whether to normalize the rows of the heatmap. Default is True.
        xlabel : str, optional
            The label for the x-axis. Default is None.
        ylabel : str, optional
            The label for the y-axis. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        if change_ratios is None:
            # Calculate change ratios
            change_ratios, _ = self.pax_ts.get_relative_change_ratio(
                X, target_pois, change_pois, scale_parameters, seasonality, scaler
            )
            # change ratios is of shape (P, A, T, N, C)
            # average across (N,C axis)
            change_ratios = np.mean(change_ratios, axis=(3, 4))
        positive_indices = np.where(np.array(scale_parameters) > 0)[0]
        negative_indices = np.where(np.array(scale_parameters) < 0)[0]
        # change_ratios is of shape (P, A, T)
        heatmap_relation_positive = change_ratios[:, positive_indices, :]
        heatmap_relation_negative = -change_ratios[:, negative_indices, :]
        # heatmap_relation is of shape (P,T)
        heatmap_relation = np.mean(
            np.concatenate(
                [heatmap_relation_positive, heatmap_relation_negative], axis=1
            ),
            axis=1,
        ).T  # Shape (T, P)

        c_range = ["#888888",  # gray
           "#B4B4B4",  # Light gray
           "#f7f7f7",  # Off-white
           "#F8AB75",  # Light orange
           "#FB5409"]  # orange
        cmap = mcolors.ListedColormap(c_range)

        # Create an empty RGB image
        rgb_image = np.zeros((*heatmap_relation.shape, 4))
        if not normalize_rows:
            abs_max = np.max(np.abs(heatmap_relation))

        for i, row in enumerate(heatmap_relation):
            vmin = row.min()
            vmax = row.max()

            # To guarantee symmetric color mapping around 0
            if normalize_rows:
                abs_max = max(abs(vmin), abs(vmax))
            if abs_max == 0:
                norm_row = np.full_like(row, 0.5)
            else:
                norm = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
                norm_row = norm(row)
            rgb_image[i, :] = cmap(norm_row)

        # Plot the image
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(rgb_image, aspect="auto")
        ax.set_xticks(
            range(len(change_pois)),
            [format_poi_name(poi) for poi in change_pois],
            fontsize="small",
        )
        ax.set_yticks(
            range(len(target_pois)),
            [format_poi_name(poi) for poi in target_pois],
            fontsize="small",
        )

        ax.set_xlabel("Change POI" if xlabel is None else xlabel)
        ax.set_ylabel("Target POI" if ylabel is None else ylabel)

        cbar_norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        sm = ScalarMappable(norm=cbar_norm, cmap=cmap)
        sm.set_array([])  # Required for older matplotlib versions

        # Add colorbar to the plot
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("Relative Importance $\\bar{r}_\pi$")
        cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
        cbar.set_ticklabels(
            [
                "-1 (Negative\n correlation)",
                "-0.5",
                "0 (No\n correlation)",
                "0.5",
                "1 (Positive\n correlation)",
            ]
        )

        _save_show_plot(fig, filename)

    def plot_change_prediction(
        self,
        X: np.ndarray,
        change_poi: str,
        scale_parameters: List[float],
        seasonality: Optional[int] = None,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot the original input (X) and prediction (y_pred) of the model as well as the
        changed inputs (X_prime) and changed prediction (y_pred_prime) for a given point of interest (POI) and multiple scale parameters.
        Optionally, save the plot to a file.

        Parameters
        ----------
        X : np.ndarray of shape (L)
            The time series data.
        change_poi : str
            The name of the point of interest to change.
        scale_parameters : List[float]
            The scale parameters for the change.
        seasonality : int, optional
            The seasonality of the time series.
        filename : str, optional
            The name of the file to save the plot.
        """
        fig, ax = plt.subplots(figsize=(10, 4))
        y_pred = self.pax_ts._forecast(_make_3d(X)).squeeze()

        scale_parameters = np.array(scale_parameters)
        max_alpha = np.max(np.abs(scale_parameters))
        all_colors = []
        all_labels = []
        for alpha in scale_parameters:
            _, X_prime = change_poi_fn(
                X,
                poi_name=change_poi,
                alpha=alpha,
                seasonality=seasonality,
            )
            y_pred_prime = self.pax_ts._forecast(_make_3d(X_prime)).squeeze()
            t = np.abs(alpha) / max_alpha
            color = (
                _adjust_color_intensity("tab:blue", t)
                if alpha > 0
                else _adjust_color_intensity("tab:red", t)
            )
            label_x = (
                f"Perturbed input (+{int(100*alpha)}%) ($\mathbf{{x}}^\prime, \\alpha={alpha}$)"
                if alpha > 0
                else f"Perturbed input ({int(100*alpha)}%) ($\mathbf{{x}}^\prime, \\alpha={alpha}$)"
            )
            label_y_pred = (
                f"Perturbed forecast (+{int(100*alpha)}%) ($\mathbf{{\hat{{y}}}}^\prime, \\alpha={alpha}$)"
                if alpha > 0
                else f"Perturbed forecast ({int(100*alpha)}%) ($\mathbf{{\hat{{y}}}}^\prime, \\alpha={alpha}$)"
            )
            ax.plot(X_prime, label="X prime", color=color, lw=3)
            all_colors.append(color)
            all_labels.append(label_x)
            ax.plot(
                np.arange(y_pred.size + 1) + X.size - 1,
                np.concatenate([X_prime[-1:], y_pred_prime]),
                color=color,
                linestyle="--",
                lw=3,
            )
            all_colors.append(color)
            all_labels.append(label_y_pred)

        ax.set_xlabel("Time step", fontdict={"fontsize": "large"})
        ax.set_ylabel("Value", fontdict={"fontsize": "large"})
        ax.set_xticks(
            np.arange(0, len(X) + len(y_pred)),
            np.arange(1, len(X) + len(y_pred) + 1),
            fontdict={"fontsize": "large"},
        )
        ax.set_yticklabels(ax.get_yticklabels(), fontdict={"fontsize": "large"})
        ax.xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))

        ax.axvline(
            x=len(X) - 1,
            color="lightgrey",
            linestyle="--",
            lw=1,
        )

        color_x = "black"
        label_x = "Input ($\mathbf{x}$)"
        ax.plot(X.squeeze(), label=label_x, color=color_x, lw=3)
        all_colors.append(color_x)
        all_labels.append(label_x)

        label_y_pred = "Forecast ($\mathbf{\hat{y}}$)"
        ax.plot(
            np.arange(y_pred.size + 1) + X.size - 1,
            np.concatenate([X[-1:], y_pred]),
            color="black",
            linestyle="--",
            lw=3,
        )
        all_colors.append(color_x)
        all_labels.append(label_y_pred)

        legend_handles, legend_labels = _sort_legend_labels_handles(
            scale_parameters, all_colors, all_labels
        )

        ax.legend(
            legend_handles,
            legend_labels,
            bbox_to_anchor=(-0.08, 1.25),
            loc="upper left",
            labelspacing=0,
            ncols=len(scale_parameters) + 1,
            fontsize="large",
        )

        _save_show_plot(fig, filename)

    def plot_multivariate_change_ratios(
        self,
        X: np.ndarray,
        change_channel: int,
        target_channel: int,
        scale_parameters: List[float] = DEFAULT_SCALE_PARAMETERS,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        normalize_rows: bool = True,
        normalize_reflexive: bool = True,
        xlabel: str = None,
        ylabel: str = None,
        filename: Optional[str] = None,
    ) -> None:
        """Plot multivariate change ratios between time steps.

        A heatmap visualizes how altering one channel affects another across
        different forecast horizons. Values are averaged over samples and
        positive/negative scale parameters.

        Parameters
        ----------
        X : np.ndarray of shape (C,L), or (N,C,L)
            The time series data.
        change_channel : int
            The index of the channel to change.
        target_channel : int
            The index of the target channel to observe changes on.
        scale_parameters : List[float], optional
            The scale parameters for the change. Default is a list of values from -0.1 to 0.1.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        change_ratios : np.ndarray, optional
            The change ratios to plot. If provided, they do not need to be calculated. Note that,
            if change ratios are provided, the passed scale_parameters need to match.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        normalize_rows : bool, optional
            Whether to normalize the rows of the heatmap. Default is True.
        normalize_reflexive : bool, optional
            Whether to normalize by the reflexive change ratios. Default is True.
        xlabel : str, optional
            The label for the x-axis. Default is None.
        ylabel : str, optional
            The label for the y-axis. Default is None.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        assert X.ndim >= 2, "X should be a 2D or 3D array"
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        C = X.shape[1]
        assert C > 1, "X should have more than one channel"
        N, C, L = X.shape

        # Calculate change ratios
        change_ratios = self.pax_ts.get_multivariate_change_ratio_low_level(
            X, change_channel, target_channel, scale_parameters, seasonality, scaler
        )  # change ratios is of shape (L, A, H, N))
        # Average across N axis
        change_ratios = np.mean(change_ratios, axis=-1)  # (L, A, H)
        H = change_ratios.shape[-1]
        positive_indices = np.where(np.array(scale_parameters) > 0)[0]
        negative_indices = np.where(np.array(scale_parameters) < 0)[0]
        # heatmap_relation is of shape (L,H)
        heatmap_relation_positive = change_ratios[:, positive_indices, :]
        heatmap_relation_negative = -change_ratios[:, negative_indices, :]
        heatmap_relation = np.mean(
            np.concatenate(
                [heatmap_relation_positive, heatmap_relation_negative], axis=1
            ),
            axis=(1),
        ).T  # Shape (H, L)

        if normalize_reflexive:
            reflexive_change_ratios = (
                self.pax_ts.get_multivariate_change_ratio_low_level(
                    X,
                    target_channel,
                    target_channel,
                    scale_parameters,
                    seasonality,
                    scaler,
                )
            )
            reflexive_change_ratios = np.mean(reflexive_change_ratios, axis=-1)
            reflexive_relation_positive = reflexive_change_ratios[
                :, positive_indices, :
            ]
            reflexive_relation_negative = -reflexive_change_ratios[
                :, negative_indices, :
            ]
            reflexive_relation = np.mean(
                np.concatenate(
                    [reflexive_relation_positive, reflexive_relation_negative], axis=1
                ),
                axis=(1),
            ).T

        cmap = cmaps["RdBu"]
        # Plot the image
        fig, ax = plt.subplots(figsize=(8, 6))
        if normalize_rows:
            # Create an empty RGB image
            rgb_image = np.zeros((*heatmap_relation.shape, 4))

            for i, row in enumerate(heatmap_relation):
                # To guarantee symmetric color mapping around 0
                if normalize_reflexive:
                    abs_max = np.max(np.abs(reflexive_relation[i]))
                else:
                    abs_max = np.max(np.abs(row))
                if abs_max == 0:
                    norm_row = np.full_like(row, 0.5)
                else:
                    norm = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
                    norm_row = norm(row)
                rgb_image[i, :] = cmap(norm_row)
            ax.imshow(rgb_image, aspect="auto")
        else:
            if normalize_reflexive:
                abs_max = np.max(np.abs(reflexive_relation))
            else:
                abs_max = np.max(np.abs(heatmap_relation))
            if abs_max == 0:
                abs_max = 1e-12
            cbar_min = -abs_max
            cbar_max = abs_max
            ax.imshow(
                heatmap_relation, aspect="auto", cmap=cmap, vmin=cbar_min, vmax=cbar_max
            )
        ax.set_xticks(
            range(L),
            [format_poi_name(str(poi + 1)) for poi in range(L)],
            fontsize="small",
        )
        ax.set_yticks(
            range(H),
            [format_poi_name(str(poi + 1)) for poi in range(H)],
            fontsize="small",
        )

        ax.set_xlabel("Change time step index" if xlabel is None else xlabel)
        ax.set_ylabel("Target time step index" if ylabel is None else ylabel)

        if normalize_rows:
            cbar_min = -1
            cbar_max = 1
            cbar_norm = mcolors.TwoSlopeNorm(vmin=cbar_min, vcenter=0, vmax=cbar_max)
        else:
            cbar_norm = mcolors.TwoSlopeNorm(vmin=cbar_min, vcenter=0, vmax=cbar_max)
        sm = ScalarMappable(norm=cbar_norm, cmap=cmap)
        sm.set_array([])  # Required for older matplotlib versions

        # Add colorbar to the plot
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("Relative Importance $\\bar{r}_\pi$")
        cbar.set_ticks([cbar_min, 0.5 * cbar_min, 0, 0.5 * cbar_max, cbar_max])
        cbar.set_ticklabels(
            [
                "-1 (Negative\n correlation)",
                "-0.5",
                "0 (No\n correlation)",
                "0.5",
                "1 (Positive\n correlation)",
            ]
        )

        _save_show_plot(fig, filename)

    def plot_multivariate_graph(
        self,
        X: np.ndarray,
        scale_parameters: Union[float, List[float]],
        change_ratios: Optional[np.ndarray] = None,
        seasonality: Optional[int] = None,
        scaler: Optional[StandardScaler] = None,
        plot_all: bool = False,
        normalize_reflexive: bool = False,
        plot_reflexive: bool = False,
        filename: Optional[str] = None,
    ) -> None:
        """
        Plot a multivariate graph of change ratios.
        The graph shows the change ratios between different channels of the input data.
        The nodes represent the channels, and the edges represent the change ratios between them.
        The color and width of the edges indicate the strength and direction of the change ratios.

        Parameters
        ----------
        X : np.ndarray of shape (C,L), or (N,C,L)
            The time series data.
        scale_parameters : Union[float, List[float]]
            The scale parameters for the change. If a single float is passed, it will be used for all channels.
        change_ratios : np.ndarray, optional
            The change ratios to plot. If provided, they do not need to be calculated. Note that,
            if change ratios are provided, the passed scale_parameters need to match.
        seasonality : int, optional
            The seasonality of the time series. Default is None.
        scaler : StandardScaler, optional
            The scaler to use for scaling the data. Default is None.
        plot_all : bool, optional
            Whether to plot all edges or only the strong ones. Default is False.
        normalize_reflexive : bool, optional
            Whether to normalize the change ratios based on the reflexive change ratios (autocorrelation). Default is False.
        plot_reflexive : bool, optional
            Whether to plot reflexive edges (self-loops). Default is False.
        filename : str, optional
            The name of the file to save the plot. If None, the plot will be shown.
        """
        assert X.ndim >= 2, "X should be a 2D or 3D array"
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        C = X.shape[1]
        assert C > 1, "X should have more than one channel"

        if isinstance(scale_parameters, float):
            scale_parameters = [scale_parameters]

        if change_ratios is None:
            # Calculate change ratios, it is of shape (C, C, A, N)
            change_ratios = self.pax_ts.get_multivariate_change_ratio_high_level(
                X, scale_parameters, seasonality, scaler
            )

            # Average across N axis
            change_ratios = np.mean(change_ratios, axis=-1)
            # change_ratios is of shape (C,C,A)

        change_ratios = np.mean(change_ratios, axis=-1)  # Average across A axis
        # change_ratios is of shape (C,C)
        fig, ax = plt.subplots(figsize=(8, 6))

        # Arange nodes
        angles = np.linspace(0, 2 * np.pi, C, endpoint=False)
        node_x = np.cos(angles)
        node_y = np.sin(angles)

        draw_arrows = True
        # Correlation range for color mapping and line-width scaling
        if normalize_reflexive:
            max_abs = np.max(np.abs(change_ratios))
            vmin = np.min(change_ratios)
        else:
            max_abs = np.max(np.abs(change_ratios[~np.eye(C, dtype=bool)]))
            vmin = np.min(change_ratios[~np.eye(C, dtype=bool)])
        if max_abs == 0:  # avoid division by zero / flat colormap
            max_abs = 1e-12
            draw_arrows = False

        #cmap = plt.get_cmap("Purples")
        # cmap = plt.get_cmap("RdBu")
        c_range = ["#888888",  # gray
           "#B4B4B4",  # Light gray
           "#f7f7f7",  # Off-white
           "#F8AB75",  # Light orange
           "#FB5409"]  # orange
        cmap = mcolors.LinearSegmentedColormap.from_list("custom_smooth", c_range, N=256)
        norm = mcolors.Normalize(vmin=vmin, vmax=max_abs)
        # norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        normalized_change_ratios = norm(change_ratios)

        lw_min, lw_max = 0.5, 4

        eps = 0.01
        curve_rad = 0.15
        length_factor, width_factor = 0.3, 0.2
        r = 0.1

        def bezier_coeffs(P0, P1, P2, P3):
            c0 = P0
            c1 = 3 * (P1 - P0)
            c2 = 3 * (P2 - 2 * P1 + P0)
            c3 = P3 - 3 * P2 + 3 * P1 - P0
            return c0, c1, c2, c3

        def bezier_eval(c0, c1, c2, c3, t):
            return ((c3 * t + c2) * t + c1) * t + c0

        if draw_arrows or plot_all:
            for i in range(C):
                for j in range(C):
                    corr = normalized_change_ratios[i, j]
                    if not plot_all and abs(corr) <= eps:
                        continue
                    # Width and color encode strength + sign
                    line_width = lw_min + (lw_max - lw_min) * corr
                    edge_color = cmap(corr)
                    # edge_color = cmap(norm_corr) if norm_corr > eps else "lightgrey"
                    if i == j:
                        if not plot_reflexive:
                            continue
                        x, y = node_x[i], node_y[i]
                        source = np.array((x, y))
                        direction = np.array((x, y))
                        target = source + direction * length_factor
                        orthogonal = np.array((-direction[1], direction[0]))
                        o1 = target + orthogonal * width_factor
                        o2 = target - orthogonal * width_factor
                        c0, c1, c2, c3 = bezier_coeffs(
                            source - source, o1 - source, o2 - source, source - source
                        )
                        xp = np.array([c0[0], c1[0], c2[0], c3[0]])
                        yp = np.array([c0[1], c1[1], c2[1], c3[1]])
                        S = np.convolve(xp, xp) + np.convolve(yp, yp)
                        S[0] -= r**2
                        t_candidates = np.roots(S[::-1])
                        t0 = min(
                            t.real
                            for t in t_candidates
                            if abs(t.imag) < 1e-8 and 0 <= t.real <= 1
                        )
                        Pstart = bezier_eval(c0, c1, c2, c3, t0) + source
                        verts = [Pstart, o1, o2, source]
                        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
                        path = Path(verts, codes)
                        arrow = FancyArrowPatch(
                            path=path,
                            arrowstyle="<|-",
                            linewidth=line_width,
                            color=edge_color,
                            mutation_scale=15,
                            zorder=2,
                        )
                        ax.add_patch(arrow)
                        continue
                    # If the opposite direction also exists and is strong,
                    # add a small curvature to avoid arrow overlap.
                    opposite_strong = normalized_change_ratios[j, i] > eps
                    rad = curve_rad if (opposite_strong and i < j) or plot_all else 0.0
                    z_index = int(100 * corr)
                    arrow = FancyArrowPatch(
                        (node_x[i], node_y[i]),
                        (node_x[j], node_y[j]),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>",
                        shrinkA=18,
                        shrinkB=18,  # leave room for node circles
                        linewidth=line_width,
                        color=edge_color,
                        alpha=0.9,
                        mutation_scale=15,
                        zorder=z_index,
                    )
                    ax.add_patch(arrow)
        else:
            ax.text(
                0,
                0,
                "No correlation",
                ha="center",
                va="center",
                fontsize="large",
            )

        for k in range(C):
            circle = Circle(
                (node_x[k], node_y[k]),
                radius=r,
                facecolor="white",
                edgecolor="black",
                linewidth=1.5,
                zorder=3,
            )
            ax.add_patch(circle)

            ax.text(
                node_x[k],
                node_y[k],
                f"{k}",
                ha="center",
                va="center",
                fontsize="medium",
                zorder=4,
            )

        # Draw a single circle as legend for the channel
        axis_limit = 1.3
        ax.add_patch(
            Circle(
                (-1, axis_limit - r * 1.5),
                radius=r,
                facecolor="white",
                edgecolor="black",
                linewidth=1.5,
                zorder=3,
            )
        )
        ax.set_xlim(-axis_limit, axis_limit)
        ax.set_ylim(-axis_limit, axis_limit)
        ax.text(
            -1,
            axis_limit - r * 1.5,
            "C",
            ha="center",
            va="center",
            fontsize="medium",
            zorder=4,
        )
        ax.text(
            -0.89,
            axis_limit - r * 1.5,
            "Channel",
            ha="left",
            va="center",
            fontsize="medium",
            zorder=4,
        )

        ax.set_aspect("equal")
        ax.axis("off")

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Relative Importance $\\bar{R}_c$")
        cbar.set_ticks([norm.vmin, (norm.vmin + norm.vmax) / 2, norm.vmax])
        cbar.set_ticklabels(
            [
                f"No correlation",
                f"Medium correlation",
                f"Strong correlation",
            ]
        )

        _save_show_plot(fig, filename)


def _adjust_color_intensity(color: str, intensity: float) -> tuple[float, float, float]:
    original_rgb = mcolors.to_rgb(color)
    white = (1, 1, 1)
    new_rgb = tuple(
        (1 - intensity) * w + intensity * c for w, c in zip(white, original_rgb)
    )
    return new_rgb


def _save_show_plot(fig: plt.Figure, filename: Optional[str]) -> None:
    if filename is not None:
        fig.savefig(filename, dpi=600, bbox_inches="tight")
    else:
        plt.tight_layout()
        plt.show()


def _sort_legend_labels_handles(
    scale_parameters: np.ndarray,
    all_colors: List[tuple],
    all_labels: List[str],
) -> tuple[List[mlines.Line2D], List[str]]:
    def _fix_sort_order(sort_order):
        sort_order_x = sort_order * 2
        sort_order_y = sort_order * 2 + 1
        return np.column_stack((sort_order_x, sort_order_y)).ravel(order="C")

    # Sort legend labels and handles, print legend
    sort_order_negative = np.argsort(scale_parameters[scale_parameters < 0])
    sort_order_negative = _fix_sort_order(sort_order_negative)

    x_location = [-2, -1]

    sort_order_positive = np.argsort(scale_parameters[scale_parameters > 0])[::-1]
    sort_order_positive = _fix_sort_order(sort_order_positive)
    sort_order_positive = sort_order_positive + len(sort_order_negative)

    sort_order = np.concatenate([sort_order_positive, x_location, sort_order_negative])
    all_labels = [all_labels[i] for i in sort_order]
    all_colors = [all_colors[i] for i in sort_order]

    legend_handles = []
    legend_labels = []
    for i, color in enumerate(all_colors):
        line = mlines.Line2D([0], [0], color=color, lw=3)
        legend_labels.append(all_labels[i])
        if i % 2 == 0:
            legend_handles.append(line)
        else:
            line.set_linestyle("--")
            legend_handles.append(line)
    return legend_handles, legend_labels
