import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.metrics import dtw


class PaddingExplainabilityAnalyzer:
    """
    Analyze how padding impacts explainability, feature importance,
    model performance, and representative time-series prototypes.
    """

    def __init__(
        self,
        X_padded,
        feature_names,
        explainer,
        y_true,
        y_pred,
        padding_value=-100.0,
        random_state=42
    ):
        self.X_padded = X_padded
        self.feature_names = feature_names
        self.explainer = explainer
        self.y_true = np.asarray(y_true)
        self.y_pred = np.asarray(y_pred)
        self.padding_value = padding_value
        self.random_state = random_state

        self.pad_stats = None
        self.clean_idx = None
        self.messy_idx = None
        self.threshold = None

    # ------------------------------------------------------------------ #
    # 1. Padding statistics + distribution
    # ------------------------------------------------------------------ #
    def compute_padding_stats(self):
        n_samples, T, F = self.X_padded.shape

        padded_mask = (self.X_padded == self.padding_value)
        padded_timesteps = padded_mask.all(axis=2)

        num_padded = padded_timesteps.sum(axis=1)
        ratio_padded = num_padded / T

        self.pad_stats = pd.DataFrame({
            "num_padded": num_padded,
            "ratio_padded": ratio_padded
        })

        return self.pad_stats

    def plot_padding_distribution(self, save_path: str | None = None):
        """
        Plot histogram of number of padded timesteps per sequence.

        If save_path is provided, saves the plot to that file.
        Otherwise, shows the plot.
        """
        if self.pad_stats is None:
            self.compute_padding_stats()

        plt.figure(figsize=(10, 5))
        plt.hist(
            self.pad_stats["num_padded"],
            bins=range(0, int(self.pad_stats["num_padded"].max()) + 2),
            edgecolor="black"
        )
        plt.xlabel("Number of padded timesteps")
        plt.ylabel("Count of sequences")
        plt.title("Distribution of padded timesteps per customer")
        plt.grid(alpha=0.3)

        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
            plt.close()

        print(self.pad_stats["num_padded"].describe())

    # ------------------------------------------------------------------ #
    # 2. Clean vs Messy split
    # ------------------------------------------------------------------ #
    def split_clean_messy(self):
        padded_mask = (self.X_padded == self.padding_value)
        padding_density = np.mean(padded_mask, axis=(1, 2))

        self.threshold = np.median(padding_density)

        self.clean_idx = np.where(padding_density <= self.threshold)[0]
        self.messy_idx = np.where(padding_density > self.threshold)[0]

        print(
            f"Comparing {len(self.clean_idx)} Clean vs "
            f"{len(self.messy_idx)} Messy samples "
            f"(threshold={self.threshold:.2%} padding)"
        )

        return self.clean_idx, self.messy_idx

    # ------------------------------------------------------------------ #
    # 3. LIME importance (|weight|)
    # ------------------------------------------------------------------ #
    def _avg_lime_weights(self, indices, max_samples=50):
        np.random.seed(self.random_state)
        n_features = len(self.feature_names)
        aggregated = np.zeros(n_features)

        sample_idx = np.random.choice(
            indices, min(len(indices), max_samples), replace=False
        )

        for i in sample_idx:
            exp = self.explainer.explain_instance(
                i, num_features=n_features
            )

            for flat_idx, weight in exp.local_exp[1]:
                feat_idx = flat_idx % n_features
                aggregated[feat_idx] += abs(weight)

        return aggregated / len(sample_idx)

    def plot_importance_shift(self, save_path: str | None = None):
        """
        Bar plot of avg |LIME weight| for Clean vs Messy samples.

        If save_path is provided, saves the plot to that file.
        Otherwise, shows the plot.
        """
        if self.clean_idx is None or self.messy_idx is None:
            raise RuntimeError("Call split_clean_messy() before plot_importance_shift().")

        clean = self._avg_lime_weights(self.clean_idx)
        messy = self._avg_lime_weights(self.messy_idx)

        x = np.arange(len(self.feature_names))
        width = 0.35

        plt.figure(figsize=(12, 6))
        plt.bar(x - width / 2, clean, width, label="Clean", color="forestgreen")
        plt.bar(x + width / 2, messy, width, label="Messy", color="grey")

        plt.ylabel("Avg |LIME Weight|")
        plt.title("Feature Importance Shift: Clean vs Padded Data")
        plt.xticks(x, self.feature_names, rotation=90)
        plt.legend()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
            plt.close()

    # ------------------------------------------------------------------ #
    # 4. Performance comparison
    # ------------------------------------------------------------------ #
    def performance_comparison(self):
        """
        Print F1 and target rate in Clean vs Messy groups.
        """
        if self.clean_idx is None or self.messy_idx is None:
            raise RuntimeError("Call split_clean_messy() before performance_comparison().")

        metric_clean = f1_score(
            self.y_true[self.clean_idx],
            self.y_pred[self.clean_idx]
        )
        metric_messy = f1_score(
            self.y_true[self.messy_idx],
            self.y_pred[self.messy_idx]
        )

        pos_clean = self.y_true[self.clean_idx].mean()
        pos_messy = self.y_true[self.messy_idx].mean()

        print(f"Data Split Threshold: {self.threshold:.2%} padding")
        print(f"Clean Data Performance (F1):  {metric_clean:.4f}")
        print(f"Messy Data Performance (F1):  {metric_messy:.4f}")
        print(f"Target Rate in Clean Data:  {pos_clean:.2%}")
        print(f"Target Rate in Messy Data:  {pos_messy:.2%}")

    # ------------------------------------------------------------------ #
    # 5. Impact (|weight * value|)
    # ------------------------------------------------------------------ #
    def plot_impact_shift(self, max_samples=50, save_path: str | None = None):
        """
        Bar plot of avg |weight * feature_value| for Clean vs Messy.

        If save_path is provided, saves the plot to that file.
        Otherwise, shows the plot.
        """
        if self.clean_idx is None or self.messy_idx is None:
            raise RuntimeError("Call split_clean_messy() before plot_impact_shift().")

        n_features = len(self.feature_names)

        def avg_impact(indices):
            np.random.seed(self.random_state)
            aggregated = np.zeros(n_features)
            sample_idx = np.random.choice(
                indices, min(len(indices), max_samples), replace=False
            )

            for i in sample_idx:
                exp = self.explainer.explain_instance(
                    i, num_features=n_features
                )
                flat = self.X_padded[i].flatten()

                for flat_idx, weight in exp.local_exp[1]:
                    feat_idx = flat_idx % n_features
                    aggregated[feat_idx] += abs(weight * flat[flat_idx])

            return aggregated / len(sample_idx)

        clean = avg_impact(self.clean_idx)
        messy = avg_impact(self.messy_idx)

        x = np.arange(n_features)
        width = 0.35

        plt.figure(figsize=(12, 6))
        plt.bar(x - width / 2, clean, width,
                label="Clean Impact (Weight * Val)", color="forestgreen")
        plt.bar(x + width / 2, messy, width,
                label="Messy Impact (Weight * Val)", color="grey")

        plt.xticks(x, self.feature_names, rotation=90)
        plt.title('Feature Contribution: Clean vs Padded Data')
        plt.legend()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
            plt.close()
        else:
            plt.show()
            plt.close()

    # ------------------------------------------------------------------ #
    # 6. DTW prototypes (no plots here, just indices)
    # ------------------------------------------------------------------ #
    def get_dtw_dashboard_prototypes(self, clean_k=3, messy_k=2):
        """
        Select diverse time series prototypes using TimeSeriesKMeans with DTW.

        Returns a list of dicts with:
        {
            "index": global_index,
            "group": "Clean Data" / "Messy Data",
            "desc": description_string
        }
        """
        if self.clean_idx is None or self.messy_idx is None:
            raise RuntimeError("Call split_clean_messy() before get_dtw_dashboard_prototypes().")

        prototypes = []

        def _cluster_subset(indices, k, label):
            if len(indices) == 0:
                return []

            data = self.X_padded[indices]
            scaler = TimeSeriesScalerMeanVariance()
            X_scaled = scaler.fit_transform(data)

            model = TimeSeriesKMeans(
                n_clusters=k,
                metric="dtw",
                max_iter=5,
                random_state=self.random_state
            )

            labels = model.fit_predict(X_scaled)

            subset_protos = []
            for i in range(k):
                idxs = np.where(labels == i)[0]
                if len(idxs) == 0:
                    continue

                centroid = model.cluster_centers_[i]
                dists = [dtw(X_scaled[j], centroid) for j in idxs]
                best = idxs[np.argmin(dists)]
                subset_protos.append({
                    "index": int(indices[best]),
                    "group": label,
                    "desc": f"{label} – Pattern {i+1} (Shape-based)"
                })

            return subset_protos

        prototypes.extend(_cluster_subset(self.clean_idx, clean_k, "Clean Data"))
        prototypes.extend(_cluster_subset(self.messy_idx, messy_k, "Messy Data"))

        # Ensure at most 5, with simple fallback if needed
        if len(prototypes) < 5:
            import random
            remaining = 5 - len(prototypes)
            all_indices = np.concatenate([self.clean_idx, self.messy_idx])
            for _ in range(remaining):
                rand_idx = int(random.choice(all_indices))
                prototypes.append({
                    "index": rand_idx,
                    "group": "Fallback",
                    "desc": "Random Fill Prototype"
                })

        return prototypes[:5]
