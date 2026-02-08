import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class LimeClusterAnalyzer:
    """
    End-to-end analysis pipeline for clustering and visualizing LIME explanations.
    """

    def __init__(self, n_clusters=7, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10
        )

        # Will be populated after fitting
        self.cluster_labels = None
        self.X_scaled = None
        self.X_pca = None
        self.centroids_ = None
        self.loadings_ = None

    def fit(self, df_weights: pd.DataFrame):
        """
        Fits scaler, KMeans, and PCA on LIME weights.
        """
        self.df_weights_original = df_weights.copy()

        X = df_weights.fillna(0).values
        self.feature_names = df_weights.columns

        self.X_scaled = self.scaler.fit_transform(X)
        self.cluster_labels = self.kmeans.fit_predict(self.X_scaled)

        # PCA for visualization
        self.X_pca = self.pca.fit_transform(self.X_scaled)

        # Attach clusters
        self.df_weights_original["cluster"] = self.cluster_labels

        # Centroids (unscaled, interpretable)
        self.centroids_ = (
            self.df_weights_original
            .groupby("cluster")
            .mean()
        )

        # PCA Loadings
        self.loadings_ = pd.DataFrame(
            self.pca.components_,
            columns=self.feature_names,
            index=["PC1", "PC2"]
        ).T

        return self

    def plot_elbow(self, k_range=range(2, 11), show=True):
        inertias = []

        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            km.fit(self.X_scaled)
            inertias.append(km.inertia_)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(k_range, inertias, "bo-")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow Method (Scaled LIME Weights)")
        ax.grid(True)

        if show:
            plt.show()
        return fig

    def plot_cluster_map(self, save_path=None, show=True):
        fig, ax = plt.subplots(figsize=(12, 8))
        scatter = ax.scatter(
            self.X_pca[:, 0],
            self.X_pca[:, 1],
            c=self.cluster_labels,
            cmap="viridis",
            alpha=0.7
        )
        ax.set_title("LIME Cluster Map (PCA Projection)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        handles, labels = scatter.legend_elements()
        ax.legend(
            handles=handles,
            labels=[f"Cluster {i}" for i in range(self.n_clusters)]
        )
        ax.grid(True)

        if save_path:
            fig.savefig(f"{save_path}/1_cluster_map.png", bbox_inches="tight")

        if show:
            plt.show()
        return fig

    def print_cluster_dna(self, top_n=5):
        for i in range(self.n_clusters):
            centroid = self.centroids_.loc[i]

            print(f"\n--- CLUSTER {i} ---")
            print("\nTop Positive Drivers:")
            print(centroid.nlargest(top_n))

            print("\nTop Negative Drivers:")
            print(centroid.nsmallest(top_n))

    def print_pca_loadings(self, top_n=10):
        for pc in ["PC1", "PC2"]:
            print("\n" + "=" * 80)
            print(f"PCA LOADINGS — {pc}")
            print("\nPositive:")
            print(self.loadings_[pc].nlargest(top_n))

            print("\nNegative:")
            print(self.loadings_[pc].nsmallest(top_n))

    def plot_cluster_dna(self, top_n=5, save_path=None, cluster_ids=None, show=True):
        figs = {}
        clusters = cluster_ids if cluster_ids is not None else range(self.n_clusters)

        for i in clusters:
            centroid = self.centroids_.loc[i]
            pos = centroid.nlargest(top_n)
            neg = centroid.nsmallest(top_n)

            drivers = pd.concat([pos, neg]).sort_values()
            drivers = drivers[drivers != 0]

            if drivers.empty:
                print(f"Skipping Cluster {i} DNA plot.")
                continue

            fig, ax = plt.subplots(figsize=(10, 7))
            drivers.plot(
                kind="barh",
                ax=ax,
                color=(drivers > 0).map({True: '#ff0d57', False: '#1e88e5'})
            )
            ax.set_title(f"Cluster {i} DNA (Top Drivers)")
            ax.set_xlabel("Average LIME Weight")
            ax.grid(True, axis="x", linestyle="--", alpha=0.6)

            if save_path:
                fig.savefig(f"{save_path}/3_cluster_dna_cluster_{i}.png", bbox_inches="tight")
            if show:
                plt.show()

            figs[i] = fig

        return figs

    def plot_accuracy_by_cluster(self, y_true, y_pred, save_path=None, show=True, return_fig=False):
        df = pd.DataFrame({
            "cluster": self.cluster_labels,
            "correct": np.array(y_true) == np.array(y_pred)
        })

        accuracy = df.groupby("cluster")["correct"].mean()

        fig, ax = plt.subplots(figsize=(8, 5))
        accuracy.plot(kind="bar", ax=ax)
        ax.set_title("Model Accuracy by Cluster")
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.1)
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)

        if save_path:
            fig.savefig(f"{save_path}/4_accuracy_by_cluster.png", bbox_inches="tight")
        if show:
            plt.show()

        if return_fig:
            return accuracy, fig
        return accuracy
    
    def plot_cluster_distribution(self, save_path=None, show=True):
        counts = self.df_weights_original["cluster"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(8, 5))
        counts.plot(kind="bar", ax=ax)
        ax.set_title("Cluster Distribution (Prediction Personas)")
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel("Number of Customers")
        ax.grid(True)

        if save_path:
            fig.savefig(f"{save_path}/2_cluster_distribution.png", bbox_inches="tight")
        if show:
            plt.show()
        return fig

    def plot_data_profiles(self, X_padded, feature_cols, save_path=None, show=True):
        n_timesteps = X_padded.shape[1]
        feature_names = [
            f"{f}_t{t}"
            for t in range(n_timesteps)
            for f in feature_cols
        ]

        X_flat = X_padded.reshape(X_padded.shape[0], -1)
        X_flat_df = pd.DataFrame(
            X_flat,
            columns=feature_names
        )
        X_flat_df["cluster"] = self.cluster_labels

        global_avg = X_flat_df.drop("cluster", axis=1).mean()
        cluster_avg = X_flat_df.groupby("cluster").mean()

        figs = {}
        for i in range(self.n_clusters):
            diff = (cluster_avg.loc[i] - global_avg) / global_avg
            diff = diff.replace([np.inf, -np.inf], 0).fillna(0) * 100

            top = diff.nlargest(5)
            bottom = diff.nsmallest(5)
            plot_data = pd.concat([top, bottom]).sort_values()

            if (plot_data == 0).all():
                print(f"Skipping Cluster {i} profile.")
                continue

            fig, ax = plt.subplots(figsize=(10, 7))
            plot_data.plot(
                kind="barh",
                ax=ax,
                color=(plot_data > 0).map(
                    {True: "darkcyan", False: "lightcoral"}
                )
            )
            ax.set_title(f"Cluster {i} Data Profile")
            ax.set_xlabel("% Difference from Global Average")
            ax.grid(True, axis="x", linestyle="--", alpha=0.6)

            if save_path:
                fig.savefig(f"{save_path}/5_data_profile_cluster_{i}.png", bbox_inches="tight")
            if show:
                plt.show()

            figs[i] = fig

        return figs

    def plot_pca_loadings(self, save_path=None, show=True):
        figs = {}
        for pc in ["PC1", "PC2"]:
            values = pd.concat([
                self.loadings_[pc].nlargest(10),
                self.loadings_[pc].nsmallest(10)
            ]).sort_values()

            fig, ax = plt.subplots(figsize=(10, 8))
            values.plot(
                kind="barh",
                ax=ax,
                color=(values > 0).map(
                    {True: '#ff0d57', False: '#1e88e5'}
                )
            )
            ax.set_title(f"PCA Loadings for {pc}")
            ax.set_xlabel("Loading Weight")
            ax.grid(True, axis="x", linestyle="--", alpha=0.6)

            if save_path:
                fig.savefig(f"{save_path}/6_pca_loadings_{pc.lower()}.png", bbox_inches="tight")
            if show:
                plt.show()

            figs[pc] = fig

        return figs
