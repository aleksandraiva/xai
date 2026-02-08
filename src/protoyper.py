import numpy as np
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.metrics import dtw
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min


class Prototyper:
    """
    Standalone prototype generator for padded time-series data.
    Does NOT depend on explainers or labels.
    """

    def __init__(self, X_padded, padding_value=-100.0, random_state=42):
        self.X_padded = X_padded
        self.padding_value = padding_value
        self.random_state = random_state

        self.clean_idx = None
        self.messy_idx = None
        self.threshold = None

    # ------------------------------------------------------------------ #
    # Clean vs Messy split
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
    # DTW prototypes (no plots here, just indices)
    # ------------------------------------------------------------------ #
    def get_dtw_dashboard_prototypes(self, clean_k=3, messy_k=2):
        """
        Select diverse time-series prototypes using TimeSeriesKMeans with DTW.

        Returns a list of dicts with:
        {
            "Index": global_index,
            "Group": "Clean Data" / "Messy Data",
            "Description": description_string
        }
        """
        if self.clean_idx is None or self.messy_idx is None:
            raise RuntimeError("Call split_clean_messy() first.")

        prototypes = []

        def _cluster_subset(indices, k, label):
            if len(indices) == 0:
                return []

            data = self.X_padded[indices]

            model = TimeSeriesKMeans(
                n_clusters=k,
                metric="dtw",
                max_iter=5,
                random_state=self.random_state
            )

            labels = model.fit_predict(data)

            subset_protos = []
            for i in range(k):
                idxs = np.where(labels == i)[0]
                if len(idxs) == 0:
                    continue

                centroid = model.cluster_centers_[i]
                dists = [dtw(data[j], centroid) for j in idxs]
                best = idxs[np.argmin(dists)]

                subset_protos.append({
                    "index": int(indices[best]),
                    "group": label,
                    "desc": f"{label} – Pattern {i+1} (Shape-based)"
                })

            return subset_protos

        prototypes.extend(_cluster_subset(self.clean_idx, clean_k, "Clean Data"))
        prototypes.extend(_cluster_subset(self.messy_idx, messy_k, "Messy Data"))

        # Fallback to ensure at most 5
        if len(prototypes) < 5:
            import random
            remaining = 5 - len(prototypes)
            all_indices = np.concatenate([self.clean_idx, self.messy_idx])
            for _ in range(remaining):
                prototypes.append({
                    "Index": int(random.choice(all_indices)),
                    "Group": "Fallback",
                    "Description": "Random Fill Prototype"
                })

        return prototypes[:5]

    # ------------------------------------------------------------------ #
    # Tabular K-medoids (via K-means centers) prototypes
    # ------------------------------------------------------------------ #
    def get_kmeanoids_prototypes(self, n_clusters=5):
        """
        Select representative tabular samples by clustering and picking
        the closest real point (medoid) to each cluster centroid.

        Returns a dict with arrays:
            {
                "labels": cluster ids (ordered by proximity),
                "indices": row indices of chosen medoids,
                "distances": distance from centroid to medoid
            }
        """
        X = np.asarray(self.X_padded)
        if X is None or len(X) == 0:
            raise ValueError("No data provided for clustering.")

        n_clusters = max(1, min(int(n_clusters), X.shape[0]))
        model = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        _ = model.fit_predict(X)

        closest_indices, distances = pairwise_distances_argmin_min(
            model.cluster_centers_, X
        )

        order = np.argsort(distances)
        return {
            "labels": np.arange(len(closest_indices))[order],
            "indices": closest_indices[order].astype(int),
            "distances": distances[order],
        }
