import numpy as np
from sklearn.metrics import pairwise_distances

class TimeSeriesKNNExplainer:
    def __init__(self, predict_func, background_data, feature_names, predict_func_bin=None):
        self.predict_func = predict_func
        self.predict_func_bin = predict_func_bin
        self.data = background_data
        self.feature_names = feature_names
        
        # Capture dimensions
        self.n_samples = background_data.shape[0]
        self.n_steps = background_data.shape[1] if background_data.ndim > 2 else 1
        self.n_features = background_data.shape[2] if background_data.ndim > 2 else background_data.shape[1]
        
        self.data_flat = background_data.reshape(self.n_samples, -1)
        
        # Pre-compute predictions for historical lookup
        print("Initializing TS-KNN: Pre-computing predictions for background data...")
        try:
            self.predictions = self._batch_predict(self.data)
        except Exception as e:
            print(f"TS-CF Init Error: {e}")
            self.predictions = np.zeros(self.n_samples)

    def _batch_predict(self, data):
        """Helper to safely predict on a batch."""
        preds = self.predict_func(data)
        if hasattr(preds, 'numpy'): 
            preds = preds.numpy()
        elif hasattr(preds, 'values'):
            preds = preds.values
            
        preds = np.array(preds).flatten()
        return preds

    def get_counterfactual(self, query_instance, target_range):
        """
        Finds a historical sample that satisfies the target_range.
        If none found, finds the closest one to the target range boundaries.
        """
        min_v, max_v = target_range
        
        # 1. STRICT SEARCH: Find candidates in precise prediction range
        candidate_indices = np.where(
            (self.predictions >= min_v) & (self.predictions <= max_v)
        )[0]
        
        # Filter bounds
        valid_mask = candidate_indices < self.n_samples
        candidate_indices = candidate_indices[valid_mask]
        
        search_mode = "strict"

        # 2. RELAXED SEARCH (Fallback): If strict fails, find 'best available'
        if len(candidate_indices) == 0:
            print(f"TS-KNN: No samples found in range [{min_v:.2f}, {max_v:.2f}]. Switching to best-effort search.")
            search_mode = "relaxed"
            
            # If we want to INCREASE probability (target > current), find samples with highest preds
            # If we want to DECREASE (target < current), find samples with lowest preds
            # We assume target_range implies a direction relative to 0.5 usually.
            
            # Simple heuristic: Find samples closest to the center of target_range
            target_center = (min_v + max_v) / 2
            
            # Calculate distance of all predictions to this target center
            pred_dists = np.abs(self.predictions - target_center)
            
            # Take top 5 closest candidates
            candidate_indices = np.argsort(pred_dists)[:5]
            
        # 3. Find closest match in FEATURE SPACE among the candidates
        query_flat = query_instance.reshape(1, -1)
        candidate_data = self.data_flat[candidate_indices]
        
        dists = pairwise_distances(query_flat, candidate_data)
        best_local_idx = np.argmin(dists)
        
        best_global_idx = candidate_indices[best_local_idx]
        best_sample = self.data[best_global_idx]
        
        return best_global_idx, best_sample, search_mode

    def format_explanation(self, query_instance, cf_sample, cf_idx, original_pred, original_pred_bin):
        if cf_sample is None:
            return "No suitable historical examples found."
            
        # We need to re-fetch the prediction for the chosen counterfactual to be sure
        cf_pred = float(self.predictions[cf_idx])
        
        # Determine label for the counterfactual
        if self.predict_func_bin is not None:
            try:
                cf_pred_raw = self.predict_func_bin(self.data[cf_idx : cf_idx + 1])
                cf_pred_bin = int(np.array(cf_pred_raw).flatten()[0])
            except:
                cf_pred_bin = int(cf_pred >= 0.5)
        else:
            cf_pred_bin = int(cf_pred >= 0.5)
        
        # Determine if we actually flipped the class
        class_flipped = (cf_pred_bin != original_pred_bin)
        
        # --- BUILD TEXT SUMMARY ---
        summary = f"### Counterfactual Analysis (Nearest Neighbor)\n"
        summary += f"Current Prediction: **{original_pred:.4f}** (Class {original_pred_bin})\n"
        
        if class_flipped:
            summary += f"Target Reference Found: **Sample {cf_idx}** with Prediction **{cf_pred:.4f}** (Class {cf_pred_bin}).\n\n"
        else:
            summary += f"⚠️ **Note:** I could not find a historical sample that fully flips the class. \n"
            summary += f"However, **Sample {cf_idx}** is the closest reference I found (Prediction: **{cf_pred:.4f}**).\n\n"
        
        # Comparison logic (Averaging over time steps for simplicity)
        query_means = np.mean(query_instance, axis=0) if query_instance.ndim > 1 else query_instance
        cf_means = np.mean(cf_sample, axis=0) if cf_sample.ndim > 1 else cf_sample
        
        diffs = []
        for i, feat in enumerate(self.feature_names):
            if i >= len(query_means): break
            q_val = float(query_means[i])
            cf_val = float(cf_means[i])
            delta = cf_val - q_val
            
            # Filter for meaningful changes (absolute diff > 0.001)
            if abs(delta) > 0.001: 
                direction = "Increase" if delta > 0 else "Decrease"
                diffs.append((feat, q_val, cf_val, direction, abs(delta)))
        
        # Sort by magnitude of change (largest changes first)
        diffs.sort(key=lambda x: x[4], reverse=True)
        
        summary += "**Suggested Feature Changes (based on reference sample):**\n"
        
        if not diffs:
            summary += "- No significant feature changes found (difference might be in temporal timing only).\n"
        else:
            summary += "| Feature | Action | Change Amount | Value Shift |\n"
            summary += "| :--- | :--- | :--- | :--- |\n"
            
            for feat, q_val, cf_val, direction, magnitude in diffs[:6]: # Top 6 features
                summary += f"| **{feat}** | {direction} | **{magnitude:.4f}** | {q_val:.2f} → {cf_val:.2f} |\n"
                
        return summary