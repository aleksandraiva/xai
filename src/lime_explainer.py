"""
LIME Explainer Module for Tabular Data (2D Input)
Supports both Classification and Regression models.

This script provides tools for generating and analyzing LIME explanations 
for standard tabular datasets, including global feature importance analysis,
SP-LIME for selecting representative explanations, and subpopulation analysis.
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Callable, Union
from tqdm import tqdm
from lime import lime_tabular
from scipy.spatial.distance import cosine
from sklearn.metrics import pairwise_distances


# =============================================================================
# Utility Functions (Simplified for Tabular Data)
# =============================================================================

def clean_lime_feature_name(feat_str: str) -> Optional[str]:
    """
    Parse LIME feature strings (e.g., 'Feature <= 0.5') into a clean feature name.
    
    Args:
        feat_str: LIME feature string.
        
    Returns:
        Clean feature name string.
    """
    if not isinstance(feat_str, str):
        return None
    
    # Remove numeric comparisons from both sides
    cleaned = re.sub(r'^\s*[\-+]?\d+(\.\d+)?\s*(?:<|<=|>|>=)\s*', '', feat_str)
    cleaned = re.sub(r'\s*(?:<|<=|>|>=)\s*[\-+]?\d+(\.\d+)?\s*$', '', cleaned)
    
    # Clean up operators and spaces
    cleaned = re.sub(r'[<>]=?|=', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned


def aggregate_lime_weights(df_weights: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Aggregate LIME feature weights across all instances.
    
    Args:
        df_weights: DataFrame where each row is an instance, columns are LIME features.
        
    Returns:
        Tuple of (mean_absolute_importance, mean_signed_importance)
    """
    # Convert to long format: one row per (instance, feature)
    df_long = df_weights.melt(var_name="feature_condition", value_name="weight")
    
    # Parse feature names
    df_long["feature_clean"] = df_long["feature_condition"].apply(clean_lime_feature_name)
    df_long = df_long.dropna(subset=["feature_clean"])
    
    # Aggregate: mean absolute shows overall importance regardless of direction
    agg_mean_abs = (df_long.groupby("feature_clean")["weight"]
                    .apply(lambda x: np.mean(np.abs(x)))
                    .sort_values(ascending=False))
    
    # Aggregate: mean signed shows direction of influence
    agg_mean_signed = (df_long.groupby("feature_clean")["weight"]
                       .mean()
                       .sort_values(key=abs, ascending=False))
    
    return agg_mean_abs, agg_mean_signed


# =============================================================================
# Main LIME Explainer Class
# =============================================================================

class TabularLimeExplainer:
    """
    LIME explainer for Tabular data.
    Handles 'classification'/'regression' modes.
    
    ASSUMPTION: All input X_data is preprocessed (e.g., scaled) prior to initialization.
    """
    
    def __init__(self, model, X_data: np.ndarray, feature_cols: List[str], 
                 mode: str, class_names: Optional[List[str]] = None,
                 decoding_map: Optional[Dict[str, Dict[float, str]]] = None):
        """
        Initialize the LIME explainer.
        
        Args:
            model: Trained model with predict() or predict_proba() method.
            X_data: Input data (ALREADY SCALED/PROCESSED training data).
            feature_cols: List of base feature names.
            mode: 'classification' or 'regression'.
            class_names: List of class labels (required for 'classification').
            decoding_map: Optional dictionary for decoding scaled categorical values 
                          in plot titles. Format: {'FeatureName': {scaled_value: 'Original Label'}}.
        """
        self.model = model
        self.X_data = X_data 
        self.feature_cols = feature_cols
        self.decoding_map = decoding_map if decoding_map is not None else {}
        
        # 1. Validation (No Change)
        self.mode = mode.lower()
        if self.mode not in ['classification', 'regression']:
            raise ValueError("Mode must be 'classification' or 'regression'.")
            
        if X_data.ndim != 2:
            raise ValueError(f"Input X_data must be 2D (Samples, Features) for tabular mode, got shape {X_data.shape}.")
        
        # 2. Setup (No Change)
        self.n_samples, self.n_features = X_data.shape
        self.feature_names = feature_cols
        self.training_data = X_data # X_data is the training/background data
        
        if self.mode == 'classification':
            if class_names is None:
                raise ValueError("class_names must be provided for 'classification' mode.")
            self.class_names = class_names
        else:
            self.class_names = ['Target Value'] 
        
        # 3. Initialize LIME explainer (No Change)
        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data=self.training_data,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode=self.mode,
        )
        
        print(f"LIME Explainer initialized in {self.mode.upper()} mode for tabular data.")
    
    def _decode_subpopulation_title(self, title_key: str) -> str:
        """Helper to decode a plot title key using the stored decoding map."""
        
        # Standard title keys: 'class_0', 'low_target', etc.
        if '=' not in title_key:
            return title_key.replace('_', ' ').title()

        # Feature category key: 'FeatureName=ScaledValue'
        try:
            feat_name, scaled_val_str = title_key.split('=', 1)
            scaled_val = float(scaled_val_str)
            
            # Check if we have a map for this feature
            if feat_name in self.decoding_map:
                # Iterate through the float keys in the inner dict to find a match
                for map_scaled_val, original_label in self.decoding_map[feat_name].items():
                    # Use a small tolerance for float comparison
                    if np.isclose(map_scaled_val, scaled_val, atol=1e-3):
                        return original_label
            
            # If decoding failed, return the original key
            return f"{feat_name}={scaled_val:.2f}"
            
        except Exception:
            return title_key # Fallback
        
    def predict_fn(self, x: np.ndarray) -> np.ndarray:
        """
        Prediction wrapper that adapts to the model mode.
        
        The input 'x' is assumed to be ALREADY SCALED.
        """
        if self.mode == 'classification':
            if hasattr(self.model, "predict_proba"):
                y_proba = self.model.predict_proba(x)
            else:
                y_proba = self.model.predict(x)
                
            # Ensure output is (batch, 2) for LIME for binary classification
            if y_proba.ndim == 1:
                y_proba = y_proba.reshape(-1, 1)

            if y_proba.shape[1] == 1:
                # Convert single probability output to [P(class_0), P(class_1)]
                return np.hstack([1 - y_proba, y_proba])
            
            return y_proba
        
        else: # self.mode == 'regression'
            y_pred = self.model.predict(x)
            
            # Ensure output is 1D or (N, 1) and flatten for LIME regression output
            if y_pred.ndim > 2 or (y_pred.ndim == 2 and y_pred.shape[1] > 1):
                 raise ValueError("Regression model output must be 1D or (N, 1).")
                 
            return y_pred.flatten()
    
    def explain_instance(self, instance_idx: Optional[int] = None, 
                         num_features: int = 10,
                         X_instance: Optional[np.ndarray] = None # <<< For explaining X_test
                        ):
        """
        Generate LIME explanation for a single instance.
        
        Args:
            instance_idx: Index into self.X_data (training/background data).
            num_features: Number of features to include in the explanation.
            X_instance: A single 1D numpy array of ALREADY SCALED data to explain.
        """
        # 1. Determine the data row to explain
        if X_instance is not None:
            # Explain external data (e.g., X_test instance)
            if X_instance.ndim != 1:
                raise ValueError("X_instance must be a single 1D array.")
            data_row = X_instance
        elif instance_idx is not None:
            # Explain internal data (e.g., X_train instance)
            data_row = self.X_data[instance_idx]
        else:
            raise ValueError("Either 'instance_idx' or 'X_instance' must be provided.")
            
        # 2. Generate the LIME explanation
        exp = self.explainer.explain_instance(
            data_row=data_row,
            predict_fn=self.predict_fn,
            num_features=num_features
        )
        return exp
    
    def explain_batch(self, indices: Optional[np.ndarray] = None, 
                      num_features: int = 10, 
                      show_progress: bool = True,
                      X_batch: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Generate LIME explanations for multiple instances. Now supports external data via X_batch.
        """
        all_weights = []
        
        # Scenario A: External Data (e.g., Test Set)
        if X_batch is not None:
            if X_batch.ndim != 2:
                raise ValueError("X_batch must be 2D.")
            
            iterator = tqdm(X_batch, desc="Explaining external batch") if show_progress else X_batch
            
            for row in iterator:
                # Pass the raw row data directly to explain_instance
                exp = self.explain_instance(X_instance=row, num_features=num_features)
                all_weights.append(dict(exp.as_list()))

        # Scenario B: Internal Data (Indices from self.X_data)
        else:
            if indices is None:
                indices = np.arange(self.X_data.shape[0])
            
            iterator = tqdm(indices, desc="Explaining internal indices") if show_progress else indices
            
            for i in iterator:
                # Pass the index
                exp = self.explain_instance(instance_idx=i, num_features=num_features)
                all_weights.append(dict(exp.as_list()))
        
        # Convert to DataFrame, fill missing features with 0
        df_weights = pd.DataFrame(all_weights).fillna(0)
        return df_weights

    def get_feature_importance(self, df_weights: Optional[pd.DataFrame] = None,
                               indices: Optional[np.ndarray] = None,
                               num_features: int = 10,
                               X_batch: Optional[np.ndarray] = None) -> Tuple[pd.Series, pd.Series]:
        """
        Compute global feature importance. Pass X_batch through to explain_batch if explaining test data.
        """
        if df_weights is None:
            # We pass X_batch here so explain_batch knows to use it
            df_weights = self.explain_batch(indices, num_features, show_progress=True, X_batch=X_batch)
        
        return aggregate_lime_weights(df_weights)
    
    def analyze_by_feature_category(self, feature_name: str, n_samples_per_group: int = 30, num_features: int = 10) -> Dict:
        """ 
        Compare explanations across different categories of a single input feature. 
        
        Args:
            feature_name: The name of the feature to group by (e.g., 'Homeownership_Status').
            n_samples_per_group: The maximum number of instances to sample from each category.
            num_features: Number of features for the LIME explanation.
            
        Returns: 
            Dict containing explanations keyed by feature category value.
        """
        
        if feature_name not in self.feature_names:
            raise ValueError(f"Feature '{feature_name}' not found in feature list.")
            
        # 1. Get the indices of the feature in the X_data array
        feat_idx = self.feature_names.index(feature_name)
        
        # 2. Extract the feature column values
        # Since X_data is a NumPy array of SCALED values, this analysis is best 
        # suited for features that are one-hot encoded (binary 0/1) or label-encoded 
        # (small integer values) after preprocessing. We will treat these scaled 
        # values as group identifiers.
        feature_values = self.X_data[:, feat_idx]
        
        unique_categories = np.unique(feature_values)
        results = {}
        
        for category_value in unique_categories:
            # Find indices for all instances belonging to this category
            indices = np.where(feature_values == category_value)[0]
            
            if len(indices) > 0:
                # Sample from the indices
                sample_indices = np.random.choice(
                    indices, min(n_samples_per_group, len(indices)), replace=False
                )
                
                # Generate explanations for this group
                category_name = f"{feature_name}={category_value:.2f}"
                results[category_name] = self.generate_explanations(sample_indices, num_features)
                
        return results

    
    # =========================================================================
    # Visualization Methods
    # =========================================================================
    
    def plot_instance_explanation(self, 
                                  instance_idx: Optional[int] = None,
                                  num_features: int = 10,
                                  X_instance: Optional[np.ndarray] = None,
                                  exp_object: Optional[object] = None,
                                  figsize: Tuple = (10, 6)):
        """
        Visualize LIME explanation for a single instance.
        
        Can take an index (for internal data), a raw data row (for external data), 
        or a pre-computed LIME Explanation object.
        """
        
        # 1. Get the Explanation object (only compute if not provided)
        if exp_object is not None:
            exp = exp_object
            # Set a placeholder index/label since it's an external plot
            plot_label = f"External Instance (Prediction: {exp.local_pred[0]:.3f})"
            if instance_idx is not None:
                plot_label = f"Instance {instance_idx}"
        else:
            # Generate the explanation using the flexible method
            exp = self.explain_instance(instance_idx=instance_idx, 
                                        num_features=num_features,
                                        X_instance=X_instance)
            plot_label = f"Instance {instance_idx}" if instance_idx is not None else "External Instance"
            
        # Get feature weights
        weights = exp.as_list()
        features = [w[0] for w in weights]
        values = [w[1] for w in weights]
        
        # 2. Determine plot title and color context
        if self.mode == 'classification':
            pred_proba = exp.predict_proba[1]
            pred_class = self.class_names[1] if pred_proba > 0.5 else self.class_names[0]
            title = (f'LIME Explanation - {plot_label} ({self.class_names[1]} Focus)\n'
                     f'Prediction: {pred_class} (Probability: {pred_proba:.3f})')
            colors = ['#ff0d57' if v > 0 else '#1e88e5' for v in values]
        else: # Regression
            prediction = exp.local_pred[0]
            title = (f'LIME Explanation - {plot_label}\n'
                     f'Prediction: {prediction:.3f}')
            colors = ['#ff0d57' if v > 0 else '#1e88e5' for v in values]
        
        # 3. Create plot (plotting logic remains the same)
        fig, ax = plt.subplots(figsize=figsize)
        y_pos = np.arange(len(features))
        
        ax.barh(y_pos, values, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([clean_lime_feature_name(f) for f in features], fontsize=9)
        ax.set_xlabel('Feature Contribution', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_global_importance(self, df_weights: Optional[pd.DataFrame] = None,
                              indices: Optional[np.ndarray] = None,
                              num_features: int = 10,
                              top_n: int = 15,
                              figsize: Tuple = (12, 6)):
        """
        Visualize global feature importance across multiple instances.
        """
        mean_abs, mean_signed = self.get_feature_importance(df_weights, indices, num_features)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Mean Absolute Importance (Overall Impact Magnitude)
        top_abs = mean_abs.head(top_n)
        ax1.barh(range(len(top_abs)), top_abs.values, color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(top_abs)))
        ax1.set_yticklabels(top_abs.index, fontsize=9)
        ax1.set_xlabel('Mean Absolute Importance', fontsize=11)
        ax1.set_title('Overall Feature Impact\n(Magnitude)', fontsize=12, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        ax1.invert_yaxis()
        
        # Plot 2: Mean Signed Importance (Directional Impact)
        top_signed = mean_signed.head(top_n)
        
        if self.mode == 'classification':
            # Red=Positive impact on Target Class (class_names[1]), Blue=Negative
            target_class_name = self.class_names[1]
            title2 = f'Directional Feature Impact\n(Red=↑{target_class_name}, Blue=↓{target_class_name})'
        else:
            # Red=Positive impact on Predicted Value, Blue=Negative
            title2 = 'Directional Feature Impact\n(Red=↑Predicted Value, Blue=↓Predicted Value)'
            
        colors = ['#ff0d57' if v > 0 else '#1e88e5' for v in top_signed.values]
        ax2.barh(range(len(top_signed)), top_signed.values, color=colors, alpha=0.7)
        ax2.set_yticks(range(len(top_signed)))
        ax2.set_yticklabels(top_signed.index, fontsize=9)
        ax2.set_xlabel('Mean Signed Importance', fontsize=11)
        ax2.set_title(title2, fontsize=12, fontweight='bold')
        ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax2.grid(axis='x', alpha=0.3)
        ax2.invert_yaxis()
        
        plt.tight_layout()
        return fig
    
    def plot_feature_importance_heatmap(self, df_weights: Optional[pd.DataFrame] = None,
                                       indices: Optional[np.ndarray] = None,
                                       num_features: int = 10,
                                       top_n: int = 20,
                                       max_instances: int = 50,
                                       figsize: Tuple = (12, 10)):
        """
        Create a heatmap showing feature importance across instances.
        """
        if df_weights is None:
            if indices is None:
                indices = np.arange(min(max_instances, self.X_data.shape[0]))
            df_weights = self.explain_batch(indices, num_features, show_progress=True)
        
        # Limit instances for visualization
        if len(df_weights) > max_instances:
            df_weights = df_weights.sample(n=max_instances, random_state=42)
        
        # Get top features globally
        mean_abs, _ = aggregate_lime_weights(df_weights)
        top_features = mean_abs.head(top_n).index
        
        # Filter columns to only include those belonging to top features
        cols_to_keep = [col for col in df_weights.columns if clean_lime_feature_name(col) in top_features]
        df_plot = df_weights[cols_to_keep]
        
        # Rename columns to clean feature names (necessary if LIME adds conditions)
        clean_col_map = {col: clean_lime_feature_name(col) for col in df_plot.columns}
        df_plot = df_plot.rename(columns=clean_col_map)
        
        # Group by the clean name (handles multiple conditions for the same feature)
        agg_data = df_plot.groupby(level=0, axis=1).mean()
        
        # Reorder to match top_features order
        agg_data = agg_data[top_features.intersection(agg_data.columns)]
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(agg_data.T, cmap='RdYlGn', center=0, 
                   cbar_kws={'label': 'Feature Contribution'},
                   linewidths=0.5, linecolor='gray', ax=ax)
        
        ax.set_xlabel('Instance Index', fontsize=11)
        ax.set_ylabel('Feature', fontsize=11)
        ax.set_title(f'Feature Importance Heatmap Across Instances\n(n={len(df_weights)})',
                    fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_feature_consistency(self, df_weights: Optional[pd.DataFrame] = None,
                                indices: Optional[np.ndarray] = None,
                                num_features: int = 10,
                                top_n: int = 15,
                                figsize: Tuple = (12, 6)):
        """
        Visualize consistency of feature importance across instances.
        
        Shows: Mean importance (bar height) and Standard deviation (error bars) 
        which indicates consistency across the dataset.
        """
        if df_weights is None:
            df_weights = self.explain_batch(indices, num_features, show_progress=True)
        
        # Aggregate by base feature
        mean_abs, _ = aggregate_lime_weights(df_weights)
        top_features = mean_abs.head(top_n).index
        
        # Calculate mean and std for each feature
        feature_stats = []
        for feat in top_features:
            # Find all columns containing this feature
            feat_cols = [col for col in df_weights.columns if clean_lime_feature_name(col) == feat]
            
            if feat_cols:
                # Calculate mean and std across all relevant feature conditions and instances
                values = df_weights[feat_cols].values.flatten()
                values = values[~np.isnan(values)]
                
                if len(values) > 0:
                    feature_stats.append({
                        'feature': feat,
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'mean_abs': np.mean(np.abs(values))
                    })
        
        df_stats = pd.DataFrame(feature_stats).sort_values('mean_abs', ascending=False)
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(df_stats))
        colors = ['#ff0d57' if v > 0 else '#1e88e5' for v in df_stats['mean']]
        
        ax.barh(x, df_stats['mean'], xerr=df_stats['std'], 
               color=colors, alpha=0.7, capsize=5, ecolor='black')
        ax.set_yticks(x)
        ax.set_yticklabels(df_stats['feature'], fontsize=9)
        ax.set_xlabel('Mean Feature Importance (with Std Dev)', fontsize=11)
        ax.set_title('Feature Importance Consistency Across Instances\n'
                    '(Error bars show variability)',
                    fontsize=12, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        return fig


# =============================================================================
# SP-LIME: Submodular Pick for Efficient Global Explanations
# =============================================================================

class SPLimeExplainer(TabularLimeExplainer):
    """
    SP-LIME: Submodular Pick LIME for efficient global explanations.
    Inherits all tabular and mode-agnostic logic from TabularLimeExplainer.
    """
    
    def __init__(self, model, X_data: np.ndarray, feature_cols: List[str], 
                 mode: str, class_names: Optional[List[str]] = None):
        """Initialize SP-LIME explainer."""
        super().__init__(model, X_data, feature_cols, mode, class_names)
    
    def _create_explanation_matrix(
        self,
        indices: np.ndarray,
        num_features: int = 10,
        X_source: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List, List[str]]:
        """
        Create explanation matrix W where W[i,j] = importance of feature j for instance i.

        Args:
            indices: indices into X_source (or self.X_data if X_source is None)
            num_features: number of LIME features per instance
            X_source: optional external data (e.g. X_test), already scaled
        """
        # Default to training/background data
        if X_source is None:
            X_source = self.X_data

        if X_source.ndim != 2:
            raise ValueError(f"X_source must be 2D, got shape {X_source.shape}")

        # 1. Generate explanations
        explanations = [
            self.explain_instance(X_instance=X_source[i], num_features=num_features)
            for i in indices
        ]

        # 2. Collect all unique LIME feature strings
        all_lime_features = set()
        for exp in explanations:
            all_lime_features.update([f[0] for f in exp.as_list()])
        all_lime_features_list = sorted(list(all_lime_features))

        # 3. Build W matrix
        n_samples = len(indices)
        n_total_features = len(all_lime_features_list)
        W = np.zeros((n_samples, n_total_features))

        feature_map = {feat: j for j, feat in enumerate(all_lime_features_list)}

        for i, exp in enumerate(explanations):
            for feature, weight in exp.as_list():
                j = feature_map.get(feature)
                if j is not None:
                    W[i, j] = weight

        return W, explanations, all_lime_features_list


    def _greedy_pick(self, W: np.ndarray, num_picks: int) -> List[int]:
        """Greedy algorithm for submodular optimization."""
        n_samples, n_features = W.shape
        selected = []
        coverage = np.zeros(n_features) # Total importance covered per feature
        
        for _ in tqdm(range(num_picks), desc="SP-LIME: Selecting instances"):
            best_gain = -np.inf
            best_idx = -1
            for i in range(n_samples):
                if i in selected:
                    continue
                # Compute marginal gain of adding instance i
                new_coverage = np.maximum(coverage, np.abs(W[i]))
                gain = np.sum(new_coverage - coverage)
                
                if gain > best_gain:
                    best_gain = gain
                    best_idx = i
            
            if best_idx != -1:
                selected.append(best_idx)
                coverage = np.maximum(coverage, np.abs(W[best_idx]))
                
        return selected
    
    def _submodular_pick(self, W: np.ndarray, num_picks: int, method: str) -> List[int]:
        """Wrapper for submodular optimization methods."""
        n_samples, n_features = W.shape
        num_picks = min(num_picks, n_samples)
        
        if method == 'greedy':
            return self._greedy_pick(W, num_picks)
        else:
             raise ValueError(f"Unknown method: {method}. Only 'greedy' is supported.")


    def sp_lime(
        self,
        sample_size: Optional[int] = None,
        num_picks: int = 10,
        num_features: int = 10,
        method: str = "greedy",
        random_state: Optional[int] = None,
        X_source: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Run SP-LIME.

        If X_source is provided, representative explanations are selected
        from X_source (e.g. X_test). Otherwise defaults to self.X_data.
        """

        if random_state is not None:
            np.random.seed(random_state)

        # Decide which data to select over
        if X_source is None:
            X_source = self.X_data

        if X_source.ndim != 2:
            raise ValueError(f"X_source must be 2D, got shape {X_source.shape}")

        if X_source.shape[1] != self.n_features:
            raise ValueError(
                f"X_source has {X_source.shape[1]} features, "
                f"expected {self.n_features}"
            )

        n_total = X_source.shape[0]

        # Sample rows
        if sample_size is None or sample_size >= n_total:
            indices = np.arange(n_total)
        else:
            indices = np.random.choice(n_total, size=sample_size, replace=False)

        # Build explanation matrix over chosen source
        W, all_explanations, feature_names = self._create_explanation_matrix(
            indices=indices,
            num_features=num_features,
            X_source=X_source
        )

        # Submodular pick
        selected_positions = self._submodular_pick(W, num_picks, method)
        selected_indices = indices[selected_positions]

        # Aggregate importance
        W_selected = W[selected_positions]
        importance_df = pd.DataFrame({
            "feature": [clean_lime_feature_name(f) for f in feature_names],
            "mean_abs_importance": np.mean(np.abs(W_selected), axis=0),
            "mean_importance": np.mean(W_selected, axis=0),
        })
        importance_df = (
            importance_df
            .groupby("feature")
            .mean()
            .sort_values("mean_abs_importance", ascending=False)
        )

        return {
            "selected_indices": selected_indices,      # indices into X_source
            "explanations": [all_explanations[i] for i in selected_positions],
            "global_importance": importance_df,
            "num_picks": min(num_picks, len(indices)),
            "all_indices": indices,
            "method": method,
            "source": "external" if X_source is not self.X_data else "training"
        }


    def plot_sp_lime_summary(self, sp_results: Dict, top_n: int = 15, figsize: Tuple = (16, 10)):
        """Visualize the results of the SP-LIME run."""
        
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2)
        
        # 1. Global Importance
        ax1 = fig.add_subplot(gs[0, :])
        df_global = sp_results['global_importance'].head(top_n)
        
        if self.mode == 'classification':
            target_class_name = self.class_names[1]
            title1 = f'SP-LIME Global Feature Importance (Top {top_n} features) - Supports {target_class_name}'
        else:
            title1 = f'SP-LIME Global Feature Importance (Top {top_n} features)'
            
        colors = ['#ff0d57' if v > 0 else '#1e88e5' for v in df_global['mean_importance']]
        ax1.barh(df_global.index, df_global['mean_importance'], color=colors, alpha=0.7)
        ax1.set_xlabel('Mean Feature Contribution (from Selected Instances)', fontsize=11)
        ax1.set_title(title1, fontsize=13, fontweight='bold')
        ax1.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # 2. Information Box
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.axis('off')
        info_text = f"""
 SP-LIME Summary:
 ━━━━━━━━━━━━━━━━━━━━━━
 Total instances sampled: {len(sp_results['all_indices'])}
 Selected instances: {sp_results['num_picks']}
 Efficiency ratio: {len(sp_results['all_indices'])/sp_results['num_picks']:.1f}x
 Method: {sp_results['method']}
 Selected Instance IDs: {', '.join(map(str, sp_results['selected_indices'][:10]))} {'...' if len(sp_results['selected_indices']) > 10 else ''}
 """
        ax3.text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center', 
                 family='monospace', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
        
        plt.tight_layout()
        return fig


# =============================================================================
# Subpopulation Analysis
# =============================================================================

class LimeSubpopulationAnalyzer(TabularLimeExplainer):
    """
    Analyzer for comparing LIME explanations across different subpopulations.
    """

    def __init__(self, model, X_data: np.ndarray, feature_cols: List[str],
                 mode: str, class_names: Optional[List[str]] = None,
                 decoding_map: Optional[Dict[str, Dict[float, str]]] = None):
        """Initialize the analyzer."""
        super().__init__(model, X_data, feature_cols, mode, class_names, decoding_map)

    def generate_explanations(
        self,
        indices: np.ndarray,
        num_features: int,
        X_source: Optional[np.ndarray] = None
    ) -> List[Dict]:
        """
        Generate explanations for a subset of instances and package results.

        Args:
            indices: indices into X_source (or self.X_data if X_source is None)
            num_features: number of features for LIME explanation
            X_source: optional external data (e.g., X_test_scaled). Must be 2D and
                      have same feature count/order as self.X_data.

        Returns:
            List[Dict] with instance_idx, weights, prediction_proba/value
        """
        if X_source is None:
            X_source = self.X_data

        if X_source.ndim != 2:
            raise ValueError(f"X_source must be 2D, got shape {X_source.shape}.")
        if X_source.shape[1] != self.n_features:
            raise ValueError(
                f"X_source has {X_source.shape[1]} features but explainer expects {self.n_features}. "
                "Ensure identical preprocessing and feature order."
            )

        all_exp_data = []
        for i in indices:
            exp = self.explain_instance(X_instance=X_source[i], num_features=num_features)

            exp_dict = {
                "instance_idx": int(i),  # index into X_source
                "weights": dict(exp.as_list()),
                "prediction_proba": (exp.predict_proba[1] if self.mode == "classification" else exp.local_pred[0]),
            }
            all_exp_data.append(exp_dict)

        return all_exp_data

    def aggregate_feature_importance(self, explanations: List[Dict]) -> pd.DataFrame:
        all_features = {}
        for exp in explanations:
            for feature, weight in exp["weights"].items():
                clean_feature = clean_lime_feature_name(feature)
                if clean_feature not in all_features:
                    all_features[clean_feature] = []
                all_features[clean_feature].append(weight)

        stats = []
        for feature, weights in all_features.items():
            stats.append({
                "feature": feature,
                "mean_importance": np.mean(weights),
                "frequency": len(weights) / len(explanations),
            })

        return pd.DataFrame(stats).sort_values("mean_importance", key=abs, ascending=False)

    # --- Classification Specific Analysis ---
    def analyze_by_true_class(
        self,
        y_true: np.ndarray,
        n_samples_per_class: int = 30,
        num_features: int = 10,
        X_source: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compare explanations across true classes (Classification only).

        Args:
            y_true: labels aligned with X_source (or self.X_data if X_source is None)
            X_source: optional external data to analyze (e.g., X_test_scaled)
        """
        if self.mode != "classification":
            raise ValueError("This analysis is only valid for 'classification' mode.")

        if X_source is None:
            X_source = self.X_data

        if len(y_true) != X_source.shape[0]:
            raise ValueError(
                f"y_true length ({len(y_true)}) must match X_source rows ({X_source.shape[0]})."
            )

        class_0_indices = np.where(y_true == 0)[0]
        class_1_indices = np.where(y_true == 1)[0]

        sample_0 = np.random.choice(
            class_0_indices, min(n_samples_per_class, len(class_0_indices)), replace=False
        ) if len(class_0_indices) else np.array([], dtype=int)

        sample_1 = np.random.choice(
            class_1_indices, min(n_samples_per_class, len(class_1_indices)), replace=False
        ) if len(class_1_indices) else np.array([], dtype=int)

        exp_0 = self.generate_explanations(sample_0, num_features, X_source=X_source) if len(sample_0) else []
        exp_1 = self.generate_explanations(sample_1, num_features, X_source=X_source) if len(sample_1) else []

        return {
            "class_0": exp_0,
            "class_1": exp_1,
            "class_names": self.class_names,
        }

    # --- Regression Specific Analysis (Example) ---
    def analyze_by_target_quartile(
        self,
        y_true: np.ndarray,
        n_samples_per_group: int = 30,
        num_features: int = 10,
        X_source: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compare explanations across quartiles of the true target value (Regression only).

        Args:
            y_true: targets aligned with X_source (or self.X_data if X_source is None)
            X_source: optional external data to analyze (e.g., X_test_scaled)
        """
        if self.mode != "regression":
            raise ValueError("This analysis is only valid for 'regression' mode.")

        if X_source is None:
            X_source = self.X_data

        if len(y_true) != X_source.shape[0]:
            raise ValueError(
                f"y_true length ({len(y_true)}) must match X_source rows ({X_source.shape[0]})."
            )

        q1, q3 = np.percentile(y_true, [25, 75])

        groups = {
            "low_target": np.where(y_true <= q1)[0],
            "high_target": np.where(y_true >= q3)[0],
        }

        results = {}
        for group_name, idxs in groups.items():
            if len(idxs) == 0:
                results[group_name] = []
                continue

            sample_indices = np.random.choice(
                idxs, min(n_samples_per_group, len(idxs)), replace=False
            )
            results[group_name] = self.generate_explanations(
                sample_indices, num_features, X_source=X_source
            )

        return results

    def plot_subpopulation_comparison(self, analysis_results: Dict, top_n: int = 15, figsize: Tuple = (14, 8)):
        """
        Visualize feature importance comparison across subpopulations.
        The title is decoded if a decoding map was provided during initialization.
        """
        
        keys = [k for k in analysis_results.keys() if k != "class_names"]
        n_subpops = len(keys)

        fig, axes = plt.subplots(1, n_subpops, figsize=figsize, sharey=True)
        if n_subpops == 1:
            axes = [axes]

        for idx, key in enumerate(keys):
            explanations = analysis_results[key]
            agg_df = self.aggregate_feature_importance(explanations)
            top = agg_df.head(top_n)

            ax = axes[idx]
            colors = ["#ff0d57" if x > 0 else "#1e88e5" for x in top["mean_importance"]]
            ax.barh(range(len(top)), top["mean_importance"], color=colors, alpha=0.7)
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels(top["feature"], fontsize=9)
            ax.set_xlabel("Mean Feature Importance", fontsize=11)

            if self.mode == "classification" and "class_names" in analysis_results:
                title_suffix = f"({analysis_results['class_names'][idx] if 'class_' in key else key})"
            else:
                # Use the new helper method to decode the category value if possible
                decoded_category = self._decode_subpopulation_title(key)
                title_suffix = f"({decoded_category})"

            ax.set_title(f"Subpopulation: {title_suffix}", fontsize=12, fontweight="bold")
            ax.axvline(x=0, color="black", linestyle="-", linewidth=1)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()
        return fig
