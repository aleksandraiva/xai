# src/agent_timeshap.py
import numpy as np
import pandas as pd
import warnings
import traceback

# --- COMPATIBILITY PATCHES ---
# 1. Altair v5 Patch
import altair as alt
if not hasattr(alt.theme, 'ThemeConfig'):
    alt.theme.ThemeConfig = dict

# 2. SHAP Patch
import shap
try:
    from shap.explainers import _kernel
    if not hasattr(_kernel, 'Kernel'):
        _kernel.Kernel = shap.KernelExplainer
except: pass

# --- DYNAMIC IMPORT ---
HAS_TIMESHAP = False
_func_pruning = None
_func_event = None

try:
    from timeshap.utils import calc_avg_sequence
    # Attempt to locate specific explainer functions across versions
    from timeshap.explainer import local_pruning, local_event
    _func_pruning = local_pruning
    _func_event = local_event
    HAS_TIMESHAP = True
except ImportError:
    # Fallback to submodule search if top-level import fails
    try:
        from timeshap.explainer import pruning, event_level
        _func_pruning = getattr(pruning, 'local_pruning', None) or getattr(pruning, 'pruning_statistics', None)
        _func_event = getattr(event_level, 'local_event', None)
        if _func_pruning and _func_event:
            HAS_TIMESHAP = True
    except: pass

class TimeShapAdapter:
    def __init__(self, model_func, background_data, feature_names=None):
        if not HAS_TIMESHAP:
            raise ImportError("TimeSHAP library could not be loaded.")
            
        self.model_func = model_func
        self.feature_names = feature_names
        
        # Pre-calculate baseline once
        self.baseline = calc_avg_sequence(
            data=background_data,
            numerical_feats=list(range(background_data.shape[2])),
            categorical_feats=[],
            model_features=list(range(background_data.shape[2]))
        )

    def explain_raw(self, instance, tolerance=0.05):
        """Run TimeSHAP analysis with robust fallback strategies."""
        result = {
            "relevant_history_steps": instance.shape[1],
            "pruning_index": 0,
            "top_time_steps": [],
            "top_features": []
        }

        # 1. PRUNING
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Attempt standard call vs dict call
                try:
                    pruning_obj = _func_pruning(self.model_func, instance, self.baseline, tol=tolerance, verbose=False)
                except (TypeError, ValueError):
                    pruning_obj = _func_pruning(self.model_func, instance, self.baseline, pruning_dict={'tol': tolerance}, verbose=False)
            
            # Parse result
            if isinstance(pruning_obj, (int, float, np.integer)):
                idx = int(pruning_obj)
            elif isinstance(pruning_obj, tuple) and len(pruning_obj) > 0:
                idx = int(pruning_obj[0])
            else:
                idx = 0 # Fallback to full history
                
            result["pruning_index"] = idx
            result["relevant_history_steps"] = max(1, instance.shape[1] - idx)

        except Exception as e:
            print(f"TimeSHAP Pruning Warning: {e}")
            
        # 2. EVENT LEVEL IMPORTANCE
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                event_dict = {'rs': 42, 'nsamples': 100}
                
                # Robust call strategy
                try:
                    # Strict positional order: f, data, event_dict, uuid, col, baseline, pruned_idx
                    event_data = _func_event(
                        self.model_func, instance, event_dict, None, None, self.baseline, result["pruning_index"]
                    )
                except TypeError:
                    # Fallback keywords
                    event_data = _func_event(
                        f=self.model_func, data=instance, baseline=self.baseline, 
                        pruning_idx=result["pruning_index"], event_dict=event_dict
                    )

            # 3. DATA PROCESSING
            if hasattr(event_data, 'values'):
                # Convert to numeric, forcing errors to 0
                df = pd.DataFrame(event_data.values) if not isinstance(event_data, pd.DataFrame) else event_data
                numeric_vals = df.apply(pd.to_numeric, errors='coerce').fillna(0).values
                
                # A. Time Importance (Sum across features)
                time_scores = np.sum(np.abs(numeric_vals), axis=1) if numeric_vals.ndim > 1 else np.abs(numeric_vals)
                
                # Map to labels t-0, t-1...
                hist_len = result["relevant_history_steps"]
                time_imp = [(f"t-{hist_len - i - 1}", float(s)) for i, s in enumerate(time_scores)]
                result["top_time_steps"] = sorted(time_imp, key=lambda x: x[1], reverse=True)[:5]
                
                # B. Feature Importance (Sum across time)
                feat_scores = np.sum(np.abs(numeric_vals), axis=0) if numeric_vals.ndim > 1 else np.abs(numeric_vals)
                
                # Map to feature names
                count = min(len(feat_scores), len(self.feature_names))
                feat_imp = [(self.feature_names[i], float(feat_scores[i])) for i in range(count)]
                result["top_features"] = sorted(feat_imp, key=lambda x: x[1], reverse=True)[:10]

        except Exception as e:
            print(f"TimeSHAP Event Warning: {e}")

        return result