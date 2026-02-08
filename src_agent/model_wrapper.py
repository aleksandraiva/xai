import numpy as np
import pandas as pd
import joblib
from typing import List, Optional

# Lazy imports to prevent circular dependencies or immediate loading
from src_agent.lime_explainer import TabularLimeExplainer
from src_agent.shapiqexplainer import ShapIQExplainer
from src_agent.integrated_gradients import compute_ig_importance_local
from src_agent.agent_timeshap import TimeShapAdapter
from src_agent.counterfactual_explainer import TabularDiceExplainer
from src_agent.ts_counterfactual import TimeSeriesKNNExplainer
from src_agent.paxtsexplainer import PaxTSExplainer
from src_agent.fairness_evaluator import evaluate_fairness


class ModelWrapper:
    def __init__(
        self,
        model,
        data,
        background_data=None,
        y_data=None,
        framework="sklearn",
        feature_names: Optional[List[str]] = None,
        mode: str = "regression",
        scaler=None,
        encoder=None,
    ):
        self.model = model
        self.framework = framework.lower()
        self.mode = mode.lower()
        self.scaler = scaler
        self.encoder = encoder

        # --- 1. DATA SETUP ---
        self.data = self._to_numpy(data)
        
        # Use a smaller background sample for explainers to speed up initialization
        bg_raw = self._to_numpy(background_data) if background_data is not None else self.data
        if len(bg_raw) > 100:
             # Randomly sample 100 instances for background if too large
             indices = np.random.choice(len(bg_raw), 100, replace=False)
             self.background_data = bg_raw[indices]
        else:
             self.background_data = bg_raw

        self.y_data = None
        if y_data is not None:
            self.y_data = self._to_numpy(y_data).flatten()

        self.last_fairness_figure = None

        # --- 2. DIMENSIONS ---
        self.is_timeseries = self.data.ndim == 3 or mode == "forecasting"
        self.n_samples = self.data.shape[0]
        self.n_features = (
            self.data.shape[2]
            if self.is_timeseries and mode != "forecasting"
            else self.data.shape[1]
        )

        # --- 3. FEATURE NAMES ---
        if feature_names:
            if len(feature_names) >= self.n_features:
                self.feature_names = feature_names[: self.n_features]
            else:
                self.feature_names = feature_names + [
                    f"F_{i}" for i in range(self.n_features - len(feature_names))
                ]
        else:
            self.feature_names = [f"F_{i}" for i in range(self.n_features)]

        # --- 4. LAZY LOADING PLACEHOLDERS ---
        # We do NOT initialize them here. We wait until they are asked for.
        self._lime = None
        self._shapiq = None
        self._dice = None
        self._timeshap = None
        self._ts_cf = None
        self._paxts = None

    # =========================================================
    #  LAZY LOADERS (The Fix for "Stuck Loading")
    # =========================================================

    @property
    def lime(self):
        if self._lime is None and not self.is_timeseries:
            print("Initializing LIME (Lazy Load)...")
            try:
                self._lime = TabularLimeExplainer(
                    self.model,
                    self.background_data,
                    self.feature_names,
                    self.mode,
                    ["Target"],
                )
            except Exception as e:
                print(f"LIME Init Failed: {e}")
                return None
        return self._lime

    @property
    def shapiq(self):
        if self._shapiq is None and not self.is_timeseries:
            print("Initializing ShapIQ (Lazy Load)...")
            try:
                self._shapiq = ShapIQExplainer(
                    self.model, self.background_data, max_order=2
                )
            except Exception as e:
                print(f"ShapIQ Init Failed: {e}")
                return None
        return self._shapiq

    @property
    def dice(self):
        if self._dice is None and not self.is_timeseries:
            print("Initializing DiCE (Lazy Load)...")
            try:
                self._dice = TabularDiceExplainer(
                    self.model, self.background_data, self.feature_names, self.mode
                )
            except Exception as e:
                print(f"DiCE Init Failed: {e}")
                return None
        return self._dice

    @property
    def timeshap_adapter(self):
        if self._timeshap is None and self.is_timeseries:
            print("Initializing TimeSHAP (Lazy Load)...")
            try:
                self._timeshap = TimeShapAdapter(
                    self._predict_for_timeshap,
                    self.background_data,
                    self.feature_names,
                )
            except Exception as e:
                print(f"TimeSHAP Init Failed: {e}")
                return None
        return self._timeshap

    @property
    def ts_cf(self):
        if self._ts_cf is None and self.is_timeseries:
            print("Initializing TS-KNN (Lazy Load)...")
            try:
                self._ts_cf = TimeSeriesKNNExplainer(
                    self._internal_predict, self.background_data, self.feature_names, self._predict_for_timeshap
                )
            except Exception as e:
                print(f"TS-KNN Init Failed: {e}")
                return None
        return self._ts_cf

    @property
    def paxts(self):
        if self._paxts is None and self.is_timeseries and self.framework == "darts n-beats":
            print("Initializing PaxTS (Lazy Load)...")
            try:
                if self.scaler is None:
                    raise Warning("No Scaler provided for PaxTS!")
                self._paxts = PaxTSExplainer(self.model, self.data, self.scaler)
            except Exception as e:
                print(f"PaxTS Init Failed: {e}")
                return None
        return self._paxts

    # =========================================================
    #  HELPERS
    # =========================================================

    def _to_numpy(self, d):
        if hasattr(d, "to_numpy"):
            return d.to_numpy()
        elif hasattr(d, "values"):
            return d.values
        return np.array(d)

    def _validate_index(self, index: int):
        if not isinstance(index, int):
            return "Error: Index must be an integer."
        if index < 0 or index >= self.n_samples:
            return f"Error: Index {index} is out of bounds. Dataset has {self.n_samples} samples."
        return True

    def _inverse_transform(self, data_sample):
        """Attempts to reverse scaling/encoding for readable explanations."""
        readable = data_sample.copy().astype(object)

        if self.scaler is not None:
            try:
                numeric_data = data_sample.astype(float)
                # Reshape based on dimensions
                if numeric_data.ndim == 1:
                    unscaled = self.scaler.inverse_transform(numeric_data.reshape(1, -1))
                    readable = unscaled.flatten().astype(object)
                elif numeric_data.ndim == 2:
                    readable = self.scaler.inverse_transform(numeric_data).astype(object)
            except:
                pass # Fail silently and use scaled data

        # Simple Encoder inverse (if applicable)
        if self.encoder is not None:
            try:
                 if hasattr(self.encoder, "inverse_transform"):
                     # Check strict feature count match
                     if hasattr(self.encoder, "n_features_in_"):
                         if self.encoder.n_features_in_ == readable.shape[-1]:
                            if readable.ndim == 1:
                                readable = self.encoder.inverse_transform(readable.reshape(1,-1)).flatten()
                            else:
                                readable = self.encoder.inverse_transform(readable)
            except:
                pass

        return readable

    def _internal_predict(self, data_input):
        """Standardized prediction for all frameworks."""
        try:
            # 1. Framework Specifics
            if self.framework == "sklearn":
                return self.model.predict(data_input)
            
            elif self.framework in ["xgboost", "xgb", "lightgbm"]:
                return self.model.predict(data_input)
            
            elif "pytorch" in self.framework:
                import torch
                if hasattr(self.model, "eval"): self.model.eval()
                
                if isinstance(data_input, np.ndarray):
                    tensor_in = torch.tensor(data_input, dtype=torch.float32)
                else:
                    tensor_in = data_input
                
                # Device handling
                try:
                    device = next(self.model.parameters()).device
                    tensor_in = tensor_in.to(device)
                except: pass
                
                with torch.no_grad():
                    res = self.model(tensor_in)
                    if isinstance(res, tuple): res = res[0]
                    return res.cpu().numpy()
            
            elif self.framework in ["tensorflow", "keras"]:
                return self.model.predict(data_input, verbose=0)
            
            else:
                return self.model.predict(data_input)
                
        except Exception as e:
            print(f"Prediction error: {e}")
            raise e

    def _predict_for_timeshap(self, data):
        """Specific wrapper for TimeSHAP (expects strict 2D output or 1D array)"""
        res = self._internal_predict(data)
        if hasattr(res, "ndim") and res.ndim > 1 and res.shape[1] == 1:
            res = res.flatten()
        if self.mode == "classification":
            # TimeSHAP expects labels usually, or probabilities depending on config
            # We return integer labels for consistency with its event logic
            return (res >= 0.5).astype(int)
        return res

    def predict_instance(self, index: int):
        """
        The Agent's main eye. Returns a formatted string describing the prediction.
        """
        check = self._validate_index(index)
        if check is not True: return check
        
        sample = self.data[index : index + 1]
        
        try:
            # --- CASE A: CLASSIFICATION ---
            if self.mode == "classification":
                # Attempt 1: predict_proba (sklearn/xgboost)
                if hasattr(self.model, "predict_proba"):
                    probs = self.model.predict_proba(sample)
                    # Binary: [P(0), P(1)] -> take P(1)
                    if probs.ndim == 2 and probs.shape[1] == 2:
                        prob_val = float(probs[0][1])
                        label = 1 if prob_val >= 0.5 else 0
                        return f"Prediction: Class {label} (Probability of 1: {prob_val:.4f})"
                    # Multiclass
                    else:
                        pred_class = int(np.argmax(probs, axis=1)[0])
                        confidence = float(np.max(probs))
                        return f"Prediction: Class {pred_class} (Confidence: {confidence:.4f})"
                
                # Attempt 2: Raw prediction (Neural Nets)
                raw = self._internal_predict(sample)
                val = float(raw[0]) if np.size(raw) == 1 else raw.flatten()[0]
                
                # Heuristic: Is it a probability (0-1) or Logit (-inf to inf)?
                # If strictly between 0 and 1, treat as probability.
                if 0.0 <= val <= 1.0:
                    label = 1 if val >= 0.5 else 0
                    return f"Prediction: Class {label} (Probability: {val:.4f})"
                else:
                    # Likely a Logit (requires sigmoid) or just a raw score
                    # Apply sigmoid for display purposes
                    sigmoid_prob = 1 / (1 + np.exp(-val))
                    label = 1 if sigmoid_prob >= 0.5 else 0
                    return f"Prediction: Class {label} (Logit: {val:.2f} -> Prob: {sigmoid_prob:.4f})"

            # --- CASE B: REGRESSION / FORECASTING ---
            else:
                res = self._internal_predict(sample)
                val = float(res[0]) if np.size(res) == 1 else res.flatten()[0]
                return f"Prediction Value: {val:.4f}"

        except Exception as e:
            return f"Error computing prediction: {str(e)}"

    # =========================================================
    #  EXPLAINER ACCESSORS (Agent calls these)
    # =========================================================

    def get_ig_explanation_text(self, index: int):
        check = self._validate_index(index)
        if check is not True: return check
        
        if not self.is_timeseries:
            return "Error: IG is for Time Series only."
            
        try:
            sample = self.data[index]
            # Uses the direct function import, no class state needed
            attr, feat_imp, _ = compute_ig_importance_local(
                model=self.model,
                X_sample=sample,
                feature_cols=self.feature_names,
                target=0,
            )
            # Filter top features
            sorted_indices = np.argsort(np.abs(feat_imp))[::-1][:10]
            
            summary = f"### Integrated Gradients (IG) Analysis for Sample {index}\n"
            summary += "**Top Influential Features (Global Impact over Time):**\n"
            for i in sorted_indices:
                name = self.feature_names[i]
                score = feat_imp[i]
                direction = "Increases Pred" if score > 0 else "Decreases Pred"
                summary += f"- **{name}**: {score:.4f} ({direction})\n"
                
            return summary
        except Exception as e:
            return f"Error running IG: {e}"

    def get_timeshap_explanation_text(self, index: int):
        check = self._validate_index(index)
        if check is not True: return check
        
        if self.timeshap_adapter is None:
            return "Error: TimeSHAP failed to initialize or is not applicable."
            
        try:
            instance = self.data[index : index + 1]
            raw_data = self.timeshap_adapter.explain_raw(instance)
            
            summary = f"### TimeSHAP Analysis for Sample {index}\n"
            summary += f"**Temporal Focus:** The model looks primarily at the last **{raw_data['relevant_history_steps']}** time steps.\n\n"
            
            summary += "**Top Critical Time Steps:**\n"
            for step, score in raw_data["top_time_steps"]:
                summary += f"- {step}: Impact {score:.4f}\n"
                
            summary += "\n**Top Critical Features:**\n"
            for feat, score in raw_data["top_features"]:
                summary += f"- {feat}: {score:.4f}\n"
                
            return summary
        except Exception as e:
            return f"Error running TimeSHAP: {str(e)}"

    def get_counterfactual_text(self, index: int, target_range=None):
        check = self._validate_index(index)
        if check is not True: return check

        instance = self.data[index]
        
        # Get baseline for comparison
        # Reuse logic from predict_instance but simpler
        try:
             res = self._internal_predict(self.data[index:index+1])
             val = float(res[0]) if np.size(res)==1 else res.flatten()[0]
        except:
             val = 0.0

        # 1. TIME SERIES (KNN)
        if self.is_timeseries:
                if self.ts_cf is None: return "Error: TS-KNN explainer failed."
                
                if target_range is None:
                    # If current is low (0.1), aim high. If high (0.9), aim low.
                    if val < 0.5:
                        target_range = [0.55, 1.0]
                    else:
                        target_range = [0.0, 0.45]

                # FIX: Unpack 3 values now
                idx, sample_processed, mode = self.ts_cf.get_counterfactual(instance, target_range)

                if self.scaler:
                    readable_inst = self._inverse_transform(instance)
                    readable_samp = self._inverse_transform(sample_processed)
                else:
                    readable_inst = instance
                    readable_samp = sample_processed

                return self.ts_cf.format_explanation(
                    readable_inst, readable_samp, idx, val, int(val >= 0.5)
                )

        # 2. TABULAR (DiCE)
        else:
            if self.dice is None: return "Error: DiCE explainer failed."
            try:
                dice_exp = self.dice.explain_instance(
                    instance, total_CFs=3, desired_range=target_range
                )
                return self.dice.format_explanation_text(dice_exp, val)
            except Exception as e:
                return f"Error running DiCE: {str(e)}"

    def get_paxts_explanation_text(self):
        if self.paxts is None:
            return "Error: PaxTS is not available (requires Darts N-BEATS model)."
        
        try:
            explanation = self.paxts.explain_global()
            summary = f"### PaxTS Global Forecasting Explanation\n"
            summary += f"Analyzed {explanation['n_samples']} samples.\n\n"
            
            summary += "**Top Influential Timesteps:**\n"
            for step, score in explanation['global_temporal_importance'][:5]:
                summary += f"- t-{step}: {score:.4f}\n"
            
            summary += "\n**Top Influential Features:**\n"
            for feat, score in explanation['global_feature_importance'][:5]:
                summary += f"- {feat}: {score:.4f}\n"
            
            summary += f"\n**Interpretation:**\n{explanation['interpretation']}"
            return summary
        except Exception as e:
            return f"Error: {str(e)}"
    
    def run_fairness_analysis(self, sensitive_feature_name, threshold=None):
        if self.y_data is None:
            return "Error: No true labels (y_test) available for fairness calculation."
            
        if sensitive_feature_name not in self.feature_names:
            return f"Error: Feature '{sensitive_feature_name}' not found in dataset."
            
        feat_idx = self.feature_names.index(sensitive_feature_name)

        # Extract sensitive attribute column
        if self.is_timeseries:
            # Take last timestep for sensitive attribute? Or Mode?
            # Usually static attributes are constant over time.
            sensitive_attr = self.data[:, -1, feat_idx]
        else:
            sensitive_attr = self.data[:, feat_idx]

        try:
            raw_preds = self._internal_predict(self.data)
            if hasattr(raw_preds, "ndim") and raw_preds.ndim > 1:
                raw_preds = raw_preds.flatten()
        except Exception as e:
            return f"Error predicting for fairness: {e}"

        if threshold is None:
            threshold = 0.5 if self.mode == "classification" else float(np.median(self.y_data))

        try:
            report, fig = evaluate_fairness(
                self.y_data, raw_preds, sensitive_attr, threshold=threshold
            )
            self.last_fairness_figure = fig
            return f"{report}\n\n(A visualization has been generated below)"
        except Exception as e:
            return f"Fairness Calculation Error: {e}"

    def get_data_shape(self):
        return self.data.shape