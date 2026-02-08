# src/xai_tools.py
import numpy as np
from langchain_core.tools import tool
from src_agent.state import get_active_wrapper
from typing import Optional

@tool
def get_lime_explanation(index: int) -> str:
    """
    Generates a LIME explanation with intuitive, readable values.
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    if wrapper.is_timeseries:
        return "Error: LIME is not suitable for Time Series (3D) data."

    # Lazy Load Trigger
    explainer = wrapper.lime 
    if explainer is None:
        return "Error: LIME explainer failed to initialize."
    
    try:
        # Inverse transform for readable values
        raw_sample_data = wrapper.data[index]
        readable_sample = wrapper._inverse_transform(raw_sample_data)
        
        # Create Map
        feat_val_map = {}
        for i, name in enumerate(wrapper.feature_names):
            if i < len(readable_sample):
                val = readable_sample[i]
                if isinstance(val, (float, np.floating)):
                     feat_val_map[name] = f"{val:.2f}"
                else:
                     feat_val_map[name] = str(val)

        # Generate Explanation
        exp = explainer.explain_instance(instance_idx=index, num_features=5)
        explanation_list = exp.as_list()
        
        summary = f"### LIME Explanation for Sample {index}\n"
        summary += "Top contributing factors:\n\n"
        
        sorted_feat_names = sorted(wrapper.feature_names, key=len, reverse=True)

        for feature_rule, weight in explanation_list:
            found_name = None
            for name in sorted_feat_names:
                if name in feature_rule:
                    found_name = name
                    break
            
            impact_icon = "📈 Increases" if weight > 0 else "📉 Decreases"
            
            if found_name and found_name in feat_val_map:
                actual_val = feat_val_map[found_name]
                summary += f"- **{found_name} = {actual_val}**\n"
                summary += f"  - Impact: {impact_icon} prediction (Weight: {weight:.4f})\n"
            else:
                summary += f"- **{feature_rule}**\n"
                summary += f"  - Impact: {impact_icon} (Weight: {weight:.4f})\n"
                
        return summary

    except Exception as e:
        return f"Error generating LIME explanation: {str(e)}"

@tool
def get_shapiq_explanation(index: int) -> str:
    """
    Generates a SHAPiq explanation. ONLY for Tabular (2D) data.
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."

    if wrapper.is_timeseries:
        return "Error: SHAPiq is not suitable for Time Series data."

    explainer = wrapper.shapiq
    if explainer is None:
        return "Error: SHAPiq explainer failed to initialize."
    
    try:
        sample = wrapper.data[index]
        if hasattr(explainer, 'explain_instance'):
             interaction_values = explainer.explain_instance(sample)
             return f"SHAPiq Interaction Values computed:\n{str(interaction_values)}"
        return "Error: SHAPiq wrapper method not found."
    except Exception as e:
        return f"Error generating SHAPiq explanation: {str(e)}"

@tool
def get_ig_explanation(index: int) -> str:
    """
    Generates an Integrated Gradients (IG) explanation.
    ONLY for Time Series (3D) Neural Networks.
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    return wrapper.get_ig_explanation_text(index)

@tool
def get_timeshap_explanation(index: int) -> str:
    """
    Generates a TimeSHAP explanation for temporal importance.
    ONLY for Time Series data.
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    return wrapper.get_timeshap_explanation_text(index)

@tool
def get_counterfactual_explanation(
    index: int, 
    target_range_min: Optional[float] = None, 
    target_range_max: Optional[float] = None
) -> str:
    """
    Get a counterfactual explanation (DiCE for Tabular, KNN for Time Series).
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    target_range = None
    if target_range_min is not None and target_range_max is not None:
        target_range = [target_range_min, target_range_max]
    
    return wrapper.get_counterfactual_text(index, target_range=target_range)

@tool
def get_fairness_analysis(sensitive_feature: str, success_threshold: Optional[float] = None) -> str:
    """
    Evaluates model fairness (bias).
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    return wrapper.run_fairness_analysis(sensitive_feature, success_threshold)

@tool
def get_paxts_explanation() -> str:
    """
    Generates a PaxTS explanation.
    ONLY for regression forecasting (Darts N-BEATS).
    """
    wrapper = get_active_wrapper()
    if wrapper is None: return "Error: No model loaded."
    
    return wrapper.get_paxts_explanation_text()