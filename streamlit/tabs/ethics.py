import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import sys
from pathlib import Path
import os
import torch
from contextlib import contextmanager
import tempfile
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from langchain_core.messages import SystemMessage, HumanMessage

# --------------------
# Color palette
# --------------------
PRIMARY_COLOR = "#FB5409"
SECONDARY_COLOR = "#FF7A36"
TERTIARY_COLOR = "#F8AB75"
GRAY = "#888888"
LIGHT_GRAY = "#B4B4B4"

def make_palette(n: int):
    """Return a deterministic color palette of length n using the app theme colors."""
    base = [PRIMARY_COLOR, SECONDARY_COLOR, TERTIARY_COLOR, GRAY, LIGHT_GRAY]
    if n <= 0:
        return []
    # Repeat/cycle colors to match length
    return [base[i % len(base)] for i in range(n)]

# Load environment variables
load_dotenv()

# Add project root to sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path: sys.path.append(str(project_root))

from src.model_loader_torch import get_device
from src.templates import text_box, text_warning, text_success

# Try importing fairlearn
try:
    from fairlearn.metrics import (
        MetricFrame,
        selection_rate,
        demographic_parity_difference,
        equalized_odds_difference,
        demographic_parity_ratio,
        true_positive_rate,
        false_positive_rate,
        count
    )
    FAIRLEARN_AVAILABLE = True
except ImportError:
    FAIRLEARN_AVAILABLE = False

# Try importing reverse_geocoder
try:
    import reverse_geocoder as rg
    GEO_AVAILABLE = True
except ImportError:
    GEO_AVAILABLE = False

# Layout
st.markdown(
    """
    <style>
      /* App background (behind the centered content box) */
      [data-testid="stAppViewContainer"] {
        background-color: white;
      }

      /* Main content card */
      div.block-container {
        max-width: 1032px;
        margin-left: auto;
        margin-right: auto;
        padding: 2rem 2rem 2rem 2rem;

        background-color: white;
        border-radius: 8px;
        box-shadow:
          0 4px 12px rgba(0, 0, 0, 0.08),
          0 16px 48px rgba(0, 0, 0, 0.06);
      }

      [data-testid="stHeader"] {
        background: transparent;
        box-shadow: none;
        border-bottom: none;
      }

      [data-testid="stHeader"] > div {
        padding-top: 0.25rem;
        padding-bottom: 0.25rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

def render():
    text_box("Evaluate model fairness with respect to sensitive attributes (e.g., Age, Gender) or derived geographic regions.")

    if not FAIRLEARN_AVAILABLE:
        text_warning("The 'fairlearn' library is not installed. Please install it to use this feature.")
        return

    if st.session_state.data_df is None:
        text_warning("Please upload a dataset first.")
        return

    # Model Selector
    model_entry = st.session_state.baseline_model
    if model_entry is None:
        text_warning("Please upload a baseline model in the Model & Data Upload sidebar.")
        return
    
    # ====================
    # DATA INVESTIGATION SECTION
    # ====================
    st.markdown("---")
    st.subheader("1. Data Investigation")
    st.caption("Use LLM to analyze your dataset and identify potential sensitive attributes.")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if st.button("🔍 Investigate Dataset", type="primary"):
            with st.spinner("Analyzing dataset with AI..."):
                investigation_result = investigate_dataset_with_llm()
                if investigation_result:
                    st.session_state["investigation_result"] = investigation_result
    
    with col2:
        if "investigation_result" in st.session_state and st.session_state["investigation_result"]:
            result = st.session_state["investigation_result"]
            
            if result.get("error"):
                text_warning(result["error"])
            else:
                text_success("Dataset Analysis Complete!")
                
                # Display results in columns
                c1, c2 = st.columns(2)
                
                with c1:
                    st.metric("Problem Type", result.get("problem_type", "Unknown"))
                
                with c2:
                    sensitive_attrs = result.get("sensitive_attributes", [])
                    if sensitive_attrs:
                        st.write("**Sensitive Attributes:**")
                        for attr in sensitive_attrs:
                            st.write(f"• {attr}")
                
                # Recommendations
                if result.get("recommendations"):
                    text_box(f"💡 **Recommendation:** {result['recommendations']}")
    
    # ====================
    # ENCODER UPLOAD SECTION
    # ====================
    # Removed: Duplicate upload functionality. Use Sidebar > Metadata instead.
    if st.session_state.get("encoders") or st.session_state.get("global_scaler") or st.session_state.get("scalers"):
        with st.expander("✅ Loaded Preprocessing Objects", expanded=False):
             if st.session_state.get("global_scaler"):
                 text_success("Global Scaler loaded from Sidebar.")
             if st.session_state.get("encoders"):
                 text_success(f"Encoders loaded for {len(st.session_state['encoders'])} features.")
             if st.session_state.get("scalers"):
                 text_success(f"Column Scalers loaded for {len(st.session_state['scalers'])} features.")
    
    # ====================
    # CONFIGURATION SECTION
    # ====================
    st.markdown("---")
    st.subheader("2. Configuration")

    # Analysis Mode Selection
    modes = ["Single Attribute"]
    if GEO_AVAILABLE:
        modes.append("Geographic (Lat/Lon -> Country)")
    
    analysis_mode = st.radio("Analysis Type", modes)
    
    # Configuration based on mode
    config = {}
    cols = list(st.session_state.data_df.columns)
    
    if analysis_mode == "Single Attribute":
        exclude = {st.session_state.entity_col, st.session_state.target_col, st.session_state.timestamp_col}
        candidate_cols = [c for c in cols if c not in exclude]
        config["attr_col"] = st.selectbox("Select Protected Attribute", candidate_cols)
        
    elif analysis_mode == "Geographic (Lat/Lon -> Country)":
        col1, col2 = st.columns(2)
        config["lat_col"] = col1.selectbox("Latitude Column", cols, index=cols.index("Latitude") if "Latitude" in cols else 0)
        config["lon_col"] = col2.selectbox("Longitude Column", cols, index=cols.index("Longitude") if "Longitude" in cols else 1)
        st.caption("Coordinates will be mapped to Country Codes (e.g., US, FR) using `reverse_geocoder`.")

    if st.button("Run Fairness Analysis"):
        run_analysis_pipeline(analysis_mode, config)


def investigate_dataset_with_llm():
    """
    Use LLM to investigate the dataset and identify:
    1. Problem type (Regression, Binary Classification, Multi-class Classification)
    2. Sensitive attributes
    3. Geographic attributes if present
    """
    try:
        # Get API key
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return {"error": "OPENAI_API_KEY not found in environment. Please set it in your .env file."}
        
        # Get top 10 rows
        df = st.session_state.data_df
        target_col = st.session_state.get("target_col")
        
        top_rows = df.head(10).to_string()
        
        # Create LLM prompt
        system_prompt = f"""You are a data science expert analyzing datasets for fairness and bias detection.

Dataset Preview (first 10 rows):
{top_rows}

Target Column: {target_col if target_col else "Not specified"}

Analyze this dataset and return a JSON object with the following structure:
{{
  "problem_type": "<Regression|Binary Classification|Multi-class Classification>",
  "sensitive_attributes": ["attribute1", "attribute2", ...],
  "has_geographic_data": <true|false>,
  "geographic_columns": {{"latitude": "column_name", "longitude": "column_name"}},
  "recommendations": "<Brief recommendation for the user>"
}}

Guidelines:
1. **Problem Type**: 
   - "Regression" if target is continuous
   - "Binary Classification" if target has 2 classes
   - "Multi-class Classification" if target has >2 classes

2. **Sensitive Attributes**: Identify columns that could lead to discrimination:
   - Demographics (age, gender, race, ethnicity, nationality)
   - Socioeconomic (income, education, occupation)
   - Personal characteristics (religion, marital status, disability)
   - Protected classes under anti-discrimination laws
   - Regional Bias: Country, or Latitude/Longitude columns (If so, tell the user that they need to map the Lat/Lon to Country in the following Configuration section)

3. **Recommendations**: Suggest which analysis mode to use and which attributes to examine

Return ONLY valid JSON, no markdown formatting."""

        # Call LLM
        llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=api_key)
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="Analyze this dataset and provide your assessment.")
        ])
        
        content = str(response.content).strip()
        
        # Clean markdown if present
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        # Parse JSON
        result = json.loads(content)
        
        # Store problem type in session state
        if "problem_type" in result:
            st.session_state["detected_problem_type"] = result["problem_type"]
        
        return json.loads(content)
    
    except Exception as e:
        return {"error": str(e)}


def interpret_fairness_results(metrics_summary):
    """Use LLM to interpret fairness analysis results in plain language"""
    try:
        # Get API key (same approach as investigate_dataset_with_llm)
        api_key = os.environ.get("OPENAI_API_KEY")
        
        print(f"🔍 Debug: API key exists: {api_key is not None}")
        print(f"🔍 Debug: API key length: {len(api_key) if api_key else 0}")
        
        if not api_key:
            print("⚠️ No OpenAI API key found in environment")
            return None
        
        print("🔍 Debug: Creating ChatOpenAI instance...")
        llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=api_key)
        print("✅ Debug: ChatOpenAI instance created")
        
        # Create interpretation prompt
        prompt = f"""You are an AI fairness expert helping users understand their model's fairness analysis results.

**Analysis Results:**
```json
{json.dumps(metrics_summary, indent=2)}
```

**Your Task:**
Provide a clear, actionable interpretation of these fairness metrics. Structure your response as follows:

1. **📊 What the Metrics Mean** (2-3 sentences)
   - Explain NMSE, RMSE, MAE in simple terms
   - What do these numbers tell us about model performance?

2. **⚖️ Fairness Assessment** (2-3 sentences)
   - Is the model fair across groups?
   - Which group(s) are disadvantaged (if any)?
   - Explain the NMSE ratio and what it means

3. **💡 Key Insights** (bullet points)
   - 2-3 specific observations from the data
   - Compare group performance
   - Highlight any concerning patterns

4. **🎯 Recommendations** (bullet points)
   - 2-3 actionable next steps
   - Suggest bias mitigation techniques if needed
   - Mention when the model is acceptable to deploy

**Guidelines:**
- Use plain language (avoid jargon)
- Be concise but informative
- Focus on actionable insights
- Use emojis for visual clarity
- Format with markdown (bold, bullets, etc.)

Generate your interpretation:"""

        response = llm.invoke(prompt)
        print(f"✅ LLM response received: {len(response.content)} characters")
        return response.content
        
    except Exception as e:
        print(f"❌ Error in interpret_fairness_results: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def run_analysis_pipeline(mode, config):
    st.markdown("---")
    st.subheader("2. Fairness Analysis Results")
    
    # --- A. Prepare Data ---
    
    id_col = st.session_state.entity_col
    df = st.session_state.data_df
    target_col = st.session_state.target_col
    
    X_target = st.session_state.X_test
    y_target = st.session_state.y_test

    print(X_target.shape)
    df_target = df.copy()

    if st.session_state.data_type == "Temporal":
        df_unique = df_target.sort_values(by=[id_col]).drop_duplicates(subset=[id_col], keep='first')
    else:
        df_unique = df_target

    sensitive_features = []
    
    if mode == "Single Attribute":
        col_name = config["attr_col"]
        sensitive_features = df_unique[col_name].values
        text_success(f"Extracted attribute '{col_name}' for {len(sensitive_features)} entities.")
        
    elif mode == "Geographic (Lat/Lon -> Country)":
        lat_col = config["lat_col"]
        lon_col = config["lon_col"]
        
        lats = df_unique[lat_col].values
        lons = df_unique[lon_col].values
        coords = list(zip(lats, lons))
        
        with st.spinner("Reverse geocoding coordinates to countries..."):
            results = rg.search(coords) # Returns list of dicts
            sensitive_features = np.array([res['cc'] for res in results]) # 'cc' = Country Code
            
        text_success(f"Mapped {len(sensitive_features)} locations to {len(np.unique(sensitive_features))} unique countries.")

    # Validation
    if len(sensitive_features) != len(y_target):
        text_warning(f"Shape Mismatch: Found {len(sensitive_features)} entities but {len(y_target)} labels. Logic error in alignment.")
        return

    # Inference (Optimized)
    model_info = st.session_state.baseline_model
    y_true = y_target
    
    # Detect problem type from LLM investigation or infer from data
    problem_type = st.session_state.get("detected_problem_type", "Binary Classification")
    
    # Cache key
    cache_key = f"{os.path.basename(model_info['path'])}_{problem_type}"
    
    if "y_pred_cache_key" in st.session_state and st.session_state.y_pred_cache_key == cache_key:
         y_pred = st.session_state.y_pred_cache
         y_pred_raw = st.session_state.get("y_pred_raw_cache")
    else:
        if st.session_state.framework_type == "PyTorch":
            model = st.session_state.baseline_model["loaded_model"]
            device = get_device()
            model.eval()
            
            # Batch inference
            dataset = torch.utils.data.TensorDataset(torch.tensor(X_target, dtype=torch.float32))
            loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False)
            
            all_preds_raw = []
            with torch.no_grad():
                for batch in loader:
                    inputs = batch[0].to(device).contiguous()
                    outputs = model(inputs)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                    
                    # Store raw outputs
                    all_preds_raw.append(outputs.cpu().numpy())
            
            y_pred_raw = np.concatenate(all_preds_raw)
            
            # Process based on problem type
            if "Regression" in problem_type:
                # For regression, predictions are continuous
                y_pred = y_pred_raw.squeeze()
                
            elif "Multi-class" in problem_type:
                # Multi-class: return class probabilities and predicted classes
                if y_pred_raw.ndim == 2 and y_pred_raw.shape[1] > 2:
                    # Softmax for multi-class
                    y_pred_probs = torch.softmax(torch.tensor(y_pred_raw), dim=1).numpy()
                    y_pred = np.argmax(y_pred_probs, axis=1)
                    st.session_state["y_pred_probs"] = y_pred_probs
                else:
                    text_warning("Multi-class model expected but output shape suggests binary model")
                    return
                    
            else:  # Binary Classification
                # Apply sigmoid for binary
                if y_pred_raw.ndim == 1 or (y_pred_raw.ndim == 2 and y_pred_raw.shape[1] == 1):
                    if y_pred_raw.ndim == 2:
                        y_pred_raw = y_pred_raw.squeeze()
                    probs = 1 / (1 + np.exp(-y_pred_raw))  # sigmoid
                    y_pred = (probs > 0.5).astype(int)
                elif y_pred_raw.ndim == 2 and y_pred_raw.shape[1] == 2:
                    # Binary with 2 outputs
                    probs = np.exp(y_pred_raw) / np.sum(np.exp(y_pred_raw), axis=1, keepdims=True)
                    y_pred = (probs[:, 1] > 0.5).astype(int)
                else:
                    text_warning(f"Unexpected output shape for binary classification: {y_pred_raw.shape}")
                    return
            
            # Cache it
            st.session_state.y_pred_cache = y_pred
            st.session_state.y_pred_raw_cache = y_pred_raw
            st.session_state.y_pred_cache_key = cache_key

        elif st.session_state.framework_type == "sklearn":
            model = st.session_state.baseline_model["loaded_model"]

            if "Regression" in problem_type:
                # Regression
                y_pred = model.predict(X_target)
                y_pred_raw = y_pred
                
            else:
                # Classification
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_target)
                    y_pred_raw = probs
                    
                    if "Multi-class" in problem_type:
                        y_pred = np.argmax(probs, axis=1)
                        st.session_state["y_pred_probs"] = probs
                    else:
                        # Binary
                        if probs.ndim == 2 and probs.shape[1] >= 2:
                            probs = probs[:, 1]
                        else:
                            probs = probs.ravel()
                        y_pred = (probs > 0.5).astype(int)

                elif hasattr(model, "decision_function"):
                    scores = model.decision_function(X_target)
                    y_pred_raw = scores
                    
                    if scores.ndim > 1:
                        scores = scores[:, 1]
                    y_pred = (scores > 0).astype(int)
                else:
                    y_pred = model.predict(X_target)
                    y_pred_raw = y_pred

            # Cache
            st.session_state.y_pred_cache = y_pred
            st.session_state.y_pred_raw_cache = y_pred_raw
            st.session_state.y_pred_cache_key = cache_key

        else:
            text_warning(f"Model type '{model_info.get('framework', 'Unknown')}' currently not supported.")
            return
        
    # --- B. Compute and Visualize ---
    # Pass attribute name and original data for better labeling
    attr_name = config.get("attr_col", "Geographic") if mode == "Single Attribute" else "Country"
    
    # Get original column data for mapping (if available)
    # First check if there's a raw/original dataframe before encoding
    original_values = None
    encoder = None
    scaler = None
    
    # Track transformations applied
    transformations = []
    
    if mode == "Single Attribute" and attr_name in df.columns:
        # Check for scalers FIRST (applied before encoding in preprocessing)
        # Option A: Column-specific scaler
        if "scalers" in st.session_state and st.session_state.scalers is not None:
            if attr_name in st.session_state.scalers:
                scaler = st.session_state.scalers[attr_name]
                transformations.append("Scaler → Reverse transformation")
        
        # Option B: Global scaler (scales all features together)
        if scaler is None and "global_scaler" in st.session_state and st.session_state.global_scaler is not None:
            global_scaler = st.session_state.global_scaler
            
            try:
                # Reverse-transform the entire X_test to get unscaled values
                X_test_unscaled = global_scaler.inverse_transform(X_target)
                
                # Find the column index for the sensitive attribute
                if attr_name in df.columns:
                    col_idx = df.columns.get_loc(attr_name)
                    # Extract the unscaled sensitive feature values
                    unscaled_sensitive_values = X_test_unscaled[:, col_idx]
                    
                    # IMPORTANT: Replace the sensitive_features array with unscaled values
                    # This ensures the grouping and encoding work correctly
                    sensitive_features = unscaled_sensitive_values
                    
                    # Set scaler to "used" so we don't try to unscale again in visualize_regression
                    scaler = "global_scaler_already_applied"
                    transformations.append("Scaler → Reverse transformation")
                else:
                    text_warning(f"Column '{attr_name}' not found in dataframe columns")
            except Exception as e:
                text_warning(f"Failed to reverse global scaling: {e}")
        
        # Check for encoder SECOND (applied after scaling in preprocessing)
        if "encoders" in st.session_state and st.session_state.encoders is not None:
            if attr_name in st.session_state.encoders:
                encoder = st.session_state.encoders[attr_name]
                transformations.append("Encoder → Map encoded values to original categories")
        
        # Option 2: Check if there's an original unencoded dataframe stored
        if encoder is None and "raw_data_df" in st.session_state and st.session_state.raw_data_df is not None:
            if attr_name in st.session_state.raw_data_df.columns:
                original_df = st.session_state.raw_data_df
                if st.session_state.data_type == "Temporal":
                    original_values = original_df.sort_values(by=[id_col]).drop_duplicates(subset=[id_col], keep='first')[attr_name]
                else:
                    original_values = original_df[attr_name]
        elif encoder is None:
            # Try using current dataframe (might already be encoded)
            original_values = df_unique[attr_name]
            
            # Check if values are numeric (encoded) - if so, we can't recover original labels
            sample_val = original_values.iloc[0] if len(original_values) > 0 else None
            if isinstance(sample_val, (int, float, np.integer, np.floating)):
                # Values are numeric - likely encoded, can't recover original categorical labels
                text_box(f"ℹ️ **Note**: '{attr_name}' appears to be numerically encoded. Displaying encoded values. To see original categorical labels, either:\n- Upload the raw (unencoded) dataset, or\n- Upload the encoder used for this column")
                original_values = None  # Don't use encoded values as "original"
    
    # Display transformation summary
    if transformations:
        text_success(" | ".join(transformations))
    
    if "Regression" in problem_type:
        visualize_regression(y_true, y_pred, sensitive_features, attr_name, original_values, encoder, scaler)
    elif "Multi-class" in problem_type:
        visualize_multiclass(y_true, y_pred, sensitive_features, attr_name)
    else:
        visualize_metrics(y_true, y_pred, sensitive_features, attr_name)


def visualize_regression(y_true, y_pred, sensitive_features, attribute_name="Sensitive Attribute", original_values=None, encoder=None, scaler=None):
    """Visualize fairness metrics for regression tasks"""
    from sklearn.metrics import mean_absolute_error
    
    # Create a mapping for group labels
    unique_groups = np.unique(sensitive_features)
    
    # Create value mapping from encoded to original
    value_mapping = {}
    
    # Option 1: Use encoder to reverse transform
    if encoder is not None:
        try:
            # Check if values are scaled (need to reverse scaling first)
            # Skip if global scaler was already applied upstream
            scaler_to_use = None
            if scaler != "global_scaler_already_applied":
                if "scalers" in st.session_state and st.session_state.scalers is not None:
                    if attribute_name in st.session_state.scalers:
                        scaler_to_use = st.session_state.scalers[attribute_name]
            
            # Prepare values for decoding
            values_to_decode = unique_groups.copy()
            
            # If scaler exists, inverse transform first
            if scaler_to_use is not None:
                try:
                    # Reshape for scaler (needs 2D array)
                    values_to_decode = scaler_to_use.inverse_transform(values_to_decode.reshape(-1, 1)).flatten()
                    text_box(f"🔄 Reversed column-specific scaling for '{attribute_name}' before decoding")
                except Exception as e:
                    text_warning(f"Could not reverse scaling: {e}")
            
            # Handle different encoder types
            if hasattr(encoder, 'inverse_transform'):
                # LabelEncoder, OrdinalEncoder - expects integer labels
                # Round to nearest integer (in case of floating point errors)
                int_values = np.round(values_to_decode).astype(int)
                
                # Check if values are within valid range
                if hasattr(encoder, 'classes_'):
                    valid_range = range(len(encoder.classes_))
                    if all(v in valid_range for v in int_values):
                        decoded_values = encoder.inverse_transform(int_values)
                        value_mapping = dict(zip(unique_groups, decoded_values))
                    else:
                        text_warning(f"Scaled values are outside encoder's valid range. Displaying scaled values.")
                        text_box(f"💡 **Tip**: Upload the scaler used for '{attribute_name}' to properly reverse the transformation")
                else:
                    # Try anyway
                    decoded_values = encoder.inverse_transform(int_values)
                    value_mapping = dict(zip(unique_groups, decoded_values))
                    
            elif hasattr(encoder, 'classes_'):
                # Some encoders store classes directly
                if len(encoder.classes_) >= len(unique_groups):
                    value_mapping = dict(zip(unique_groups, encoder.classes_[:len(unique_groups)]))
                    value_mapping = dict(zip(unique_groups, encoder.classes_[:len(unique_groups)]))
            else:
                text_warning(f"Encoder type '{type(encoder).__name__}' doesn't support inverse_transform")
        except Exception as e:
            text_warning(f"Could not decode using encoder: {e}")

    # Option 2: Use original values from dataframe
    elif original_values is not None:
        # Build mapping from encoded values to original categorical values
        for encoded_val in unique_groups:
            # Find the original value(s) that correspond to this encoded value
            mask = sensitive_features == encoded_val
            if mask.any():
                # Get the first occurrence's original value
                idx = np.where(mask)[0][0]
                if idx < len(original_values):
                    orig_val = original_values.iloc[idx] if hasattr(original_values, 'iloc') else original_values[idx]
                    value_mapping[encoded_val] = orig_val
    
    # Create readable labels (showing both value and count)
    group_labels = {}
    group_display_values = {}
    for group in unique_groups:
        count = np.sum(sensitive_features == group)
        
        # Use original value if available, otherwise use encoded value
        if group in value_mapping:
            display_val = value_mapping[group]
            group_display_values[group] = display_val
            label = f"{display_val} (n={count})"
        else:
            # Format numeric values nicely
            if isinstance(group, (int, np.integer)):
                display_val = str(group)
                label = f"{group} (n={count})"
            elif isinstance(group, (float, np.floating)):
                display_val = f"{group:.2f}"
                label = f"{group:.2f} (n={count})"
            else:
                display_val = str(group)
                label = f"{group} (n={count})"
            group_display_values[group] = display_val
        
        group_labels[group] = label
    
    metrics = {
        "MSE": lambda y_t, y_p: ((y_t - y_p) ** 2).mean(),
        "RMSE": lambda y_t, y_p: np.sqrt(((y_t - y_p) ** 2).mean()),
        "NMSE (%)": lambda y_t, y_p: (((y_t - y_p) ** 2).mean() / (y_t.mean() ** 2)) * 100 if y_t.mean() != 0 else 0,
        "MAE": mean_absolute_error,
        "Mean Prediction": lambda y_t, y_p: y_p.mean(),
        "Mean True": lambda y_t, y_p: y_t.mean(),
        "count": lambda y_t, y_p: len(y_t)
    }
    
    mf = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )
    
    # Display attribute info
    text_box(f"**Sensitive Attribute:** {attribute_name} | **Groups:** {len(unique_groups)}")
    
    # 1. Overall Metrics
    st.write("#### Overall Regression Metrics")
    overall_df = pd.DataFrame(mf.overall).T
    st.dataframe(overall_df, use_container_width=True)
    
    # 2. Group Metrics with readable labels
    st.write("#### Metrics by Group")
    group_df = mf.by_group.copy()
    
    # Add a column showing the actual group values (original categorical values)
    group_df.insert(0, f'{attribute_name} Value', [group_display_values.get(g, g) for g in group_df.index])
    group_df.index = [group_labels.get(g, str(g)) for g in group_df.index]
    group_df.index.name = f"{attribute_name} (with count)"
    
    st.dataframe(group_df.style.format("{:.4f}", subset=group_df.columns[1:]))
    
    # 3. Fairness Assessment - Use NMSE for better interpretability
    st.write("#### Fairness Assessment")
    
    # Use NMSE (%) for fairness assessment
    max_nmse = mf.by_group["NMSE (%)"].max()
    min_nmse = mf.by_group["NMSE (%)"].min()
    nmse_ratio = max_nmse / min_nmse if min_nmse > 0 else float('inf')
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Max NMSE", f"{max_nmse:.2f}%")
    col2.metric("Min NMSE", f"{min_nmse:.2f}%")
    col3.metric("NMSE Ratio", f"{nmse_ratio:.2f}")
    
    if nmse_ratio > 1.25:
        text_warning(f"Significant disparity detected! NMSE ratio {nmse_ratio:.2f} > 1.25")
    else:
        text_success(f"Acceptable disparity. NMSE ratio {nmse_ratio:.2f} ≤ 1.25")

    # 4. Visualizations
    st.write("#### Visualizations")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Prepare data for plotting with readable labels
    plot_df = mf.by_group.copy()
    plot_labels = [group_labels.get(g, str(g)) for g in plot_df.index]
    
    # Create color palette for groups
    colors = make_palette(len(plot_df))
    
    # NMSE (%) by group - Much more readable than raw MSE
    bars1 = axes[0].bar(range(len(plot_df)), plot_df["NMSE (%)"], color=colors)
    axes[0].set_xticks(range(len(plot_df)))
    axes[0].set_xticklabels(plot_labels, rotation=45, ha='right')
    axes[0].set_title(f"Normalized MSE by {attribute_name}")
    axes[0].set_ylabel("NMSE (%)")
    axes[0].set_xlabel(attribute_name)
    
    # Add value labels on bars - show as percentages
    for i, v in enumerate(plot_df["NMSE (%)"]):
        axes[0].text(i, v, f'{v:.2f}%', ha='center', va='bottom', fontsize=9)
    
    # Add legend
    axes[0].legend(bars1, plot_labels, loc='upper right', fontsize=8)
    
    # Mean predictions by group
    bars2 = axes[1].bar(range(len(plot_df)), plot_df["Mean Prediction"], color=colors)
    axes[1].set_xticks(range(len(plot_df)))
    axes[1].set_xticklabels(plot_labels, rotation=45, ha='right')
    axes[1].set_title(f"Mean Prediction by {attribute_name}")
    axes[1].set_ylabel("Mean Predicted Value")
    axes[1].set_xlabel(attribute_name)
    
    # Add value labels
    for i, v in enumerate(plot_df["Mean Prediction"]):
        axes[1].text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Add legend
    axes[1].legend(bars2, plot_labels, loc='upper right', fontsize=8)
    
    # Distribution comparison with legend showing actual values
    for idx, group in enumerate(unique_groups):
        mask = sensitive_features == group
        label = group_labels[group]
        axes[2].hist(y_pred[mask], alpha=0.6, label=label, bins=20, color=colors[idx])
    
    axes[2].set_title(f"Prediction Distribution by {attribute_name}")
    axes[2].set_xlabel("Predicted Value")
    axes[2].set_ylabel("Frequency")
    axes[2].legend(fontsize=8, loc='best')
    axes[2].grid(True, alpha=0.3)
            
    plt.tight_layout()
    st.pyplot(fig)
    
    # 5. AI-Powered Interpretation
    st.write("---")
    st.write("#### 🤖 AI Interpretation")
    
    with st.spinner("Analyzing results with AI..."):
        try:
            # Prepare metrics summary for LLM
            metrics_summary = {
                "attribute": attribute_name,
                "problem_type": "Regression",
                "groups": {str(group_labels[g]): {
                    "NMSE": float(mf.by_group.loc[g, "NMSE (%)"]),
                    "RMSE": float(mf.by_group.loc[g, "RMSE"]),
                    "MAE": float(mf.by_group.loc[g, "MAE"]),
                    "mean_prediction": float(mf.by_group.loc[g, "Mean Prediction"]),
                    "mean_true": float(mf.by_group.loc[g, "Mean True"]),
                    "count": int(mf.by_group.loc[g, "count"])
                } for g in unique_groups},
                "fairness_metrics": {
                    "max_nmse": float(max_nmse),
                    "min_nmse": float(min_nmse),
                    "nmse_ratio": float(nmse_ratio),
                    "threshold": 1.25,
                    "is_fair": bool(nmse_ratio <= 1.25)  # Convert numpy bool_ to Python bool
                }
            }
            
            # Call LLM for interpretation
            interpretation = interpret_fairness_results(metrics_summary)
            
            if interpretation:
                st.markdown(interpretation)
            else:
                text_warning("Could not generate AI interpretation. Please check your OpenAI API key.")
                text_box("💡 **Quick Summary:** " + 
                       ("The model shows acceptable fairness across groups." if nmse_ratio <= 1.25 
                        else f"The model shows significant disparity (NMSE ratio: {nmse_ratio:.2f}). Consider bias mitigation techniques."))
        except Exception as e:
            text_warning(f"Error generating AI interpretation: {str(e)}")
            text_box("💡 **Quick Summary:** " + 
                   ("The model shows acceptable fairness across groups." if nmse_ratio <= 1.25 
                    else f"The model shows significant disparity (NMSE ratio: {nmse_ratio:.2f}). Consider bias mitigation techniques."))


def visualize_multiclass(y_true, y_pred, sensitive_features, attribute_name="Sensitive Attribute"):
    """Visualize fairness metrics for multi-class classification"""
    st.write("#### Multi-class Classification Fairness")
    
    # Get unique classes
    classes = np.unique(y_true)
    unique_groups = np.unique(sensitive_features)
    
    text_box(f"**Sensitive Attribute:** {attribute_name} | **Groups:** {len(unique_groups)} | **Classes:** {len(classes)}")
    
    # Overall confusion analysis
    from sklearn.metrics import confusion_matrix, accuracy_score
    
    st.write("#### Overall Performance")
    overall_acc = accuracy_score(y_true, y_pred)
    st.metric("Overall Accuracy", f"{overall_acc:.4f}")
    
    # Group-wise metrics
    st.write("#### Performance by Group")
    
    group_metrics = []
    for group in unique_groups:
        mask = sensitive_features == group
        group_acc = accuracy_score(y_true[mask], y_pred[mask])
        group_size = mask.sum()
        
        group_metrics.append({
            f"{attribute_name}": group,
            "Accuracy": group_acc,
            "Count": group_size
        })
    
    group_df = pd.DataFrame(group_metrics)
    st.dataframe(group_df)
    
    # Fairness check
    max_acc = group_df["Accuracy"].max()
    min_acc = group_df["Accuracy"].min()
    acc_diff = max_acc - min_acc
    
    if acc_diff > 0.1:
        text_warning(f"Accuracy disparity detected! Difference: {acc_diff:.4f} > 0.1")
    else:
        text_success(f"Acceptable accuracy disparity: {acc_diff:.4f} ≤ 0.1")
    
    # Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy by group
    axes[0].bar(group_df[attribute_name].astype(str), group_df["Accuracy"], color='skyblue')
    axes[0].set_title(f"Accuracy by {attribute_name}")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xlabel(attribute_name)
    axes[0].set_ylim(0, 1.05)
    for i, v in enumerate(group_df["Accuracy"]):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha='center')
    
    # Class distribution by group
    for group in unique_groups:
        mask = sensitive_features == group
        class_dist = pd.Series(y_pred[mask]).value_counts(normalize=True).sort_index()
        axes[1].plot(class_dist.index, class_dist.values, marker='o', label=f"{attribute_name}={group}")
    
    axes[1].set_title(f"Predicted Class Distribution by {attribute_name}")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Proportion")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)


def visualize_metrics(y_true, y_pred, sensitive_features, attribute_name="Sensitive Attribute"):
    metrics = {
        "accuracy": lambda y_t, y_p: (y_t == y_p).mean(),
        "selection_rate": selection_rate,
        "TPR": true_positive_rate,
        "FPR": false_positive_rate,
        "count": count
    }
    
    mf = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features
    )
    
    # Display attribute info
    unique_groups = np.unique(sensitive_features)
    text_box(f"**Sensitive Attribute:** {attribute_name} | **Groups:** {len(unique_groups)}")
    
    # 1. Overall Metrics
    st.write("#### Overall Metrics")
    st.dataframe(pd.DataFrame(mf.overall).T, use_container_width=True)
    
    # 2. Group Metrics
    st.write("#### Metrics by Group")
    st.dataframe(mf.by_group.style.format("{:.3f}"))
    
    # 3. Fairness Metrics (Global)
    # Handle edge case: only 1 group
    if len(unique_groups) < 2:
        text_warning("Only 1 group found in test set. Cannot compute fairness disparities.")
        return

    spd = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_features)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_features)
    
    col1, col2 = st.columns(2)
    col1.metric("Max Demographic Parity Difference (SPD)", f"{spd:.4f}")
    col2.metric("Max Equalized Odds Difference (EOD)", f"{eod:.4f}")
    st.caption("Metrics closer to 0 are better.")
    
    # 4. Plots
    st.write("#### Visualizations")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Colors
    colors = make_palette(len(mf.by_group))

    mf.by_group["accuracy"].plot(kind="bar", ax=axes[0], color=GRAY)
    axes[0].set_title("Accuracy by Group")
    axes[0].set_ylim(0, 1.05)
    
    mf.by_group["selection_rate"].plot(kind="bar", ax=axes[1], color=LIGHT_GRAY)
    axes[1].set_title("Selection Rate")
    axes[1].set_ylim(0, 1.05)
    
    mf.by_group["FPR"].plot(kind="bar", ax=axes[2], color=TERTIARY_COLOR)
    axes[2].set_title("False Positive Rate")
    axes[2].set_ylim(0, 1.05)
    
    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt='%.2f')
    
    st.pyplot(fig)
    
    # --- Pairwise Comparison ---
    unique_groups = sorted(list(set(sensitive_features)))
    if len(unique_groups) > 2:
        st.markdown("---")
        st.subheader("3. Pairwise Comparison")
        st.write("Select two groups to compare directly.")
        
        c1, c2 = st.columns(2)
        group_a = c1.selectbox("Group A (Privileged)", unique_groups, index=0)
        group_b = c2.selectbox("Group B (Unprivileged)", unique_groups, index=1 if len(unique_groups)>1 else 0)
        
        if group_a != group_b:
            run_pairwise(y_true, y_pred, sensitive_features, group_a, group_b)
        else:
            text_warning("Select different groups to compare.")


def run_pairwise(y_true, y_pred, sensitive_features, group_a, group_b):
    mask = (sensitive_features == group_a) | (sensitive_features == group_b)
    
    y_sub = y_true[mask]
    p_sub = y_pred[mask]
    s_sub = sensitive_features[mask]
    
    # Metrics
    metrics = {
        "accuracy": lambda y_t, y_p: (y_t == y_p).mean(),
        "selection_rate": selection_rate,
        "TPR": true_positive_rate,
        "FPR": false_positive_rate
    }
    
    mf = MetricFrame(
        metrics=metrics,
        y_true=y_sub,
        y_pred=p_sub,
        sensitive_features=s_sub
    )
    
    # diffs = mf.difference(method='to_overall') 
    
    st.write(f"**Disparity ({group_a} vs {group_b})**")
        # Calculate Differences & Ratios
    try:
        sr_a = mf.by_group.loc[group_a]['selection_rate']
        sr_b = mf.by_group.loc[group_b]['selection_rate']
        tpr_a = mf.by_group.loc[group_a]['TPR']
        tpr_b = mf.by_group.loc[group_b]['TPR']
        
        # 1. Statistical Parity Difference (SPD)
        spd = sr_b - sr_a
        
        # 2. Disparate Impact (DI) - Ratio
        # Avoid division by zero
        di = sr_b / sr_a if sr_a > 0 else 0.0
        
        # 3. Equal Opportunity Difference (EOD)
        eod = tpr_b - tpr_a
        
        # Display
        st.write("#### Fairness Metrics & Thresholds")
        
        # --- Disparate Impact (Four-Fifths Rule) ---
        c1, c2 = st.columns([1, 2])
        c1.metric("Disparate Impact (DI)", f"{di:.3f}")
        
        if 0.8 <= di <= 1.25:
             with c2:
                text_success(f"**Fair** (Satisfies Four-Fifths Rule: 0.8 ≤ {di:.2f} ≤ 1.25)")
        else:
             with c2:
                text_warning(f"**Disparate Impact Detected** (Violates Four-Fifths Rule: {di:.2f} outside [0.8, 1.25])")
             
        # --- Statistical Parity (SPD) ---
        c1, c2 = st.columns([1, 2])
        c1.metric("Stat. Parity Diff (SPD)", f"{spd:.3f}")
        if abs(spd) < 0.1:
            with c2:
                text_success(f"**Fair** (|SPD| < 0.1)")
        else:
            with c2:
                text_warning(f"**Potential Bias** (|SPD| {abs(spd):.3f} >= 0.1)")
            
        # --- Equal Opportunity (EOD) ---
        c1, c2 = st.columns([1, 2])
        c1.metric("Equal Opp. Diff (EOD)", f"{eod:.3f}")
        if abs(eod) < 0.1:
            with c2:
                text_success(f"**Fair** (|EOD| < 0.1)")
        else:
             with c2:
                 text_warning(f"**Potential Bias** (|EOD| {abs(eod):.3f} >= 0.1)")

    except KeyError:
        text_warning("Error computing metrics. One or both groups may be missing data.")

    # Visual comparison
    fig, ax = plt.subplots(figsize=(8, 4))
    mf.by_group.loc[[group_a, group_b]].T.plot(kind="bar", ax=ax, color=[GRAY, PRIMARY_COLOR])
    ax.set_title(f"Metric Comparison: {group_a} vs {group_b}")
    plt.xticks(rotation=45)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f')
    
    st.pyplot(fig)


@contextmanager
def tempfile_loader(uploaded_file):
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    try:
        yield tmp_path
    finally:
        pass 
