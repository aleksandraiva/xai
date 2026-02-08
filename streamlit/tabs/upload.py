import os
import streamlit as st
import pandas as pd
import numpy as np
import components.uploader as uploader
import io
import sys
from pathlib import Path
import tempfile
from tensorflow import keras
import joblib
import pickle
from darts import TimeSeries
from sklearn.base import is_classifier, is_regressor


project_root = Path(__file__).resolve().parents[2]      # is there a better way to add the src files?
if str(project_root) not in sys.path: sys.path.append(str(project_root))

from src.data_handler import  process_input_df_forecasting, process_input_df_temporal, process_input_df_tabular
from src.model_loader_torch import (get_device, load_nbeats_model, load_torch_model, wrap_torch_model,)
from src.templates import text_box, text_warning, text_success

def render():
    # ---------- DATASET section ----------
    st.header("Dataset")
    st.caption("Upload dataset for explanation")

    st.write("#### Dataset for Explanation")

    uploader.dataset_uploader_to_object(
        get_df=lambda: st.session_state.get("data_df"),
        set_df=lambda df: st.session_state.__setitem__("data_df", df),
        uploader_key="data_file_uploader_main",
        label="Upload Dataset for Explanation",
        info_text="ⓘ Ensure that the data is disjoint from the training data of your model and matches your model's input format.",
    )
    
    if st.session_state.data_df is not None:
        df = st.session_state.data_df

    # Data type
        st.write("#### Data Type")
        st.session_state.data_type = st.radio(
            "Choose data type",
            ["Tabular", "Temporal", "Forecasting"],
            horizontal=False,
            index=None
        )

        if st.session_state.data_type == "Temporal" or st.session_state.data_type == "Tabular":
        # Reset target_col if it doesn't exist in new dataframe
            if st.session_state.target_col is None or st.session_state.target_col not in df.columns:
                st.session_state.target_col = df.columns[-1]  # Default to last column
            # Target variable select
            st.write("#### Select target variable")
            cols = list(df.columns)
            default_index = cols.index(st.session_state.target_col) if st.session_state.target_col in cols else 0
            target = st.selectbox("Target column", cols, index=default_index)
            st.session_state.target_col = target
        
        if st.session_state.data_type == "Temporal":
            st.session_state.explain_methods = {
                "TimeSHAP": False,
                "Integrated Gradients": False,
                "LIME for Analysis of Padding Effect": False
            }
        elif st.session_state.data_type == "Tabular":
            st.session_state.explain_methods = {
                "SHAP": False,
                "LIME Feature Importance": False,
                "LIME Subpopulation Analysis": False,
                "SP-LIME": False,
                "Model Reasoning Map": False,
                "Integrated Gradients": False,
            }
        elif st.session_state.data_type == "Forecasting":
            st.session_state.explain_methods = {
                "PaxTS": False,
            }

        # Timestamp column (only really important if Temporal)
        if st.session_state.data_type == "Temporal":
            if df is not None:
                st.write("#### Timestamp Column")

                cols = list(df.columns)
                default_ts_index = cols.index(st.session_state.timestamp_col) if st.session_state.timestamp_col in cols else 0
                timestamp_col = st.selectbox(
                    "Select the column representing time (must be a datetime-like column).",
                    cols,
                    index=default_ts_index,
                )
                st.session_state.timestamp_col = timestamp_col

                # Entity / sequence ID column
                st.write("#### Entity / Sequence ID Column")

                default_ent_index = cols.index(st.session_state.entity_col) if st.session_state.entity_col in cols else 0
                entity_col = st.selectbox(
                    "If your dataset includes multiple entities, select the column that groups records into sequences.",
                    cols,
                    index=default_ent_index,
                )
                st.session_state.entity_col = entity_col

                st.write("#### Padding")
                st.session_state.padding = st.number_input("Padding value:")
            else:
                text_warning("Upload a dataset in the Model & Data Upload sidebar to configure timestamp and timestamp column.")
    else:
        text_warning("Upload a dataset first to configure the data related settings.")

    if (st.session_state.data_type == "Temporal" and 
        st.session_state.data_df is not None and
        st.session_state.target_col is not None and 
        st.session_state.entity_col is not None and
        st.session_state.timestamp_col is not None and 
        st.session_state.padding is not None):

        X_eval, y_eval, feature_cols, id = process_input_df_temporal(
                st.session_state.data_df,
                st.session_state.target_col,
                st.session_state.entity_col,
                st.session_state.timestamp_col,
            )

        st.session_state.X_test = X_eval
        st.session_state.y_test = y_eval
        st.session_state.feature_cols = feature_cols
    
    if (st.session_state.data_type == "Forecasting" and 
        st.session_state.data_df is not None):

        X_eval, y_eval, feature_cols = process_input_df_forecasting(
                st.session_state.data_df
            )

        st.session_state.X_test = TimeSeries.from_values(X_eval)
        st.session_state.y_test = y_eval
        st.session_state.feature_cols = feature_cols

    if (st.session_state.data_type == "Tabular" and 
        st.session_state.data_df is not None and
        st.session_state.target_col is not None):

        X_eval, y_eval, feature_cols = process_input_df_tabular(
            st.session_state.data_df,
            st.session_state.target_col
        )

        st.session_state.X_test = X_eval
        st.session_state.y_test = y_eval
        st.session_state.feature_cols = feature_cols



    st.markdown("---")

    # ---------- MODEL section ----------
    st.header("Model")
    st.caption("Upload a single baseline model (supported formats: `.pkl`, `.joblib`, `.onnx`, `.pt`, `.zip`, or `.h5`).")

    st.write("#### Trained Model or Parameters")

    col_left_m, col_right_m = st.columns([5, 2])
    with col_left_m:
        model_file = st.file_uploader(
            label="Upload Model or Parameters",
            type=["pkl", "joblib", "onnx", "h5", "pt", "zip"],
            key="model_file_uploader",
        )

    if model_file is not None:
        last_baseline_name = st.session_state.get("baseline_model_filename")
        if last_baseline_name != model_file.name:
            text_box("Using this model as the baseline model across the dashboard.")
            model_entry = {
                "file": model_file,
                "type": None,
                "loaded_model": None,
                "train_df": None,
                "X_train": None,
                "y_train": None,
                "task_type": None,
                "sp_lime_explainer": None,
                "tabular_lime_explainer": None,
                "shapiq_explainer": None,
                "lime_subpopulation_analyzer": None,
                "global_analysis_results": {},
                "global_analysis_results_meta": {},
                "patterns_results": {},
                "patterns_results_meta": {},
                "local_analysis_results": {},
                "local_analysis_results_meta": {},
                "pax_ts_explainer": None,
            }
            st.session_state.baseline_model = model_entry
            st.session_state.updated_model = None
            st.session_state.baseline_model_filename = model_file.name

    with col_right_m:
        st.write("")
        st.write("")
        text_box("ⓘ Model file will later be loaded by backend code.")
        
    if model_file is not None:
        text_success("Model loaded successfully! You can now configure model related settings.")
    
        # Model type
        st.write("#### Model type")
        model_type = st.radio(
            "Choose model framework",
            ["sklearn", "XGBoost", "LightGBM", "TensorFlow", "PyTorch", "Darts N-BEATS"],
            horizontal=False,
            index=None
        )

        st.session_state.baseline_model["type"] = model_type

        if (
            st.session_state.baseline_model["type"] == "PyTorch"
            and (
                st.session_state.baseline_model.get("loaded_model") is None
                or st.session_state.baseline_model.get("loaded_model_type") != "PyTorch"
                or st.session_state.baseline_model.get("loaded_model_name") != st.session_state.baseline_model["file"].name
            )
        ):
            
            uploaded_file = st.session_state.baseline_model["file"]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as py_tmp:
                py_tmp.write(uploaded_file.getbuffer())
                model_path = py_tmp.name

            device = get_device()
            pyt_model = load_torch_model(model_path, device)
            st.session_state.baseline_model["loaded_model"] = pyt_model
            st.session_state.baseline_model["loaded_model_type"] = "PyTorch"
            st.session_state.baseline_model["loaded_model_name"] = st.session_state.baseline_model["file"].name

        if (
            st.session_state.baseline_model["type"] == "TensorFlow"
            and (
                st.session_state.baseline_model.get("loaded_model") is None
                or st.session_state.baseline_model.get("loaded_model_type") != "TensorFlow"
                or st.session_state.baseline_model.get("loaded_model_name") != st.session_state.baseline_model["file"].name
            )
        ):

            uploaded_file = st.session_state.baseline_model["file"]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tf_tmp:
                tf_tmp.write(uploaded_file.getbuffer())
                tf_model_path = tf_tmp.name

            tf_model = keras.models.load_model(
                tf_model_path,
                compile=False
            )
            st.session_state.baseline_model["loaded_model"] = tf_model
            st.session_state.baseline_model["loaded_model_type"] = "TensorFlow"
            st.session_state.baseline_model["loaded_model_name"] = st.session_state.baseline_model["file"].name

        if (
            st.session_state.baseline_model["type"] == "sklearn"
            and (
                st.session_state.baseline_model.get("loaded_model") is None
                or st.session_state.baseline_model.get("loaded_model_type") != "sklearn"
                or st.session_state.baseline_model.get("loaded_model_name") != st.session_state.baseline_model["file"].name
            )
        ):
            uploaded_file = st.session_state.baseline_model["file"]

            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as sk_tmp:
                sk_tmp.write(uploaded_file.getbuffer())
                model_path = sk_tmp.name

            try:
                sk_model = joblib.load(model_path)
            except Exception:
                # fallback to pickle (some people use it directly)
                with open(model_path, "rb") as f:
                    sk_model = pickle.load(f)

            # Basic validation
            if not hasattr(sk_model, "predict"):
                text_warning("Loaded object does not look like a scikit-learn model.")
            else:
                st.session_state.baseline_model["loaded_model"] = sk_model
                st.session_state.baseline_model["loaded_model_type"] = "sklearn"
                st.session_state.baseline_model["loaded_model_name"] = st.session_state.baseline_model["file"].name
                if is_classifier(sk_model):
                    st.session_state.baseline_model["task_type"] = "classification"
                elif is_regressor(sk_model):
                    st.session_state.baseline_model["task_type"] = "regression"
                else:
                    raise text_warning(f"Could not infer task type for model: {type(sk_model)}")

                text_success(f"Scikit-learn model loaded: {type(sk_model).__name__}")
        
        if (
            st.session_state.baseline_model["type"] == "Darts N-BEATS"
            and (
                st.session_state.baseline_model.get("loaded_model") is None
                or st.session_state.baseline_model.get("loaded_model_type") != "Darts N-BEATS"
                or st.session_state.baseline_model.get("loaded_model_name") != st.session_state.baseline_model["file"].name
            )
        ):
            uploaded_file = st.session_state.baseline_model["file"]
            
            # Create temp directory
            temp_dir = tempfile.mkdtemp()
            
            try:
                # Check if it's a zip file
                if uploaded_file.name.endswith('.zip'):
                    # Extract zip to temp directory
                    zip_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(zip_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    
                    import zipfile
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(temp_dir)
                    
                    # Find the .pkl file
                    pkl_files = [f for f in os.listdir(temp_dir) if f.endswith('.pkl') and not f.endswith('.ckpt')]
                    if not pkl_files:
                        text_warning("No .pkl file found in zip")
                        return
                    model_path = os.path.join(temp_dir, pkl_files[0])
                    
                    # Verify .ckpt exists
                    ckpt_path = model_path + '.ckpt'
                    if not os.path.exists(ckpt_path):
                        text_warning(f"Missing .ckpt file: {ckpt_path}")
                        return
                    
                else:
                    text_warning("Please upload a .zip file containing both .pkl and .pkl.ckpt files")
                    return
                
                device = get_device()
                nb_model = load_nbeats_model(model_path, device)
                
                st.session_state.baseline_model["loaded_model"] = nb_model
                st.session_state.baseline_model["loaded_model_type"] = "Darts N-BEATS"
                st.session_state.baseline_model["loaded_model_name"] = st.session_state.baseline_model["file"].name
                text_success("Darts N-BEATS model loaded successfully")
                
            except Exception as e:
                text_warning(f"Failed to load model: {str(e)}")
                st.exception(e)
            finally:
                # Clean up temp directory
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except:
                    pass

    else:
        text_warning("Upload a model file to configure the model related settings.")
