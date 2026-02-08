import streamlit as st
import components.uploader as uploader
import joblib
import pandas as pd
import os
import hashlib
from src.data_handler import (
    process_input_df_forecasting,
    process_input_df_temporal,
    process_input_df_tabular,
)
from src.model_loader_torch import (
    get_device,
    load_nbeats_model,
    load_torch_model,
    wrap_torch_model,
)
from sklearn.base import is_classifier, is_regressor
from darts import TimeSeries
from tensorflow import keras
import pickle
import tempfile

from src_agent.model_wrapper import ModelWrapper
from src_agent.state import set_active_wrapper, get_active_wrapper
from src_agent.agents import build_agent_graph
from src.templates import text_box, text_warning, text_success


@st.cache_resource(show_spinner=False)
def process_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File not found: {data_path}")

    if data_path.endswith(".csv"):
        return pd.read_csv(data_path)
    #    elif data_path.endswith(".joblib"):
    #        return joblib.load(data_path)
    elif data_path.endswith(".parquet"):
        return pd.read_parquet(data_path)
    elif data_path.endswith(".xlsx"):
        return pd.read_excel(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")


@st.cache_resource(show_spinner=False)
def load_resources(
    csv_path,
    _active_data_preprocessed,  # <--- ADD UNDERSCORE HERE
    active_y,
    train_data_path,
    _loaded_model,              # <--- ADD UNDERSCORE HERE
    scaler_path,
    encoder_path,
    framework,
    task_type,
    feature_start_idx=0,
):
    print("DEBUG: Inside load_resources") # Watch your terminal for this!
    
    # 1. Feature Names from csv
    if csv_path and os.path.exists(csv_path):
        df_raw = pd.read_csv(csv_path, sep=",")
        all_columns = df_raw.columns.tolist()
        if active_y and active_y in all_columns:
            feature_names = [col for col in all_columns if col != active_y]
        else:
            feature_names = df_raw.columns[feature_start_idx:].tolist()
    else:
        feature_names = None

    # 2. Load Optional Scaler/Encoder
    scaler = None
    if scaler_path and os.path.exists(scaler_path):
        try:
            scaler = joblib.load(scaler_path)
        except:
            pass

    encoder = None
    if encoder_path and os.path.exists(encoder_path):
        try:
            encoder = joblib.load(encoder_path)
        except:
            pass

    # 3. Active Data (Use the underscore argument)
    # We do NOT process it again. We assume it was passed in already processed.
    active_data = _active_data_preprocessed 
    
    # Get y_data/feature_names from session state since we can't extract them easily here
    y_data = st.session_state.get("y_test")
    if feature_names is None:
        feature_names = st.session_state.get("feature_cols")
    
    # 4. Background Data 
    # Use cache_data if possible for this, or just load it.
    print("DEBUG: Loading background data...")
    background_df = process_data(train_data_path)
    
    # Depending on your process_input_df logic, you might need to process this:
    if task_type == "Forecasting":
        background_data, _, _ = process_input_df_forecasting(background_df)
    elif task_type == "Regression" or task_type == "Classification":
        # Check if temporal or tabular
        if st.session_state.get("data_type") == "Temporal":
             # This is risky if session state vars are missing, but assuming consistency:
             background_data, _, _, _ = process_input_df_temporal(
                background_df, 
                st.session_state.target_col, 
                st.session_state.entity_col, 
                st.session_state.timestamp_col
             )
        else:
             background_data, _, _ = process_input_df_tabular(background_df, st.session_state.target_col)

    # 5. Model
    model = _loaded_model 
    print(f"DEBUG: Model type is {type(model)}")

    # --- CRITICAL FIX: DOWNSAMPLE BACKGROUND DATA ---
    # SHAP/LIME cannot handle 35k background samples. We limit it to 100.
    if len(background_data) > 100:
        print(f"DEBUG: Downsampling background data from {len(background_data)} to 100 samples.")
        
        if isinstance(background_data, pd.DataFrame):
            # Random sampling for DataFrames
            background_data_small = background_data.sample(n=100, random_state=42)
        else:
            # Slicing for NumPy arrays / TimeSeries objects
            # Assuming first dimension is samples
            import numpy as np
            indices = np.random.choice(len(background_data), 100, replace=False)
            if hasattr(background_data, 'isel'): # Darts TimeSeries
                 # For Darts, we might just take the last 100 or slicing depending on type
                 # But usually Darts explainers handle their own background.
                 # If this is a numpy array:
                 background_data_small = background_data[indices]
            else:
                 background_data_small = background_data[indices]
    else:
        background_data_small = background_data
    # -----------------------------------------------

    print("DEBUG: Initializing ModelWrapper...")
    # 6. Wrapper Init
    wrapper = ModelWrapper(
        model=model,
        data=active_data,
        background_data=background_data_small,
        y_data=y_data,
        feature_names=feature_names,
        framework=framework,
        mode=task_type.lower(),
        scaler=scaler,
        encoder=encoder,
    )
    print("DEBUG: Wrapper initialized successfully.")
    return wrapper


def create_temp_path(uploaded_file, prefix: str = "upload"):
    """Save an uploaded Streamlit file to a session-stable temp path and return it."""
    if uploaded_file is None:
        return None

    # One temp dir per session
    if "_session_tmpdir" not in st.session_state:
        st.session_state["_session_tmpdir"] = tempfile.mkdtemp(prefix="xai_dash_")

    tmpdir = st.session_state["_session_tmpdir"]

    # Content-hash to avoid overwriting and to keep caching stable
    data = uploaded_file.getvalue()
    digest = hashlib.md5(data).hexdigest()
    safe_name = os.path.basename(uploaded_file.name)

    out_path = os.path.join(tmpdir, f"{prefix}__{digest}__{safe_name}")
    if not os.path.exists(out_path):
        with open(out_path, "wb") as f:
            f.write(data)

    return out_path


def render():
    if st.session_state.selected_mode == "Agentic AI":
        api_key = st.text_input("Google API Key", type="password")

    # Create Tabs for cleaner UI
    tab_usecase, tab_data, tab_meta = st.tabs(["Use Case", "Data & Model", "Metadata"])

    # --- TAB 1: USE CASE & FRAMEWORK ---
    with tab_usecase:
        st.subheader("Model Context")
        # The user selects the specific task type here
        model_task = st.radio(
            "Task Type",
            ["Regression", "Classification", "Forecasting"],
            index=None,
            help="Select 'Regression' for continuous values (e.g. prices) or 'Classification' for categories. Use Forecasting for when predicting multiple timesteps. ",
        )

        st.session_state.model_task = model_task

        if model_task in ["Regression", "Classification"]:
            st.subheader("Data Type")
            st.session_state.data_type = st.radio(
                "Data type",
                ["Tabular", "Temporal"],
                horizontal=False,
                index=None,
                label_visibility="collapsed",
            )
        elif model_task == "Forecasting":
            st.session_state.data_type = "Forecasting"
        st.subheader("Framework")
        framework_type = st.selectbox(
            "Framework",
            [
                "sklearn",
                "PyTorch",
                "TensorFlow",  # was Tensorflow before with small f
                "XGBoost",
                "Darts N-BEATS",
            ],
            label_visibility="collapsed",
        )

        st.session_state.framework_type = framework_type

        if st.session_state.selected_mode != "Agentic AI":

            st.subheader("Explaination Method")
            if st.session_state.data_type == "Temporal":
                st.session_state.explain_methods = {
                    "TimeSHAP": False,
                    "Integrated Gradients": False,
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

            for method_name in st.session_state.explain_methods:
                st.session_state.explain_methods[method_name] = st.checkbox(
                    method_name,
                    value=st.session_state.explain_methods[method_name],
                    key=f"explain_method_checkbox__{method_name}",
                )

    # --- TAB 2: DATA & MODEL PATHS ---
    with tab_data:

        st.subheader("Datasets for Baseline Model")
        dataset_choice = st.radio(
            "Active Dataset", ["Test Set", "Training Set"], horizontal=True
        )
        st.session_state.dataset_choice = dataset_choice

        # Paths for Test Data
        with st.expander("Test Set", expanded=(dataset_choice == "Test Set")):
            test_data_file = st.file_uploader(
                label=" ",
                type=["csv", "parquet", "xlsx"],
                key="test_data_uploader",
                label_visibility="hidden",
            )
            test_data_path = create_temp_path(test_data_file, prefix="test_data")

            # Get column names for dropdown - only if path is provided
            test_columns = []
            selected_y_col = None
            test_data = None

            if test_data_path:  # Only process if user entered a path
                try:
                    test_data = process_data(test_data_path)
                    print("Test loaded: ", test_data.shape)
                    test_columns = test_data.columns.tolist()

                except Exception as e:
                    text_warning(f"Processing Data failed: {e}")

            if dataset_choice == "Test Set":
                # Dropdown with column names
                if test_columns and model_task != "Forecasting":
                    selected_y_col = st.selectbox(
                        "Test Label Column", options=test_columns
                    )
                    st.session_state.target_col = selected_y_col
                elif (
                    test_data_path
                ):  # Show text input only if path exists but columns couldn't be extracted
                    selected_y_col = ""

                st.session_state.data_df = test_data
                try:
                    result = process_input_df(st.session_state.data_df)
                except Exception as e:                        
                    result = None
                if result is not None:
                    X_eval, y_eval, feature_cols = result
                    st.session_state.feature_cols = feature_cols
                    st.session_state.X_test = X_eval
                    st.session_state.y_test = y_eval

        if st.session_state.data_type == "Temporal":
            with st.expander("Temporal Data Configuration", expanded=True):
                # Timestamp column (only really important if Temporal)
                df = st.session_state.data_df
                if df is not None:
                    cols = list(df.columns)
                    default_ts_index = (
                        cols.index(st.session_state.timestamp_col)
                        if st.session_state.timestamp_col in cols
                        else 0
                    )
                    timestamp_col = st.selectbox(
                        "Timestamp Column",
                        cols,
                        index=default_ts_index,
                    )
                    st.session_state.timestamp_col = timestamp_col

                    default_ent_index = (
                        cols.index(st.session_state.entity_col)
                        if st.session_state.entity_col in cols
                        else 0
                    )
                    entity_col = st.selectbox(
                        "Entity / Sequence ID Column",
                        cols,
                        index=default_ent_index,
                    )
                    st.session_state.entity_col = entity_col

                    st.session_state.padding = st.number_input("Padding value")

        # Paths for Train Data
        if (
            st.session_state.data_type == "Tabular"
            or st.session_state.data_type == "Temporal"
            or (
                st.session_state.data_type == "Forecasting"
                and dataset_choice == "Training Set"
            )
        ):
            with st.expander("Training Set", expanded=True):
                train_data_file = st.file_uploader(
                    label=" ",
                    type=["csv", "parquet", "xlsx"],
                    key="train_data_uploader",
                    label_visibility="hidden",
                )
                train_data_path = create_temp_path(train_data_file, prefix="train_data")

                # Get column names for dropdown - only if path is provided
                train_columns = []
                selected_y_col = None
                train_data = None

                if train_data_path:  # Only process if user entered a path
                    try:
                        train_data = process_data(train_data_path)
                        train_columns = train_data.columns.tolist()
                    except Exception as e:
                        text_warning(f"Processing Data failed: {e}")
                try:
                    result = process_input_df(train_data)
                except Exception as e:
                    result = None

                if result is not None:
                    X_train, y_train, feature_cols = result
                    st.session_state.baseline_model["X_train"] = X_train
                    st.session_state.baseline_model["y_train"] = y_train

                if dataset_choice == "Training Set":
                    # Dropdown with column names
                    if train_columns and model_task != "Forecasting":
                        selected_y_col = st.selectbox(
                            "Train Label (y)", options=train_columns
                        )
                        st.session_state.target_col = selected_y_col
                    elif (
                        train_data_path
                    ):  # Show text input only if path exists but columns couldn't be extracted
                        selected_y_col = st.text_input("Train Label (y)", value="")

                    if (
                        train_data is not None
                    ):
                        st.session_state.data_df = train_data
                        st.session_state.feature_cols = feature_cols
                        st.session_state.X_test = X_train
                        st.session_state.y_test = y_train
        else:
            st.session_state.baseline_model["X_train"] = None
            st.session_state.baseline_model["y_train"] = None

        st.subheader("Baseline Model")

        MODEL_FILE_TYPES = {
            "sklearn": ["pkl", "joblib"],
            "PyTorch": ["pt", "pth"],
            "LightGBM": ["txt", "lgb", "pkl", "joblib"],
            "TensorFlow": ["h5"],
            "XGBoost": ["json", "bin", "ubj", "pkl", "joblib"],
            "Darts N-BEATS": ["zip"],
        }

        allowed_types = MODEL_FILE_TYPES.get(
            st.session_state.framework_type, ["pkl", "joblib", "h5", "zip"]
        )

        model_file = st.file_uploader(
            label=" ",
            type=allowed_types,
            key="model_file_uploader",
            label_visibility="hidden",
        )

        model_path = create_temp_path(model_file, prefix="model_file")

        
        if model_path is not None:
            last_path = st.session_state.get("last_baseline_model_path")

            if last_path != model_path:
                text_box(
                        "Using this model as the baseline model across the dashboard."
                    )
                st.session_state.updated_model = None
                st.session_state.last_baseline_model_path = model_path

            load_model_from_path(model_path)
        if st.session_state.selected_mode != "Agentic AI":
            st.markdown("---")
            st.subheader("Updated Model")
            with st.expander("Upload updated Model for Comparison", expanded=False):

                updated_model_file = st.file_uploader(
                    label=" ",
                    type=allowed_types,
                    key="updated_model_file_uploader",
                    label_visibility="hidden",
                )

                if updated_model_file is not None:
                    last_updated_name = st.session_state.get("updated_model_filename")
                    if last_updated_name != updated_model_file.name:
                        st.session_state.updated_model = {
                            "file": updated_model_file,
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
                        st.session_state.updated_model_filename = (
                            updated_model_file.name
                        )
            st.subheader("Updated Dataset")
            with st.expander("Upload updated Dataset for Comparison", expanded=False):

                uploader.dataset_uploader_to_object(
                    get_df=lambda: st.session_state.get("updated_data_df"),
                    set_df=lambda df: st.session_state.__setitem__(
                        "updated_data_df", df
                    ),
                    uploader_key="updated_data_file_uploader",
                    label="Please upload the updated dataset to compare against the baseline dataset from your device.",
                    help_text="Upload the same raw rows as the baseline dataset (same target, feature columns, IDs, timestamps if applicable), but with the updated model's preprocessing (preprocessed with its scaler).",
                    label_visibility="collapsed",
                )

        if st.session_state.data_type == "Tabular" and any(
            st.session_state.explain_methods.get(m, False)
            for m in [
                "LIME Feature Importance",
                "LIME Subpopulation Analysis",
                "SP-LIME",
                "SHAP",
                "Model Reasoning Map",
            ]
        ):
            st.subheader("Updated Training Dataset")
            with st.expander(
                "Upload updated Training Dataset for Comparison", expanded=False
            ):

                st.subheader("Updated Model Training Dataset")
                uploader.dataset_uploader_to_object(
                    get_df=lambda: st.session_state.updated_model.get("train_df"),
                    set_df=lambda df: st.session_state.updated_model.__setitem__(
                        "train_df", df
                    ),
                    uploader_key="updated_train_df_uploader",
                    label="Upload Training Dataset for Updated Model",
                    # info_text="ⓘ Used to train explainers (e.g. LIME, SP-LIME, SHAP) for the updated model.",
                    label_visibility="collapsed",
                )

    # --- TAB 3: METADATA (SCALER / ENCODER) ---
    with tab_meta:
        st.subheader("Interpretability Helpers")
        text_box("Load these to see real values instead of scaled ones.")

        csv_file = st.file_uploader(
            label="Feature Names CSV",
            type=["csv"],
            key="csv_file_uploader",
        )
        csv_path = create_temp_path(csv_file, prefix="csv_file")

        # New Inputs for Scaler and Encoder

        scaler_file = st.file_uploader(
            label="Scaler File",
            type=["joblib", "pkl"],
            key="scaler_file_uploader",
        )
        scaler_path = create_temp_path(scaler_file, prefix="scaler_file")
        st.session_state.scaler_path = scaler_path

        # Load scaler into session state for global access (Ethics Tab)
        if scaler_file is not None:
            try:
                scaler_obj = joblib.load(scaler_path)
                st.session_state["global_scaler"] = scaler_obj
            except Exception:
                pass

        encoder_file = st.file_uploader(
            label="Encoder/Decoder File",
            type=["joblib"],
            key="encoder_file_uploader",
        )
        encoder_path = create_temp_path(encoder_file, prefix="encoder_file")

        # Load encoders into session state for global access (Ethics Tab)
        if encoder_file is not None:
            try:
                encoder_obj = joblib.load(encoder_path)
                # If it's a dict, set it as "encoders"
                if isinstance(encoder_obj, dict):
                    st.session_state["encoders"] = encoder_obj
            except Exception:
                pass

    st.markdown("---")

    if st.session_state.selected_mode == "Agentic AI":

        if st.button("🚀 Initialize Agent", type="primary"):
            if not api_key:
                text_warning("API Key required.")
            else:
                try:
                    active_data = (
                        test_data_path
                        if dataset_choice == "Test Set"
                        else train_data_path
                    )
                    active_y = selected_y_col if dataset_choice == "Test Set" else None

                    with st.spinner(f"Loading {model_task} System..."):
                        wrapper = load_resources(
                            csv_path=csv_path,
                            _active_data_preprocessed=st.session_state.X_test,  # Note the key name change!
                            active_y=active_y,
                            train_data_path=train_data_path,
                            _loaded_model=st.session_state.baseline_model["loaded_model"], # Note the key name change!
                            scaler_path=scaler_path,
                            encoder_path=encoder_path,
                            framework=framework_type,
                            task_type=model_task,
                        )
                        set_active_wrapper(wrapper)
                        st.session_state.agent_graph = build_agent_graph(api_key)
                        st.session_state.agent_ready = True
                        st.session_state.chat_history = []
                        text_success(f"System Ready! ({model_task} Mode)")
                except Exception as e:
                    text_warning(f"Load Failed: {str(e)}")
                    st.error(f"Exception type: {type(e).__name__}")
                    import traceback
                    st.code(traceback.format_exc())


def process_input_df(df):
    if (
        st.session_state.data_type == "Temporal"
        and df is not None
        and st.session_state.target_col is not None
        and st.session_state.entity_col is not None
        and st.session_state.timestamp_col is not None
        and st.session_state.padding is not None
    ):

        X_eval, y_eval, feature_cols, id = process_input_df_temporal(
            df,
            st.session_state.target_col,
            st.session_state.entity_col,
            st.session_state.timestamp_col,
        )

        return X_eval, y_eval, feature_cols

    elif st.session_state.data_type == "Forecasting" and df is not None:

        X_eval, y_eval, feature_cols = process_input_df_forecasting(df)

        return TimeSeries.from_values(X_eval), y_eval, feature_cols

    elif (
        st.session_state.data_type == "Tabular"
        and df is not None
        and st.session_state.target_col is not None
    ):

        X_eval, y_eval, feature_cols = process_input_df_tabular(
            df, st.session_state.target_col
        )

        return X_eval, y_eval, feature_cols


def load_model_from_path(model_path):
    if (
        st.session_state.baseline_model.get("loaded_model") is None
        or st.session_state.baseline_model.get("path") != model_path
        or st.session_state.baseline_model.get("framework")
        != st.session_state.framework_type
    ):

        if st.session_state.framework_type == "PyTorch":
            device = get_device()
            pyt_model = load_torch_model(model_path, device)
            st.session_state.baseline_model["loaded_model"] = pyt_model
            st.session_state.baseline_model["path"] = model_path
            st.session_state.baseline_model["framework"] = (
                st.session_state.framework_type
            )

        if st.session_state.framework_type == "TensorFlow":
            tf_model = keras.models.load_model(model_path, compile=False)
            st.session_state.baseline_model["loaded_model"] = tf_model
            st.session_state.baseline_model["path"] = model_path
            st.session_state.baseline_model["framework"] = (
                st.session_state.framework_type
            )

        if (
            st.session_state.framework_type == "sklearn"
            or st.session_state.framework_type == "XGBoost"
        ):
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
                st.session_state.baseline_model["path"] = model_path
                st.session_state.baseline_model["framework"] = (
                    st.session_state.framework_type
                )
                if is_classifier(sk_model):
                    st.session_state.baseline_model["task_type"] = "classification"
                elif is_regressor(sk_model):
                    st.session_state.baseline_model["task_type"] = "regression"
                else:
                    raise text_warning(
                        f"Could not infer task type for model: {type(sk_model)}"
                    )

                text_success(f"Scikit-learn model loaded: {type(sk_model).__name__}")

        if st.session_state.framework_type == "Darts N-BEATS":

            try:
                # Check if it's a zip file
                if model_path.endswith(".zip"):
                    # Create temp directory
                    temp_dir = tempfile.mkdtemp()

                    import zipfile

                    with zipfile.ZipFile(model_path, "r") as zip_ref:
                        zip_ref.extractall(temp_dir)

                    # Find the .pkl file
                    pkl_files = [
                        f
                        for f in os.listdir(temp_dir)
                        if f.endswith(".pkl") and not f.endswith(".ckpt")
                    ]
                    if not pkl_files:
                        text_warning("No .pkl file found in zip")
                        return
                    model_path = os.path.join(temp_dir, pkl_files[0])

                    # Verify .ckpt exists
                    ckpt_path = model_path + ".ckpt"
                    if not os.path.exists(ckpt_path):
                        text_warning(f"Missing .ckpt file: {ckpt_path}")
                        return

                else:
                    text_warning(
                        "Please upload a .zip file containing both .pkl and .pkl.ckpt files"
                    )
                    return

                device = get_device()
                nb_model = load_nbeats_model(model_path, device)

                st.session_state.baseline_model["loaded_model"] = nb_model
                st.session_state.baseline_model["path"] = model_path
                st.session_state.baseline_model["framework"] = (
                    st.session_state.framework_type
                )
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
    return st.session_state.baseline_model["loaded_model"]
