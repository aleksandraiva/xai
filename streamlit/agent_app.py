import streamlit as st
import os
import joblib
import pandas as pd
from langchain_core.messages import HumanMessage

import sys

# Local imports
from src_agent.model_wrapper import ModelWrapper
from src_agent.state import set_active_wrapper, get_active_wrapper
from src_agent.agents import build_agent_graph
from src.templates import text_box, text_warning, text_success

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


def format_message_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        full_text = ""
        for block in content:
            if isinstance(block, dict) and "text" in block:
                full_text += block["text"] + "\n"
            else:
                full_text += str(block)
        return full_text
    return str(content)


@st.cache_resource(show_spinner=False)
def load_resources(
    csv_path,
    active_data_path,
    active_y,
    train_data_path,
    model_path,
    scaler_path,
    encoder_path,
    framework,
    task_type,
    feature_start_idx=0,
):
    # 1. Feature Names from csv
    if csv_path and os.path.exists(csv_path):
        df_raw = pd.read_csv(csv_path, sep=",")

        # Remove label column from feature names if it exists
        all_columns = df_raw.columns.tolist()
        if active_y and active_y in all_columns:
            # Exclude the label column from feature names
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

    # 3. Active Data
    active_data = process_data(active_data_path)

    # Extract labels BEFORE dropping (if DataFrame and label exists)
    y_data = None
    if (
        isinstance(active_data, pd.DataFrame)
        and active_y
        and active_y in active_data.columns
    ):
        y_data = active_data[active_y].values
        active_data = active_data.drop(columns=[active_y])
        
    if feature_names is None and isinstance(active_data, pd.DataFrame):
        feature_names = active_data.columns.tolist()

    # 4. Background Data (Training Set)
    if active_data_path == train_data_path:
        background_data = active_data
    else:
        background_data = process_data(train_data_path)
        # Remove label from background data too
        if (
            isinstance(background_data, pd.DataFrame)
            and active_y
            and active_y in background_data.columns
        ):
            background_data = background_data.drop(columns=[active_y])

    # 5. Model
    if framework == "Darts N-BEATS":
        try:
            import tempfile
            from darts.models import NBEATSModel

            # Check if it's a zip file
            if model_path.endswith(".zip"):
                # Create temp directory
                temp_dir = tempfile.mkdtemp()

                import zipfile

                with zipfile.ZipFile(model_path, "r") as zip_ref:
                    zip_ref.extractall(temp_dir)

                # Find the .pkl file (not .ckpt)
                pkl_files = [
                    f
                    for f in os.listdir(temp_dir)
                    if f.endswith(".pkl") and not f.endswith(".pkl.ckpt")
                ]
                if not pkl_files:
                    text_warning("No .pkl file found in zip")
                    return None

                extracted_model_path = os.path.join(temp_dir, pkl_files[0])

                # Verify .ckpt exists
                ckpt_path = extracted_model_path + ".ckpt"
                if not os.path.exists(ckpt_path):
                    text_warning(f"Missing .ckpt file: {ckpt_path}")
                    return None

                # Load the Darts model
                model = NBEATSModel.load(extracted_model_path)

            else:
                # Direct path to .pkl file
                if not model_path.endswith(".pkl"):
                    text_warning(
                        "Please provide a .pkl file or .zip containing model files"
                    )
                    return None

                # Verify .ckpt exists
                ckpt_path = model_path + ".ckpt"
                if not os.path.exists(ckpt_path):
                    text_warning(f"Missing .ckpt file: {ckpt_path}")
                    return None

                model = NBEATSModel.load(model_path)

            model._fit_called = True
            
            if model.model is None:
                text_warning(
                    "Internal PyTorch Lightning model is None after loading. "
                    "The model file may be corrupted or saved incorrectly. "
                    "Please re-save the model using model.save('path/to/model.pkl')"
                )
                return None

            
            if hasattr(model.model, 'parameters'):
                device = next(model.model.parameters()).device
                print(f"Model is on device: {device}")

        except Exception as e:
            text_warning(f"Failed to load Darts N-BEATS model: {str(e)}")
            st.exception(e)
            return None
    elif model_path.endswith(".h5") or model_path.endswith(".keras"):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            print("Loaded Keras .h5 model successfully.")
        except Exception as e:
            st.error(f"Failed to load Keras model: {e}")
            return None
    else:
        model = joblib.load(model_path)

    # 6. Wrapper Init
    wrapper = ModelWrapper(
        model=model,
        data=active_data,
        background_data=background_data,
        y_data=y_data,
        feature_names=feature_names,
        framework=framework,
        mode=task_type.lower(),  # Passes "regression" or "classification"
        scaler=scaler,  # New: Pass scaler for inverse transform
        encoder=encoder,  # New: Pass encoder for categorical decoding
    )
    return wrapper


@st.cache_resource(show_spinner=False)
def load_resources_from_session(
    task_type=None,
    scaler=None,
    encoder=None,
    feature_start_idx=0,
):
    model_entry = st.session_state.get("baseline_model")
    if not model_entry:
        text_warning("Please upload a baseline model in the Model & Data Upload sidebar.")
        return None

    model = model_entry.get("loaded_model")
    if model is None:
        text_warning("The uploaded model is not loaded yet. Please choose a supported framework.")
        return None

    framework = st.session_state.framework_type or "sklearn"

    if task_type is None:
        if st.session_state.get("data_type") == "Forecasting":
            task_type = "Forecasting"
        else:
            inferred = model_entry.get("task_type")
            if inferred in {"classification", "regression"}:
                task_type = inferred.capitalize()

    if task_type is None:
        text_warning("Please select a prediction task for the agent.")
        return None

    if scaler is None:
        scaler = st.session_state.get("agent_scaler")
    if encoder is None:
        encoder = st.session_state.get("agent_encoder")

    active_data = st.session_state.get("X_test")
    if active_data is None:
        active_data = st.session_state.get("data_df")

    if active_data is None:
        text_warning("Please upload a dataset in the Model & Data Upload sidebar.")
        return None

    y_data = st.session_state.get("y_test")
    feature_names = st.session_state.get("feature_cols")
    if feature_names is None and isinstance(active_data, pd.DataFrame):
        feature_names = active_data.columns.tolist()[feature_start_idx:]

    wrapper = ModelWrapper(
        model=model,
        data=active_data,
        background_data=active_data,
        y_data=y_data,
        feature_names=feature_names,
        framework=framework,
        mode=task_type.lower(),
        scaler=scaler,
        encoder=encoder,
    )
    return wrapper


@st.cache_resource(show_spinner=False)
def process_data(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File not found: {data_path}")

    if data_path.endswith(".csv"):
        return pd.read_csv(data_path)
    elif data_path.endswith(".joblib"):
        return joblib.load(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")


def ensure_session_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "agent_ready" not in st.session_state:
        st.session_state.agent_ready = False


def render_sidebar(show_header: bool = True):
    ensure_session_state()

    if show_header:
        st.header("⚙️ Configuration")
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

        framework_type = st.selectbox(
            "Framework",
            [
                "sklearn",
                "PyTorch",
                "LightGBM",
                "Tensorflow",
                "XGBoost",
                "Darts N-BEATS",
            ],
        )

    # --- TAB 2: DATA & MODEL PATHS ---
    with tab_data:
        st.subheader("Datasets")
        dataset_choice = st.radio(
            "Active Dataset", ["Test Set", "Training Set"], horizontal=True
        )

        # Paths for Test Data
        with st.expander("Test Set Paths", expanded=(dataset_choice == "Test Set")):
            default_test_data = ""
            test_data_path = st.text_input("Test Data (X)", value=default_test_data)

            # Get column names for dropdown - only if path is provided
            test_columns = []
            selected_y_col = None

            if test_data_path:  # Only process if user entered a path
                try:
                    test_data = process_data(test_data_path)
                    if isinstance(test_data, pd.DataFrame):
                        test_columns = test_data.columns.tolist()
                    elif hasattr(test_data, "shape"):  # numpy array or similar
                        test_columns = [
                            f"Column_{i}" for i in range(test_data.shape[1])
                        ]
                except Exception as e:
                    text_warning(f"Processing Data failed: {e}")

            # Dropdown with column names
            if test_columns and model_task != "Forecasting":
                selected_y_col = st.selectbox("Test Label (y)", options=test_columns)
            elif (
                test_data_path
            ):  # Show text input only if path exists but columns couldn't be extracted
                selected_y_col = st.text_input("Test Label (y)", value="")

        # Paths for Train Data
        with st.expander("Training Set Paths (Required)", expanded=True):
            default_train_data = None
            train_data_path = st.text_input("Train Data (X)", value=default_train_data)

        st.subheader("Model")
        default_model = None
        model_path = st.text_input("Model Path", value=default_model)

    # --- TAB 3: METADATA (SCALER / ENCODER) ---
    with tab_meta:
        st.subheader("Interpretability Helpers")
        st.markdown(
            """
            <div style="
                width: 100%;
                box-sizing: border-box;
                border-left: 0.4rem solid var(--primary-color);
                background-color: rgba(251, 84, 9, 0.08);
                padding: 0.75rem 1rem;
                border-radius: 0.25rem;
                margin-bottom: 1rem;
            ">
                Load these to see real values instead of scaled ones.
            </div>
            """,
            unsafe_allow_html=True,
        )

        default_csv = None
        csv_path = st.text_input("Feature Names CSV", value=default_csv)

        # New Inputs for Scaler and Encoder
        scaler_path = st.text_input("Scaler Path (.joblib or .pkl)", value="")
        encoder_path = st.text_input("Encoder/Decoder Path (.joblib)", value="")

    st.markdown("---")

    if st.button("🚀 Initialize Agent", type="primary"):
        if not api_key:
            text_warning("API Key required.")
        else:
            try:
                active_data = (
                    test_data_path if dataset_choice == "Test Set" else train_data_path
                )
                active_y = selected_y_col if dataset_choice == "Test Set" else None

                with st.spinner(f"Loading {model_task} System..."):
                    # Pass all new parameters to the loader
                    wrapper = load_resources(
                        csv_path,
                        active_data,
                        active_y,
                        train_data_path,
                        model_path,
                        scaler_path,  # <--- New
                        encoder_path,  # <--- New
                        framework_type,
                        model_task,  # <--- New
                    )
                    set_active_wrapper(wrapper)
                    st.session_state.agent_graph = build_agent_graph(api_key)
                    st.session_state.agent_ready = True
                    st.session_state.chat_history = []
                    text_success(f"System Ready! ({model_task} Mode)")
            except Exception as e:
                text_warning(f"Load Failed: {e}")


def render_main():
    ensure_session_state()
    # --- CHAT INTERFACE ---
    if st.session_state.agent_ready:
        for msg in st.session_state.chat_history:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            st.chat_message(role).markdown(format_message_content(msg.content))

        if prompt := st.chat_input("Ask about a sample..."):
            st.session_state.chat_history.append(HumanMessage(content=prompt))
            st.chat_message("user").markdown(prompt)
            with st.chat_message("assistant"):
                container = st.empty()
                container.markdown("🧠 *Analyzing...*")
                try:
                    response = st.session_state.agent_graph.invoke(
                        {"messages": st.session_state.chat_history}
                    )
                    final_msg = response["messages"][-1]
                    container.markdown(format_message_content(final_msg.content))
                    st.session_state.chat_history.append(final_msg)
                except Exception as e:
                    container.error(f"Agent Error: {e}")

                wrapper = get_active_wrapper()
                if wrapper and wrapper.last_fairness_figure:
                    st.markdown("### 📊 Visualization")
                    st.pyplot(wrapper.last_fairness_figure)
                    wrapper.last_fairness_figure = None
    else:
        st.markdown(
            """
            <div style="
                width: 100%;
                box-sizing: border-box;
                border-left: 0.4rem solid var(--primary-color);
                background-color: rgba(251, 84, 9, 0.08);
                padding: 0.75rem 1rem;
                border-radius: 0.25rem;
                margin-bottom: 1rem;
            ">
                👈 Please configure and initialize the agent in the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render():
    print("CWD:", os.getcwd())
    print("sys.path[0]:", sys.path[0])
    print("sys.path:", sys.path[:5])
    st.title("🤖 Explainable AI Agent (Talk-to-Model)")
    with st.sidebar:
        render_sidebar(show_header=True)
    render_main()


if __name__ == "__main__":
    st.set_page_config(page_title="XAI Agent", layout="wide")
    render()
