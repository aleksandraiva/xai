from colour import Color
import streamlit as st
import sys
from pathlib import Path
import base64
import importlib

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import tabs.about
import tabs.compare
import tabs.ethics
import tabs.global_exp
import tabs.local_exp
import tabs.patterns

import components.sidebar

import shapiq.plot._config


@st.cache_data(show_spinner=False)
def _load_png_base64(path: str) -> str:
    """Load a local PNG and return a base64 data URI string."""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def render_app_header(title: str):
    logo_src = _load_png_base64("data/logo.png")

    st.markdown(
        f"""
        <div style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 0.25rem 0 0.75rem 0;
            width: 100%;
        ">
          <h1 style="margin: 0; padding: 0; text-align: left;">{title}</h1>
          <img src="{logo_src}" style="
              width: 100px;
              height: auto;
              border-radius: 0 !important;
              display: block;
          "/>
        </div>
        """,
        unsafe_allow_html=True,
    )


def my_custom_color(value):
    if value >= 0:
        return "#FB5409"
    return "#888888"


# shapiq.plot._config.get_color = my_custom_color
shapiq.plot._config.RED = Color("#FB5409")  # orange
shapiq.plot._config.BLUE = Color("#888888")  # gray
import shapiq

importlib.reload(shapiq.plot.si_graph)
importlib.reload(shapiq.plot.upset)
# ----------------------------------------------------
# Page config

st.set_page_config(
    page_title="Explainable, Agentic & Ethical AI Dashboard",
    layout="wide",
)

# ----------------------------------------------------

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

# Session state helpers

if "data_df" not in st.session_state:
    st.session_state.data_df = None

if "updated_data_df" not in st.session_state:
    st.session_state.updated_data_df = None

if "X_test" not in st.session_state:  # added for now
    st.session_state.X_test = None

if "updated_X_test" not in st.session_state:
    st.session_state.updated_X_test = None

if "y_test" not in st.session_state:  # added for now
    st.session_state.y_test = None

if "updated_y_test" not in st.session_state:
    st.session_state.updated_y_test = None

if "feature_cols" not in st.session_state:  # added for now
    st.session_state.feature_cols = None

if "target_col" not in st.session_state:
    st.session_state.target_col = None

if "timestamp_col" not in st.session_state:
    st.session_state.timestamp_col = None

if "entity_col" not in st.session_state:
    st.session_state.entity_col = None

if "data_type" not in st.session_state:
    st.session_state.data_type = None

if "explain_methods" not in st.session_state:
    st.session_state.explain_methods = {}

if "padding" not in st.session_state:
    st.session_state.padding = None

if "selected_instance" not in st.session_state:
    st.session_state.selected_instance = None

if "baseline_model" not in st.session_state:
    st.session_state.baseline_model = {
        "path": None,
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

if "updated_model" not in st.session_state:
    st.session_state.updated_model = None

if "timeshap_comparison_values" not in st.session_state:
    st.session_state.timeshap_comparison_values = None

if "timeshap_local_comparison_values" not in st.session_state:
    st.session_state.timeshap_local_comparison_values = None

if "paxts_comparison_values" not in st.session_state:
    st.session_state.paxts_comparison_values = None

if "app_mode" not in st.session_state:
    st.session_state.app_mode = "Explainable AI"

if "dataset_choice" not in st.session_state:
    st.session_state.dataset_choice = "Test Set"

if "model_task" not in st.session_state:
    st.session_state.model_task = None

if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = None

if "framework_type" not in st.session_state:
    st.session_state.framework_type = None

# ----------------------------------------------------
# Sidebar: mode selection + upload panel (always visible)

with st.sidebar:
    st.header("⚙️ Configuration")
    st.session_state.selected_mode = st.radio(
        "App Mode",
        ["Explainable AI", "Agentic AI", "Ethical AI"],
        key="app_mode",
    )

    components.sidebar.render()

# ----------------------------------------------------
# Main content

if st.session_state.selected_mode == "Explainable AI":
    render_app_header("Explainable AI Dashboard")

    (
        tab_about,
        tab_global,
        tab_patterns,
        tab_local,
        tab_compare,
    ) = st.tabs(
        [
            "About",
            "Global Explainability",
            "Patterns",
            "Local Explainability",
            "Model Comparison",
        ]
    )

    with tab_about:
        tabs.about.render()

    with tab_global:
        tabs.global_exp.render()

    with tab_patterns:
        tabs.patterns.render()

    with tab_local:
        tabs.local_exp.render()

    with tab_compare:
        tabs.compare.render()

elif st.session_state.selected_mode == "Agentic AI":
    import agent_app as agent_app

    render_app_header("Explainable AI Agent (Talk-to-Model)")
    agent_app.render_main()

else:
    render_app_header("Ethical AI Dashboard")
    tabs.ethics.render()
