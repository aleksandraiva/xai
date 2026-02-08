import streamlit as st
import time
import tempfile
import os
import pickle
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from tensorflow import keras
from darts import TimeSeries
from sklearn.base import is_classifier, is_regressor

import components.uploader as uploader
from src.templates import text_box, text_warning, text_success
from src.model_loader_torch import (
    get_device,
    wrap_torch_model,
    load_torch_model,
    load_nbeats_model,
)
from src.model_loader_tf import wrap_model
from src import timeshapexplainer
from src.paxtsexplainer import PaxTSExplainer
from src.comparison_tools import (
    compute_comparison_ts_global,
    compute_comparison_ts_local,
    plot_top_feature_deltas,
    plot_top_timestep_deltas,
    plot_top_feature_deltas_local,
    plot_top_timestep_deltas_local,
    plot_top_cell_deltas_local,
    render_feature_change_summary_local,
    render_feature_change_summary,
    compute_lime_feature_comparison,
    compute_paxts_comparison,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    confusion_matrix,
)

from src.lime_explainer import TabularLimeExplainer
from src.paxtsexplainer import PaxTSExplainer
from src.data_handler import (
    process_input_df_tabular,
    process_input_df_temporal,
    process_input_df_forecasting,
)
from components.result_tracking import store_result, get_result_if_current


def render():

    run_key = "run_compare"
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    col_title, col_actions = st.columns([4, 1], vertical_alignment="center")

    with col_title:
        st.header("Model Comparison")

    with col_actions:
        c_run, c_reset = st.columns(2)
        with c_run:
            if st.button(
                "Run",
                key=f"btn_{run_key}",
                type="primary",
                width='stretch'
            ):
                st.session_state[run_key] = True
        with c_reset:
            if st.button(
                "Reset",
                key=f"btn_reset_{run_key}",
                width='stretch'
            ):
                st.session_state[run_key] = False

    if not st.session_state[run_key]:

        text_box("This tab can compare explanations across different model versions or explainability methods.")
        return
    
    st.markdown("---")
    
    st.write("In this section you can upload a second model and dataset to compare explainability results against the baseline model. Computations of relative changes in attribution values allow to determine if there is a shift in feature contributions between the two models. At the end you can get insights on performance metrics changes as well. Applications of this section are for example having trained two different models and evaluating them on the same test set with respect to contributions, or having only one model but evaluating differences between two distinct data sets.")
    
    methods = st.session_state.get("explain_methods", {})
    if not methods or not any(methods.values()):
        text_warning("Please select an Explainability Method in the Configuration Tab.")
        return

    baseline_model = st.session_state.baseline_model
    if baseline_model["path"] is None:
        text_warning("Please upload a baseline model in the Model & Data Upload sidebar.")
        return

    updated_model = st.session_state.updated_model

    if updated_model is None:
        text_warning("Upload a second model to start the comparison.")
        return

    if (
        updated_model.get("loaded_model") is None
        or updated_model.get("loaded_model_name") != updated_model["file"].name
    ):

        if st.session_state.framework_type == "PyTorch":
            uploaded_file = updated_model["file"]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as py_tmp:
                py_tmp.write(uploaded_file.getbuffer())
                model_path = py_tmp.name

            device = get_device()
            pyt_model = load_torch_model(model_path, device)
            updated_model["loaded_model"] = pyt_model
            updated_model["loaded_model_name"] = updated_model["file"].name

        elif st.session_state.framework_type == "TensorFlow":
            uploaded_file = updated_model["file"]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tf_tmp:
                tf_tmp.write(uploaded_file.getbuffer())
                tf_model_path = tf_tmp.name

            tf_model = keras.models.load_model(tf_model_path, compile=False)
            updated_model["loaded_model"] = tf_model
            updated_model["loaded_model_name"] = updated_model["file"].name

        elif st.session_state.framework_type == "sklearn":
            uploaded_file = updated_model["file"]
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as sk_tmp:
                sk_tmp.write(uploaded_file.getbuffer())
                model_path = sk_tmp.name

            try:
                sk_model = joblib.load(model_path)
            except Exception:
                with open(model_path, "rb") as f:
                    sk_model = pickle.load(f)

            if not hasattr(sk_model, "predict"):
                text_warning("Loaded object does not look like a scikit-learn model.")
            else:
                updated_model["loaded_model"] = sk_model
                updated_model["loaded_model_name"] = updated_model["file"].name
                if is_classifier(sk_model):
                    updated_model["task_type"] = "classification"
                elif is_regressor(sk_model):
                    updated_model["task_type"] = "regression"
                else:
                    text_warning(f"Could not infer task type for model: {type(sk_model)}")

                text_success(f"Scikit-learn model loaded: {type(sk_model).__name__}")

        elif st.session_state.framework_type == "Darts N-BEATS":
            uploaded_file = updated_model["file"]
            temp_dir = tempfile.mkdtemp()
            try:
                if uploaded_file.name.endswith(".zip"):
                    zip_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(zip_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    import zipfile

                    with zipfile.ZipFile(zip_path, "r") as zip_ref:
                        zip_ref.extractall(temp_dir)

                    pkl_files = [
                        f
                        for f in os.listdir(temp_dir)
                        if f.endswith(".pkl") and not f.endswith(".ckpt")
                    ]
                    if not pkl_files:
                        text_warning("No .pkl file found in zip")
                        return
                    model_path = os.path.join(temp_dir, pkl_files[0])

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
                updated_model["loaded_model"] = nb_model
                updated_model["loaded_model_name"] = updated_model["file"].name
                text_success("Darts N-BEATS model loaded successfully")
            except Exception as e:
                text_warning(f"Failed to load model: {str(e)}")
                st.exception(e)
            finally:
                import shutil

                try:
                    shutil.rmtree(temp_dir)
                except:
                    pass

    if (
        st.session_state.updated_data_df is not None
        and st.session_state.data_type is not None
    ):
        if st.session_state.data_type == "Temporal":
            if (
                st.session_state.target_col is None
                or st.session_state.entity_col is None
                or st.session_state.timestamp_col is None
            ):
                text_warning(
                    "Please configure target, entity, and timestamp columns in the Model & Data Upload sidebar."
                )
            else:
                X_eval, y_eval, feature_cols, _ = process_input_df_temporal(
                    st.session_state.updated_data_df,
                    st.session_state.target_col,
                    st.session_state.entity_col,
                    st.session_state.timestamp_col,
                )
                st.session_state.updated_X_test = X_eval
                st.session_state.updated_y_test = y_eval
                updated_model["feature_cols"] = feature_cols

        if st.session_state.data_type == "Forecasting":
            X_eval, y_eval, feature_cols = process_input_df_forecasting(
                st.session_state.updated_data_df
            )
            st.session_state.updated_X_test = TimeSeries.from_values(X_eval)
            st.session_state.updated_y_test = y_eval
            updated_model["feature_cols"] = feature_cols

        if st.session_state.data_type == "Tabular":
            if st.session_state.target_col is None:
                text_warning(
                    "Please configure the target column in the Model & Data Upload sidebar."
                )
            else:
                X_eval, y_eval, feature_cols = process_input_df_tabular(
                    st.session_state.updated_data_df,
                    st.session_state.target_col,
                )
                st.session_state.updated_X_test = X_eval
                st.session_state.updated_y_test = y_eval
                updated_model["feature_cols"] = feature_cols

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

        if (
            updated_model.get("train_df") is not None
            and st.session_state.target_col is not None
        ):
            X_eval, y_eval, _ = process_input_df_tabular(
                updated_model["train_df"],
                st.session_state.target_col,
            )
            updated_model["X_train"] = X_eval
            updated_model["y_train"] = y_eval

    baseline_X_test = st.session_state.X_test
    updated_X_test = st.session_state.updated_X_test
    baseline_feature_cols = st.session_state.feature_cols
    updated_feature_cols = baseline_feature_cols

    if st.session_state.data_type is not None and updated_X_test is None:
        text_warning("Please upload an updated model dataset in the sidebar to run comparisons.")
        return

    if st.session_state.data_type is not None and baseline_X_test is None:
        text_warning(
            "Please upload the baseline dataset in the Model & Data Upload sidebar to run comparisons."
        )
        return

    if (
        baseline_model["path"] is not None
        and updated_model is not None
        and updated_X_test is not None
    ):
        # -----------------Temporal Data Comparison ---------------
        if st.session_state.data_type == "Temporal":

            if st.session_state.explain_methods["TimeSHAP"]:
                st.markdown("---")
                st.subheader("TimeSHAP Explanation Comparison")
                st.write(
                    "This section compares TimeSHAP explanations between the baseline and updated models. First, a quick feedback on how much the explanations have changed, followed by optional detailed tables and plots. You can choose for global or local analysis, which both compute differences (delta values) of the contributions of features and events."
                )

                # ------------------ TimeSHAP Preperation -------------

                # ----------------- For baseline model ----------------
                baseline_plot = get_result_if_current(
                    baseline_model,
                    "global_analysis_results",
                    "TimeSHAP_global_plot",
                )

                f_1 = None
                # ----------------- PyTorch Wrapper -------------
                if st.session_state.framework_type == "PyTorch":

                    device = get_device()
                    f_1 = wrap_torch_model(baseline_model["loaded_model"], device)

                # ----------------- TensorFlow Wrapper -------------
                if st.session_state.framework_type == "TensorFlow":

                    f_1 = wrap_model(baseline_model["loaded_model"], baseline_X_test)

                updated_plot = get_result_if_current(
                    updated_model,
                    "global_analysis_results",
                    "TimeSHAP_global_plot",
                )

                if f_1 is not None:
                    timeshap_explainer_baseline = timeshapexplainer.TimeSHAPExplainer(
                        baseline_model["loaded_model"],
                        st.session_state.X_test[:100],
                        st.session_state.feature_cols,
                    )  # using only first 100 samples for speed, might change later
                    avg = timeshap_explainer_baseline.get_avg_event()

                    pruning_dict = None
                    event_dict = {"rs": 42, "nsamples": 100}
                    feature_dict = {
                        "rs": 42,
                        "nsamples": 100,
                        "feature_names": st.session_state.feature_cols,
                        "top_feats": 10,
                    }

                    # Compute global plot if not already done
                    if baseline_plot is None:
                        with st.spinner(
                            "Calculating global TimeSHAP report of baseline model..."
                        ):
                            _, global_plot = (
                                timeshap_explainer_baseline.get_global_report(
                                    f_1,
                                    st.session_state.X_test[:100],
                                    pruning_dict,
                                    event_dict,
                                    feature_dict,
                                    baseline=avg,
                                )
                            )
                        html = global_plot.to_html()
                        store_result(
                            baseline_model,
                            "global_analysis_results",
                            "TimeSHAP_global_plot",
                            html,
                        )
                        baseline_plot = get_result_if_current(
                            baseline_model,
                            "global_analysis_results",
                            "TimeSHAP_global_plot",
                        )

                # ---------------- For updated model ----------------
                f_2 = None
                # ----------------- PyTorch Wrapper -------------
                if st.session_state.framework_type == "PyTorch":

                    device = get_device()
                    f_2 = wrap_torch_model(updated_model["loaded_model"], device)

                # ----------------- TensorFlow Wrapper -------------
                if st.session_state.framework_type == "TensorFlow":

                    f_2 = wrap_model(updated_model["loaded_model"], updated_X_test)

                # ----------------- Global plot -------------
                if f_2 is not None:

                    timeshap_explainer_updated = timeshapexplainer.TimeSHAPExplainer(
                        updated_model["loaded_model"],
                        updated_X_test[:100],
                        updated_feature_cols,
                    )  # using only first 100 samples for speed, might change later
                    avg_updated = timeshap_explainer_updated.get_avg_event()

                    pruning_dict = None
                    event_dict = {"rs": 42, "nsamples": 100}
                    feature_dict = {
                        "rs": 42,
                        "nsamples": 100,
                        "feature_names": updated_feature_cols,
                        "top_feats": 10,
                    }

                    if updated_plot is None:
                        with st.spinner(
                            "Calculating global TimeSHAP report of updated model..."
                        ):
                            _, global_plot = (
                                timeshap_explainer_updated.get_global_report(
                                    f_2,
                                    updated_X_test[:100],
                                    pruning_dict,
                                    event_dict,
                                    feature_dict,
                                    baseline=avg_updated,
                                )
                            )
                        html = global_plot.to_html()
                        store_result(
                            updated_model,
                            "global_analysis_results",
                            "TimeSHAP_global_plot",
                            html,
                        )

                updated_plot = get_result_if_current(
                    updated_model,
                    "global_analysis_results",
                    "TimeSHAP_global_plot",
                )

                # ----------------- Comparison Tables -------------
                with st.expander("### TimeSHAP Global Comparison", expanded=True):
                    st.write("### Global changes in feature attribution")
                    st.write(
                        "This section compares both if and how the baseline and the updated model explanations differ using TimeSHAP global analysis methods."
                    )
                    if st.session_state.timeshap_comparison_values is None:
                        with st.spinner("Computing explanation delta values…"):
                            tuple_1 = (
                                timeshap_explainer_baseline.get_global_explanations(
                                    f_1,
                                    baseline_X_test[:100],
                                    pruning_dict,
                                    event_dict,
                                    feature_dict,
                                    baseline=avg,
                                    feature_cols=baseline_feature_cols,
                                )
                            )
                            tuple_2 = (
                                timeshap_explainer_updated.get_global_explanations(
                                    f_2,
                                    updated_X_test[:100],
                                    pruning_dict,
                                    event_dict,
                                    feature_dict,
                                    baseline=avg_updated,
                                    feature_cols=updated_feature_cols,
                                )
                            )
                            top_n = len(st.session_state.feature_cols)

                            top_feature_deltas, top_event_deltas = compute_comparison_ts_global(
                                tuple_1[1],
                                tuple_1[2],
                                tuple_2[1],
                                tuple_2[2],
                                top_n=top_n,
                            )
                        st.session_state.timeshap_comparison_values = (
                            top_feature_deltas,
                            top_event_deltas,
                        )

                    top_feature_deltas, top_event_deltas = (
                        st.session_state.timeshap_comparison_values
                    )

                    # Global summary of feature changes (main)
                    significant = render_feature_change_summary(top_feature_deltas)
                    if significant:
                        text_warning("Result: Model feature contributions differ significantly!", big=True)
                    else:
                        text_success("Result: No significant changes in feature contributions detected!", big=True)

                    st.markdown("---")
                    st.write(
                        "For more advanced information please select the following options:"
                    )

                    with st.expander("Show detailed Shapley value delta tables"):
                        st.markdown(
                            "### Tables for global feature & event contribution change values"
                        )
                        st.write(
                            "Here we compute the difference in mean absolute SHAP values between the two models for both features and time steps. The ∆ column indicates the change from the baseline to the updated model. The 10 features and time steps with the largest changes are shown are shown in order."
                        )

                        left_col, right_col = st.columns(2)

                        with left_col:
                            st.markdown("#### Feature contribution changes")
                            st.dataframe(
                                top_feature_deltas.style.format(
                                    {
                                        "Mean absolute SHAP value (Model 1)": "{:.4f}",
                                        "Mean absolute SHAP value (Model 2)": "{:.4f}",
                                        "Change in mean absolute SHAP value": "{:+.4f}",
                                    }
                                ),
                                width='stretch'
                            )

                        with right_col:
                            st.markdown("#### Top time-step contribution changes")
                            st.dataframe(
                                top_event_deltas.style.format(
                                    {
                                        "Mean absolute SHAP value (Model 1)": "{:.4f}",
                                        "Mean absolute SHAP value (Model 2)": "{:.4f}",
                                        "Change in mean absolute SHAP value": "{:+.4f}",
                                    }
                                ),
                                width='stretch'
                            )

                    with st.expander("Show detailed Shapley value delta plots"):

                        st.markdown(
                            "### Plots for global feature & event contribution change values"
                        )
                        st.write(
                            "The following plots visualize the differences in mean absolute SHAP values between the two models for both features and time steps. These visualizations help to identify visually which features and time steps have experienced the most significant changes in their contributions to the model's predictions."
                        )
                        col_left, col_right = st.columns(2)
                        with col_left:
                            st.altair_chart(
                                plot_top_feature_deltas(top_feature_deltas, top_n=10),
                                width='stretch'
                            )
                        with col_right:
                            st.altair_chart(
                                plot_top_timestep_deltas(top_event_deltas, top_n=10),
                                width='stretch'
                            )

                    with st.expander("Show detailed TimeSHAP global reports"):
                        st.markdown("### TimeSHAP Global Explanation Plots")
                        st.write(
                            "The following are the TimeSHAP global explanation plots for both the baseline and updated models. These plots illustrate the average contribution of each feature and at each time step to the model's predictions."
                        )
                        if updated_plot is not None and baseline_plot is not None:
                            col_left, col_right = st.columns(2)
                            with col_left:
                                st.markdown(
                                    "### Baseline Model TimeSHAP Global Explanation"
                                )
                                st.components.v1.html(
                                    baseline_plot, height=400, scrolling=True
                                )
                            with col_right:
                                st.markdown(
                                    "### Updated Model TimeSHAP Global Explanation"
                                )
                                st.components.v1.html(
                                    updated_plot, height=400, scrolling=True
                                )

                # ------------------ Timeshap Local -------------

                with st.expander("### TimeSHAP Local Comparison", expanded=True):

                    st.write("### Local changes in feature attribution")
                    st.write(
                        "This section compares both if and how the baseline and the updated model explanations differ on specific samples from the baseline dataset using TimeSHAP local analysis methods."
                    )
                    # get selected instance
                    if st.session_state.data_df is not None and st.session_state.data_type != "Forecasting":
                        if st.session_state.entity_col is not None:
                            ids_ordered = sorted(
                                st.session_state.data_df[st.session_state.entity_col].unique()
                            )
                            instance_id = st.selectbox("Please select an single instance ID", ids_ordered)

                            instance_idx = ids_ordered.index(instance_id)
                        else:
                            idxs_ordered = st.session_state.data_df.index.tolist()
                            instance_row = st.selectbox(
                                "Select instance row number",
                                list(range(1, len(idxs_ordered) + 1)),
                                key="instance_row_selector_compare",
                            )
                            # Convert chosen row number -> actual index value
                            instance_idx = idxs_ordered[instance_row - 1]

                        if st.session_state.X_test is not None:
                            st.session_state.selected_instance = st.session_state.X_test[
                                instance_idx : instance_idx + 1
                            ]
                        else:
                            text_warning(
                                "Test data not yet processed. Please ensure you have selected the data type and target variable in the Upload tab."
                            )
                            return

                    # Prepare backend for local results for baseline model

                    baseline_plot_local = get_result_if_current(
                        baseline_model,
                        "local_analysis_results",
                        "TimeSHAP_local_plot",
                    )

                    # Prepare backend for local results for updated model
                    # feature_indices = list(range(len(st.session_state.feature_cols)))
                    pruning_dict_loc = {'tol': 0.025}  # tolerance used by pruning algorithm
                    event_dict_loc = {
                        "rs": 42,
                        "nsamples": 32000,
                    }  # 'rs' fixed randomness seed, nsamples controls sampling budget
                    feature_dict_loc = {
                        "rs": 42,
                        "nsamples": 32000,
                        "feature_names": st.session_state.feature_cols,
                        "top_feats": 10,
                    }  # Use feature_names_clean instead of feature_cols
                    cell_dict_loc = {
                        "rs": 42,
                        "nsamples": 32000,
                        "top_x_feats": 10,
                        "top_x_events": 3,
                    }

                    if st.session_state.selected_instance is not None:

                        # compute local TS plot for baseline model (cached)
                        if baseline_plot_local is None:
                            with st.spinner("Calculating local TimeSHAP report of baseline model..."):
                                local_plot_baseline = timeshap_explainer_baseline.get_local_report(
                                    f_1,
                                    st.session_state.selected_instance,
                                    pruning_dict_loc,
                                    event_dict_loc,
                                    feature_dict_loc,
                                    cell_dict=cell_dict_loc,
                                    baseline=avg,
                                )
                            html = local_plot_baseline.to_html()
                            store_result(
                                baseline_model,
                                "local_analysis_results",
                                "TimeSHAP_local_plot",
                                html,
                            )
                            baseline_plot_local = get_result_if_current(
                                baseline_model,
                                "local_analysis_results",
                                "TimeSHAP_local_plot",
                            )

                        # compute local TS plot for updated model (cached)
                        updated_plot_local = get_result_if_current(
                            updated_model,
                            "local_analysis_results",
                            "TimeSHAP_local_plot",
                        )
                        if updated_plot_local is None:
                            with st.spinner("Calculating local TimeSHAP report of updated model..."):
                                local_plot_updated = timeshap_explainer_updated.get_local_report(
                                    f_2,
                                    st.session_state.selected_instance,
                                    pruning_dict_loc,
                                    event_dict_loc,
                                    feature_dict_loc,
                                    cell_dict=cell_dict_loc,
                                    baseline=avg,
                                )
                            html = local_plot_updated.to_html()
                            store_result(
                                updated_model,
                                "local_analysis_results",
                                "TimeSHAP_local_plot",
                                html,
                            )
                            updated_plot_local = get_result_if_current(
                                updated_model,
                                "local_analysis_results",
                                "TimeSHAP_local_plot",
                            )

                        # compute local explanation csv and save them
                        if st.session_state.timeshap_local_comparison_values is None:
                            with st.spinner("Computing explanation delta values…"):
                                # baseline
                                tuple_1_loc = (
                                    timeshap_explainer_baseline.get_local_explanations(
                                        f_1,
                                        st.session_state.selected_instance,
                                        pruning_dict_loc,
                                        event_dict_loc,
                                        feature_dict_loc,
                                        cell_dict_loc,
                                        baseline=avg,
                                    )
                                )

                                coal_1, _, feat_1, cell_1 = tuple_1_loc

                                event_1 = (
                                    cell_1.groupby("Event", as_index=False)["Shapley Value"]
                                    .sum()
                                    .rename(columns={"Event": "t (event index)"})
                                )

                                cell_1 = cell_1.rename(columns={"Event": "t (event index)"})

                                tuple_1_loc = (coal_1, event_1, feat_1, cell_1)

                                # updated
                                tuple_2_loc = (
                                    timeshap_explainer_updated.get_local_explanations(
                                        f_2,
                                        st.session_state.selected_instance,
                                        pruning_dict_loc,
                                        event_dict_loc,
                                        feature_dict_loc,
                                        cell_dict_loc,
                                        baseline=avg,
                                    )
                                )

                                coal_2, _, feat_2, cell_2 = tuple_2_loc

                                event_2 = (
                                    cell_2.groupby("Event", as_index=False)["Shapley Value"]
                                    .sum()
                                    .rename(columns={"Event": "t (event index)"})
                                )

                                cell_2 = cell_2.rename(columns={"Event": "t (event index)"})

                                tuple_2_loc = (coal_2, event_2, feat_2, cell_2)

                                top_n = len(st.session_state.feature_cols)

                                top_feature_deltas_loc, top_event_deltas_loc, top_cell_deltas_loc = compute_comparison_ts_local(
                                    event_df_1=tuple_1_loc[1],
                                    feat_df_1=tuple_1_loc[2],
                                    cell_df_1=tuple_1_loc[3],
                                    event_df_2=tuple_2_loc[1],
                                    feat_df_2=tuple_2_loc[2],
                                    cell_df_2=tuple_2_loc[3],
                                    top_n=top_n,
                                )
                            st.session_state.timeshap_local_comparison_values = (
                                top_feature_deltas_loc,
                                top_event_deltas_loc,
                                top_cell_deltas_loc,
                            )

                        top_feature_deltas_loc, top_event_deltas_loc, top_cell_deltas_loc = (
                            st.session_state.timeshap_local_comparison_values
                        )

                    #------------- Detailed Results of local TimeSHAP -----------------
                    st.markdown("---")
                    st.write(
                        "For more advanced information please select the following options:"
                    )

                    # Local summary of feature changes (main)
                    if st.session_state.selected_instance is not None and st.session_state.timeshap_local_comparison_values is not None:
                        significant_local = render_feature_change_summary_local(top_feature_deltas_loc)
                        if significant_local:
                            text_warning("Result: Local model feature contributions differ significantly!", big=True)
                        else:
                            text_success("Result: No significant local changes in feature contributions detected!", big=True)

                    with st.expander("Show detailed Shapley value delta tables"):
                        st.markdown("### Tables for local feature, time-step & cell contribution change values")
                        st.write(
                            "Here we compute the difference in local SHAP values (signed) between the two models for the selected instance. "
                            "The ∆ column indicates the change from the baseline to the updated model. "
                            "The rows are ranked by absolute delta (largest changes first)."
                        )

                        if st.session_state.timeshap_local_comparison_values is None:
                            text_warning("Local delta values not computed yet. Please select an instance and run the comparison.")
                        else:
                            # Show top-10 in tables for readability
                            feat_tbl = top_feature_deltas_loc.head(10)
                            event_tbl = top_event_deltas_loc.head(10)
                            cell_tbl = top_cell_deltas_loc.head(15) if top_cell_deltas_loc is not None else None

                            left_col, right_col = st.columns(2)

                            with left_col:
                                st.markdown("#### Feature contribution changes (local)")
                                st.dataframe(
                                    feat_tbl.style.format(
                                        {
                                            "SHAP value (Model 1)": "{:+.4f}",
                                            "SHAP value (Model 2)": "{:+.4f}",
                                            "∆": "{:+.4f}",
                                        }
                                    ),
                                    width="stretch",
                                )

                            with right_col:
                                st.markdown("#### Top time-step contribution changes")
                                st.dataframe(
                                    event_tbl.style.format(
                                        {
                                            "SHAP value (Model 1)": "{:+.4f}",
                                            "SHAP value (Model 2)": "{:+.4f}",
                                            "∆": "{:+.4f}",
                                        }
                                    ),
                                    width="stretch",
                                )

                            st.markdown("#### Cell-level contribution changes (Feature × Time step)")
                            if cell_tbl is None:
                                st.info("Cell-level explanations were not computed (cell_dict_loc disabled).")
                            else:
                                st.dataframe(
                                    cell_tbl.style.format(
                                        {
                                            "SHAP value (Model 1)": "{:+.4f}",
                                            "SHAP value (Model 2)": "{:+.4f}",
                                            "∆": "{:+.4f}",
                                        }
                                    ),
                                    width="stretch",
                                )

                    with st.expander("Show detailed TimeSHAP local reports"):
                        st.markdown("---")
                        st.markdown("### TimeSHAP Local Explanation Plots")
                        st.write(
                            "The following are the TimeSHAP local explanation plots for both the baseline and updated models. These plots illustrate the contribution of each feature and at each time step to the model's prediction for the selected instance."
                        )

                        if (
                            updated_plot_local is not None
                            and baseline_plot_local is not None
                            and st.session_state.selected_instance is not None
                        ):
                            col_left, col_right = st.columns(2)
                            with col_left:
                                st.markdown(
                                    "### Baseline Model TimeSHAP Local Explanation"
                                )
                                st.components.v1.html(
                                    baseline_plot_local, height=400, scrolling=True
                                )
                            with col_right:
                                st.markdown(
                                    "### Updated Model TimeSHAP Local Explanation"
                                )
                                st.components.v1.html(
                                    updated_plot_local, height=400, scrolling=True
                                )

                    with st.expander("Show detailed Shapley value delta plots"):
                        st.markdown("### Plots for local feature, time-step & cell contribution change values")
                        st.write(
                            "The following plots visualize the signed local SHAP deltas (updated − baseline) for the selected instance. "
                            "Positive deltas indicate increased positive contribution in the updated model, negative deltas indicate decreased contribution."
                        )

                        if st.session_state.timeshap_local_comparison_values is None:
                            text_warning("Local delta values not computed yet. Please select an instance and run the comparison.")
                        else:

                            col_left, col_right = st.columns(2)
                            with col_left:
                                st.altair_chart(
                                    plot_top_feature_deltas_local(top_feature_deltas_loc, top_n=10),
                                    use_container_width=True,
                                )
                            with col_right:
                                st.altair_chart(
                                    plot_top_timestep_deltas_local(top_event_deltas_loc, top_n=10),
                                    use_container_width=True,
                                )

                            if top_cell_deltas_loc is not None:
                                st.altair_chart(
                                    plot_top_cell_deltas_local(top_cell_deltas_loc, top_n=15),
                                    use_container_width=True,
                                )
                            else:
                                st.info("Cell-level deltas are unavailable (cell_dict_loc disabled or cell output missing).")


                st.markdown("---")

                st.markdown("### Model Performance Comparison")
                st.write("This section computes standard performance metrics of both models and provides insights on changes performance as well as confusion matrices.")

                with st.expander("Expand Model Performance Section"):
                    if (f_1 is not None) and (f_2 is not None):
                        st.write(
                            "Comparing baseline vs updated model on the test set. "
                            "Here, ∆ is computed as (Model 2 − Model 1)."
                        )

                        # --- User controls ---
                        c1, c2, c3 = st.columns([0.34, 0.33, 0.33])
                        with c1:
                            threshold = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
                        with c2:
                            outputs_are_logits = st.checkbox(
                                "Outputs are logits (apply sigmoid)", value=False
                            )
                        with c3:
                            show_confmat = st.checkbox(
                                "Show confusion matrices", value=True
                            )

                        # --- Get raw outputs ---
                        out_1 = f_1(st.session_state.X_test)
                        out_2 = f_2(st.session_state.X_test)
                        y_true = np.asarray(st.session_state.y_test).reshape(-1).astype(int)

                        # --- Helpers ---
                        def sigmoid(x):
                            x = np.asarray(x)
                            return 1.0 / (1.0 + np.exp(-x))

                        def to_pos_scores(raw):
                            """
                            Convert model output to a 1D array of positive-class scores.
                            Supports shapes: (N,), (N,1), (N,2).
                            """
                            p = np.asarray(raw)
                            if p.ndim == 1:
                                s = p
                            elif p.ndim == 2 and p.shape[1] == 1:
                                s = p[:, 0]
                            elif p.ndim == 2 and p.shape[1] == 2:
                                s = p[:, 1]
                            else:
                                # best effort: flatten
                                s = p.reshape(-1)
                            return s

                        s1 = to_pos_scores(out_1)
                        s2 = to_pos_scores(out_2)

                        # If logits: map to probabilities
                        if outputs_are_logits:
                            p1 = sigmoid(s1)
                            p2 = sigmoid(s2)
                        else:
                            p1 = s1
                            p2 = s2

                        # Ensure probabilities are in a safe range for log-loss
                        p1_clip = np.clip(p1, 1e-7, 1 - 1e-7)
                        p2_clip = np.clip(p2, 1e-7, 1 - 1e-7)

                        # Hard predictions using chosen threshold
                        y_pred_1 = (p1 >= threshold).astype(int)
                        y_pred_2 = (p2 >= threshold).astype(int)

                        # --- Metrics ---
                        rows = []

                        def add(metric, v1, v2, higher_is_better=True):
                            delta = v2 - v1
                            rows.append(
                                {
                                    "Metric": metric,
                                    "Model 1": float(v1),
                                    "Model 2": float(v2),
                                    "∆ (Model 2 − Model 1)": float(delta),
                                    "HigherIsBetter": higher_is_better,
                                }
                            )

                        add(
                            "Accuracy",
                            accuracy_score(y_true, y_pred_1),
                            accuracy_score(y_true, y_pred_2),
                            True,
                        )
                        add(
                            "Balanced Accuracy",
                            balanced_accuracy_score(y_true, y_pred_1),
                            balanced_accuracy_score(y_true, y_pred_2),
                            True,
                        )
                        add(
                            "Precision",
                            precision_score(y_true, y_pred_1, zero_division=0),
                            precision_score(y_true, y_pred_2, zero_division=0),
                            True,
                        )
                        add(
                            "Recall",
                            recall_score(y_true, y_pred_1, zero_division=0),
                            recall_score(y_true, y_pred_2, zero_division=0),
                            True,
                        )
                        add(
                            "F1",
                            f1_score(y_true, y_pred_1, zero_division=0),
                            f1_score(y_true, y_pred_2, zero_division=0),
                            True,
                        )

                        # Threshold-independent metrics (use probs)
                        add(
                            "ROC AUC",
                            roc_auc_score(y_true, p1_clip),
                            roc_auc_score(y_true, p2_clip),
                            True,
                        )
                        add(
                            "Average Precision (PR AUC)",
                            average_precision_score(y_true, p1_clip),
                            average_precision_score(y_true, p2_clip),
                            True,
                        )

                        # Loss (lower is better)
                        add(
                            "Log Loss (lower=better)",
                            log_loss(y_true, p1_clip),
                            log_loss(y_true, p2_clip),
                            False,
                        )

                        df = pd.DataFrame(rows)[
                            [
                                "Metric",
                                "Model 1",
                                "Model 2",
                                "∆ (Model 2 − Model 1)",
                                "HigherIsBetter",
                            ]
                        ]

                        def fmt(x):
                            return (
                                "—"
                                if (x is None or (isinstance(x, float) and np.isnan(x)))
                                else f"{x:.4f}"
                            )

                        def fmt_delta(x):
                            if x is None or (isinstance(x, float) and np.isnan(x)):
                                return "—"
                            sign = "+" if x > 0 else ""
                            return f"{sign}{x:.4f}"

                        def style_delta(row):
                            d = row["∆ (Model 2 − Model 1)"]
                            hib = row["HigherIsBetter"]
                            if isinstance(d, float) and np.isnan(d):
                                return ""
                            improved = (d > 0) if hib else (d < 0)
                            return (
                                "color: #2e7d32; font-weight: 700;"
                                if improved
                                else "color: #c62828; font-weight: 700;"
                            )

                        styled = (
                            df.drop(columns=["HigherIsBetter"])
                            .style.format(
                                {
                                    "Model 1": fmt,
                                    "Model 2": fmt,
                                    "∆ (Model 2 − Model 1)": fmt_delta,
                                }
                            )
                            .apply(
                                lambda r: ["", "", "", style_delta(df.loc[r.name])], axis=1
                            )
                        )

                        st.dataframe(styled, use_container_width=True)

                        # Quick headline based on F1
                        f1_row = df[df["Metric"] == "F1"].iloc[0]
                        d_f1 = float(f1_row["∆ (Model 2 − Model 1)"])
                        msg = (
                            "improved"
                            if d_f1 > 0
                            else "decreased" if d_f1 < 0 else "did not change"
                        )
                        st.write(
                            f"Primary metric (F1) {msg}: ∆ = {fmt_delta(d_f1)} at threshold = {threshold:.2f}"
                        )

                        # Confusion matrices (optional)
                        if show_confmat:
                            cm1 = confusion_matrix(y_true, y_pred_1, labels=[0, 1])
                            cm2 = confusion_matrix(y_true, y_pred_2, labels=[0, 1])

                            left, right = st.columns(2)
                            with left:
                                st.markdown("#### Confusion Matrix (Model 1)")
                                st.dataframe(
                                    pd.DataFrame(
                                        cm1,
                                        index=["True 0", "True 1"],
                                        columns=["Pred 0", "Pred 1"],
                                    )
                                )
                            with right:
                                st.markdown("#### Confusion Matrix (Model 2)")
                                st.dataframe(
                                    pd.DataFrame(
                                        cm2,
                                        index=["True 0", "True 1"],
                                        columns=["Pred 0", "Pred 1"],
                                    )
                                )

                            st.markdown("---")
                            st.markdown("#### Compare prediction outcomes across both models")

                            # Only meaningful when both models are evaluated on the exact same samples.
                            def _datasets_identical(a, b) -> bool:
                                if a is None or b is None:
                                    return False
                                try:
                                    # numpy arrays
                                    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                                        return a.shape == b.shape and np.array_equal(a, b)
                                    # pandas
                                    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
                                        return a.shape == b.shape and a.equals(b)
                                    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
                                        return a.shape == b.shape and a.equals(b)
                                except Exception:
                                    return False
                                # Fallback
                                try:
                                    return a == b
                                except Exception:
                                    return False

                            same_data = _datasets_identical(baseline_X_test, updated_X_test)

                            if not same_data:
                                text_box(
                                    "This sample-intersection analysis is available only when the baseline and updated datasets are identical. "
                                    "(Currently they differ, so we cannot match per-sample TP/TN/FP/FN across both models.)"
                                )
                            else:
                                st.write(
                                    "Pick an outcome class for each model. We will list all indices i such that sample i belongs to the chosen class for Model 1 and also to the chosen class for Model 2."
                                )

                                # Build outcome masks for each model
                                y_true_arr = np.asarray(y_true).reshape(-1)
                                y1 = np.asarray(y_pred_1).reshape(-1)
                                y2 = np.asarray(y_pred_2).reshape(-1)

                                masks_1 = {
                                    "TP": (y_true_arr == 1) & (y1 == 1),
                                    "TN": (y_true_arr == 0) & (y1 == 0),
                                    "FP": (y_true_arr == 0) & (y1 == 1),
                                    "FN": (y_true_arr == 1) & (y1 == 0),
                                }
                                masks_2 = {
                                    "TP": (y_true_arr == 1) & (y2 == 1),
                                    "TN": (y_true_arr == 0) & (y2 == 0),
                                    "FP": (y_true_arr == 0) & (y2 == 1),
                                    "FN": (y_true_arr == 1) & (y2 == 0),
                                }

                                c_out1, c_out2, c_limit = st.columns([0.34, 0.34, 0.32])
                                with c_out1:
                                    outcome_1 = st.selectbox(
                                        "Outcome class (Model 1)",
                                        options=["TP", "TN", "FP", "FN"],
                                        index=0,
                                        key="cm_outcome_model1",
                                    )
                                with c_out2:
                                    outcome_2 = st.selectbox(
                                        "Outcome class (Model 2)",
                                        options=["TP", "TN", "FP", "FN"],
                                        index=1,
                                        key="cm_outcome_model2",
                                    )
                                with c_limit:
                                    max_show = st.number_input(
                                        "Max indices to show",
                                        min_value=10,
                                        max_value=5000,
                                        value=200,
                                        step=10,
                                        key="cm_outcome_max_show",
                                    )

                                inter_mask = masks_1[outcome_1] & masks_2[outcome_2]
                                idxs = np.where(inter_mask)[0].astype(int)

                                st.write(
                                    f"Found **{len(idxs)}** samples in the intersection: **Model 1 = {outcome_1}** AND **Model 2 = {outcome_2}**."
                                )

                                if len(idxs) == 0:
                                    text_box("No samples match this combination.")
                                else:
                                    # If we have an entity column, map X_test indices -> Entity IDs
                                    # so users can copy/paste directly into the local TimeSHAP selector.
                                    entity_ids = None
                                    entity_col = st.session_state.get("entity_col")
                                    data_df = st.session_state.get("data_df")

                                    if (
                                        entity_col is not None
                                        and data_df is not None
                                        and isinstance(data_df, pd.DataFrame)
                                        and entity_col in data_df.columns
                                    ):
                                        try:
                                            ids_ordered = sorted(data_df[entity_col].unique())
                                            # Mapping is only safe if 1 sample == 1 entity and ordering matches
                                            if len(ids_ordered) == len(y_true_arr):
                                                entity_ids = [ids_ordered[i] for i in idxs]
                                            else:
                                                entity_ids = None
                                        except Exception:
                                            entity_ids = None

                                    idxs_to_show = idxs[: int(max_show)]

                                    if entity_ids is not None:
                                        entity_ids_to_show = entity_ids[: int(max_show)]
                                        out_df = pd.DataFrame(
                                            {
                                                "Entity ID": entity_ids_to_show,
                                                "X_test index": idxs_to_show,
                                            }
                                        )
                                        st.dataframe(
                                            out_df,
                                            use_container_width=True,
                                            hide_index=True,
                                        )

                                        # Optional: store for later UX improvements
                                        st.session_state["cm_intersection_entity_ids"] = entity_ids
                                        st.session_state["cm_intersection_indices"] = idxs
                                    else:
                                        st.dataframe(
                                            pd.DataFrame({"X_test index": idxs_to_show}),
                                            use_container_width=True,
                                            hide_index=True,
                                        )
                                        st.caption(
                                            "Entity-ID mapping unavailable (e.g., missing entity_col/data_df or length mismatch)."
                                        )

                                    if len(idxs) > len(idxs_to_show):
                                        text_box(
                                            f"Showing the first {len(idxs_to_show)} rows. Increase 'Max indices to show' to display more."
                                        )

        if st.session_state.data_type == "Tabular":
            if st.session_state.explain_methods["LIME Feature Importance"]:
                st.subheader("LIME Global Explanation Comparison")
                st.write(
                    "This section compares global LIME explanations between the baseline and updated models. The charts show the average feature impact magnitude and direction, while the table highlights the biggest shifts in mean absolute LIME values."
                )

                if st.session_state.framework_type != "sklearn":
                    text_warning("LIME currently only supports Scikit-learn models.")
                else:
                    baseline_train = baseline_model.get("X_train")
                    updated_train = updated_model.get("X_train")

                    if baseline_train is None or updated_train is None:
                        text_warning(
                            "Please upload the baseline training set on the 'Configuration' tab and the updated training set in this tab. Both are needed to train LIME."
                        )
                    else:
                        feature_names = baseline_feature_cols
                        baseline_batch = baseline_X_test
                        updated_batch = updated_X_test

                        baseline_explainer = baseline_model.get(
                            "tabular_lime_explainer"
                        )
                        if baseline_explainer is None:
                            baseline_explainer = TabularLimeExplainer(
                                model=baseline_model["loaded_model"],
                                X_data=baseline_train,
                                feature_cols=feature_names,
                                mode=baseline_model["task_type"],
                            )
                            baseline_model["tabular_lime_explainer"] = (
                                baseline_explainer
                            )

                        updated_explainer = updated_model.get("tabular_lime_explainer")
                        if updated_explainer is None:
                            updated_explainer = TabularLimeExplainer(
                                model=updated_model["loaded_model"],
                                X_data=updated_train,
                                feature_cols=feature_names,
                                mode=updated_model["task_type"],
                            )
                            updated_model["tabular_lime_explainer"] = updated_explainer

                        baseline_plot = get_result_if_current(
                            baseline_model,
                            "global_analysis_results",
                            "lime",
                        )
                        baseline_mean_abs = get_result_if_current(
                            baseline_model,
                            "global_analysis_results",
                            "lime_mean_abs",
                        )

                        if baseline_plot is None or baseline_mean_abs is None:
                            with st.spinner(
                                "Generating LIME explanations for baseline model..."
                            ):
                                df_weights = baseline_explainer.explain_batch(
                                    X_batch=baseline_batch,
                                    num_features=len(feature_names),
                                    show_progress=True,
                                )
                            baseline_plot = baseline_explainer.plot_global_importance(
                                df_weights=df_weights,
                                top_n=15,
                            )
                            baseline_mean_abs, _ = (
                                baseline_explainer.get_feature_importance(
                                    df_weights=df_weights
                                )
                            )
                            store_result(
                                baseline_model,
                                "global_analysis_results",
                                "lime",
                                baseline_plot,
                            )
                            store_result(
                                baseline_model,
                                "global_analysis_results",
                                "lime_mean_abs",
                                baseline_mean_abs,
                            )

                        updated_plot = get_result_if_current(
                            updated_model,
                            "global_analysis_results",
                            "lime",
                        )
                        updated_mean_abs = get_result_if_current(
                            updated_model,
                            "global_analysis_results",
                            "lime_mean_abs",
                        )

                        if updated_plot is None or updated_mean_abs is None:
                            with st.spinner(
                                "Generating LIME explanations for updated model..."
                            ):
                                df_weights = updated_explainer.explain_batch(
                                    X_batch=updated_batch,
                                    num_features=len(feature_names),
                                    show_progress=True,
                                )
                            updated_plot = updated_explainer.plot_global_importance(
                                df_weights=df_weights,
                                top_n=15,
                            )
                            updated_mean_abs, _ = (
                                updated_explainer.get_feature_importance(
                                    df_weights=df_weights
                                )
                            )
                            store_result(
                                updated_model,
                                "global_analysis_results",
                                "lime",
                                updated_plot,
                            )
                            store_result(
                                updated_model,
                                "global_analysis_results",
                                "lime_mean_abs",
                                updated_mean_abs,
                            )

                        with st.expander("### LIME Global Explanation Plots", expanded=True):
                            if updated_plot is not None and baseline_plot is not None:
                                col_left, col_right = st.columns(2)
                                with col_left:
                                    st.markdown(
                                        "**Baseline Model LIME Global Explanation**"
                                    )
                                    st.pyplot(baseline_plot)
                                with col_right:
                                    st.markdown("**Updated Model LIME Global Explanation**")
                                    st.pyplot(updated_plot)

                        with st.expander("### LIME Global Explanation Differences", expanded=True):
                            with st.spinner("Computing explanation delta values…"):
                                top_feature_deltas = compute_lime_feature_comparison(
                                    baseline_mean_abs,
                                    updated_mean_abs,
                                    top_n=10,
                                )

                            st.write(
                                "Here we compute the difference in mean absolute LIME values between the two models. The ∆ column indicates the change from the baseline to the updated model. The 10 features with the largest changes are shown in order."
                            )
                            st.markdown("#### Top feature contribution changes")

                            st.dataframe(
                                top_feature_deltas.style.format(
                                    {
                                        "Mean absolute LIME value (Model 1)": "{:.4f}",
                                        "Mean absolute LIME value (Model 2)": "{:.4f}",
                                        "∆": "{:+.4f}",
                                    }
                                ),
                                width='stretch'
                            )

                        st.markdown("---")
                        st.subheader("LIME Local Explanation Comparison")
                        st.write(
                            "This section compares local LIME explanations for the selected instance between the baseline and updated models."
                        )

                        if (
                            st.session_state.data_df is not None
                            and st.session_state.data_type != "Forecasting"
                        ):
                            if st.session_state.entity_col is not None:
                                ids_ordered = sorted(
                                    st.session_state.data_df[
                                        st.session_state.entity_col
                                    ].unique()
                                )
                                instance_id = st.selectbox(
                                    "Please select an single instance ID",
                                    ids_ordered,
                                    key="instance_id_selector_compare_lime",
                                )

                                instance_idx = ids_ordered.index(instance_id)
                            else:
                                idxs_ordered = st.session_state.data_df.index.tolist()
                                instance_row = st.selectbox(
                                    "Select instance row number",
                                    list(range(1, len(idxs_ordered) + 1)),
                                    key="instance_row_selector_compare_lime",
                                )
                                instance_idx = idxs_ordered[instance_row - 1]

                            if st.session_state.X_test is not None:
                                st.session_state.lime_selected_instance_idx = (
                                    instance_idx
                                )
                                st.session_state.lime_selected_instance = (
                                    st.session_state.X_test[
                                        instance_idx : instance_idx + 1
                                    ]
                                )
                            else:
                                text_warning(
                                    "Test data not yet processed. Please ensure you have selected the data type and target variable in the Upload tab."
                                )
                                return

                        if st.session_state.get("lime_selected_instance") is None:
                            text_warning(
                                "Please select an instance in the comparison tab to enable local LIME comparison."
                            )
                        else:
                            instance_idx = st.session_state.get(
                                "lime_selected_instance_idx"
                            )
                            exp_key = f"lime_local_exp_{instance_idx}"
                            mean_abs_key = f"lime_local_mean_abs_{instance_idx}"

                            baseline_local_exp = get_result_if_current(
                                baseline_model,
                                "local_analysis_results",
                                exp_key,
                            )
                            baseline_local_mean_abs = get_result_if_current(
                                baseline_model,
                                "local_analysis_results",
                                mean_abs_key,
                            )

                            if (
                                baseline_local_exp is None
                                or baseline_local_mean_abs is None
                            ):
                                with st.spinner(
                                    "Generating local LIME explanation for baseline model..."
                                ):
                                    baseline_local_exp = (
                                        baseline_explainer.explain_instance(
                                            num_features=len(feature_names),
                                            X_instance=st.session_state.lime_selected_instance[
                                                0
                                            ],
                                        )
                                    )
                                    baseline_local_weights = pd.DataFrame(
                                        [dict(baseline_local_exp.as_list())]
                                    ).fillna(0)
                                    baseline_local_mean_abs, _ = (
                                        baseline_explainer.get_feature_importance(
                                            df_weights=baseline_local_weights
                                        )
                                    )
                                store_result(
                                    baseline_model,
                                    "local_analysis_results",
                                    exp_key,
                                    baseline_local_exp,
                                )
                                store_result(
                                    baseline_model,
                                    "local_analysis_results",
                                    mean_abs_key,
                                    baseline_local_mean_abs,
                                )

                            updated_local_exp = get_result_if_current(
                                updated_model,
                                "local_analysis_results",
                                exp_key,
                            )
                            updated_local_mean_abs = get_result_if_current(
                                updated_model,
                                "local_analysis_results",
                                mean_abs_key,
                            )

                            if (
                                updated_local_exp is None
                                or updated_local_mean_abs is None
                            ):
                                with st.spinner(
                                    "Generating local LIME explanation for updated model..."
                                ):
                                    updated_local_exp = (
                                        updated_explainer.explain_instance(
                                            num_features=len(feature_names),
                                            X_instance=st.session_state.lime_selected_instance[
                                                0
                                            ],
                                        )
                                    )
                                    updated_local_weights = pd.DataFrame(
                                        [dict(updated_local_exp.as_list())]
                                    ).fillna(0)
                                    updated_local_mean_abs, _ = (
                                        updated_explainer.get_feature_importance(
                                            df_weights=updated_local_weights
                                        )
                                    )
                                store_result(
                                    updated_model,
                                    "local_analysis_results",
                                    exp_key,
                                    updated_local_exp,
                                )
                                store_result(
                                    updated_model,
                                    "local_analysis_results",
                                    mean_abs_key,
                                    updated_local_mean_abs,
                                )

                            with st.expander("### LIME Local Delta Table", expanded=True):
                                st.markdown(
                                    "#### Table for local feature contribution changes"
                                )
                                top_feature_deltas_local = (
                                    compute_lime_feature_comparison(
                                        baseline_local_mean_abs,
                                        updated_local_mean_abs,
                                        top_n=10,
                                    )
                                )
                                st.dataframe(
                                    top_feature_deltas_local.style.format(
                                        {
                                            "Mean absolute LIME value (Model 1)": "{:.4f}",
                                            "Mean absolute LIME value (Model 2)": "{:.4f}",
                                            "∆": "{:+.4f}",
                                        }
                                    ),
                                    width='stretch'
                                )

                            with st.expander("### LIME Local Explanation Plots", expanded=True):
                                st.write(
                                    "The following are the LIME local explanation plots for both the baseline and updated models."
                                )
                                if (
                                    baseline_local_exp is not None
                                    and updated_local_exp is not None
                                ):
                                    col_left, col_right = st.columns(2)
                                    with col_left:
                                        st.markdown(
                                            "**Baseline Model LIME Local Explanation**"
                                        )
                                        st.pyplot(
                                            baseline_explainer.plot_instance_explanation(
                                                exp_object=baseline_local_exp
                                            )
                                        )
                                    with col_right:
                                        st.markdown(
                                            "**Updated Model LIME Local Explanation**"
                                        )
                                        st.pyplot(
                                            updated_explainer.plot_instance_explanation(
                                                exp_object=updated_local_exp
                                            )
                                        )

        if st.session_state.data_type == "Forecasting":
            st.subheader("PAX-TS Explanation Comparison")
            st.write(
                "This section compares global PAX-TS explanations between the baseline and updated models."
            )

            # Initialize explainers outside the comparison block
            scaler = st.session_state.scaler_path
            
            # Create or retrieve explainers
            if "pax_ts_explainer_baseline" not in st.session_state:
                with st.spinner("Initializing baseline PAX-TS explainer..."):
                    st.session_state.pax_ts_explainer_baseline = PaxTSExplainer(
                        model=baseline_model["loaded_model"],
                        data=baseline_X_test[:100],
                        scaler=scaler,
                    )
            
            if "pax_ts_explainer_updated" not in st.session_state:
                with st.spinner("Initializing updated PAX-TS explainer..."):
                    st.session_state.pax_ts_explainer_updated = PaxTSExplainer(
                        model=updated_model["loaded_model"],
                        data=updated_X_test[:100],
                        scaler=scaler,
                    )
            
            pax_ts_explainer_1 = st.session_state.pax_ts_explainer_baseline
            pax_ts_explainer_2 = st.session_state.pax_ts_explainer_updated

            if st.session_state.paxts_comparison_values is None:
                with st.spinner("Computing explanation delta values…"):
                    #tuple_1 = pax_ts_explainer_1.get_rel_change_ratio()
                    #tuple_2 = pax_ts_explainer_2.get_rel_change_ratio()

                    # Use PAX-TS comparison function
                    top_feature_deltas, top_event_deltas = compute_paxts_comparison(
                        pax_ts_explainer_1,
                        pax_ts_explainer_2,
                        feature_names=baseline_feature_cols,
                        top_n=10,
                    )

                st.session_state.paxts_comparison_values = (
                    top_feature_deltas,
                    top_event_deltas,
                )

            top_feature_deltas, top_event_deltas = (
                st.session_state.paxts_comparison_values
            )

            significant = render_feature_change_summary(top_feature_deltas)
            if significant:
                text_warning("Result: Model feature contributions differ significantly!",big=True)
            else:
                text_success("Result: No significant changes in feature contributions detected!",big=True)

            st.write(
                "For more advanced information please select the following options:"
            )

            with st.expander("Show detailed change ratio value delta tables"):
                st.markdown("---")
                st.markdown(
                    "### Tables for global feature & event contribution change values"
                )
                st.write(
                    "Here we compute the difference in mean absolute change ratio values between the two models for both features and time steps. The ∆ column indicates the change from the baseline to the updated model. The 10 features and time steps with the largest changes are shown are shown in order."
                )

                left_col, right_col = st.columns(2)

                with left_col:
                    st.markdown("#### Feature contribution changes")
                    st.dataframe(
                        top_feature_deltas.style.format(
                            {
                                "Mean absolute change ratio value (Model 1)": "{:.4f}",
                                "Mean absolute change ratio value (Model 2)": "{:.4f}",
                                "Change in mean absolute change ratio value": "{:+.4f}",
                            }
                        ),
                        width='stretch'
                    )

                with right_col:
                    st.markdown("#### Top time-step contribution changes")
                    st.dataframe(
                        top_event_deltas.style.format(
                            {
                                "Mean absolute change ratio value (Model 1)": "{:.4f}",
                                "Mean absolute change ratio value (Model 2)": "{:.4f}",
                                "Change in mean absolute change ratio value": "{:+.4f}",
                            }
                        ),
                        width='stretch'
                    )
            # Show plots
            with st.expander("Show detailed reports"):

                st.markdown(
                    "### Plots for global feature & event contribution change values"
                )
                st.write(
                    "The following plots visualize the differences in mean absolute change ratio values between the two models for both features and time steps. These visualizations help to identify visually which features and time steps have experienced the most significant changes in their contributions to the model's predictions."
                )
                col_left, col_right = st.columns(2)
                with col_left:
                    st.altair_chart(
                        plot_top_feature_deltas(
                            top_feature_deltas, top_n=10, mode="feature importances"
                        ),
                        width='stretch'
                    )
                with col_right:
                    st.altair_chart(
                        plot_top_timestep_deltas(
                            top_event_deltas, top_n=10, mode="timestep importances"
                        ),
                        width='stretch'
                    )
            with st.expander("Show detailed change ratio value delta plots"):

                st.markdown("### PAX-TS Global Explanation Plots")
                st.write(
                    "The following are the PAX-TS global explanation plots for both the baseline and updated models. These plots illustrate how past timesteps influenced the prediction of future timesteps."
                )
                if pax_ts_explainer_1 is not None and pax_ts_explainer_2 is not None:
                    plot_1 = pax_ts_explainer_1.get_change_ratios_heatmap_channels()
                    plot_2 = pax_ts_explainer_2.get_change_ratios_heatmap_channels()
                    col_left, col_right = st.columns(2)
                    with col_left:
                        st.markdown("### Baseline Model PAX-TS Global Explanation")
                        st.pyplot(
                            plot_1,
                            clear_figure=True,
                            width='stretch'
                        )
                    with col_right:
                        st.markdown("### Updated Model PAX-TS Global Explanation")
                        st.pyplot(
                            plot_2,
                            clear_figure=True,
                            width='stretch'
                        )
                    st.write(
                    "These plots illustrate how features (channels) influenced the prediction of future timesteps."
                )
                    # Use subset for faster computation
                    subset_size = min(100, len(baseline_X_test))
                    X_subset_baseline = baseline_X_test[:subset_size]    
                    X_subset_updated = updated_X_test[:subset_size]
                    plot_3 = pax_ts_explainer_1.get_multivariate_graph_plot(data=baseline_X_test[:96])
                    plot_4 = pax_ts_explainer_2.get_multivariate_graph_plot(data=updated_X_test[:96])
                    col_left, col_right = st.columns(2)
                    with col_left:
                        st.markdown("### Baseline Model PAX-TS Feature Interaction")
                        st.pyplot(
                            plot_3,
                            clear_figure=True,
                            width='stretch'
                        )
                    with col_right:
                        st.markdown("### Updated Model PAX-TS Feature Interaction")
                        st.pyplot(
                            plot_4,
                            clear_figure=True,
                            width='stretch'
                        )
