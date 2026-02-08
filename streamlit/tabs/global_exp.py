import streamlit as st
import sys
import numpy as np
from pathlib import Path

project_root = (
    Path(__file__).resolve().parents[2]
)  # is there a better way to add the src files?
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.model_loader_torch import (
    get_device,
    wrap_torch_model,
)
from src.model_loader_tf import wrap_model
from src.integrated_gradients import compute_ig_importance_global
from src.lime_explainer import TabularLimeExplainer
from src.shapiqexplainer import ShapIQExplainer
from src import timeshapexplainer
from src.paxtsexplainer import PaxTSExplainer
from components.result_tracking import store_result, get_result_if_current
from src.templates import text_warning, text_box, text_success


def render():
    # st.header("Global Explainability")
    run_key = "run_global"
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    col_title, col_actions = st.columns([4, 1], vertical_alignment="center")

    with col_title:
        st.header("Global Explainability")

    with col_actions:
        c_run, c_reset = st.columns(2)
        with c_run:
            if st.button(
                "Run",
                key=f"btn_{run_key}",
                type="primary",
                width="stretch",
            ):
                st.session_state[run_key] = True
        with c_reset:
            if st.button(
                "Reset",
                key=f"btn_reset_{run_key}",
                width="stretch",
            ):
                st.session_state[run_key] = False

    if not st.session_state[run_key]:

        st.markdown(
            f"""
            <div style="
                border-left: 0.4rem solid var(--primary-color);
                background-color: rgba(251, 84, 9, 0.08);
                padding: 0.75rem 1rem;
                border-radius: 0.25rem;
                margin-bottom: 1rem;
            ">
                Here you can generate global explanations (e.g., global SHAP, feature importances, TimeSHAP global patterns).
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    model_entry = st.session_state.baseline_model
    if model_entry is None:
        text_warning("Please upload a baseline model in the Model & Data Upload sidebar.")
        return
    st.markdown("---")

    if model_entry is not None and st.session_state[run_key]:

        # --------- Temporal -------------

        if st.session_state.data_type == "Temporal":

            # ----------------- TimeSHAP Global -------------
            if st.session_state.explain_methods["TimeSHAP"]:
                st.subheader("TimeSHAP Global Explanations")
                st.write(
                    "This shows the result of the global analysis using TimeSHAP, providing information on averaged shapley values over time as well as over features."
                )

                global_plot = get_result_if_current(
                    model_entry,
                    "global_analysis_results",
                    "TimeSHAP_global_plot",
                )
                if global_plot is not None:
                    st.components.v1.html(global_plot, height=400, scrolling=True)
                else:

                    f = None
                    # ----------------- PyTorch Wrapper -------------
                    if st.session_state.framework_type == "PyTorch":
                        if not hasattr(model_entry["loaded_model"], "eval"):
                            text_warning(f"Selected framework is 'PyTorch', but the loaded model {type(model_entry['loaded_model'])} does not seem to be a PyTorch model (missing .eval()). please check your framework selection.")
                        else:
                            device = get_device()
                            f = wrap_torch_model(
                                model_entry["loaded_model"],
                                device,
                            )

                    # ----------------- TensorFlow Wrapper -------------
                    if st.session_state.framework_type == "TensorFlow":

                        f = wrap_model(
                            model_entry["loaded_model"],
                            st.session_state.X_test,
                        )

                    # ----------------- Global plot -------------
                    if f is not None:

                        timeshap_explainer_global = timeshapexplainer.TimeSHAPExplainer(
                            model_entry["loaded_model"],
                            st.session_state.X_test[:100],
                            st.session_state.feature_cols,
                        )  # using only first 100 samples for speed, might change later
                        avg = timeshap_explainer_global.get_avg_event()

                        pruning_dict = None
                        event_dict = {"rs": 42, "nsamples": 100}
                        feature_dict = {
                            "rs": 42,
                            "nsamples": 100,
                            "feature_names": st.session_state.feature_cols,
                            "top_feats": 10,
                        }
                        with st.spinner("Calculating global TimeSHAP report..."):
                            _, global_plot = (
                                timeshap_explainer_global.get_global_report(
                                    f,
                                    st.session_state.X_test[:100],
                                    pruning_dict,
                                    event_dict,
                                    feature_dict,
                                    baseline=avg,
                                )
                            )
                        html = global_plot.to_html()
                        store_result(
                            model_entry,
                            "global_analysis_results",
                            "TimeSHAP_global_plot",
                            html,
                        )
                        st.components.v1.html(
                            html, height=400, scrolling=True
                        )  # worked only with html for me, othw. the plot won't show :/

                    else:
                        text_warning(
                            "Integrated Gradients currently only supports PyTorch models."
                        )

            # ----------------- Integrated Gradients Global (Aggregation) -------------
            if st.session_state.explain_methods["Integrated Gradients"]:
                st.subheader("Global Integrated Gradients (Aggregated)")
                st.write(
                    "This chart shows the mean absolute importance of each feature, aggregated over a subset of the test data."
                )

                fig = get_result_if_current(
                    model_entry,
                    "global_analysis_results",
                    "integrated_gradients",
                )
                if fig is not None:
                    st.pyplot(fig)

                else:
                    if st.session_state.framework_type == "PyTorch":

                        model = model_entry["loaded_model"]
                        
                        if not hasattr(model, "eval"):
                             text_warning(f"Selected framework is 'PyTorch', but the loaded model {type(model)} does not seem to be a PyTorch model (missing .eval()). please check your framework selection.")
                        
                        else:
                            device = get_device()
                            
                            # Prepare data subset
                            # User requested ENTIRE TRAINING set
                            X_batch = st.session_state.X_test
                            # X_batch is numpy array (N, T, F). xai.py handles conversion to tensor internally.

                            with st.spinner(
                                "Calculating global importance via Integrated Gradients..."
                            ):
                                _, _, _, fig = compute_ig_importance_global(
                                    model,
                                    X_batch,
                                    feature_cols=st.session_state.feature_cols,
                                    target=0,
                                    n_steps=50,
                                    top_k=20,
                                    device=device,
                                )
                            store_result(
                                model_entry,
                                "global_analysis_results",
                                "integrated_gradients",
                                fig,
                            )
                            st.pyplot(fig)
                    else:
                        text_warning(
                            "Integrated Gradients currently only supports PyTorch models."
                        )

        elif st.session_state.data_type == "Tabular":

            # ----------------- LIME Global -------------
            if st.session_state.explain_methods["LIME Feature Importance"]:
                st.subheader("LIME Global Feature impact")
                st.write(
                    "On average, which features have the biggest impact (left chart), and what is their typical direction(right chart)?"
                )

                fig_global = get_result_if_current(
                    model_entry,
                    "global_analysis_results",
                    "lime",
                )
                if fig_global is not None:
                    st.pyplot(fig_global)

                else:

                    if st.session_state.framework_type == "sklearn":

                        model = model_entry["loaded_model"]
                        X_train_scaled = model_entry["X_train"]
                        feature_names = st.session_state.feature_cols
                        task_type = model_entry["task_type"]
                        X_batch = st.session_state.X_test

                        if X_train_scaled is not None:

                            if model_entry["tabular_lime_explainer"] is None:

                                lime_explainer = TabularLimeExplainer(
                                    model=model,
                                    X_data=X_train_scaled,
                                    feature_cols=feature_names,
                                    mode=task_type,
                                )

                                model_entry["tabular_lime_explainer"] = lime_explainer

                            if model_entry["tabular_lime_explainer"] is not None:
                                lime_explainer = model_entry["tabular_lime_explainer"]

                                with st.spinner(f"Generating LIME explanations..."):
                                    # The explain_batch method uses the internal X_data (X_train_scaled)
                                    df_weights_sample = lime_explainer.explain_batch(
                                        X_batch=X_batch,
                                        num_features=len(feature_names),
                                        show_progress=True,
                                    )

                                # 1. Plot Global Importance (Magnitude and Direction)
                                fig_global = lime_explainer.plot_global_importance(
                                    df_weights=df_weights_sample, top_n=15
                                )

                                st.pyplot(fig_global)

                                store_result(
                                    model_entry,
                                    "global_analysis_results",
                                    "lime",
                                    fig_global,
                                )

                        else:
                            text_warning(
                                "Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the LIME explainer."
                            )
                    else:
                        text_warning("LIME currently only supports Scikit-learn models.")

            # ----------------- SHAPIQ Global -------------
            if st.session_state.explain_methods["SHAP"]:
                st.subheader("SHAPIQ Global Feature impact")
                st.write(
                    "On average, which feature interactions have the biggest impact (left chart), and how do features interact on average  (right chart)?"
                )

                shap_result = get_result_if_current(
                    model_entry,
                    "global_analysis_results",
                    "shap",
                )
                if shap_result is not None:
                    upset_global = shap_result["upset"]
                    si_global = shap_result["si"]

                    col1, col2 = st.columns(2)
                    with col1:
                        st.pyplot(upset_global, width="stretch")
                    with col2:
                        st.pyplot(si_global, width="stretch")

                else:

                    if st.session_state.framework_type in [
                        "sklearn",
                        "XGBoost",
                        "PyTorch",
                        "LightGBM",
                    ]:

                        model = model_entry["loaded_model"]
                        X_train_scaled = model_entry["X_train"]
                        feature_names = st.session_state.feature_cols
                        task_type = model_entry["task_type"]
                        X_batch = st.session_state.X_test

                        # Use subset for faster computation
                        subset_size = min(100, len(X_batch))
                        X_subset = X_batch[:subset_size]

                        if X_train_scaled is not None:

                            if model_entry["shapiq_explainer"] is None:

                                with st.spinner(f"Fitting SHAPIQ explainer..."):

                                    shapiq_explainer = ShapIQExplainer(
                                        model=model,
                                        background_data=X_train_scaled,
                                        max_order=3,
                                    )

                                model_entry["shapiq_explainer"] = shapiq_explainer

                            if model_entry["shapiq_explainer"] is not None:
                                shapiq_explainer = model_entry["shapiq_explainer"]

                                with st.spinner(f"Generating SHAPIQ explanations..."):
                                    # The explain_batch method uses the internal X_data (X_train_scaled)
                                    global_explanation = (
                                        shapiq_explainer.explain_global(
                                            data=X_subset, n_jobs=None
                                        )
                                    )

                                aggr_explanation = (
                                    shapiq_explainer.aggregate_interaction_values(
                                        global_explanation
                                    )
                                )
                                # from shapiq import InteractionValues
                                # aggr_explanation=InteractionValues.load("C:/Users/isabe/OneDrive/Dokumente/Uni/LMU/Semester 9/TUM/xai-pwc-dil/data/kaggle/creditcard/aggregated_interaction_values.json")
                                
                                # 1. Plot Global Importance (Magnitude and Direction)
                                upset_plot = aggr_explanation.plot_upset(
                                    feature_names=feature_names,
                                    all_features=False,
                                    color_matrix=True,
                                    show=False,
                                )

                                si_plot, _ = aggr_explanation.plot_si_graph(
                                    feature_names=feature_names, show=False
                                )

                                col1, col2 = st.columns(2)
                                with col1:
                                    st.pyplot(
                                        upset_plot, width="stretch"
                                    )
                                with col2:
                                    st.pyplot(
                                        si_plot, width="stretch"
                                    )

                                store_result(
                                    model_entry,
                                    "global_analysis_results",
                                    "shap",
                                    {"upset": upset_plot, "si": si_plot},
                                )

                        else:
                            text_warning(
                                "Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the SHAPIQ explainer."
                            )
                    else:
                        text_warning(
                            "SHAPIQ here currently only supports Scikit-learn, XGBoost, and PyTorch models."
                        )

        elif st.session_state.data_type == "Forecasting":
            # ------------PAX-TS---------------------------------
            if st.session_state.explain_methods["PaxTS"]:
                st.subheader("PAX-TS Global Explanations")
                st.write(
                    "This shows the result of the global analysis using PAX-TS, providing information on feature and timestep importances."
                )

                pax_ts_plot = get_result_if_current(
                    model_entry,
                    "global_analysis_results",
                    "pax_ts",
                )
                if pax_ts_plot is not None:
                    plot_timesteps = pax_ts_plot["pax_ts_timesteps"]
                    plot_heatmap = pax_ts_plot["pax_ts_heatmap"]
                    col1, col2 = st.columns(2)
                    with col1:
                        st.pyplot(plot_timesteps, clear_figure=True, width="stretch")
                    with col2:
                        st.pyplot(plot_heatmap, clear_figure=True, width="stretch")

                else:

                    if st.session_state.framework_type in ["Darts N-BEATS"]:

                        st.subheader("PAX-TS Global Feature and Timestep impact")
                        # st.write("Right: On average, which timesteps have the biggest impact?")

                        model = model_entry["loaded_model"]
                        X_test_scaled = st.session_state.X_test
                        feature_names = st.session_state.feature_cols
                        task_type = model_entry["task_type"]
                        scaler = st.session_state.scaler_path

                        if X_test_scaled is not None and model is not None:

                            if model_entry["pax_ts_explainer"] is None:
                                print("X_test_scaled:", X_test_scaled.shape)

                                pax_ts_explainer = PaxTSExplainer(
                                    model=model,
                                    data=X_test_scaled,
                                    scaler=scaler,
                                )

                                model_entry["pax_ts_explainer"] = pax_ts_explainer

                            if model_entry["pax_ts_explainer"] is not None:
                                pax_ts_explainer = model_entry["pax_ts_explainer"]
                                with st.spinner(f"Creating PAX-TS plots..."):
                                    # 1. Plot Global Importance (Magnitude and Direction)
                                    plot_timesteps = (
                                        pax_ts_explainer.get_multivariate_graph_plot(
                                            data=X_test_scaled[:96]
                                        )
                                    )
                                    plot_heatmap = (
                                        pax_ts_explainer.get_change_ratios_heatmap_channels()
                                    )

                                col1, col2 = st.columns(2)
                                with col1:
                                    st.markdown(
                                        "#### How did features (channels) influence each other in the forecast?"
                                    )
                                    st.pyplot(
                                        plot_timesteps,
                                        clear_figure=True,
                                        width="stretch",
                                    )
                                with col2:
                                    st.markdown(
                                        "#### How did past timesteps influence the prediction of future timesteps?"
                                    )
                                    st.pyplot(
                                        plot_heatmap, clear_figure=True, width="stretch"
                                    )

                                store_result(
                                    model_entry,
                                    "global_analysis_results",
                                    "pax_ts",
                                    {
                                        "pax_ts_timesteps": plot_timesteps,
                                        "pax_ts_heatmap": plot_heatmap,
                                    },
                                )

                        elif X_test_scaled is None:
                            text_warning(
                                "Please upload the baseline model's fully preprocessed test set in the Model & Data Upload sidebar. It is needed to train the PaxTS explainer."
                            )
                        elif model is None:
                            text_warning("Please make sure a model is loaded.")
                    else:
                        text_warning("PAX_TS is only used for forecasting models.")
