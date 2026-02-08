import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import numpy as np

project_root = (
    Path(__file__).resolve().parents[2]
)  # is there a better way to add the src files?
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.model_loader_torch import (
    get_device,
    load_torch_model,
    wrap_torch_model,
)
from src import timeshapexplainer
from src.model_loader_torch import wrap_torch_model
from src.model_loader_tf import wrap_model
from src.integrated_gradients import compute_ig_importance_local
from src.lime_explainer import TabularLimeExplainer
from src.shapiqexplainer import ShapIQExplainer
from src.paxtsexplainer import PaxTSExplainer
from src.protoyper import Prototyper
from components.result_tracking import store_result
from src.templates import text_box, text_warning, text_success


def render():
    def reconstruct_padding_mask_anywhere(X_padded, padding_value, atol=1e-8):
        """
        Reconstruct padding mask when padding may appear anywhere.

        Args:
            X_padded: np.ndarray of shape (1, T, F) or (T, F)
            padding_value: scalar padding value
            atol: tolerance for float comparison

        Returns:
            padding_mask: np.ndarray of shape (T,), dtype=bool
                        True = padded timestep
        """
        # Remove batch dimension if present
        if X_padded.ndim == 3:
            X = X_padded[0]
        else:
            X = X_padded

        # A timestep is padded iff ALL features equal padding_value
        padding_mask = np.all(np.isclose(X, padding_value, atol=atol), axis=1)

        return padding_mask
    
    run_key = "run_local"
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    col_title, col_actions = st.columns([4, 1], vertical_alignment="center")

    with col_title:
        st.header("Local Explainability")

    with col_actions:
        c_run, c_reset = st.columns(2)
        with c_run:
            if st.button(
                "Run",
                key=f"btn_{run_key}",
                type="primary",
                use_container_width=True,
            ):
                st.session_state[run_key] = True
        with c_reset:
            if st.button(
                "Reset",
                key=f"btn_reset_{run_key}",
                use_container_width=True,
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
                This tab will display local / per-instance explanations (e.g., SHAP waterfall plots, TimeSHAP for single sequences).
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

    # --------- Temporal -------------
    st.subheader("Client Behavior Protoypes")
    if (
        st.session_state.data_type == "Temporal"
        and st.session_state.data_df is not None
    ):
        st.write(
            "Representative time-series patterns identified separately for clean and padded clients using Dynamic Time Warping."
        )

        suggest = st.button("Suggest prototypes")

        if suggest:
            prototyper = Prototyper(
                st.session_state.X_test, padding_value=st.session_state.padding
            )
            prototyper.split_clean_messy()
            prototypes = prototyper.get_dtw_dashboard_prototypes()
            ids_ordered = sorted(
                st.session_state.data_df[st.session_state.entity_col].unique()
            )
            prototypes_df = pd.DataFrame.from_dict(prototypes)
            ids_ordered = np.array(ids_ordered)  # 👈 key change
            prototypes_df[st.session_state.entity_col] = ids_ordered[
                prototypes_df["index"].to_numpy().astype(int)
            ]
            # store for persistent display
            st.session_state.prototypes_df = prototypes_df

        # show table if available
        if "prototypes_df" in st.session_state:
            st.table(st.session_state.prototypes_df)

    elif st.session_state.data_type == "Tabular":
        st.write("Representative patterns identified by clustering the data by Euclidian distance and picking the most central actual data points from each cluster. .")
        if st.session_state.data_df is not None:
            suggest = st.button("Suggest prototypes", key="tabular_prototypes_button")

            if suggest:
                raw_X = st.session_state.X_test
                if raw_X is None or len(raw_X) == 0:
                    text_warning("No data available to cluster.")
                else:
                    try:
                        prototyper = Prototyper(raw_X)
                        medoids = prototyper.get_kmeanoids_prototypes(
                            n_clusters=min(5, np.asarray(raw_X).shape[0])
                        )
                    except ValueError:
                        text_warning("No data available to cluster.")
                    else:
                        prototypes_df = pd.DataFrame({
                            "cluster": medoids["labels"],
                            "index": medoids["indices"],
                            "distance": medoids["distances"],
                        })

                        if st.session_state.entity_col is not None and st.session_state.entity_col in st.session_state.data_df:
                            ids = st.session_state.data_df[st.session_state.entity_col].to_numpy()
                            prototypes_df[st.session_state.entity_col] = ids[prototypes_df["index"].to_numpy()]
                        else:
                            prototypes_df["row_number"] = prototypes_df["index"] + 1

                        st.session_state.prototypes_df = prototypes_df

            if "prototypes_df" in st.session_state:
                st.table(st.session_state.prototypes_df)

    st.subheader("Manual instance selection")
    if st.session_state.data_df is not None and st.session_state.data_type != "Forecasting":
        if st.session_state.entity_col is not None:
            ids_ordered = sorted(
                st.session_state.data_df[st.session_state.entity_col].unique()
            )
            instance_id = st.selectbox("Select instance ID", ids_ordered)

            instance_idx = ids_ordered.index(instance_id)
        else:
            idxs_ordered = st.session_state.data_df.index.tolist()
            instance_row = st.selectbox(
                "Select instance row number",
                list(range(1, len(idxs_ordered) + 1)),
                key="instance_row_selector",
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

    if model_entry is not None:

        if st.session_state.data_type == "Temporal":

            # ----------------- TimeSHAP Local -------------
            if st.session_state.explain_methods["TimeSHAP"]:
                st.subheader("TimeSHAP Local Explanations")
                st.write(
                    "This shows the result of the local analysis using TimeSHAP, providing information shapley values over time as well as over features for one specific sample.\nWe will first investigate the confusion matrix components of model."
                )
                f = None

                if st.session_state.selected_instance is not None:
                    # ----------------- Pytorch wrapper -------------
                    if (
                        st.session_state.framework_type == "PyTorch"
                    ):
                        if not hasattr(model_entry["loaded_model"], "eval"):
                             st.warning(f"Selected framework is 'PyTorch', but the loaded model {type(model_entry['loaded_model'])} does not seem to be a PyTorch model (missing .eval()). please check your framework selection.")
                        else:
                            device = get_device()
                            f = wrap_torch_model(
                                model_entry[
                                    "loaded_model"
                                ],
                                device,
                            )

                    # ----------------- TensorFlow Wrapper -------------
                    if (
                        st.session_state.framework_type == "TensorFlow"
                    ):

                        f = wrap_model(
                            model_entry[
                                "loaded_model"
                            ],
                            st.session_state.X_test,
                        )

                    # ----------------- Local plot -------------
                    if f is not None:

                        feature_indices = list(
                            range(len(st.session_state.feature_cols))
                        )
                        timeshap_explainer = timeshapexplainer.TimeSHAPExplainer(
                            model_entry[
                                "loaded_model"
                            ],
                            st.session_state.X_test,
                            feature_indices,
                        )
                        avg_event = timeshap_explainer.get_avg_event()

                        pruning_dict = {
                            "tol": 0.025
                        }  # tolerance used by pruning algorithm
                        event_dict = {
                            "rs": 42,
                            "nsamples": 32000,
                        }  # 'rs' fixed randomness seed, nsamples controls sampling budget
                        feature_dict = {
                            "rs": 42,
                            "nsamples": 32000,
                            "feature_names": st.session_state.feature_cols,
                            "top_feats": 10,
                        }  # Use feature_names_clean instead of feature_cols
                        cell_dict = {
                            "rs": 42,
                            "nsamples": 32000,
                            "top_x_feats": 10,
                            "top_x_events": 3,
                        }

                        print(st.session_state.selected_instance.shape)
                        with st.spinner("Calculating local TimeSHAP report..."):
                            local_plot = timeshap_explainer.get_local_report(
                                f,
                                st.session_state.selected_instance,
                                pruning_dict,
                                event_dict,
                                feature_dict,
                                cell_dict=cell_dict,
                                baseline=avg_event,
                            )
                        html = local_plot.to_html()
                        store_result(
                            st.session_state.baseline_model,
                            "local_analysis_results",
                            "TimeSHAP_local_plot",
                            html,
                        )
                        st.components.v1.html(html, height=400, scrolling=True)

            # ----------------- Integrated Gradients Local -------------
            if st.session_state.explain_methods["Integrated Gradients"]:
                st.subheader("Integrated Gradients Local Explanations")
                st.write(
                    "Integrated Gradients assigns an importance score to each feature at each time step."
                )

                if st.session_state.selected_instance is not None:
                    if (
                        st.session_state.framework_type == "PyTorch"
                    ):
                        model = model_entry[
                            "loaded_model"
                        ]

                        if not hasattr(model, "eval"):
                            st.warning(f"Selected framework is 'PyTorch', but the loaded model {type(model)} does not seem to be a PyTorch model (missing .eval()). please check your framework selection.")
                        
                        else:
                            device = get_device()
                            
                            print(st.session_state.selected_instance[0])

                            # Use explicit mask from session state
                            is_padded = reconstruct_padding_mask_anywhere(
                                st.session_state.selected_instance[0],
                                st.session_state.padding,
                            )

                            with st.spinner("Calculating Integrated Gradients..."):
                                _, _, fig = compute_ig_importance_local(
                                    model,
                                    st.session_state.selected_instance[0],
                                    feature_cols=st.session_state.feature_cols,
                                    target=0,
                                    n_steps=50,
                                    padding_mask=is_padded,
                                    device=device,
                                )

                            st.pyplot(fig)

                    else:
                        text_warning(
                            "Integrated Gradients currently only supports PyTorch models."
                        )
        elif st.session_state.data_type == "Tabular":

            # ----------------- LIME Local -------------
            if st.session_state.explain_methods["LIME Feature Importance"]:

                if (
                    st.session_state.framework_type == "sklearn"
                ):

                    st.subheader("LIME Local Feature impact")
                    st.write(
                        "On average, which features have the biggest impact (left chart), and what is their typical direction(right chart)?"
                    )

                    model = model_entry[
                        "loaded_model"
                    ]
                    X_train_scaled = model_entry[
                        "X_train"
                    ]
                    feature_names = st.session_state.feature_cols
                    task_type = model_entry[
                        "task_type"
                    ]

                    if X_train_scaled is not None:

                        if (
                            model_entry[
                                "tabular_lime_explainer"
                            ]
                            is None
                        ):

                            lime_explainer = TabularLimeExplainer(
                                model=model,
                                X_data=X_train_scaled,
                                feature_cols=feature_names,
                                mode=task_type,
                            )

                            model_entry[
                                "tabular_lime_explainer"
                            ] = lime_explainer

                        if (
                            model_entry[
                                "tabular_lime_explainer"
                            ]
                            is not None
                        ):
                            lime_explainer = model_entry["tabular_lime_explainer"]

                            with st.spinner(f"Generating LIME explanations..."):
                                print(st.session_state.selected_instance)
                                exp = lime_explainer.explain_instance(
                                    num_features=len(feature_names),
                                    X_instance=st.session_state.selected_instance[0],
                                )
                                fig = lime_explainer.plot_instance_explanation(
                                    exp_object=exp
                                )

                                st.pyplot(fig)

                    else:
                        text_warning(
                            "Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the LIME explainer."
                        )
                else:
                    text_warning("LIME currently only supports Scikit-learn models.")
                    
            # ----------------- SHAP Local -------------
            if st.session_state.explain_methods["SHAP"]:
                if st.session_state.framework_type in [
                    "sklearn",
                    "XGBoost",
                    "PyTorch",
                    "LightGBM",
                ]:
                    st.subheader("SHAPIQ Local Feature impact")
                    st.write(
                        "How did the features contribute to the prediction (left chart), and which feature interactions were the most important ones (right chart)?"
                    )

                    model = model_entry[
                        "loaded_model"
                    ]
                    X_train_scaled = model_entry[
                        "X_train"
                    ]
                    feature_names = st.session_state.feature_cols
                    task_type = model_entry[
                        "task_type"
                    ]
                    if X_train_scaled is not None:

                        if (
                            model_entry[
                                "shapiq_explainer"
                            ]
                            is None
                        ):
                            with st.spinner(f"Fitting SHAPIQ explainer..."):
                                shapiq_explainer = ShapIQExplainer(
                                    model=model,
                                    background_data=X_train_scaled,
                                    max_order=3,
                                )

                            model_entry[
                                "shapiq_explainer"
                            ] = shapiq_explainer

                        if (
                            model_entry[
                                "shapiq_explainer"
                            ]
                            is not None
                        ):
                            shapiq_explainer = model_entry["shapiq_explainer"]

                            with st.spinner(f"Generating SHAPIQ explanations..."):
                                print(st.session_state.selected_instance)
                                exp = shapiq_explainer.explain_instance(
                                    data=st.session_state.selected_instance[0]
                                )
                                si_plot,_ = exp.plot_si_graph(
                                    feature_names=feature_names, show=False
                                )
                                #fig_waterfall = ax_waterfall.get_figure()
                                fig_upset = exp.plot_upset(
                                    feature_names=feature_names,
                                    all_features=False,
                                    color_matrix=True,
                                    show=False,
                                )

                                col1, col2 = st.columns(2)
                                with col1:
                                    st.pyplot(fig_upset, width="stretch")
                                with col2:
                                    st.pyplot(si_plot, width="stretch")

                            store_result(
                                model_entry,
                                "local_analysis_results",
                                "shap",
                                {"upset": fig_upset, "waterfall": si_plot},
                            )

                    else:
                        text_warning(
                            "Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the SHAPIQ explainer."
                        )
                else:
                    text_warning(
                        "SHAPIQ here currently only supports Scikit-learn, XGBoost, LightGBM and PyTorch models.")
        """            
        elif st.session_state.data_type == "Forecasting":
            # ------------PaxTS---------------------------------
            if st.session_state.explain_methods["PaxTS"]:
                st.subheader("PaxTS Local Explanations")
                st.write(
                    "This shows the result of the local analysis using PaxTS, providing information on timestep importances."
                )

                if st.session_state.framework_type in [
                    "Darts N-BEATS"
                ]:

                    st.subheader("PaxTS Local Timestep Impact")
                    st.write("Which timesteps have the biggest impact?")

                    model = model_entry[
                        "loaded_model"
                    ]
                    X_test_scaled = st.session_state.X_test
                    feature_names = st.session_state.feature_cols
                    task_type = model_entry[
                        "task_type"
                    ]
                    data = st.session_state.selected_instance

                    if X_test_scaled is not None and model is not None:

                        if (
                            model_entry[
                                "pax_ts_explainer"
                            ]
                            is None
                        ):
                            print("X_test_scaled:", X_test_scaled.shape)



                            pax_ts_explainer = PaxTSExplainer(
                                    model=model,
                                    data=data,
                                    scaler=model.scaler,
                                )

                            model_entry[
                                "pax_ts_explainer"
                            ] = pax_ts_explainer

                        if (
                            model_entry[
                                "pax_ts_explainer"
                            ]
                            is not None
                        ):
                            pax_ts_explainer = model_entry["pax_ts_explainer"]
                            with st.spinner(f"Creating PAX_TS plots..."):

                                # 1. Plot Global Importance (Magnitude and Direction)
                                plot_timesteps = (
                                    pax_ts_explainer.get_timestep_importance_plot()
                                )
                                plot_heatmap = (
                                    pax_ts_explainer.get_change_ratios_heatmap_channels()
                                )

                            col1, col2 = st.columns(2)
                            with col1:
                                st.pyplot(
                                    plot_timesteps,
                                    clear_figure=True,
                                    use_container_width=True,
                                )
                            with col2:
                                st.pyplot(
                                    plot_heatmap,
                                    clear_figure=True,
                                    use_container_width=True,
                                )

                            store_result(
                                model_entry,
                                "local_analysis_results",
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
    """
    else:
        text_warning("Please upload at least one model for evaluation.")
