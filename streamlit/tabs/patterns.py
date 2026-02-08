import streamlit as st
import tempfile
import pandas as pd
import sys
from pathlib import Path
import random
import numpy as np
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[2]      # is there a better way to add the src files?
if str(project_root) not in sys.path: sys.path.append(str(project_root))

from src.model_loader_torch import (get_device, load_torch_model, wrap_torch_model)
from src import timeshapexplainer
from src.model_loader_torch import wrap_torch_model
from src.model_loader_tf import wrap_model
from src.lime_explainer import TabularLimeExplainer, SPLimeExplainer, LimeSubpopulationAnalyzer
from src.lime_cluster_analyzer import LimeClusterAnalyzer
from components.result_tracking import store_result, get_result_if_current
from src.templates import text_box, text_warning, text_success


def _build_cluster_data_profiles(X_sample, feature_names, cluster_labels, top_n=10):
    """
    Build bar plots showing how each cluster deviates from the global average.
    """
    if X_sample is None or feature_names is None:
        return {}

    df_sample = pd.DataFrame(X_sample, columns=feature_names)
    global_mean = df_sample.mean()
    clusters = np.unique(cluster_labels)
    figs = {}

    half = max(1, top_n // 2)

    for cluster_id in clusters:
        mask = cluster_labels == cluster_id
        if mask.sum() == 0:
            continue

        cluster_mean = df_sample[mask].mean()
        diff = (cluster_mean - global_mean).fillna(0)
        top = pd.concat([diff.nlargest(half), diff.nsmallest(half)]).sort_values()
        top = top[top != 0]

        if top.empty:
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#2e7d32" if v > 0 else "#c62828" for v in top.values]
        top.plot(kind="barh", ax=ax, color=colors)
        ax.set_title(f"Cluster {cluster_id} Data Profile")
        ax.set_xlabel("Difference from Global Average")
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        figs[int(cluster_id)] = fig

    return figs


def render():
    run_key = "run_patterns"
    if run_key not in st.session_state:
        st.session_state[run_key] = False

    col_title, col_actions = st.columns([4, 1], vertical_alignment="center")

    with col_title:
        st.header("Patterns")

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
                This tab can show temporal patterns, clusters, or other discovered structures in the data.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    
    st.markdown("---")

    model_entry = st.session_state.baseline_model
    if model_entry is None:
        text_warning("Please upload a baseline model in the Model & Data Upload sidebar.")
        return
    
    if model_entry is not None:
        if st.session_state.data_type == "Temporal":
        #----------------- TimeSHAP Global for Confusion Matrix Entries -------------
            if st.session_state.explain_methods["TimeSHAP"]:
                st.write("This shows the result of the local analysis using TimeSHAP, providing information shapley values over " \
                "time as well as over features for one specific sample.\nWe will first investigate the confusion matrix components of model.")
                f = None

                #----------------- PyTorch Wrapper -------------
                if st.session_state.framework_type == "PyTorch":
                    
                    device = get_device()

                    f = wrap_torch_model(model_entry["loaded_model"], device)

                #----------------- TensorFlow Wrapper -------------
                if st.session_state.framework_type == "TensorFlow":

                    f = wrap_model(model_entry["loaded_model"], st.session_state.X_test)
                
                #----------------- Calculate confusion matrix -------------
                if f is not None:
                    output = f(st.session_state.X_test)
                    TP = []
                    FP = []
                    TN = []
                    FN = []

                    for i in range (st.session_state.y_test.shape[0]):
                        if output[i]>=0.5 and st.session_state.y_test[i]==1:
                            TP.append(i)
                        elif output[i]>=0.5 and st.session_state.y_test[i]==0:
                            FP.append(i)
                        elif output[i]<=0.5 and st.session_state.y_test[i]==0:
                            TN.append(i)
                        else:
                            FN.append(i)
                    
                    n = len(st.session_state.y_test)
                    results = {
                        "Type": ["True Positives", "False Positives", "True Negatives", "False Negatives"],
                        "Count": [len(TP), len(FP), len(TN), len(FN)],
                        "Ratio": [len(TP)/n, len(FP)/n, len(TN)/n, len(FN)/n],
                    }

                    df = pd.DataFrame(results)
                    st.table(df.style.format({"Ratio": "{:.3f}"}))

                    st.write("#### Model type")
                    CM_component = st.radio(
                        "Choose from which confusion matrix component you want to see the global values",
                        ["True Positives", "False Positives", "True Negatives", "False Negatives"],
                        horizontal=False,
                    )

                    if CM_component == "True Positives":
                        X_selected = st.session_state.X_test[TP]
                    elif CM_component == "False Positives":
                        X_selected = st.session_state.X_test[FP]
                    elif CM_component == "True Negatives":
                        X_selected = st.session_state.X_test[TN]
                    else:
                        X_selected = st.session_state.X_test[FN]
                    
                    # ----------------- Global plot for selected class -------------

                    if len(X_selected) == 0:
                        text_warning(f"No samples available for the selected confusion matrix component: {CM_component}.")
                        return

                    timeshap_explainer_global = timeshapexplainer.TimeSHAPExplainer(
                        model_entry["loaded_model"],
                        X_selected[:100],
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
                                X_selected[:100],
                                pruning_dict,
                                event_dict,
                                feature_dict,
                                baseline=avg,
                            )
                        )
                    html = global_plot.to_html()
                    st.components.v1.html(html, height=400, scrolling=True)

        elif st.session_state.data_type == "Tabular":
            if st.session_state.explain_methods["SP-LIME"]:
                st.subheader("Submodular Picks")
                st.write("If I can only see 10 explanations to understand the entire model, which 10 are the most important and representative 'prototypes' of its behavior?")

                fig = get_result_if_current(
                    model_entry,
                    "patterns_results",
                    "sp_lime_plot",
                )
                if fig is not None:
                    st.pyplot(fig)

                else:

                    if st.session_state.framework_type == "sklearn":

                        model = model_entry["loaded_model"]
                        X_train_scaled = model_entry["X_train"]
                        feature_names = st.session_state.feature_cols
                        task_type = model_entry["task_type"]
                        X_batch = st.session_state.X_test

                        if X_train_scaled is not None:

                            if model_entry["sp_lime_explainer"] is None:
            
                                sp_explainer = SPLimeExplainer(
                                    model=model, 
                                    X_data=X_train_scaled,
                                    feature_cols=feature_names,
                                    mode=task_type
                                )

                                model_entry["sp_lime_explainer"] = sp_explainer

                            if model_entry["sp_lime_explainer"] is not None:
                                sp_explainer = model_entry["sp_lime_explainer"]
                                
                                with st.spinner(f"Generating submodular picks..."):
                                    results = sp_explainer.sp_lime(
                                        num_picks=10,          # Select 10 representative ones
                                        num_features=len(feature_names),       # Features per explanation
                                        method='greedy',       # or 'lazy_greedy' for faster
                                        X_source=X_batch
                                    )

                                    # Visualize comprehensive summary
                                    fig = sp_explainer.plot_sp_lime_summary(results, top_n=20)
                                    store_result(
                                        model_entry,
                                        "patterns_results",
                                        "sp_lime_plot",
                                        fig,
                                    )
                                    st.pyplot(fig)

                        else:
                            text_warning("Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the SP-LIME explainer.")
                    else:
                        text_warning("LIME currently only supports Scikit-learn models.")

            if st.session_state.explain_methods["LIME Subpopulation Analysis"]:
                
                st.subheader("LIME Subpopulation Analysis")
                st.write("Are predicitons varying based on a certain groub/subpopulation of customers?")

                fig = get_result_if_current(
                    model_entry,
                    "patterns_results",
                    "subpopulation_lime_plot",
                )
                if fig is not None:
                    st.pyplot(fig)

                else:

                    if st.session_state.framework_type == "sklearn":

                        model = model_entry["loaded_model"]
                        X_train_scaled = model_entry["X_train"]
                        feature_names = st.session_state.feature_cols
                        task_type = model_entry["task_type"]
                        X_batch = st.session_state.X_test
                        y_true = st.session_state.y_test

                        if X_train_scaled is not None:

                            if model_entry["lime_subpopulation_analyzer"] is None:
            
                                subpop_analyzer = LimeSubpopulationAnalyzer(
                                    model=model, 
                                    X_data=X_train_scaled,
                                    feature_cols=feature_names,
                                    mode=task_type
                                )

                                model_entry["lime_subpopulation_analyzer"] = subpop_analyzer

                            if model_entry["lime_subpopulation_analyzer"] is not None:
                                subpop_analyzer = model_entry["lime_subpopulation_analyzer"]
                                
                                with st.spinner(f"Generating subpopulation analysis..."):
                                    
                                    if task_type == "classification":

                                        results = subpop_analyzer.analyze_by_true_class(
                                            y_true=y_true, 
                                            X_source=X_batch,
                                            n_samples_per_class=100,
                                            num_features=len(feature_names)
                                        )

                                    elif task_type ==  "regression":
                                        results = subpop_analyzer.analyze_by_target_quartile(
                                            y_true=y_true, 
                                            X_source=X_batch,
                                            n_samples_per_group=100,
                                            num_features=len(feature_names)
                                        )
                                        
                                    else:
                                        results = None
                                        text_warning("Subpopulation analysis is only supported for regression and classification models. The task type for the baseline model could not be inferred.")

                                    # Plot only if we actually have explanations inside the results dict
                                    has_explanations = (
                                        isinstance(results, dict)
                                        and any(isinstance(v, list) and len(v) > 0 for k, v in results.items() if k != "class_names")
                                    )

                                    if has_explanations:
                                        fig = subpop_analyzer.plot_subpopulation_comparison(results, top_n=15)
                                        store_result(
                                            model_entry,
                                            "patterns_results",
                                            "subpopulation_lime_plot",
                                            fig,
                                        )
                                        st.pyplot(fig)

                        else:
                            text_warning("Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the SP-LIME explainer.")
                    else:
                        text_warning("LIME currently only supports Scikit-learn models.")

            if st.session_state.explain_methods["Model Reasoning Map"]:
                
                st.subheader("Model Reasoning Map")
                st.write("Cluster LIME explanations to discover common reasoning personas across predictions.")

                if st.session_state.framework_type == "sklearn":
                    X_train_scaled = model_entry["X_train"]
                    feature_names = st.session_state.feature_cols
                    task_type = model_entry["task_type"]
                    X_eval = st.session_state.X_test
                    y_eval = st.session_state.y_test

                    if X_train_scaled is None:
                        text_warning("Please upload the baseline model's fully preprocessed training set on the sidebar. It is needed to train the LIME explainer.")
                    elif X_eval is None or y_eval is None:
                        text_warning("Upload an evaluation dataset with targets in the Model & Data Upload sidebar to run the clustering analysis.")
                    else:
                        X_eval = np.asarray(X_eval)
                        y_eval = np.asarray(y_eval).ravel()
                        max_samples = X_eval.shape[0]

                        if max_samples < 2:
                            text_warning("Need at least two evaluation samples to run clustering. Please upload a larger dataset.")
                        else:

                            if max_samples == 2:
                                sample_size = 2
                            else:
                                sample_size = st.slider(
                                    "Number of evaluation samples for clustering",
                                    min_value=2,
                                    max_value=max_samples,
                                    value=min(200, max_samples),
                                    key=f"lime_cluster_sample"
                                )

                            if sample_size < 2:
                                text_warning("Need at least two samples to cluster LIME explanations.")
                            else:
                                max_clusters = min(12, sample_size)
                                if max_clusters <= 2:
                                    n_clusters = 2
                                else:
                                    n_clusters = st.slider(
                                        "Number of personas (clusters)",
                                        min_value=2,
                                        max_value=max_clusters,
                                        value=min(7, max_clusters),
                                        key=f"lime_cluster_k"
                                    )

                                params = {
                                    "n_clusters": n_clusters,
                                    "sample_size": sample_size,
                                    "data_rows": max_samples,
                                    "feature_signature": hash(tuple(feature_names)) if feature_names is not None else 0
                                }

                                cluster_cache = get_result_if_current(
                                    model_entry,
                                    "patterns_results",
                                    "lime_cluster_analysis",
                                )

                                if cluster_cache is None or cluster_cache.get("params") != params:

                                    if sample_size < max_samples:
                                        rng = np.random.default_rng(42)
                                        sample_idx = rng.choice(max_samples, size=sample_size, replace=False)
                                    else:
                                        sample_idx = np.arange(max_samples)

                                    X_sample = X_eval[sample_idx]
                                    y_sample = y_eval[sample_idx]

                                    class_names = None
                                    if task_type == "classification":
                                        y_train = model_entry.get("y_train")
                                        source_labels = y_train if y_train is not None else y_eval
                                        model_obj = model_entry["loaded_model"]
                                        if hasattr(model_obj, "classes_"):
                                            class_names = [str(cls) for cls in model_obj.classes_]
                                        elif source_labels is not None:
                                            unique_classes = np.unique(source_labels)
                                            class_names = [str(cls) for cls in unique_classes]
                                        else:
                                            class_names = ["Class 0", "Class 1"]

                                    lime_explainer = model_entry["tabular_lime_explainer"]
                                    needs_new_explainer = (
                                        lime_explainer is None or
                                        getattr(lime_explainer, "mode", None) != task_type
                                    )

                                    if needs_new_explainer:
                                        lime_explainer = TabularLimeExplainer(
                                            model=model_entry["loaded_model"], 
                                            X_data=X_train_scaled,
                                            feature_cols=feature_names,
                                            mode=task_type,
                                            class_names=class_names
                                        )
                                        model_entry["tabular_lime_explainer"] = lime_explainer

                                    with st.spinner("Generating clustered personas from LIME explanations..."):
                                        df_weights_sample = lime_explainer.explain_batch(
                                            X_batch=X_sample,
                                            num_features=len(feature_names) if feature_names is not None else 10,
                                            show_progress=False
                                        )

                                        cluster_analyzer = LimeClusterAnalyzer(n_clusters=n_clusters)
                                        cluster_analyzer.fit(df_weights_sample)

                                        y_pred = np.array(model_entry["loaded_model"].predict(X_sample)).ravel()

                                        cluster_map_fig = cluster_analyzer.plot_cluster_map(show=False)
                                        cluster_dist_fig = cluster_analyzer.plot_cluster_distribution(show=False)
                                        dna_figs = cluster_analyzer.plot_cluster_dna(show=False)
                                        accuracy_series = None
                                        accuracy_fig = None
                                        if task_type == "classification":
                                            accuracy_series, accuracy_fig = cluster_analyzer.plot_accuracy_by_cluster(
                                                y_true=y_sample,
                                                y_pred=y_pred,
                                                show=False,
                                                return_fig=True
                                            )
                                        data_profile_figs = _build_cluster_data_profiles(
                                            X_sample,
                                            feature_names,
                                            cluster_analyzer.cluster_labels
                                        )

                                    store_result(
                                        model_entry,
                                        "patterns_results",
                                        "lime_cluster_analysis",
                                        {
                                            "params": params,
                                            "figures": {
                                                "cluster_map": cluster_map_fig,
                                                "cluster_distribution": cluster_dist_fig,
                                                "dna": dna_figs,
                                                "accuracy": accuracy_fig,
                                                "data_profiles": data_profile_figs
                                            },
                                            "metadata": {
                                                "accuracy": accuracy_series,
                                                "sample_size": sample_size,
                                                "n_clusters": n_clusters
                                            }
                                        },
                                    )

                                cluster_results = get_result_if_current(
                                    model_entry,
                                    "patterns_results",
                                    "lime_cluster_analysis",
                                )
                                if cluster_results:
                                    st.write(f"Using {cluster_results['metadata']['sample_size']} samples clustered into {cluster_results['metadata']['n_clusters']} personas.")

                                    figs = cluster_results["figures"]
                                    metadata = cluster_results["metadata"]

                                    st.write("What distinct \"reasoning strategies\" has the model learned, and how are they related to each other?")
                                    col_map, col_stats = st.columns([2, 1])

                                    with col_map:
                                        st.pyplot(figs["cluster_map"])

                                    with col_stats:
                                        st.markdown("#### Frequency of Patterns")
                                        st.write("How common is each reasoning strategy?")
                                        st.pyplot(figs["cluster_distribution"])

                                        st.markdown("#### Performance by Reasoning Pattern")
                                        st.write("How accurate is the model for each group? Does it make more mistakes with a specific pattern?")
                                        if figs["accuracy"] is not None:
                                            st.pyplot(figs["accuracy"])
                                        else:
                                            text_box("Cluster accuracy is only available for classification models.")

                                    dna_figs = figs["dna"]
                                    available_clusters = sorted(dna_figs.keys()) if dna_figs else list(range(metadata.get("n_clusters", 0)))

                                    st.markdown("#### Analyze Specific Pattern")
                                    st.write("For each specific group, what are the top features driving the prediction for (positive) or against (negative)?")

                                    if not available_clusters:
                                        text_box("No personas available to analyze for this configuration.")
                                    else:
                                        selected_cluster = st.selectbox(
                                            "Select Cluster:",
                                            options=available_clusters,
                                            format_func=lambda c: f"Cluster {c}"
                                        )

                                        col_left, col_right = st.columns(2)

                                        with col_left:
                                            st.markdown("#### Cluster Centroid Analysis")
                                            st.write("For each specific group, what are the top features driving the prediction for (positive) or against (negative)?")
                                            if dna_figs and selected_cluster in dna_figs:
                                                st.pyplot(dna_figs[selected_cluster])
                                            else:
                                                text_box("No persona-level drivers available for the current configuration.")

                                        with col_right:
                                            st.markdown("#### Cluster Data Profile")
                                            st.write("What do the actual data points in this group look like? How do they differ from the average?")
                                            data_profiles = figs.get("data_profiles", {})
                                            if data_profiles and selected_cluster in data_profiles:
                                                st.pyplot(data_profiles[selected_cluster])
                                            else:
                                                text_box("Data profile is unavailable for this cluster.")
                else:
                    text_warning("LIME currently only supports Scikit-learn models.")
