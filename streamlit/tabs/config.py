import streamlit as st
import pandas as pd
import components.uploader as uploader
import io


from src.data_handler import process_input_df_tabular
from src.templates import text_box, text_warning, text_success

def render():
    # Explainability methods
    st.header("Explainability Methods")
    st.caption("Explainability settings apply to the baseline model used across the dashboard.")
    st.write("Select Explainability Method:")

    # if st.session_state.data_type == "Temporal":
    #     st.session_state.explain_methods = {
    #         "TimeSHAP": False,
    #         "Integrated Gradients": False,
    #         "LIME for Analysis of Padding Effect": False
    #     }
    # elif st.session_state.data_type == "Tabular":
    #     st.session_state.explain_methods = {
    #         "SHAP": False,
    #         "LIME Feature Importance": False,
    #         "LIME Subpopulation Analysis": False,
    #         "SP-LIME": False,
    #         "Model Reasoning Map": False,
    #         "Integrated Gradients": False,
    #     }
    # elif st.session_state.data_type == "Forecasting":
    #     st.session_state.explain_methods = {
    #         "PaxTS": False,
    #     }

    # for method_name in st.session_state.explain_methods:
    #     st.session_state.explain_methods[method_name] = st.checkbox(
    #         method_name,
    #         value=st.session_state.explain_methods[method_name],
    #         key=f"explain_method_checkbox__{method_name}",
    #     )

    selected_explain_methods = [name for name, enabled in st.session_state.explain_methods.items() if enabled]
    if selected_explain_methods:
        st.markdown(
            f"""
            <div style="
                border-left: 0.4rem solid var(--primary-color);
                background-color: rgba(251, 84, 9, 0.08);
                padding: 0.75rem 1rem;
                border-radius: 0.25rem;
                margin-bottom: 1rem;
            ">
                <strong>Selected methods:</strong>
                {", ".join(selected_explain_methods)}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        text_box("No explainability methods selected yet.")
