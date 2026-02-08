import streamlit as st

def active_model_selector(state_key: str):
    if len(st.session_state.models) > 0:
        col_left_m, col_right_m = st.columns([3, 1])
        with col_left_m:
            # Options are indices into the models list
            indices = list(range(len(st.session_state.models)))

            selected_idx = st.selectbox(
                "Active Model Version:",
                options=indices,
                format_func=lambda i: st.session_state.models[i]["version_name"] or f"Model {i+1}",
                key=state_key,
            )
        with col_right_m:
            st.write("")
            st.write("")
            st.info("ⓘ Switch between model versions to view their explanations.")
        
        return st.session_state.models[selected_idx]
    
    else:
        st.info("No models uploaded yet.")