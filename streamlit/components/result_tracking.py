import streamlit as st


def _get_dataset_choice():
    dataset_choice = st.session_state.get("dataset_choice")
    if dataset_choice is None:
        dataset_choice = st.session_state.get("active_dataset_choice")
    return dataset_choice or "Test Set"


def store_result(model_entry, category, key, value):
    model_entry.setdefault(category, {})
    model_entry[category][key] = value

    meta_key = f"{category}_meta"
    model_entry.setdefault(meta_key, {})
    model_entry[meta_key][key] = {"dataset_choice": _get_dataset_choice()}


def get_result_if_current(model_entry, category, key):
    print("Getting current result")
    meta_key = f"{category}_meta"
    meta = model_entry.get(meta_key, {}).get(key, {})
    if meta.get("dataset_choice") != _get_dataset_choice():
        return None
    return model_entry.get(category, {}).get(key)
