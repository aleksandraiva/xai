import streamlit as st
import pandas as pd

def dataset_uploader_to_object(
    *,
    get_df,
    set_df,
    uploader_key: str,
    label: str,
    help_text: str | None = None,
    label_visibility: str = "visible",
):

    data_file = st.file_uploader(
        label=label,
        type=["csv", "parquet", "xlsx"],
        key=uploader_key,
        help=help_text,
        label_visibility=label_visibility,
    )

    if data_file is not None:
        try:
            if data_file.name.endswith(".csv"):
                df = pd.read_csv(data_file)
            elif data_file.name.endswith(".parquet"):
                df = pd.read_parquet(data_file)
            elif data_file.name.endswith(".xlsx"):
                df = pd.read_excel(data_file)
            else:
                st.error("Unsupported file type.")
                return

            set_df(df)
            #text_success("Data loaded successfully!")
        #     with st.expander("Preview data"):
        #         st.dataframe(df.head(), use_container_width=True)

        except Exception as e:
            st.error(f"❌ Failed to read file: {e}")
