import pandas as pd
import streamlit as st
import altair as alt
import numpy as np
from src.templates import text_box, text_warning, text_success

POS_COLOR = "#FB5409"
NEG_COLOR = "#888888"

def compute_comparison_ts_global(
    event_df_1: pd.DataFrame,
    feat_df_1: pd.DataFrame,
    event_df_2: pd.DataFrame,
    feat_df_2: pd.DataFrame,
    top_n: int = 10,
):
    """
    Compute global comparison between two models using timeshap explanation dataframes.

    Ranking is done by absolute delta of mean(|SHAP|),
    but only the signed delta is shown in the output tables.

    Returns
    -------
    top_feature_deltas : pd.DataFrame
        Columns:
        [
          'Feature',
          'Mean absolute SHAP value (Model 1)',
          'Mean absolute SHAP value (Model 2)',
          '∆'
        ]

    top_event_deltas : pd.DataFrame
        Columns:
        [
          'Time step',
          'Mean absolute SHAP value (Model 1)',
          'Mean absolute SHAP value (Model 2)',
          '∆'
        ]
    """

    # ---------------- helpers ----------------
    def _mean_abs_by_key(df: pd.DataFrame, key: str) -> pd.DataFrame:
        return (
            df.groupby(key, as_index=False)["Shapley Value"]
            .apply(lambda s: s.abs().mean())
            .rename(columns={"Shapley Value": "mean_abs_shap"})
        )

    # ---------------- aggregate ----------------
    feat_1 = _mean_abs_by_key(feat_df_1, "Feature").rename(
        columns={"mean_abs_shap": "Mean absolute SHAP value (Model 1)"}
    )
    feat_2 = _mean_abs_by_key(feat_df_2, "Feature").rename(
        columns={"mean_abs_shap": "Mean absolute SHAP value (Model 2)"}
    )

    event_1 = _mean_abs_by_key(event_df_1, "t (event index)").rename(
        columns={
            "t (event index)": "Time step",
            "mean_abs_shap": "Mean absolute SHAP value (Model 1)",
        }
    )
    event_2 = _mean_abs_by_key(event_df_2, "t (event index)").rename(
        columns={
            "t (event index)": "Time step",
            "mean_abs_shap": "Mean absolute SHAP value (Model 2)",
        }
    )

    # ---------------- merge + delta ----------------
    feat_delta = (
        feat_1.merge(feat_2, on="Feature", how="outer")
        .fillna(0.0)
        .assign(
            **{
                "∆":
                    lambda d: d["Mean absolute SHAP value (Model 2)"]
                            - d["Mean absolute SHAP value (Model 1)"],
                "_rank":
                    lambda d: (
                        d["Mean absolute SHAP value (Model 2)"]
                        - d["Mean absolute SHAP value (Model 1)"]
                    ).abs(),
            }
        )
        .sort_values("_rank", ascending=False)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )

    event_delta = (
        event_1.merge(event_2, on="Time step", how="outer")
        .fillna(0.0)
        .assign(
            **{
                "∆":
                    lambda d: d["Mean absolute SHAP value (Model 2)"]
                            - d["Mean absolute SHAP value (Model 1)"],
                "_rank":
                    lambda d: (
                        d["Mean absolute SHAP value (Model 2)"]
                        - d["Mean absolute SHAP value (Model 1)"]
                    ).abs(),
            }
        )
        .sort_values("_rank", ascending=False)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )

    # ---------------- top-n ----------------
    return feat_delta.head(top_n), event_delta.head(top_n)


# ---------------- LOCAL TimeSHAP comparison (feature, event, cell) ----------------
def compute_comparison_ts_local(
    event_df_1: pd.DataFrame,
    feat_df_1: pd.DataFrame,
    cell_df_1: pd.DataFrame | None,
    event_df_2: pd.DataFrame,
    feat_df_2: pd.DataFrame,
    cell_df_2: pd.DataFrame | None,
    top_n: int = 33,
):
    """Compute **local** TimeSHAP comparison between two models.

    This function is intended for comparing explanations for a *single instance/sequence*.
    Unlike the global comparison, no averaging across many instances is required.

    It returns three tables:
      - Feature-level deltas
      - Event/time-step-level deltas
      - Cell-level deltas (feature x timestep), if provided

    Notes
    -----
    TimeSHAP local outputs can vary slightly by configuration. We therefore:
      - assume the SHAP column is named 'Shapley Value'
      - assume feature column is 'Feature' (feature-level & cell-level)
      - assume timestep column is 't (event index)' (event-level & cell-level)

    If your local outputs contain duplicates per key (rare but possible), we aggregate by
    mean of absolute values for ranking, while showing signed deltas.

    Returns
    -------
    top_feature_deltas : pd.DataFrame
        Columns: ['Feature', 'SHAP value (Model 1)', 'SHAP value (Model 2)', '∆']

    top_event_deltas : pd.DataFrame
        Columns: ['Time step', 'SHAP value (Model 1)', 'SHAP value (Model 2)', '∆']

    top_cell_deltas : pd.DataFrame | None
        Columns: ['Feature', 'Time step', 'SHAP value (Model 1)', 'SHAP value (Model 2)', '∆']
        None if either cell_df_1 or cell_df_2 is None.
    """

    def _require_cols(df: pd.DataFrame, cols: set[str], name: str):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns {missing}. Found: {list(df.columns)}")

    def _aggregate_if_needed(df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
        """If there are multiple rows per key, aggregate to one row.

        We keep a signed mean (for delta display) and an abs-mean (for ranking).
        """
        if df.duplicated(subset=key_cols).any():
            # Signed mean
            signed = df.groupby(key_cols, as_index=False)["Shapley Value"].mean()
            return signed
        return df

    # ---------------- Feature deltas ----------------
    _require_cols(feat_df_1, {"Feature", "Shapley Value"}, "feat_df_1")
    _require_cols(feat_df_2, {"Feature", "Shapley Value"}, "feat_df_2")

    f1 = _aggregate_if_needed(feat_df_1[["Feature", "Shapley Value"]].copy(), ["Feature"]).rename(
        columns={"Shapley Value": "SHAP value (Model 1)"}
    )
    f2 = _aggregate_if_needed(feat_df_2[["Feature", "Shapley Value"]].copy(), ["Feature"]).rename(
        columns={"Shapley Value": "SHAP value (Model 2)"}
    )

    feat_delta = (
        f1.merge(f2, on="Feature", how="outer")
        .fillna(0.0)
        .assign(
            **{
                "∆": lambda d: d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"],
                "_rank": lambda d: (d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"]).abs(),
            }
        )
        .sort_values("_rank", ascending=False)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )

    # ---------------- Event deltas ----------------
    _require_cols(event_df_1, {"t (event index)", "Shapley Value"}, "event_df_1")
    _require_cols(event_df_2, {"t (event index)", "Shapley Value"}, "event_df_2")

    e1 = _aggregate_if_needed(event_df_1[["t (event index)", "Shapley Value"]].copy(), ["t (event index)"]).rename(
        columns={"t (event index)": "Time step", "Shapley Value": "SHAP value (Model 1)"}
    )
    e2 = _aggregate_if_needed(event_df_2[["t (event index)", "Shapley Value"]].copy(), ["t (event index)"]).rename(
        columns={"t (event index)": "Time step", "Shapley Value": "SHAP value (Model 2)"}
    )

    event_delta = (
        e1.merge(e2, on="Time step", how="outer")
        .fillna(0.0)
        .assign(
            **{
                "∆": lambda d: d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"],
                "_rank": lambda d: (d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"]).abs(),
            }
        )
        .sort_values("_rank", ascending=False)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )

    # ---------------- Cell deltas (Feature x Time step) ----------------
    cell_delta = None
    if cell_df_1 is not None and cell_df_2 is not None:
        _require_cols(cell_df_1, {"Feature", "t (event index)", "Shapley Value"}, "cell_df_1")
        _require_cols(cell_df_2, {"Feature", "t (event index)", "Shapley Value"}, "cell_df_2")

        c1 = _aggregate_if_needed(
            cell_df_1[["Feature", "t (event index)", "Shapley Value"]].copy(),
            ["Feature", "t (event index)"]
        ).rename(
            columns={"t (event index)": "Time step", "Shapley Value": "SHAP value (Model 1)"}
        )
        c2 = _aggregate_if_needed(
            cell_df_2[["Feature", "t (event index)", "Shapley Value"]].copy(),
            ["Feature", "t (event index)"]
        ).rename(
            columns={"t (event index)": "Time step", "Shapley Value": "SHAP value (Model 2)"}
        )

        cell_delta = (
            c1.merge(c2, on=["Feature", "Time step"], how="outer")
            .fillna(0.0)
            .assign(
                **{
                    "∆": lambda d: d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"],
                    "_rank": lambda d: (d["SHAP value (Model 2)"] - d["SHAP value (Model 1)"]).abs(),
                }
            )
            .sort_values("_rank", ascending=False)
            .drop(columns="_rank")
            .reset_index(drop=True)
        )

        cell_delta = cell_delta.head(top_n)

    return feat_delta.head(top_n), event_delta.head(top_n), cell_delta

def plot_top_feature_deltas(top_feature_deltas: pd.DataFrame, top_n: int = 10, mode="SHAP value"):
    """
    Plot top-N feature delta values (∆) as a horizontal bar chart.
    Expects columns: ['Feature', '∆', ...]
    """
    required = {"Feature", "∆"}
    if not required.issubset(top_feature_deltas.columns):
        raise ValueError(f"Feature delta DF must contain columns {required}. Found {list(top_feature_deltas.columns)}")

    df = top_feature_deltas.copy().head(top_n)
    # Sort for nicer bar ordering in the chart (largest abs delta at top)
    df["_abs"] = df["∆"].abs()
    df = df.sort_values("_abs", ascending=True)  # ascending for bottom->top order in horizontal bars

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("Feature:N", sort=None, title=None),
            x=alt.X(f"∆:Q", title=f"Change in mean absolute {mode} (∆)"),
            color=alt.condition(
                alt.datum["∆"] > 0,
                alt.value(POS_COLOR),
                alt.value(NEG_COLOR),
            ),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("∆:Q", title="∆", format="+.5f"),
                alt.Tooltip(f"Mean absolute {mode} (Model 1):Q", title="Model 1", format=".5f"),
                alt.Tooltip(f"Mean absolute {mode} (Model 2):Q", title="Model 2", format=".5f"),
            ],
        )
        .properties(height=min(35 * len(df), 450))
    )

    # Optional vertical zero line
    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(opacity=0.35).encode(x="x:Q")

    return (zero_line + chart).properties(title=f"Top {min(top_n, len(df))} Feature Importance Changes")


def plot_top_timestep_deltas(top_event_deltas: pd.DataFrame, top_n: int = 10, mode="SHAP value"):
    """
    Plot top-N time-step delta values (∆) as a horizontal bar chart.
    Expects columns: ['Time step', '∆', ...]
    """
    required = {"Time step", "∆"}
    if not required.issubset(top_event_deltas.columns):
        raise ValueError(f"Event delta DF must contain columns {required}. Found {list(top_event_deltas.columns)}")

    df = top_event_deltas.copy().head(top_n)
    df["_abs"] = df["∆"].abs()
    df = df.sort_values("_abs", ascending=True)

    # Make time step categorical so order stays stable and labels look good
    df["Time step"] = df["Time step"].astype(int).astype(str)

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("Time step:N", sort=None, title="Time step (t)"),
            x=alt.X(f"∆:Q", title=f"Change in mean absolute {mode} (∆)"),
            color=alt.condition(
                alt.datum["∆"] > 0,
                alt.value(POS_COLOR),
                alt.value(NEG_COLOR),
            ),
            tooltip=[
                alt.Tooltip("Time step:N", title="Time step"),
                alt.Tooltip("∆:Q", title="∆", format="+.5f"),
                alt.Tooltip(f"Mean absolute {mode} (Model 1):Q", title="Model 1", format=".5f"),
                alt.Tooltip(f"Mean absolute {mode} (Model 2):Q", title="Model 2", format=".5f"),
            ],
        )
        .properties(height=min(35 * len(df), 450))
    )

    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(opacity=0.35).encode(x="x:Q")

    return (zero_line + chart).properties(title=f"Top {min(top_n, len(df))} Time-step Importance Changes")


# ================= LOCAL TimeSHAP delta plots =================

def plot_top_feature_deltas_local(top_feature_deltas: pd.DataFrame, top_n: int = 10):
    """
    Plot top-N **local** feature SHAP deltas (signed) as a horizontal bar chart.

    Expects columns:
      ['Feature', 'SHAP value (Model 1)', 'SHAP value (Model 2)', '∆']
    """
    required = {"Feature", "∆"}
    if not required.issubset(top_feature_deltas.columns):
        raise ValueError(f"Expected columns {required}. Found {list(top_feature_deltas.columns)}")

    df = top_feature_deltas.copy().head(top_n)
    df["_abs"] = df["∆"].abs()
    df = df.sort_values("_abs", ascending=True)

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("Feature:N", sort=None, title=None),
            x=alt.X("∆:Q", title="Change in local SHAP value (∆)"),
            color=alt.condition(
                alt.datum["∆"] > 0,
                alt.value(POS_COLOR),
                alt.value(NEG_COLOR),
            ),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("SHAP value (Model 1):Q", title="Model 1", format="+.5f"),
                alt.Tooltip("SHAP value (Model 2):Q", title="Model 2", format="+.5f"),
                alt.Tooltip("∆:Q", title="∆", format="+.5f"),
            ],
        )
        .properties(height=min(35 * len(df), 450))
    )

    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(opacity=0.35).encode(x="x:Q")
    return (zero_line + chart).properties(title="Top Feature Attribution Changes (Local)")

def plot_top_timestep_deltas_local(top_event_deltas: pd.DataFrame, top_n: int = 10):
    required = {"Time step", "∆"}
    missing = [c for c in required if c not in top_event_deltas.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Found {list(top_event_deltas.columns)}")

    df = top_event_deltas.copy()

    # Ensure ∆ is numeric (robust against accidental string formatting)
    df["∆"] = (
        df["∆"]
        .astype(str)
        .str.replace("−", "-", regex=False)   # unicode minus
        .str.replace(",", ".", regex=False)   # comma decimals
    )
    df["∆"] = pd.to_numeric(df["∆"], errors="coerce")
    df = df.dropna(subset=["∆"]).copy()

    if df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No valid timestep deltas to plot."]})).mark_text(
            align="left", baseline="top"
        ).encode(text="msg:N").properties(width="container", height=80)

    # rank by absolute delta
    df["_abs"] = df["∆"].abs()
    df = df.sort_values("_abs", ascending=False).head(top_n)

    # Sort for plotting (small abs at top, large at bottom)
    df = df.sort_values("_abs", ascending=True).reset_index(drop=True)

    # Use label as-is (important!)
    df["Time step"] = df["Time step"].astype(str)

    # If duplicates exist, make unique so Altair doesn't collapse marks
    if df["Time step"].duplicated().any():
        df["Time step"] = df["Time step"] + " (" + df.groupby("Time step").cumcount().astype(str) + ")"

    # Give enough space so Vega-Lite doesn't hide overlapping labels (it may drop labels by default)
    height = max(160, 45 * len(df) + 40)

    bars = alt.Chart(df).mark_bar(size=14).encode(
        y=alt.Y(
            "Time step:N",
            sort=None,
            title="Time step",
            axis=alt.Axis(
                labelOverlap=False,   # do not auto-hide labels
                labelLimit=400,
                labelPadding=8,
                labelAngle=0,
            ),
        ),
        x=alt.X("∆:Q", title="Change in local SHAP value (∆)"),
        color=alt.condition(alt.datum["∆"] > 0, alt.value(POS_COLOR), alt.value(NEG_COLOR)),
        tooltip=[
            alt.Tooltip("Time step:N", title="Time step"),
            alt.Tooltip("SHAP value (Model 1):Q", title="Model 1", format="+.5f")
            if "SHAP value (Model 1)" in df.columns else alt.Tooltip("∆:Q", title="∆", format="+.5f"),
            alt.Tooltip("SHAP value (Model 2):Q", title="Model 2", format="+.5f")
            if "SHAP value (Model 2)" in df.columns else alt.Tooltip("∆:Q", title="∆", format="+.5f"),
            alt.Tooltip("∆:Q", title="∆", format="+.5f"),
        ],
    ).properties(
        width="container",
        height=height,
        title="Top Time-step Attribution Changes (Local)",
    )

    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(opacity=0.35).encode(x="x:Q")

    chart = zero + bars
    return chart



def plot_top_cell_deltas_local(top_cell_deltas: pd.DataFrame, top_n: int = 15):
    """
    Plot top-N **local cell-level** SHAP deltas (Feature x Time step).

    Expects columns:
      ['Feature', 'Time step', 'SHAP value (Model 1)', 'SHAP value (Model 2)', '∆']
    """
    required = {"Feature", "Time step", "∆"}
    if not required.issubset(top_cell_deltas.columns):
        raise ValueError(f"Expected columns {required}. Found {list(top_cell_deltas.columns)}")

    df = top_cell_deltas.copy().head(top_n)
    df["_abs"] = df["∆"].abs()
    df = df.sort_values("_abs", ascending=True)

    # Time step may be non-numeric (e.g., 'Pruned Events'); create a safe label
    ts_num = pd.to_numeric(df["Time step"], errors="coerce")
    ts_labels = df["Time step"].astype(str).copy()
    mask = ts_num.notna()
    ts_labels.loc[mask] = ts_num.loc[mask].astype(int).astype(str)

    df["Cell"] = df["Feature"].astype(str) + " @ t=" + ts_labels

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y(
                "Cell:N",
                sort=None,
                title=None,
                axis=alt.Axis(
                    labelLimit=800,     # allow long labels
                    labelPadding=10,
                    labelOverlap=False,
                    labelAngle=0,
                ),
            ),
            x=alt.X("∆:Q", title="Change in local SHAP value (∆)"),
            color=alt.condition(
                alt.datum["∆"] > 0,
                alt.value(POS_COLOR),
                alt.value(NEG_COLOR),
            ),
            tooltip=[
                alt.Tooltip("Feature:N", title="Feature"),
                alt.Tooltip("Time step:N", title="Time step"),
                alt.Tooltip("SHAP value (Model 1):Q", title="Model 1", format="+.5f"),
                alt.Tooltip("SHAP value (Model 2):Q", title="Model 2", format="+.5f"),
                alt.Tooltip("∆:Q", title="∆", format="+.5f"),
            ],
        )
        .properties(
            width="container",
            height=min(30 * len(df), 520),
        )
    )

    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(opacity=0.35).encode(x="x:Q")
    layered = (zero_line + chart).properties(title="Top Cell-level Attribution Changes (Local)")
    # Add left padding so long 'Cell' labels have room in narrow Streamlit columns
    return layered.properties(padding={"left": 0, "right": 20, "top": 10, "bottom": 10})

def render_feature_change_summary_local(
    feature_delta_df: pd.DataFrame,
    min_importance: float = None,
    model1_col: str = "SHAP value (Model 1)",
    model2_col: str = "SHAP value (Model 2)",
):
    """Render an interpretation summary of **local** feature attribution changes.

    This variant is meant for signed local SHAP values. The only conceptual
    difference vs. the global summary is that we compute the denominator
    using absolute values:

        max_importance = max(|SHAP_1|, |SHAP_2|)

    This prevents incorrect scaling when SHAP values are negative.

    Parameters
    ----------
    feature_delta_df : pd.DataFrame
        Output of `compute_comparison_ts_local()` for features.
        Expected columns:
          - 'Feature'
          - '∆'
          - 'SHAP value (Model 1)'
          - 'SHAP value (Model 2)'

    min_importance : float, optional
        Minimum importance threshold to consider a feature for change detection.
        If None, computed as 1% of max importance in the table.

    model1_col, model2_col : str
        Column names for model values.

    Returns
    -------
    significant_change : bool
        True if any feature shows noticeable or strong change.
    """

    required_cols = {"Feature", "∆", model1_col, model2_col}
    if not required_cols.issubset(feature_delta_df.columns):
        raise ValueError(
            f"feature_delta_df must contain columns {required_cols}. "
            f"Found {list(feature_delta_df.columns)}"
        )

    df = feature_delta_df.copy()

    # ------------------------------------------------------------------
    # Compute relative change (local uses abs for scaling)
    # ------------------------------------------------------------------
    df["max_importance"] = df[[model1_col, model2_col]].abs().max(axis=1)

    # Auto-compute threshold if not provided
    if min_importance is None:
        max_val = df["max_importance"].max()
        min_importance = max(max_val * 0.01, 1e-10)

    df["relative_change"] = df["∆"].abs() / df["max_importance"].clip(lower=1e-10)

    # Ignore features that are irrelevant in both models
    df_filtered = df[df["max_importance"] >= min_importance]

    if len(df_filtered) == 0:
        text_warning(
            f"No features meet the minimum importance threshold ({min_importance:.2e}). Showing all features."
        )
        df_filtered = df

    # ------------------------------------------------------------------
    # Buckets
    # ------------------------------------------------------------------
    strong = df_filtered[df_filtered["relative_change"] > 0.5]["Feature"].tolist()
    noticeable = df_filtered[
        (df_filtered["relative_change"] >= 0.25) & (df_filtered["relative_change"] <= 0.5)
    ]["Feature"].tolist()
    mild = df_filtered[
        (df_filtered["relative_change"] >= 0.10) & (df_filtered["relative_change"] < 0.25)
    ]["Feature"].tolist()
    negligible = df_filtered[df_filtered["relative_change"] < 0.10]["Feature"].tolist()

    significant_change = len(strong) > 0 or len(noticeable) > 0

    # ------------------------------------------------------------------
    # Streamlit output (more user-friendly)
    # ------------------------------------------------------------------
    summary_rows = [
        {
            "Band": "Strong change",
            "Features": ", ".join(strong) if strong else "None",
            "Count": len(strong),
        },
        {
            "Band": "Noticeable change",
            "Features": ", ".join(noticeable) if noticeable else "None",
            "Count": len(noticeable),
        },
        {
            "Band": "Mild change",
            "Features": ", ".join(mild) if mild else "None",
            "Count": len(mild),
        },
        {
            "Band": "Negligible change",
            "Features": ", ".join(negligible) if negligible else "None",
            "Count": len(negligible),
        },
    ]

    summary_df = pd.DataFrame(summary_rows)

    band_colors = {
        "Strong change": "#FB5409",
        "Noticeable change": "#FF7A36",
        "Mild change": "#F8AB75",
        "Negligible change": "#888888",
    }

    def _style_band(col: pd.Series):
        styles = []
        for v in col:
            bg = band_colors.get(v, "")
            fg = "#212121"
            styles.append(f"background-color: {bg}; color: {fg}; font-weight: 600;")
        return styles

    styled = summary_df.style.apply(_style_band, subset=["Band"]).set_properties(
        subset=["Features"], **{"white-space": "pre-wrap"}
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

    return significant_change

def render_feature_change_summary(
    feature_delta_df: pd.DataFrame,
    min_importance: float = None,
    model1_col: str = None,
    model2_col: str = None,
):
    """
    Render an interpretation summary of feature attribution changes
    based on relative delta values.

    Parameters
    ----------
    feature_delta_df : pd.DataFrame
        Output of compute_comparison() for features.
        Must contain:
        - 'Feature'
        - '∆'
        - Two columns for model 1 and model 2 values (names auto-detected or specified)

    min_importance : float, optional
        Minimum mean absolute value for a feature to be considered
        relevant for change detection. If None, auto-computed as 1% of max importance.
    
    model1_col : str, optional
        Name of column containing Model 1 values. If None, auto-detected.
    
    model2_col : str, optional
        Name of column containing Model 2 values. If None, auto-detected.

    Returns
    -------
    significant_change : bool
        True if any feature shows noticeable or strong change.
    """

    required_cols = {"Feature", "∆"}
    if not required_cols.issubset(feature_delta_df.columns):
        raise ValueError(
            f"feature_delta_df must contain columns {required_cols}. "
            f"Found {list(feature_delta_df.columns)}"
        )

    df = feature_delta_df.copy()

    # Auto-detect model columns if not provided
    if model1_col is None or model2_col is None:
        potential_cols = [col for col in df.columns if col not in {"Feature", "∆", "_rank", "_abs"}]
        if len(potential_cols) < 2:
            raise ValueError(
                f"Could not auto-detect model value columns. "
                f"Available columns: {list(df.columns)}. "
                f"Please specify model1_col and model2_col explicitly."
            )
        # Sort to get consistent ordering (Model 1 before Model 2)
        potential_cols.sort()
        model1_col = model1_col or potential_cols[0]
        model2_col = model2_col or potential_cols[1]
        #st.write(f"_Auto-detected columns: '{model1_col}' and '{model2_col}'_")

    # ------------------------------------------------------------------
    # Compute relative change
    # ------------------------------------------------------------------
    df["max_importance"] = df[[model1_col, model2_col]].max(axis=1)

    # Auto-compute threshold if not provided
    if min_importance is None:
        max_val = df["max_importance"].max()
        min_importance = max(max_val * 0.01, 1e-10)  # 1% of max, or very small number
        #st.write(f"_Auto-detected importance threshold: {min_importance:.2e}_")

    df["relative_change"] = df["∆"].abs() / df["max_importance"].clip(lower=1e-10)

    # Ignore features that are irrelevant in both models
    df_filtered = df[df["max_importance"] >= min_importance]
    
    if len(df_filtered) == 0:
        text_warning(f"No features meet the minimum importance threshold ({min_importance:.2e}). Showing all features.")
        df_filtered = df

    # ------------------------------------------------------------------
    # Buckets
    # ------------------------------------------------------------------
    strong = df_filtered[df_filtered["relative_change"] > 0.5]["Feature"].tolist()
    noticeable = df_filtered[
        (df_filtered["relative_change"] >= 0.25) & (df_filtered["relative_change"] <= 0.5)
    ]["Feature"].tolist()
    mild = df_filtered[
        (df_filtered["relative_change"] >= 0.10) & (df_filtered["relative_change"] < 0.25)
    ]["Feature"].tolist()
    negligible = df_filtered[df_filtered["relative_change"] < 0.10]["Feature"].tolist()

    significant_change = len(strong) > 0 or len(noticeable) > 0

    # ------------------------------------------------------------------
    # Streamlit output (more user-friendly)
    # ------------------------------------------------------------------

    summary_rows = [
        {
            "Band": "Strong change",
            "Features": ", ".join(strong) if strong else "None",
            "Count": len(strong),
        },
        {
            "Band": "Noticeable change",
            "Features": ", ".join(noticeable) if noticeable else "None",
            "Count": len(noticeable),
        },
        {
            "Band": "Mild change",
            "Features": ", ".join(mild) if mild else "None",
            "Count": len(mild),
        },
        {
            "Band": "Negligible change",
            "Features": ", ".join(negligible) if negligible else "None",
            "Count": len(negligible),
        },
    ]

    summary_df = pd.DataFrame(summary_rows)

    # Color-code the "Band" column to improve scanability.
    band_colors = {
        "Strong change": "#FB5409",
        "Noticeable change": "#FF7A36", 
        "Mild change": "#F8AB75",
        "Negligible change": "#888888",
    }

    def _style_band(col: pd.Series):
        styles = []
        for v in col:
            bg = band_colors.get(v, "")
            # Choose readable text color depending on background.
            fg = "#212121"
            styles.append(f"background-color: {bg}; color: {fg}; font-weight: 600;")
        return styles

    styled = summary_df.style.apply(_style_band, subset=["Band"]).set_properties(
        subset=["Features"], **{"white-space": "pre-wrap"}
    )

    st.dataframe(styled, use_container_width=True, hide_index=True)

    return significant_change


def compute_lime_feature_comparison(
    mean_abs_1: tuple[pd.Series, pd.Series] | pd.Series,
    mean_abs_2: tuple[pd.Series, pd.Series] | pd.Series,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Compute a global comparison between two models using LIME mean-absolute values.

    Returns
    -------
    top_feature_deltas : pd.DataFrame
        Columns:
        [
          'Feature',
          'Mean absolute LIME value (Model 1)',
          'Mean absolute LIME value (Model 2)',
          '∆'
        ]
    """
    def _extract_mean_abs(mean_abs, label: str) -> pd.DataFrame:
        series = mean_abs[0] if isinstance(mean_abs, tuple) else mean_abs
        series = pd.Series(series)
        if series.index.name is None:
            series.index.name = "feature_clean"
        return series.rename(label).reset_index().rename(columns={"index": "feature_clean"})

    feat_1 = _extract_mean_abs(mean_abs_1, "Mean absolute LIME value (Model 1)")
    feat_2 = _extract_mean_abs(mean_abs_2, "Mean absolute LIME value (Model 2)")

    print(feat_1)
    print(feat_2)
    
    feat_delta = (
        feat_1.merge(feat_2, on="feature_clean", how="outer")
        .fillna(0.0)
        .assign(
            **{
                "∆":
                    lambda d: d["Mean absolute LIME value (Model 2)"]
                            - d["Mean absolute LIME value (Model 1)"],
                "_rank":
                    lambda d: (
                        d["Mean absolute LIME value (Model 2)"]
                        - d["Mean absolute LIME value (Model 1)"]
                    ).abs(),
            }
        )
        .sort_values("_rank", ascending=False)
        .drop(columns="_rank")
        .reset_index(drop=True)
    )

    return feat_delta.head(top_n)

def compute_paxts_comparison(
    paxtsexplainer1,
    paxtsexplainer2,
    feature_names: list,
    scale_parameters: list = [-0.1, -0.05, -0.01, 0.01, 0.05, 0.1],
    top_n: int = 10,
):
    """
    Compute global comparison between two PAX-TS explanations.
    
    Parameters
    ----------
    paxtsexplainer1 : PaxTSExplainer
        Explainer for model 1
    paxtsexplainer2 : PaxTSExplainer
        Explainer for model 2
    feature_names : list
        List of feature/channel names
    scale_parameters : list, optional
        Scale parameters for perturbations
    top_n : int, optional
        Number of top features/timesteps to return
        
    Returns
    -------
    top_feature_deltas : pd.DataFrame
        Feature importance comparison
    top_timestep_deltas : pd.DataFrame
        Timestep importance comparison
    """
    
    # ===== FEATURE IMPORTANCES =====
    # Get multivariate change ratios (feature interactions)
    # Returns shape: (C, C, A, N) - averaging needed
    change_ratios_feat_1 = paxtsexplainer1.pax_ts_explainer.get_multivariate_change_ratio_high_level(
        X=paxtsexplainer1.data_array,
        scale_parameters=scale_parameters,
        seasonality=paxtsexplainer1.seasonality,
        scaler=paxtsexplainer1.scaler,
    )  # Shape: (C, C, A, N)
    
    change_ratios_feat_2 = paxtsexplainer2.pax_ts_explainer.get_multivariate_change_ratio_high_level(
        X=paxtsexplainer2.data_array,
        scale_parameters=scale_parameters,
        seasonality=paxtsexplainer2.seasonality,
        scaler=paxtsexplainer2.scaler,
    )  # Shape: (C, C, A, N)
    
    # Average across: target channels (axis 1), alphas (axis 2), samples (axis 3)
    # This gives importance of each change channel
    feat_importance_1 = np.abs(change_ratios_feat_1).mean(axis=(1, 2, 3))  # (C,)
    feat_importance_2 = np.abs(change_ratios_feat_2).mean(axis=(1, 2, 3))  # (C,)
    
    # Create feature comparison DataFrame
    feat_df_1 = pd.DataFrame({
        'Feature': feature_names,
        'Mean Importance (Model 1)': feat_importance_1
    })
    feat_df_2 = pd.DataFrame({
        'Feature': feature_names,
        'Mean Importance (Model 2)': feat_importance_2
    })
    
    feat_delta = (
        feat_df_1.merge(feat_df_2, on='Feature', how='outer')
        .fillna(0.0)
        .assign(**{
            '∆': 
                lambda d: d['Mean Importance (Model 2)'] - d['Mean Importance (Model 1)'],
            '_rank': 
                lambda d: (d['Mean Importance (Model 2)'] - d['Mean Importance (Model 1)']).abs()
        })
        .sort_values('_rank', ascending=False)
        .drop(columns='_rank')
        .reset_index(drop=True)
    )
    
    # ===== TIMESTEP IMPORTANCES =====
    # Create indexed POIs for all timesteps in backhorizon
    change_pois_indexed = [
        "IndexedValue_" + str(i) for i in range(paxtsexplainer1.backhorizon)
    ]
    target_pois_indexed = [
        "IndexedValue_" + str(i) for i in range(paxtsexplainer1.horizon)
    ]
    
    # Get relative change ratios for timesteps
    change_ratios_1, _ = paxtsexplainer1.pax_ts_explainer.get_relative_change_ratio(
        X=paxtsexplainer1.data_array,
        target_pois=target_pois_indexed,
        change_pois=change_pois_indexed,
        scale_parameters=scale_parameters,
        seasonality=paxtsexplainer1.seasonality,
        scaler=paxtsexplainer1.scaler,
    )  # Shape: (P, A, T, N, C)
    
    change_ratios_2, _ = paxtsexplainer2.pax_ts_explainer.get_relative_change_ratio(
        X=paxtsexplainer2.data_array,
        target_pois=target_pois_indexed,
        change_pois=change_pois_indexed,
        scale_parameters=scale_parameters,
        seasonality=paxtsexplainer2.seasonality,
        scaler=paxtsexplainer2.scaler,
    )  # Shape: (P, A, T, N, C)
    
    # Average over: alphas (A), target_pois (T), samples (N), channels (C)
    timestep_importance_1 = np.abs(change_ratios_1).mean(axis=(1, 2, 3, 4))  # (P,)
    timestep_importance_2 = np.abs(change_ratios_2).mean(axis=(1, 2, 3, 4))  # (P,)
    
    # Create timestep comparison DataFrame
    P = change_ratios_1.shape[0]
    timestep_df_1 = pd.DataFrame({
        'Time step': range(P),
        'Mean Importance (Model 1)': timestep_importance_1
    })
    timestep_df_2 = pd.DataFrame({
        'Time step': range(P),
        'Mean Importance (Model 2)': timestep_importance_2
    })
    
    timestep_delta = (
        timestep_df_1.merge(timestep_df_2, on='Time step', how='outer')
        .fillna(0.0)
        .assign(**{
            '∆': 
                lambda d: d['Mean Importance (Model 2)'] - d['Mean Importance (Model 1)'],
            '_rank': 
                lambda d: (d['Mean Importance (Model 2)'] - d['Mean Importance (Model 1)']).abs()
        })
        .sort_values('_rank', ascending=False)
        .drop(columns='_rank')
        .reset_index(drop=True)
    )
    
    return feat_delta.head(top_n), timestep_delta.head(top_n)