import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference,
    equalized_odds_difference,
    demographic_parity_ratio,
    true_positive_rate,
    false_positive_rate,
)

def evaluate_fairness(y_true, y_pred, sensitive_attr, spd_threshold=0.1, di_low=0.8, di_high=1.25):
    """
    Evaluate fairness metrics.
    Visualizes ONLY the Top 5 and Bottom 5 groups if there are too many categories,
    ensuring the chart remains compact and readable.
    """
    # Ensure inputs are binary/int
    y_true = np.array(y_true).astype(int)
    y_pred = np.array(y_pred).astype(int)
    
    # 1. Compute Metrics using FairLearn
    metrics = {
        "accuracy": accuracy_score,
        "selection_rate": selection_rate, # "Success" rate
        "TPR": true_positive_rate,
    }

    mf = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attr
    )

    # 2. Global Fairness Metrics
    spd = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_attr)
    di = demographic_parity_ratio(y_true, y_pred, sensitive_features=sensitive_attr)
    eod = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_attr)

    # 3. Text Report (Simplified for LLM consumption)
    report = "### ⚖️ Fairness Analysis Report\n\n"
    
    report += "**Global Metrics (The 'Check Engine' Lights):**\n"
    # SPD
    status = "✅ Fair" if abs(spd) <= spd_threshold else f"⚠️ BIAS DETECTED (> {spd_threshold})"
    report += f"- **SPD (Statistical Parity):** {spd:.4f} → {status}\n  *(Gap between best and worst group)*\n"
    
    # DI
    status = "✅ Fair" if di_low <= di <= di_high else f"⚠️ BIAS DETECTED (Not 0.8-1.25)"
    report += f"- **DI (Disparate Impact):** {di:.4f} → {status}\n  *(Ratio of worst to best group)*\n"
    
    # EOD
    status = "✅ Fair" if abs(eod) <= spd_threshold else f"⚠️ BIAS DETECTED (> {spd_threshold})"
    report += f"- **EOD (Equalized Odds):** {eod:.4f} → {status}\n  *(Difference in error rates)*\n\n"

    # Identify Best and Worst Groups (for context)
    sr = mf.by_group["selection_rate"].sort_values()
    worst_grp = sr.index[0]
    best_grp = sr.index[-1]
    report += f"**Key Disparity:**\n"
    report += f"- **Most Favored Group:** '{best_grp}' (Success Rate: {sr.iloc[-1]:.2f})\n"
    report += f"- **Least Favored Group:** '{worst_grp}' (Success Rate: {sr.iloc[0]:.2f})\n"

    # 4. Compact "Extremes" Visualization
    # If we have > 10 groups, only plot Top 5 and Bottom 5
    n_groups = len(mf.by_group)
    
    if n_groups > 10:
        # Sort by Selection Rate (to show Bias)
        sorted_df = mf.by_group.sort_values("selection_rate", ascending=True)
        # Take bottom 5 and top 5
        bottom_5 = sorted_df.head(5)
        top_5 = sorted_df.tail(5)
        # Combine
        plot_df = pd.concat([bottom_5, top_5])
        title_suffix = "(Showing Bottom 5 & Top 5 Only)"
    else:
        plot_df = mf.by_group.sort_values("selection_rate", ascending=True)
        title_suffix = "(All Groups)"

    # Create Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot A: Selection Rate (The Bias Gap)
    colors = ['red'] * 5 + ['green'] * 5 if n_groups > 10 else '#1e88e5'
    plot_df["selection_rate"].plot(kind="barh", ax=axes[0], color=colors, width=0.7)
    axes[0].set_title(f"Success Rate by Group {title_suffix}", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Positive Prediction Rate")
    axes[0].set_xlim(0, 1.05)
    
    # Add separating line if split
    if n_groups > 10:
        axes[0].axhline(y=4.5, color='gray', linestyle='--', linewidth=1)
        axes[0].text(0.5, 4.5, " ... (Middle Groups Hidden) ... ", 
                     ha='center', va='center', backgroundcolor='white', fontsize=9)

    # Plot B: Accuracy (Is the model wrong, or just reflecting reality?)
    plot_df["accuracy"].plot(kind="barh", ax=axes[1], color="#43a047", width=0.7)
    axes[1].set_title(f"Model Accuracy {title_suffix}", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Accuracy Score")
    axes[1].set_xlim(0, 1.05)
    
    plt.tight_layout()
    
    return report, fig