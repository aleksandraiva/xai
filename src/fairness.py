import numpy as np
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


def evaluate_fairness(
    y_true, 
    y_pred, 
    sensitive_attr, 
    spd_threshold=0.1, 
    di_low=0.8, 
    di_high=1.25,
    visualize = True
):
    """
    Evaluate fairness using Fairlearn with visualization and textual report.
    
    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    sensitive_attr : array-like
        Protected / sensitive attribute (e.g., country, gender, etc.).
    spd_threshold : float
        Acceptable absolute threshold for SPD & EOD.
    di_low, di_high : float
        Acceptable interval for DI.
        
    Returns
    -------
    mf : fairlearn.metrics.MetricFrame
        MetricFrame with per-group metrics.
    fairness_dict : dict
        Dictionary with overall SPD, EOD, DI.
    """

    # Metrics computed per group
    metrics = {
        "accuracy": accuracy_score,
        "selection_rate": selection_rate,
        "TPR": true_positive_rate,
        "FPR": false_positive_rate,
    }

    mf = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attr
    )

    print("\n=== Overall Metrics ===")
    print(mf.overall)

    print("\n=== Group Metrics ===")
    print(mf.by_group)

    # Global fairness metrics (need sensitive_features explicitly)
    spd = demographic_parity_difference(
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attr
    )
    di = demographic_parity_ratio(
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attr
    )
    eod = equalized_odds_difference(
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_attr
    )

    print("\n\n=== FAIRNESS REPORT ===")

    # SPD
    if abs(spd) <= spd_threshold:
        print(f"SPD = {spd:.3f} → Fair (≤ {spd_threshold})")
    else:
        print(f"SPD = {spd:.3f} → Unfair (>|{spd_threshold}|). Large group disparity.")

    # DI
    if di_low <= di <= di_high:
        print(f"DI = {di:.3f} → Fair within [{di_low}, {di_high}]")
    else:
        print(f"DI = {di:.3f} → Unfair. Outside acceptable interval [{di_low}, {di_high}].")

    # EOD
    if abs(eod) <= spd_threshold:
        print(f"EOD = {eod:.3f} → Fair")
    else:
        print(f"EOD = {eod:.3f} → Unfair. Different error rates between groups.")
    
    if visualize:
    # Visualization (3 panels)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        # (1) Accuracy by group
        axes[0].bar(mf.by_group.index, mf.by_group["accuracy"], color="#1e88e5")
        axes[0].set_title("Accuracy by Group")
        axes[0].set_ylabel("Accuracy")
        axes[0].tick_params(axis="x", rotation=45)

        # (2) Selection Rate by group
        axes[1].bar(mf.by_group.index, mf.by_group["selection_rate"], color="#43a047")
        axes[1].set_title("Selection Rate by Group")
        axes[1].set_ylabel("Selection Rate")
        axes[1].tick_params(axis="x", rotation=45)

        # (3) Fairness metrics bar
        fairness_vals = [spd, eod, di]
        fairness_labels = ["SPD", "EOD", "DI"]

        colors = []
        for val, label in zip(fairness_vals, fairness_labels):
            if label in ["SPD", "EOD"]:
                colors.append("#43a047" if abs(val) <= spd_threshold else "#e53935")
            else:  # DI
                colors.append("#43a047" if di_low <= val <= di_high else "#e53935")

        axes[2].bar(fairness_labels, fairness_vals, color=colors)
        axes[2].set_title("Fairness Metrics Overview")
        plt.tight_layout()
        plt.show()

    return mf, {"SPD": spd, "EOD": eod, "DI": di}


def evaluate_fairness_pair(
    y_true,
    y_pred,
    sensitive_attr,
    group_a,
    group_b,
    spd_threshold=0.1,
    di_low=0.8,
    di_high=1.25,
):
    """
    Select group_a and group_b from the protected variables.
    Evaluate fairness only on these two groups and additionally
    plot a side-by-side metric comparison (Accuracy, Selection Rate, TPR, FPR).
    """

    sensitive_attr = np.asarray(sensitive_attr)

    # Filter to only these two groups
    mask = (sensitive_attr == group_a) | (sensitive_attr == group_b)

    y_true_f = np.asarray(y_true)[mask]
    y_pred_f = np.asarray(y_pred)[mask]
    sens_f   = sensitive_attr[mask]

    print(f"\n=== Pairwise Fairness: {group_a} vs {group_b} ===")
    print(f"Samples kept: {mask.sum()} / {len(sensitive_attr)}")

    # Re-use the global fairness evaluation (but now only for the 2 groups)
    mf, fair_metrics = evaluate_fairness(
        y_true=y_true_f,
        y_pred=y_pred_f,
        sensitive_attr=sens_f,
        spd_threshold=spd_threshold,
        di_low=di_low,
        di_high=di_high,
        visualize=False
    )

    # group_a vs group_b metric comparison
    # metric names we want to compare
    metric_names = ["accuracy", "selection_rate", "TPR", "FPR"]
    pretty_labels = ["Accuracy", "Selection Rate", "TPR", "FPR"]

    metrics_a = [mf.by_group.loc[group_a, m] for m in metric_names]
    metrics_b = [mf.by_group.loc[group_b, m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(x - width/2, metrics_a, width, label=str(group_a), color="#1e88e5")
    plt.bar(x + width/2, metrics_b, width, label=str(group_b), color="#ff9800")

    plt.xticks(x, pretty_labels, rotation=30, ha="right")
    plt.ylabel("Metric Value")
    plt.title(f"{group_a} vs {group_b} – Metric Comparison")
    plt.ylim(0, 1.1)
    plt.legend()

    # add value labels
    for i, v in enumerate(metrics_a):
        plt.text(x[i] - width/2, v + 0.02, f"{v:.2f}", ha='center', fontsize=9)
    for i, v in enumerate(metrics_b):
        plt.text(x[i] + width/2, v + 0.02, f"{v:.2f}", ha='center', fontsize=9)

    plt.tight_layout()
    plt.show()

    # sample counts per group
    n_a = (sens_f == group_a).sum()
    n_b = (sens_f == group_b).sum()
    print(f"\nSample counts: {group_a} = {n_a}, {group_b} = {n_b}")

    return mf, fair_metrics