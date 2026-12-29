"""
Visualization Module for the Sparse Matrix Multivariable Regression Pipeline.
Generates all 16 PRD-mandated visualizations with publication-ready styling.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set clean aesthetic styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def ensure_fig_dir(output_dir="figures"):
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_01_missing_value_percentage(missing_series, output_dir="figures"):
    """Fig 1: Missing-value percentage chart."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(10, 5))
    missing_series = missing_series.sort_values(ascending=True)
    bars = ax.barh(missing_series.index, missing_series.values, color="#2b5c8f", edgecolor="#1a365d")
    ax.set_xlabel("Missing Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 1: Missing-Value Percentage Across Transportation Features", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, max(max(missing_series.values, default=10) * 1.15, 10))
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(output_dir, "01_missing_value_percentage.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_02_dataset_distributions(df, output_dir="figures"):
    """Fig 2: Dataset distribution plots."""
    ensure_fig_dir(output_dir)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    cols = ["distance_km", "cargo_weight", "avg_speed", "elevation_gain", "co2_emission", "travel_time"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for ax, col, color in zip(axes.flatten(), cols, colors):
        if col in df.columns:
            sns.histplot(df[col], kde=True, ax=ax, color=color, bins=35, edgecolor="none", alpha=0.6)
            ax.set_title(f"Distribution of {col}", fontsize=11, fontweight="bold")
            ax.set_xlabel(col, fontsize=10)
            ax.set_ylabel("Count", fontsize=10)
    plt.suptitle("Figure 2: Key Transportation & Emission Feature Distributions", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "02_dataset_distributions.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_03_sparsity_visualization(sparsity_rates, output_dir="figures"):
    """Fig 3: Sparsity visualization."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rates = np.array(sparsity_rates) * 100
    observed = 100 - rates
    ax.bar(range(len(rates)), observed, label="Observed Cells (%)", color="#2ca02c", alpha=0.8)
    ax.bar(range(len(rates)), rates, bottom=observed, label="Sparse/Missing Cells (%)", color="#d62728", alpha=0.8)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([f"{int(r)}%" for r in rates], fontsize=10)
    ax.set_xlabel("Target Sparsity Injected", fontsize=11, fontweight="bold")
    ax.set_ylabel("Matrix Proportions (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 3: Controlled Matrix Sparsity Regimes (0% to 60%)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    path = os.path.join(output_dir, "03_sparsity_visualization.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_04_sparse_matrix_heatmap(X_sample_mask, output_dir="figures"):
    """Fig 4: Sparse matrix heatmap/visualization."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(10, 6))
    # Display 100 shipments x features pattern
    sns.heatmap(X_sample_mask.iloc[:80, :15], cbar=False, cmap=["#f7f7f7", "#204a87"], ax=ax, linewidths=0.5, linecolor="#eeeeee")
    ax.set_title("Figure 4: Sparse Cargo Matrix Representation (Blue = Observed, White = Missing)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Transportation Predictors", fontsize=11, fontweight="bold")
    ax.set_ylabel("Shipment Index", fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(output_dir, "04_sparse_matrix_heatmap.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_05_07_sparsity_curves(sparsity_results_df, output_dir="figures"):
    """Fig 5, 6, 7: R2, MAE, and RMSE vs. sparsity."""
    ensure_fig_dir(output_dir)
    paths = []
    metrics = [
        ("R2", "Figure 5: Prediction R² vs. Matrix Sparsity Rate", "R² Score", "05_r2_vs_sparsity.png"),
        ("MAE", "Figure 6: Prediction MAE vs. Matrix Sparsity Rate", "Mean Absolute Error (kg CO₂)", "06_mae_vs_sparsity.png"),
        ("RMSE", "Figure 7: Prediction RMSE vs. Matrix Sparsity Rate", "Root Mean Squared Error (kg CO₂)", "07_rmse_vs_sparsity.png"),
    ]
    for metric, title, ylabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for pipeline in sparsity_results_df["Pipeline"].unique():
            sub = sparsity_results_df[sparsity_results_df["Pipeline"] == pipeline].sort_values("Sparsity")
            marker = "o" if "CWIR" in pipeline else "s"
            color = "#1f77b4" if "CWIR" in pipeline else "#d62728"
            ax.plot(sub["Sparsity"] * 100, sub[metric], marker=marker, linewidth=2.2, label=pipeline, color=color)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
        ax.set_xlabel("Matrix Sparsity (%)", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=10)
        plt.tight_layout()
        p = os.path.join(output_dir, filename)
        fig.savefig(p, dpi=300)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_08_residual_distribution(residuals_dict, output_dir="figures"):
    """Fig 8: Residual distribution."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#d62728", "#1f77b4"]
    for (name, res), color in zip(residuals_dict.items(), colors):
        sns.kdeplot(res, label=f"{name} (μ={np.mean(res):.2f}, σ={np.std(res):.2f})", ax=ax, linewidth=2.2, color=color)
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    ax.set_title("Figure 8: Error Residual Distribution (y_true - y_pred)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Residual Error (kg CO₂)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "08_residual_distribution.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_09_predicted_vs_actual(y_true, y_pred, title_suffix="", output_dir="figures"):
    """Fig 9: Predicted vs. actual CO2."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 8))
    # Subsample for clear scatter rendering
    idx = np.random.choice(len(y_true), min(2500, len(y_true)), replace=False)
    ax.scatter(y_true[idx], y_pred[idx], alpha=0.35, color="#1f77b4", edgecolors="none", s=25)
    min_v = min(y_true.min(), y_pred.min())
    max_v = max(y_true.max(), y_pred.max())
    ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=2, label="Ideal 1:1 Line")
    ax.set_title(f"Figure 9: Predicted vs. Actual CO₂ Emissions {title_suffix}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Actual CO₂ Emissions (kg CO₂)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted CO₂ Emissions (kg CO₂)", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "09_predicted_vs_actual.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_10_residual_bias_comparison(bias_df, output_dir="figures"):
    """Fig 10: Residual bias comparison."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(bias_df["Pipeline"], bias_df["Residual_Bias"], color=["#d62728", "#2ca02c", "#1f77b4"], width=0.45)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Figure 10: Residual Bias on Imputed Subsets (Systematic Distortion Check)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Residual Bias (kg CO₂)", fontsize=11, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width()/2, h, f"{h:.3f}", ha="center", va=va, fontsize=10, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "10_residual_bias_comparison.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_11_lref_latent_space(lane_embeddings, output_dir="figures"):
    """Fig 11: LREF latent-space visualization."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        lane_embeddings["LREF_dim_1"],
        lane_embeddings["LREF_dim_2"],
        c=lane_embeddings.get("mean_distance", np.arange(len(lane_embeddings))),
        cmap="viridis",
        alpha=0.8,
        edgecolors="k",
        s=45
    )
    plt.colorbar(scatter, ax=ax, label="Corridor Distance (km)")
    ax.set_title("Figure 11: LREF Latent Route Corridor Embeddings (Dimensions 1 & 2)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Latent Route Factor 1", fontsize=11, fontweight="bold")
    ax.set_ylabel("Latent Route Factor 2", fontsize=11, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "11_lref_latent_space.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_12_cold_start_comparison(cold_start_results_df, output_dir="figures"):
    """Fig 12: Cold-start prediction comparison."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cold_start_results_df))
    w = 0.35
    ax.bar(x - w/2, cold_start_results_df["MAE"], width=w, label="MAE (kg CO₂)", color="#2b5c8f")
    ax.bar(x + w/2, cold_start_results_df["RMSE"], width=w, label="RMSE (kg CO₂)", color="#e07a5f")
    ax.set_xticks(x)
    ax.set_xticklabels(cold_start_results_df["Method"], fontsize=10, fontweight="bold")
    ax.set_ylabel("Error Metric (kg CO₂)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 12: Cold-Start Lane Emission Prediction Performance", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "12_cold_start_comparison.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_13_prediction_intervals(y_true, y_pred, ci_lower, ci_upper, output_dir="figures", n_samples=50):
    """Fig 13: Prediction interval visualization."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(12, 5))
    x_idx = np.arange(n_samples)
    y_t = y_true[:n_samples]
    y_p = y_pred[:n_samples]
    l_b = ci_lower[:n_samples]
    u_b = ci_upper[:n_samples]
    
    ax.fill_between(x_idx, l_b, u_b, color="#3470a3", alpha=0.25, label="95% Calibrated Prediction Interval")
    ax.plot(x_idx, y_p, color="#1f4e78", linewidth=2, label="CWIR Model Prediction (ŷ)")
    ax.scatter(x_idx, y_t, color="#e63946", s=35, zorder=5, label="Actual CO₂ (Ground Truth)")
    ax.set_title("Figure 13: Uncertainty-Calibrated Prediction Intervals on Logistics Shipments", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Shipment Index", fontsize=11, fontweight="bold")
    ax.set_ylabel("Emissions (kg CO₂)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "13_prediction_intervals.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_14_audit_flag_distribution(audit_df, output_dir="figures"):
    """Fig 14: Audit-flag distribution."""
    ensure_fig_dir(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Pie chart of audit categories
    status_counts = audit_df["audit_status"].value_counts()
    colors = ["#2ca02c", "#d62728", "#ff7f0e"]
    axes[0].pie(status_counts.values, labels=status_counts.index, autopct="%1.1f%%", colors=colors[:len(status_counts)], startangle=140)
    axes[0].set_title("Audit Review Status Breakdown", fontsize=12, fontweight="bold")
    
    # Histogram of discrepancy z-scores by flag status
    sns.histplot(data=audit_df, x="z_score", hue="audit_status", palette="Set1", ax=axes[1], bins=35, element="step")
    axes[1].axvline(1.96, color="black", linestyle="--", label="95% CI Boundary (z=1.96)")
    axes[1].set_title("Standardized Discrepancy (Z-Score) Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("|y_reported - ŷ| / σ_uncertainty", fontsize=11)
    axes[1].legend(loc="upper right")
    
    plt.suptitle("Figure 14: Scope-3 Carrier Carbon Audit Flagging Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "14_audit_flag_distribution.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_15_feature_importance(feature_names, importances, output_dir="figures"):
    """Fig 15: Feature importance / SHAP plots."""
    ensure_fig_dir(output_dir)
    fig, ax = plt.subplots(figsize=(9, 6))
    df_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=True)
    bars = ax.barh(df_imp["Feature"], df_imp["Importance"], color="#2b5c8f", edgecolor="#1a365d")
    ax.set_title("Figure 15: Multivariable Feature Importance for Transportation CO₂ Emissions", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance / Explained Variance Impact", fontsize=11, fontweight="bold")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(output_dir, "15_feature_importance.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_16_ablation_study(ablation_df, output_dir="figures"):
    """Fig 16: Ablation-study comparison."""
    ensure_fig_dir(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # R2 comparison
    axes[0].bar(ablation_df["Experiment"], ablation_df["R2"], color="#1f77b4", width=0.45)
    axes[0].set_ylabel("R² Score", fontsize=11, fontweight="bold")
    axes[0].set_title("Ablation: Predictive Accuracy (R²)", fontsize=12, fontweight="bold")
    for idx, v in enumerate(ablation_df["R2"]):
        axes[0].text(idx, v + 0.01, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
        
    # MAE comparison
    axes[1].bar(ablation_df["Experiment"], ablation_df["MAE"], color="#e07a5f", width=0.45)
    axes[1].set_ylabel("MAE (kg CO₂)", fontsize=11, fontweight="bold")
    axes[1].set_title("Ablation: Prediction Error (MAE)", fontsize=12, fontweight="bold")
    for idx, v in enumerate(ablation_df["MAE"]):
        axes[1].text(idx, v + 0.5, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
        
    plt.suptitle("Figure 16: Ablation Study Comparison Across Pipeline Configurations", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "16_ablation_study.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_speed_bin_residuals_heatmap(df_eval, speed_col="avg_speed", output_dir="figures"):
    """
    Model Residuals Binning for Speed Profile Heatmap.
    Analyzes model mean residuals across discrete speed bins to verify non-linear speed calibration.
    """
    ensure_fig_dir(output_dir)
    df_temp = df_eval.copy()
    df_temp["Speed_Bin"] = pd.cut(df_temp[speed_col], bins=10)
    
    residual_cols = [c for c in df_temp.columns if c.endswith("_Residual")]
    if not residual_cols:
        return None
        
    heatmap_data = df_temp.groupby("Speed_Bin", observed=False)[residual_cols].mean()
    heatmap_data.columns = [c.replace("_Residual", "") for c in residual_cols]
    heatmap_matrix = heatmap_data.T
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(heatmap_matrix, fmt=".2f", cmap="coolwarm", center=0, annot=True, linewidths=0.5,
                cbar_kws={'label': 'Mean Residuals (Actual - Predicted)'}, ax=ax)
    ax.set_title("Model Performance by Speed Bin (Mean Residuals: Actual - Predicted)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Speed Bins (km/h)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Models", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(output_dir, "model_residuals_speed_binning.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dynamic_co2_distribution(df):
    """Generates dynamic CO2 distribution figure from filtered dataframe."""
    fig, ax = plt.subplots(figsize=(8, 4))
    if "co2_emission" in df.columns and len(df) > 0:
        sns.histplot(df["co2_emission"], kde=True, ax=ax, color="#1e40af", bins=35, edgecolor="none", alpha=0.6)
        mean_val = df["co2_emission"].mean()
        median_val = df["co2_emission"].median()
        ax.axvline(mean_val, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.1f} kg")
        ax.axvline(median_val, color="#0d9488", linestyle=":", linewidth=1.5, label=f"Median: {median_val:.1f} kg")
        ax.set_title("Scope-3 CO₂ Emission Distribution (Filtered Subset)", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Emissions (kg CO₂)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Shipment Frequency", fontsize=10, fontweight="bold")
        ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    return fig


def plot_dynamic_vehicle_emissions(df):
    """Generates mean CO2 emission by vehicle classification."""
    fig, ax = plt.subplots(figsize=(7, 4))
    if "vehicle_type" in df.columns and "co2_emission" in df.columns and len(df) > 0:
        veh_map = {0: "Light Commercial (LCV)", 1: "Medium Duty (MDT)", 2: "Heavy Duty (HDT)"}
        df_sub = df.copy()
        df_sub["Vehicle_Name"] = df_sub["vehicle_type"].map(veh_map).fillna("Unknown")
        avg_veh = df_sub.groupby("Vehicle_Name")["co2_emission"].mean().reset_index()
        bars = ax.bar(avg_veh["Vehicle_Name"], avg_veh["co2_emission"], color=["#3b82f6", "#0d9488", "#1e40af"], width=0.45)
        ax.set_title("Mean CO₂ Emissions by Vehicle Type", fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel("Mean Emissions (kg CO₂)", fontsize=10, fontweight="bold")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 2, f"{h:.1f} kg", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_dynamic_distance_vs_co2(df, max_points=2000):
    """Scatter plot of Distance vs CO2 with trendline."""
    fig, ax = plt.subplots(figsize=(8, 4))
    if "distance_km" in df.columns and "co2_emission" in df.columns and len(df) > 0:
        sample_df = df.sample(min(len(df), max_points), random_state=42) if len(df) > max_points else df
        ax.scatter(sample_df["distance_km"], sample_df["co2_emission"], alpha=0.35, color="#2563eb", s=15, edgecolors="none")
        ax.set_title("Trip Distance vs. Observed Scope-3 CO₂ Emissions", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Trip Distance (km)", fontsize=10, fontweight="bold")
        ax.set_ylabel("CO₂ Emissions (kg)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_dynamic_shipment_interval(pred_val, ci_lower, ci_upper, reported_emission, status_color):
    """Plots calibrated interval vs reported emissions for dynamic audit."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(
        [1], [pred_val],
        yerr=[[pred_val - ci_lower], [ci_upper - pred_val]],
        fmt='o', color='#1e40af', ecolor='#1e40af', elinewidth=2.5, capsize=6,
        label=f'Model Prediction ({pred_val:.1f} kg)'
    )
    ax.scatter([1], [reported_emission], color=status_color, s=120, zorder=5, label=f'Reported/Actual ({reported_emission:.1f} kg)')
    ax.axhspan(ci_lower, ci_upper, color='#2563eb', alpha=0.12, label='95% Calibrated Confidence Band')
    ax.set_xlim(0.6, 1.4)
    ax.set_xticks([1])
    ax.set_xticklabels(["Audited Shipment"], fontsize=10, fontweight="bold")
    ax.set_ylabel("CO₂ Emissions (kg)", fontsize=10, fontweight="bold")
    ax.set_title("Calibrated Prediction Interval vs Reported Value", fontsize=11, fontweight="bold")
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout()
    return fig


def plot_dynamic_physics_workload(input_df):
    """Bar chart decomposing physical activity proxies."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ton_km_val = float(input_df["ton_km"].iloc[0]) if "ton_km" in input_df.columns else 0.0
    aero_val = float(input_df["aero_drag_proxy"].iloc[0]) / 50.0 if "aero_drag_proxy" in input_df.columns else 0.0
    climb_val = float(input_df["climbing_work"].iloc[0]) if "climbing_work" in input_df.columns and not pd.isna(input_df["climbing_work"].iloc[0]) else 0.0

    labels = ["Freight Work\n(Ton-km)", "Aerodynamic\nDrag (v²/50)", "Climbing Work\n(Mass x Gain)"]
    vals = [ton_km_val, aero_val, climb_val]
    bars = ax.bar(labels, vals, color=["#2563eb", "#0d9488", "#d97706"], width=0.45)
    ax.set_title("Physical Activity Workload Proxies", fontsize=11, fontweight="bold")
    ax.set_ylabel("Work Magnitude Proxy", fontsize=10, fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_dynamic_consolidation(standalone_emissions, consolidated_emission, cargo_weights, cap=30.0):
    """Side-by-side visualization of individual trips vs consolidated shared truck."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'width_ratios': [2.2, 1]})
    
    n = len(standalone_emissions)
    labels = [f"Shipment #{i+1}\n({cargo_weights[i]:.1f}t)" for i in range(n)]
    labels.append("Consolidated\nTruck")
    
    values = list(standalone_emissions) + [consolidated_emission]
    colors = ["#94a3b8"] * n + ["#16a34a"]
    
    bars = ax1.bar(labels, values, color=colors, width=0.52, edgecolor="#334155", linewidth=0.8)
    ax1.set_ylabel("CO₂ Emissions (kg)", fontsize=10, fontweight="bold")
    ax1.set_title("Trip Emissions: Separate Deliveries vs Consolidated Truck", fontsize=11, fontweight="bold")
    
    total_separate = sum(standalone_emissions)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + (max(values) * 0.02), f"{h:.1f} kg", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        
    ax1.axhline(total_separate, color="#dc2626", linestyle="--", alpha=0.75, label=f"Unconsolidated Sum: {total_separate:.1f} kg")
    ax1.legend(loc="upper left", fontsize=9)
    
    # Capacity Gauge on ax2
    tot_cargo = sum(cargo_weights)
    cap_util = (tot_cargo / cap) * 100
    gauge_color = "#16a34a" if tot_cargo <= cap else "#dc2626"
    
    ax2.bar(["Payload\nUtilization"], [min(cap_util, 120)], color=gauge_color, width=0.4, edgecolor="#334155")
    ax2.axhline(100, color="#dc2626", linestyle="--", linewidth=1.5, label="Max Capacity (100%)")
    ax2.set_ylabel("Capacity %", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(120, cap_util * 1.15))
    ax2.set_title(f"Truck Load: {tot_cargo:.1f}t / {cap:.1f}t", fontsize=11, fontweight="bold")
    ax2.text(0, min(cap_util, 110) / 2, f"{cap_util:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=11)
    ax2.legend(loc="upper right", fontsize=8)
    
    plt.tight_layout()
    return fig


def plot_dynamic_shapley_allocation(shipment_labels, alone_vals, shapley_vals, tkm_vals, mass_vals, lb_vals=None, claimed_vals=None):
    """Grouped bar chart comparing the 4 allocation methods alongside standalone and claimed emissions."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    
    n = len(shipment_labels)
    x = np.arange(n)
    width = 0.18
    
    ax.bar(x - 1.5 * width, alone_vals, width, label="Standalone v({i})", color="#64748b", alpha=0.8)
    ax.bar(x - 0.5 * width, shapley_vals, width, label="Law-Shapley (Proposed)", color="#2563eb")
    ax.bar(x + 0.5 * width, tkm_vals, width, label="Ton-km Proportional", color="#d97706")
    ax.bar(x + 1.5 * width, mass_vals, width, label="Mass Proportional", color="#0d9488")
    
    if claimed_vals is not None and len(claimed_vals) == n:
        ax.scatter(x - 0.5 * width, claimed_vals, color="#dc2626", s=90, zorder=5, marker="D", label="Carrier Invoiced / Claimed")
        
    if lb_vals is not None and len(lb_vals) == n:
        for i in range(n):
            ax.hlines(lb_vals[i], x[i] - 1.8 * width, x[i] + 1.8 * width, color="#b91c1c", linestyle=":", linewidth=2.2, label="Incremental Lower Bound LB_i" if i == 0 else "")
            
    ax.set_ylabel("Allocated CO₂ (kg)", fontsize=10, fontweight="bold")
    ax.set_title("Fair Emission Allocation Comparison across Shippers", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(shipment_labels, fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    
    plt.tight_layout()
    return fig



