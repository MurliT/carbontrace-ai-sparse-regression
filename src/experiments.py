"""
Unified Experiment Runner and Pipeline Orchestrator.
Executes all PRD phases, saves all models, results CSVs, and publication figures.
"""

import os
import sys
from pathlib import Path

# Add project root directory to sys.path to allow running as a script directly
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.impute import SimpleImputer

from src.data_processing import (
    load_raw_dataset,
    clean_and_augment_data,
    get_feature_lists,
    inject_controlled_sparsity,
    convert_to_sparse_cargo_matrix,
    split_lane_cold_start
)
from src.models import (
    calculate_metrics,
    evaluate_ci_coverage,
    get_model_registry
)
from src.cwir import (
    CWIRPipeline,
    ConfidenceWeightedImputer
)
from src.lref import (
    LatentRouteEmbeddingFactorizer
)
from src.audit import (
    simulate_carrier_reported_emissions,
    generate_audit_flags,
    evaluate_audit_system
)
from src.visualizations import (
    plot_01_missing_value_percentage,
    plot_02_dataset_distributions,
    plot_03_sparsity_visualization,
    plot_04_sparse_matrix_heatmap,
    plot_05_07_sparsity_curves,
    plot_08_residual_distribution,
    plot_09_predicted_vs_actual,
    plot_10_residual_bias_comparison,
    plot_11_lref_latent_space,
    plot_12_cold_start_comparison,
    plot_13_prediction_intervals,
    plot_14_audit_flag_distribution,
    plot_15_feature_importance,
    plot_16_ablation_study,
    plot_speed_bin_residuals_heatmap
)


def run_full_pipeline(sample_size=None, random_state=42):
    """
    Executes the complete experimental suite and writes all required artifacts.
    """
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    print("=" * 70)
    print("PHASE 1 & 2: Dataset Quality Analysis, Cleaning, & Lane Clustering")
    print("=" * 70)
    df_raw = load_raw_dataset()
    if sample_size is not None and len(df_raw) > sample_size:
        df_raw = df_raw.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        
    print(f"Loaded raw dataset with shape: {df_raw.shape}")
    
    # 1. Data Quality Report
    stats_list = []
    for col in df_raw.columns:
        s = df_raw[col]
        stats_list.append({
            "Column": col,
            "DataType": str(s.dtype),
            "Non_Null_Count": int(s.count()),
            "Null_Count": int(s.isnull().sum()),
            "Null_Percentage": float(s.isnull().mean() * 100),
            "Zero_Count": int((s == 0).sum()),
            "Zero_Percentage": float((s == 0).mean() * 100),
            "Mean": float(s.mean()) if np.issubdtype(s.dtype, np.number) else np.nan,
            "Std": float(s.std()) if np.issubdtype(s.dtype, np.number) else np.nan,
            "Min": float(s.min()) if np.issubdtype(s.dtype, np.number) else np.nan,
            "Max": float(s.max()) if np.issubdtype(s.dtype, np.number) else np.nan
        })
    dq_df = pd.DataFrame(stats_list)
    dq_df.to_csv("results/data_quality_report.csv", index=False)
    print("Saved results/data_quality_report.csv")
    
    # Missing values report
    missing_series = df_raw.isnull().mean() * 100
    missing_report = pd.DataFrame({
        "Feature": missing_series.index,
        "Missing_Percent": missing_series.values
    })
    missing_report.to_csv("results/missing_values_report.csv", index=False)
    print("Saved results/missing_values_report.csv")
    
    # Clean and augment with KMeans logistics hubs & lanes
    df_clean, orig_km, dest_km = clean_and_augment_data(df_raw, n_hubs=20, random_state=random_state)
    df_clean.to_csv("data/processed/transportation_cleaned.csv", index=False)
    print("Saved data/processed/transportation_cleaned.csv")
    
    # Save preprocessing pipeline
    joblib.dump({"orig_kmeans": orig_km, "dest_kmeans": dest_km}, "models/preprocessing_pipeline.joblib")
    print("Saved models/preprocessing_pipeline.joblib")
    
    # Figures 1 & 2
    plot_01_missing_value_percentage(missing_series)
    plot_02_dataset_distributions(df_clean)
    
    feature_meta = get_feature_lists()
    predictor_cols = feature_meta["numerical"] + feature_meta["categorical"]
    target_col = feature_meta["target"]
    
    print("\n" + "=" * 70)
    print("PHASE 3: Baseline Multivariable Regression Framework")
    print("=" * 70)
    X = df_clean[predictor_cols].copy()
    y = df_clean[target_col].copy()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )
    
    models = get_model_registry(random_state=random_state)
    baseline_records = []
    fitted_models = {}
    df_eval = X_test.copy()
    
    for name, model in models.items():
        print(f"Fitting {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred, n_features=X_train.shape[1])
        metrics["Model"] = name
        baseline_records.append(metrics)
        fitted_models[name] = model
        df_eval[f"{name}_Residual"] = y_test.values - y_pred
        
    baseline_df = pd.DataFrame(baseline_records)
    # Reorder columns
    cols_order = ["Model", "R2", "Adjusted_R2", "MSE", "RMSE", "MAE", "Residual_Bias"]
    baseline_df = baseline_df[cols_order].sort_values("R2", ascending=False)
    baseline_df.to_csv("results/baseline_results.csv", index=False)
    print("Saved results/baseline_results.csv")
    print(baseline_df[["Model", "R2", "RMSE", "MAE"]])
    
    # Generate Speed Bin Residuals Heatmap
    plot_speed_bin_residuals_heatmap(df_eval, speed_col="avg_speed")
    print("Saved figures/model_residuals_speed_binning.png")
    
    # Save best regression model
    best_model_name = baseline_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]
    joblib.dump(best_model, "models/regression_model.joblib")
    print(f"Saved best regression model ({best_model_name}) to models/regression_model.joblib")
    
    # Plot predicted vs actual for best model
    best_preds = best_model.predict(X_test)
    plot_09_predicted_vs_actual(y_test.values, best_preds, title_suffix=f"({best_model_name})")
    
    # Feature importance
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_)
        importances = importances / np.sum(importances)
    else:
        importances = np.ones(len(predictor_cols)) / len(predictor_cols)
    plot_15_feature_importance(predictor_cols, importances)
    
    print("\n" + "=" * 70)
    print("PHASE 4 & 5: Sparse Cargo Matrix & Controlled Sparsity Experiment")
    print("=" * 70)
    sparsity_levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    plot_03_sparsity_visualization(sparsity_levels)
    
    # Create sample sparse cargo matrix and heatmap
    X_sparse_sample, sample_mask = inject_controlled_sparsity(
        X_test.iloc[:100], sparsity_rate=0.25, random_state=random_state
    )
    csr_vals, csr_mask = convert_to_sparse_cargo_matrix(X_sparse_sample)
    plot_04_sparse_matrix_heatmap(sample_mask)
    
    sparsity_records = []
    cwir_records = []
    residuals_compare = {}
    
    # Fit imputer and models across sparsity levels
    for s_rate in sparsity_levels:
        print(f"Evaluating sparsity level: {s_rate*100:.0f}%...")
        
        # Inject controlled sparsity into train and test
        X_train_sp, _ = inject_controlled_sparsity(X_train, sparsity_rate=s_rate, random_state=random_state)
        X_test_sp, test_mask = inject_controlled_sparsity(X_test, sparsity_rate=s_rate, random_state=random_state+1)
        
        # 1. Standard Median Imputation Baseline
        std_imputer = SimpleImputer(strategy="median")
        X_tr_std = std_imputer.fit_transform(X_train_sp)
        X_te_std = std_imputer.transform(X_test_sp)
        
        std_model = BayesianRidge(max_iter=300)
        std_model.fit(X_tr_std, y_train)
        y_pred_std = std_model.predict(X_te_std)
        std_m = calculate_metrics(y_test, y_pred_std, n_features=X_train.shape[1])
        std_m["Sparsity"] = s_rate
        std_m["Pipeline"] = "Standard_Imputation_Baseline"
        sparsity_records.append(std_m)
        
        # 2. Proposed CWIR (Confidence-Weighted Imputation Regression)
        cwir = CWIRPipeline(base_regressor=BayesianRidge(max_iter=300), gamma=1.0, random_state=random_state)
        cwir.fit(X_train_sp, y_train)
        y_pred_cwir, total_std, ci_l, ci_u, U_test = cwir.predict(X_test_sp, return_uncertainty=True)
        
        cwir_m = calculate_metrics(y_test, y_pred_cwir, n_features=X_train.shape[1])
        cwir_m["Sparsity"] = s_rate
        cwir_m["Pipeline"] = "Proposed_CWIR"
        
        # Empirical CI Coverage
        cov_info = evaluate_ci_coverage(y_test, ci_l, ci_u)
        cwir_m["CI_Coverage"] = cov_info["Coverage"]
        cwir_m["Mean_CI_Width"] = cov_info["Mean_Interval_Width"]
        
        has_imputed = np.asarray(test_mask).any(axis=1)
        if has_imputed.sum() > 0:
            bias_std_imputed = float(np.mean(y_test.values[has_imputed] - y_pred_std[has_imputed]))
            bias_cwir_imputed = float(np.mean(y_test.values[has_imputed] - y_pred_cwir[has_imputed]))
        else:
            bias_std_imputed = std_m["Residual_Bias"]
            bias_cwir_imputed = cwir_m["Residual_Bias"]
            
        std_m["Imputed_Subset_Bias"] = bias_std_imputed
        cwir_m["Imputed_Subset_Bias"] = bias_cwir_imputed
        
        sparsity_records.append(cwir_m)
        cwir_records.append(cwir_m)
        
        if s_rate == 0.30:
            residuals_compare["Standard Imputation (30% Sparsity)"] = y_test.values - y_pred_std
            residuals_compare["Proposed CWIR (30% Sparsity)"] = y_test.values - y_pred_cwir
            joblib.dump(cwir, "models/cwir_model.joblib")
            print("Saved models/cwir_model.joblib (fitted at 30% sparsity)")
            
    sparsity_df = pd.DataFrame(sparsity_records)
    sparsity_df.to_csv("results/sparsity_results.csv", index=False)
    print("Saved results/sparsity_results.csv")
    
    cwir_df = pd.DataFrame(cwir_records)
    cwir_df.to_csv("results/cwir_results.csv", index=False)
    print("Saved results/cwir_results.csv")
    
    # Save uncertainty results summary
    unc_summary = cwir_df[["Sparsity", "CI_Coverage", "Mean_CI_Width", "Imputed_Subset_Bias"]]
    unc_summary.to_csv("results/uncertainty_results.csv", index=False)
    print("Saved results/uncertainty_results.csv")
    
    # Generate Sparsity Curves (Figs 5, 6, 7), Fig 8, Fig 10, Fig 13
    plot_05_07_sparsity_curves(sparsity_df)
    plot_08_residual_distribution(residuals_compare)
    
    bias_compare_df = pd.DataFrame({
        "Pipeline": ["Standard Imputation", "Proposed CWIR"],
        "Residual_Bias": [
            sparsity_df[(sparsity_df["Pipeline"]=="Standard_Imputation_Baseline") & (sparsity_df["Sparsity"]==0.30)]["Imputed_Subset_Bias"].values[0],
            sparsity_df[(sparsity_df["Pipeline"]=="Proposed_CWIR") & (sparsity_df["Sparsity"]==0.30)]["Imputed_Subset_Bias"].values[0]
        ]
    })
    plot_10_residual_bias_comparison(bias_compare_df)
    plot_13_prediction_intervals(y_test.values, y_pred_cwir, ci_l, ci_u)
    
    print("\n" + "=" * 70)
    print("PHASE 6: LREF Matrix Factorization for Cold-Start Lanes")
    print("=" * 70)
    df_train_lane, df_cold_test, cold_lanes = split_lane_cold_start(
        df_clean, cold_start_lane_ratio=0.10, random_state=random_state
    )
    print(f"Total lanes: {df_clean['lane_id'].nunique()} | Training lanes: {df_train_lane['lane_id'].nunique()} | Cold-start lanes: {len(cold_lanes)}")
    print(f"Cold-start test shipments: {len(df_cold_test)}")
    
    # Fit LREF on training lanes
    lref = LatentRouteEmbeddingFactorizer(n_components=4, random_state=random_state)
    lref.fit(df_train_lane, context_features=predictor_cols, lane_id_col="lane_id")
    joblib.dump(lref, "models/lref_model.joblib")
    print("Saved models/lref_model.joblib")
    
    # Plot LREF latent space
    plot_11_lref_latent_space(lref.lane_embeddings_)
    
    # Method 1: Global Mean Baseline
    global_mean = df_train_lane[target_col].mean()
    y_cold_true = df_cold_test[target_col].values
    y_cold_global = np.full_like(y_cold_true, global_mean)
    m_global = calculate_metrics(y_cold_true, y_cold_global)
    m_global["Method"] = "Global_Baseline"
    
    # Method 2: Route Context Features Baseline (Ridge on raw shipment context)
    reg_context = Ridge(alpha=10.0, random_state=random_state)
    reg_context.fit(df_train_lane[predictor_cols], df_train_lane[target_col])
    y_cold_context = reg_context.predict(df_cold_test[predictor_cols])
    m_context = calculate_metrics(y_cold_true, y_cold_context, n_features=len(predictor_cols))
    m_context["Method"] = "Context_Features_Only"
    
    # Method 3: Proposed LREF (Latent Route Embedding + Context Features)
    train_aug, emb_cols = lref.transform_shipments(df_train_lane)
    cold_aug, _ = lref.transform_shipments(df_cold_test)
    
    lref_predictors = predictor_cols + emb_cols
    reg_lref = Ridge(alpha=10.0, random_state=random_state)
    reg_lref.fit(train_aug[lref_predictors], train_aug[target_col])
    y_cold_lref = reg_lref.predict(cold_aug[lref_predictors])
    m_lref = calculate_metrics(y_cold_true, y_cold_lref, n_features=len(lref_predictors))
    m_lref["Method"] = "Proposed_LREF"
    
    lref_results_df = pd.DataFrame([m_global, m_context, m_lref])
    lref_results_df.to_csv("results/lref_results.csv", index=False)
    print("Saved results/lref_results.csv")
    print(lref_results_df[["Method", "R2", "RMSE", "MAE"]])
    plot_12_cold_start_comparison(lref_results_df)
    
    print("\n" + "=" * 70)
    print("PHASE 7: Uncertainty-Calibrated Scope-3 Audit Flagging")
    print("=" * 70)
    # Simulate carrier reported emissions on test set
    y_reported, true_anomalies = simulate_carrier_reported_emissions(
        y_test.values, under_report_rate=0.10, noise_std=6.0, random_state=random_state
    )
    
    audit_df = generate_audit_flags(
        y_reported=y_reported,
        y_pred=y_pred_cwir,
        ci_lower=ci_l,
        ci_upper=ci_u,
        total_uncertainty=total_std
    )
    audit_df.to_csv("results/audit_flags.csv", index=False)
    print("Saved results/audit_flags.csv")
    
    audit_eval = evaluate_audit_system(audit_df, true_anomalies)
    print(f"Audit Review Summary: Flag Rate: {audit_eval['Flag_Rate']*100:.1f}% | Precision: {audit_eval['Precision']*100:.1f}% | Recall: {audit_eval['Recall_Detection_Rate']*100:.1f}% | FPR: {audit_eval['False_Positive_Rate']*100:.1f}%")
    plot_14_audit_flag_distribution(audit_df)
    
    print("\n" + "=" * 70)
    print("PHASE 8: Master Ablation Study (Exp A, B, C, D) & Final Comparison")
    print("=" * 70)
    # Exp A: Baseline (Standard Imputation + Ridge)
    # Exp B: CWIR (Confidence-Weighted Imputation Regression)
    # Exp C: CWIR + LREF (CWIR with Latent Route Embeddings)
    # Exp D: Full Proposed Pipeline (CWIR + LREF + Calibrated Audit Flagging)
    
    exp_a_m = sparsity_df[(sparsity_df["Pipeline"]=="Standard_Imputation_Baseline") & (sparsity_df["Sparsity"]==0.20)].iloc[0].to_dict()
    exp_a_m["Experiment"] = "Exp_A_Baseline"
    
    exp_b_m = sparsity_df[(sparsity_df["Pipeline"]=="Proposed_CWIR") & (sparsity_df["Sparsity"]==0.20)].iloc[0].to_dict()
    exp_b_m["Experiment"] = "Exp_B_CWIR"
    
    # Exp C: CWIR + LREF
    # Evaluate on augmented features with CWIR
    df_clean_sparse, _ = inject_controlled_sparsity(df_clean, sparsity_rate=0.20, random_state=random_state, exclude_cols=["lane_id", target_col])
    train_c, cold_c, _ = split_lane_cold_start(df_clean_sparse, cold_start_lane_ratio=0.10, random_state=random_state)
    lref_c = LatentRouteEmbeddingFactorizer(n_components=4, random_state=random_state)
    lref_c.fit(train_c, context_features=predictor_cols, lane_id_col="lane_id")
    train_c_aug, emb_c = lref_c.transform_shipments(train_c)
    cold_c_aug, _ = lref_c.transform_shipments(cold_c)
    
    cwir_lref = CWIRPipeline(base_regressor=Ridge(alpha=10.0), gamma=1.0, random_state=random_state)
    cwir_lref.fit(train_c_aug[predictor_cols + emb_c], train_c_aug[target_col])
    y_pred_c = cwir_lref.predict(cold_c_aug[predictor_cols + emb_c])
    exp_c_m = calculate_metrics(cold_c_aug[target_col], y_pred_c, n_features=len(predictor_cols + emb_c))
    exp_c_m["Experiment"] = "Exp_C_CWIR_plus_LREF"
    
    # Exp D: Full Proposed Pipeline
    y_pred_d, total_std_d, ci_l_d, ci_u_d, _ = cwir_lref.predict(cold_c_aug[predictor_cols + emb_c], return_uncertainty=True)
    exp_d_m = calculate_metrics(cold_c_aug[target_col], y_pred_d, n_features=len(predictor_cols + emb_c))
    cov_d = evaluate_ci_coverage(cold_c_aug[target_col], ci_l_d, ci_u_d)
    exp_d_m["Experiment"] = "Exp_D_Full_Pipeline"
    exp_d_m["CI_Coverage"] = cov_d["Coverage"]
    
    ablation_df = pd.DataFrame([
        {"Experiment": "Exp A: Baseline", "R2": exp_a_m["R2"], "RMSE": exp_a_m["RMSE"], "MAE": exp_a_m["MAE"], "Description": "Standard Imputation + Baseline Linear"},
        {"Experiment": "Exp B: CWIR", "R2": exp_b_m["R2"], "RMSE": exp_b_m["RMSE"], "MAE": exp_b_m["MAE"], "Description": "Confidence-Weighted Imputation Regression"},
        {"Experiment": "Exp C: CWIR+LREF", "R2": exp_c_m["R2"], "RMSE": exp_c_m["RMSE"], "MAE": exp_c_m["MAE"], "Description": "CWIR with Latent Route Embeddings"},
        {"Experiment": "Exp D: Full Pipeline", "R2": exp_d_m["R2"], "RMSE": exp_d_m["RMSE"], "MAE": exp_d_m["MAE"], "Description": "CWIR + LREF + Calibrated Audit Flagging"}
    ])
    ablation_df.to_csv("results/ablation_results.csv", index=False)
    print("Saved results/ablation_results.csv")
    plot_16_ablation_study(ablation_df)
    
    # Final Model Comparison master summary
    final_comparison_df = pd.DataFrame([
        {"Category": "Baseline Best Model", "Configuration": f"{best_model_name} (Dense)", "R2": baseline_df.iloc[0]["R2"], "RMSE": baseline_df.iloc[0]["RMSE"], "MAE": baseline_df.iloc[0]["MAE"]},
        {"Category": "Sparse Data (30% Missing)", "Configuration": "Standard Imputation Baseline", "R2": sparsity_df[(sparsity_df["Pipeline"]=="Standard_Imputation_Baseline") & (sparsity_df["Sparsity"]==0.30)]["R2"].values[0], "RMSE": sparsity_df[(sparsity_df["Pipeline"]=="Standard_Imputation_Baseline") & (sparsity_df["Sparsity"]==0.30)]["RMSE"].values[0], "MAE": sparsity_df[(sparsity_df["Pipeline"]=="Standard_Imputation_Baseline") & (sparsity_df["Sparsity"]==0.30)]["MAE"].values[0]},
        {"Category": "Sparse Data (30% Missing)", "Configuration": "Proposed CWIR Pipeline", "R2": sparsity_df[(sparsity_df["Pipeline"]=="Proposed_CWIR") & (sparsity_df["Sparsity"]==0.30)]["R2"].values[0], "RMSE": sparsity_df[(sparsity_df["Pipeline"]=="Proposed_CWIR") & (sparsity_df["Sparsity"]==0.30)]["RMSE"].values[0], "MAE": sparsity_df[(sparsity_df["Pipeline"]=="Proposed_CWIR") & (sparsity_df["Sparsity"]==0.30)]["MAE"].values[0]},
        {"Category": "Cold-Start Corridor", "Configuration": "Route Context Baseline", "R2": m_context["R2"], "RMSE": m_context["RMSE"], "MAE": m_context["MAE"]},
        {"Category": "Cold-Start Corridor", "Configuration": "Proposed LREF Pipeline", "R2": m_lref["R2"], "RMSE": m_lref["RMSE"], "MAE": m_lref["MAE"]},
        {"Category": "End-to-End Scope-3 Audit", "Configuration": "Full Pipeline (CWIR+LREF+Audit)", "R2": exp_d_m["R2"], "RMSE": exp_d_m["RMSE"], "MAE": exp_d_m["MAE"]}
    ])
    final_comparison_df.to_csv("results/final_model_comparison.csv", index=False)
    print("Saved results/final_model_comparison.csv")
    print("\nPipeline execution completed successfully.")
    return True


if __name__ == "__main__":
    run_full_pipeline(sample_size=None)
