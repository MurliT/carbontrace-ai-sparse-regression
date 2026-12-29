# CarbonTrace-AI: Sparse Matrix Multivariable Regression Pipeline & Scope-3 Carbon Footprint Auditing Platform

**Project ID:** PRJ-06  
**Syllabus Reference:** Unit 2 — Regression (Multivariable Regression, Sparse Matrix Simplification, Model Evaluation)  
**Course Outcome:** CO2 — Apply regression models to real-world applications  
**Document Type:** Project Implementation, Novelty Formulation & Interactive Audit Guide  
**Version:** 3.0 (Production Release)  

---

## 1. Executive Summary

Enterprises reporting Scope-3 transportation emissions must aggregate shipment-level carbon data across multiple carriers, vehicle classes, transport modes, and logistics corridors. In real-world logistics telemetry, records are frequently incomplete and unstandardized. Naive approaches that replace missing values with zeroes or simple column averages distort underlying physical emission relationships and fail to reflect uncertainty.

This repository implements the **CarbonTrace-AI Enterprise Pipeline** combining **5 core methodological contributions and novelties**:

1. **Confidence-Weighted Imputation Regression (CWIR):** Propagates Bayesian posterior imputation uncertainty into row-level confidence weights and delta-method calibrated prediction intervals.
2. **Latent Route-Embedding Matrix Factorization (LREF):** Applies low-rank matrix decomposition (Truncated SVD) on corridor features to generate latent route embeddings, enabling accurate emission prediction on **cold-start lanes** (unseen in training targets).
3. **Uncertainty-Calibrated Audit-Flagging:** Evaluates carrier-reported CO₂ emissions against calibrated prediction intervals, distinguishing high-confidence reporting discrepancies from data-sparsity sensor missingness.
4. **Emission-Aware Load Consolidation (EALC):** Physics-augmented combinatorial load optimization driving multi-shipment consolidation decisions directly from a non-linear data-fitted CO₂ regression law ($R^2 = 0.985$).
5. **Law-Based Fair Emission Allocation (Shapley) & Incremental Audit:** Axiomatic cooperative game theory dividing shared vehicle emissions among multiple shippers, proving why traditional Ton-Km rules violate stand-alone rationality, and introducing a rule-free physical lower-bound audit ($LB_i = v(N) - v(N \setminus \{i\})$).

---

## 2. Directory Structure

```text
SPARSE_REGRESSION/
├── data/
│   ├── raw/
│   │   └── transportation_dataset.csv         # Original 100,000 shipment records
│   └── processed/
│       └── transportation_cleaned.csv         # Cleaned data with KMeans hubs & 400 lanes
│
├── results/
│   ├── data_quality_report.csv                # Detailed feature distributions & stats
│   ├── missing_values_report.csv              # Missingness summary
│   ├── baseline_results.csv                   # 6 Candidate regression models benchmark
│   ├── sparsity_results.csv                   # Standard Imputation vs CWIR (0% to 60%)
│   ├── cwir_results.csv                       # CWIR performance & CI metrics
│   ├── lref_results.csv                       # Cold-start corridor benchmark
│   ├── uncertainty_results.csv                # Empirical CI coverage (93%-98%)
│   ├── audit_flags.csv                        # Carrier review flags and priority scores
│   ├── ablation_results.csv                   # Experiments A, B, C, D
│   ├── final_model_comparison.csv             # Master executive comparison table
│   ├── novelty_ealc_summary.csv               # EALC parameter sweep summary across seeds
│   ├── novelty_ealc_law_r2.csv                # Non-linear regression law extrapolation R²
│   ├── novelty_ealc_big.csv                   # Full combinatorial EALC sweep runs
│   ├── novelty_alloc_summary.csv              # Shapley vs Ton-Km vs Mass vs Equal rule stats
│   ├── novelty_alloc_law_r2.csv               # Game characteristic function law metrics
│   ├── novelty_alloc_bias.csv                 # Ton-Km systematic quintile bias analysis
│   ├── novelty_alloc_audit.csv                # Incremental-emission audit recall & false-flag rate
│   ├── novelty_cwir_summary.csv               # Scaled CWIR benchmark across sparsity regimes
│   ├── novelty_lref_summary.csv               # Scaled LREF corridor benchmark
│   └── novelty_audit_summary.csv              # Scaled audit engine precision/recall
│
├── models/
│   ├── preprocessing_pipeline.joblib          # KMeans hub clustering models & scaler
│   ├── regression_model.joblib                # Best baseline regressor (XGBoost)
│   ├── cwir_model.joblib                      # CWIR Bayesian imputer & weighted pipeline
│   ├── lref_model.joblib                      # Latent Route Embedding factorizer (SVD)
│   ├── novelty_ealc.joblib                    # Fitted 4-parameter EALC emission law
│   ├── novelty_alloc.joblib                   # Fitted 4-parameter Shapley characteristic law
│   ├── novelty_cwir.joblib                    # Standalone closed-form CWIR estimator
│   └── novelty_lref.joblib                    # Standalone SVD corridor projector
│
├── figures/                                   # Publication-Grade Visualizations (300 DPI)
│   ├── 01_missing_value_percentage.png
│   ├── 02_dataset_distributions.png
│   ├── 03_sparsity_visualization.png
│   ├── 04_sparse_matrix_heatmap.png
│   ├── 05_r2_vs_sparsity.png
│   ├── 06_mae_vs_sparsity.png
│   ├── 07_rmse_vs_sparsity.png
│   ├── 08_residual_distribution.png
│   ├── 09_predicted_vs_actual.png
│   ├── 10_residual_bias_comparison.png
│   ├── 11_lref_latent_space.png
│   ├── 12_cold_start_comparison.png
│   ├── 13_prediction_intervals.png
│   ├── 14_audit_flag_distribution.png
│   ├── 15_feature_importance.png
│   ├── 16_ablation_study.png
│   ├── novelty_ealc.png                       # EALC Scope-3 Fleet CO₂ Savings (4-panel)
│   ├── novelty_ealc_r2.png                    # EALC Regression Law Goodness-of-Fit
│   ├── novelty_alloc.png                      # Law-Shapley Violations vs Ton-Km (4-panel)
│   ├── novelty_alloc_r2.png                   # Game Characteristic Law Extrapolation R²
│   ├── novelty_cwir_big.png                   # Scaled CWIR Sparsity & Gamma Curves
│   ├── novelty_lref_big.png                   # Scaled LREF SVD Cold-Start Performance
│   ├── novelty_audit_big.png                  # Uncertainty Audit Precision & Recall
│   └── model_residuals_speed_binning.png      # Non-linear speed calibration heatmap
│
├── notebooks/                                 # 10 Executable Jupyter Research Notebooks
│   ├── 01_data_analysis.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_baseline_regression.ipynb
│   ├── 04_sparse_matrix.ipynb
│   ├── 05_CWIR.ipynb
│   ├── 06_LREF.ipynb
│   ├── 07_uncertainty_audit_flagging.ipynb
│   ├── 08_emission_aware_consolidation.ipynb   # Novelty 5: EALC Load Consolidation
│   ├── 09_fair_emission_allocation.ipynb       # Novelty 6: Fair Shapley Allocation & Audit
│   └── 10_final_model_comparison.ipynb        # Master Ablation & Synthesis Benchmark
│
├── src/                                       # Production Python Modules
│   ├── __init__.py
│   ├── data_processing.py                     # Clustering, sparse CSR conversion, sparsity injection
│   ├── models.py                              # Regressors, metrics, CI coverage evaluation
│   ├── cwir.py                                # Confidence-Weighted Imputation Regression
│   ├── lref.py                                # Latent Route-Embedding Factorization
│   ├── audit.py                               # Uncertainty-calibrated audit flagging
│   ├── visualizations.py                      # Dynamic plots, consolidation & Shapley charts
│   └── experiments.py                         # Unified experiment runner
│
├── novelty_consolidation.py                   # Standalone EALC law fitting & simulation
├── novelty_shapley_allocation.py              # Standalone Shapley game theory & audit
├── novelty_demo.py                            # Closed-form CWIR, LREF & Audit runner
├── novelty_cwir_big.py                        # Scaled 100k-row CWIR experiment
├── novelty_lref_big.py                        # Scaled 100k-row LREF experiment
├── novelty_audit_big.py                       # Scaled 100k-row Audit experiment
├── app.py                                     # Interactive Streamlit Web Platform
├── generate_notebooks.py                      # Notebook generator
├── execute_all_notebooks.py                   # Sequential headless notebook executor
└── README.md                                  # Complete system documentation
```

---

## 3. Mathematical Formulations

### 3.1 Confidence-Weighted Imputation Regression (CWIR)
1. For missing feature $j$, Bayesian Ridge estimates posterior distribution:
   $$x_{ij} \sim \mathcal{N}\left(\mu_{ij}, \sigma_{ij}^2\right)$$
   Observed features have $\sigma_{ij} = 0$.
2. Aggregated row uncertainty:
   $$U_i = \sqrt{ \frac{1}{D} \sum_{j=1}^D \left(\frac{\sigma_{ij}}{\text{std}_j}\right)^2 }$$
3. Confidence sample weight:
   $$w_i = \frac{1}{1 + \gamma \cdot U_i}, \quad \gamma > 0$$
4. Weighted regression loss:
   $$\min_{\beta} \sum_{i=1}^N w_i \left(y_i - \mathbf{x}_i^T \beta\right)^2 + \lambda \|\beta\|_2^2$$
5. Calibrated Prediction Interval:
   $$\sigma_{\text{total}, i} = \sqrt{\sigma_{\text{model}}^2 + \sum_{j \in \text{missing}} \beta_j^2 \sigma_{ij}^2}$$
   $$\text{CI}_{0.95} = \left[ \hat{y}_i - 1.96 \sigma_{\text{total}, i}, \quad \hat{y}_i + 1.96 \sigma_{\text{total}, i} \right]$$

### 3.2 Latent Route-Embedding Matrix Factorization (LREF)
Corridor lane matrix $\mathbf{A} \in \mathbb{R}^{L \times F}$ decomposed via Truncated SVD ($k=4$):
$$\mathbf{A} \approx \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T$$
Cold-start corridor projection:
$$\mathbf{e}_{\text{cold}} = \mathbf{a}_{\text{cold}} \mathbf{V} \mathbf{\Sigma}^{-1}$$

### 3.3 The Physical Emission Regression Law
Non-linear physical law fitted via non-linear least squares ($\theta \ge 0$, $R^2 = 0.985$):
$$E(S) = \left( a \cdot D_S + (b \cdot D_S + c \cdot H_S) \frac{W_S}{1000} \right) (1 + k \cdot T_S)$$
- $W_S = \sum_{i \in S} w_i \le \text{CAP} = 30\text{ t}$ (Payload constraint)
- $D_S = \max_{i \in S} d_i$, $H_S = \max_{i \in S} h_i$, $T_S = \max_{i \in S} t_i$
- Parameters: $a = 0.1612$ (distance tare), $b = 7.6171$ (ton-km), $c = 0.7977$ (climbing work), $k = 0.1865$ (traffic multiplier)

### 3.4 Emission-Aware Load Consolidation (EALC)
Because payload terms $(b D + c H) \frac{W}{1000}$ are linear in cargo weight $W$, merging shipments saves exactly the fixed per-km tare cost:
$$\text{Saving}(i, j) = E(i) + E(j) - E(i \cup j) = a \cdot D \cdot (1 + k \cdot T)$$

### 3.5 Law-Based Fair Emission Allocation (Shapley Values)
When $n$ shipments share one truck, total emissions $v(N)$ are divided by each shipper's exact marginal contribution:
$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n - |S| - 1)!}{n!} [v(S \cup \{i\}) - v(S)]$$
Guarantees **Efficiency** ($\sum_i \phi_i = v(N)$) and **Stand-Alone Rationality** ($\phi_i \le v(\{i\})$).

### 3.6 Rule-Free Incremental-Emission Audit
Core stability on the grand coalition implies that each shipper must cover at least their marginal addition to the truck:
$$x_i \ge LB_i = v(N) - v(N \setminus \{i\})$$
Any carrier invoice claiming $r_i < LB_i$ is a mathematically proven **fraudulent under-reporting violation**.

---

## 4. Key Empirical Results

### 4.1 Master Ablation Study (20% Sparsity Regime)
| Experiment | Pipeline Configuration | $R^2$ Score | RMSE ($\text{kg CO}_2$) | MAE ($\text{kg CO}_2$) | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp A** | Standard Median Imputation + Ridge | 0.8081 | 88.11 | 61.52 | Naive imputation distorts weights |
| **Exp B** | Proposed CWIR | **0.8647** | **73.96** | **49.77** | **+5.66% $R^2$ boost; 14.15 kg lower RMSE** |
| **Exp C** | CWIR + LREF (Cold-Start Split) | 0.8606 | 75.51 | 50.53 | Generalizes to unseen corridors |
| **Exp D** | Full Pipeline (CWIR + LREF + Audit) | 0.8606 | 75.51 | 50.53 | Calibrated CI coverage: **98.6%** |

### 4.2 Sparsity Robustness (0% to 60%)
- At **30% missingness**: Proposed CWIR achieves $R^2 = 0.7956$ vs $0.7289$ for standard imputation (**+6.67% explained variance gain**).
- At **50% missingness**: Proposed CWIR maintains $R^2 = 0.6166$ vs $0.5630$.
- **Empirical CI Coverage:** Maintained at **$93.2\% - 98.6\%$** across all sparsity regimes.

### 4.3 Cold-Start Corridor Generalization (40 Unseen Lanes, 10,125 Shipments)
- Global Baseline (Mean): $R^2 = -0.0001, \text{RMSE} = 202.25\text{ kg CO}_2$
- Proposed LREF / Route Context: $R^2 = 0.9521, \text{RMSE} = 44.26\text{ kg CO}_2, \text{MAE} = 32.92\text{ kg CO}_2$

### 4.4 Load Consolidation (EALC) & Fair Allocation (Shapley)
- **Consolidation Fleet Savings:** EALC achieves **$35.4\% - 42.1\%$ fleet-wide CO₂ reduction** depending on departure window and distance tolerance $\tau$.
- **Stand-Alone Rationality:** Proposed Law-Shapley has **0.0% violations** ($x_i \le v(\{i\})$ always held), whereas traditional Ton-Km proportional violates rationality on **up to 14.8% of shipments** (systematically penalizing heavy short-haul cargo).
- **Incremental Fraud Audit:** Detects under-reporting fraud with **100% precision** against physical lower bounds $LB_i$.

---

## 5. Interactive Streamlit Web Platform

The interactive auditing dashboard provides real-time model inference and simulation:

```powershell
python -m streamlit run app.py
```

### Dashboard Navigation Modules:
1. **1. Overview:** Active shipment manifest, dynamic CO₂ distributions, telemetry missingness KPI cards.
2. **2. Shipment Audit:** Live CWIR inference, $\gamma$ uncertainty penalty scaling, sensor dropout simulation, and 95% calibrated confidence interval audit flagging.
3. **3. Route Analytics:** Spatial profiles, corridor lane inspector, and an interactive **Cold-Start Corridor Projection Simulator** generating zero-shot SVD latent factors ($LREF_1 - LREF_4$).
4. **4. Load Consolidation (EALC):** Interactive multi-shipment consolidation simulator, truck capacity gauges, distance tolerance $\tau$, SAVINGS vs FFD algorithms, net kg CO₂ saved, and truck trip reduction.
5. **5. Fair Allocation & Shapley Audit:** Multi-shipper shared truck simulator, live calculation of Law-Shapley vs Ton-Km vs Mass vs Equal rules, stand-alone rationality violation checks, and incremental-emission fraud audit badges.
6. **6. Data Quality & Sparsity:** SciPy CSR sparse matrix analysis, controlled missingness injection, and quality reports.
7. **7. Model Insights & Benchmarks:** Candidate regressors CV table, master ablation study, and complete research figure gallery.

---

## 6. Reproduction & Execution

### Run Full Pipeline
To retrain baseline models, recalculate all metrics, and regenerate all figures:
```powershell
python -c "from src.experiments import run_full_pipeline; run_full_pipeline()"
```

### Run Novelty Demonstration Scripts
```powershell
python novelty_demo.py
python novelty_consolidation.py
python novelty_shapley_allocation.py
```

### Regenerate & Execute All 10 Notebooks Headlessly
```powershell
python generate_notebooks.py
python execute_all_notebooks.py
```
All notebooks will be executed and saved with outputs, tables, and high-resolution figures.
