"""
Uncertainty-Calibrated Audit-Flagging Module.
Novelty 3: Evaluates carrier-reported emissions against prediction intervals,
distinguishing high-confidence discrepancy flags from data-sparsity uncertainty.
"""

import numpy as np
import pandas as pd


def simulate_carrier_reported_emissions(y_true, under_report_rate=0.10, noise_std=5.0, random_state=42):
    """
    Simulates carrier-reported emissions for audit evaluation.
    - Majority of carriers report honestly with natural measurement noise.
    - A fraction of shipments are under-reported (greenwashing / under-invoiced carbon).
    """
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    y_true = np.asarray(y_true, dtype=float)
    
    # Baseline honest reporting with minor telemetry noise
    reported = y_true + rng.normal(0, noise_std, size=n)
    
    # Under-reporting anomalies
    is_anomaly = rng.rand(n) < under_report_rate
    # Deflate reported emissions by 20% to 40%
    deflation_factor = rng.uniform(0.60, 0.80, size=n)
    reported[is_anomaly] = reported[is_anomaly] * deflation_factor[is_anomaly]
    
    reported = np.maximum(reported, 1.0)
    
    return reported, is_anomaly


def generate_audit_flags(y_reported, y_pred, ci_lower, ci_upper, total_uncertainty, z_threshold=1.96):
    """
    Performs uncertainty-calibrated audit flagging.
    Categorizes audit flags into:
        - PASS: Reported emissions within calibrated prediction interval.
        - REVIEW_HIGH_PRIORITY: Narrow interval + significant discrepancy (Actionable audit review).
        - REVIEW_DATA_SPARSITY: Wide interval due to missing features (Request additional telemetry).
    """
    y_reported = np.asarray(y_reported, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ci_lower = np.asarray(ci_lower, dtype=float)
    ci_upper = np.asarray(ci_upper, dtype=float)
    total_uncertainty = np.asarray(total_uncertainty, dtype=float)
    
    # Discrepancy standardized by uncertainty
    z_score = np.abs(y_reported - y_pred) / np.maximum(total_uncertainty, 1e-4)
    median_uncertainty = np.median(total_uncertainty)
    
    is_flagged = (y_reported < ci_lower) | (y_reported > ci_upper)
    
    audit_status = []
    priority_level = []
    
    for flagged, z, u in zip(is_flagged, z_score, total_uncertainty):
        if not flagged:
            audit_status.append("PASS")
            priority_level.append("None")
        else:
            if u <= median_uncertainty:
                audit_status.append("REVIEW_HIGH_PRIORITY")
                priority_level.append("High")
            else:
                audit_status.append("REVIEW_DATA_SPARSITY")
                priority_level.append("Medium")
                
    audit_df = pd.DataFrame({
        "y_reported": y_reported,
        "y_pred": y_pred,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "uncertainty_std": total_uncertainty,
        "z_score": z_score,
        "is_flagged": is_flagged,
        "audit_status": audit_status,
        "priority_level": priority_level
    })
    
    return audit_df


def evaluate_audit_system(audit_df, true_anomalies):
    """
    Calculates audit evaluation metrics: Flag Rate, Detection Rate (Recall),
    False Positive Rate on honest shipments, and Precision.
    """
    true_anomalies = np.asarray(true_anomalies, dtype=bool)
    is_flagged = audit_df["is_flagged"].values
    
    n_total = len(true_anomalies)
    n_flagged = int(np.sum(is_flagged))
    flag_rate = n_flagged / n_total
    
    # True positives: flagged and was a true anomaly
    tp = np.sum(is_flagged & true_anomalies)
    # False positives: flagged but was NOT an anomaly
    fp = np.sum(is_flagged & (~true_anomalies))
    # True negatives: not flagged and not an anomaly
    tn = np.sum((~is_flagged) & (~true_anomalies))
    # False negatives: not flagged but WAS an anomaly
    fn = np.sum((~is_flagged) & true_anomalies)
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Priority breakdown
    high_priority_flags = int(np.sum(audit_df["audit_status"] == "REVIEW_HIGH_PRIORITY"))
    sparsity_flags = int(np.sum(audit_df["audit_status"] == "REVIEW_DATA_SPARSITY"))
    
    return {
        "Total_Shipments": n_total,
        "Flagged_Count": n_flagged,
        "Flag_Rate": float(flag_rate),
        "True_Positives": int(tp),
        "False_Positives": int(fp),
        "Precision": float(precision),
        "Recall_Detection_Rate": float(recall),
        "False_Positive_Rate": float(fpr),
        "F1_Score": float(f1),
        "High_Priority_Flags": high_priority_flags,
        "Data_Sparsity_Flags": sparsity_flags
    }
