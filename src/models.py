"""
Regression Models and Evaluation Metrics Module.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def calculate_metrics(y_true, y_pred, n_features=None):
    """
    Computes standard regression evaluation metrics including R2, Adjusted R2,
    MSE, RMSE, MAE, and Residual Bias.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    # Residual Bias: mean(y_true - y_pred) (positive = underpredicts, negative = overpredicts)
    residual_bias = float(np.mean(y_true - y_pred))
    
    adj_r2 = r2
    if n_features is not None and n > n_features + 1:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)
        
    return {
        "R2": float(r2),
        "Adjusted_R2": float(adj_r2),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "Residual_Bias": residual_bias
    }


def evaluate_ci_coverage(y_true, y_lower, y_upper):
    """
    Evaluates empirical coverage of prediction intervals.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    
    inside = (y_true >= y_lower) & (y_true <= y_upper)
    coverage = float(np.mean(inside))
    mean_width = float(np.mean(y_upper - y_lower))
    return {
        "Coverage": coverage,
        "Mean_Interval_Width": mean_width
    }


def get_model_registry(random_state=42):
    """
    Returns a dictionary of the candidate regression models.
    """
    models = {
        "Multiple_Linear_Regression": LinearRegression(),
        "Ridge_Regression": Ridge(alpha=10.0, random_state=random_state),
        "Lasso_Regression": Lasso(alpha=0.1, random_state=random_state),
        "Bayesian_Ridge": BayesianRidge(max_iter=300),
        "Random_Forest": RandomForestRegressor(
            n_estimators=50, max_depth=12, n_jobs=-1, random_state=random_state
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            n_jobs=-1, random_state=random_state
        )
    }
    return models
