"""
Confidence-Weighted Imputation Regression (CWIR) Module.
Novelty 1: Propagates feature-level imputation uncertainty into row-level confidence weights
and uncertainty-calibrated prediction intervals.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.impute import SimpleImputer


class ConfidenceWeightedImputer(BaseEstimator):
    """
    Learned Imputer with Posterior Uncertainty Quantification.
    Fits Bayesian Ridge models for features conditioned on available predictors.
    Outputs:
        - Imputed matrix X_imputed
        - Cell-wise posterior standard deviation matrix Sigma_imputed
        - Row-wise aggregated uncertainty scores U
        - Row-wise confidence weights w
    """
    def __init__(self, gamma=1.0, max_iter=300, random_state=42):
        self.gamma = gamma
        self.max_iter = max_iter
        self.random_state = random_state
        self.models_ = {}
        self.feature_means_ = {}
        self.feature_stds_ = {}
        self.feature_names_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.feature_names_ = list(X_df.columns)
        
        # Initial baseline imputer for training models
        self.fallback_imputer_ = SimpleImputer(strategy="median")
        X_init = self.fallback_imputer_.fit_transform(X_df)
        X_init_df = pd.DataFrame(X_init, columns=self.feature_names_, index=X_df.index)
        
        for col in self.feature_names_:
            # Feature baseline statistics
            valid_vals = X_df[col].dropna()
            self.feature_means_[col] = float(valid_vals.mean()) if len(valid_vals) > 0 else 0.0
            std_val = float(valid_vals.std()) if len(valid_vals) > 1 else 1.0
            self.feature_stds_[col] = max(std_val, 1e-4)
            
            # Predictor features (all other features)
            other_cols = [c for c in self.feature_names_ if c != col]
            if len(other_cols) > 0:
                # Fit BayesianRidge predicting col from other columns on observed rows
                obs_mask = ~X_df[col].isna()
                if obs_mask.sum() > 20:
                    model = BayesianRidge(max_iter=self.max_iter)
                    model.fit(X_init_df.loc[obs_mask, other_cols], X_df.loc[obs_mask, col])
                    self.models_[col] = model
                else:
                    self.models_[col] = None
            else:
                self.models_[col] = None
                
        return self

    def transform(self, X):
        """
        Transforms input X by imputing missing values and calculating posterior uncertainties.
        Returns:
            X_imputed (DataFrame)
            Sigma (DataFrame of cell posterior stds)
            U (Series of row uncertainty)
            w (Series of sample weights)
        """
        X_df = pd.DataFrame(X).copy()
        if self.feature_names_ is not None and not isinstance(X, pd.DataFrame):
            X_df.columns = self.feature_names_
            
        X_init = self.fallback_imputer_.transform(X_df)
        X_init_df = pd.DataFrame(X_init, columns=self.feature_names_, index=X_df.index)
        
        X_imputed = X_df.copy()
        Sigma = pd.DataFrame(0.0, index=X_df.index, columns=self.feature_names_)
        
        for col in self.feature_names_:
            missing_mask = X_df[col].isna()
            if missing_mask.any():
                other_cols = [c for c in self.feature_names_ if c != col]
                model = self.models_.get(col)
                if model is not None and len(other_cols) > 0:
                    preds, stds = model.predict(X_init_df.loc[missing_mask, other_cols], return_std=True)
                    X_imputed.loc[missing_mask, col] = preds
                    Sigma.loc[missing_mask, col] = stds
                else:
                    X_imputed.loc[missing_mask, col] = self.feature_means_[col]
                    Sigma.loc[missing_mask, col] = self.feature_stds_[col]
                    
        # Normalized row-level uncertainty
        norm_sigma_sq = pd.DataFrame(0.0, index=X_df.index, columns=self.feature_names_)
        for col in self.feature_names_:
            norm_sigma_sq[col] = (Sigma[col] / self.feature_stds_[col]) ** 2
            
        U = np.sqrt(norm_sigma_sq.sum(axis=1) / len(self.feature_names_))
        w = 1.0 / (1.0 + self.gamma * U)
        
        return X_imputed, Sigma, U, w


class CWIRPipeline(BaseEstimator, RegressorMixin):
    """
    End-to-End Confidence-Weighted Imputation Regression Model.
    Integrates ConfidenceWeightedImputer with a weighted regression estimator
    and uncertainty propagation.
    """
    def __init__(self, base_regressor=None, gamma=1.0, random_state=42):
        self.gamma = gamma
        self.random_state = random_state
        if base_regressor is None:
            self.base_regressor = BayesianRidge(max_iter=300)
        else:
            self.base_regressor = base_regressor
            
        self.imputer = ConfidenceWeightedImputer(gamma=gamma, random_state=random_state)
        self.residual_std_ = 1.0
        self.feature_weights_ = None

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.imputer.fit(X)
        X_imp, Sigma, U, w = self.imputer.transform(X)
        
        # Fit base regressor with sample weights
        try:
            self.base_regressor.fit(X_imp, y, sample_weight=w.values)
        except TypeError:
            # Fallback if estimator does not support sample_weight
            self.base_regressor.fit(X_imp, y)
            
        # Estimate residual uncertainty
        y_pred = self.base_regressor.predict(X_imp)
        residuals = y - y_pred
        self.residual_std_ = float(np.sqrt(np.mean(residuals ** 2)))
        
        # Extract linear coefficients for delta-method error propagation if linear
        if hasattr(self.base_regressor, "coef_"):
            self.feature_weights_ = np.asarray(self.base_regressor.coef_).flatten()
        else:
            self.feature_weights_ = None
            
        return self

    def predict(self, X, return_uncertainty=False, alpha=0.05):
        """
        Predicts CO2 emissions with calibrated uncertainty intervals.
        Combines model residual variance with propagated imputation uncertainty.
        """
        X_imp, Sigma, U, w = self.imputer.transform(X)
        y_pred = self.base_regressor.predict(X_imp)
        
        if not return_uncertainty:
            return y_pred
            
        # Base model uncertainty
        base_var = self.residual_std_ ** 2
        
        # Propagated imputation variance via delta method: sum_j (beta_j^2 * sigma_ij^2)
        if self.feature_weights_ is not None and len(self.feature_weights_) == Sigma.shape[1]:
            imp_var = np.dot(Sigma.values ** 2, self.feature_weights_ ** 2)
        else:
            # Fallback: scale by average normalized row uncertainty
            imp_var = (U.values * self.residual_std_) ** 2
            
        total_std = np.sqrt(base_var + imp_var)
        z_score = 1.96  # ~95% confidence interval for normal errors
        if alpha == 0.01:
            z_score = 2.576
        elif alpha == 0.10:
            z_score = 1.645
            
        ci_lower = y_pred - z_score * total_std
        ci_upper = y_pred + z_score * total_std
        
        return y_pred, total_std, ci_lower, ci_upper, U
