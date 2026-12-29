"""
novelty_demo.py  --  Formula-exact implementation of the 3 novelties (NumPy closed forms).

Run from project root:   python novelty_demo.py
Outputs: prints tables + saves models/novelty_*.joblib and results/novelty_*.csv

Each block is tagged with the formula number from the report.
"""
import os, joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from src.data_processing import (load_raw_dataset, clean_and_augment_data, get_feature_lists,
                                 inject_controlled_sparsity, split_lane_cold_start)
from src.models import calculate_metrics

SEED, LAMBDA, GAMMA, K = 42, 10.0, 1.0, 4
os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)


# ------------------------------------------------------------------ #
# NOVELTY 1 : CWIR
# ------------------------------------------------------------------ #
class CWIR:
    def __init__(self, lam=LAMBDA, gamma=GAMMA):
        self.lam, self.gamma = lam, gamma

    # Step 1: x_ij ~ N(mu_ij, sigma_ij^2) via Bayesian Ridge (observed cells: sigma = 0)
    def fit_imputer(self, X):
        self.cols = list(X.columns)
        self.fallback = SimpleImputer(strategy="median").fit(X)
        Xf = pd.DataFrame(self.fallback.transform(X), columns=self.cols, index=X.index)
        self.std_ = X.std().clip(lower=1e-4)                       # std_j
        self.br = {}
        for c in self.cols:
            obs = X[c].notna()
            others = [o for o in self.cols if o != c]
            self.br[c] = BayesianRidge(max_iter=300).fit(Xf.loc[obs, others], X.loc[obs, c])
        return self

    def impute(self, X):
        Xf = pd.DataFrame(self.fallback.transform(X), columns=self.cols, index=X.index)
        Ximp, Sig = X.copy(), pd.DataFrame(0.0, index=X.index, columns=self.cols)
        for c in self.cols:
            m = X[c].isna()
            if m.any():
                others = [o for o in self.cols if o != c]
                mu, sd = self.br[c].predict(Xf.loc[m, others], return_std=True)
                Ximp.loc[m, c], Sig.loc[m, c] = mu, sd
        # Step 2: U_i = sqrt( (1/D) * sum_j (sigma_ij / std_j)^2 )
        U = np.sqrt(((Sig / self.std_) ** 2).sum(axis=1) / len(self.cols))
        # Step 3: w_i = 1 / (1 + gamma * U_i)
        w = 1.0 / (1.0 + self.gamma * U)
        return Ximp, Sig, U.values, w.values

    # Step 4: min_beta  sum_i w_i (y_i - x_i^T beta)^2 + lambda ||beta||^2
    #         closed form:  beta = (X^T W X + lambda I)^-1 X^T W y   (intercept not penalised)
    def fit(self, X, y):
        self.fit_imputer(X)
        Ximp, _, U, w = self.impute(X)
        self.mu_, self.sc_ = Ximp.mean(), Ximp.std().clip(lower=1e-8)
        Z = ((Ximp - self.mu_) / self.sc_).values
        Za = np.hstack([np.ones((len(Z), 1)), Z])
        P = np.eye(Za.shape[1]) * self.lam; P[0, 0] = 0.0
        W = w[:, None]
        self.beta_std_ = np.linalg.solve(Za.T @ (W * Za) + P, Za.T @ (w * np.asarray(y, float)))
        self.w_train_ = w
        self.Z_train_ = Z
        # raw-space coefficients (needed for delta-method)
        self.beta_raw_ = self.beta_std_[1:] / self.sc_.values
        self.b0_ = self.beta_std_[0] - np.sum(self.beta_raw_ * self.mu_.values)
        res = np.asarray(y, float) - (Ximp.values @ self.beta_raw_ + self.b0_)
        self.sigma_model_ = float(np.sqrt(np.mean(res ** 2)))
        return self

    def predict(self, X, interval=False):
        Ximp, Sig, U, w = self.impute(X)
        yhat = Ximp.values @ self.beta_raw_ + self.b0_
        if not interval:
            return yhat
        # sigma_total^2 = sigma_model^2 + sum_{j in missing} beta_j^2 sigma_ij^2
        s_tot = np.sqrt(self.sigma_model_ ** 2 + (Sig.values ** 2) @ (self.beta_raw_ ** 2))
        return yhat, s_tot, yhat - 1.96 * s_tot, yhat + 1.96 * s_tot, U


# ------------------------------------------------------------------ #
# NOVELTY 2 : LREF
# ------------------------------------------------------------------ #
class LREF:
    def __init__(self, k=K): self.k = k

    def fit(self, df, feats):
        self.feats = feats
        A = df.groupby("lane_id")[feats].mean()                 # lane x feature matrix, A in R^{L x F}
        self.mu_, self.sd_ = A.mean(), A.std().replace(0, 1.0)
        As = ((A - self.mu_) / self.sd_).values
        U, S, Vt = np.linalg.svd(As, full_matrices=False)       # A ~ U Sigma V^T
        self.V_, self.S_ = Vt[:self.k].T, S[:self.k]            # keep k latent factors
        self.train_emb_ = pd.DataFrame(self.project(A).values, index=A.index,
                                       columns=[f"LREF_{i+1}" for i in range(self.k)])
        self.explained_ = (S[:self.k] ** 2).sum() / (S ** 2).sum()
        return self

    # cold-start projection:  e_cold = a_cold V Sigma^-1
    def project(self, A):
        As = ((A - self.mu_) / self.sd_).values
        return pd.DataFrame(As @ self.V_ @ np.diag(1.0 / self.S_), index=A.index)

    def augment(self, df):
        A = df.groupby("lane_id")[self.feats].mean()
        E = self.project(A); E.columns = self.train_emb_.columns
        return df.join(E, on="lane_id"), list(E.columns)


# ------------------------------------------------------------------ #
# NOVELTY 3 : Audit flagging
# ------------------------------------------------------------------ #
def audit(y_rep, yhat, lo, hi, s_tot):
    out_of_ci = (y_rep < lo) | (y_rep > hi)
    narrow = s_tot <= np.median(s_tot)
    st = np.where(~out_of_ci, "PASS", np.where(narrow, "REVIEW_HIGH_PRIORITY", "REVIEW_DATA_SPARSITY"))
    return pd.DataFrame(dict(y_reported=y_rep, y_pred=yhat, ci_lower=lo, ci_upper=hi,
                             sigma_total=s_tot, status=st))


def main(n=20000):
    df = load_raw_dataset().sample(n=n, random_state=SEED).reset_index(drop=True)
    df, _, _ = clean_and_augment_data(df)
    fl = get_feature_lists()
    feats, tgt = fl["numerical"] + fl["categorical"], fl["target"]

    # ---------- CWIR ----------
    X, y = df[feats], df[tgt]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    Xtr_s, _ = inject_controlled_sparsity(Xtr, 0.20, SEED)
    Xte_s, _ = inject_controlled_sparsity(Xte, 0.20, SEED + 1)

    print("=" * 70, "\nNOVELTY 1: CWIR  (20% missing)\n" + "=" * 70)
    cw = CWIR().fit(Xtr_s, ytr)
    print(f"Row weights w_i : min={cw.w_train_.min():.3f}  mean={cw.w_train_.mean():.3f}  max={cw.w_train_.max():.3f}")

    # sanity check: my closed-form == sklearn weighted Ridge (same data, same lambda)
    sk = Ridge(alpha=LAMBDA).fit(cw.Z_train_, ytr, sample_weight=cw.w_train_)
    print(f"Closed-form beta vs sklearn Ridge(sample_weight): max|diff| = "
          f"{np.max(np.abs(sk.coef_ - cw.beta_std_[1:])):.2e}")

    yhat, s_tot, lo, hi, U = cw.predict(Xte_s, interval=True)
    med = SimpleImputer(strategy="median").fit(Xtr_s)
    base = Ridge(alpha=LAMBDA).fit(med.transform(Xtr_s), ytr)
    m_base = calculate_metrics(yte, base.predict(med.transform(Xte_s)), len(feats))
    m_cwir = calculate_metrics(yte, yhat, len(feats))
    cov = float(np.mean((yte.values >= lo) & (yte.values <= hi)))
    tab = pd.DataFrame({"Median-impute + Ridge": m_base, "CWIR (weighted)": m_cwir}).T[["R2", "Adjusted_R2", "RMSE", "MAE"]]
    tab["CI_coverage"] = [np.nan, cov]
    print(tab.round(4)); tab.to_csv("results/novelty_cwir.csv")
    joblib.dump(cw, "models/novelty_cwir.joblib")

    # ---------- LREF ----------
    print("\n" + "=" * 70, "\nNOVELTY 2: LREF  (cold-start lanes)\n" + "=" * 70)
    tr, cold, cold_lanes = split_lane_cold_start(df, 0.10, SEED)
    lr = LREF().fit(tr, feats)
    print(f"Train lanes={tr.lane_id.nunique()} | cold lanes={len(cold_lanes)} | cold shipments={len(cold)}")
    print(f"Variance explained by k={K} latent factors: {lr.explained_*100:.1f}%")
    tr_a, emb = lr.augment(tr); co_a, _ = lr.augment(cold)
    mu = tr[tgt].mean()
    r_ctx = Ridge(alpha=LAMBDA).fit(tr[feats], tr[tgt])
    r_lref = Ridge(alpha=LAMBDA).fit(tr_a[feats + emb], tr_a[tgt])
    rows = {"Global mean": calculate_metrics(cold[tgt], np.full(len(cold), mu)),
            "Context only (Ridge)": calculate_metrics(cold[tgt], r_ctx.predict(cold[feats]), len(feats)),
            "Context + LREF embeddings": calculate_metrics(cold[tgt], r_lref.predict(co_a[feats + emb]), len(feats) + K)}
    t2 = pd.DataFrame(rows).T[["R2", "RMSE", "MAE"]]
    print(t2.round(4)); t2.to_csv("results/novelty_lref.csv")
    joblib.dump(lr, "models/novelty_lref.joblib")

    # ---------- AUDIT ----------
    print("\n" + "=" * 70, "\nNOVELTY 3: Uncertainty-calibrated audit flagging\n" + "=" * 70)
    rng = np.random.RandomState(SEED)
    y_rep = yte.values + rng.normal(0, 6.0, len(yte))
    anomaly = rng.rand(len(yte)) < 0.10
    y_rep[anomaly] *= rng.uniform(0.6, 0.8, anomaly.sum())          # 20-40% under-reporting
    ad = audit(y_rep, yhat, lo, hi, s_tot); ad["true_anomaly"] = anomaly
    ad.to_csv("results/novelty_audit_flags.csv", index=False)
    print(ad.status.value_counts().to_string())
    flagged = ad.status != "PASS"
    print(f"\nRecall (anomalies caught)       : {(flagged & anomaly).sum() / anomaly.sum():.3f}")
    print(f"Precision                        : {(flagged & anomaly).sum() / max(flagged.sum(), 1):.3f}")
    print(f"False-positive rate (honest)     : {(flagged & ~anomaly).sum() / (~anomaly).sum():.3f}")
    hp = ad.status == "REVIEW_HIGH_PRIORITY"
    print(f"High-priority tier precision     : {(hp & anomaly).sum() / max(hp.sum(), 1):.3f}  (n={hp.sum()})")


if __name__ == "__main__":
    main()