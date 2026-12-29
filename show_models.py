import joblib, pandas as pd, __main__
from novelty_demo import CWIR, LREF
__main__.CWIR, __main__.LREF = CWIR, LREF   # joblib ko classes dhundhne ke liye

cw = joblib.load("models/novelty_cwir.joblib")
lr = joblib.load("models/novelty_lref.joblib")

print("=== CWIR trained model ===")
print("gamma =", cw.gamma, "| lambda =", cw.lam)
print("intercept =", round(cw.b0_, 3), "| residual sigma =", round(cw.sigma_model_, 3))
coef = pd.Series(cw.beta_raw_, index=cw.cols)
print("Top 8 coefficients (beta):")
print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(8))
print("Row weights w_i: min/mean/max =",
      cw.w_train_.min().round(3), cw.w_train_.mean().round(3), cw.w_train_.max().round(3))

print("\n=== LREF trained model ===")
print("k =", lr.k, "| variance explained =", round(lr.explained_ * 100, 1), "%")
print("Singular values (Sigma):", lr.S_.round(3))
print("Latent embeddings of first 5 lanes:")
print(lr.train_emb_.head())