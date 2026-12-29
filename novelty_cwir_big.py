"""
novelty_cwir_big.py -- Scaled-up CWIR experiment (Novelty 1).

Run from project root:   python novelty_cwir_big.py
Saves: results/novelty_cwir_big.csv        (every single run)
       results/novelty_cwir_summary.csv    (mean +- std over seeds)
       results/novelty_cwir_gamma.csv      (gamma ablation)
       figures/novelty_cwir_big.png        (4-panel chart)

What is varied (compared with novelty_demo.py):
  * full dataset (100,000 shipments)                 instead of 20,000
  * sparsity 0%,10%,20%,30%,40%,50%,60%               instead of only 20%
  * 3 seeds (different split + different missing mask)
  * baselines: Median, KNN imputer, MICE (IterativeImputer)   instead of only Median
  * ablation: gamma = 0 (imputer only, NO weights), 0.5, 1, 2, 5
  * interval quality: coverage + width, CWIR vs constant-width interval, split by row uncertainty
"""
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.model_selection import train_test_split

from novelty_demo import CWIR
from src.data_processing import load_raw_dataset, clean_and_augment_data, get_feature_lists, inject_controlled_sparsity
from src.models import calculate_metrics

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

SPARSITY = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
SEEDS = [0, 1, 2]
GAMMAS = [0.0, 0.5, 1.0, 2.0, 5.0]
LAM = 10.0
KNN_SEED, KNN_TRAIN_ROWS = 0, 8000        # KNN is O(n^2): fit on an 8k-row subsample, seed 0 only


def weighted_ridge(Ximp, y, w, lam=LAM):
    """beta = (X^T W X + lam I)^-1 X^T W y   (standardised X, intercept not penalised) -> raw-space beta, b0, sigma."""
    mu, sc = Ximp.mean(), Ximp.std().clip(lower=1e-8)
    Z = np.hstack([np.ones((len(Ximp), 1)), ((Ximp - mu) / sc).values])
    P = np.eye(Z.shape[1]) * lam; P[0, 0] = 0.0
    b = np.linalg.solve(Z.T @ (w[:, None] * Z) + P, Z.T @ (w * y))
    beta = b[1:] / sc.values
    b0 = b[0] - np.sum(beta * mu.values)
    sigma = float(np.sqrt(np.mean((y - (Ximp.values @ beta + b0)) ** 2)))
    return beta, b0, sigma


def run_one(Xtr_s, Xte_s, ytr, yte, do_knn):
    rec = []
    n_f = Xtr_s.shape[1]

    def add(method, yhat, **extra):
        m = calculate_metrics(yte, yhat, n_f)
        rec.append(dict(Method=method, R2=m["R2"], RMSE=m["RMSE"], MAE=m["MAE"], **extra))

    # ---- baselines: impute -> Ridge --------------------------------------------------------
    med = SimpleImputer(strategy="median").fit(Xtr_s)
    Xtr_m, Xte_m = med.transform(Xtr_s), med.transform(Xte_s)
    r = Ridge(alpha=LAM).fit(Xtr_m, ytr)
    yhat_med = r.predict(Xte_m)
    sig_med = float(np.sqrt(np.mean((ytr - r.predict(Xtr_m)) ** 2)))
    lo, hi = yhat_med - 1.96 * sig_med, yhat_med + 1.96 * sig_med
    inside = (yte >= lo) & (yte <= hi)
    add("Median + Ridge", yhat_med, CI_coverage=inside.mean(), CI_width=(hi - lo).mean())

    mice = IterativeImputer(BayesianRidge(), max_iter=3, random_state=0).fit(Xtr_s)
    add("MICE + Ridge", Ridge(alpha=LAM).fit(mice.transform(Xtr_s), ytr).predict(mice.transform(Xte_s)))

    if do_knn:
        sub = Xtr_s.iloc[:KNN_TRAIN_ROWS]
        knn = KNNImputer(n_neighbors=5).fit(sub)
        add("KNN + Ridge", Ridge(alpha=LAM).fit(knn.transform(Xtr_s.iloc[:KNN_TRAIN_ROWS]), ytr.iloc[:KNN_TRAIN_ROWS])
            .predict(knn.transform(Xte_s)))

    # ---- CWIR (Bayesian imputer fitted ONCE, weights recomputed for every gamma) ----------------
    cw = CWIR().fit_imputer(Xtr_s)
    Xtr_i, Sig_tr, U_tr, _ = cw.impute(Xtr_s)
    Xte_i, Sig_te, U_te, _ = cw.impute(Xte_s)
    ytr_a = np.asarray(ytr, float)
    for g in GAMMAS:
        w = 1.0 / (1.0 + g * U_tr)
        beta, b0, sigma = weighted_ridge(Xtr_i, ytr_a, w)
        yhat = Xte_i.values @ beta + b0
        s_tot = np.sqrt(sigma ** 2 + (Sig_te.values ** 2) @ (beta ** 2))
        lo, hi = yhat - 1.96 * s_tot, yhat + 1.96 * s_tot
        inside = ((yte.values >= lo) & (yte.values <= hi))
        hiU = U_te > np.median(U_te) if np.ptp(U_te) > 0 else np.zeros(len(U_te), bool)
        name = "Imputer only (gamma=0, no weights)" if g == 0 else ("CWIR (gamma=1)" if g == 1 else f"CWIR gamma={g}")
        add(name, yhat, gamma=g, CI_coverage=inside.mean(), CI_width=(hi - lo).mean(),
            Cov_lowU=inside[~hiU].mean() if (~hiU).any() else np.nan,
            Cov_highU=inside[hiU].mean() if hiU.any() else np.nan)
    return rec


def main():
    t0 = time.time()
    df, _, _ = clean_and_augment_data(load_raw_dataset())
    fl = get_feature_lists(); feats = fl["numerical"] + fl["categorical"]
    X, y = df[feats], df[fl["target"]]
    print(f"Dataset: {len(df):,} shipments, {len(feats)} features")

    rows = []
    for s in SPARSITY:
        for seed in SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
            Xtr_s, _ = inject_controlled_sparsity(Xtr, s, seed)
            Xte_s, _ = inject_controlled_sparsity(Xte, s, seed + 100)
            for r in run_one(Xtr_s, Xte_s, ytr, yte, do_knn=(seed == KNN_SEED)):
                r.update(Sparsity=s, Seed=seed); rows.append(r)
            print(f"sparsity {s:.0%} seed {seed} done  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv("results/novelty_cwir_big.csv", index=False)

    keep = ["Median + Ridge", "MICE + Ridge", "KNN + Ridge", "Imputer only (gamma=0, no weights)", "CWIR (gamma=1)"]
    main_df = res[res.Method.isin(keep)]
    summ = main_df.groupby(["Sparsity", "Method"])[["R2", "RMSE", "MAE", "CI_coverage", "CI_width"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv("results/novelty_cwir_summary.csv", index=False)

    g30 = res[(res.Method.str.startswith("CWIR") | res.Method.str.startswith("Imputer only"))]
    gam = g30.groupby(["Sparsity", "gamma"])[["R2", "RMSE", "CI_coverage", "CI_width"]].mean().reset_index()
    gam.to_csv("results/novelty_cwir_gamma.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n=== R2 (mean over 3 seeds; KNN = seed 0 only) ===")
    print(main_df.pivot_table(index="Sparsity", columns="Method", values="R2")[keep].round(4).to_string())
    print("\n=== RMSE (kg CO2) ===")
    print(main_df.pivot_table(index="Sparsity", columns="Method", values="RMSE")[keep].round(2).to_string())
    c = res[res.Method == "CWIR (gamma=1)"].groupby("Sparsity")[["CI_coverage", "CI_width", "Cov_lowU", "Cov_highU"]].mean()
    m = res[res.Method == "Median + Ridge"].groupby("Sparsity")[["CI_coverage", "CI_width"]].mean().add_prefix("Const_")
    print("\n=== 95% interval quality: CWIR vs constant-width interval ===")
    print(c.join(m).round(3).to_string())
    print("\n=== gamma ablation (R2) ===")
    print(gam.pivot(index="Sparsity", columns="gamma", values="R2").round(4).to_string())

    # ------------------------------ chart ------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    sty = {"Median + Ridge": ("tab:gray", "o"), "MICE + Ridge": ("tab:green", "s"), "KNN + Ridge": ("tab:purple", "^"),
           "Imputer only (gamma=0, no weights)": ("tab:orange", "d"), "CWIR (gamma=1)": ("tab:red", "o")}
    for metric, a, yl in [("R2", ax[0, 0], "R2"), ("RMSE", ax[0, 1], "RMSE (kg CO2)")]:
        for meth in keep:
            d = main_df[main_df.Method == meth].groupby("Sparsity")[metric].agg(["mean", "std"]).reset_index()
            col, mk = sty[meth]
            a.errorbar(d.Sparsity * 100, d["mean"], yerr=d["std"].fillna(0), color=col, marker=mk, capsize=2,
                       lw=2.4 if "CWIR" in meth else 1.4, label=meth)
        a.set_xlabel("missing values (%)"); a.set_ylabel(yl); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("Accuracy vs sparsity (mean +- std, 3 seeds)")
    ax[0, 1].set_title("Error vs sparsity")
    cc = res[res.Method == "CWIR (gamma=1)"].groupby("Sparsity")[["CI_coverage", "CI_width"]].mean()
    mm = res[res.Method == "Median + Ridge"].groupby("Sparsity")[["CI_coverage", "CI_width"]].mean()
    ax[1, 0].plot(cc.index * 100, cc.CI_coverage * 100, "o-", color="tab:red", label="CWIR interval")
    ax[1, 0].plot(mm.index * 100, mm.CI_coverage * 100, "o--", color="tab:gray", label="Constant-width interval")
    ax[1, 0].axhline(95, color="k", ls=":", label="95% target"); ax[1, 0].set_ylim(85, 101)
    ax[1, 0].set_xlabel("missing values (%)"); ax[1, 0].set_ylabel("coverage (%)"); ax[1, 0].set_title("95% interval coverage")
    ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=.3)
    for g in GAMMAS:
        d = gam[gam.gamma == g]
        ax[1, 1].plot(d.Sparsity * 100, d.R2, "o-", label=f"gamma={g}")
    ax[1, 1].set_xlabel("missing values (%)"); ax[1, 1].set_ylabel("R2"); ax[1, 1].set_title("Ablation: effect of weight strength gamma")
    ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("figures/novelty_cwir_big.png", dpi=200)
    print(f"\nSaved results/novelty_cwir_big.csv, novelty_cwir_summary.csv, novelty_cwir_gamma.csv, figures/novelty_cwir_big.png  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()