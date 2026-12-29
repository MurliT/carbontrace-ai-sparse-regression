"""
novelty_audit_big.py -- Scaled-up Uncertainty-Calibrated Audit Flagging (Novelty 3).

Run from project root:   python novelty_audit_big.py
Saves: results/novelty_audit_big.csv      (every single audit run)
       results/novelty_audit_summary.csv  (mean over seeds)
       figures/novelty_audit_big.png

Simulation protocol (the dataset has no real carrier claims, so we simulate them):
  * honest carrier   : y_rep = y_true * (1 + N(0, 3%))                  (small reporting noise)
  * cheating carrier : 10% of shipments, y_rep = y_true * f * (1 + N(0, 3%)),  f = 0.9 ... 0.5
                       i.e. 10% ... 50% under-reporting
  * features of the test shipments get 10-60% missing values (the audit only sees the features)

Three audit rules are compared (same data, same cheating carriers):
  A  Naive point rule       : flag if |y_rep - y_hat| / y_hat > 10%
  B  Constant-width CI      : median-impute + Ridge, flag if y_rep outside y_hat +- 1.96 * sigma_residual
  C  Proposed (CWIR CI)     : flag if y_rep outside y_hat +- 1.96 * sigma_total,i  (sigma_total^2 = sigma_model^2 + sum_j beta_j^2 sigma_ij^2)
                              tier HIGH_PRIORITY if sigma_total <= median, else DATA_SPARSITY
"""
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from novelty_demo import CWIR
from novelty_cwir_big import weighted_ridge, LAM
from src.data_processing import load_raw_dataset, clean_and_augment_data, get_feature_lists, inject_controlled_sparsity

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

SPARSITY = [0.10, 0.20, 0.30, 0.40, 0.60]
UNDER = [0.10, 0.20, 0.30, 0.40, 0.50]       # under-reporting size
SEEDS = [0, 1, 2]
PREVALENCE, HONEST_NOISE, NAIVE_TOL, GAMMA = 0.10, 0.03, 0.10, 1.0


def rates(flag, anomaly, hiU, gap):
    """recall / precision / FPR / CO2 caught + FPR on low- and high-missingness rows."""
    tp, fp = (flag & anomaly).sum(), (flag & ~anomaly).sum()
    return dict(Recall=tp / max(anomaly.sum(), 1), Precision=tp / max(flag.sum(), 1),
                FPR=fp / max((~anomaly).sum(), 1), FlagRate=flag.mean(),
                FPR_lowU=(flag & ~anomaly & ~hiU).sum() / max((~anomaly & ~hiU).sum(), 1),
                FPR_highU=(flag & ~anomaly & hiU).sum() / max((~anomaly & hiU).sum(), 1),
                CO2_caught=gap[flag & anomaly].sum() / max(gap[anomaly].sum(), 1e-9))


def main():
    t0 = time.time()
    df, _, _ = clean_and_augment_data(load_raw_dataset())
    fl = get_feature_lists(); feats = fl["numerical"] + fl["categorical"]
    X, y = df[feats], df[fl["target"]]
    print(f"Dataset: {len(df):,} shipments")

    rows = []
    for s in SPARSITY:
        for seed in SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
            Xtr_s, _ = inject_controlled_sparsity(Xtr, s, seed)
            Xte_s, _ = inject_controlled_sparsity(Xte, s, seed + 100)

            # --- model C : CWIR with propagated imputation variance ---------------------------
            cw = CWIR().fit_imputer(Xtr_s)
            Xtr_i, _, U_tr, _ = cw.impute(Xtr_s)
            Xte_i, Sig_te, U_te, _ = cw.impute(Xte_s)
            beta, b0, sig = weighted_ridge(Xtr_i, np.asarray(ytr, float), 1.0 / (1.0 + GAMMA * U_tr))
            yhat_c = Xte_i.values @ beta + b0
            s_tot = np.sqrt(sig ** 2 + (Sig_te.values ** 2) @ (beta ** 2))
            lo_c, hi_c = yhat_c - 1.96 * s_tot, yhat_c + 1.96 * s_tot
            narrow = s_tot <= np.median(s_tot)
            hiU = U_te > np.median(U_te)

            # --- model B : median impute + Ridge, constant width -------------------------------
            med = SimpleImputer(strategy="median").fit(Xtr_s)
            rb = Ridge(alpha=LAM).fit(med.transform(Xtr_s), ytr)
            yhat_b = rb.predict(med.transform(Xte_s))
            sig_b = float(np.sqrt(np.mean((ytr - rb.predict(med.transform(Xtr_s))) ** 2)))
            lo_b, hi_b = yhat_b - 1.96 * sig_b, yhat_b + 1.96 * sig_b

            y_true = yte.values
            for u in UNDER:
                rng = np.random.RandomState(1000 * seed + int(u * 100))
                anomaly = rng.rand(len(y_true)) < PREVALENCE
                f = np.where(anomaly, 1.0 - u, 1.0)
                y_rep = y_true * f * (1 + rng.normal(0, HONEST_NOISE, len(y_true)))
                gap = np.clip(y_true - y_rep, 0, None)

                flagA = np.abs(y_rep - yhat_c) / np.clip(yhat_c, 1.0, None) > NAIVE_TOL
                flagB = (y_rep < lo_b) | (y_rep > hi_b)
                outC = (y_rep < lo_c) | (y_rep > hi_c)
                for name, fl_ in [("A Naive point rule", flagA), ("B Constant-width CI", flagB),
                                  ("C Proposed (CWIR CI)", outC)]:
                    rows.append(dict(Sparsity=s, Under=u, Seed=seed, Method=name, **rates(fl_, anomaly, hiU, gap)))
                # tiers of the proposed method
                hp, ds = outC & narrow, outC & ~narrow
                rows.append(dict(Sparsity=s, Under=u, Seed=seed, Method="C: HIGH_PRIORITY tier only",
                                 **rates(hp, anomaly, hiU, gap)))
                rows.append(dict(Sparsity=s, Under=u, Seed=seed, Method="C: DATA_SPARSITY tier only",
                                 **rates(ds, anomaly, hiU, gap)))
            print(f"sparsity {s:.0%} seed {seed} done ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv("results/novelty_audit_big.csv", index=False)
    num = ["Recall", "Precision", "FPR", "FlagRate", "FPR_lowU", "FPR_highU", "CO2_caught"]
    summ = res.groupby(["Sparsity", "Under", "Method"])[num].mean().reset_index()
    summ.to_csv("results/novelty_audit_summary.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    main3 = ["A Naive point rule", "B Constant-width CI", "C Proposed (CWIR CI)"]
    d = summ[summ.Method.isin(main3)]
    print("\n=== Recall: sparsity 20%, vary under-reporting size ===")
    print(d[d.Sparsity == 0.20].pivot(index="Under", columns="Method", values="Recall").round(3).to_string())
    print("\n=== Recall: under-reporting 30%, vary sparsity ===")
    print(d[d.Under == 0.30].pivot(index="Sparsity", columns="Method", values="Recall").round(3).to_string())
    print("\n=== False-positive rate on HONEST carriers (lower is better), under-reporting 30% ===")
    print(d[d.Under == 0.30].pivot(index="Sparsity", columns="Method", values="FPR").round(3).to_string())
    print("\n=== Precision (10% of carriers cheat), under-reporting 30% ===")
    print(d[d.Under == 0.30].pivot(index="Sparsity", columns="Method", values="Precision").round(3).to_string())
    print("\n=== Honest-carrier FPR split by missingness (sparsity 40%, under 30%) ===")
    print(d[(d.Sparsity == 0.40) & (d.Under == 0.30)].set_index("Method")[["FPR_lowU", "FPR_highU"]].round(3).to_string())
    print("\n=== Proposed method: tiers (under 30%) ===")
    t = summ[summ.Method.str.startswith("C") & (summ.Under == 0.30)]
    print(t.pivot(index="Sparsity", columns="Method", values="Precision").round(3).to_string())
    print("\n=== Share of total under-reported CO2 caught (under 30%) ===")
    print(d[d.Under == 0.30].pivot(index="Sparsity", columns="Method", values="CO2_caught").round(3).to_string())

    # ------------------------------- chart ---------------------------------------------------
    col = {"A Naive point rule": "tab:gray", "B Constant-width CI": "tab:blue", "C Proposed (CWIR CI)": "tab:red"}
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for m in main3:
        a = d[(d.Sparsity == 0.20) & (d.Method == m)]
        ax[0, 0].plot(a.Under * 100, a.Recall * 100, "o-", color=col[m], label=m)
        b = d[(d.Under == 0.30) & (d.Method == m)]
        ax[0, 1].plot(b.Sparsity * 100, b.Recall * 100, "o-", color=col[m], label=m)
        ax[1, 0].plot(b.Sparsity * 100, b.FPR * 100, "o-", color=col[m], label=m)
    ax[0, 0].set(xlabel="under-reporting size (%)", ylabel="recall (% of cheaters caught)", title="Detection vs size of cheating (20% missing features)")
    ax[0, 1].set(xlabel="missing features (%)", ylabel="recall (%)", title="Detection vs sparsity (30% under-reporting)")
    ax[1, 0].set(xlabel="missing features (%)", ylabel="false-positive rate on honest carriers (%)", title="Honest carriers wrongly flagged")
    ax[1, 0].axhline(5, color="k", ls=":", label="5% level")
    for a in ax.flat[:3]: a.legend(fontsize=8); a.grid(alpha=.3)
    hm = summ[summ.Method == "C Proposed (CWIR CI)"].pivot(index="Sparsity", columns="Under", values="Recall") * 100
    im = ax[1, 1].imshow(hm.values, cmap="Reds", vmin=0, vmax=100, aspect="auto", origin="lower")
    ax[1, 1].set_xticks(range(len(hm.columns)), [f"{int(c*100)}%" for c in hm.columns])
    ax[1, 1].set_yticks(range(len(hm.index)), [f"{int(i*100)}%" for i in hm.index])
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            ax[1, 1].text(j, i, f"{hm.values[i, j]:.0f}", ha="center", va="center", fontsize=9)
    ax[1, 1].set(xlabel="under-reporting size", ylabel="missing features", title="Proposed audit: recall (%)")
    plt.colorbar(im, ax=ax[1, 1])
    plt.tight_layout(); plt.savefig("figures/novelty_audit_big.png", dpi=200)
    print(f"\nSaved results/novelty_audit_big.csv, novelty_audit_summary.csv, figures/novelty_audit_big.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()