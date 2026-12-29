"""
novelty_lref_big.py -- Scaled-up LREF experiment.

Run from project root:   python novelty_lref_big.py
Saves: results/novelty_lref_big.csv, results/novelty_lref_summary.csv, figures/novelty_lref_big.png

What is varied (compared with novelty_demo.py):
  * full dataset (100,000 shipments)          instead of 20,000
  * k = 2, 4, 8 latent factors                instead of only 4
  * cold-lane share = 10%, 30%                instead of only 10%
  * 3 random seeds (different cold lanes)     instead of 1
  * Ridge (linear) AND XGBoost (nonlinear)    instead of only Ridge
  * 2 feature settings: "All features" and "Hard" (without travel_time, delay_risk,
    effective_speed -- the near-leakage proxies of CO2)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from novelty_demo import LREF
from src.data_processing import load_raw_dataset, clean_and_augment_data, get_feature_lists, split_lane_cold_start
from src.models import calculate_metrics

os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)

KS, RATIOS, SEEDS = [2, 4, 8], [0.10, 0.30], [0, 1, 2]
PROXY = ["travel_time", "delay_risk", "effective_speed"]


def make_model(name):
    if name == "Ridge":
        return Ridge(alpha=10.0)
    return XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42)


def main():
    df, _, _ = clean_and_augment_data(load_raw_dataset())
    print(f"Dataset: {len(df):,} shipments | {df.lane_id.nunique()} lanes")
    fl = get_feature_lists()
    all_feats = fl["numerical"] + fl["categorical"]
    settings = {"All features": all_feats, "Hard (no proxies)": [f for f in all_feats if f not in PROXY]}
    tgt = fl["target"]

    rows = []
    for sname, feats in settings.items():
        for ratio in RATIOS:
            for seed in SEEDS:
                tr, cold, cold_lanes = split_lane_cold_start(df, ratio, seed)
                y_tr, y_co = tr[tgt], cold[tgt]
                for mname in ["Ridge", "XGBoost"]:
                    # baseline: context only
                    m = make_model(mname).fit(tr[feats], y_tr)
                    r = calculate_metrics(y_co, m.predict(cold[feats]))
                    rows.append(dict(Setting=sname, ColdRatio=ratio, Seed=seed, Model=mname,
                                     Method="Context only", k=0, R2=r["R2"], RMSE=r["RMSE"], MAE=r["MAE"],
                                     ColdLanes=len(cold_lanes), ColdShipments=len(cold)))
                    for k in KS:
                        lr = LREF(k=k).fit(tr, feats)
                        tr_a, emb = lr.augment(tr); co_a, _ = lr.augment(cold)
                        m = make_model(mname).fit(tr_a[feats + emb], y_tr)
                        r = calculate_metrics(y_co, m.predict(co_a[feats + emb]))
                        rows.append(dict(Setting=sname, ColdRatio=ratio, Seed=seed, Model=mname,
                                         Method="Context + LREF", k=k, R2=r["R2"], RMSE=r["RMSE"], MAE=r["MAE"],
                                         ColdLanes=len(cold_lanes), ColdShipments=len(cold)))
                print(f"done: {sname} | cold={ratio:.0%} | seed={seed}")

    res = pd.DataFrame(rows)
    res.to_csv("results/novelty_lref_big.csv", index=False)

    # average over seeds
    summ = (res.groupby(["Setting", "ColdRatio", "Model", "Method", "k"])[["R2", "RMSE", "MAE"]]
               .mean().reset_index())
    base = summ[summ.Method == "Context only"].set_index(["Setting", "ColdRatio", "Model"])["RMSE"]
    summ["RMSE_change_vs_context_%"] = [
        0.0 if r.Method == "Context only" else
        100 * (r.RMSE - base[(r.Setting, r.ColdRatio, r.Model)]) / base[(r.Setting, r.ColdRatio, r.Model)]
        for r in summ.itertuples()]
    summ.to_csv("results/novelty_lref_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nAverage over 3 seeds (negative RMSE change = LREF helps)\n")
    for sname in settings:
        for model in ["Ridge", "XGBoost"]:
            t = summ[(summ.Setting == sname) & (summ.Model == model) & (summ.ColdRatio == 0.30)]
            print(f"--- {sname} | {model} | 30% cold lanes ---")
            print(t[["Method", "k", "R2", "RMSE", "MAE", "RMSE_change_vs_context_%"]].round(4).to_string(index=False))
            print()

    # chart: RMSE vs k, per setting, both models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sname in zip(axes, settings):
        for model, col in [("Ridge", "tab:blue"), ("XGBoost", "tab:red")]:
            t = summ[(summ.Setting == sname) & (summ.Model == model) & (summ.ColdRatio == 0.30)]
            b = t[t.Method == "Context only"].RMSE.values[0]
            l = t[t.Method == "Context + LREF"].sort_values("k")
            ax.plot(l.k, l.RMSE, "o-", color=col, label=f"{model} + LREF")
            ax.axhline(b, color=col, ls="--", alpha=0.6, label=f"{model} context only")
        ax.set_title(f"{sname} (30% cold lanes)"); ax.set_xlabel("latent factors k"); ax.set_ylabel("Cold-start RMSE (kg CO2)")
        ax.set_xticks(KS); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("figures/novelty_lref_big.png", dpi=200)
    print("Saved results/novelty_lref_big.csv, results/novelty_lref_summary.csv, figures/novelty_lref_big.png")


if __name__ == "__main__":
    main()