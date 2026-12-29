r"""
novelty_consolidation.py -- Novelty 5: Emission-Aware Load Consolidation (EALC).
A decision layer on top of the fitted CO2 regression law. No missing values, no sparsity.

Run from the project root (the folder that contains src/):      python novelty_consolidation.py
Stand-alone: needs only the project's own src/ package. No other novelty file is required.

Outputs
    results/novelty_ealc_law_r2.csv       R2 / Adj R2 / RMSE / MAE of the law that drives every saving
    figures/novelty_ealc_r2.png           law vs actual + R2 bars
    results/novelty_ealc_big.csv          every run (3 seeds x window x tolerance x method, and capacity sweep)
    results/novelty_ealc_summary.csv      mean +- std over seeds
    figures/novelty_ealc.png              4-panel chart of the savings
    models/novelty_ealc.joblib            fitted law (plain dict, loads anywhere):
                                              import joblib; m = joblib.load("models/novelty_ealc.joblib"); print(m["theta"])

=====================================================  FORMULAS  =====================================================
1. THE LAW  (4 parameters, fitted by non-linear least squares,  theta >= 0)
       E(i) = ( a*d_i + b*tk_i + c*W_i ) * ( 1 + k*traffic_i )              emission (kg CO2) of shipment i driving alone
              tk_i = cargo_i * d_i / 1000        (ton-km)
              W_i  = cargo_i * elev_gain_i / 1000 (climbing work)
       theta_hat = argmin  sum_i ( y_i - E(i) )^2

2. ONE TRUCK CARRYING A SET S OF SHIPMENTS      (conservative: the truck drives the hardest member's trip)
       E(S) = ( a*D_S + (b*D_S + c*H_S) * W_S/1000 ) * ( 1 + k*T_S )
       W_S = sum_{i in S} cargo_i <= CAP,   D_S = max d_i,   H_S = max elev_gain_i,   T_S = max traffic_i

3. KEY DERIVATION  (why consolidation pays)
       The payload terms b*D*W/1000 and c*H*W/1000 are linear in cargo, so sharing a truck does not change them.
       For two shipments with the same D, H, T:
              Saving(i,j) = E(i) + E(j) - E(i U j) = a * D * (1 + k*T)          (only the fixed per-km term is saved)
       The script verifies this identity numerically.

4. EVALUATION
       Regression law :  R2 = 1 - SSE/SST ,  Adj R2 = 1 - (1-R2)(n-1)/(n-p-1) ,  RMSE ,  MAE
                         on unseen shipments (random split) and out-of-range shipments (cargo, distance, speed extrapolation)
       Consolidation  :  Saved% = 100 * ( 1 - sum_trucks E(S) / sum_shipments E(i) )
                         (model-estimated: the dataset has no measured CO2 for a merged truck, so R2 is not defined for it)

=====================================================  ALGORITHMS  ===================================================
Shipments are grouped by (lane, departure window).  Inside a group:
    FFD      baseline.  First-Fit-Decreasing bin packing by cargo; the distance tolerance tau is a HARD bin width on log(distance).
    SAVINGS  proposed.  Shipments sorted by distance (longest first).  Each one joins the open truck with the largest FORMULA saving
                 E(truck) + E(i) - E(truck U i),  but only if that saving is > 0 and capacity / tau allow it; otherwise it opens a new truck.

Prior-art note: load-dependent emission models and shipment consolidation are well known (e.g. the Pollution-Routing Problem).
The contribution here is a savings rule driven by a data-fitted law, evaluated on this dataset.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from src.models import calculate_metrics
from src.data_processing import load_raw_dataset, clean_and_augment_data, get_feature_lists

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True); os.makedirs("models", exist_ok=True)

WINDOWS = [6, 12, 24]                       # departure window (hours)
TAUS = [0.05, 0.10, 0.25, 0.50, np.inf]     # allowed log-distance gap inside one truck (0.10 ~ 10%)
CAPS = [25.0, 30.0, 40.0]                   # truck capacity sweep (t)
CAP0, SEEDS = 30.0, [0, 1, 2]
TAU_LABEL = {0.05: "5%", 0.10: "10%", 0.25: "25%", 0.50: "50%", np.inf: "any"}
THETA_NAMES = ["a_per_km", "b_per_ton_km", "c_per_climb_work", "k_traffic"]
TARGET = "co2_emission"


def fit_law(d):
    """Formula 1: theta_hat = argmin sum( y - (a*d + b*tk + c*W)(1 + k*traffic) )^2 , theta >= 0  (non-linear least squares)."""
    f = lambda th: (th[0] * d.distance_km + th[1] * d.ton_km + th[2] * d.climbing_work) * (1 + th[3] * d.traffic_index) - d[TARGET]
    return least_squares(f, x0=[0.15, 8.0, 0.9, 0.1], bounds=(0, np.inf), method="trf").x


def law_predict(theta, d):
    return ((theta[0] * d.distance_km + theta[1] * d.ton_km + theta[2] * d.climbing_work) * (1 + theta[3] * d.traffic_index)).values


class EALC:
    """Emission-Aware Load Consolidation on top of the fitted emission law."""

    def __init__(self, theta=None): self.theta_ = None if theta is None else np.asarray(theta, float)

    def fit(self, d): self.theta_ = fit_law(d); return self

    def E(self, D, H, W, T):                                                   # Formula 2, vectorised
        a, b, c, k = self.theta_
        return (a * D + (b * D + c * H) * W / 1000.0) * (1.0 + k * T)

    # ---------------- proposed: formula-driven best-savings-fit ----------------------------------
    def group_savings(self, dist, elev, traf, w, cap, tau):
        n, m = len(dist), 0
        Dt, Ht, Tt, Wt = (np.empty(n) for _ in range(4))
        for i in np.argsort(-dist, kind="stable"):                              # longest shipment first
            di, ei, ti, wi = dist[i], elev[i], traf[i], w[i]
            if m:
                ok = (Wt[:m] + wi <= cap) & (np.log(Dt[:m] / di) <= tau)
                if ok.any():
                    ix = np.flatnonzero(ok)
                    Hn, Tn, Wn = np.maximum(Ht[ix], ei), np.maximum(Tt[ix], ti), Wt[ix] + wi
                    sav = self.E(Dt[ix], Ht[ix], Wt[ix], Tt[ix]) + self.E(di, ei, wi, ti) - self.E(Dt[ix], Hn, Wn, Tn)
                    j = int(sav.argmax())
                    if sav[j] > 0:                                              # merge only if the LAW says it saves CO2
                        t = ix[j]; Ht[t], Tt[t], Wt[t] = Hn[j], Tn[j], Wn[j]
                        continue
            Dt[m], Ht[m], Tt[m], Wt[m] = di, ei, ti, wi; m += 1
        return float(self.E(Dt[:m], Ht[:m], Wt[:m], Tt[:m]).sum()), m

    # ---------------- baseline: First-Fit-Decreasing by cargo, hard distance bins ----------------
    def group_ffd(self, dist, elev, traf, w, cap, tau):
        key = np.floor(np.log(dist) / tau).astype(int) if np.isfinite(tau) else np.zeros(len(dist), int)
        total, trips = 0.0, 0
        for kb in np.unique(key):
            sel = np.flatnonzero(key == kb)
            rem, Dm, Hm, Tm, Wm = [], [], [], [], []
            for i in sel[np.argsort(-w[sel], kind="stable")]:
                for j in range(len(rem)):
                    if rem[j] >= w[i]:
                        rem[j] -= w[i]; Wm[j] += w[i]
                        Dm[j], Hm[j], Tm[j] = max(Dm[j], dist[i]), max(Hm[j], elev[i]), max(Tm[j], traf[i]); break
                else:
                    rem.append(cap - w[i]); Wm.append(w[i]); Dm.append(dist[i]); Hm.append(elev[i]); Tm.append(traf[i])
            total += float(self.E(np.array(Dm), np.array(Hm), np.array(Wm), np.array(Tm)).sum()); trips += len(rem)
        return total, trips

    def consolidate(self, d, method="SAVINGS", window_h=6, tau=0.25, cap=CAP0):
        """d: DataFrame with lane_id, time_of_day, distance_km, elevation_gain, traffic_index, cargo_weight.
        Returns (total CO2 in kg after consolidation, number of trucks)."""
        dist, elev, traf, w = (d[c].values.astype(float) for c in
                               ["distance_km", "elevation_gain", "traffic_index", "cargo_weight"])
        gid = d.groupby(["lane_id", (d.time_of_day // window_h).astype(int)], sort=False).ngroup().values
        order = np.argsort(gid, kind="stable"); bounds = np.flatnonzero(np.diff(gid[order])) + 1
        fn = self.group_savings if method == "SAVINGS" else self.group_ffd
        tot, trips = 0.0, 0
        for ix in np.split(order, bounds):
            e, t = fn(dist[ix], elev[ix], traf[ix], w[ix], cap, tau); tot += e; trips += t
        return tot, trips

    def baseline_co2(self, d):                                                  # every shipment on its own truck
        return float(self.E(d.distance_km.values, d.elevation_gain.values, d.cargo_weight.values, d.traffic_index.values).sum())


def verify_derivation(eal):
    """Formula 3: two identical shipments in one truck -> saving must equal a*D*(1+k*T)."""
    a, b, c, k = eal.theta_
    D, H, T, w = 800.0, 500.0, 0.4, 12.0
    sep = 2 * eal.E(D, H, w, T); merged = eal.E(D, H, 2 * w, T)
    print(f"Derivation check: separate = {sep:.3f}, merged = {merged:.3f}, saving = {sep - merged:.3f}  vs  a*D*(1+kT) = {a * D * (1 + k * T):.3f}")
    assert abs((sep - merged) - a * D * (1 + k * T)) < 1e-9, "derivation check failed"


def law_quality(df, feats):
    """Formula 4 (regression part): R2 / Adj R2 / RMSE / MAE of the emission law, fitted on a training part only and scored on
    unseen shipments (random split) and out-of-range shipments (extrapolation). Ridge on all 25 features is a reference."""
    scen = {
        "Random 80/20 split": train_test_split(df, test_size=0.2, random_state=42),
        "Extrapolate cargo (train <=18 t, test >22 t)": (df[df.cargo_weight <= 18], df[df.cargo_weight > 22]),
        "Extrapolate distance (train <=1200 km, test >1500 km)": (df[df.distance_km <= 1200], df[df.distance_km > 1500]),
        "Extrapolate speed (train <=70 km/h, test >85 km/h)": (df[df.avg_speed <= 70], df[df.avg_speed > 85]),
    }
    rows, keep = [], None
    for name, (tr, te) in scen.items():
        pred = law_predict(fit_law(tr), te); m = calculate_metrics(te[TARGET], pred, 4)
        rows.append(dict(Scenario=name, Model="Emission law (4 parameters)", n_test=len(te), R2=m["R2"],
                         Adj_R2=m["Adjusted_R2"], RMSE=m["RMSE"], MAE=m["MAE"]))
        rg = Ridge(alpha=10.0).fit(tr[feats], tr[TARGET]); m = calculate_metrics(te[TARGET], rg.predict(te[feats]), len(feats))
        rows.append(dict(Scenario=name, Model="Ridge (25 features, reference)", n_test=len(te), R2=m["R2"],
                         Adj_R2=m["Adjusted_R2"], RMSE=m["RMSE"], MAE=m["MAE"]))
        if keep is None: keep = (te[TARGET].values, pred)
    out = pd.DataFrame(rows); out.to_csv("results/novelty_ealc_law_r2.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== R2 of the emission law behind the savings (unseen shipments) ===")
    print(out.round(4).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    idx = np.random.RandomState(0).choice(len(keep[0]), 4000, replace=False)
    ax[0].scatter(keep[0][idx], keep[1][idx], s=5, alpha=.35, color="tab:red")
    lim = [0, keep[0].max() * 1.03]; ax[0].plot(lim, lim, "k--", lw=1)
    r2 = out[(out.Scenario == "Random 80/20 split") & out.Model.str.startswith("Emission")].R2.values[0]
    ax[0].set(xlabel="actual CO2 (kg)", ylabel="predicted CO2 (kg)", title=f"Law vs actual on unseen 20%  (R2 = {r2:.4f})"); ax[0].grid(alpha=.3)
    x = np.arange(4)
    for j, (mdl, col) in enumerate([("Emission law (4 parameters)", "tab:red"), ("Ridge (25 features, reference)", "tab:gray")]):
        v = out[out.Model == mdl].R2.values
        ax[1].bar(x + (j - .5) * .38, v, .38, color=col, label=mdl)
        for xi, vi in zip(x + (j - .5) * .38, v): ax[1].text(xi, vi + .002, f"{vi:.3f}", ha="center", fontsize=8)
    ax[1].set_xticks(x, ["Random\nsplit", "Cargo\nextrap.", "Distance\nextrap.", "Speed\nextrap."]); ax[1].set_ylim(.95, 1.005)
    ax[1].set(ylabel="R2", title="R2 on unseen and out-of-range shipments"); ax[1].legend(fontsize=8, loc="lower left"); ax[1].grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig("figures/novelty_ealc_r2.png", dpi=200); plt.close(fig)
    return out


def main():
    t0 = time.time()
    df, _, _ = clean_and_augment_data(load_raw_dataset())
    fl = get_feature_lists(); feats = fl["numerical"] + fl["categorical"]
    print(f"Dataset: {len(df):,} shipments | {df.lane_id.nunique()} lanes")

    # ---- Step 1: the law (Formula 1) and its derivation (Formula 3) ----------------------------------------------------
    full = EALC().fit(df)
    print("theta (a, b, c, k) =", np.round(full.theta_, 4))
    verify_derivation(full)
    assert np.allclose(full.E(df.distance_km.values, df.elevation_gain.values, df.cargo_weight.values, df.traffic_index.values),
                       law_predict(full.theta_, df)), "a single shipment on its own truck must equal the law"
    fixed_share = (full.theta_[0] * df.distance_km * (1 + full.theta_[3] * df.traffic_index)).sum() / full.baseline_co2(df)
    print(f"Fixed per-trip term a*D*(1+kT) = {fixed_share * 100:.1f}% of total emission (this is the only part consolidation can save)")

    # ---- Step 2: evaluation of the regression law (R2) ------------------------------------------------------------------
    law_r2 = law_quality(df, feats)

    # ---- Step 3: consolidation experiment (3 seeds) ---------------------------------------------------------------------
    rows = []
    for seed in SEEDS:
        sub = df.sample(frac=0.8, random_state=seed)                            # different 80% of shipments per seed
        eal = EALC().fit(sub)
        base, n0 = eal.baseline_co2(sub), len(sub)
        for win in WINDOWS:
            for tau in TAUS:
                for method in ["FFD", "SAVINGS"]:
                    e, t = eal.consolidate(sub, method, win, tau, CAP0)
                    rows.append(dict(Seed=seed, Sweep="window_tau", Method=method, Window_h=win, Tau=tau, Cap=CAP0,
                                     Trips=t, Trips_reduction_pct=100 * (1 - t / n0), CO2_t=e / 1000, Base_CO2_t=base / 1000,
                                     Saved_pct=100 * (1 - e / base)))
        for cap in CAPS:
            for method in ["FFD", "SAVINGS"]:
                e, t = eal.consolidate(sub, method, 6, 0.25, cap)
                rows.append(dict(Seed=seed, Sweep="capacity", Method=method, Window_h=6, Tau=0.25, Cap=cap, Trips=t,
                                 Trips_reduction_pct=100 * (1 - t / n0), CO2_t=e / 1000, Base_CO2_t=base / 1000,
                                 Saved_pct=100 * (1 - e / base)))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows); res["Tau_label"] = res.Tau.map(TAU_LABEL)
    res.to_csv("results/novelty_ealc_big.csv", index=False)
    summ = (res.groupby(["Sweep", "Method", "Window_h", "Tau_label", "Tau", "Cap"])[["Saved_pct", "Trips_reduction_pct", "CO2_t", "Trips"]]
              .agg(["mean", "std"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]; summ = summ.reset_index()
    summ.to_csv("results/novelty_ealc_summary.csv", index=False)

    pd.set_option("display.width", 200)
    w1 = res[res.Sweep == "window_tau"]
    for win in WINDOWS:
        print(f"\n=== CO2 saved % (mean of 3 seeds), window = {win} h, truck capacity {CAP0:.0f} t ===")
        p = w1[w1.Window_h == win].pivot_table(index="Tau", columns="Method", values="Saved_pct")
        p.index = [TAU_LABEL[i] for i in p.index]; print(p[["FFD", "SAVINGS"]].round(2).to_string())
    print("\n=== Trips removed % (window 6 h) ===")
    p = w1[w1.Window_h == 6].pivot_table(index="Tau", columns="Method", values="Trips_reduction_pct"); p.index = [TAU_LABEL[i] for i in p.index]
    print(p[["FFD", "SAVINGS"]].round(1).to_string())
    print("\n=== Capacity sensitivity (window 6 h, tau 25%): CO2 saved % ===")
    print(res[res.Sweep == "capacity"].pivot_table(index="Cap", columns="Method", values="Saved_pct")[["FFD", "SAVINGS"]].round(2).to_string())
    d6 = (w1[w1.Window_h == 6].pivot_table(index=["Seed", "Tau"], columns="Method", values="Saved_pct"))
    d6["gain_pp"] = d6["SAVINGS"] - d6["FFD"]
    gain = d6.groupby("Tau")["gain_pp"].agg(["mean", "std"]); gain.index = [TAU_LABEL[i] for i in gain.index]
    print("\n=== SAVINGS minus FFD, percentage points (window 6 h; mean +- std over 3 seeds) ===")
    print(gain.round(2).to_string())

    # ---- model: plain dict so it loads anywhere (no class needed) -------------------------------------------------------
    joblib.dump({"theta": full.theta_.tolist(), "theta_names": THETA_NAMES, "cap_tonnes": CAP0,
                 "formula": "E(S) = (a*D + (b*D + c*H) * W/1000) * (1 + k*T)"}, "models/novelty_ealc.joblib")
    print("\nSaved models/novelty_ealc.joblib")

    # ----------------------------- chart -------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.5)); lab = [TAU_LABEL[t] for t in TAUS]
    for method, col in [("FFD", "tab:gray"), ("SAVINGS", "tab:red")]:
        for win, ls in [(6, "-"), (24, "--")]:
            g = w1[(w1.Method == method) & (w1.Window_h == win)].groupby("Tau")["Saved_pct"].agg(["mean", "std"]).loc[TAUS]
            ax[0, 0].errorbar(range(len(TAUS)), g["mean"], yerr=g["std"], color=col, ls=ls, marker="o", capsize=2,
                              label=f"{method}, {win} h window")
    ax[0, 0].set_xticks(range(len(TAUS)), lab); ax[0, 0].set_xlabel("allowed distance gap inside one truck")
    ax[0, 0].set_ylabel("CO2 saved vs no consolidation (%)"); ax[0, 0].set_title("Saving vs distance tolerance"); ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=.3)
    hm = w1[w1.Method == "SAVINGS"].pivot_table(index="Window_h", columns="Tau", values="Saved_pct")[TAUS]
    im = ax[0, 1].imshow(hm.values, cmap="Greens", aspect="auto", origin="lower")
    ax[0, 1].set_xticks(range(len(TAUS)), lab); ax[0, 1].set_yticks(range(len(WINDOWS)), [f"{w} h" for w in WINDOWS])
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]): ax[0, 1].text(j, i, f"{hm.values[i, j]:.1f}", ha="center", va="center")
    ax[0, 1].set(xlabel="distance tolerance", ylabel="departure window", title="Proposed (SAVINGS): CO2 saved %"); plt.colorbar(im, ax=ax[0, 1])
    cp = res[res.Sweep == "capacity"].groupby(["Cap", "Method"])["Saved_pct"].mean().unstack()
    x = np.arange(len(CAPS)); ax[1, 0].bar(x - .2, cp["FFD"], .4, color="tab:gray", label="FFD"); ax[1, 0].bar(x + .2, cp["SAVINGS"], .4, color="tab:red", label="SAVINGS")
    ax[1, 0].set_xticks(x, [f"{int(c)} t" for c in CAPS]); ax[1, 0].set(xlabel="truck capacity", ylabel="CO2 saved (%)", title="Capacity sensitivity (6 h, tau 25%)")
    ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis="y")
    for method, col, mk in [("FFD", "tab:gray", "o"), ("SAVINGS", "tab:red", "s")]:
        g = w1[w1.Method == method].groupby(["Window_h", "Tau"])[["Trips_reduction_pct", "Saved_pct"]].mean()
        ax[1, 1].scatter(g.Trips_reduction_pct, g.Saved_pct, color=col, marker=mk, label=method)
    ax[1, 1].set(xlabel="trips removed (%)", ylabel="CO2 saved (%)", title="Fewer trips -> less CO2 (fixed per-trip term)")
    ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig("figures/novelty_ealc.png", dpi=200); plt.close(fig)

    # ----------------------------- headline summary ------------------------------------------------------------------
    r2 = law_r2[(law_r2.Scenario == "Random 80/20 split") & law_r2.Model.str.startswith("Emission")].iloc[0]
    s = w1[(w1.Window_h == 6) & (w1.Tau == 0.25)].groupby("Method")["Saved_pct"].mean()
    print("\n" + "=" * 78 + "\nHEADLINE")
    print(f"  Law (4 parameters) on unseen shipments : R2 = {r2.R2:.4f}, Adj R2 = {r2.Adj_R2:.4f}, RMSE = {r2.RMSE:.2f} kg, MAE = {r2.MAE:.2f} kg")
    print(f"  Savings, 6 h window, 25% tolerance     : SAVINGS {s['SAVINGS']:.2f}%  vs  FFD {s['FFD']:.2f}%  (model-estimated)")
    print("=" * 78)
    print(f"Saved results/novelty_ealc_*.csv, figures/novelty_ealc.png, figures/novelty_ealc_r2.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()