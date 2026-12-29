r"""
novelty_shapley_allocation.py -- Novelty 6: Law-Based Fair Emission Allocation (Shapley) and an Incremental-Emission Audit.
No missing values, no sparsity. Stand-alone: needs only the project's own src/ package.

Run from the project root (the folder that contains src/):      python novelty_shapley_allocation.py     (about 3-4 minutes)

Outputs
    results/novelty_alloc_law_r2.csv    R2 / Adj R2 / RMSE / MAE of the emission law that drives every allocation
    figures/novelty_alloc_r2.png        law vs actual + R2 bars (unseen and out-of-range shipments)
    results/novelty_alloc_big.csv       every run (3 seeds x 6 window/tolerance settings x 4 allocation rules)
    results/novelty_alloc_summary.csv   mean +- std over seeds
    results/novelty_alloc_bias.csv      how the tkm rule deviates from the fair share, by cargo / distance quintile
    results/novelty_alloc_audit.csv     audit recall / false-flag rate
    figures/novelty_alloc.png           4-panel chart
    models/novelty_alloc.joblib         fitted law (plain dict, loads anywhere)

=====================================================  FORMULAS  =====================================================
1. THE LAW (fitted on the data, theta = (a,b,c,k) >= 0, non-linear least squares)
       E(i) = ( a*d_i + b*tk_i + c*W_i ) * ( 1 + k*traffic_i )          tk = cargo*d/1000 ,  W = cargo*elev_gain/1000

2. A SHARED TRUCK CARRYING THE SET S  (truck drives the hardest member's trip)
       v(S) = E(S) = ( a*D_S + (b*D_S + c*H_S) * W_S/1000 ) * ( 1 + k*T_S )
       D_S = max d_i ,  H_S = max elev_gain_i ,  T_S = max traffic_i ,  W_S = sum cargo_i      (cooperative game with value v)

3. ALLOCATION RULES  (how to split v(N) between the n shipments of one truck)
       tkm-proportional :   x_i = v(N) * (cargo_i * d_i) / sum_j (cargo_j * d_j)         (common rule in freight accounting)
       mass-proportional:   x_i = v(N) * cargo_i / sum_j cargo_j
       equal split      :   x_i = v(N) / n
       Law-Shapley (proposed) :
            phi_i = sum over S subset of N\{i}  of  [ |S|! (n-|S|-1)! / n! ] * ( v(S U {i}) - v(S) )
       Efficiency: sum_i phi_i = v(N)   (checked numerically for every truck)

4. FAIRNESS TESTS
       Stand-alone rationality :  x_i <= v({i})                   (nobody pays more than driving alone)
       Coalition stability     :  sum_{i in S} x_i <= v(S) for every sub-group S      (nobody gains by splitting off)
       -> "violation" = a shipment (or a truck) that fails the test.

5. INCREMENTAL-EMISSION AUDIT (rule-free)
       Coalition stability on the grand coalition implies   x_i >= LB_i = v(N) - v(N \ {i})       (own incremental emission).
       A reported share r_i < LB_i cannot belong to any stable allocation, so it is flagged.
       Reference audit (needs a chosen rule): flag if log(r_i / phi_i) < q, q = 5%-quantile of honest scores.

6. EVALUATION OF THE REGRESSION LAW (R2 / MAE)
       Allocations have no measured ground truth (nobody measures a shipper's share of a shared truck), so R2 is computed for the
       REGRESSION LAW that is the value function of the game, on shipments it has not seen:
              R2 = 1 - SSE/SST ,  Adj R2 = 1 - (1-R2)(n-1)/(n-p-1) ,  RMSE ,  MAE
       (random 80/20 split + three out-of-range tests: cargo, distance and speed extrapolation; Ridge on 25 features is a reference)

Prior-art note: Shapley-value allocation of emissions to shipments in shared trucks, and comparison with EN-16258 / distance-based
rules, is established (e.g., Kellner; Kellner & Schneiderbauer; Heinold & Meisel). The part specific to this work is that the
characteristic function is a data-fitted law, plus the rule-free incremental-emission audit. Allocations are model-based, not measured.
"""
# ==== CORE START ====
import os, math, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from src.models import calculate_metrics

warnings.filterwarnings("ignore")
TARGET, CAP0, MAX_EXACT = "co2_emission", 30.0, 12
RULES = ["tkm-proportional", "mass-proportional", "equal split", "Law-Shapley"]
_FACT = [math.factorial(i) for i in range(MAX_EXACT + 2)]


def fit_law(d):
    """Formula 1: theta = argmin sum( y - (a*d + b*tk + c*W)(1 + k*traffic) )^2 , theta >= 0."""
    f = lambda th: (th[0] * d.distance_km + th[1] * d.ton_km + th[2] * d.climbing_work) * (1 + th[3] * d.traffic_index) - d[TARGET]
    return least_squares(f, x0=[0.15, 8.0, 0.9, 0.1], bounds=(0, np.inf), method="trf").x


def law_predict(theta, d):
    return ((theta[0] * d.distance_km + theta[1] * d.ton_km + theta[2] * d.climbing_work) * (1 + theta[3] * d.traffic_index)).values


def law_quality(df, feats):
    """Formula 6: R2 / Adj R2 / RMSE / MAE of the emission law, fitted on a training part only and scored on unseen shipments
    (random split) and out-of-range shipments (extrapolation). Returns (table, (actual, predicted) of the random split)."""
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
    return pd.DataFrame(rows), keep


def make_E(theta):
    a, b, c, k = theta
    return lambda D, H, W, T: (a * D + (b * D + c * H) * W / 1000.0) * (1.0 + k * T)       # Formula 2


def build_trucks(d, E, window_h=6, tau=0.25, cap=CAP0):
    """Pack shipments (same lane + departure window) with the formula-driven SAVINGS rule; return the multi-shipment trucks
    as lists of positional row indices of d, plus the attribute arrays."""
    dist, elev, traf, w = (d[c].values.astype(float) for c in ["distance_km", "elevation_gain", "traffic_index", "cargo_weight"])
    gid = d.groupby(["lane_id", (d.time_of_day // window_h).astype(int)], sort=False).ngroup().values
    order = np.argsort(gid, kind="stable"); bounds = np.flatnonzero(np.diff(gid[order])) + 1
    trucks = []
    for ix in np.split(order, bounds):
        n, m, mem = len(ix), 0, []
        Dt, Ht, Tt, Wt = (np.empty(n) for _ in range(4))
        for ii in np.argsort(-dist[ix], kind="stable"):                       # longest shipment first
            i = ix[ii]; di, ei, ti, wi = dist[i], elev[i], traf[i], w[i]
            if m:
                ok = (Wt[:m] + wi <= cap) & (np.log(Dt[:m] / di) <= tau)
                if ok.any():
                    jx = np.flatnonzero(ok)
                    Hn, Tn, Wn = np.maximum(Ht[jx], ei), np.maximum(Tt[jx], ti), Wt[jx] + wi
                    sav = E(Dt[jx], Ht[jx], Wt[jx], Tt[jx]) + E(di, ei, wi, ti) - E(Dt[jx], Hn, Wn, Tn)
                    j = int(sav.argmax())
                    if sav[j] > 0:                                              # merge only if the law says it saves CO2
                        t = jx[j]; Ht[t], Tt[t], Wt[t] = Hn[j], Tn[j], Wn[j]; mem[t].append(i); continue
            Dt[m], Ht[m], Tt[m], Wt[m] = di, ei, ti, wi; mem.append([i]); m += 1
        trucks += [t for t in mem if len(t) > 1]
    return trucks, (dist, elev, traf, w)


def truck_game(E, attrs, mem):
    """Value v(S) of every sub-group S of one truck (bitmask indexed, v(empty) = 0)."""
    dist, elev, traf, w = attrs
    n = len(mem); d_, e_, t_, w_ = dist[mem], elev[mem], traf[mem], w[mem]
    masks = np.arange(2 ** n); bits = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    v = E(np.where(bits, d_[None, :], 0.0).max(1), np.where(bits, e_[None, :], 0.0).max(1),
          bits @ w_, np.where(bits, t_[None, :], 0.0).max(1))
    v[0] = 0.0
    return n, bits, v, w_, d_


def shapley(n, bits, v):
    """Formula 3: exact Shapley value of every shipment of one truck."""
    pc, masks = bits.sum(1), np.arange(2 ** n)
    wts = np.array([_FACT[s] * _FACT[n - s - 1] / _FACT[n] for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        S = masks[~bits[:, i]]
        phi[i] = (wts[pc[S]] * (v[S | (1 << i)] - v[S])).sum()
    return phi


def allocations(n, bits, v, w_, d_):
    tot, tkm = v[-1], w_ * d_
    return {"tkm-proportional": tot * tkm / tkm.sum(), "mass-proportional": tot * w_ / w_.sum(),
            "equal split": np.full(n, tot / n), "Law-Shapley": shapley(n, bits, v)}


def run_config(df, theta, window_h=6, tau=0.25, keep_records=False, tol=1e-7):
    """Evaluate the four allocation rules on every multi-shipment truck of one consolidation setting."""
    E = make_E(theta)
    trucks, attrs = build_trucks(df, E, window_h, tau)
    st = {r: dict(ship=0, viol_ship=0, trucks=0, viol_truck=0, excess=[]) for r in RULES}
    rec, skipped = [], 0
    for tid, mem in enumerate(trucks):
        if len(mem) > MAX_EXACT: skipped += 1; continue
        n, bits, v, w_, d_ = truck_game(E, attrs, mem)
        al = allocations(n, bits, v, w_, d_)
        assert abs(al["Law-Shapley"].sum() - v[-1]) < 1e-6 * max(v[-1], 1.0), "Shapley efficiency failed"
        alone = v[1 << np.arange(n)]
        inner_b, inner_v = bits[1:-1], v[1:-1]                                  # every proper non-empty sub-group
        for r in RULES:
            a = al[r]; s = st[r]; viol = a > alone + tol
            s["ship"] += n; s["viol_ship"] += int(viol.sum()); s["trucks"] += 1
            s["excess"] += list((a - alone)[viol] / alone[viol])
            s["viol_truck"] += int(bool(viol.any()) or bool(((inner_b @ a) > inner_v + tol).any()))
        if keep_records:
            full = 2 ** n - 1; lb = v[-1] - v[full ^ (1 << np.arange(n))]        # incremental emission v(N) - v(N\{i})
            for i in range(n):
                rec.append(dict(truck=tid, size=n, cargo=w_[i], dist=d_[i], alone=alone[i], LB=lb[i], **{r: al[r][i] for r in RULES}))
    rows = []
    for r in RULES:
        s = st[r]
        rows.append(dict(Rule=r, Shipments=s["ship"], Trucks=s["trucks"], Skipped_trucks=skipped,
                         Pay_more_than_alone_pct=100 * s["viol_ship"] / max(s["ship"], 1),
                         Unstable_trucks_pct=100 * s["viol_truck"] / max(s["trucks"], 1),
                         Mean_excess_pct=100 * float(np.mean(s["excess"])) if s["excess"] else 0.0))
    return pd.DataFrame(rows), (pd.DataFrame(rec) if keep_records else None)


def audit_sim(rec, seed, sigma=0.03, prevalence=0.10, unders=(0.10, 0.20, 0.30, 0.40, 0.50)):
    """Under-reporting of shared-truck shares. Honest shippers report their share by an accepted rule x (1 + N(0, 3%)); cheaters
    report (1 - u) times that. A: incremental-emission lower bound (rule-free).  B: Shapley-reference score, 5% honest-quantile."""
    rng = np.random.RandomState(seed); N = len(rec); out = []
    qB = np.quantile(np.log((rec["Law-Shapley"] * (1 + rng.normal(0, sigma, N))) / rec["Law-Shapley"]), 0.05)
    for honest_rule in ["Law-Shapley", "tkm-proportional"]:
        for u in unders:
            an = rng.rand(N) < prevalence
            r = rec[honest_rule].values * np.where(an, 1 - u, 1.0) * (1 + rng.normal(0, sigma, N))
            for name, flag in [("A Incremental lower bound (rule-free)", r < rec.LB.values),
                               ("B Shapley-reference score", np.log(r / rec["Law-Shapley"].values) < qB)]:
                out.append(dict(Seed=seed, Honest_rule=honest_rule, Under=u, Audit=name,
                                Recall=(flag & an).sum() / max(an.sum(), 1), False_flag=(flag & ~an).sum() / max((~an).sum(), 1),
                                Precision=(flag & an).sum() / max(flag.sum(), 1)))
    return pd.DataFrame(out)


def bias_table(rec):
    """Signed deviation of the tkm rule from the fair (Shapley) share, by cargo and distance quintile."""
    r = rec.copy(); r["dev_pct"] = 100 * (r["tkm-proportional"] - r["Law-Shapley"]) / r["Law-Shapley"]
    out = []
    for col, nm in [("cargo", "cargo (t)"), ("dist", "distance (km)")]:
        q = pd.qcut(r[col], 5, duplicates="drop")
        g = r.groupby(q)["dev_pct"].agg(["mean", "count"]).reset_index()
        g["Variable"] = nm; g["Bin"] = g[col].astype(str); out.append(g[["Variable", "Bin", "mean", "count"]])
    return pd.concat(out, ignore_index=True).rename(columns={"mean": "tkm_vs_Shapley_pct"})
# ==== CORE END ====

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from src.data_processing import load_raw_dataset, clean_and_augment_data, get_feature_lists

SEEDS = [0, 1, 2]
CONFIGS = [(6, 0.10), (6, 0.25), (6, 0.50), (24, 0.10), (24, 0.25), (24, 0.50)]
MAIN = (6, 0.25)


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True); os.makedirs("models", exist_ok=True)
    df, _, _ = clean_and_augment_data(load_raw_dataset())
    print(f"Dataset: {len(df):,} shipments")
    theta = fit_law(df); print("Law theta (a, b, c, k) =", np.round(theta, 4))

    # ---- evaluation of the regression law (R2, Adj R2, RMSE, MAE) --------------------------------------------------------
    fl = get_feature_lists(); feats = fl["numerical"] + fl["categorical"]
    law_r2, keep = law_quality(df, feats); law_r2.to_csv("results/novelty_alloc_law_r2.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== R2 / MAE of the emission law behind the allocations (unseen shipments) ===")
    print(law_r2.round(4).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    idx = np.random.RandomState(0).choice(len(keep[0]), 4000, replace=False)
    ax[0].scatter(keep[0][idx], keep[1][idx], s=5, alpha=.35, color="tab:red"); lim = [0, keep[0].max() * 1.03]; ax[0].plot(lim, lim, "k--", lw=1)
    r2_main = law_r2[(law_r2.Scenario == "Random 80/20 split") & law_r2.Model.str.startswith("Emission")].R2.values[0]
    ax[0].set(xlabel="actual CO2 (kg)", ylabel="predicted CO2 (kg)", title=f"Law vs actual on unseen 20%  (R2 = {r2_main:.4f})"); ax[0].grid(alpha=.3)
    xx = np.arange(4)
    for j, (mdl, c_) in enumerate([("Emission law (4 parameters)", "tab:red"), ("Ridge (25 features, reference)", "tab:gray")]):
        vv = law_r2[law_r2.Model == mdl].R2.values; ax[1].bar(xx + (j - .5) * .38, vv, .38, color=c_, label=mdl)
        for xi, vi in zip(xx + (j - .5) * .38, vv): ax[1].text(xi, vi + .002, f"{vi:.3f}", ha="center", fontsize=8)
    ax[1].set_xticks(xx, ["Random\nsplit", "Cargo\nextrap.", "Distance\nextrap.", "Speed\nextrap."]); ax[1].set_ylim(.95, 1.005)
    ax[1].set(ylabel="R2", title="R2 on unseen and out-of-range shipments"); ax[1].legend(fontsize=8, loc="lower left"); ax[1].grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig("figures/novelty_alloc_r2.png", dpi=200); plt.close(fig)

    rows, recs, audits = [], [], []
    for seed in SEEDS:
        sub = df.sample(frac=0.8, random_state=seed); th = fit_law(sub)
        for (win, tau) in CONFIGS:
            keep = (win, tau) == MAIN
            res, rec = run_config(sub, th, win, tau, keep_records=keep)
            res["Seed"], res["Window_h"], res["Tau"] = seed, win, tau; rows.append(res)
            if keep:
                rec["Seed"] = seed; recs.append(rec); audits.append(audit_sim(rec, seed))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)")
    big = pd.concat(rows, ignore_index=True); big.to_csv("results/novelty_alloc_big.csv", index=False)
    num = ["Pay_more_than_alone_pct", "Unstable_trucks_pct", "Mean_excess_pct", "Shipments", "Trucks"]
    summ = big.groupby(["Window_h", "Tau", "Rule"], sort=False)[num].agg(["mean", "std"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index(); summ.to_csv("results/novelty_alloc_summary.csv", index=False)
    rec = pd.concat(recs, ignore_index=True); bias = bias_table(rec); bias.to_csv("results/novelty_alloc_bias.csv", index=False)
    aud = pd.concat(audits, ignore_index=True)
    aud_s = aud.groupby(["Honest_rule", "Under", "Audit"])[["Recall", "False_flag", "Precision"]].mean().reset_index()
    aud_s.to_csv("results/novelty_alloc_audit.csv", index=False)
    joblib.dump({"theta": theta.tolist(), "theta_names": ["a_per_km", "b_per_ton_km", "c_per_climb_work", "k_traffic"],
                 "formula": "E(S) = (a*D + (b*D + c*H) * W/1000) * (1 + k*T)"}, "models/novelty_alloc.joblib")

    pd.set_option("display.width", 220)
    main_s = summ[(summ.Window_h == MAIN[0]) & (summ.Tau == MAIN[1])].set_index("Rule").loc[RULES]
    print(f"\n=== Fairness tests, window {MAIN[0]} h, tolerance {MAIN[1]:.0%} (mean +- std over 3 seeds) ===")
    show = pd.DataFrame({
        "Pay more than alone (%)": main_s.Pay_more_than_alone_pct_mean.round(2).astype(str) + " +- " + main_s.Pay_more_than_alone_pct_std.round(2).astype(str),
        "Unstable trucks (%)": main_s.Unstable_trucks_pct_mean.round(2).astype(str) + " +- " + main_s.Unstable_trucks_pct_std.round(2).astype(str),
        "Mean excess when violated (%)": main_s.Mean_excess_pct_mean.round(2)})
    print(show.to_string())
    print(f"(shared trucks per seed ~ {main_s.Trucks_mean.iloc[0]:,.0f}, shipments ~ {main_s.Shipments_mean.iloc[0]:,.0f})")
    print("\n=== Pay-more-than-alone (%) across window / tolerance settings (mean of 3 seeds) ===")
    print(summ.pivot_table(index=["Window_h", "Tau"], columns="Rule", values="Pay_more_than_alone_pct_mean")[RULES].round(2).to_string())
    print("\n=== tkm rule vs fair (Shapley) share: signed deviation % by quintile ===")
    print(bias.round(2).to_string(index=False))
    print("\n=== Audit (10% cheating shippers, 3% reporting noise): recall at 30% under-reporting, and honest false-flag rate ===")
    t = aud_s[np.isclose(aud_s.Under, 0.30)].copy(); t["Recall"] = t.Recall.round(3); t["False_flag"] = t.False_flag.round(4)
    print(t[["Honest_rule", "Audit", "Recall", "False_flag", "Precision"]].round(3).to_string(index=False))

    # ----------------------------- chart -------------------------------------------------------------
    col = {"tkm-proportional": "tab:gray", "mass-proportional": "tab:blue", "equal split": "tab:orange", "Law-Shapley": "tab:red"}
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); x = np.arange(len(RULES))
    ax[0, 0].bar(x - .2, main_s.Pay_more_than_alone_pct_mean, .4, yerr=main_s.Pay_more_than_alone_pct_std, color="tab:purple", capsize=3, label="shipments paying more than driving alone")
    ax[0, 0].bar(x + .2, main_s.Unstable_trucks_pct_mean, .4, yerr=main_s.Unstable_trucks_pct_std, color="tab:green", capsize=3, label="trucks where a group would rather leave")
    ax[0, 0].set_xticks(x, [r.replace("-", "-\n") if "-" in r else r.replace(" ", "\n") for r in RULES], fontsize=8)
    ax[0, 0].set(ylabel="% (lower is fairer)", title=f"Fairness tests ({MAIN[0]} h window, tolerance {MAIN[1]:.0%})"); ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=.3, axis="y")
    for var, ls, mk in [("cargo (t)", "-", "o"), ("distance (km)", "--", "s")]:
        b = bias[bias.Variable == var]
        ax[0, 1].plot(range(len(b)), b.tkm_vs_Shapley_pct, ls, marker=mk, color="tab:gray" if var.startswith("cargo") else "tab:blue", label=var)
    ax[0, 1].axhline(0, color="k", lw=.8); ax[0, 1].set_xticks(range(5), ["Q1\n(smallest)", "Q2", "Q3", "Q4", "Q5\n(largest)"])
    ax[0, 1].set(xlabel="quintile of the shipment", ylabel="tkm share vs fair share (%)", title="Who does the tkm rule over/under-charge?"); ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=.3)
    for audit, c in [("A Incremental lower bound (rule-free)", "tab:red"), ("B Shapley-reference score", "tab:blue")]:
        for hr, ls in [("Law-Shapley", "-"), ("tkm-proportional", "--")]:
            a = aud_s[(aud_s.Audit == audit) & (aud_s.Honest_rule == hr)]
            ax[1, 0].plot(a.Under * 100, a.Recall * 100, ls, marker="o", color=c, label=f"{audit[:1]} | honest uses {hr}")
    ax[1, 0].set(xlabel="under-reporting of the shipper's share (%)", ylabel="recall (%)", title="Audit: share of cheating shippers caught"); ax[1, 0].legend(fontsize=7); ax[1, 0].grid(alpha=.3)
    a30 = aud_s[np.isclose(aud_s.Under, 0.30)]
    lab, val, cc = [], [], []
    for audit, c in [("A Incremental lower bound (rule-free)", "tab:red"), ("B Shapley-reference score", "tab:blue")]:
        for hr in ["Law-Shapley", "tkm-proportional"]:
            lab.append(f"{audit[:1]}\n{hr.split('-')[0]}"); val.append(100 * a30[(a30.Audit == audit) & (a30.Honest_rule == hr)].False_flag.values[0]); cc.append(c)
    ax[1, 1].bar(range(4), val, color=cc); ax[1, 1].set_xticks(range(4), lab, fontsize=8)
    ax[1, 1].set(ylabel="honest shippers wrongly flagged (%)", title="False-flag rate (honest shippers by the stated rule)"); ax[1, 1].grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig("figures/novelty_alloc.png", dpi=200); plt.close(fig)
    m0 = law_r2[(law_r2.Scenario == "Random 80/20 split") & law_r2.Model.str.startswith("Emission")].iloc[0]
    lw = main_s.loc["Law-Shapley"]; tk = main_s.loc["tkm-proportional"]
    print("\n" + "=" * 80 + "\nHEADLINE")
    print(f"  Law (4 parameters) on unseen shipments : R2 = {m0.R2:.4f}, Adj R2 = {m0.Adj_R2:.4f}, RMSE = {m0.RMSE:.2f} kg, MAE = {m0.MAE:.2f} kg")
    print(f"  Shipments paying more than driving alone: tkm {tk.Pay_more_than_alone_pct_mean:.2f}%  vs  Law-Shapley {lw.Pay_more_than_alone_pct_mean:.2f}%")
    print(f"  Trucks where a group would rather leave : tkm {tk.Unstable_trucks_pct_mean:.2f}%  vs  Law-Shapley {lw.Unstable_trucks_pct_mean:.2f}%   (model-based, not measured)")
    print("=" * 80)
    print(f"\nSaved results/novelty_alloc_*.csv, figures/novelty_alloc.png, figures/novelty_alloc_r2.png, results/novelty_alloc_law_r2.csv, models/novelty_alloc.joblib ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()