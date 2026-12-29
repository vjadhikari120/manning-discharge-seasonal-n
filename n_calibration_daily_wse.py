"""
Step 2 of the virtual station:  (A) what n and slope to use,  (B) daily WSE between SWOT overpasses,
(C) daily discharge with a dynamic (Jones) slope correction.   Pure numpy / pandas / matplotlib.

INPUTS
  PROFILE_CSV : master_profile.csv   (chainage, elevation)            -> area A and hydraulic radius R at any WSE
  WSS_CSV     : wss_by_date.csv from pixc_main_channel_slope.py  (needs date_utc, wss_m_per_m, wse_at_transect_m,
                reliable, wss_weight)
  DAILY_CSV   : one row per day with columns
                  date, Q_gauge                          (required, m3/s)
                  width_m                                (optional: daily PlanetScope / Sentinel-1 width)
                  q_pred_m3s                             (optional: reanalysis / upstream discharge, e.g. GloFAS)
                  stage_gauge_m                          (optional: gauge stage on the PROFILE datum,
                                                          used ONLY to validate the reconstruction)

WHAT IT DOES
  A. n character. For every SWOT date with a gauge Q it back-solves n = A R^(2/3) sqrt(S) / Q, using
       (i) the date's own reliable slope, and (ii) one stable reference slope (weighted median of reliable WSS).
     It then compares three models by LEAVE-ONE-OUT cross-validation on the discharge it predicts:
       fixed n (median) | n = a R^b | n = a R^b with the reference slope.
     Output: median/IQR of n, the fitted n(R), and honest LOO scores.
  B. Daily WSE. WSE = f(predictor) is fitted on the SWOT dates only (predictor = width_m and/or q_pred_m3s with
     a lag of 0..LAG_MAX days; polynomial in log predictor, degree 1 or 2). Chosen by leave-one-overpass-out RMSE
     and compared with the naive "straight line between overpasses" baseline.
  C. Daily Q = Qn * sqrt(1 + (dh/dt) / (c * S0)),  c = 5/3 * V   (Jones formula; hysteresis from rise/fall rate).
     Scored against Q_gauge with and without the correction.

OUTPUT (OUT_DIR): n_summary.csv, n_loo_table.csv, daily_wse.csv, daily_q.csv, metrics.csv, swot_wse_wss_profile_datum.csv,
  datum_offset_scan.csv (if estimated), PNG figures. ALL elevations are on the PROFILE datum (SWOT minus DATUM_OFFSET_M).
  WSS (a slope) does not depend on the datum, so it is unchanged.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG = dict(
    PROFILE_CSV=os.path.join(DATA_DIR, "Final_discharge_calculation", "master_profile.csv"),
    WSS_CSV=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "wss_out", "wss_by_date.csv"),
    DAILY_CSV=os.path.join(DATA_DIR, "Gauge_data", "gauge_discharge_from_2023.csv"),
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_PIXC", "wss_out", "step2"),
    # ---- VERTICAL DATUM: SWOT WSE (EGM2008 orthometric, ~180 m) -> the profile datum (~120-135 m)
    #      profile_wse = swot_wse - DATUM_OFFSET_M
    #   * set a number if you know it (BEST). If the master_profile heights are ELLIPSOIDAL (e.g. drone/GNSS),
    #     the offset is the EGM2008 geoid height at the site (mean of the PIXC `geoid` field in the AOI).
    #   * None = estimate it from the gauge discharge (fallback, see estimate_datum_offset).
    DATUM_OFFSET_M=None,
    OFFSET_SEARCH_STEP_M=0.05,
    N_PLAUSIBLE=(0.028, 0.060),  # the estimated offset must give a median n inside this range
    # column names in DAILY_CSV (None = auto-detect)
    DATE_COL=None,
    Q_COL=None,
    MATCH_DAYS=1,  # a SWOT date is matched to the gauge within +-this many days
    S_REF_FALLBACK=0.0009,  # used if there are no reliable SWOT slopes
    PRED_COLS=[
        "width_m",
        "q_pred_m3s",
    ],  # predictors tried for the daily WSE (those present in DAILY_CSV)
    LAG_MAX=3,  # q_pred is tried with a lag of 0..LAG_MAX days
    JONES_FACTOR_MIN=0.5,  # bounds of sqrt(1 + dh/dt/(c S0)) so one bad day cannot explode
    JONES_FACTOR_MAX=1.8,
)


# ------------------------------------------------------------------ geometry
def compute_apr(x, z, wse):
    area = per = top = 0.0
    for i in range(len(x) - 1):
        x1, z1, x2, z2 = x[i], z[i], x[i + 1], z[i + 1]
        d1, d2 = wse - z1, wse - z2
        if d1 <= 0 and d2 <= 0:
            continue
        if d1 > 0 and d2 > 0:
            dx = x2 - x1
            area += (d1 + d2) / 2 * dx
            per += np.hypot(dx, z2 - z1)
            top += dx
        else:
            t = d1 / (d1 - d2)
            xc = x1 + t * (x2 - x1)
            if d1 > 0:
                dx = xc - x1
                area += d1 / 2 * dx
                per += np.hypot(dx, wse - z1)
            else:
                dx = x2 - xc
                area += d2 / 2 * dx
                per += np.hypot(dx, z2 - wse)
            top += dx
    return area, (area / per if per > 0 else np.nan), top


def apr_series(prof, wse):
    out = np.array([compute_apr(prof["chainage"].values, prof["elevation"].values, w) for w in wse])
    return out[:, 0], out[:, 1], out[:, 2]


# ------------------------------------------------------------------ metrics
def metrics(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    m = np.isfinite(obs) & np.isfinite(sim)
    if m.sum() < 3:
        return dict(n=int(m.sum()), RMSE=np.nan, MAE=np.nan, NSE=np.nan, R2=np.nan, PBIAS=np.nan)
    o, s = obs[m], sim[m]
    return dict(
        n=int(m.sum()),
        RMSE=float(np.sqrt(np.mean((o - s) ** 2))),
        MAE=float(np.mean(np.abs(o - s))),
        NSE=float(1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2)),
        R2=float(np.corrcoef(o, s)[0, 1] ** 2),
        PBIAS=float(100 * np.sum(s - o) / np.sum(o)),
    )


def wmedian(v, w):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(v[np.searchsorted(c, 0.5)])


def theil_sen(x, y):
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx != 0
    b = np.median((y[j] - y[i])[ok] / dx[ok])
    return float(np.median(y - b * x)), float(b)


# ------------------------------------------------------------------ datum
def pooled_s_ref(sw, cfg):
    rel = sw[sw["reliable"] & (sw["wss"] > 0)]
    if len(rel) >= 3:
        return wmedian(rel["wss"].values, np.nan_to_num(rel["wss_weight"].values, nan=1.0) + 1e-9)
    pool = sw["wss"].dropna()
    return float(np.median(pool)) if len(pool) >= 5 else cfg["S_REF_FALLBACK"]


def estimate_datum_offset(sw, prof, cfg, out):
    """Find offset d (profile_wse = swot_wse - d) that makes the gauge discharge consistent with Manning.
    For the right d, n_ref = A R^(2/3) sqrt(S_ref) / Q should be nearly the same on every date; a wrong d makes
    A and R wrong by a stage-dependent amount and the spread of log(n) grows. We minimise that spread, only
    among offsets whose median n is physically plausible. This is a FALLBACK: n and the offset are partly
    confounded, so use a surveyed/geoid value whenever you have one."""
    m = sw.dropna(subset=["Q"]).copy()
    m = m[m["Q"] > 0]
    if len(m) < 6:
        raise SystemExit(
            "Need >= 6 SWOT dates matched to the gauge to estimate the datum offset; set DATUM_OFFSET_M."
        )
    s_ref = pooled_s_ref(sw, cfg)
    z = prof["elevation"].values
    lo = m["wse"].max() - z.max()  # highest water must still be below the highest profile point
    hi = (
        m["wse"].min() - z.min() - 0.05
    )  # lowest water must still be above the lowest profile point
    cand = np.arange(lo, hi, cfg["OFFSET_SEARCH_STEP_M"])
    rows = []
    for d in cand:
        A, R, _ = apr_series(prof, (m["wse"] - d).values)
        if np.any(A <= 0) or np.any(R <= 0):
            continue
        n = A * R ** (2 / 3) * np.sqrt(s_ref) / m["Q"].values
        rows.append(
            dict(offset_m=d, n_median=float(np.median(n)), spread_log_n=float(np.std(np.log(n))))
        )
    scan = pd.DataFrame(rows)
    if scan.empty:
        raise SystemExit(
            "No offset keeps all SWOT water levels inside the profile. Check units/profile, or set DATUM_OFFSET_M."
        )
    scan.to_csv(os.path.join(out, "datum_offset_scan.csv"), index=False)
    ok = scan[
        (scan["n_median"] >= cfg["N_PLAUSIBLE"][0]) & (scan["n_median"] <= cfg["N_PLAUSIBLE"][1])
    ]
    if ok.empty:
        ok = scan
        print(
            "WARNING: no offset gives a median n in the plausible range; using the lowest-spread offset anyway."
        )
    best = ok.loc[ok["spread_log_n"].idxmin()]
    near = ok[ok["spread_log_n"] <= best["spread_log_n"] * 1.10]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(scan["offset_m"], scan["spread_log_n"], color="tab:blue")
    ax[0].axvline(best["offset_m"], color="tab:red", ls="--")
    ax[0].set_xlabel("datum offset SWOT - profile (m)")
    ax[0].set_ylabel("spread of log n across dates")
    ax[1].plot(scan["offset_m"], scan["n_median"], color="tab:green")
    ax[1].axhspan(*cfg["N_PLAUSIBLE"], color="tab:green", alpha=0.12)
    ax[1].axvline(best["offset_m"], color="tab:red", ls="--")
    ax[1].set_xlabel("datum offset (m)")
    ax[1].set_ylabel("median n")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_datum_offset.png"), dpi=130)
    plt.close(fig)
    print(
        f"Estimated datum offset = {best['offset_m']:.2f} m (median n {best['n_median']:.4f}); "
        f"offsets within 10% of the best spread: {near['offset_m'].min():.2f} to {near['offset_m'].max():.2f} m"
    )
    print(
        "  -> this is an ESTIMATE. If the profile is ellipsoidal, compare with the mean PIXC geoid at the site."
    )
    return float(best["offset_m"])


def read_daily(cfg):
    d = pd.read_csv(cfg["DAILY_CSV"])
    low = {c.lower().strip(): c for c in d.columns}
    dc = cfg["DATE_COL"] or next(
        (
            low[k]
            for k in low
            if k in ("date", "datetime", "time", "day", "timestamp") or "date" in k
        ),
        d.columns[0],
    )
    qc = cfg["Q_COL"] or next(
        (
            low[k]
            for k in low
            if k in ("q_gauge", "q", "discharge", "q_m3s") or "discharge" in k or k.startswith("q")
        ),
        None,
    )
    if qc is None:
        raise SystemExit(
            f"Could not find the discharge column in {list(d.columns)}; set Q_COL in CONFIG."
        )
    print(f"Gauge file: date column '{dc}', discharge column '{qc}'")
    d = d.rename(columns={dc: "date", qc: "Q_gauge"})
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    return d.dropna(subset=["date"])


# ------------------------------------------------------------------ A. n character
def part_a(sw, cfg, out):
    sw = sw.copy()
    rel = sw[sw["reliable"] & (sw["wss"] > 0)]
    if len(rel) >= 3:
        s_ref = wmedian(rel["wss"].values, np.nan_to_num(rel["wss_weight"].values, nan=1.0) + 1e-9)
        src = f"weighted median of {len(rel)} reliable SWOT slopes"
    else:
        # no strictly reliable dates: pool ALL dates that have a slope (signed, no flipping, duplicates dropped)
        pool = sw[
            sw["wss"].notna()
            & ~sw.get("duplicate_pass", pd.Series(False, index=sw.index)).fillna(False).astype(bool)
        ]
        if len(pool) >= 5:
            s_ref = float(np.median(pool["wss"].values))
            src = f"median of ALL {len(pool)} SWOT slopes pooled (none/too few passed the reliability test)"
        else:
            s_ref, src = cfg["S_REF_FALLBACK"], "fallback constant (too few SWOT slopes)"
    print(f"Reference slope S_ref = {s_ref:.6f} m/m ({src})")
    cal = sw.dropna(subset=["Q", "A", "R"]).reset_index(drop=True)
    cal = cal[(cal["Q"] > 0) & (cal["R"] > 0)].reset_index(drop=True)
    cal["qunit_ref"] = cal["A"] * cal["R"] ** (2 / 3) * np.sqrt(s_ref)
    cal["n_ref"] = cal["qunit_ref"] / cal["Q"]
    cal["n_own"] = np.where(
        cal["reliable"] & (cal["wss"] > 0),
        cal["A"] * cal["R"] ** (2 / 3) * np.sqrt(cal["wss"].clip(lower=0)) / cal["Q"],
        np.nan,
    )
    rows = []
    for tag, c in (
        ("n from reference slope (all dates)", "n_ref"),
        ("n from own reliable slope", "n_own"),
    ):
        v = cal[c].dropna()
        if len(v):
            rows.append(
                dict(
                    quantity=tag,
                    n=len(v),
                    median=v.median(),
                    q25=v.quantile(0.25),
                    q75=v.quantile(0.75),
                    min=v.min(),
                    max=v.max(),
                )
            )
    summ = pd.DataFrame(rows)

    # leave-one-out models, all predicting Q at the held-out SWOT date
    loo = []
    for i in range(len(cal)):
        tr = cal.drop(index=i)
        n_med = tr["n_ref"].median()
        la, lb = theil_sen(np.log(tr["R"].values), np.log(tr["n_ref"].values))
        r = cal.loc[i]
        n_pow = np.exp(la + lb * np.log(r["R"]))
        loo.append(
            dict(
                date=r["date"],
                Q_gauge=r["Q"],
                R=r["R"],
                n_ref=r["n_ref"],
                Q_fixed_n=r["qunit_ref"] / n_med,
                Q_n_of_R=r["qunit_ref"] / n_pow,
                Q_own_slope_fixed_n=(
                    r["A"] * r["R"] ** (2 / 3) * np.sqrt(max(r["wss"], 0)) / n_med
                    if r["reliable"] and r["wss"] > 0
                    else np.nan
                ),
            )
        )
    loo = pd.DataFrame(loo)
    la, lb = theil_sen(np.log(cal["R"].values), np.log(cal["n_ref"].values))
    n_med = float(cal["n_ref"].median())
    sc = pd.DataFrame(
        {
            k: metrics(loo["Q_gauge"], loo[k])
            for k in ("Q_fixed_n", "Q_n_of_R", "Q_own_slope_fixed_n")
        }
    ).T
    sc.index = ["fixed median n + S_ref", "n = a R^b + S_ref", "fixed median n + own daily slope"]
    summ.to_csv(os.path.join(out, "n_summary.csv"), index=False)
    loo.to_csv(os.path.join(out, "n_loo_table.csv"), index=False)
    sc.to_csv(os.path.join(out, "n_loo_scores.csv"))
    print(
        "\nn from the reference slope:  median %.4f  IQR %.4f-%.4f"
        % (n_med, cal["n_ref"].quantile(0.25), cal["n_ref"].quantile(0.75))
    )
    print(f"n(R) = {np.exp(la):.4f} * R^{lb:.3f}   (b<0 means rougher in shallow flow)")
    print("\nLeave-one-out discharge skill on SWOT dates:\n" + sc.round(3).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    sc_ = ax[0].scatter(cal["R"], cal["n_ref"], c=cal["Q"], cmap="viridis", s=36)
    rr = np.linspace(cal["R"].min(), cal["R"].max(), 50)
    ax[0].plot(rr, np.exp(la + lb * np.log(rr)), "r-", label=f"n = {np.exp(la):.3f} R^{lb:.2f}")
    ax[0].axhline(n_med, color="k", ls="--", label=f"median n = {n_med:.3f}")
    ax[0].set_xlabel("hydraulic radius R (m)")
    ax[0].set_ylabel("implied n (S = S_ref)")
    ax[0].legend()
    ax[0].set_title("Character of n")
    plt.colorbar(sc_, ax=ax[0], label="gauge Q (m3/s)")
    for k, lab, c in (("Q_fixed_n", "fixed n", "tab:blue"), ("Q_n_of_R", "n(R)", "tab:red")):
        ax[1].scatter(loo["Q_gauge"], loo[k], s=28, label=lab, alpha=0.8, color=c)
    mx = float(loo[["Q_gauge", "Q_fixed_n", "Q_n_of_R"]].max().max())
    ax[1].plot([0, mx], [0, mx], "k--", lw=1)
    ax[1].set_xlabel("gauge Q")
    ax[1].set_ylabel("leave-one-out Q")
    ax[1].legend()
    ax[1].set_title("Hold-out validation")
    ax[2].scatter(
        cal["wss"], cal["n_ref"], c=np.where(cal["reliable"], "tab:green", "tab:gray"), s=30
    )
    ax[2].set_xlabel("date's own WSS (green = reliable)")
    ax[2].set_ylabel("implied n")
    ax[2].set_title("Slope noise leaks into n")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_n_character.png"), dpi=130)
    plt.close(fig)
    return s_ref, n_med, (la, lb)


# ------------------------------------------------------------------ B. daily WSE
def design_x(x, deg):
    lx = np.log(np.clip(x, 1e-6, None))
    return np.column_stack([lx**k for k in range(deg + 1)])


def fit_rating(x, y, deg):
    b, *_ = np.linalg.lstsq(design_x(x, deg), y, rcond=None)
    return b


def predict_rating(b, x, deg):
    return design_x(x, deg) @ b


def part_b(daily, sw, cfg, out):
    daily = daily.copy().reset_index(drop=True)
    tr_dates = sw["date"].dt.normalize()
    best = None
    cands = []
    for col in cfg["PRED_COLS"]:
        if col not in daily.columns or daily[col].notna().sum() < 10:
            continue
        lags = range(0, cfg["LAG_MAX"] + 1) if col.startswith("q") else [0]
        for lag in lags:
            x = daily[col].shift(lag)
            cands.append((col, lag, x))
    if not cands:
        print(
            "\nNo width_m / q_pred_m3s in DAILY_CSV -> using Q_gauge as predictor. This is CIRCULAR at a gauged "
            "site: report it as a demonstration, not as an ungauged result."
        )
        for lag in range(0, cfg["LAG_MAX"] + 1):
            cands.append(("Q_gauge", lag, daily["Q_gauge"].shift(lag)))
    lookup = daily.set_index("date")
    res = []
    for col, lag, x in cands:
        xs = pd.Series(x.values, index=daily["date"])
        d = pd.DataFrame(
            {"wse": sw.set_index(tr_dates)["wse"], "x": xs.reindex(tr_dates).values}
        ).dropna()
        if len(d) < 8:
            continue
        for deg in (1, 2):
            pred = []
            for i in range(len(d)):
                m = np.ones(len(d), bool)
                m[i] = False
                b = fit_rating(d["x"].values[m], d["wse"].values[m], deg)
                pred.append(predict_rating(b, d["x"].values[i : i + 1], deg)[0])
            sc = metrics(d["wse"].values, pred)
            res.append(
                dict(
                    predictor=col,
                    lag=lag,
                    deg=deg,
                    n_train=len(d),
                    loo_rmse_m=sc["RMSE"],
                    loo_mae_m=sc["MAE"],
                    loo_r2=sc["R2"],
                )
            )
    res = pd.DataFrame(res).sort_values("loo_rmse_m").reset_index(drop=True)

    # naive baseline: straight line between neighbouring overpasses, leave one out
    t = tr_dates.values.astype("datetime64[D]").astype(float)
    w = sw["wse"].values
    naive = [np.interp(t[i], np.delete(t, i), np.delete(w, i)) for i in range(len(t))]
    nb = metrics(w, naive)
    print(
        "\nDaily-WSE candidates (leave-one-overpass-out):\n"
        + res.head(8).round(3).to_string(index=False)
    )
    print(f"naive linear interpolation between overpasses: RMSE {nb['RMSE']:.3f} m")
    res.to_csv(os.path.join(out, "wse_model_selection.csv"), index=False)
    if res.empty:
        raise SystemExit("Not enough SWOT dates with predictors to fit a daily WSE model.")
    top = res.iloc[0]
    x = daily[top["predictor"]].shift(int(top["lag"]))
    tr = pd.DataFrame(
        {
            "wse": sw.set_index(tr_dates)["wse"],
            "x": pd.Series(x.values, index=daily["date"]).reindex(tr_dates).values,
        }
    ).dropna()
    b = fit_rating(tr["x"].values, tr["wse"].values, int(top["deg"]))
    daily["wse_est"] = predict_rating(b, x.fillna(x.median()).values, int(top["deg"]))
    daily.loc[x.isna(), "wse_est"] = np.nan
    lo, hi = tr["x"].min(), tr["x"].max()
    daily["extrapolated"] = (x < lo) | (x > hi)
    daily["swot_date"] = daily["date"].isin(tr_dates)
    daily["model"] = f"{top['predictor']} lag{int(top['lag'])} deg{int(top['deg'])}"
    cols = ["date", "wse_est", "extrapolated", "swot_date", "model"] + [
        c for c in ("stage_gauge_m",) if c in daily
    ]
    daily[cols].to_csv(os.path.join(out, "daily_wse.csv"), index=False, float_format="%.4f")
    if "stage_gauge_m" in daily.columns:
        ns = daily[~daily["swot_date"]]
        print(
            "\nAgainst gauge stage on NON-SWOT days: ",
            {k: round(v, 3) for k, v in metrics(ns["stage_gauge_m"], ns["wse_est"]).items()},
        )
    fig, ax = plt.subplots(figsize=(14, 4.8))
    if "stage_gauge_m" in daily:
        ax.plot(
            daily["date"],
            daily["stage_gauge_m"],
            color="0.6",
            lw=1,
            label="gauge stage (validation only)",
        )
    ax.plot(
        daily["date"],
        daily["wse_est"],
        color="tab:blue",
        lw=1.4,
        label=f"reconstructed ({daily['model'].iloc[0]})",
    )
    ax.scatter(sw["date"], sw["wse"], color="tab:red", s=26, zorder=3, label="SWOT WSE")
    ax.set_ylabel("WSE (m)")
    ax.legend()
    ax.set_title("Daily WSE between SWOT overpasses")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_daily_wse.png"), dpi=130)
    plt.close(fig)
    return daily


# ------------------------------------------------------------------ C. daily Q with Jones correction
def part_c(daily, prof, s_ref, n_med, npow, cfg, out):
    d = daily.dropna(subset=["wse_est"]).copy().reset_index(drop=True)
    A, R, B = apr_series(prof, d["wse_est"].values)
    d["A"], d["R"], d["B"] = A, R, B
    la, lb = npow
    n_r = np.exp(la + lb * np.log(d["R"].clip(lower=1e-3)))
    qn = lambda n: d["A"] * d["R"].clip(lower=1e-6) ** (2 / 3) * np.sqrt(s_ref) / n
    d["Q_fixed_n"] = qn(n_med)
    d["Q_n_of_R"] = qn(n_r)
    V = d["Q_n_of_R"] / d["A"].replace(0, np.nan)
    c = 5.0 / 3.0 * V
    dhdt = d["wse_est"].diff().rolling(3, center=True, min_periods=1).mean() / 86400.0
    fac = np.sqrt(
        (1 + dhdt / (c * s_ref)).clip(
            lower=cfg["JONES_FACTOR_MIN"] ** 2, upper=cfg["JONES_FACTOR_MAX"] ** 2
        )
    )
    d["jones_factor"] = fac
    d["S_eff"] = (s_ref + dhdt / c).clip(lower=1e-5)
    d["Q_n_of_R_jones"] = d["Q_n_of_R"] * fac
    d.to_csv(os.path.join(out, "daily_q.csv"), index=False, float_format="%.5g")
    rows = {}
    for k in ("Q_fixed_n", "Q_n_of_R", "Q_n_of_R_jones"):
        rows[k] = metrics(d["Q_gauge"], d[k])
        nsw = d[~d["swot_date"]]
        rows[k + " (non-SWOT days)"] = metrics(nsw["Q_gauge"], nsw[k])
    m = pd.DataFrame(rows).T
    m.to_csv(os.path.join(out, "metrics.csv"))
    print("\nDaily discharge vs gauge:\n" + m.round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].plot(d["date"], d["Q_gauge"], color="k", lw=1.2, label="gauge")
    ax[0].plot(d["date"], d["Q_n_of_R"], color="tab:blue", lw=1, label="n(R)")
    ax[0].plot(d["date"], d["Q_n_of_R_jones"], color="tab:red", lw=1, label="n(R) + Jones")
    ax[0].set_ylabel("Q (m3/s)")
    ax[0].legend()
    ax[1].scatter(d["Q_gauge"], d["Q_n_of_R_jones"], s=8, c=d["jones_factor"], cmap="coolwarm")
    mx = float(d[["Q_gauge", "Q_n_of_R_jones"]].max().max())
    ax[1].plot([0, mx], [0, mx], "k--", lw=1)
    ax[1].set_xlabel("gauge Q")
    ax[1].set_ylabel("calculated Q")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_daily_q.png"), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    prof = pd.read_csv(cfg["PROFILE_CSV"]).sort_values("chainage").reset_index(drop=True)
    daily = read_daily(cfg)
    daily = daily.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    w = pd.read_csv(cfg["WSS_CSV"])
    w["date"] = pd.to_datetime(w["date_utc"]).dt.normalize()
    w = w.dropna(subset=["wse_at_transect_m"])
    w = w[~w.get("duplicate_pass", False).astype(bool)] if "duplicate_pass" in w else w
    sw = pd.DataFrame(
        {
            "date": w["date"],
            "wse": w["wse_at_transect_m"],
            "wss": w["wss_m_per_m"],
            "wss_weight": w.get("wss_weight", 1.0),
            "reliable": w["reliable"].astype(bool) if "reliable" in w else True,
        }
    )
    sw = sw.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    g = daily[["date", "Q_gauge"]].dropna().rename(columns={"Q_gauge": "Q"})
    sw = pd.merge_asof(
        sw, g, on="date", direction="nearest", tolerance=pd.Timedelta(days=cfg["MATCH_DAYS"])
    )
    sw["wse_swot_raw"] = sw["wse"]
    print(
        f"SWOT WSE {sw['wse'].min():.1f}-{sw['wse'].max():.1f} m; profile elevation {prof['elevation'].min():.1f}-{prof['elevation'].max():.1f} m"
    )
    if "geoid_mean_m" in w.columns and w["geoid_mean_m"].notna().any():
        print(
            f"Mean PIXC geoid (EGM2008) at the site = {w['geoid_mean_m'].mean():.2f} m. If the profile heights are "
            f"ELLIPSOIDAL, set DATUM_OFFSET_M to this value."
        )
    if cfg["DATUM_OFFSET_M"] is None:
        off = estimate_datum_offset(sw, prof, cfg, out)
    else:
        off = float(cfg["DATUM_OFFSET_M"])
        print(f"Datum offset (given) = {off:.2f} m")
    sw["wse"] = sw["wse_swot_raw"] - off  # EVERYTHING below is on the profile datum
    A, R, B = apr_series(prof, sw["wse"].values)
    sw["A"], sw["R"], sw["B"] = A, R, B
    if (sw["A"] <= 0).any():
        print(
            f"WARNING: {(sw['A'] <= 0).sum()} SWOT dates fall outside the profile after the datum shift (A=0): check the offset."
        )
    pd.DataFrame(
        {
            "date": sw["date"],
            "wse_swot_raw_m": sw["wse_swot_raw"],
            "datum_offset_m": off,
            "wse_profile_datum_m": sw["wse"],
            "wss_m_per_m": sw["wss"],
            "reliable": sw["reliable"],
            "A_m2": sw["A"],
            "R_m": sw["R"],
            "B_m": sw["B"],
            "Q_gauge": sw["Q"],
        }
    ).to_csv(os.path.join(out, "swot_wse_wss_profile_datum.csv"), index=False, float_format="%.5f")
    print(
        f"{len(sw)} SWOT dates, {sw['Q'].notna().sum()} matched to the gauge, {int(sw['reliable'].sum())} with a reliable slope"
    )
    s_ref, n_med, npow = part_a(sw, cfg, out)
    daily = part_b(daily, sw, cfg, out)
    part_c(daily, prof, s_ref, n_med, npow, cfg, out)
    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    run()
