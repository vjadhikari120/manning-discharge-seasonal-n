"""
Gandaki River  -  Manning's n: seasonal ranges, stage dependence, discharge validation and width check  (v2)
==========================================================================================
Run with:   streamlit run manning_seasonal_n_app.py
Needs:      streamlit, pandas, numpy, scipy, plotly

What it does
------------
1. Reads the cross-section profile (master_profile.csv), a stage/WSE CSV, the gauge discharge CSV and
   any number of extra slope CSVs (wide or long format) and builds ONE table with a row per date and
   one column per slope type  (reach product, 2 km pixel slope, 1 km up -> gauge, bin-median reaches ...).
2. Computes A, P, R and top width at the SWOT WSE, then Manning's Q = (1/n) A R^(2/3) S^(1/2) for every
   slope type.
3. Calibrates n per GROUP (season, or gauge-flow class, or all dates) instead of one river-wide value,
   with bootstrap confidence intervals, leave-one-out cross-validation and a single-n baseline.
4. Gives interactive graphs and statistics for: discharge vs gauge, n by season, n/slope ratio,
   slope stability, n stability, n vs stage/Q.
5. Width tab: PlanetScope width  vs  width from SWOT WSE (through the cross-section)  vs  SWOT node width.

Key identity used throughout (no assumption needed):
    n_daily = A R^(2/3) S^(1/2) / Q_gauge          (the n that makes Manning match the gauge on that date)
    K       = n_daily / S^(1/2) = A R^(2/3) / Q_gauge   (slope-free: depends only on geometry and gauge Q)
"""

import inspect
import io
import itertools
import os
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from hydraulics import compute_apr
from plotly.subplots import make_subplots
from scipy import stats as sstats

# 0.  THEME  (validated categorical order; seasons use slots 1-3, flow classes use an ordinal blue ramp)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "x", "star", "hexagon"]
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot", "solid", "dash"]
SEASON_COLORS = {"Monsoon": CAT[0], "Post-monsoon": CAT[1], "Dry": CAT[2]}
FLOW_LABELS = {
    2: ["Low flow", "High flow"],
    3: ["Low flow", "Medium flow", "High flow"],
    4: ["Low flow", "Medium-low flow", "Medium-high flow", "High flow"],
}
FLOW_RAMPS = {
    2: ["#86b6ef", "#104281"],
    3: ["#86b6ef", "#2a78d6", "#104281"],
    4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
}
MODEL_COLORS = {"Single n (all dates)": CAT[0], "Group n (seasonal)": CAT[1]}

FRIENDLY = {
    "slope_final": "FINAL slope (measured 1 km up -> gauge; season-median fill)",
    "slope_final_m_per_m": "FINAL slope (measured 1 km up -> gauge; season-median fill)",
    "slope_reach_product": "SWOT reach-product slope (reference only)",
    "slope_c_1up_to_gauge": "C: 1 km up -> gauge, measured (strict)",
    "slope_b_1up_2down": "B: 1 km up + 2 km down, measured (strict)",
    "slope_a_1up_1down": "A: 1 km up + 1 km down, measured (strict)",
    "slope": "SWOT reach-product slope (reference only)",
    "new_slope_from_pixc": "Pixel slope (early run)",
    "wss_from2km_pixc_points": "Pixel slope, 1 km up + 1 km down (2 km)",
    "wss_2km_m_per_m": "Pixel slope, 1 km up + 1 km down (2 km)",
    "wss_long_m_per_m": "Pixel slope, 1 km up -> gauge (~3 km down)",
    "wss_theilsen_bins": "Theil-Sen on bins, long reach",
    "wss_upper_half": "Upstream half of long reach",
    "wss_lower_half": "Downstream half of long reach",
    "slope_near_transect_mkm": "Bin slope near transect (-0.5 to +0.6 km)",
    "slope_low_slope_stretch_mkm": "Bin slope low-slope stretch (0.6-1.5 km)",
    "slope_far_reach_mkm": "Bin slope far reach (1.5-2.9 km)",
}
WINDOW_LABELS = {
    "A_1up_1down": "A: 1 km up + 1 km down (2 km)",
    "B_1up_2down": "B: 1 km up + 2 km down",
    "C_1up_gauge": "C: 1 km up -> gauge (~3 km down)",
    "D_transect_to_gauge": "D: transect -> gauge",
    "E_below_2km_to_gauge": "E: below-2km -> gauge",
}
REACH_LABELS = {
    "whole": "Whole reach (-1 km -> gauge)",
    "upstream_of_transect": "Upstream of transect (-1 km -> 0)",
    "transect_to_gauge": "Transect -> gauge",
    "first_km_down": "First km downstream (0-1 km)",
    "far_to_gauge": "Far reach (1 km -> gauge)",
}

DEFAULT_ORDER = [
    "FINAL slope",
    "C: 1 km up -> gauge, measured",
    "B: 1 km up + 2 km down, measured",
    "A: 1 km up + 1 km down, measured",
    "SWOT reach-product",
    "Reach product slope",
    "Pixel slope, 1 km up + 1 km down (2 km)",
    "Pixel slope, 1 km up -> gauge (~3 km down)",
    "Theil-Sen on bins, long reach",
    "Bin slope near transect",
    "Bin slope far reach",
    "Transect -> gauge",
    "Whole reach",
    "Downstream half of long reach",
    "Upstream half of long reach",
]

_KEYS = itertools.count()


def _accepts(func, name):
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def nk(prefix="k"):
    return f"{prefix}_{next(_KEYS)}"


# 1.  SMALL HELPERS
def parse_dates(s):
    """Parse M/D/YYYY, YYYYMMDD, ISO strings and timestamps to a naive calendar date (UTC date)."""
    s = pd.Series(s).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.to_datetime(s, format="mixed", errors="coerce", utc=True)
    return out.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")


def dt64(x):
    return pd.to_datetime(x).astype("datetime64[ns]")


def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes", "y", "t"])


def short(label, n=38):
    label = str(label)
    return label if len(label) <= n else label[: n - 1] + "..."


TLAB = {}


def make_labels(types, n=34):
    """Unique, short names for slope types (used on axes and legends)."""
    base = {t: short(t, n) for t in types}
    cnt = {}
    for lab in base.values():
        cnt[lab] = cnt.get(lab, 0) + 1
    seen, out = {}, {}
    for t in types:
        lab = base[t]
        if cnt[lab] > 1:
            seen[lab] = seen.get(lab, 0) + 1
            lab = f"{lab[: n - 4]} #{seen[lab]}"
        out[t] = lab
    return out


def tl(t, n=34):
    return TLAB.get(t, short(t, n))


def guess_date_col(cols):
    low = {c: str(c).lower() for c in cols}
    for pat in ["date_utc", "date", "day", "time_utc", "time"]:
        for c in cols:
            if low[c] == pat:
                return c
    for pat in ["date", "day", "time"]:
        for c in cols:
            if pat in low[c]:
                return c
    return cols[0]


def guess_q_col(df):
    cols = list(df.columns)
    low = {c: str(c).lower() for c in cols}
    for pat in ["q_dis", "q_obs", "discharge", "q"]:
        for c in cols:
            if low[c] == pat:
                return c
    for c in cols:
        if ("q_dis" in low[c] or "discharge" in low[c]) and "source" not in low[c]:
            return c
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return num[0] if num else cols[-1]


def guess_wse_col(df, date_col):
    cols = [c for c in df.columns if c != date_col]
    for c in cols:
        if str(c).lower() in ("wse", "wse_m", "stage", "stage_m"):
            return c
    for c in cols:
        if re.search(r"wse|stage", str(c), re.I):
            return c
    return cols[0] if cols else date_col


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes):
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    keep = [c for c in df.columns if not str(c).lower().startswith("unnamed")]
    return df.loc[:, keep]


# plain-streamlit compatibility wrappers (older / newer Streamlit versions)
EXPORT = {"format": "png", "scale": 4, "width": 1600}
FIGS = {}


def st_fig(fig, name="figure"):
    if fig is None:
        st.info("Not enough data for this graph with the current selections.")
        return
    key = name
    i = 2
    while key in FIGS:
        key = f"{name}_{i}"
        i += 1
    FIGS[key] = fig
    cfg = {
        "displaylogo": False,
        "responsive": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {
            "format": EXPORT["format"],
            "scale": EXPORT["scale"],
            "filename": name,
            "width": int(EXPORT["width"]),
            "height": int(fig.layout.height or 520),
        },
    }
    if _accepts(st.plotly_chart, "width"):
        st.plotly_chart(fig, theme=None, config=cfg, key=nk("fig"), width="stretch")
    else:
        st.plotly_chart(fig, theme=None, config=cfg, key=nk("fig"), use_container_width=True)


def auto_format(df):
    fm = {}
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            m = np.nanmedian(np.abs(df[c].values)) if df[c].notna().any() else np.nan
            if not np.isfinite(m) or m == 0:
                fm[c] = "{:.3f}"
            elif m < 0.01:
                fm[c] = "{:.6f}"
            elif m < 1:
                fm[c] = "{:.4f}"
            elif m < 100:
                fm[c] = "{:.3f}"
            else:
                fm[c] = "{:.1f}"
    return fm


def st_df(df, height=None):
    if df is None or len(df) == 0:
        st.info("Nothing to show with the current selections.")
        return
    show = df.copy()
    for c in show.columns:
        if pd.api.types.is_datetime64_any_dtype(show[c]):
            show[c] = show[c].dt.strftime("%Y-%m-%d")
    try:
        obj = show.style.format(auto_format(show), na_rep="-")
    except Exception:
        obj = show
    kw = {"hide_index": True, "key": nk("df")}
    if height:
        kw["height"] = height
    if _accepts(st.dataframe, "width"):
        st.dataframe(obj, width="stretch", **kw)
    else:
        st.dataframe(obj, use_container_width=True, **kw)


def st_download(df, label, fname):
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name=fname,
        mime="text/csv",
        key=nk("dl"),
    )


# 2.  HYDRAULICS  (station-elevation profile sliced at WSE)


@st.cache_data(show_spinner=False)
def width_curve(x, z, step=0.01):
    grid = np.arange(np.nanmin(z) - 0.2, np.nanmax(z) + 3.0, step)
    B = np.array([compute_apr(x, z, w)["B"] for w in grid])
    return grid, np.maximum.accumulate(B)


def wse_for_width(grid, B, target):
    """Lowest WSE at which the profile top width reaches `target` (NaN if the profile never gets that wide)."""
    target = np.asarray(target, float)
    out = np.full(target.shape, np.nan)
    for i, t in enumerate(target):
        if not np.isfinite(t) or t < B[0] or t > B[-1]:
            continue
        j = int(np.searchsorted(B, t, side="left"))
        out[i] = grid[min(j, len(grid) - 1)]
    return out


# 3.  STATISTICS
def gof(obs, sim):
    """Goodness of fit. PBIAS uses the original app's sign: 100*sum(obs-sim)/sum(obs) (+ = under-estimate)."""
    keys = ["N", "MSE", "RMSE", "MAE", "NSE", "KGE", "R2", "PBIAS_pct", "MAPE_pct", "bias_ratio"]
    nan = {k: np.nan for k in keys}
    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)
    m = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[m], sim[m]
    out = dict(nan)
    out["N"] = int(m.sum())
    if len(o) < 2:
        return out
    err = s - o
    out["MSE"] = float(np.mean(err**2))
    out["RMSE"] = float(np.sqrt(out["MSE"]))
    out["MAE"] = float(np.mean(np.abs(err)))
    den = float(np.sum((o - o.mean()) ** 2))
    out["NSE"] = float(1 - np.sum(err**2) / den) if den > 0 else np.nan
    out["PBIAS_pct"] = float(100 * np.sum(o - s) / np.sum(o)) if np.sum(o) != 0 else np.nan
    pos = o > 0
    out["MAPE_pct"] = float(100 * np.mean(np.abs(err[pos]) / o[pos])) if pos.any() else np.nan
    out["bias_ratio"] = float(s.mean() / o.mean()) if o.mean() != 0 else np.nan
    if o.std() > 0 and s.std() > 0:
        r = float(np.corrcoef(o, s)[0, 1])
        out["R2"] = r**2
        alpha = s.std() / o.std()
        beta = s.mean() / o.mean()
        out["KGE"] = float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
    return out


def opt_n(k, q, objective, bounds):
    """Best n for Q_sim = k/n.   rmse: exact least squares;  log: geometric mean of daily n;  median: median daily n."""
    k = np.asarray(k, float)
    q = np.asarray(q, float)
    m = np.isfinite(k) & np.isfinite(q) & (k > 0) & (q > 0)
    k, q = k[m], q[m]
    if len(k) == 0:
        return np.nan
    if objective == "rmse":
        n = np.sum(k**2) / np.sum(k * q)
    elif objective == "log":
        n = np.exp(np.mean(np.log(k / q)))
    else:
        n = np.median(k / q)
    return float(np.clip(n, bounds[0], bounds[1]))


def boot_n(k, q, objective, bounds, nboot, level, rng):
    k = np.asarray(k, float)
    q = np.asarray(q, float)
    m = np.isfinite(k) & np.isfinite(q) & (k > 0) & (q > 0)
    k, q = k[m], q[m]
    N = len(k)
    if N < 3:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, N, size=(nboot, N))
    kk, qq = k[idx], q[idx]
    if objective == "rmse":
        n = (kk**2).sum(1) / (kk * qq).sum(1)
    elif objective == "log":
        n = np.exp(np.log(kk / qq).mean(1))
    else:
        n = np.median(kk / qq, axis=1)
    n = np.clip(n, bounds[0], bounds[1])
    lo, hi = np.percentile(n, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi), float(np.std(n, ddof=1))


def loo_n_values(k, q, objective, bounds):
    """Leave-one-out n for every row (n fitted without that row)."""
    k = np.asarray(k, float)
    q = np.asarray(q, float)
    N = len(k)
    out = np.full(N, np.nan)
    if N < 3:
        return out
    if objective == "rmse":
        s2, sq = np.sum(k**2), np.sum(k * q)
        den = sq - k * q
        with np.errstate(divide="ignore", invalid="ignore"):
            n = (s2 - k**2) / den
        n[den <= 0] = np.nan
    elif objective == "log":
        lg = np.log(k / q)
        n = np.exp((lg.sum() - lg) / (N - 1))
    else:
        r = k / q
        n = np.array([np.median(np.delete(r, i)) for i in range(N)])
    return np.clip(n, bounds[0], bounds[1])


def pair_stats(ref, other):
    """Agreement statistics other-vs-ref (used for widths). bias = other - ref."""
    ref = np.asarray(ref, float)
    other = np.asarray(other, float)
    m = np.isfinite(ref) & np.isfinite(other)
    x, y = ref[m], other[m]
    keys = [
        "N",
        "pearson_r",
        "spearman_rho",
        "R2",
        "RMSE_m",
        "MAE_m",
        "bias_m",
        "bias_pct",
        "sd_diff_m",
        "loa_lo_m",
        "loa_hi_m",
        "fit_slope",
        "fit_intercept_m",
        "mean_ref_m",
        "mean_other_m",
    ]
    out = {k: np.nan for k in keys}
    out["N"] = int(m.sum())
    if len(x) < 3:
        return out
    d = y - x
    out["bias_m"] = float(d.mean())
    out["RMSE_m"] = float(np.sqrt(np.mean(d**2)))
    out["MAE_m"] = float(np.mean(np.abs(d)))
    out["bias_pct"] = float(100 * d.mean() / x.mean()) if x.mean() != 0 else np.nan
    out["sd_diff_m"] = float(d.std(ddof=1))
    out["loa_lo_m"] = out["bias_m"] - 1.96 * out["sd_diff_m"]
    out["loa_hi_m"] = out["bias_m"] + 1.96 * out["sd_diff_m"]
    out["mean_ref_m"] = float(x.mean())
    out["mean_other_m"] = float(y.mean())
    if x.std() > 0 and y.std() > 0:
        r = float(np.corrcoef(x, y)[0, 1])
        out["pearson_r"] = r
        out["R2"] = r**2
        out["spearman_rho"] = float(sstats.spearmanr(x, y)[0])
        b, a = np.polyfit(x, y, 1)
        out["fit_slope"], out["fit_intercept_m"] = float(b), float(a)
    return out


# 4.  SLOPE-SOURCE READING  (wide files and long files)
EXCL = re.compile(
    r"(^|_)(ci|lo|hi|se|std)(_|$)|reliab|reason|weight|(^|_)n_(points|pix|bins|pts)|(^|_)npts|span|curv|flag|status"
    r"|nonuniform|resid|cross|geoid|wse|elev|width|corr|duplicate|negative|source|quad",
    re.I,
)


def slope_candidates(df):
    out = []
    for c in df.columns:
        if not re.search(r"slope|wss", str(c), re.I) or EXCL.search(str(c)):
            continue
        if (
            pd.api.types.is_numeric_dtype(df[c])
            or pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5
        ):
            out.append(c)
    return out


def guess_flag_col(c, cols, strict=False):
    stem = re.sub(r"_(m_per_m|mkm|per_m|per_km)$", "", c)
    order = [stem + "_reliable_strict", c + "_reliable_strict"] if strict else []
    order += [c + "_reliable", stem + "_reliable"]
    for cand in order:
        if cand in cols:
            return cand
    return None


def is_long_format(df):
    low = [str(c).lower() for c in df.columns]
    return ("reach" in low and "variant" in low) or ("window" in low)


def unit_divisor(col):
    return 1000.0 if re.search(r"mkm|m_per_km|per_km", str(col), re.I) else 1.0


def wide_entries(df, date_col, cols, use_flags, src, strict=False):
    d = df.copy()
    d["_date"] = parse_dates(d[date_col])
    d = d.dropna(subset=["_date"])
    out = []
    for c in cols:
        v = pd.to_numeric(d[c], errors="coerce")
        fc = guess_flag_col(c, list(d.columns), strict) if use_flags else None
        if fc is not None:
            v = v.where(to_bool(d[fc]))
        s = v.groupby(d["_date"]).median() / unit_divisor(c)
        out.append(
            dict(col=c, friendly=FRIENDLY.get(str(c).lower(), c), series=s, src=src, flag=fc)
        )
    return out


def long_entries(d, date_col, cat, val, flag, cats, use_flags, src):
    d = d.copy()
    d["_date"] = parse_dates(d[date_col])
    d = d.dropna(subset=["_date"])
    out = []
    for cval in cats:
        sub = d[d[cat].astype(str) == str(cval)]
        v = pd.to_numeric(sub[val], errors="coerce")
        if use_flags and flag:
            v = v.where(to_bool(sub[flag]))
        s = v.groupby(sub["_date"]).median() / unit_divisor(val)
        lab = WINDOW_LABELS.get(str(cval), REACH_LABELS.get(str(cval), str(cval)))
        out.append(dict(col=f"{cval}", friendly=f"{lab} [{val}]", series=s, src=src, flag=flag))
    return out


# 5.  TABLE BUILDING
def season_of(month, monsoon, post):
    if month in monsoon:
        return "Monsoon"
    if month in post:
        return "Post-monsoon"
    return "Dry"


def build_base(profile, wse_series, gauge, cfg):
    """One row per date: WSE, hydraulics, matched gauge Q, calibration flag, season / flow class / group."""
    x = profile["chainage"].values.astype(float)
    z = profile["elevation"].values.astype(float)
    base = wse_series.rename("wse").reset_index().rename(columns={"index": "date"})
    base.columns = ["date", "wse"]
    base["date"] = dt64(base["date"])
    base = base.dropna().sort_values("date").reset_index(drop=True)
    rows = [compute_apr(x, z, float(w), walls=cfg["walls"]) for w in base["wse"]]
    hyd = pd.DataFrame(rows)
    base = pd.concat([base, hyd], axis=1)
    base["AR23"] = base["A"] * base["R"] ** (2.0 / 3.0)

    g = gauge.copy()
    g["date"] = dt64(g["date"])
    g["gauge_date"] = g["date"]
    g = g.sort_values("date").reset_index(drop=True)
    tol = pd.Timedelta(days=int(cfg["gauge_tol_days"]))
    base = pd.merge_asof(
        base,
        g[["date", "gauge_date", "Q_gauge", "Q_source"]],
        on="date",
        direction="nearest",
        tolerance=tol,
    )
    base["gauge_lag_days"] = (base["date"] - base["gauge_date"]).dt.days
    base = base.dropna(subset=["Q_gauge"]).reset_index(drop=True)
    base = base[base["Q_gauge"] > 0].reset_index(drop=True)

    if cfg["cal_mode"] == "all":
        base["is_cal"] = True
    elif base["Q_source"].notna().any():
        base["is_cal"] = base["Q_source"].astype(str).str.lower().str.contains("measur")
    else:
        base["is_cal"] = base["date"] <= pd.Timestamp(cfg["cutoff"])
    base["edge_any"] = base["edge_left"] | base["edge_right"]
    base["wall_contact"] = base["wse"] > cfg["crest_z"]
    base["season"] = [season_of(m, cfg["monsoon"], cfg["post"]) for m in base["date"].dt.month]

    ncls = cfg["n_flow_classes"]
    labels = FLOW_LABELS[ncls]
    edges = (
        np.quantile(base["Q_gauge"], np.linspace(0, 1, ncls + 1)[1:-1])
        if len(base)
        else np.array([])
    )
    idx = np.searchsorted(edges, base["Q_gauge"].values, side="right")
    base["flow_class"] = [labels[i] for i in idx]

    if cfg["group_mode"] == "season":
        base["group"] = base["season"]
    elif cfg["group_mode"] == "flow":
        base["group"] = base["flow_class"]
    else:
        base["group"] = "All dates"
    return base, edges


def group_setup(mode, ncls, present):
    if mode == "season":
        order = [g for g in ["Monsoon", "Post-monsoon", "Dry"] if g in present]
        colors = {g: SEASON_COLORS[g] for g in order}
    elif mode == "flow":
        order = [g for g in FLOW_LABELS[ncls] if g in present]
        ramp = dict(zip(FLOW_LABELS[ncls], FLOW_RAMPS[ncls]))
        colors = {g: ramp[g] for g in order}
    else:
        order = ["All dates"]
        colors = {"All dates": CAT[0]}
    return order, colors


def build_long(base, wide, types, smin, smax, common_only):
    inv, pieces = [], []
    sub = wide.reindex(columns=types)
    sub = sub.reindex(dt64(base["date"]))
    if common_only and len(types) > 1:
        ok = sub.notna().all(axis=1).values
    else:
        ok = np.ones(len(base), bool)
    for t in types:
        s = sub[t].values.astype(float)
        n_raw = int(np.isfinite(s).sum())
        good = np.isfinite(s) & (s >= smin) & (s <= smax) & ok
        inv.append(
            dict(
                slope_type=t,
                dates_with_value=n_raw,
                removed_outside_range=int((np.isfinite(s) & ~((s >= smin) & (s <= smax))).sum()),
                removed_not_common=int((np.isfinite(s) & ((s >= smin) & (s <= smax)) & ~ok).sum()),
                dates_used=int(good.sum()),
            )
        )
        d = base.loc[good].copy()
        d["slope_type"] = t
        d["S"] = s[good]
        pieces.append(d)
    long = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    if long.empty:
        return long, pd.DataFrame(inv)
    long["S_mkm"] = long["S"] * 1000.0
    long["k"] = long["AR23"] * np.sqrt(long["S"])
    long["n_daily"] = long["k"] / long["Q_gauge"]
    long["K_ratio"] = long["AR23"] / long["Q_gauge"]
    long = long.dropna(subset=["k", "n_daily"]).reset_index(drop=True)
    return long, pd.DataFrame(inv)


def fit_all(long, group_order, cfg):
    """Calibrate single n and group n per slope type; add simulated Q, bands and leave-one-out predictions."""
    rng = np.random.default_rng(cfg["seed"])
    L = long.copy()
    for c in [
        "n_single",
        "Q_single",
        "n_group",
        "n_ci_lo",
        "n_ci_hi",
        "n_boot_sd",
        "n_p10",
        "n_p90",
        "Q_season",
        "Q_ci_lo",
        "Q_ci_hi",
        "Q_spread_lo",
        "Q_spread_hi",
        "Q_loo_single",
        "Q_loo_season",
    ]:
        L[c] = np.nan
    obj, bnd = cfg["objective"], cfg["bounds"]
    for t, dt in L.groupby("slope_type", sort=False):
        cal = dt[dt["is_cal"]]
        ns = opt_n(cal["k"].values, cal["Q_gauge"].values, obj, bnd)
        L.loc[dt.index, "n_single"] = ns
        L.loc[dt.index, "Q_single"] = dt["k"].values / ns if np.isfinite(ns) else np.nan
        if len(cal) >= 3:
            ln = loo_n_values(cal["k"].values, cal["Q_gauge"].values, obj, bnd)
            L.loc[cal.index, "Q_loo_single"] = cal["k"].values / ln
        for g in group_order:
            dg = dt[dt["group"] == g]
            if dg.empty:
                continue
            calg = dg[dg["is_cal"]]
            if len(calg) >= cfg["min_n"]:
                n_opt = opt_n(calg["k"].values, calg["Q_gauge"].values, obj, bnd)
                lo, hi, sd = boot_n(
                    calg["k"].values,
                    calg["Q_gauge"].values,
                    obj,
                    bnd,
                    cfg["nboot"],
                    cfg["level"],
                    rng,
                )
                L.loc[dg.index, "n_group"] = n_opt
                L.loc[dg.index, "n_ci_lo"] = lo
                L.loc[dg.index, "n_ci_hi"] = hi
                L.loc[dg.index, "n_boot_sd"] = sd
                L.loc[dg.index, "Q_season"] = dg["k"].values / n_opt
                if np.isfinite(lo) and np.isfinite(hi):
                    L.loc[dg.index, "Q_ci_lo"] = dg["k"].values / hi
                    L.loc[dg.index, "Q_ci_hi"] = dg["k"].values / lo
                ln = loo_n_values(calg["k"].values, calg["Q_gauge"].values, obj, bnd)
                L.loc[calg.index, "Q_loo_season"] = calg["k"].values / ln
            vg = dg[dg["in_view"]]["n_daily"].dropna()
            if len(vg) >= 3:
                p10, p90 = np.percentile(vg, [10, 90])
                L.loc[dg.index, "n_p10"] = p10
                L.loc[dg.index, "n_p90"] = p90
                L.loc[dg.index, "Q_spread_lo"] = dg["k"].values / p90
                L.loc[dg.index, "Q_spread_hi"] = dg["k"].values / p10
    return L


def summarize(L, group_order, cfg):
    fit_rows, pool_rows, stab_rows = [], [], []
    for t, dt in L.groupby("slope_type", sort=False):
        for g in group_order:
            dg = dt[dt["group"] == g]
            if dg.empty:
                continue
            v = dg[dg["in_view"]]
            nd = v["n_daily"].dropna()
            row = dict(
                slope_type=t,
                group=g,
                N_dates=len(dg),
                N_calibration=int(dg["is_cal"].sum()),
                N_in_view=len(v),
                n_opt=dg["n_group"].iloc[0],
                n_ci_lo=dg["n_ci_lo"].iloc[0],
                n_ci_hi=dg["n_ci_hi"].iloc[0],
                n_boot_sd=dg["n_boot_sd"].iloc[0],
                n_single=dg["n_single"].iloc[0],
            )
            if len(nd):
                q1, q3 = np.percentile(nd, [25, 75])
                row.update(
                    n_daily_median=nd.median(),
                    n_daily_mean=nd.mean(),
                    n_daily_sd=nd.std(ddof=1) if len(nd) > 1 else np.nan,
                    n_daily_cv_pct=100 * nd.std(ddof=1) / nd.mean() if len(nd) > 1 else np.nan,
                    n_daily_p10=np.percentile(nd, 10),
                    n_daily_p90=np.percentile(nd, 90),
                    n_daily_min=nd.min(),
                    n_daily_max=nd.max(),
                    n_daily_iqr_over_median=(q3 - q1) / nd.median(),
                )
            sv = v["S_mkm"].dropna()
            if len(sv):
                row.update(
                    slope_median_mkm=sv.median(),
                    slope_mean_mkm=sv.mean(),
                    slope_sd_mkm=sv.std(ddof=1) if len(sv) > 1 else np.nan,
                    slope_cv_pct=100 * sv.std(ddof=1) / sv.mean() if len(sv) > 1 else np.nan,
                    slope_min_mkm=sv.min(),
                    slope_max_mkm=sv.max(),
                )
            kv = v["K_ratio"].dropna()
            if len(kv):
                row.update(
                    K_median=kv.median(),
                    K_cv_pct=100 * kv.std(ddof=1) / kv.mean() if len(kv) > 1 else np.nan,
                )
            mm = gof(v["Q_gauge"].values, v["Q_season"].values)
            row.update({f"{k}": val for k, val in mm.items() if k != "N"})
            lo = dg[dg["Q_loo_season"].notna()]
            ml = gof(lo["Q_gauge"].values, lo["Q_loo_season"].values)
            row.update(
                LOO_N=ml["N"], LOO_RMSE=ml["RMSE"], LOO_NSE=ml["NSE"], LOO_MAPE_pct=ml["MAPE_pct"]
            )
            row["n_text"] = (
                f"{row['n_opt']:.4f} ({row['n_ci_lo']:.4f}-{row['n_ci_hi']:.4f})"
                if np.isfinite(row["n_opt"]) and np.isfinite(row["n_ci_lo"])
                else (f"{row['n_opt']:.4f}" if np.isfinite(row["n_opt"]) else "too few dates")
            )
            fit_rows.append(row)

            # stability decomposition  ln n = ln K + 0.5 ln S
            vv = v[(v["n_daily"] > 0) & (v["K_ratio"] > 0) & (v["S"] > 0)]
            if len(vv) >= 4:
                ln_n, ln_K, hs = np.log(vv["n_daily"]), np.log(vv["K_ratio"]), 0.5 * np.log(vv["S"])
                stab_rows.append(
                    dict(
                        slope_type=t,
                        group=g,
                        N=len(vv),
                        sd_ln_n_pct=100 * ln_n.std(ddof=1),
                        sd_lnK_pct=100 * ln_K.std(ddof=1),
                        sd_halfLnS_pct=100 * hs.std(ddof=1),
                        corr_lnK_halfLnS=float(np.corrcoef(ln_K, hs)[0, 1]),
                        corr_n_slope=float(sstats.spearmanr(vv["n_daily"], vv["S"])[0]),
                    )
                )
    for t, dt in L.groupby("slope_type", sort=False):
        v = dt[dt["in_view"] & dt["Q_season"].notna() & dt["Q_single"].notna()]
        cal = dt[dt["Q_loo_season"].notna() & dt["Q_loo_single"].notna()]
        for model, qcol, lcol in [
            ("Single n (all dates)", "Q_single", "Q_loo_single"),
            ("Group n (seasonal)", "Q_season", "Q_loo_season"),
        ]:
            m = gof(v["Q_gauge"].values, v[qcol].values)
            ml = gof(cal["Q_gauge"].values, cal[lcol].values)
            pool_rows.append(
                dict(
                    slope_type=t,
                    model=model,
                    N=m["N"],
                    n_value=(dt["n_single"].iloc[0] if model.startswith("Single") else np.nan),
                    **{
                        k: m[k]
                        for k in [
                            "MSE",
                            "RMSE",
                            "MAE",
                            "NSE",
                            "KGE",
                            "R2",
                            "PBIAS_pct",
                            "MAPE_pct",
                            "bias_ratio",
                        ]
                    },
                    LOO_N=ml["N"],
                    LOO_RMSE=ml["RMSE"],
                    LOO_NSE=ml["NSE"],
                    LOO_MAPE_pct=ml["MAPE_pct"],
                )
            )
    return pd.DataFrame(fit_rows), pd.DataFrame(pool_rows), pd.DataFrame(stab_rows)


# 6.  FIGURES
def style_fig(fig, title, xt=None, yt=None, h=470, legend=True):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK, size=13, family="Inter, Segoe UI, Helvetica, Arial, sans-serif"),
        title=dict(text=f"<b>{title}</b>", x=0.01, xanchor="left", y=0.97, font=dict(size=16)),
        height=h,
        margin=dict(l=70, r=25, t=70, b=130 if legend else 60),
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, font=dict(size=12)
        ),
        hoverlabel=dict(font_size=12, bgcolor="white", bordercolor=INK2),
        hovermode="closest",
    )
    ax = dict(gridcolor=GRID, linecolor=INK2, ticks="outside", zeroline=False)
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    if xt is not None:
        fig.update_xaxes(title_text=xt)
    if yt is not None:
        fig.update_yaxes(title_text=yt)
    return fig


def log_q_axis(fig, axis="x"):
    ticks = [100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000]
    upd = dict(type="log", tickmode="array", tickvals=ticks, ticktext=[str(t) for t in ticks])
    (fig.update_xaxes if axis == "x" else fig.update_yaxes)(**upd)


def type_style(types):
    return {
        t: dict(
            color=CAT[i % len(CAT)] if i < len(CAT) else INK2,
            symbol=SYMBOLS[i % len(SYMBOLS)],
            dash=DASHES[i % len(DASHES)],
        )
        for i, t in enumerate(types)
    }


def _hover_date(d):
    return d["date"].dt.strftime("%Y-%m-%d")


def fig_n_bars(fit, types, ts, groups):
    fig = go.Figure()
    any_data = False
    for t in types:
        d = fit[fit["slope_type"] == t].set_index("group").reindex(groups)
        if d["n_opt"].notna().sum() == 0:
            continue
        any_data = True
        up = (d["n_ci_hi"] - d["n_opt"]).fillna(0).clip(lower=0).values
        dn = (d["n_opt"] - d["n_ci_lo"]).fillna(0).clip(lower=0).values
        fig.add_trace(
            go.Bar(
                name=tl(t),
                x=groups,
                y=d["n_opt"].values,
                marker_color=ts[t]["color"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=up,
                    arrayminus=dn,
                    color=INK2,
                    thickness=1.5,
                    width=5,
                ),
                customdata=np.stack(
                    [d["n_ci_lo"].values, d["n_ci_hi"].values, d["N_calibration"].values], axis=1
                ),
                hovertemplate=f"<b>{t}</b><br>%{{x}}<br>n = %{{y:.4f}}<br>CI %{{customdata[0]:.4f}} - %{{customdata[1]:.4f}}"
                "<br>N calibration = %{customdata[2]}<extra></extra>",
            )
        )
    if not any_data:
        return None
    fig.update_layout(barmode="group")
    return style_fig(
        fig,
        "Calibrated Manning's n by group (bars) with bootstrap confidence interval",
        yt="Manning's n",
    )


def fig_n_box(L, types, ts, groups):
    fig = go.Figure()
    any_data = False
    for t in types:
        d = L[(L["slope_type"] == t) & L["n_daily"].notna()]
        if d.empty:
            continue
        any_data = True
        fig.add_trace(
            go.Box(
                x=d["group"],
                y=d["n_daily"],
                name=tl(t),
                marker_color=ts[t]["color"],
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker=dict(size=5, opacity=0.8, color=ts[t]["color"]),
                line=dict(width=1.4, color=ts[t]["color"]),
                text=_hover_date(d),
                hovertemplate=f"<b>{t}</b><br>%{{text}}<br>daily n = %{{y:.4f}}<extra></extra>",
            )
        )
    if not any_data:
        return None
    fig.update_layout(boxmode="group")
    fig.update_xaxes(categoryorder="array", categoryarray=groups)
    return style_fig(
        fig,
        "Daily n (the value that matches the gauge on each date) - spread inside each group",
        yt="Daily Manning's n",
    )


def fig_n_time(d, group_colors, groups, title):
    if d.empty:
        return None
    fig = go.Figure()
    s = d.sort_values("date")
    fig.add_trace(
        go.Scatter(
            x=s["date"],
            y=s["n_group"],
            mode="lines",
            name="Calibrated group n",
            line=dict(color=INK2, width=1.5, dash="dot", shape="hv"),
            hoverinfo="skip",
        )
    )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["n_daily"],
                mode="markers",
                name=g,
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                customdata=np.stack([sub["Q_gauge"], sub["S_mkm"]], axis=1),
                hovertemplate="%{x|%Y-%m-%d}<br>daily n = %{y:.4f}<br>Q gauge = %{customdata[0]:.0f} m3/s"
                "<br>slope = %{customdata[1]:.3f} m/km<extra>" + g + "</extra>",
            )
        )
    return style_fig(fig, title, yt="Manning's n")


XVARS = {
    "Gauge Q (m3/s)": ("Q_gauge", True),
    "WSE (m)": ("wse", False),
    "Flow area A (m2)": ("A", True),
    "Hydraulic radius R (m)": ("R", True),
    "Slope (m/km)": ("S_mkm", True),
}


def fig_n_vs_x(d, xlabel, group_colors, groups, title):
    col, logfit = XVARS[xlabel]
    d = d[np.isfinite(d[col]) & np.isfinite(d["n_daily"]) & (d["n_daily"] > 0)]
    if len(d) < 3:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[col],
                y=sub["n_daily"],
                mode="markers",
                name=g,
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>"
                + xlabel
                + " = %{x:.4g}<br>n = %{y:.4f}<extra>"
                + g
                + "</extra>",
            )
        )
    x, y = d[col].values.astype(float), d["n_daily"].values.astype(float)
    ok = (x > 0) if logfit else np.ones(len(x), bool)
    if ok.sum() >= 4:
        if logfit:
            r = sstats.linregress(np.log(x[ok]), np.log(y[ok]))
            xs = np.linspace(x[ok].min(), x[ok].max(), 80)
            ys = np.exp(r.intercept + r.slope * np.log(xs))
            lab = f"power fit: n = {np.exp(r.intercept):.4f} x^{r.slope:.3f}  (R2 = {r.rvalue**2:.2f}, p = {r.pvalue:.3g})"
        else:
            r = sstats.linregress(x[ok], y[ok])
            xs = np.linspace(x[ok].min(), x[ok].max(), 80)
            ys = r.intercept + r.slope * xs
            lab = f"linear fit: n = {r.intercept:.4f} {r.slope:+.5f} x  (R2 = {r.rvalue**2:.2f}, p = {r.pvalue:.3g})"
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", name=lab, line=dict(color=INK, width=2, dash="dash")
            )
        )
        try:
            q = pd.qcut(pd.Series(x[ok]), q=min(5, max(2, ok.sum() // 6)), duplicates="drop")
            bm = pd.DataFrame({"x": x[ok], "y": y[ok], "b": q}).groupby("b", observed=True).median()
            fig.add_trace(
                go.Scatter(
                    x=bm["x"],
                    y=bm["y"],
                    mode="lines+markers",
                    name="binned median",
                    line=dict(color=INK2, width=2),
                    marker=dict(size=8, symbol="square", color=INK2),
                )
            )
        except Exception:
            pass
    fig = style_fig(fig, title, xt=xlabel, yt="Daily Manning's n")
    if logfit and (x > 0).all():
        if col == "Q_gauge":
            log_q_axis(fig, "x")
        else:
            fig.update_xaxes(type="log")
    return fig


def fig_n_sensitivity(d, groups, group_colors, n_opt_map, metric, n_grid):
    d = d[d["in_view"]]
    if d.empty:
        return None
    fig = go.Figure()
    any_line = False
    for g in groups:
        sub = d[d["group"] == g]
        if len(sub) < 3:
            continue
        k, q = sub["k"].values[:, None], sub["Q_gauge"].values[:, None]
        sim = k / n_grid[None, :]
        err = sim - q
        if metric == "NSE":
            den = np.sum((q - q.mean()) ** 2)
            y = 1 - np.sum(err**2, axis=0) / den if den > 0 else np.full(len(n_grid), np.nan)
        elif metric == "RMSE (m3/s)":
            y = np.sqrt(np.mean(err**2, axis=0))
        elif metric == "MAPE (%)":
            y = 100 * np.mean(np.abs(err) / q, axis=0)
        else:
            y = np.abs(100 * np.sum(q - sim, axis=0) / np.sum(q))
        any_line = True
        fig.add_trace(
            go.Scatter(
                x=n_grid,
                y=y,
                mode="lines",
                name=f"{g} (N={len(sub)})",
                line=dict(color=group_colors[g], width=2.5),
                hovertemplate="n = %{x:.4f}<br>" + metric + " = %{y:.3f}<extra>" + g + "</extra>",
            )
        )
        n0 = n_opt_map.get(g, np.nan)
        if np.isfinite(n0):
            fig.add_vline(x=n0, line_dash="dot", line_color=group_colors[g], line_width=1.5)
    if not any_line:
        return None
    fig = style_fig(
        fig,
        f"Sensitivity of the fit to Manning's n ({metric}); dotted line = calibrated n of each group",
        xt="Manning's n",
        yt=metric,
    )
    if metric == "NSE":
        fig.update_yaxes(range=[-1, 1.02])
    return fig


def fig_obs_sim(d, ycol, group_colors, groups, title, log=False):
    d = d[np.isfinite(d["Q_gauge"]) & np.isfinite(d[ycol])]
    if d.empty:
        return None
    fig = go.Figure()
    lo, hi = (
        min(d["Q_gauge"].min(), d[ycol].min()) * 0.9,
        max(d["Q_gauge"].max(), d[ycol].max()) * 1.08,
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="1:1 line",
            line=dict(color=INK, width=1.5, dash="dash"),
        )
    )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        m = gof(sub["Q_gauge"], sub[ycol])
        nse = f"{m['NSE']:.2f}" if np.isfinite(m["NSE"]) else "n/a"
        fig.add_trace(
            go.Scatter(
                x=sub["Q_gauge"],
                y=sub[ycol],
                mode="markers",
                name=f"{g} (N={m['N']}, NSE={nse})",
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>gauge = %{x:.0f}<br>simulated = %{y:.0f}<extra>"
                + g
                + "</extra>",
            )
        )
    if len(d) >= 3 and d["Q_gauge"].std() > 0:
        rr = sstats.linregress(d["Q_gauge"].values, d[ycol].values)
        xs_ = np.array([d["Q_gauge"].min(), d["Q_gauge"].max()])
        fig.add_trace(
            go.Scatter(
                x=xs_,
                y=rr.intercept + rr.slope * xs_,
                mode="lines",
                line=dict(color=INK2, width=2.5),
                name=f"linear regression: Qsim = {rr.slope:.3f} Qgauge {rr.intercept:+.0f}  (R2 = {rr.rvalue**2:.2f}, N = {len(d)})",
            )
        )
    fig = style_fig(fig, title, xt="Gauge discharge (m3/s)", yt="Manning discharge (m3/s)")
    if log:
        log_q_axis(fig, "x")
        log_q_axis(fig, "y")
    return fig


def fig_q_time(d, ycol, band, group_colors, groups, title):
    d = d[np.isfinite(d[ycol])].sort_values("date")
    if d.empty:
        return None
    fig = go.Figure()
    allq = d.sort_values("date")
    fig.add_trace(
        go.Scatter(
            x=allq["date"],
            y=allq["Q_gauge"],
            mode="lines+markers",
            name="Gauge Q",
            line=dict(color=INK, width=2),
            marker=dict(size=5, color=INK),
        )
    )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        kw = {}
        if band != "none":
            lo = sub["Q_ci_lo"] if band == "ci" else sub["Q_spread_lo"]
            hi = sub["Q_ci_hi"] if band == "ci" else sub["Q_spread_hi"]
            kw["error_y"] = dict(
                type="data",
                symmetric=False,
                array=(hi - sub[ycol]).clip(lower=0).fillna(0).values,
                arrayminus=(sub[ycol] - lo).clip(lower=0).fillna(0).values,
                color=group_colors[g],
                thickness=1.2,
                width=3,
            )
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub[ycol],
                mode="markers",
                name=f"Manning, {g}",
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                customdata=np.stack(
                    [sub["Q_gauge"], 100 * (sub[ycol] - sub["Q_gauge"]) / sub["Q_gauge"]], axis=1
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>Manning = %{y:.0f}<br>gauge = %{customdata[0]:.0f}"
                "<br>error = %{customdata[1]:.1f}%<extra>" + g + "</extra>",
                **kw,
            )
        )
    return style_fig(fig, title, yt="Discharge (m3/s)")


def fig_relerr_box(L, ycol, types, ts, groups):
    fig = go.Figure()
    any_data = False
    for t in types:
        d = L[(L["slope_type"] == t) & L[ycol].notna()]
        if d.empty:
            continue
        any_data = True
        err = 100 * (d[ycol] - d["Q_gauge"]) / d["Q_gauge"]
        fig.add_trace(
            go.Box(
                x=d["group"],
                y=err,
                name=tl(t),
                marker_color=ts[t]["color"],
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker=dict(size=5, opacity=0.8),
                line=dict(width=1.4, color=ts[t]["color"]),
                text=_hover_date(d),
                hovertemplate=f"<b>{t}</b><br>%{{text}}<br>error = %{{y:.1f}}%<extra></extra>",
            )
        )
    if not any_data:
        return None
    fig.add_hline(y=0, line_color=INK, line_width=1)
    fig.update_layout(boxmode="group")
    fig.update_xaxes(categoryorder="array", categoryarray=groups)
    return style_fig(
        fig, "Relative discharge error by group: 100 x (Manning - gauge) / gauge", yt="Error (%)"
    )


def fig_pooled(pool, metric, types):
    d = pool[pool["slope_type"].isin(types)]
    if d.empty:
        return None
    fig = go.Figure()
    for model, color in MODEL_COLORS.items():
        s = d[d["model"] == model].set_index("slope_type").reindex(types)
        fig.add_trace(
            go.Bar(
                name=model,
                x=[tl(t) for t in types],
                y=s[metric].values,
                marker_color=color,
                hovertemplate="%{x}<br>" + metric + " = %{y:.3f}<extra>" + model + "</extra>",
            )
        )
    fig.update_layout(barmode="group")
    return style_fig(fig, f"Single river-wide n vs group n: {metric}", yt=metric)


def fig_slope_time(L, types, ts):
    fig = go.Figure()
    any_data = False
    for t in types:
        d = L[L["slope_type"] == t].sort_values("date")
        if d.empty:
            continue
        any_data = True
        fig.add_trace(
            go.Scatter(
                x=d["date"],
                y=d["S_mkm"],
                mode="lines+markers",
                name=tl(t, 46),
                line=dict(color=ts[t]["color"], width=1.6, dash=ts[t]["dash"]),
                marker=dict(
                    size=7,
                    color=ts[t]["color"],
                    symbol=ts[t]["symbol"],
                    line=dict(width=1, color=SURFACE),
                ),
                hovertemplate=f"<b>{t}</b><br>%{{x|%Y-%m-%d}}<br>slope = %{{y:.3f}} m/km<extra></extra>",
            )
        )
    if not any_data:
        return None
    return style_fig(fig, "Slope through time for each slope type", yt="Slope (m/km)")


def fig_slope_box(L, types, ts, groups):
    fig = go.Figure()
    any_data = False
    for t in types:
        d = L[L["slope_type"] == t]
        if d.empty:
            continue
        any_data = True
        fig.add_trace(
            go.Box(
                x=d["group"],
                y=d["S_mkm"],
                name=tl(t),
                marker_color=ts[t]["color"],
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker=dict(size=5, opacity=0.8),
                line=dict(width=1.4, color=ts[t]["color"]),
                text=_hover_date(d),
                hovertemplate=f"<b>{t}</b><br>%{{text}}<br>slope = %{{y:.3f}} m/km<extra></extra>",
            )
        )
    if not any_data:
        return None
    fig.update_layout(boxmode="group")
    fig.update_xaxes(categoryorder="array", categoryarray=groups)
    return style_fig(fig, "How stable is the slope inside each group?", yt="Slope (m/km)")


def fig_cv_bars(fit, t, groups):
    d = fit[fit["slope_type"] == t].set_index("group").reindex(groups)
    if d.empty:
        return None
    fig = go.Figure()
    for col, name, color in [
        ("slope_cv_pct", "Slope CV", CAT[2]),
        ("n_daily_cv_pct", "Daily n CV", CAT[0]),
        ("K_cv_pct", "K = n/sqrt(S) CV", CAT[1]),
    ]:
        fig.add_trace(
            go.Bar(
                name=name,
                x=groups,
                y=d[col].values,
                marker_color=color,
                hovertemplate="%{x}<br>" + name + " = %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return style_fig(fig, f"Coefficient of variation inside each group - {tl(t, 60)}", yt="CV (%)")


def fig_stab(stab, t, groups):
    d = stab[stab["slope_type"] == t].set_index("group").reindex(groups)
    if d["N"].notna().sum() == 0:
        return None
    fig = go.Figure()
    for col, name, color in [
        ("sd_ln_n_pct", "sd of ln(n)  (total n variability)", CAT[0]),
        ("sd_lnK_pct", "sd of ln(K)  (geometry + gauge Q part)", CAT[1]),
        ("sd_halfLnS_pct", "sd of 0.5 ln(S)  (slope part)", CAT[2]),
    ]:
        fig.add_trace(
            go.Bar(
                name=name,
                x=groups,
                y=d[col].values,
                marker_color=color,
                hovertemplate="%{x}<br>" + name + " = %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return style_fig(
        fig,
        f"Where does the variability of n come from? - {tl(t, 55)}",
        yt="Standard deviation of the log term (%)",
    )


def fig_K(L, t, group_colors, groups):
    d = L[L["slope_type"] == t]
    if d.empty:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Box(
                y=sub["K_ratio"],
                name=g,
                marker_color=group_colors[g],
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker=dict(size=6, opacity=0.85),
                line=dict(width=1.5, color=group_colors[g]),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>K = %{y:.4f}<extra>" + g + "</extra>",
            )
        )
    return style_fig(
        fig,
        "K = n / sqrt(S) = A R^(2/3) / Q_gauge  (does not use any slope)",
        yt="K = n / sqrt(S) = A R^(2/3) / Q",
    )


def fig_n_vs_S(d, group_colors, groups):
    d = d[(d["S"] > 0) & (d["n_daily"] > 0)]
    if len(d) < 3:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["S_mkm"],
                y=sub["n_daily"],
                mode="markers",
                name=g,
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>slope = %{x:.3f} m/km<br>n = %{y:.4f}<extra>"
                + g
                + "</extra>",
            )
        )
        km = sub["K_ratio"].median()
        xs = np.linspace(sub["S_mkm"].min(), sub["S_mkm"].max(), 40)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=km * np.sqrt(xs / 1000.0),
                mode="lines",
                name=f"n = K sqrt(S), median K of {g}",
                line=dict(color=group_colors[g], width=1.6, dash="dash"),
                hoverinfo="skip",
            )
        )
    return style_fig(
        fig,
        "Daily n vs slope. Dashed: the curve n = K sqrt(S) if only slope noise were moving n",
        xt="Slope (m/km)",
        yt="Daily Manning's n",
    )


def fig_S_vs_Q(d, group_colors, groups):
    d = d[(d["S"] > 0) & (d["Q_gauge"] > 0)]
    if len(d) < 3:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Q_gauge"],
                y=sub["S_mkm"],
                mode="markers",
                name=g,
                marker=dict(
                    size=9,
                    color=group_colors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>Q = %{x:.0f}<br>slope = %{y:.3f} m/km<extra>"
                + g
                + "</extra>",
            )
        )
    r = sstats.linregress(np.log(d["Q_gauge"]), np.log(d["S"]))
    xs = np.linspace(d["Q_gauge"].min(), d["Q_gauge"].max(), 60)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=1000 * np.exp(r.intercept + r.slope * np.log(xs)),
            mode="lines",
            name=f"fit: S ~ Q^{r.slope:.2f} (R2 = {r.rvalue**2:.2f})",
            line=dict(color=INK, width=2, dash="dash"),
        )
    )
    fig = style_fig(fig, "Does slope change with flow?", xt="Gauge Q (m3/s)", yt="Slope (m/km)")
    log_q_axis(fig, "x")
    return fig


def fig_avail(inv_g, types, groups, group_colors):
    if inv_g.empty:
        return None
    fig = go.Figure()
    for g in groups:
        s = inv_g[inv_g["group"] == g].set_index("slope_type").reindex(types)
        fig.add_trace(
            go.Bar(
                name=g,
                x=[tl(t) for t in types],
                y=s["count"].fillna(0).values,
                marker_color=group_colors[g],
            )
        )
    fig.update_layout(barmode="group")
    return style_fig(fig, "Number of usable dates per slope type and group", yt="Dates")


def fig_corr(L, types):
    wide = L.pivot_table(index="date", columns="slope_type", values="S", aggfunc="median")
    cols = [t for t in types if t in wide.columns]
    if len(cols) < 2:
        return None
    wide = wide[cols]
    r = wide.corr(method="spearman", min_periods=4)
    n = wide.notna().astype(int).T.dot(wide.notna().astype(int))
    txt = np.where(r.notna(), r.round(2).astype(str), "")
    fig = go.Figure(
        go.Heatmap(
            z=r.values,
            x=[tl(c) for c in cols],
            y=[tl(c) for c in cols],
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#e34948"], [0.5, "#f0efec"], [1, "#2a78d6"]],
            text=txt,
            texttemplate="%{text}",
            customdata=n.values,
            hovertemplate="%{y}<br>vs %{x}<br>Spearman = %{z:.2f}<br>common dates = %{customdata}<extra></extra>",
        )
    )
    fig = style_fig(
        fig, "Do the slope types agree? (Spearman correlation on common dates)", legend=False, h=520
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_geometry(x, z, base):
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Cross-section and water levels used",
            "Flow area A vs WSE",
            "Top width B vs WSE",
            "Hydraulic radius R vs WSE",
        ),
        vertical_spacing=0.16,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=z,
            mode="lines",
            name="Profile",
            line=dict(color="#7a5230", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(122,82,48,0.10)",
        ),
        row=1,
        col=1,
    )
    for lab, w, c in [
        ("lowest WSE", base["wse"].min(), CAT[2]),
        ("median WSE", base["wse"].median(), CAT[0]),
        ("highest WSE", base["wse"].max(), CAT[1]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[x.min(), x.max()],
                y=[w, w],
                mode="lines",
                name=f"{lab} ({w:.2f} m)",
                line=dict(color=c, width=1.8, dash="dash"),
            ),
            row=1,
            col=1,
        )
    ws = np.linspace(max(np.nanmin(z), base["wse"].min() - 0.5), base["wse"].max() + 0.5, 60)
    arr = pd.DataFrame([compute_apr(x, z, w) for w in ws])
    for (r, c), col, name, color in [
        ((1, 2), "A", "Area A (m2)", CAT[0]),
        ((2, 1), "B", "Top width B (m)", CAT[1]),
        ((2, 2), "R", "Hydraulic radius R (m)", CAT[2]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=ws,
                y=arr[col],
                mode="lines",
                name=name,
                line=dict(color=color, width=2),
                hovertemplate="WSE = %{x:.2f} m<br>" + name + " = %{y:.2f}<extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.add_vline(x=base["wse"].min(), line_color=GRID, line_width=1, row=r, col=c)
        fig.add_vline(x=base["wse"].max(), line_color=GRID, line_width=1, row=r, col=c)
    fig = style_fig(fig, "Cross-section geometry", h=720)
    fig.update_xaxes(title_text="Chainage (m)", row=1, col=1)
    zz = z[1:] if (len(x) > 1 and x[0] == x[1]) else z
    fig.update_yaxes(
        title_text="Elevation (m)",
        range=[float(np.nanmin(z)) - 1, float(max(np.nanmax(zz), base["wse"].max())) + 1],
        row=1,
        col=1,
    )
    for r, c in [(1, 2), (2, 1), (2, 2)]:
        fig.update_xaxes(title_text="WSE (m)", row=r, col=c)
    fig.update_yaxes(title_text="m2", row=1, col=2)
    fig.update_yaxes(title_text="m", row=2, col=1)
    fig.update_yaxes(title_text="m", row=2, col=2)
    return fig


# width figures
def fig_width_scatter(df, xcol, ycol, xlab, ylab, group_colors, groups, title):
    d = df[np.isfinite(df[xcol]) & np.isfinite(df[ycol])]
    if len(d) < 2:
        return None
    fig = go.Figure()
    lo, hi = min(d[xcol].min(), d[ycol].min()) * 0.9, max(d[xcol].max(), d[ycol].max()) * 1.08
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="1:1 line",
            line=dict(color=INK, width=1.5, dash="dash"),
        )
    )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        sym = np.where(sub["edge_any"], "circle-open", "circle") if "edge_any" in sub else "circle"
        fig.add_trace(
            go.Scatter(
                x=sub[xcol],
                y=sub[ycol],
                mode="markers",
                name=f"{g} (N={len(sub)})",
                marker=dict(
                    size=10,
                    color=group_colors[g],
                    symbol=sym,
                    line=dict(width=2, color=group_colors[g]),
                ),
                text=sub["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="%{text}<br>"
                + xlab
                + " = %{x:.1f}<br>"
                + ylab
                + " = %{y:.1f}<extra>"
                + g
                + "</extra>",
            )
        )
    if len(d) >= 3 and d[xcol].std() > 0:
        b, a = np.polyfit(d[xcol], d[ycol], 1)
        xs = np.array([d[xcol].min(), d[xcol].max()])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=a + b * xs,
                mode="lines",
                name=f"regression: y = {b:.2f} x + {a:.1f}",
                line=dict(color=INK2, width=2),
            )
        )
    return style_fig(fig, title, xt=xlab + " (m)", yt=ylab + " (m)")


def fig_bland(df, xcol, ycol, xlab, ylab, group_colors, groups, title):
    d = df[np.isfinite(df[xcol]) & np.isfinite(df[ycol])]
    if len(d) < 3:
        return None
    mean = (d[xcol] + d[ycol]) / 2
    diff = d[ycol] - d[xcol]
    b, sd = diff.mean(), diff.std(ddof=1)
    fig = go.Figure()
    for g in groups:
        m = (d["group"] == g).values
        if not m.any():
            continue
        fig.add_trace(
            go.Scatter(
                x=mean[m],
                y=diff[m],
                mode="markers",
                name=g,
                marker=dict(size=10, color=group_colors[g], line=dict(width=1.5, color=SURFACE)),
                text=d.loc[m, "date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="%{text}<br>mean = %{x:.1f}<br>difference = %{y:.1f}<extra>"
                + g
                + "</extra>",
            )
        )
    for yv, lab, dash in [
        (b, f"bias {b:.1f} m", "solid"),
        (b + 1.96 * sd, f"+1.96 SD ({b + 1.96 * sd:.1f})", "dash"),
        (b - 1.96 * sd, f"-1.96 SD ({b - 1.96 * sd:.1f})", "dash"),
    ]:
        fig.add_hline(
            y=yv,
            line_color=INK2,
            line_dash=dash,
            line_width=1.5,
            annotation_text=lab,
            annotation_position="top left",
        )
    return style_fig(fig, title, xt="Mean of the two widths (m)", yt=f"{ylab} - {xlab} (m)")


def fig_width_time(sw, others, delta_band):
    """sw: SWOT-WSE width frame (with B_lo/B_hi). others: list of (frame, column, label, color, dash)."""
    fig = go.Figure()
    s = sw.sort_values("date")
    if delta_band and s["B_lo"].notna().any():
        x = pd.concat([s["date"], s["date"][::-1]])
        y = pd.concat([s["B_hi"], s["B_lo"][::-1]])
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                fill="toself",
                fillcolor="rgba(42,120,214,0.16)",
                line=dict(width=0),
                name="SWOT-WSE width band for the WSE error allowance",
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=s["date"],
            y=s["swot_wse_width_m"],
            mode="lines+markers",
            name="SWOT-WSE width",
            line=dict(color=CAT[0], width=1.8),
            marker=dict(size=7, color=CAT[0]),
            hovertemplate="%{x|%Y-%m-%d}<br>SWOT-WSE width = %{y:.1f} m<extra></extra>",
        )
    )
    for df, col, lab, color, dash in others:
        if df is None or df.empty:
            continue
        d = df.sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=d["date"],
                y=d[col],
                mode="lines+markers",
                name=lab,
                line=dict(color=color, width=1.8, dash=dash),
                marker=dict(size=7, color=color),
                hovertemplate="%{x|%Y-%m-%d}<br>" + lab + " = %{y:.1f} m<extra></extra>",
            )
        )
    return style_fig(fig, "River width through time (each series on its own dates)", yt="Width (m)")


def fig_offset_box(df, group_colors, groups, delta):
    d = df[np.isfinite(df["wse_offset_m"])]
    if d.empty:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Box(
                y=sub["wse_offset_m"],
                name=g,
                marker_color=group_colors[g],
                boxpoints="all",
                jitter=0.5,
                pointpos=0,
                marker=dict(size=7, opacity=0.9),
                line=dict(width=1.5, color=group_colors[g]),
                text=sub["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="%{text}<br>WSE change needed = %{y:.2f} m<extra>" + g + "</extra>",
            )
        )
    fig.add_hrect(y0=-delta, y1=delta, fillcolor="rgba(27,175,122,0.12)", line_width=0)
    fig.add_hline(y=0, line_color=INK, line_width=1)
    return style_fig(
        fig,
        "WSE change needed for the SWOT-WSE width to equal the Planet width (green band = the WSE-error allowance)",
        yt="WSE offset (m)  (+ = SWOT WSE too low)",
    )


def fig_width_err_vs_wse(df, group_colors, groups):
    d = df[np.isfinite(df["planet_width_m"]) & np.isfinite(df["swot_wse_width_m"])]
    if len(d) < 2:
        return None
    fig = go.Figure()
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        sym = np.where(sub["edge_any"], "circle-open", "circle")
        fig.add_trace(
            go.Scatter(
                x=sub["wse"],
                y=sub["swot_wse_width_m"] - sub["planet_width_m"],
                mode="markers",
                name=g,
                marker=dict(
                    size=10,
                    color=group_colors[g],
                    symbol=sym,
                    line=dict(width=2, color=group_colors[g]),
                ),
                text=sub["date"].dt.strftime("%Y-%m-%d"),
                hovertemplate="%{text}<br>WSE = %{x:.2f}<br>width error = %{y:.1f} m<extra>"
                + g
                + "</extra>",
            )
        )
    fig.add_hline(y=0, line_color=INK, line_width=1)
    return style_fig(
        fig,
        "SWOT-WSE width error vs WSE (open circles: water reached a profile end, width is truncated)",
        xt="SWOT WSE (m)",
        yt="SWOT-WSE width - Planet width (m)",
    )


# 7.  APP
# 7.  STAGE-DEPENDENT n  and  regression comparison figures
STAGE_OPTS = {
    "Flow depth above the deepest point, h (m)": "depth",
    "WSE (m)": "wse",
    "Hydraulic radius R (m)": "R",
    "Gauge Q (m3/s)": "Q_gauge",
}
STAGE_SHORT = {"depth": "h", "wse": "WSE", "R": "R", "Q_gauge": "Q"}


def fit_stage(x, y, form):
    """n as a function of stage.  power: ln n = ln a + b ln x   |   linear: n = a + b x.  Returns a dict or None."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if form == "power":
        m &= x > 0
    x, y = x[m], y[m]
    if len(x) < 4 or np.ptp(x) == 0:
        return None
    X, Y = (np.log(x), np.log(y)) if form == "power" else (x, y)
    r = sstats.linregress(X, Y)
    res = Y - (r.intercept + r.slope * X)
    return dict(
        form=form,
        a=float(r.intercept),
        b=float(r.slope),
        r2=float(r.rvalue**2),
        p=float(r.pvalue),
        N=int(len(x)),
        s=float(np.sqrt(np.sum(res**2) / (len(x) - 2))),
        xm=float(X.mean()),
        sxx=float(np.sum((X - X.mean()) ** 2)),
        n_rmse=float(
            np.sqrt(
                np.mean(
                    (
                        y
                        - (
                            np.exp(r.intercept + r.slope * X)
                            if form == "power"
                            else r.intercept + r.slope * X
                        )
                    )
                    ** 2
                )
            )
        ),
    )


def eq_text(f, xname):
    if f is None:
        return "n/a"
    if f["form"] == "power":
        return f"n = {np.exp(f['a']):.4f} {xname}^{f['b']:.3f}"
    return f"n = {f['a']:.4f} {f['b']:+.5f} {xname}"


def predict_stage(f, x, bounds=None, level=None):
    """Returns (n_hat, lo, hi). lo / hi = prediction interval for one new date at `level` (None -> NaN)."""
    x = np.asarray(x, float)
    X = np.log(np.clip(x, 1e-9, None)) if f["form"] == "power" else x
    mu = f["a"] + f["b"] * X
    if level:
        t = sstats.t.ppf(0.5 + level / 2, f["N"] - 2)
        se = f["s"] * np.sqrt(1 + 1 / f["N"] + (X - f["xm"]) ** 2 / f["sxx"])
        lo, hi = mu - t * se, mu + t * se
    else:
        lo = hi = np.full(len(X), np.nan)
    if f["form"] == "power":
        mu, lo, hi = np.exp(mu), np.exp(lo), np.exp(hi)
    if bounds is not None:
        mu, lo, hi = (np.clip(v, bounds[0], bounds[1]) for v in (mu, lo, hi))
    return mu, lo, hi


def stage_q(d, xcol, form, bounds):
    """Fit n(stage) on calibration dates of `d` (one slope type, sorted, reset index); predict n and Q on every date, plus leave-one-out Q."""
    cal = d["is_cal"].values
    x, nd, k = d[xcol].values, d["n_daily"].values, d["k"].values
    f = fit_stage(x[cal], nd[cal], form)
    if f is None:
        return None, None, None, None
    n_hat = predict_stage(f, x, bounds)[0]
    q = k / n_hat
    loo = np.full(len(d), np.nan)
    for i in np.where(cal)[0]:
        m = cal.copy()
        m[i] = False
        fi = fit_stage(x[m], nd[m], form)
        if fi is not None:
            loo[i] = k[i] / predict_stage(fi, x[i : i + 1], bounds)[0][0]
    return f, n_hat, q, loo


def season_ranges(d, groups, xcol, f, bounds, nopt_map):
    rows = []
    for g in groups:
        sub = d[d["group"] == g]
        v = sub["n_daily"].dropna()
        if len(v) < 2:
            continue
        p10, p25, p75, p90 = np.percentile(v, [10, 25, 75, 90])
        row = dict(
            group=g,
            N=len(v),
            n_min=v.min(),
            n_P10=p10,
            n_P25=p25,
            n_median=v.median(),
            n_P75=p75,
            n_P90=p90,
            n_max=v.max(),
            n_mean=v.mean(),
            n_sd=v.std(ddof=1),
            n_calibrated=nopt_map.get(g, np.nan),
            stage_min=sub[xcol].min(),
            stage_max=sub[xcol].max(),
        )
        if f is not None:
            lo_hi = predict_stage(f, np.array([sub[xcol].min(), sub[xcol].max()]), bounds)[0]
            row.update(
                n_from_stage_model_at_stage_min=lo_hi[0], n_from_stage_model_at_stage_max=lo_hi[1]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def stage_bins(d, xcol, nb):
    v = d[np.isfinite(d[xcol]) & np.isfinite(d["n_daily"])].copy()
    if len(v) < 2 * nb:
        return pd.DataFrame()
    v["bin"] = pd.qcut(v[xcol], q=nb, duplicates="drop")
    rows = []
    for i, (_, sub) in enumerate(v.groupby("bin", observed=True), 1):
        n = sub["n_daily"]
        rows.append(
            dict(
                stage_class=i,
                stage_from=sub[xcol].min(),
                stage_to=sub[xcol].max(),
                N=len(sub),
                n_min=n.min(),
                n_P10=np.percentile(n, 10),
                n_median=n.median(),
                n_P90=np.percentile(n, 90),
                n_max=n.max(),
                Q_gauge_median=sub["Q_gauge"].median(),
            )
        )
    return pd.DataFrame(rows)


def fig_stage_n(d, xcol, xlab, f_pow, f_lin, groups, gcolors, level):
    d = d[np.isfinite(d[xcol]) & np.isfinite(d["n_daily"]) & (d["n_daily"] > 0)]
    if len(d) < 4:
        return None
    xn = STAGE_SHORT[xcol]
    fig = go.Figure()
    xs = np.linspace(d[xcol].min(), d[xcol].max(), 140)
    if f_pow is not None and xs.min() > 0:
        mu, lo, hi = predict_stage(f_pow, xs, level=level)
        fig.add_trace(
            go.Scatter(
                x=np.r_[xs, xs[::-1]],
                y=np.r_[hi, lo[::-1]],
                fill="toself",
                fillcolor="rgba(42,120,214,0.13)",
                line=dict(width=0),
                hoverinfo="skip",
                name=f"{int(level * 100)}% prediction band (power law)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=mu,
                mode="lines",
                line=dict(color=INK, width=2.8),
                name=f"power law: {eq_text(f_pow, xn)}  (R2 = {f_pow['r2']:.2f}, p = {f_pow['p']:.2g}, N = {f_pow['N']})",
            )
        )
    if f_lin is not None:
        mu = predict_stage(f_lin, xs)[0]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=mu,
                mode="lines",
                line=dict(color=CAT[1], width=2.4, dash="dash"),
                name=f"linear: {eq_text(f_lin, xn)}  (R2 = {f_lin['r2']:.2f}, p = {f_lin['p']:.2g})",
            )
        )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[xcol],
                y=sub["n_daily"],
                mode="markers",
                name=g,
                marker=dict(
                    size=10,
                    color=gcolors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                customdata=np.stack([sub["Q_gauge"], sub["S_mkm"]], axis=1),
                text=_hover_date(sub),
                hovertemplate="%{text}<br>"
                + xlab
                + " = %{x:.3f}<br>daily n = %{y:.4f}<br>Q gauge = %{customdata[0]:.0f}<br>slope = %{customdata[1]:.3f} m/km<extra>"
                + g
                + "</extra>",
            )
        )
    try:
        q = pd.qcut(d[xcol], q=min(5, max(2, len(d) // 6)), duplicates="drop")
        bm = (
            d.assign(b=q)
            .groupby("b", observed=True)
            .agg(
                x=(xcol, "median"),
                y=("n_daily", "median"),
                lo=("n_daily", lambda v: np.percentile(v, 10)),
                hi=("n_daily", lambda v: np.percentile(v, 90)),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bm["x"],
                y=bm["y"],
                mode="lines+markers",
                name="binned median (bars: P10-P90)",
                line=dict(color=INK2, width=2),
                marker=dict(size=9, symbol="square", color=INK2),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(bm["hi"] - bm["y"]).values,
                    arrayminus=(bm["y"] - bm["lo"]).values,
                    color=INK2,
                    thickness=1.4,
                    width=4,
                ),
            )
        )
    except Exception:
        pass
    return style_fig(
        fig,
        f"Manning's n changes with stage: daily n vs {xlab}",
        xt=xlab,
        yt="Daily Manning's n",
        h=560,
    )


def fig_n_stage_time(d, xcol, f, level, groups, gcolors):
    if f is None:
        return None
    d = d.sort_values("date")
    d = d[np.isfinite(d[xcol])]
    mu, lo, hi = predict_stage(f, d[xcol].values, level=level)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.r_[d["date"], d["date"][::-1]],
            y=np.r_[hi, lo[::-1]],
            fill="toself",
            fillcolor="rgba(42,120,214,0.13)",
            line=dict(width=0),
            hoverinfo="skip",
            name=f"{int(level * 100)}% prediction band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["date"],
            y=mu,
            mode="lines",
            line=dict(color=INK, width=2.4),
            name="n predicted from stage",
        )
    )
    for g in groups:
        sub = d[d["group"] == g]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["n_daily"],
                mode="markers",
                name=g,
                marker=dict(
                    size=9,
                    color=gcolors[g],
                    line=dict(width=1.5, color=SURFACE),
                    symbol=np.where(sub["is_cal"], "circle", "diamond"),
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>daily n = %{y:.4f}<extra>" + g + "</extra>",
            )
        )
    return style_fig(fig, "Daily n through time and the n predicted from stage", yt="Manning's n")


def fig_n_ranges(rng, gcolors):
    if rng is None or rng.empty:
        return None
    fig = go.Figure()
    first = True
    for _, r in rng.iterrows():
        c = gcolors.get(r["group"], CAT[0])
        fig.add_trace(
            go.Scatter(
                x=[r["group"], r["group"]],
                y=[r["n_min"], r["n_max"]],
                mode="lines",
                line=dict(color=c, width=2),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[r["group"], r["group"]],
                y=[r["n_P10"], r["n_P90"]],
                mode="lines",
                line=dict(color=c, width=22),
                name=r["group"],
                hovertemplate=f"<b>{r['group']}</b><br>P10-P90: {r['n_P10']:.4f} - {r['n_P90']:.4f}"
                f"<br>min-max: {r['n_min']:.4f} - {r['n_max']:.4f}<br>N = {int(r['N'])}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[r["group"]],
                y=[r["n_median"]],
                mode="markers",
                name="median daily n",
                showlegend=first,
                marker=dict(size=12, color="white", line=dict(color=INK, width=2.5)),
                hovertemplate=f"median = {r['n_median']:.4f}<extra></extra>",
            )
        )
        if np.isfinite(r.get("n_calibrated", np.nan)):
            fig.add_trace(
                go.Scatter(
                    x=[r["group"]],
                    y=[r["n_calibrated"]],
                    mode="markers",
                    name="calibrated single value",
                    showlegend=first,
                    marker=dict(size=13, symbol="star", color=INK),
                    hovertemplate=f"calibrated n = {r['n_calibrated']:.4f}<extra></extra>",
                )
            )
        first = False
    fig.update_xaxes(categoryorder="array", categoryarray=list(rng["group"]))
    return style_fig(
        fig,
        "Range of daily n in each group (thick bar P10-P90, thin line min-max)",
        yt="Manning's n",
        h=520,
    )


def fig_reg_multi(items, title, xt, yt, one_to_one=True, log=False, h=520):
    """items: list of dict(label, x, y, color, symbol, text). Points + ordinary least squares line with its equation in the legend."""
    items = [it for it in items if len(it["x"]) > 0]
    if not items:
        return None
    allv = np.concatenate(
        [np.asarray(it["x"], float) for it in items] + [np.asarray(it["y"], float) for it in items]
    )
    allv = allv[np.isfinite(allv)]
    if allv.size == 0:
        return None
    lo, hi = allv.min() - 0.05 * np.ptp(allv), allv.max() + 0.05 * np.ptp(allv)
    fig = go.Figure()
    if one_to_one:
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="1:1 line",
                line=dict(color=INK, width=1.5, dash="dot"),
            )
        )
    for it in items:
        x, y = np.asarray(it["x"], float), np.asarray(it["y"], float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        txt = np.asarray(it.get("text", [""] * len(ok)))[ok]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name=f"{it['label']} (N={len(x)})",
                legendgroup=it["label"],
                marker=dict(
                    size=9,
                    color=it["color"],
                    symbol=it.get("symbol", "circle"),
                    line=dict(width=1.3, color=SURFACE),
                ),
                text=txt,
                hovertemplate="%{text}<br>x = %{x:.4g}<br>y = %{y:.4g}<extra>"
                + it["label"]
                + "</extra>",
            )
        )
        if len(x) >= 3 and np.std(x) > 0:
            r = sstats.linregress(x, y)
            xs = np.array([x.min(), x.max()])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=r.intercept + r.slope * xs,
                    mode="lines",
                    legendgroup=it["label"],
                    line=dict(color=it["color"], width=2.4, dash="dash"),
                    name=f"{it['label']} fit: y = {r.slope:.3f} x {r.intercept:+.3g}  (R2 = {r.rvalue**2:.2f}, p = {r.pvalue:.2g})",
                )
            )
    fig = style_fig(fig, title, xt=xt, yt=yt, h=h)
    if log:
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
    return fig


def main():
    st.set_page_config(page_title="Gandaki: seasonal Manning's n", layout="wide")
    FIGS.clear()
    st.title(
        "Gandaki River - Manning's n by season and stage, discharge validation and width check"
    )
    st.caption(
        "Every number comes from n_daily = A R^(2/3) sqrt(S) / Q_gauge. n is reported as a range per season and as a function of stage, "
        "not as one fixed value. Every graph is interactive and can be saved in high resolution."
    )

    # ------------------------------------------------------------------ inputs: sidebar
    sb = st.sidebar
    with sb.expander("Figure export settings (camera icon on every graph)", expanded=False):
        EXPORT["format"] = st.selectbox("Format", ["png", "svg", "jpeg", "webp"], key="x_fmt")
        EXPORT["scale"] = st.slider(
            "Resolution multiplier (4 = about 400 dpi for a 1600 px figure)", 1, 8, 4, key="x_scale"
        )
        EXPORT["width"] = st.number_input("Figure width (px)", 800, 4000, 1600, step=100, key="x_w")
    sb.header("1. Files")
    prof_up = sb.file_uploader(
        "Cross-section profile CSV (chainage, elevation)", type=["csv"], key="up_prof"
    )
    stage_up = sb.file_uploader(
        "Stage / slope CSV (date, wse, slope columns)", type=["csv"], key="up_stage"
    )
    gauge_up = sb.file_uploader("Gauge discharge CSV (Day, q_dis)", type=["csv"], key="up_gauge")
    extra_up = sb.file_uploader(
        "Extra slope CSVs (optional, several allowed)",
        type=["csv"],
        accept_multiple_files=True,
        key="up_extra",
    )

    prof_df = None
    if prof_up is not None:
        prof_df = read_csv_bytes(prof_up.getvalue())
    else:
        try:
            local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "master_profile.csv")
        except NameError:
            local = "master_profile.csv"
        if os.path.exists(local):
            prof_df = read_csv_bytes(open(local, "rb").read())
            sb.caption("Using master_profile.csv found next to the script.")
    if prof_df is None or stage_up is None or gauge_up is None:
        st.info(
            "Upload the profile, the stage/slope CSV and the gauge CSV in the sidebar to start."
        )
        st.stop()

    lowmap = {c.lower(): c for c in prof_df.columns}
    if "chainage" not in lowmap or "elevation" not in lowmap:
        st.error("The profile CSV needs columns named chainage and elevation.")
        st.stop()
    profile = prof_df[[lowmap["chainage"], lowmap["elevation"]]].rename(
        columns={lowmap["chainage"]: "chainage", lowmap["elevation"]: "elevation"}
    )
    profile = (
        profile.apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_values("chainage")
        .reset_index(drop=True)
    )
    px0, pz0 = profile["chainage"].values.astype(float), profile["elevation"].values.astype(float)
    px, pz = px0, pz0

    stage_df = read_csv_bytes(stage_up.getvalue())
    gauge_df = read_csv_bytes(gauge_up.getvalue())

    sb.header("2. Column mapping")
    sdate = sb.selectbox(
        "Stage file: date column",
        list(stage_df.columns),
        index=list(stage_df.columns).index(guess_date_col(list(stage_df.columns))),
        key="m_sdate",
    )
    stage_wse_default = guess_wse_col(stage_df, sdate)
    gdate = sb.selectbox(
        "Gauge file: date column",
        list(gauge_df.columns),
        index=list(gauge_df.columns).index(guess_date_col(list(gauge_df.columns))),
        key="m_gdate",
    )
    gq = sb.selectbox(
        "Gauge file: discharge column",
        list(gauge_df.columns),
        index=list(gauge_df.columns).index(guess_q_col(gauge_df)),
        key="m_gq",
    )
    src_opts = ["(none)"] + [c for c in gauge_df.columns if c not in (gdate, gq)]
    src_guess = next((c for c in gauge_df.columns if "source" in str(c).lower()), "(none)")
    gsrc = sb.selectbox(
        "Gauge file: Q source column (measured / rating curve)",
        src_opts,
        index=src_opts.index(src_guess),
        key="m_gsrc",
    )

    # ------------------------------------------------------------------ slope registry
    sb.header("3. Slope types")
    rel_level = sb.radio(
        "Reliability filter on slopes (where the file has a flag)",
        ["Reliable (as flagged)", "Strict (CI excludes zero)", "No filter"],
        key="s_rel",
        help="'Reliable' keeps dates that passed the reliability rules. 'Strict' also needs the confidence interval to exclude zero. "
        "Slopes without a flag column are not filtered.",
    )
    use_flags = rel_level != "No filter"
    strict = rel_level.startswith("Strict")
    entries = []

    cand = slope_candidates(stage_df.drop(columns=[sdate], errors="ignore"))
    chosen = sb.multiselect("Stage file slope columns", cand, default=cand, key="s_stage_cols")
    entries += wide_entries(stage_df, sdate, chosen, use_flags, stage_up.name, strict)

    wse_sources = {}
    sd_all = parse_dates(stage_df[sdate])
    for c in stage_df.columns:
        if (
            c == sdate
            or not re.search(r"wse|stage", str(c), re.I)
            or re.search(r"drop|diff|resid|geoid", str(c), re.I)
        ):
            continue
        v = pd.to_numeric(stage_df[c], errors="coerce")
        if v.notna().sum() >= 3:
            wse_sources[f"{stage_up.name} :: {c}"] = v.groupby(sd_all).median().dropna()

    for f in extra_up or []:
        df = read_csv_bytes(f.getvalue())
        kk = re.sub(r"\W+", "_", f.name)
        with sb.expander(f"File: {f.name}", expanded=False):
            dcol = st.selectbox(
                "Date column",
                list(df.columns),
                index=list(df.columns).index(guess_date_col(list(df.columns))),
                key=f"{kk}_d",
            )
            longf = st.checkbox(
                "Long format (one row per date x category)",
                value=is_long_format(df),
                key=f"{kk}_long",
            )
            if longf:
                cols = list(df.columns)
                cat_def = next((c for c in ["reach", "window", "zone"] if c in cols), cols[0])
                cat = st.selectbox(
                    "Category column (each value becomes a slope type)",
                    cols,
                    index=cols.index(cat_def),
                    key=f"{kk}_cat",
                )
                vcand = [
                    c for c in cols if re.search(r"slope|wss", c, re.I) and not EXCL.search(c)
                ] or cols
                vdef = next(
                    (c for c in ["wss_ols", "wss_raw", "wss_plane"] if c in vcand), vcand[0]
                )
                val = st.selectbox(
                    "Slope value column", vcand, index=vcand.index(vdef), key=f"{kk}_val"
                )
                fdef = [c for c in ["variant", "bin_m"] if c in cols and c != cat]
                fcols = st.multiselect(
                    "Keep only rows where...",
                    [c for c in cols if c != cat and df[c].nunique() <= 15],
                    default=fdef,
                    key=f"{kk}_fc",
                )
                d2 = df
                for fc in fcols:
                    uniq = sorted(df[fc].dropna().unique().tolist(), key=str)
                    dflt = [
                        u
                        for u in uniq
                        if (fc == "variant" and str(u) == "tight")
                        or (fc == "bin_m" and str(u) in ("100", "100.0"))
                    ] or uniq
                    sel = st.multiselect(f"{fc} is", uniq, default=dflt, key=f"{kk}_f_{fc}")
                    d2 = d2[d2[fc].isin(sel)]
                flag_opts = ["(none)"] + [c for c in cols if re.search(r"reliab", c, re.I)]
                fl_def = (
                    "reliable_strict"
                    if (strict and "reliable_strict" in flag_opts)
                    else ("reliable" if "reliable" in flag_opts else "(none)")
                )
                flag = st.selectbox(
                    "Reliability flag",
                    flag_opts,
                    index=flag_opts.index(fl_def),
                    key=f"{kk}_flag_{int(strict)}",
                )
                cats_all = sorted(d2[cat].dropna().astype(str).unique().tolist())
                cats = st.multiselect(
                    "Categories to use", cats_all, default=cats_all, key=f"{kk}_cats"
                )
                entries += long_entries(
                    d2, dcol, cat, val, None if flag == "(none)" else flag, cats, use_flags, f.name
                )
            else:
                c2 = slope_candidates(df.drop(columns=[dcol], errors="ignore"))
                ch2 = st.multiselect("Slope columns", c2, default=c2, key=f"{kk}_cols")
                entries += wide_entries(df, dcol, ch2, use_flags, f.name, strict)
            dd = parse_dates(df[dcol])
            for c in df.columns:
                if (
                    c != dcol
                    and re.search(r"wse|stage", str(c), re.I)
                    and not re.search(r"drop|diff|resid|geoid", str(c), re.I)
                    and not longf
                ):
                    v = pd.to_numeric(df[c], errors="coerce")
                    if v.notna().sum() >= 3:
                        wse_sources[f"{f.name} :: {c}"] = v.groupby(dd).median().dropna()

    if not entries:
        st.warning("No slope columns selected. Pick at least one slope column in the sidebar.")
        st.stop()

    # unique labels
    seen = {}
    for e in entries:
        lab = e["friendly"]
        if lab in seen:
            stem = os.path.splitext(str(e["src"]))[0]
            lab = f"{stem[:14]}: {lab}"
            k = 2
            while lab in seen:
                lab = f"{lab} ({k})"
                k += 1
        seen[lab] = True
        e["label"] = lab
    wide = pd.concat({e["label"]: e["series"] for e in entries}, axis=1, sort=True)
    wide.index = dt64(wide.index)
    wide = wide.groupby(level=0).median()

    auto_mkm = [c for c in wide.columns if wide[c].median() > 0.02]
    unit_fix = sb.multiselect(
        "Treat these slope types as m/km (divide by 1000)",
        list(wide.columns),
        default=auto_mkm,
        key="s_unit",
    )
    for c in unit_fix:
        wide[c] = wide[c] / 1000.0

    all_types = list(wide.columns)
    pref = list(DEFAULT_ORDER)

    def _rank(lab):
        for i, p in enumerate(pref):
            if lab.startswith(p):
                return i
        return 99

    default_types = sorted(all_types, key=lambda t: (_rank(t), all_types.index(t)))[:6]
    types = sb.multiselect(
        "Slope types to compare", all_types, default=default_types, key="s_types"
    )
    if not types:
        st.warning("Select at least one slope type.")
        st.stop()
    TLAB.clear()
    TLAB.update(make_labels(all_types))
    primary = sb.selectbox("Primary slope type (detail graphs)", types, key="s_primary")
    smin = sb.number_input(
        "Smallest plausible slope (m/m)", value=0.00005, format="%.6f", step=0.00001, key="s_min"
    )
    smax = sb.number_input(
        "Largest plausible slope (m/m)", value=0.005, format="%.6f", step=0.0001, key="s_max"
    )
    common_only = sb.checkbox(
        "Compare slope types on common dates only", value=False, key="s_common"
    )

    # ------------------------------------------------------------------ WSE source
    sb.header("4. Water level (WSE)")
    wse_keys = list(wse_sources.keys())
    if not wse_keys:
        st.error(
            "No WSE / stage column found. The stage file needs a column called wse (or stage)."
        )
        st.stop()
    default_key = f"{stage_up.name} :: {stage_wse_default}"
    wse_key = sb.selectbox(
        "WSE series (must be in the profile elevation datum)",
        wse_keys,
        index=wse_keys.index(default_key) if default_key in wse_keys else 0,
        key="w_src",
    )
    wall_label = sb.radio(
        "Left bank above the first profile point",
        ["Vertical cliff wall at the crest (use this)", "Open end (old: flag dates as truncated)"],
        key="w_wall_mode",
        help="A vertical wall adds no missing area: every point right of the crest is already integrated. "
        "It only adds wetted perimeter equal to (water level - crest) of wall.",
    )
    wall_on = wall_label.startswith("Vertical")
    crest_z = np.inf
    if wall_on:
        i_c = int(np.argmax(pz0[:6]))
        crest_x = float(
            sb.number_input(
                "Wall chainage (m)",
                value=float(px0[i_c]),
                step=0.1,
                format="%.3f",
                key="w_cx",
                help="Default = the highest of the first six profile points (the cliff crest).",
            )
        )
        crest_z = float(np.interp(crest_x, px0, pz0))
        wall_top = float(
            sb.number_input(
                "Wall top elevation (m)", value=float(np.ceil(pz0.max()) + 3), step=1.0, key="w_top"
            )
        )
        keep = px0 > crest_x + 1e-9
        px = np.concatenate([[crest_x, crest_x], px0[keep]])
        pz = np.concatenate([[wall_top, crest_z], pz0[keep]])
        sb.caption(
            f"Crest = {crest_z:.2f} m at chainage {crest_x:.2f} m. Profile points left of it are dropped."
        )

    # ------------------------------------------------------------------ calibration settings
    sb.header("5. Seasons, groups, calibration")
    with sb.expander("Season months", expanded=False):
        monsoon = st.multiselect(
            "Monsoon months", list(range(1, 13)), default=[6, 7, 8, 9], key="mo_m"
        )
        post = st.multiselect(
            "Post-monsoon months",
            [m for m in range(1, 13) if m not in monsoon],
            default=[m for m in [10, 11] if m not in monsoon],
            key="mo_p",
        )
        st.caption("All other months are Dry.")
    gm_label = sb.radio(
        "Calibrate n separately for",
        ["Season", "Flow class (gauge Q quantiles)", "One value for all dates"],
        key="g_mode",
    )
    group_mode = {"Season": "season", "Flow class (gauge Q quantiles)": "flow"}.get(gm_label, "all")
    ncls = sb.slider("Number of flow classes", 2, 4, 3, key="g_ncls") if group_mode == "flow" else 3
    objective_label = sb.radio(
        "How to pick n inside a group",
        [
            "Least squares on Q (RMSE, same as before)",
            "Equal weight to every date (geometric mean of daily n)",
            "Median of daily n",
        ],
        key="o_obj",
    )
    objective = {
        "Least squares on Q (RMSE, same as before)": "rmse",
        "Equal weight to every date (geometric mean of daily n)": "log",
    }.get(objective_label, "median")
    nb_lo, nb_hi = sb.slider(
        "Allowed range of n", 0.010, 0.150, (0.010, 0.150), step=0.001, key="o_bounds"
    )
    cal_choice = sb.radio(
        "Calibrate n using",
        ["Measured gauge Q only", "All dates (incl. rating-curve Q)"],
        key="c_mode",
    )
    cutoff = sb.date_input(
        "Last day of measured Q (used if the gauge file has no source column)",
        value=pd.Timestamp("2024-11-20"),
        key="c_cut",
    )
    view_choice = sb.radio(
        "Dates shown in graphs and statistics",
        ["All dates", "Calibration dates only", "Held-out dates only"],
        key="c_view",
    )
    gauge_tol = sb.slider("Max days between stage date and gauge day", 0, 3, 1, key="c_tol")
    min_n = sb.slider("Minimum calibration dates per group", 3, 15, 5, key="c_minn")
    nboot = sb.slider("Bootstrap draws", 200, 3000, 1000, step=100, key="c_boot")
    level = sb.slider("Confidence level", 0.80, 0.99, 0.90, step=0.01, key="c_level")
    seed = int(sb.number_input("Random seed", value=42, step=1, key="c_seed"))

    cfg = dict(
        walls=False,
        crest_z=crest_z,
        gauge_tol_days=gauge_tol,
        cal_mode="all" if cal_choice.startswith("All") else "measured",
        cutoff=cutoff,
        monsoon=monsoon,
        post=post,
        n_flow_classes=ncls,
        group_mode=group_mode,
        objective=objective,
        bounds=(nb_lo, nb_hi),
        min_n=min_n,
        nboot=nboot,
        level=level,
        seed=seed,
    )

    # ------------------------------------------------------------------ gauge table
    g = pd.DataFrame(
        {
            "date": parse_dates(gauge_df[gdate]),
            "Q_gauge": pd.to_numeric(gauge_df[gq], errors="coerce"),
        }
    )
    g["Q_source"] = gauge_df[gsrc].astype(str) if gsrc != "(none)" else np.nan
    g = (
        g.dropna(subset=["date", "Q_gauge"])
        .groupby("date", as_index=False)
        .agg({"Q_gauge": "mean", "Q_source": "first"})
    )

    wse_series = wse_sources[wse_key]
    wse_series.index = dt64(wse_series.index)
    wse_series = wse_series[~wse_series.index.duplicated()]

    profile_use = pd.DataFrame({"chainage": px, "elevation": pz})
    base, q_edges = build_base(profile_use, wse_series, g, cfg)
    if base.empty:
        st.error(
            "No dates left after matching WSE with gauge discharge. Check the date columns and the tolerance in the sidebar."
        )
        st.stop()
    present = base["group"].unique().tolist()
    group_order, group_colors = group_setup(group_mode, ncls, present)

    long, inv = build_long(base, wide, types, smin, smax, common_only)
    if long.empty:
        st.error(
            "No usable slope values after the plausibility filter. Widen the slope range or pick other slope types."
        )
        st.stop()
    view_flag = {
        "All dates": lambda d: np.ones(len(d), bool),
        "Calibration dates only": lambda d: d["is_cal"].values,
        "Held-out dates only": lambda d: ~d["is_cal"].values,
    }[view_choice]
    long["in_view"] = view_flag(long)
    L = fit_all(long, group_order, cfg)
    fit, pool, stab = summarize(L, group_order, cfg)
    LV = L[L["in_view"]].copy()
    tstyle = type_style(types)

    inv_g = L.groupby(["slope_type", "group"]).size().rename("count").reset_index()

    # ------------------------------------------------------------------ tabs
    _t = st.tabs(
        [
            "1 Data and QC",
            "2 Seasonal Manning's n",
            "2b n ranges and stage dependence",
            "3 Discharge vs gauge",
            "4 Slope and n stability",
            "5 Width: Planet vs SWOT",
            "6 Tables and export",
        ]
    )
    tabs = [_t[0], _t[1], _t[3], _t[4], _t[5], _t[6]]
    tab_n = _t[2]
    exports = {}

    # ============================ TAB 1
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dates with WSE + gauge Q", len(base))
        c2.metric("Calibration dates (measured Q)", int(base["is_cal"].sum()))
        c3.metric("Held-out dates", int((~base["is_cal"]).sum()))
        c4.metric("Dates truncated by a profile end", int(base["edge_any"].sum()))
        if wall_on and base["wall_contact"].any():
            st.info(
                f"On {int(base['wall_contact'].sum())} dates the water is above the left crest ({crest_z:.2f} m) and rests against the vertical wall. "
                "Area is complete (a vertical wall hides no extra area); the wall adds wetted perimeter. This assumes the cliff is vertical up to "
                "the water level, which the profile cannot prove: treat the highest dates as the least certain."
            )
        if base["edge_any"].any():
            st.warning(
                f"On {int(base['edge_any'].sum())} dates the water is above the first or last point of the profile with no wall to hold it. "
                "Area and width are truncated there (area under-estimated, so n comes out too small); flagged edge_left / edge_right below."
            )
        wmin, wmax = float(base["wse"].min()), float(base["wse"].max())
        if wmin < pz.min() - 3 or wmax > pz.max() + 6:
            st.error(
                f"The WSE range ({wmin:.1f} to {wmax:.1f} m) does not match the profile elevations ({pz.min():.1f} to {pz.max():.1f} m). "
                "Use a WSE series in the profile datum (sidebar section 4)."
            )
        lagc = base["gauge_lag_days"].value_counts().sort_index()
        st.caption(
            "Gauge matching (days between stage date and gauge day): "
            + ", ".join(f"{int(k)} d: {v} dates" for k, v in lagc.items())
        )
        if not base["is_cal"].all():
            st.caption(
                "Calibration dates use measured Q. Later dates use rating-curve Q; they are partly derived from stage, so they are shown "
                "as diamonds and treated as held-out unless you choose 'All dates' in the sidebar."
            )
        st.subheader("Slope types in use")
        inv_show = inv.copy()
        inv_show["median_slope_mkm"] = [1000 * wide[t].median() for t in inv_show["slope_type"]]
        inv_show.insert(1, "name used in graphs", [tl(t) for t in inv_show["slope_type"]])
        st_df(
            inv_show.rename(
                columns={
                    "dates_with_value": "dates with a value",
                    "removed_outside_range": "removed (outside plausible range)",
                    "removed_not_common": "removed (not common to all types)",
                    "dates_used": "dates used",
                }
            )
        )
        st_fig(fig_avail(inv_g, types, group_order, group_colors), "usable_dates")
        st_fig(fig_geometry(px, pz, base), "cross_section")
        st.subheader("Date table: hydraulics and matched gauge discharge")
        cols = [
            "date",
            "wse",
            "A",
            "P",
            "R",
            "B",
            "edge_left",
            "edge_right",
            "wall_contact",
            "Q_gauge",
            "Q_source",
            "gauge_lag_days",
            "is_cal",
            "season",
            "flow_class",
            "group",
        ]
        st_df(base[cols])
        exports["01_dates_hydraulics_gauge.csv"] = base[cols]

    # ============================ TAB 2
    with tabs[1]:
        st.markdown(
            f"**Grouping:** {gm_label}. **n choice:** {objective_label}. "
            f"Calibration uses {'all dates' if cfg['cal_mode'] == 'all' else 'measured-Q dates only'}; "
            f"{int(cfg['level'] * 100)}% bootstrap interval from {cfg['nboot']} resamples of the dates."
        )
        if group_mode == "flow":
            st.caption(
                "Flow-class limits (gauge Q): " + ", ".join(f"{e:.0f}" for e in q_edges) + " m3/s."
            )
        few = fit[fit["n_opt"].isna()]
        if len(few):
            st.info(
                f"{len(few)} slope-type / group combinations have fewer than {min_n} calibration dates and are not calibrated "
                "(shown as 'too few dates'). Lower the minimum in the sidebar, switch to 'All dates (incl. rating-curve Q)', "
                "or use a longer slope file with more dates."
            )
        st_fig(fig_n_bars(fit, types, tstyle, group_order), "calibrated_n_by_group")
        st_fig(fig_n_box(LV, types, tstyle, group_order), "daily_n_by_group")
        st.subheader(f"Primary slope type: {primary}")
        dP = LV[LV["slope_type"] == primary]
        st_fig(
            fig_n_time(dP, group_colors, group_order, f"Daily n through time - {tl(primary, 60)}"),
            "n_time",
        )
        xv = st.selectbox("Plot n against", list(XVARS.keys()), key="n_x")
        st_fig(
            fig_n_vs_x(
                dP,
                xv,
                group_colors,
                group_order,
                f"Does n change with {xv.split(' (')[0].lower()}? - {tl(primary, 50)}",
            ),
            "n_vs_x",
        )
        metric = st.selectbox(
            "Sensitivity metric", ["NSE", "RMSE (m3/s)", "MAPE (%)", "|PBIAS| (%)"], key="n_met"
        )
        nmap = fit[fit["slope_type"] == primary].set_index("group")["n_opt"].to_dict()
        st_fig(
            fig_n_sensitivity(
                L[L["slope_type"] == primary],
                group_order,
                group_colors,
                nmap,
                metric,
                np.arange(0.015, 0.1201, 0.001),
            ),
            "n_sensitivity",
        )
        st.subheader("Seasonal n summary (all slope types)")
        sumcols = [
            "slope_type",
            "group",
            "N_calibration",
            "n_text",
            "n_daily_median",
            "n_daily_p10",
            "n_daily_p90",
            "n_daily_cv_pct",
            "n_single",
        ]
        st_df(
            fit[[c for c in sumcols if c in fit.columns]].rename(
                columns={"n_text": "calibrated n (CI)", "n_single": "single n (all dates)"}
            )
        )

    # ============================ TAB 2b  (stage dependence and ranges)
    with tab_n:
        st.markdown(
            "**n is not one number.** Each date has its own n_daily, the value that makes Manning match the gauge that day. "
            "Here n is given as a **range per season** (P10 to P90 and min to max) and as an **equation of stage**, so a discharge can use "
            "an n that fits the water level instead of a fixed seasonal value. The fit uses calibration dates only."
        )
        dA = L[L["slope_type"] == primary].sort_values("date").reset_index(drop=True)
        dA["depth"] = dA["wse"] - float(np.nanmin(pz0))
        c1, c2, c3, c4 = st.columns([2, 1, 1.4, 1])
        xlab_s = c1.selectbox("Stage variable", list(STAGE_OPTS.keys()), key="sn_x")
        xcol_s = STAGE_OPTS[xlab_s]
        lvl_pi = c2.slider("Prediction band", 0.50, 0.99, 0.90, 0.01, key="sn_lvl")
        form_lab = c3.radio(
            "Model used below", ["Power law  n = a x^b", "Linear  n = a + b x"], key="sn_form"
        )
        form_key = "power" if form_lab.startswith("Power") else "linear"
        nbins = c4.slider("Stage classes", 3, 6, 4, key="sn_bins")
        cal_ = dA["is_cal"].values
        f_pow = fit_stage(dA.loc[cal_, xcol_s], dA.loc[cal_, "n_daily"], "power")
        f_lin = fit_stage(dA.loc[cal_, xcol_s], dA.loc[cal_, "n_daily"], "linear")
        xn = STAGE_SHORT[xcol_s]
        if f_pow is None and f_lin is None:
            st.info("Not enough calibration dates for a stage equation (needs 4 or more).")
        else:
            m1, m2 = st.columns(2)
            for col, f, nm in [(m1, f_pow, "Power law"), (m2, f_lin, "Linear")]:
                with col:
                    st.markdown(f"**{nm}** (x = {xlab_s})")
                    if f is None:
                        st.write("not available")
                    else:
                        st.code(eq_text(f, xn), language=None)
                        st.caption(
                            f"R2 = {f['r2']:.3f}, p = {f['p']:.3g}, N = {f['N']} calibration dates, n error (RMSE) = {f['n_rmse']:.4f}. "
                            + (
                                "A significant p means n really changes with stage."
                                if f["p"] < 0.05
                                else "Not significant: a constant n is not rejected."
                            )
                        )
        st_fig(
            fig_stage_n(
                dA[dA["in_view"]], xcol_s, xlab_s, f_pow, f_lin, group_order, group_colors, lvl_pi
            ),
            "n_vs_stage_regression",
        )
        f_use = f_pow if form_key == "power" else f_lin
        st_fig(
            fig_n_stage_time(dA[dA["in_view"]], xcol_s, f_use, lvl_pi, group_order, group_colors),
            "n_stage_time",
        )

        st.subheader("Range of n in each group")
        nopt_map = fit[fit["slope_type"] == primary].set_index("group")["n_opt"].to_dict()
        rng_tbl = season_ranges(
            dA[dA["in_view"]], group_order, xcol_s, f_use, (nb_lo, nb_hi), nopt_map
        )
        st_fig(fig_n_ranges(rng_tbl, group_colors), "n_range_by_group")
        st_df(rng_tbl)
        st.caption(
            "Quote n as P10-P90 for the season, or as the stage equation. 'n from stage model' columns give the n the equation predicts "
            "at the lowest and highest stage seen in that group."
        )
        sbin = stage_bins(dA[dA["in_view"]], xcol_s, nbins)
        st.subheader("Range of n by stage class")
        st_df(sbin)

        st.subheader("Does a stage-dependent n predict discharge better?")
        f_s, n_hat, q_st, q_loo = stage_q(dA, xcol_s, form_key, (nb_lo, nb_hi))
        if f_s is None:
            st.info("Stage model could not be fitted with the current selections.")
        else:
            dA["n_stage"], dA["Q_stage"], dA["Q_loo_stage"] = n_hat, q_st, q_loo
            dv = dA[dA["in_view"]]
            items = [
                dict(
                    label=lab,
                    x=dv["Q_gauge"].values,
                    y=dv[col].values,
                    color=colr,
                    symbol=sym,
                    text=_hover_date(dv).values,
                )
                for lab, col, colr, sym in [
                    ("Single n", "Q_single", CAT[0], "circle"),
                    ("Seasonal n", "Q_season", CAT[1], "square"),
                    (f"Stage-dependent n ({form_key})", "Q_stage", CAT[2], "diamond"),
                ]
            ]
            st_fig(
                fig_reg_multi(
                    items,
                    f"Manning discharge vs gauge with linear regression - {tl(primary, 50)}",
                    "Gauge discharge (m3/s)",
                    "Manning discharge (m3/s)",
                    h=560,
                ),
                "models_vs_gauge_regression",
            )
            rows = []
            for lab, col, lcol in [
                ("Single n", "Q_single", "Q_loo_single"),
                ("Seasonal n", "Q_season", "Q_loo_season"),
                ("Stage-dependent n", "Q_stage", "Q_loo_stage"),
            ]:
                dcom = dv.dropna(subset=["Q_single", "Q_season", "Q_stage"])
                for sub_lab, sub in [
                    ("common dates (all 3 models)", dcom),
                    ("dates in view", dv),
                    ("held-out dates only", dv[~dv["is_cal"]]),
                    ("leave-one-out on calibration dates", dA[dA["is_cal"]]),
                ]:
                    yc = lcol if sub_lab.startswith("leave") else col
                    mm = gof(sub["Q_gauge"].values, sub[yc].values)
                    rows.append(
                        dict(
                            model=lab,
                            evaluated_on=sub_lab,
                            N=mm["N"],
                            NSE=mm["NSE"],
                            KGE=mm["KGE"],
                            R2=mm["R2"],
                            RMSE=mm["RMSE"],
                            MAE=mm["MAE"],
                            MAPE_pct=mm["MAPE_pct"],
                            PBIAS_pct=mm["PBIAS_pct"],
                        )
                    )
            mt = pd.DataFrame(rows)
            st_df(mt)
            st.caption(
                "Judge the models on the leave-one-out rows: they use measured Q and never see the date they predict. Held-out rows use "
                "rating-curve Q that is itself built from stage, so a stage-dependent n scores partly by circularity there. "
                "Seasonal n is missing where a group has too few measured dates (usually Dry), so compare models on the common-dates rows. Seasonal n has more parameters than single n, stage-dependent n has two; with few dates, differences of a few "
                "hundredths in NSE are within noise."
            )
            exports["10_n_range_by_group.csv"] = rng_tbl
            exports["11_n_range_by_stage_class.csv"] = sbin
            exports["12_stage_dependent_n_model_comparison.csv"] = mt
            exports["13_stage_dependent_n_daily.csv"] = dA[
                [
                    "date",
                    "group",
                    "is_cal",
                    "wse",
                    "depth",
                    "R",
                    "S_mkm",
                    "Q_gauge",
                    "n_daily",
                    "n_stage",
                    "Q_single",
                    "Q_season",
                    "Q_stage",
                ]
            ]

    # ============================ TAB 3
    with tabs[2]:
        st.caption(
            "Circles = calibration dates (measured Q). Diamonds = held-out dates (rating-curve Q). "
            "Group n is fitted only on calibration dates, so diamonds are a fair test."
        )
        mdl = st.radio(
            "Which discharge to plot",
            ["Group n (seasonal)", "Single n (all dates)"],
            horizontal=True,
            key="q_model",
        )
        ycol = "Q_season" if mdl.startswith("Group") else "Q_single"
        band = {
            "Calibration interval of n": "ci",
            "Spread of daily n (P10-P90)": "spread",
            "No band": "none",
        }[
            st.radio(
                "Uncertainty bars",
                ["Calibration interval of n", "Spread of daily n (P10-P90)", "No band"],
                horizontal=True,
                key="q_band",
            )
        ]
        if ycol == "Q_single":
            band = "none"
        dQ = LV[LV["slope_type"] == primary]
        st_fig(
            fig_q_time(
                dQ,
                ycol,
                band,
                group_colors,
                group_order,
                f"Gauge vs Manning discharge - {tl(primary, 60)}",
            ),
            "q_time",
        )
        lg = st.checkbox("Log axes for the scatter", value=False, key="q_log")
        st_fig(
            fig_obs_sim(
                dQ,
                ycol,
                group_colors,
                group_order,
                f"Gauge vs Manning discharge - {tl(primary, 60)}",
                log=lg,
            ),
            "q_scatter",
        )
        items = []
        for t in types:
            dt_ = LV[(LV["slope_type"] == t) & LV[ycol].notna()]
            items.append(
                dict(
                    label=tl(t, 40),
                    x=dt_["Q_gauge"].values,
                    y=dt_[ycol].values,
                    color=tstyle[t]["color"],
                    symbol=tstyle[t]["symbol"],
                    text=_hover_date(dt_).values,
                )
            )
        st_fig(
            fig_reg_multi(
                items,
                "All slope types: Manning vs gauge discharge, with linear regression equations",
                "Gauge discharge (m3/s)",
                "Manning discharge (m3/s)",
                h=560,
            ),
            "slope_types_vs_gauge_regression",
        )
        pm = st.selectbox(
            "Compare single-n vs group-n on",
            ["NSE", "RMSE", "MAE", "KGE", "R2", "MAPE_pct", "PBIAS_pct", "LOO_NSE", "LOO_RMSE"],
            key="q_pm",
        )
        st_fig(fig_pooled(pool, pm, types), "single_vs_group")
        st_fig(fig_relerr_box(LV, ycol, types, tstyle, group_order), "relative_error")
        st.subheader("Statistics by slope type and group (group-n discharge)")
        mcols = [
            "slope_type",
            "group",
            "N_in_view",
            "n_opt",
            "N_calibration",
            "MSE",
            "RMSE",
            "MAE",
            "NSE",
            "KGE",
            "R2",
            "PBIAS_pct",
            "MAPE_pct",
            "bias_ratio",
            "LOO_N",
            "LOO_RMSE",
            "LOO_NSE",
        ]
        st_df(fit[[c for c in mcols if c in fit.columns]])
        st.subheader("Pooled statistics: single river-wide n vs group n")
        st_df(pool)
        st.caption(
            "PBIAS follows the original sign: + means Manning under-estimates the gauge. LOO = leave-one-out on calibration dates "
            "(n is refitted without that date), the honest measure of how well a seasonal n generalises."
        )
        st.subheader(f"Discharge table - {primary}")
        qt = dQ[
            [
                "date",
                "group",
                "is_cal",
                "wse",
                "S_mkm",
                "Q_gauge",
                "Q_single",
                "Q_season",
                "Q_ci_lo",
                "Q_ci_hi",
                "Q_spread_lo",
                "Q_spread_hi",
                "n_daily",
                "n_group",
                "n_single",
            ]
        ].copy()
        qt["error_pct_group_n"] = 100 * (qt["Q_season"] - qt["Q_gauge"]) / qt["Q_gauge"]
        st_df(qt)
        exports["04_discharge_primary_slope.csv"] = qt
        with st.expander("Discharge for a grid of fixed n values (as in the original app)"):
            g0, g1, g2 = st.columns(3)
            n0 = g0.number_input("n from", value=0.030, step=0.005, format="%.3f", key="ng_a")
            n1 = g1.number_input("n to", value=0.075, step=0.005, format="%.3f", key="ng_b")
            ns = g2.number_input(
                "step", value=0.005, step=0.001, format="%.3f", min_value=0.001, key="ng_c"
            )
            grid = np.round(np.arange(n0, n1 + 1e-9, ns), 4)
            tbl = dQ[["date", "group", "wse", "S_mkm", "Q_gauge"]].copy()
            for nv in grid:
                tbl[f"Q_n_{nv:.3f}"] = dQ["k"].values / nv
            for nv in grid:
                tbl[f"Diff_n_{nv:.3f}"] = tbl[f"Q_n_{nv:.3f}"] - tbl["Q_gauge"]
            st_df(tbl)
            exports["05_discharge_fixed_n_grid_primary.csv"] = tbl

    # ============================ TAB 4
    with tabs[3]:
        st.caption("Slope is in m/km (= 1000 x m/m). CV = standard deviation / mean.")
        st_fig(fig_slope_time(LV, types, tstyle), "slope_time")
        st_fig(fig_slope_box(LV, types, tstyle, group_order), "slope_box")
        st.subheader(f"Slope, n and K = n / sqrt(S) - {primary}")
        st_fig(fig_cv_bars(fit, primary, group_order), "cv_bars")
        st_fig(fig_stab(stab, primary, group_order), "stab_decomp")
        st.caption(
            "ln(n) = ln(K) + 0.5 ln(S) exactly. K uses only geometry and gauge discharge, so the 'slope part' is how much of the "
            "date-to-date movement of n is simply slope noise. If the slope part is large and uncorrelated with K, "
            "a smoother slope (longer reach, bin medians) will stabilise n."
        )
        c1, c2 = st.columns(2)
        with c1:
            st_fig(fig_K(LV, primary, group_colors, group_order), "K_ratio")
        with c2:
            st_fig(
                fig_n_vs_S(LV[LV["slope_type"] == primary], group_colors, group_order), "n_vs_slope"
            )
        st_fig(fig_S_vs_Q(LV[LV["slope_type"] == primary], group_colors, group_order), "slope_vs_Q")
        st_fig(fig_corr(LV, types), "slope_agreement")
        if len(types) >= 2:
            p1, p2 = st.columns(2)
            tx = p1.selectbox("Slope type on the x axis", types, index=0, key="sp_x")
            ty = p2.selectbox("Slope type on the y axis", types, index=1, key="sp_y")
            piv = LV.pivot_table(
                index="date", columns="slope_type", values="S_mkm", aggfunc="median"
            )
            if tx in piv.columns and ty in piv.columns and tx != ty:
                both = piv[[tx, ty]].dropna()
                st_fig(
                    fig_reg_multi(
                        [
                            dict(
                                label=f"{tl(ty, 28)} vs {tl(tx, 28)}",
                                x=both[tx].values,
                                y=both[ty].values,
                                color=CAT[0],
                                text=both.index.strftime("%Y-%m-%d").values,
                            )
                        ],
                        "Slope vs slope on common dates (m/km), linear regression",
                        f"{tl(tx, 40)} (m/km)",
                        f"{tl(ty, 40)} (m/km)",
                        h=520,
                    ),
                    "slope_pair_regression",
                )
        st.subheader("Stability statistics (slope, n, K)")
        scols = [
            "slope_type",
            "group",
            "N_in_view",
            "slope_median_mkm",
            "slope_mean_mkm",
            "slope_sd_mkm",
            "slope_cv_pct",
            "slope_min_mkm",
            "slope_max_mkm",
            "n_daily_median",
            "n_daily_mean",
            "n_daily_sd",
            "n_daily_cv_pct",
            "n_daily_iqr_over_median",
            "n_daily_min",
            "n_daily_max",
            "K_median",
            "K_cv_pct",
        ]
        st_df(fit[[c for c in scols if c in fit.columns]])
        st.subheader("Where does the variability of n come from?")
        st_df(stab)
        exports["06_stability_statistics.csv"] = fit[[c for c in scols if c in fit.columns]]
        exports["07_n_variability_decomposition.csv"] = stab

    # ============================ TAB 5
    with tabs[4]:
        st.markdown(
            "**SWOT-WSE width** = top width of the cross-section at the SWOT water level used above. It is compared with the "
            "PlanetScope width and with the SWOT node-product width. Each comparison uses its own dates "
            "(nearest date within the tolerance below). Groups here are always seasons."
        )
        u1, u2 = st.columns(2)
        with u1:
            pl_up = st.file_uploader(
                "PlanetScope width CSV (date, width)", type=["csv"], key="up_planet"
            )
        with u2:
            nd_up = st.file_uploader(
                "SWOT node width CSV (date, width)", type=["csv"], key="up_node"
            )
        s1, s2 = st.columns(2)
        tol_w = s1.slider("Max days between the two widths being compared", 0, 7, 1, key="w_tol")
        delta = s2.slider(
            "Allowed SWOT WSE error (m) for the reliability band",
            0.05,
            1.0,
            0.25,
            step=0.05,
            key="w_delta",
        )

        wgroups = [g for g in ["Monsoon", "Post-monsoon", "Dry"]]
        wcolors = dict(SEASON_COLORS)
        gridw, Bw = width_curve(px, pz)
        sw = (
            base[["date", "wse", "B", "edge_any", "season"]]
            .rename(columns={"B": "swot_wse_width_m", "season": "group"})
            .copy()
        )
        sw["date"] = dt64(sw["date"])
        sw["B_lo"] = np.interp(sw["wse"] - delta, gridw, Bw)
        sw["B_hi"] = np.interp(sw["wse"] + delta, gridw, Bw)

        def attach(up, label, key):
            if up is None:
                return None
            raw = read_csv_bytes(up.getvalue())
            with st.expander(f"{label}: column mapping", expanded=False):
                dc = st.selectbox(
                    "Date column",
                    list(raw.columns),
                    index=list(raw.columns).index(guess_date_col(list(raw.columns))),
                    key=f"{key}_d",
                )
                numc = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and c != dc]
                if not numc:
                    st.error("No numeric width column found in this file.")
                    return None
                pref = ["wetted_width_m", "width_m", "swot_node_width_m", "node_width_m", "width"]
                dflt = next((p for p in pref if p in numc), None) or next(
                    (c for c in numc if "width" in c.lower()), numc[0]
                )
                wc = st.selectbox("Width column", numc, index=numc.index(dflt), key=f"{key}_w")
                stc = [c for c in raw.columns if str(c).lower() == "status"]
                keep = raw
                if stc:
                    vals = sorted(raw[stc[0]].dropna().astype(str).unique())
                    okv = st.multiselect(
                        "Keep rows where status is",
                        vals,
                        default=[v for v in vals if v.lower() == "ok"] or vals,
                        key=f"{key}_st",
                    )
                    keep = raw[raw[stc[0]].astype(str).isin(okv)]
                loc = next((c for c in numc if c.lower() in ("width_lo_m", "planet_lo_m")), None)
                hic = next((c for c in numc if c.lower() in ("width_hi_m", "planet_hi_m")), None)
            t = pd.DataFrame(
                {"date": parse_dates(keep[dc]), "w": pd.to_numeric(keep[wc], errors="coerce")}
            )
            if loc and hic:
                t["lo"] = pd.to_numeric(keep[loc], errors="coerce")
                t["hi"] = pd.to_numeric(keep[hic], errors="coerce")
            t = t.dropna(subset=["date", "w"])
            t = t[t["w"] > 0].groupby("date", as_index=False).median()
            t["date"] = dt64(t["date"])
            return t

        planet_t = attach(pl_up, "PlanetScope", "pl")
        node_t = attach(nd_up, "SWOT node", "nd")

        def seasonize(df):
            df = df.copy()
            df["group"] = [season_of(m, cfg["monsoon"], cfg["post"]) for m in df["date"].dt.month]
            return df

        def match(left, right, rename, extra=None):
            """Nearest right row (within tolerance) for every left row."""
            if left is None or right is None or left.empty or right.empty:
                return pd.DataFrame()
            r = right.rename(columns={"date": "r_date", **rename}).sort_values("r_date")
            m = pd.merge_asof(
                left.sort_values("date"),
                r,
                left_on="date",
                right_on="r_date",
                direction="nearest",
                tolerance=pd.Timedelta(days=int(tol_w)),
            )
            m["lag_days"] = (m["date"] - m["r_date"]).dt.days
            return m

        # 1) SWOT-WSE vs Planet
        m1 = match(sw, planet_t, {"w": "planet_width_m", "lo": "planet_lo_m", "hi": "planet_hi_m"})
        if not m1.empty:
            m1["wse_needed_for_planet_m"] = wse_for_width(gridw, Bw, m1["planet_width_m"].values)
            m1["wse_offset_m"] = m1["wse_needed_for_planet_m"] - m1["wse"]
            m1["swot_minus_planet_m"] = m1["swot_wse_width_m"] - m1["planet_width_m"]
            m1["in_band"] = (m1["planet_width_m"] >= m1["B_lo"]) & (
                m1["planet_width_m"] <= m1["B_hi"]
            )
        # 2) SWOT node vs Planet (node dates)
        nl = (
            seasonize(node_t.rename(columns={"w": "node_width_m"})[["date", "node_width_m"]])
            if node_t is not None
            else None
        )
        m2 = match(nl, planet_t, {"w": "planet_width_m", "lo": "planet_lo_m", "hi": "planet_hi_m"})
        if not m2.empty:
            m2["node_minus_planet_m"] = m2["node_width_m"] - m2["planet_width_m"]
        # 3) SWOT-WSE vs SWOT node (SWOT-WSE dates)
        m3 = match(sw, node_t, {"w": "node_width_m"})
        if not m3.empty:
            m3["swotwse_minus_node_m"] = m3["swot_wse_width_m"] - m3["node_width_m"]

        if planet_t is None and node_t is None:
            st.info(
                "Upload a PlanetScope width CSV and/or a SWOT node width CSV to compare. The SWOT-WSE width series is already shown below."
            )

        rows = []
        for name, frame, a_, b_ in [
            ("SWOT-WSE width vs Planet", m1, "planet_width_m", "swot_wse_width_m"),
            ("SWOT node width vs Planet", m2, "planet_width_m", "node_width_m"),
            ("SWOT-WSE width vs SWOT node width", m3, "node_width_m", "swot_wse_width_m"),
        ]:
            if frame is None or frame.empty or a_ not in frame or b_ not in frame:
                continue
            for grp in ["All dates"] + wgroups:
                d = frame if grp == "All dates" else frame[frame["group"] == grp]
                if d[[a_, b_]].dropna().shape[0] == 0:
                    continue
                rows.append(dict(comparison=name, group=grp, **pair_stats(d[a_], d[b_])))
        wstats = pd.DataFrame(rows)
        if len(wstats):
            st.subheader("Agreement statistics")
            st.caption(
                "bias = SWOT width minus the reference. Reference is Planet in the first two comparisons and the node width in the third."
            )
            st_df(wstats)
            exports["08_width_agreement_stats.csv"] = wstats
        if not m1.empty and m1["planet_width_m"].notna().any():
            cov = m1.dropna(subset=["planet_width_m"])
            off = cov["wse_offset_m"].dropna()
            rel = []
            for grp in ["All dates"] + wgroups:
                d = cov if grp == "All dates" else cov[cov["group"] == grp]
                if len(d) == 0:
                    continue
                o = d["wse_offset_m"].dropna()
                rel.append(
                    dict(
                        group=grp,
                        matched_dates=len(d),
                        pct_planet_inside_band=100 * d["in_band"].mean(),
                        median_wse_offset_m=o.median() if len(o) else np.nan,
                        median_abs_offset_m=o.abs().median() if len(o) else np.nan,
                        pct_offset_within_allowance=(
                            100 * (o.abs() <= delta).mean() if len(o) else np.nan
                        ),
                        pct_profile_edge_reached=100 * d["edge_any"].mean(),
                    )
                )
            st.subheader(
                f"How reliable is the SWOT-WSE width? (allowed WSE error = +/-{delta:.2f} m)"
            )
            st_df(pd.DataFrame(rel))
            exports["10_width_reliability_summary.csv"] = pd.DataFrame(rel)
            st.caption(
                "'WSE offset' is the change of water level that would make the profile width equal the Planet width. "
                "If it is mostly inside the WSE allowance, SWOT water level and Planet width agree through the cross-section."
            )

        others = [
            (planet_t, "w", "Planet width", CAT[1], "solid"),
            (node_t, "w", "SWOT node width", CAT[2], "dash"),
        ]
        st_fig(fig_width_time(sw, others, True), "width_time")
        c1, c2 = st.columns(2)
        with c1:
            st_fig(
                (
                    fig_width_scatter(
                        m1,
                        "planet_width_m",
                        "swot_wse_width_m",
                        "Planet width",
                        "SWOT-WSE width",
                        wcolors,
                        wgroups,
                        "SWOT-WSE width vs Planet width",
                    )
                    if not m1.empty
                    else None
                ),
                "w_scatter_swotwse_planet",
            )
        with c2:
            st_fig(
                (
                    fig_bland(
                        m1,
                        "planet_width_m",
                        "swot_wse_width_m",
                        "Planet width",
                        "SWOT-WSE width",
                        wcolors,
                        wgroups,
                        "Bland-Altman: SWOT-WSE vs Planet",
                    )
                    if not m1.empty
                    else None
                ),
                "w_bland_swotwse_planet",
            )
        c3, c4 = st.columns(2)
        with c3:
            st_fig(
                (
                    fig_width_scatter(
                        m2,
                        "planet_width_m",
                        "node_width_m",
                        "Planet width",
                        "SWOT node width",
                        wcolors,
                        wgroups,
                        "SWOT node width vs Planet width",
                    )
                    if not m2.empty
                    else None
                ),
                "w_scatter_node_planet",
            )
        with c4:
            st_fig(
                (
                    fig_bland(
                        m2,
                        "planet_width_m",
                        "node_width_m",
                        "Planet width",
                        "SWOT node width",
                        wcolors,
                        wgroups,
                        "Bland-Altman: SWOT node vs Planet",
                    )
                    if not m2.empty
                    else None
                ),
                "w_bland_node_planet",
            )
        c5, c6 = st.columns(2)
        with c5:
            st_fig(
                (
                    fig_width_scatter(
                        m3,
                        "node_width_m",
                        "swot_wse_width_m",
                        "SWOT node width",
                        "SWOT-WSE width",
                        wcolors,
                        wgroups,
                        "SWOT-WSE width vs SWOT node width",
                    )
                    if not m3.empty
                    else None
                ),
                "w_scatter_swotwse_node",
            )
        with c6:
            st_fig(
                fig_offset_box(m1, wcolors, wgroups, delta) if not m1.empty else None, "wse_offset"
            )
        st_fig(fig_width_err_vs_wse(m1, wcolors, wgroups) if not m1.empty else None, "w_err_vs_wse")
        st.caption(
            "Open circles: the water level was above a profile end, so the profile width is truncated. Planet width is measured along "
            "the transect line, and the profile cannot be wider than its own length, so very wet dates saturate. "
            "Planet pixels are 3 m, so thresholding adds an uncertainty of a few pixels on each bank."
        )
        st.subheader("Width tables")
        w1c = [
            "date",
            "group",
            "wse",
            "swot_wse_width_m",
            "B_lo",
            "B_hi",
            "edge_any",
            "r_date",
            "lag_days",
            "planet_width_m",
            "planet_lo_m",
            "planet_hi_m",
            "wse_needed_for_planet_m",
            "wse_offset_m",
            "swot_minus_planet_m",
            "in_band",
        ]
        if not m1.empty:
            st.markdown("**SWOT-WSE width vs Planet**")
            st_df(m1[[c for c in w1c if c in m1.columns]])
            exports["09a_width_swotwse_vs_planet.csv"] = m1[[c for c in w1c if c in m1.columns]]
        if not m2.empty:
            st.markdown("**SWOT node width vs Planet**")
            c2c = [
                "date",
                "group",
                "node_width_m",
                "r_date",
                "lag_days",
                "planet_width_m",
                "node_minus_planet_m",
            ]
            st_df(m2[[c for c in c2c if c in m2.columns]])
            exports["09b_width_node_vs_planet.csv"] = m2[[c for c in c2c if c in m2.columns]]
        if not m3.empty:
            st.markdown("**SWOT-WSE width vs SWOT node width**")
            c3c = [
                "date",
                "group",
                "wse",
                "swot_wse_width_m",
                "r_date",
                "lag_days",
                "node_width_m",
                "swotwse_minus_node_m",
            ]
            st_df(m3[[c for c in c3c if c in m3.columns]])
            exports["09c_width_swotwse_vs_node.csv"] = m3[[c for c in c3c if c in m3.columns]]

    # ============================ TAB 6
    with tabs[5]:
        st.subheader("Downloads")
        exports["02_all_rows_by_slope_type.csv"] = L
        exports["03_seasonal_n_and_statistics.csv"] = fit
        exports["03b_single_vs_group_pooled_statistics.csv"] = pool
        for name, df in sorted(exports.items()):
            c1, c2 = st.columns([3, 1])
            c1.write(f"**{name}**  ({len(df)} rows)")
            with c2:
                st_download(df, "Download", name)
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, df in exports.items():
                zf.writestr(name, df.to_csv(index=False))
        st.download_button(
            "Download everything (ZIP)",
            zbuf.getvalue(),
            file_name="manning_seasonal_results.zip",
            mime="application/zip",
            key=nk("zip"),
        )
        st.subheader("High-resolution figure pack")
        st.caption(
            "Every graph in the app is also available one by one with the camera icon (settings in the sidebar). "
            "Here you can build a ZIP of all graphs at once. HTML keeps them interactive; PNG, SVG and PDF need the kaleido package "
            "(pip install -U kaleido) and Chrome on this computer."
        )
        pk1, pk2, pk3 = st.columns([2, 1, 1])
        fmts = pk1.multiselect(
            "Formats", ["html", "png", "svg", "pdf"], default=["html", "png"], key="pk_fmt"
        )
        pk_scale = pk2.slider("PNG scale", 1, 8, 4, key="pk_scale")
        pk_w = pk3.number_input("Width (px)", 800, 4000, 1600, step=100, key="pk_w")
        if st.button(f"Build figure pack ({len(FIGS)} graphs)", key="pk_go"):
            buf, errs, prog = io.BytesIO(), [], st.progress(0.0)
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for i, (nm, fg) in enumerate(FIGS.items()):
                    if "html" in fmts:
                        zf.writestr(
                            f"{nm}.html", fg.to_html(include_plotlyjs="cdn", full_html=True)
                        )
                    for ft in [f for f in fmts if f != "html"]:
                        try:
                            zf.writestr(
                                f"{nm}.{ft}",
                                fg.to_image(
                                    format=ft,
                                    width=int(pk_w),
                                    height=int(fg.layout.height or 520),
                                    scale=pk_scale,
                                ),
                            )
                        except Exception as e:
                            errs.append(f"{nm}.{ft}: {str(e)[:120]}")
                            break
                    prog.progress((i + 1) / max(1, len(FIGS)))
            st.session_state["pack_bytes"] = buf.getvalue()
            if errs:
                st.warning(
                    "Some files could not be rendered (is kaleido installed?): "
                    + "; ".join(errs[:3])
                )
        if st.session_state.get("pack_bytes"):
            st.download_button(
                "Download figure pack (ZIP)",
                st.session_state["pack_bytes"],
                file_name="manning_figures.zip",
                mime="application/zip",
                key=nk("packdl"),
            )
        with st.expander("Definitions and method"):
            st.markdown("""
- **Manning**: Q = (1/n) A R^(2/3) S^(1/2). A, P, R and top width B come from slicing the profile at the SWOT WSE.
- **k** = A R^(2/3) S^(1/2), so Q_sim = k / n for any n.
- **Daily n** = k / Q_gauge: the n that makes Manning equal the gauge on that date.
- **K** = n_daily / sqrt(S) = A R^(2/3) / Q_gauge. It uses no slope. ln(n) = ln(K) + 0.5 ln(S).
- **Group n**: the value of n that best fits the calibration dates of a group. Choices: least squares on Q (exact closed form, dominated by
  high-flow dates), geometric mean of daily n (every date counts equally), or the median daily n.
- **Interval**: bootstrap, resampling the group's calibration dates with replacement.
- **Leave-one-out**: for each calibration date, n is refitted without it and used to predict that date.
- **Range of n**: P10 to P90 of daily n inside a group (80% of dates fall in it); min to max is the full spread.
- **Stage-dependent n**: n = a x^b (or a + b x) fitted to daily n of the calibration dates, with x = depth above the deepest point, WSE, R or Q.
  The shaded band is the prediction interval for one new date. Leave-one-out refits it without each date.
- **Vertical wall**: for a cliff beyond the first profile point the area is already complete; only wetted perimeter is added.
- **Single n**: one n for all calibration dates of a slope type; the baseline that group n has to beat.
- **Calibration vs held-out**: dates with measured Q are used to fit n; dates with rating-curve Q are only used to test it
  (unless you switch the sidebar to 'All dates').
- **Width**: SWOT-WSE width is the profile top width at the SWOT WSE. The 'WSE offset' is the change of WSE that would make that width
  equal the Planet width; it is compared with the WSE error you allow in the sidebar.
""")


if __name__ == "__main__":
    main()
