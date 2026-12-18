# Finance-society-escp
Finance society Escp
# ## 1 · Settings

# %%
import os, json, hashlib, shutil, datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Trade ----------
INSTRUMENT  = "5Y"     # "5Y" or "10Y"
INSTRUMENTS = {"5Y": ("DGS5", "DFII5", 5.0), "10Y": ("DGS10", "DFII10", 10.0)}   # yield, real yield, maturity
SERIES, REAL_SERIES, MATURITY_Y = INSTRUMENTS[INSTRUMENT]
ENTRY_YIELD = None     # None = latest close; or a number such as 4.80
TARGET_BP   = 50       # take profit when the yield closes this many bp below entry (e.g. 4.80% -> 4.30%)
STOP_BP     = 50       # stop when the yield closes this many bp above entry (e.g. 4.80% -> 5.30%)
HORIZON_Y   = 1.0      # maximum holding period in years

# Fed's December 2026 dot plot: median fed funds rate at the end of each year, and the longer-run rate
FED_DOTS = {2026: 4.1, 2027: 4.6, 2028: 4.1, 2029: 3.6, "Longer run": 3.4}

# ---------- History ----------
HIST_START = "1962-01-01"   # first year of FRED's daily 5Y and 10Y series
BAND_BP    = 25             # compare with start dates where the yield was within ±25bp of the entry yield

# ---------- Monte Carlo ----------
MC_CAL_START = "1990-01-01"   # daily yield changes used to build the simulated paths
MC_PATHS     = 100_000
MC_BLOCK_D   = 21             # resample in blocks of 21 trading days (about one month) to keep volatility clusters
MC_SCENARIOS = {              # name: (drift in bp per year, volatility multiplier)
    "No yield trend":                (0,   1.0),
    "Yields fall 50bp/yr (thesis)":  (-50, 1.0),
    "Yields rise 50bp/yr":           (50,  1.0),
    "Double volatility":             (0,   2.0),
}
SENS_DRIFTS = list(range(-150, 151, 25))   # sensitivity: drift in bp per year
SENS_PATHS  = 20_000
SEED        = 20261218

# ---------- Files ----------
AS_OF        = None       # None = latest data; or a date such as "2026-12-17" to freeze the sample
DATA_DIR, RESULTS_DIR, REF_DIR = "data", "results", "reference"
REFRESH_DATA = False      # False: reuse the CSVs in data/ so reruns give the same numbers
FRED_SERIES = {
    "DGS2":     "2-year Treasury yield, constant maturity (daily, %, from 1976)",
    "DGS3":     "3-year Treasury yield, constant maturity (daily, %)",
    "DGS5":     "5-year Treasury yield, constant maturity (daily, %)",
    "DGS10":    "10-year Treasury yield, constant maturity (daily, %)",
    "DTB3":     "3-month Treasury bill rate (daily, %, discount basis)",
    "DFII5":    "5-year TIPS real yield (daily, %, from 2003)",
    "DFII10":   "10-year TIPS real yield (daily, %, from 2003)",
    "FEDFUNDS": "Effective federal funds rate (monthly, %)",
}

# ---------- Chart style ----------
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})
for d in (DATA_DIR, RESULTS_DIR, REF_DIR):
    os.makedirs(d, exist_ok=True)

try:
    get_ipython                      # running inside Jupyter or Colab
except NameError:                    # plain Python: print tables, save charts without opening windows
    plt.switch_backend("Agg")
    from pandas.io.formats.style import Styler
    def display(obj):
        print(obj.to_string() if isinstance(obj, Styler) else obj, "\n")

# %% [markdown]
# ## 2 · Data (FRED)

# %%
src_file = os.path.join(DATA_DIR, "data_sources.json")
sources = json.load(open(src_file)) if os.path.exists(src_file) else {}

def load_fred(series):
    path = os.path.join(DATA_DIR, f"{series}.csv")
    if os.path.exists(path) and not REFRESH_DATA:
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        df = pd.read_csv(url)
        df.columns = ["date", series]
        s = pd.Series(pd.to_numeric(df[series], errors="coerce").values,
                      index=pd.to_datetime(df["date"]), name=series)
        s.index.name = "date"
        s.to_csv(path)
        sources[series] = {"description": FRED_SERIES[series], "url": url,
                           "downloaded": dt.date.today().isoformat()}
    s = pd.to_numeric(s, errors="coerce").dropna()
    if AS_OF:
        s = s[s.index <= pd.Timestamp(AS_OF)]
    return s

raw = {k: load_fred(k) for k in FRED_SERIES}
json.dump(sources, open(src_file, "w"), indent=2)

yld, bill = raw[SERIES] / 100, raw["DTB3"] / 100
y0 = (ENTRY_YIELD / 100) if ENTRY_YIELD is not None else float(yld.iloc[-1])
H_DAYS = int(round(252 * HORIZON_Y))
TGT, STP = TARGET_BP / 1e4, STOP_BP / 1e4
cash_now = float(bill.iloc[-1])

display(pd.DataFrame({
    "first": {k: v.index.min().date() for k, v in raw.items()},
    "last":  {k: v.index.max().date() for k, v in raw.items()},
    "rows":  {k: len(v) for k, v in raw.items()},
    "latest value (%)": {k: round(float(v.iloc[-1]), 2) for k, v in raw.items()},
}))

# %% [markdown]
# ## 3 · Valuation: market pricing vs the Fed's own path
#
# - **Fed path:** the Fed's December dots, joined into a line (end-2026 4.1% → end-2027 4.6% → end-2028 4.1% → end-2029 3.6% → longer run 3.4%). Its average over the next five years is what a 5-year bond would yield if the Fed's own forecast came true, before any term premium.
# - **2y2y forward:** the 2-year rate that starts in two years, implied by today's Treasury curve: (4 × 4Y yield − 2 × 2Y yield) ÷ 2, with the 4Y yield taken halfway between the 3Y and the 5Y. It shows where the market expects policy rates to sit in 2029–2030, after the hiking cycle.
# - Treasury yields also contain a term premium, so they normally sit somewhat above the expected policy path. The question is how large the gap is.

# %%
lab = INSTRUMENT
y_pct, real = raw[SERIES], raw[REAL_SERIES]
common = y_pct.index.intersection(real.index)

def fed_path(t):
    """Fed median path as a line through the dots; t in years from today (end of 2026 = 0)."""
    xs = [0, 1, 2, 3, 4, 30]
    ys = [FED_DOTS[2026], FED_DOTS[2027], FED_DOTS[2028], FED_DOTS[2029], FED_DOTS["Longer run"], FED_DOTS["Longer run"]]
    return np.interp(t, xs, ys)

fed_avg_mat = float(fed_path(np.linspace(0, MATURITY_Y, 2001)).mean())
fed_avg_2y2y = float(fed_path(np.linspace(2, 4, 2001)).mean())

curve = pd.DataFrame({"y2": raw["DGS2"], "y3": raw["DGS3"], "y5": raw["DGS5"]}).sort_index().dropna()
f2y2y = (4 * (curve.y3 + curve.y5) / 2 - 2 * curve.y2) / 2

valuation = pd.Series({
    f"{lab} yield (%)": y_pct.iloc[-1],
    f"{lab} yield: percentile since 1962": (y_pct <= y_pct.iloc[-1]).mean(),
    f"{lab} yield: percentile since 2003": (y_pct[y_pct.index >= "2003-01-01"] <= y_pct.iloc[-1]).mean(),
    f"{lab} real yield, TIPS (%)": real.iloc[-1],
    f"{lab} real yield: percentile since 2003": (real <= real.iloc[-1]).mean(),
    f"{lab} breakeven inflation (%)": y_pct[common].iloc[-1] - real[common].iloc[-1],
    "3M T-bill (%)": raw["DTB3"].iloc[-1],
    f"{lab} minus 3M bill (bp)": (y_pct.iloc[-1] - raw["DTB3"].iloc[-1]) * 100,
    f"Fed path: average over the next {MATURITY_Y:g} years (%)": fed_avg_mat,
    f"{lab} minus Fed path average (bp)": (y_pct.iloc[-1] - fed_avg_mat) * 100,
    "2y2y forward, Treasury-implied (%)": f2y2y.iloc[-1],
    "2y2y forward: percentile since 1976": (f2y2y <= f2y2y.iloc[-1]).mean(),
    "Fed path: average for 2029-2030 (%)": fed_avg_2y2y,
    "Fed longer-run rate (%)": FED_DOTS["Longer run"],
    "2y2y minus Fed path 2029-2030 (bp)": (f2y2y.iloc[-1] - fed_avg_2y2y) * 100,
    "2y2y minus Fed longer-run rate (bp)": (f2y2y.iloc[-1] - FED_DOTS["Longer run"]) * 100,
}, name=f"as of {y_pct.index[-1].date()}")
display(valuation.to_frame().style.format(lambda v: f"{v:.2f}").format(
    "{:.0%}", subset=pd.IndexSlice[[i for i in valuation.index if "percentile" in i], :]))

# %% [markdown]
# ## 4 · Historical backtest
#
# For every month-end since 1962: buy a new note at par (5-year by default), hold it up to 12 months, and exit early on a **daily close** at the target or the stop (same distances in bp as our trade). After an early exit the money sits in T-bills until the 12 months are up, so every case is compared with cash over the same 12 months.
#
# - Bond return = price change (new yield, shorter maturity) + coupon earned. The same constant-maturity yield is used for the slightly shorter bond, so roll-down is ignored.
# - Cash = average 3-month T-bill rate over the 12 months.
# - *Similar start* = the yield was within ±25bp of today's entry yield. *Non-overlapping* keeps only start dates at least 12 months apart, so the same market move is not counted several times.
# - *Fed hiking* = the fed funds rate was higher than six months earlier.

# %%
def bond_price(c, y, T):
    """Price per 100 of a semiannual bond: annual coupon c, yield y (decimals), T years left."""
    c, y, T = (np.asarray(a, dtype=float) for a in (c, y, T))
    n, i = 2 * T, y / 2
    disc = (1 + i) ** (-n)
    ann = np.where(np.abs(i) > 1e-12, (1 - disc) / np.where(np.abs(i) > 1e-12, i, 1), n)
    return 100 * (c / 2 * ann + disc)

def trade_return(c, y_exit, t):
    """Return of a par bond with coupon c, sold after t years at yield y_exit."""
    return bond_price(c, y_exit, MATURITY_Y - t) / 100 - 1 + c * t

assert abs(bond_price(0.05, 0.05, 10) - 100) < 1e-9

ff = raw["FEDFUNDS"]
month_ends = yld.groupby(yld.index.to_period("M")).tail(1).index
month_ends = month_ends[month_ends >= pd.Timestamp(HIST_START)]
rows = []
for s in month_ends:
    end = s + pd.Timedelta(days=round(365.25 * HORIZON_Y))
    if end > yld.index[-1]:
        break
    w = yld[(yld.index >= s) & (yld.index <= end)]
    c, path = float(w.iloc[0]), w.values
    t = (w.index - s).days.values / 365.25
    up, dn = path >= c + STP, path <= c - TGT
    up[0] = dn[0] = False
    hit = up | dn
    k = int(hit.argmax()) if hit.any() else len(w) - 1
    reason = "stop" if up[k] else ("target" if dn[k] else "time")
    cash = float(bill[(bill.index >= s) & (bill.index <= end)].mean()) * HORIZON_Y
    cash_rate = cash / HORIZON_Y
    managed = float(trade_return(c, path[k], t[k])) + cash_rate * (HORIZON_Y - t[k])
    mtm = trade_return(c, path, t)
    ff_prev = ff[ff.index <= s - pd.DateOffset(months=6)]
    ff_now = ff[ff.index <= s]
    hiking = bool(len(ff_prev) and len(ff_now) and ff_now.iloc[-1] > ff_prev.iloc[-1] + 0.05)
    rows.append({"start": s.date(), "start_yield": c * 100, "exit": w.index[k].date(), "exit_reason": reason,
                 "months_held": round(t[k] * 12, 1), "managed_return": managed,
                 "hold_12m_return": float(mtm[-1]), "cash_return": cash,
                 "worst_interim_if_held": float(mtm.min()), "fed_hiking": hiking})
hist = pd.DataFrame(rows)

def non_overlapping(df):
    keep, last = [], None
    for i, r in df.iterrows():
        if last is None or pd.Timestamp(r["start"]) >= last + pd.DateOffset(months=12):
            keep.append(i); last = pd.Timestamp(r["start"])
    return df.loc[keep]

lo, hi = y0 * 100 - BAND_BP / 100, y0 * 100 + BAND_BP / 100
similar = hist[(hist.start_yield >= lo) & (hist.start_yield <= hi)]
groups = {
    "All start months since " + HIST_START[:4]: hist,
    f"Similar start ({lo:.2f}–{hi:.2f}%)": similar,
    "Similar start, non-overlapping": non_overlapping(similar),
    "Similar start, Fed hiking": similar[similar.fed_hiking],
    "Similar start, Fed hiking, non-overlapping": non_overlapping(similar[similar.fed_hiking]),
}

def summarize(df):
    if df.empty:
        return {"Cases": 0}
    return {"Cases": len(df),
            "Average return, with exits": df.managed_return.mean(),
            "Median return, with exits": df.managed_return.median(),
            "Median cash": df.cash_return.median(),
            "Beat cash, with exits": (df.managed_return > df.cash_return).mean(),
            "Beat cash, held 12m": (df.hold_12m_return > df.cash_return).mean(),
            "Target hit first": (df.exit_reason == "target").mean(),
            "Stop hit first": (df.exit_reason == "stop").mean(),
            "Worst fall if held 12m": df.worst_interim_if_held.min()}

hist_summary = pd.DataFrame({k: summarize(v) for k, v in groups.items()}).T
nonoverlap = groups["Similar start, non-overlapping"]
hist.to_csv(os.path.join(RESULTS_DIR, "historical_all_windows.csv"), index=False)
similar.to_csv(os.path.join(RESULTS_DIR, "historical_similar_start.csv"), index=False)
nonoverlap.to_csv(os.path.join(RESULTS_DIR, "nonoverlap_similar_start.csv"), index=False)
hist_summary.to_csv(os.path.join(RESULTS_DIR, "historical_summary.csv"))

pct = "{:.1%}"
display(hist_summary.style.format({"Cases": "{:.0f}", "Average return, with exits": pct, "Median return, with exits": pct, "Median cash": pct,
        "Beat cash, with exits": "{:.0%}", "Beat cash, held 12m": "{:.0%}", "Target hit first": "{:.0%}",
        "Stop hit first": "{:.0%}", "Worst fall if held 12m": pct}, na_rep="–"))
display(nonoverlap[["start", "start_yield", "exit", "exit_reason", "managed_return", "cash_return",
            "worst_interim_if_held", "fed_hiking"]].style.format({"start_yield": "{:.2f}%",
            "managed_return": pct, "cash_return": pct, "worst_interim_if_held": pct}).hide(axis="index"))

# %% [markdown]
# ## 5 · Monte Carlo
#
# 100,000 one-year paths for the yield, built by resampling daily yield changes since 1990 in one-month blocks (so calm and stormy weeks stay together). The changes are first stripped of their average trend; each scenario then adds its own trend. Exit rules are checked every day. After an early exit the money sits in cash at today's T-bill rate.

# %%
cal = yld[yld.index >= pd.Timestamp(MC_CAL_START)]
dy = np.diff(cal.values)
dy0 = (dy - dy.mean()).astype(np.float64)

def simulate(drift_bp, vol_mult, n_paths, seed, chunk=20_000):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(H_DAYS / MC_BLOCK_D))
    res = {k: [] for k in ("managed", "held", "reason", "t")}
    for done in range(0, n_paths, chunk):
        m = min(chunk, n_paths - done)
        starts = rng.integers(0, len(dy0) - MC_BLOCK_D, size=(m, nb))
        idx = (starts[:, :, None] + np.arange(MC_BLOCK_D)).reshape(m, -1)[:, :H_DAYS]
        paths = y0 + np.cumsum(dy0[idx] * vol_mult + drift_bp / 1e4 / 252, axis=1)
        up, dn = paths >= y0 + STP, paths <= y0 - TGT
        hit = up | dn
        any_hit = hit.any(axis=1)
        k = np.where(any_hit, hit.argmax(axis=1), H_DAYS - 1)
        r = np.arange(m)
        t = (k + 1) / 252
        reason = np.where(~any_hit, "time", np.where(up[r, k], "stop", "target"))
        res["managed"].append(trade_return(y0, paths[r, k], t) + cash_now * (HORIZON_Y - t))
        res["held"].append(trade_return(y0, paths[:, -1], HORIZON_Y))
        res["reason"].append(reason); res["t"].append(t)
    return {k: np.concatenate(v) for k, v in res.items()}

cash_h = cash_now * HORIZON_Y
sims, rows = {}, []
for i, (name, (drift, vol)) in enumerate(MC_SCENARIOS.items()):
    s = simulate(drift, vol, MC_PATHS, SEED + i)
    sims[name] = s
    rows.append({"Scenario": name,
                 "Median return, with exits": np.median(s["managed"]),
                 "Mean return, with exits": s["managed"].mean(),
                 "5% worst case": np.quantile(s["managed"], 0.05),
                 "Beat cash, with exits": (s["managed"] > cash_h).mean(),
                 "Beat cash, held 12m": (s["held"] > cash_h).mean(),
                 "Target hit first": (s["reason"] == "target").mean(),
                 "Stop hit first": (s["reason"] == "stop").mean(),
                 "No exit within 12m": (s["reason"] == "time").mean()})
mc_summary = pd.DataFrame(rows).set_index("Scenario")
mc_summary.to_csv(os.path.join(RESULTS_DIR, "simulation_summary.csv"))
print(f"Entry {y0:.2%} · target {y0 - TGT:.2%} · stop {y0 + STP:.2%} · cash {cash_now:.2%} · "
      f"{MC_PATHS:,} paths per scenario, calibrated on {len(dy):,} daily changes since {MC_CAL_START[:4]}")
display(mc_summary.style.format({c: ("{:.1%}" if "return" in c or "worst" in c else "{:.0%}") for c in mc_summary.columns}))

# %%
sens = []
for j, d in enumerate(SENS_DRIFTS):
    s = simulate(d, 1.0, SENS_PATHS, SEED + 100 + j)
    sens.append({"drift_bp_per_year": d, "beat_cash": (s["managed"] > cash_h).mean(),
                 "mean_return": s["managed"].mean(), "target_first": (s["reason"] == "target").mean(),
                 "stop_first": (s["reason"] == "stop").mean()})
sensitivity = pd.DataFrame(sens)
sensitivity.to_csv(os.path.join(RESULTS_DIR, "sensitivity.csv"), index=False)
display(sensitivity.style.format({"beat_cash": "{:.0%}", "mean_return": "{:.1%}",
                          "target_first": "{:.0%}", "stop_first": "{:.0%}"}).hide(axis="index"))

# %% [markdown]
# ## 6 · Charts

# %%
# 1 · Yield history
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(y_pct.index, y_pct.values, color=BLUE, lw=1.2)
ax.axhspan(lo, hi, color=ORANGE, alpha=0.15, lw=0)
ax.scatter([y_pct.index[-1]], [y_pct.iloc[-1]], color=ORANGE, s=30, zorder=3)
ax.annotate(f"  today {y_pct.iloc[-1]:.2f}%", (y_pct.index[-1], y_pct.iloc[-1]), color=INK, fontsize=8.5, va="center")
ax.set_title(f"{lab} Treasury yield since 1962 (%) · shaded: start yields used as 'similar'")
fig.savefig(os.path.join(RESULTS_DIR, "yield_history.png")); plt.show()

# 1b · Market 2y2y vs the Fed's own projections
recent = f2y2y[f2y2y.index >= "2015-01-01"]
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(recent.index, recent.values, color=BLUE, lw=1.2)
for lvl, txt_ in [(fed_avg_2y2y, f"Fed's own path for 2029-30: {fed_avg_2y2y:.1f}%"),
                  (FED_DOTS["Longer run"], f"Fed longer-run rate: {FED_DOTS['Longer run']:.1f}%")]:
    ax.axhline(lvl, color=ORANGE if lvl == fed_avg_2y2y else MUTED, lw=1.2, ls="-" if lvl == fed_avg_2y2y else "--")
    ax.annotate(txt_, (recent.index[0], lvl), xytext=(4, 4 if lvl == fed_avg_2y2y else -12),
                textcoords="offset points", color=INK2, fontsize=8.5)
ax.scatter([recent.index[-1]], [recent.iloc[-1]], color=BLUE, s=30, zorder=3)
ax.annotate(f"  2y2y today {recent.iloc[-1]:.2f}%", (recent.index[-1], recent.iloc[-1]), color=INK, fontsize=8.5, va="center")
ax.set_ylim(bottom=min(recent.min(), FED_DOTS["Longer run"]) - 0.6)
ax.set_title("Market-implied 2y2y Treasury forward (%) vs the Fed's own projections")
fig.savefig(os.path.join(RESULTS_DIR, "fed_vs_market_2y2y.png")); plt.show()

# 2 · Non-overlapping historical cases
if len(nonoverlap):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(nonoverlap)); w = 0.38
    ax.bar(x - w / 2, nonoverlap.managed_return * 100, w, color=BLUE, edgecolor=SURFACE, label=f"{lab} trade, with exits")
    ax.bar(x + w / 2, nonoverlap.cash_return * 100, w, color=ORANGE, edgecolor=SURFACE, label="Cash (T-bills)")
    ax.set_xticks(x, [str(s)[:7] for s in nonoverlap.start], rotation=45, ha="right")
    ax.axhline(0, color=AXIS, lw=0.8); ax.grid(axis="x", visible=False)
    ax.set_ylabel("12-month return (%)"); ax.legend(loc="upper left", ncol=2)
    ax.set_title(f"Historical cases with a similar start yield ({lo:.2f}–{hi:.2f}%), non-overlapping")
    fig.savefig(os.path.join(RESULTS_DIR, "backtest.png")); plt.show()

# 3 · Monte Carlo distributions
fig, axes = plt.subplots(1, len(sims), figsize=(11, 2.8), sharex=True, sharey=True)
bins = np.linspace(-0.06, 0.16, 56)
for ax, (name, s) in zip(np.atleast_1d(axes), sims.items()):
    ax.hist(np.clip(s["managed"], bins[0], bins[-1]), bins=bins, color=BLUE, edgecolor=SURFACE, lw=0.4)
    ax.axvline(cash_h, color=ORANGE, lw=1.4)
    ax.set_title(name, fontsize=9)
    ax.text(0.98, 0.95, f"beats cash\n{(s['managed'] > cash_h).mean():.0%}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False); ax.set_yticks([])
fig.suptitle("Monte Carlo: 12-month return with exits (orange line = cash)", x=0.01, ha="left",
             fontweight="bold", color=INK, y=1.04)
fig.savefig(os.path.join(RESULTS_DIR, "monte_carlo.png")); plt.show()

# 4 · Sensitivity to the yield trend
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
axes[0].plot(sensitivity.drift_bp_per_year, sensitivity.beat_cash * 100, color=BLUE, marker="o", ms=4)
axes[0].set_title("Chance of beating cash (%)"); axes[0].set_ylim(0, 100)
axes[1].plot(sensitivity.drift_bp_per_year, sensitivity.mean_return * 100, color=BLUE, marker="o", ms=4)
axes[1].axhline(cash_h * 100, color=ORANGE, lw=1.2); axes[1].set_title("Average 12-month return (%) vs cash (orange)")
for ax in axes:
    ax.set_xlabel("Assumed yield trend (bp per year)"); ax.axvline(0, color=AXIS, lw=0.8)
fig.savefig(os.path.join(RESULTS_DIR, "sensitivity.png")); plt.show()
