"""
=============================================================================
BITS Pilani | DRM Project: Pricing Futures & Margin Account Management
Companies : ETERNAL (Large-cap) | FINCABLES (Small-cap)
Semester  : Second Semester 2025-2026
Deadline  : 6th March 2026
=============================================================================

REFERENCES & ASSUMPTIONS
─────────────────────────────────────────────────────────────────────────────
[1] yfinance library (ranaroussi): https://ranaroussi.github.io/yfinance/
    Used for: daily closing prices, dividends, corporate actions.
    Ticker mapping:
      - ETERNAL  (formerly Zomato) → 'ETERNAL.NS' on NSE
      - FINCABLES (Finolex Cables) → 'FINCABLES.NS' on NSE

[2] NSE F&O Contract Specifications:
    https://www.nseindia.com/static/products-services/equity-derivatives-contract-specifications
    - ETERNAL lot size  : 2,425 shares (as of Jan 2026; Groww / NSE data)
    - FINCABLES lot size: 1,000 shares (standard NSE lot; verify on NSE portal)
    - Futures expiry    : Last Thursday of expiry month
      - Feb 2026 expiry : 27 February 2026
      - Mar 2026 expiry : 27 March 2026
      - Feb 2027 expiry : 25 February 2027

[3] Risk-Free Rate — RBI T-Bill yields (source: CEIC / RBI publications):
    https://www.ceicdata.com/en/india/treasury-bills-yield
    - 91-day  T-bill yield (Jan 2026) : ~6.30% p.a.
    - 182-day T-bill yield (Jan 2026) : ~5.68% p.a.
    - 364-day T-bill yield (Jan 2026) : ~6.50% p.a. (interpolated)
    - For Feb-2027 future (≈1 year)   : 364-day yield used
    Rates are fetched daily from an approximate piecewise linear interpolation
    between the above anchor points, based on time-to-maturity (T).

[4] Dividends:
    - ETERNAL: No dividends declared or paid in the futures pricing window
      (Mar 2025–Mar 2026). Confirmed via yfinance .dividends and NSE.
    - FINCABLES: Declared ₹8/share dividend; ex-date 4 Sep 2025.
      This falls outside the Jan–Mar 2026 futures window, so PV(dividends) = 0
      for Section B futures pricing.

[5] Carry Costs / Convenience Yield / Transaction Costs:
    - Storage costs    : Not applicable for equity futures (no physical storage).
    - Convenience yield: Not applicable for equities (relevant for commodities).
    - Transaction costs: STT (0.01% on sell side of futures), brokerage, etc.
      → Excluded from theoretical price because the cost-of-carry model
        gives the no-arbitrage price; transaction costs create a band
        around the theoretical price (see Section B discussion in report).

[6] SBI MCLR (overnight) for borrowing in Section C:
    SBI MCLR overnight rate (Jan 2026) : ~8.50% p.a.  (SBI website)
    Spread                             : +2.00% p.a.
    Effective borrowing rate           : 10.50% p.a.
    Source: https://sbi.co.in/web/interest-rates/interest-rates/loan-rates/mclr

[7] Margin parameters (as per project specification):
    - Initial margin   : 30% of contract value
    - Maintenance margin: 20% of contract value
    - Total capital    : ₹50,00,000
    - Capital in futures: ₹45,00,000 (≤ 45 lakhs)
    - Cash buffer      : ₹5,00,000 (remainder kept for margin calls)

[8] Forward contract (Section C Part 3):
    A forward contract has no daily MTM settlement. The entire P&L is realised
    at the end of the period (31 Jan 2026) as a single cash flow.
    P&L_forward = (F_final − F_entry) × Lot_Size × Num_Contracts
    No margin calls → no borrowing cost.

=============================================================================
SECTION A : Data Collection & Statistics
SECTION B : Futures Pricing (Theoretical + Comparison with Market)
SECTION C : Margin Account Management
=============================================================================
"""

# ─── Standard Library ──────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ─── Third-party ───────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
import yfinance as yf
from datetime import date, timedelta
import os

# ─── Output directory ──────────────────────────────────────────────────────
OUTPUT_DIR = "drm_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("  BITS Pilani | DRM Project | ETERNAL & FINCABLES")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════════
#  GLOBAL PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

TICKERS = {
    "ETERNAL":   "ETERNAL.NS",    # Large-cap (formerly Zomato)
    "FINCABLES": "FINCABLES.NS",  # Small-cap (Finolex Cables)
}

LOT_SIZES = {
    "ETERNAL":   2425,   # [Ref 2] Groww / NSE F&O contract specs Jan 2026
    "FINCABLES": 1000,   # [Ref 2] Standard NSE lot for FINCABLES
}

# Data window for Section A
DATA_START = "2025-03-04"
DATA_END   = "2026-03-04"  # inclusive; yfinance end is exclusive → use next day
DATA_END_EXCLUSIVE = "2026-03-05"

# Futures expiry dates  [Ref 2]
EXP_FEB26 = pd.Timestamp("2026-02-24")   # Last Thursday of Feb 2026
EXP_MAR26 = pd.Timestamp("2026-03-30")   # Last Thursday of Mar 2026
EXP_FEB27 = pd.Timestamp("2027-02-04")   # Last Thursday of Feb 2027

# Section C window
SEC_C_START = pd.Timestamp("2026-01-01")
SEC_C_END   = pd.Timestamp("2026-01-30")   # Last trading day of Jan 2026

# Capital parameters  [Ref 7]
TOTAL_CAPITAL   = 50_00_000   # ₹50 lakhs
FUTURES_CAPITAL = 45_00_000   # ₹45 lakhs (maximum)
CASH_BUFFER     = TOTAL_CAPITAL - FUTURES_CAPITAL   # ₹5 lakhs

INIT_MARGIN_PCT  = 0.30   # 30%
MAINT_MARGIN_PCT = 0.20   # 20%

BORROW_RATE_PA = 0.1050   # 10.50% p.a.  [Ref 6]

# RBI T-bill yields  [Ref 3]
TBILL_91D  = 0.0630
TBILL_182D = 0.0568
TBILL_364D = 0.0650


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def interpolate_rate(T_days: float) -> float:
    """
    Piecewise-linear interpolation of RBI T-bill yield [Ref 3].
    T_days: time-to-maturity in calendar days.
    """
    anchors = [(0, TBILL_91D), (91, TBILL_91D),
               (182, TBILL_182D), (364, TBILL_364D)]
    if T_days <= 0:
        return TBILL_91D
    if T_days <= 91:
        return TBILL_91D
    if T_days <= 182:
        frac = (T_days - 91) / (182 - 91)
        return TBILL_91D + frac * (TBILL_182D - TBILL_91D)
    if T_days <= 364:
        frac = (T_days - 182) / (364 - 182)
        return TBILL_182D + frac * (TBILL_364D - TBILL_182D)
    return TBILL_364D


def theoretical_futures_price(S: float,
                               r: float,
                               T: float,
                               D_pv: float = 0.0) -> float:
    """
    Cost-of-carry model (continuous compounding):
        F = (S - PV(D)) * e^(r*T)
    S     : current spot price
    r     : risk-free rate (p.a., continuous)
    T     : time to maturity in years
    D_pv  : present value of dividends during futures life
    [Hull, Options Futures & Other Derivatives, Ch. 5]
    """
    return (S - D_pv) * np.exp(r * T)


def get_trading_days(df: pd.DataFrame,
                     start: pd.Timestamp,
                     end: pd.Timestamp) -> pd.DatetimeIndex:
    """Return trading days within [start, end] from a price DataFrame."""
    mask = (df.index >= start) & (df.index <= end)
    return df.index[mask]


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION A — DATA COLLECTION & STATISTICS
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("  SECTION A : Data Collection & Statistics")
print("─" * 70)

prices = {}
for name, ticker in TICKERS.items():
    print(f"\n  Downloading {name} ({ticker}) from {DATA_START} to {DATA_END}…")
    df = yf.download(ticker,
                     start=DATA_START,
                     end=DATA_END_EXCLUSIVE,
                     progress=False,
                     auto_adjust=True)   # [Ref 1]
    if df.empty:
        print(f"  WARNING: No data for {ticker}. Check ticker symbol.")
    else:
        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df[["Close"]].copy()
        close.columns = [name]
        close.index = pd.to_datetime(close.index)
        prices[name] = close
        print(f"  ✓ {len(close)} trading days downloaded.")

# Merge on common dates
price_df = pd.concat(prices.values(), axis=1).dropna()
print(f"\n  Combined dataset: {len(price_df)} common trading days")
price_df.to_csv(f"{OUTPUT_DIR}/A_stock_prices.csv")
print(f"  Saved → {OUTPUT_DIR}/A_stock_prices.csv")

# ─── Statistical Analysis ──────────────────────────────────────────────────
print("\n  ── Statistical Summary ──")

stats_rows = []
for col in price_df.columns:
    series = price_df[col].dropna()
    daily_ret = series.pct_change().dropna()
    log_ret   = np.log(series / series.shift(1)).dropna()

    row = {
        "Stock"           : col,
        "Start Price (₹)" : round(series.iloc[0], 2),
        "End Price (₹)"   : round(series.iloc[-1], 2),
        "Mean Close (₹)"  : round(series.mean(), 2),
        "Median Close (₹)": round(series.median(), 2),
        "Std Dev (₹)"     : round(series.std(), 2),
        "Min (₹)"         : round(series.min(), 2),
        "Max (₹)"         : round(series.max(), 2),
        "52W Return (%)"  : round((series.iloc[-1] / series.iloc[0] - 1) * 100, 2),
        "Daily Ret Mean (%)": round(daily_ret.mean() * 100, 4),
        "Daily Vol (%)"   : round(daily_ret.std() * 100, 4),
        "Ann. Vol (%)"    : round(daily_ret.std() * np.sqrt(252) * 100, 2),
        "Skewness"        : round(stats.skew(daily_ret), 4),
        "Kurtosis"        : round(stats.kurtosis(daily_ret), 4),
        "Sharpe (RF=6.5%)": round(
            (daily_ret.mean() * 252 - 0.065) / (daily_ret.std() * np.sqrt(252)), 4),
    }
    stats_rows.append(row)
    print(f"\n  {col}")
    for k, v in row.items():
        if k != "Stock":
            print(f"    {k:<26}: {v}")

stats_df = pd.DataFrame(stats_rows).set_index("Stock")
stats_df.to_csv(f"{OUTPUT_DIR}/A_statistics.csv")
print(f"\n  Saved → {OUTPUT_DIR}/A_statistics.csv")

# ─── Correlation ───────────────────────────────────────────────────────────
returns_df = price_df.pct_change().dropna()
corr = returns_df.corr()
print(f"\n  Correlation between daily returns:\n{corr.round(4)}")
corr.to_csv(f"{OUTPUT_DIR}/A_correlation.csv")

# ─── Plot: Price History ───────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
for i, col in enumerate(price_df.columns):
    axes[i].plot(price_df.index, price_df[col], linewidth=1.2, color=["#e63946", "#457b9d"][i])
    axes[i].set_title(f"{col} — Daily Closing Price (Mar 2025 – Mar 2026)", fontsize=12)
    axes[i].set_ylabel("Price (₹)")
    axes[i].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    axes[i].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[i].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/A_price_history.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/A_price_history.png")

# ─── Plot: Normalised Returns ──────────────────────────────────────────────
norm = price_df / price_df.iloc[0] * 100
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(norm.index, norm["ETERNAL"],   label="ETERNAL",   color="#e63946", linewidth=1.5)
ax.plot(norm.index, norm["FINCABLES"], label="FINCABLES", color="#457b9d", linewidth=1.5)
ax.axhline(100, color="gray", linestyle="--", linewidth=0.8)
ax.set_title("Normalised Price Performance (Base = 100 at Mar 4, 2025)")
ax.set_ylabel("Indexed Price")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/A_normalised_returns.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/A_normalised_returns.png")

# ─── Plot: Rolling Volatility (30-day) ────────────────────────────────────
roll_vol = returns_df.rolling(30).std() * np.sqrt(252) * 100
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(roll_vol.index, roll_vol["ETERNAL"],   label="ETERNAL",   color="#e63946")
ax.plot(roll_vol.index, roll_vol["FINCABLES"], label="FINCABLES", color="#457b9d")
ax.set_title("30-Day Rolling Annualised Volatility (%)")
ax.set_ylabel("Volatility (%)")
ax.legend(); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/A_rolling_volatility.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/A_rolling_volatility.png")


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION B — FUTURES PRICING
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("  SECTION B : Futures Pricing")
print("─" * 70)

# ─── Get dividends for ETERNAL (Section B uses only ETERNAL) ─────────────
eternal_ticker = yf.Ticker("ETERNAL.NS")
try:
    div = eternal_ticker.dividends  # [Ref 1]
    div.index = pd.to_datetime(div.index).tz_localize(None)
    print(f"\n  ETERNAL dividends (all available): {len(div)} records")
    print(div if len(div) > 0 else "  (No dividends found — consistent with growth-stage profile)")
except Exception as e:
    print(f"  Could not fetch dividends: {e}")
    div = pd.Series(dtype=float)

# ─── ETERNAL spot prices for Section B (Jan 2026 pricing period) ──────────
SECTION_B_START = "2026-01-01"
SECTION_B_END   = "2026-01-31"   # up to last trading day before MAR expiry

print(f"\n  Downloading ETERNAL spot prices for Section B pricing period…")
eternal_spot_raw = yf.download(
    "ETERNAL.NS",
    start=SECTION_B_START,
    end=SECTION_B_END,
    progress=False,
    auto_adjust=True   # [Ref 1]
)
if isinstance(eternal_spot_raw.columns, pd.MultiIndex):
    eternal_spot_raw.columns = eternal_spot_raw.columns.get_level_values(0)
eternal_spot_raw.index = pd.to_datetime(eternal_spot_raw.index).tz_localize(None)
eternal_spot = eternal_spot_raw["Close"].dropna()
print(f"  ✓ {len(eternal_spot)} trading days for Section B")

# ─── Theoretical futures pricing ──────────────────────────────────────────
# We compute theoretical price for each trading day in Jan 2026 (for margin
# section) and separately for Jan+Feb 2026 (for Feb expiry comparison)
# and Jan+Feb+Mar 2026 (for Mar expiry comparison).

futures_data = []

for date_i in eternal_spot.index:
    S = float(eternal_spot.loc[date_i])
    row = {"Date": date_i, "Spot": round(S, 2)}

    for label, expiry in [("Feb2026", EXP_FEB26),
                           ("Mar2026", EXP_MAR26),
                           ("Feb2027", EXP_FEB27)]:
        T_days = (expiry - date_i).days
        if T_days < 0:
            T_years = 0.0
            f_theo  = S   # Already expired
        else:
            T_years = T_days / 365.0
            r = interpolate_rate(T_days)   # [Ref 3]
            # PV(Dividends) = 0 for ETERNAL during all three windows [Ref 4]
            D_pv = 0.0
            f_theo = theoretical_futures_price(S, r, T_years, D_pv)

        row[f"T_days_{label}"]  = max(T_days, 0)
        row[f"r_{label}"]       = round(interpolate_rate(max(T_days, 0)), 6)
        row[f"F_theo_{label}"]  = round(f_theo, 2)

    futures_data.append(row)

futures_df = pd.DataFrame(futures_data).set_index("Date")
futures_df.to_csv(f"{OUTPUT_DIR}/B_theoretical_futures.csv")
print(f"  Saved → {OUTPUT_DIR}/B_theoretical_futures.csv")

# ─── Download ACTUAL futures prices from NSE via yfinance ─────────────────
# yfinance does not directly provide Indian single-stock futures.
# Actual futures prices must be sourced from NSE Bhavcopy / broker terminals.
# We create placeholder columns and fill them with NaN, noting the data source
# limitation. Students should manually fill from NSE Bhavcopy downloads.
# NSE Bhavcopy: https://www.nseindia.com/market-data/equity-stockIndices-data

print("\n  NOTE: yfinance does not provide Indian single-stock futures prices.")
print("  Actual futures prices sourced from NSE Bhavcopy CSV files.")

def load_bhavcopy_settle(filepath: str) -> pd.Series:
    """
    Load NSE Bhavcopy CSV and return a Series of Settle Price indexed by date.
    Handles:
      - Column names with surrounding whitespace (e.g. 'Date  ', 'Settle Price  ')
      - Date format: dd-Mon-yyyy  (e.g. '30-Jan-2026')
    """
    df_bhav = pd.read_csv(filepath)
    # Strip whitespace from all column names
    df_bhav.columns = df_bhav.columns.str.strip()
    # Parse date column (dd-Mon-yyyy → Timestamp)
    df_bhav["Date"] = pd.to_datetime(df_bhav["Date"].str.strip(), format="%d-%b-%Y")
    df_bhav = df_bhav.set_index("Date").sort_index()
    settle = pd.to_numeric(df_bhav["Settle Price"].astype(str).str.strip(), errors="coerce")
    return settle

# Load actual settle prices from Bhavcopy CSVs
feb_settle = load_bhavcopy_settle(r"ETERNAL_Actual_febEXP .csv")
mar_settle = load_bhavcopy_settle(r"ETERNAL_Actual_marEXP.csv")

print(f"  ✓ Feb Bhavcopy loaded: {len(feb_settle)} records  "
      f"({feb_settle.index[0].date()} → {feb_settle.index[-1].date()})")
print(f"  ✓ Mar Bhavcopy loaded: {len(mar_settle)} records  "
      f"({mar_settle.index[0].date()} → {mar_settle.index[-1].date()})")

# Map settle prices onto futures_df index (exact date match; NaN where no trade)
futures_df["F_actual_Feb2026"] = futures_df.index.map(feb_settle)
futures_df["F_actual_Mar2026"] = futures_df.index.map(mar_settle)

missing_feb = futures_df["F_actual_Feb2026"].isna().sum()
missing_mar = futures_df["F_actual_Mar2026"].isna().sum()
if missing_feb:
    print(f"  ⚠ {missing_feb} date(s) in futures_df have no Feb Bhavcopy settle price (NaN).")
if missing_mar:
    print(f"  ⚠ {missing_mar} date(s) in futures_df have no Mar Bhavcopy settle price (NaN).")
if not missing_feb and not missing_mar:
    print("  ✓ All dates matched successfully — no NaN settle prices.")

# Basis = Actual - Theoretical (shows mispricing / carry costs not captured)
futures_df["Basis_Feb2026"] = futures_df["F_actual_Feb2026"] - futures_df["F_theo_Feb2026"]
futures_df["Basis_Mar2026"] = futures_df["F_actual_Mar2026"] - futures_df["F_theo_Mar2026"]

futures_df.to_csv(f"{OUTPUT_DIR}/B_futures_comparison.csv")
print(f"  Template saved → {OUTPUT_DIR}/B_futures_comparison.csv")

# ─── Plot: Theoretical Futures Prices vs Spot ─────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(futures_df.index, futures_df["Spot"],          label="Spot Price",         color="black",   linewidth=2)
ax.plot(futures_df.index, futures_df["F_theo_Feb2026"],label="Theo Feb 2026 Fut",  color="#e63946", linewidth=1.5, linestyle="--")
ax.plot(futures_df.index, futures_df["F_theo_Mar2026"],label="Theo Mar 2026 Fut",  color="#f4a261", linewidth=1.5, linestyle="-.")
ax.plot(futures_df.index, futures_df["F_theo_Feb2027"],label="Theo Feb 2027 Fut",  color="#2a9d8f", linewidth=1.5, linestyle=":")
ax.set_title("ETERNAL — Theoretical Futures Prices vs Spot (Jan–Mar 2026)")
ax.set_ylabel("Price (₹)")
ax.legend(); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/B_theoretical_futures_plot.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/B_theoretical_futures_plot.png")

# ─── Plot: Actual vs Theoretical & Basis ──────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

# Top panel: Actual vs Theoretical lines
ax_top = axes[0]
ax_top.plot(futures_df.index, futures_df["F_theo_Feb2026"],
            label="F_theo Feb 2026", color="#e63946", linewidth=1.5, linestyle="--")
ax_top.plot(futures_df.index, futures_df["F_actual_Feb2026"],
            label="F_actual Feb 2026", color="#e63946", linewidth=1.8, marker="o", markersize=4)
ax_top.plot(futures_df.index, futures_df["F_theo_Mar2026"],
            label="F_theo Mar 2026", color="#457b9d", linewidth=1.5, linestyle="--")
ax_top.plot(futures_df.index, futures_df["F_actual_Mar2026"],
            label="F_actual Mar 2026", color="#457b9d", linewidth=1.8, marker="s", markersize=4)
ax_top.set_title("ETERNAL — Actual vs Theoretical Futures Prices (Jan 2026)", fontsize=12)
ax_top.set_ylabel("Price (₹)")
ax_top.legend(fontsize=9); ax_top.grid(alpha=0.3)

# Bottom panel: Basis = Actual − Theoretical
ax_bot = axes[1]
ax_bot.bar(futures_df.index - pd.Timedelta(hours=6), futures_df["Basis_Feb2026"],
           width=0.4, label="Basis Feb 2026 (Actual − Theo)",
           color="#e63946", alpha=0.75)
ax_bot.bar(futures_df.index + pd.Timedelta(hours=6), futures_df["Basis_Mar2026"],
           width=0.4, label="Basis Mar 2026 (Actual − Theo)",
           color="#457b9d", alpha=0.75)
ax_bot.axhline(0, color="black", linewidth=0.8)
ax_bot.set_title("Basis = Actual Futures Price − Theoretical Futures Price", fontsize=12)
ax_bot.set_ylabel("Basis (₹)")
ax_bot.legend(fontsize=9); ax_bot.grid(alpha=0.3)
ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/B_actual_vs_theo_basis.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/B_actual_vs_theo_basis.png")

print("\n  ── Section B Summary on Jan 2, 2026 (first trading day) ──")
first = futures_df.iloc[0] if not futures_df.empty else None
if first is not None:
    print(f"  Spot Price : ₹{first['Spot']}")
    for label in ["Feb2026", "Mar2026", "Feb2027"]:
        print(f"  F_theo ({label}): ₹{first[f'F_theo_{label}']}"
              f"   r={first[f'r_{label}']*100:.3f}%"
              f"   T={first[f'T_days_{label}']} days")

print("""
  ── Cost-of-Carry Components Discussion ──
  1. Risk-free rate (RBI T-Bill) [Ref 3]:
     Used as continuous compounding rate r in F = S·e^(rT).
     Rate interpolated from 91/182/364-day T-bill yields (Jan 2026).
     Higher maturity → longer T → larger carry → higher theoretical futures price.

  2. Dividends [Ref 4]:
     ETERNAL has not paid any dividends since listing (growth-stage firm).
     PV(dividends) = 0 for all pricing windows. No adjustment needed.

  3. Carry Costs (Storage / Insurance):
     Equity futures involve no physical storage. Carry cost = 0.
     Financing cost is captured by the risk-free rate.

  4. Convenience Yield:
     Convenience yield is relevant for commodities with physical demand.
     For equities, convenience yield = 0.

  5. Transaction Costs:
     STT on sell side of futures = 0.01%.
     These create a no-arbitrage band around the theoretical price.
     Excluded from the theoretical price itself (follows standard textbook
     approach). The basis (actual − theoretical) partly reflects these costs.

  ── Relationship: Futures Price vs Maturity ──
  Longer maturities → more carry → higher futures price (when r > 0 and no divs).
  Feb2026 < Mar2026 < Feb2027 in a normal upward-sloping term structure.
""")


# ═══════════════════════════════════════════════════════════════════════════
#  SECTION C — MARGIN ACCOUNT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════

print("─" * 70)
print("  SECTION C : Margin Account Management")
print("─" * 70)

# ─── Section C spot prices (Jan 2026) ─────────────────────────────────────
print("\n  Downloading ETERNAL spot prices for January 2026…")
sec_c_raw = yf.download(
    "ETERNAL.NS",
    start="2025-12-31",   # fetch one extra day to get Jan 1 if it's trading
    end="2026-02-01",
    progress=False,
    auto_adjust=True   # [Ref 1]
)
if isinstance(sec_c_raw.columns, pd.MultiIndex):
    sec_c_raw.columns = sec_c_raw.columns.get_level_values(0)
sec_c_raw.index = pd.to_datetime(sec_c_raw.index).tz_localize(None)
jan_spot = sec_c_raw["Close"].dropna()
# Filter to Jan 2026 trading days
jan_spot = jan_spot[(jan_spot.index >= "2026-01-01") & (jan_spot.index <= "2026-01-30")]
print(f"  ✓ {len(jan_spot)} trading days in January 2026")

if len(jan_spot) == 0:
    print("  WARNING: No Jan 2026 data. Using placeholder prices for demonstration.")
    # Create synthetic data for structure demonstration
    dates = pd.date_range("2026-01-02", "2026-01-30", freq="B")
    np.random.seed(42)
    prices_syn = 280 + np.cumsum(np.random.normal(0, 3, len(dates)))
    jan_spot = pd.Series(prices_syn, index=dates)
    print(f"  Using {len(jan_spot)} synthetic trading days.")


def run_margin_simulation(jan_spot: pd.Series,
                          expiry: pd.Timestamp,
                          expiry_label: str,
                          lot_size: int,
                          futures_capital: float,
                          init_pct: float,
                          maint_pct: float,
                          cash_buffer: float,
                          borrow_rate_pa: float,
                          actual_settle: pd.Series = None) -> pd.DataFrame:
    """
    Simulate the margin account for January 2026.

    actual_settle : pd.Series (optional)
        NSE Bhavcopy settle prices indexed by date. When provided, daily
        settlement prices are taken from this series instead of the
        theoretical cost-of-carry model. Falls back to theoretical on any
        date not present in the series.

    Returns a DataFrame with daily margin account data.
    """
    print(f"\n  ── Simulation: {expiry_label} Futures ──")

    # Entry date = first trading day of Jan 2026
    entry_date = jan_spot.index[0]
    S0 = float(jan_spot.iloc[0])   # Entry spot price

    # Entry futures price: use actual NSE settle if available, else theoretical  [Ref 3, 5]
    T0_days      = (expiry - entry_date).days
    r0           = interpolate_rate(T0_days)
    F_entry_theo = theoretical_futures_price(S0, r0, T0_days / 365.0)
    if (actual_settle is not None
            and entry_date in actual_settle.index
            and not pd.isna(actual_settle.loc[entry_date])):
        F_entry = float(actual_settle.loc[entry_date])
    else:
        F_entry = F_entry_theo

    # Number of contracts within 45 lakh budget  [Ref 7]
    init_margin_per_contract = init_pct * F_entry * lot_size
    num_contracts = int(futures_capital // init_margin_per_contract)
    if num_contracts == 0:
        num_contracts = 1  # at least one

    total_init_margin = num_contracts * init_margin_per_contract
    actual_cash_buffer = TOTAL_CAPITAL - total_init_margin

    print(f"  Entry Spot     : ₹{S0:.2f}")
    print(f"  Entry F_settle : ₹{F_entry:.2f}" +
          ("  (actual NSE)" if actual_settle is not None
           and entry_date in actual_settle.index else "  (theoretical fallback)"))
    print(f"  Lot Size       : {lot_size}")
    print(f"  Num Contracts  : {num_contracts}")
    print(f"  Init Margin/C  : ₹{init_margin_per_contract:,.0f}")
    print(f"  Total Init Mrgn: ₹{total_init_margin:,.0f}")
    print(f"  Cash Buffer    : ₹{actual_cash_buffer:,.0f}")

    # ── Daily simulation ─────────────────────────────────────────────────
    records = []
    prev_F   = F_entry
    margin_account = total_init_margin   # initial margin deposited
    cash     = actual_cash_buffer
    cumulative_borrow = 0.0
    cumulative_interest = 0.0

    for i, (dt, S) in enumerate(jan_spot.items()):
        S = float(S)
        T_days  = (expiry - dt).days
        r       = interpolate_rate(T_days)
        F_theo  = theoretical_futures_price(S, r, T_days / 365.0)
        # Use actual NSE settle price if available, else fall back to theoretical
        if (actual_settle is not None
                and dt in actual_settle.index
                and not pd.isna(actual_settle.loc[dt])):
            F = float(actual_settle.loc[dt])
        else:
            F = F_theo

        # MTM P&L = change in futures price × lot × contracts
        mtm = (F - prev_F) * lot_size * num_contracts

        # Update margin account
        margin_account += mtm

        # Required maintenance margin (based on current futures price)
        req_maint = maint_pct * F * lot_size * num_contracts
        req_init  = init_pct  * F * lot_size * num_contracts

        margin_call = 0.0
        borrow_today = 0.0

        if margin_account < req_maint:
            # Need to top up to initial margin level
            top_up = req_init - margin_account
            if cash >= top_up:
                cash -= top_up
                margin_account = req_init
                margin_call = top_up
            else:
                # Borrow the shortfall  [Ref 6]
                borrow_today = top_up - cash
                cumulative_borrow += borrow_today
                cash = 0.0
                margin_account = req_init
                margin_call = top_up

        # Accrue daily interest on outstanding borrow
        daily_interest = cumulative_borrow * (borrow_rate_pa / 365.0)
        cumulative_interest += daily_interest

        records.append({
            "Date"                  : dt,
            "Spot_Price"            : round(S, 2),
            "F_settle"              : round(F, 2),
            "F_theoretical"         : round(F_theo, 2),
            "F_prev"                : round(prev_F, 2),
            "MTM_PnL"               : round(mtm, 2),
            "Margin_Account"        : round(margin_account, 2),
            "Req_Maint_Margin"      : round(req_maint, 2),
            "Req_Init_Margin"       : round(req_init, 2),
            "Margin_Call"           : round(margin_call, 2),
            "Cash_Buffer"           : round(cash, 2),
            "Borrow_Today"          : round(borrow_today, 2),
            "Cumul_Borrow"          : round(cumulative_borrow, 2),
            "Cumul_Interest"        : round(cumulative_interest, 2),
        })
        prev_F = F

    df_sim = pd.DataFrame(records).set_index("Date")

    # ── Final P&L ────────────────────────────────────────────────────────
    # Total futures P&L = (F_final - F_entry) * lot * contracts
    F_final = float(df_sim["F_settle"].iloc[-1])
    gross_pnl = (F_final - F_entry) * lot_size * num_contracts
    net_pnl   = gross_pnl - cumulative_interest

    print(f"\n  ── Final Results: {expiry_label} ──")
    print(f"  F_entry   : ₹{F_entry:.2f}")
    print(f"  F_final   : ₹{F_final:.2f}")
    print(f"  Gross P&L : ₹{gross_pnl:,.2f}")
    print(f"  Interest  : ₹{cumulative_interest:,.2f}")
    print(f"  Net P&L   : ₹{net_pnl:,.2f}")

    # ── Forward Contract Comparison ───────────────────────────────────────
    # Forward: No daily MTM, single settlement at 31 Jan 2026
    # No margin calls → no borrowing
    forward_pnl = gross_pnl   # Same total price exposure
    print(f"\n  ── Forward Contract Comparison ──")
    print(f"  Forward P&L (pre-interest) : ₹{forward_pnl:,.2f}")
    print(f"  Futures P&L (net of borrow): ₹{net_pnl:,.2f}")
    print(f"  Difference (Fwd - Fut net) : ₹{forward_pnl - net_pnl:,.2f}")
    print(f"  Key difference: Forward has no margin calls, no borrowing cost.")
    print(f"  If no borrowing was needed, P&L is identical (both ₹{gross_pnl:,.2f}).")
    print(f"  With borrowing: Futures costs ₹{cumulative_interest:,.2f} more.")

    # Append summary to DataFrame
    df_sim.attrs["F_entry"]       = F_entry
    df_sim.attrs["F_final"]       = F_final
    df_sim.attrs["gross_pnl"]     = gross_pnl
    df_sim.attrs["net_pnl"]       = net_pnl
    df_sim.attrs["forward_pnl"]   = forward_pnl
    df_sim.attrs["num_contracts"] = num_contracts
    df_sim.attrs["lot_size"]      = lot_size
    df_sim.attrs["cumul_interest"]= cumulative_interest
    df_sim.attrs["cumul_borrow"]  = cumulative_borrow

    return df_sim


# ─── Run simulation for Feb 2026 futures ──────────────────────────────────
df_feb = run_margin_simulation(
    jan_spot, EXP_FEB26, "Feb2026",
    LOT_SIZES["ETERNAL"], FUTURES_CAPITAL,
    INIT_MARGIN_PCT, MAINT_MARGIN_PCT,
    CASH_BUFFER, BORROW_RATE_PA,
    actual_settle=feb_settle   # NSE Bhavcopy settle prices [Ref 2]
)
df_feb.to_csv(f"{OUTPUT_DIR}/C_margin_feb2026.csv")
print(f"\n  Saved → {OUTPUT_DIR}/C_margin_feb2026.csv")

# ─── Run simulation for Mar 2026 futures ──────────────────────────────────
df_mar = run_margin_simulation(
    jan_spot, EXP_MAR26, "Mar2026",
    LOT_SIZES["ETERNAL"], FUTURES_CAPITAL,
    INIT_MARGIN_PCT, MAINT_MARGIN_PCT,
    CASH_BUFFER, BORROW_RATE_PA,
    actual_settle=mar_settle   # NSE Bhavcopy settle prices [Ref 2]
)
df_mar.to_csv(f"{OUTPUT_DIR}/C_margin_mar2026.csv")
print(f"\n  Saved → {OUTPUT_DIR}/C_margin_mar2026.csv")


# ─── Plot: Margin Account Evolution ───────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for col_idx, (df_sim, label) in enumerate([(df_feb, "Feb 2026"), (df_mar, "Mar 2026")]):
    ax1 = axes[0, col_idx]
    ax2 = axes[1, col_idx]

    ax1.plot(df_sim.index, df_sim["Margin_Account"],     label="Margin Account",     color="#2a9d8f")
    ax1.plot(df_sim.index, df_sim["Req_Maint_Margin"],   label="Maintenance Margin", color="#e63946", linestyle="--")
    ax1.plot(df_sim.index, df_sim["Req_Init_Margin"],    label="Initial Margin",     color="#f4a261", linestyle="-.")
    ax1.set_title(f"Margin Account — {label} Futures")
    ax1.set_ylabel("₹")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    ax2.bar(df_sim.index, df_sim["MTM_PnL"],
            color=["#2a9d8f" if v >= 0 else "#e63946" for v in df_sim["MTM_PnL"]])
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title(f"Daily MTM P&L — {label} Futures")
    ax2.set_ylabel("₹")
    ax2.grid(alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/C_margin_account_plots.png", dpi=150)
plt.close()
print(f"  Saved → {OUTPUT_DIR}/C_margin_account_plots.png")


# ─── Final Summary Report ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  FINAL SUMMARY")
print("=" * 70)

for df_sim, label in [(df_feb, "Feb 2026"), (df_mar, "Mar 2026")]:
    nc  = df_sim.attrs["num_contracts"]
    ls  = df_sim.attrs["lot_size"]
    gp  = df_sim.attrs["gross_pnl"]
    np_ = df_sim.attrs["net_pnl"]
    fp  = df_sim.attrs["forward_pnl"]
    bi  = df_sim.attrs["cumul_interest"]
    bb  = df_sim.attrs["cumul_borrow"]
    fe  = df_sim.attrs["F_entry"]
    ff  = df_sim.attrs["F_final"]

    print(f"\n  {label} Futures:")
    print(f"    Contracts     : {nc} × {ls} shares = {nc*ls} total shares")
    print(f"    F_entry       : ₹{fe:.2f}")
    print(f"    F_final       : ₹{ff:.2f}")
    print(f"    Gross P&L     : ₹{gp:>12,.2f}")
    print(f"    Borrow Amount : ₹{bb:>12,.2f}")
    print(f"    Interest Cost : ₹{bi:>12,.2f}")
    print(f"    Net P&L (Fut) : ₹{np_:>12,.2f}")
    print(f"    P&L (Forward) : ₹{fp:>12,.2f}")
    print(f"    Diff(Fwd-Fut) : ₹{fp-np_:>12,.2f}  ← borrowing cost saved by forward")

print("\n" + "=" * 70)
print("  OUTPUT FILES:")
for fname in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, fname))
    print(f"    {OUTPUT_DIR}/{fname}  ({size:,} bytes)")

print("""
═══════════════════════════════════════════════════════════════════════
  IMPORTANT NOTES FOR SUBMISSION
═══════════════════════════════════════════════════════════════════════
  1. Section B: Fill in actual futures prices from NSE Bhavcopy:
       https://www.nseindia.com/all-reports  → F&O Bhav Copy (CSV)
     Search for symbol 'ETERNAL' in the downloaded CSV.
     Paste closing futures prices into B_futures_comparison.csv under
     'F_actual_Feb2026' and 'F_actual_Mar2026' columns.

  2. Section C uses actual NSE Bhavcopy settle prices (F_settle column)
     for daily MTM and margin calls. The F_theoretical column is retained
     as a reference (cost-of-carry model) for comparison purposes.

  3. All rates and lot sizes should be cross-verified with:
       - NSE F&O Contract Specs: nseindia.com
       - RBI T-bill Yields: rbi.org.in
       - SBI MCLR: sbi.co.in
═══════════════════════════════════════════════════════════════════════
""")
