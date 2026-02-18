#%%
import numpy as np
import pandas as pd
import yfinance as yf
import time as time
from tqdm import tqdm

#%%
# Question 1: Daniel Zhang
selected_tickers = {}
comp_tickers     = {}

for ticker in tqdm(("LLY", "NVO")):
    selected_tickers[ticker] = yf.Ticker(ticker)
    time.sleep(0.5)

for ticker in tqdm(("AZN", "RHHBY", "MRK", "PFE", "AMGN", "JNJ", "NVS")):
    comp_tickers[ticker] = yf.Ticker(ticker)
    time.sleep(0.5)

#%%
def ev_ebitda(ticker: yf.Ticker):
    """Enterprise Value / EBITDA"""
    ev = ticker.info["enterpriseValue"]
    ebitda = ticker.info["ebitda"]

    if ev and ebitda and ebitda != 0:
        return ev / ebitda

    return None


def ev_revenue(ticker: yf.Ticker):
    """Enterprise Value / Revenue"""
    ev = ticker.info["enterpriseValue"]
    revenue = ticker.info["totalRevenue"]

    if ev and revenue and revenue != 0:
        return ev / revenue

    return None


def trail_pe(ticker: yf.Ticker):
    """Trailing P/E ratio"""
    return ticker.info["trailingPE"]


def forward_pe(ticker: yf.Ticker):
    """Forward P/E ratio"""
    return ticker.info["forwardPE"]


def peg(ticker: yf.Ticker):
    """PEG ratio = P/E / earnings growth"""
    return ticker.info["trailingPegRatio"]
    

def price_sales(ticker: yf.Ticker):
    """Price / Sales"""
    return ticker.info["priceToSalesTrailing12Months"]


def price_book(ticker: yf.Ticker):
    """Price / Book"""
    return ticker.info["priceToBook"]

#%%
# Check under/overvalued compared to comps
def combine_metrics(ticker, metrics, weights=None):
    if weights is None:
        weights = [1 for _ in range(len(metrics))]
    
    result = 0
    for metric, weight in zip(metrics, weights):
        result += metric(ticker) * weight
    
    return result

metrics = (
    ev_ebitda,
    ev_revenue,
    trail_pe,
    forward_pe,
    peg,
    price_sales,
    price_book
)

selected_values = {}
comp_values = []
for ticker in selected_tickers:
    selected_values[ticker] = combine_metrics(selected_tickers[ticker], metrics)
for ticker in comp_tickers:
    comp_values.append(combine_metrics(comp_tickers[ticker], metrics))

print(f"Average value for comps: {sum(comp_values) / len(comp_values)}")
print(f"Value for LLY: {selected_values['LLY']}")
print(f"Value for NVO: {selected_values['NVO']}")

#%%
# Quality metrics
def roc_8yr(ticker: yf.Ticker):
    ebit = ticker.financials.T.head(8)["EBIT"]
    
    balance = ticker.balance_sheet.T.head(8)
    net_debt = balance["Net Debt"]
    equity = balance["Stockholders Equity"]

    roc = ((ebit * (1 - 0.21)) / (net_debt + equity)).values
    roc = roc[~np.isnan(roc)]

    return np.prod(1 + roc)**(1/len(roc)) - 1
    

def mg_8yr(ticker: yf.Ticker):
    """margin growth = (\\prod_{t=1}^7 1 + \\frac{GM_{t+1}}{GM_t})^{1/7} - 1"""
    income = ticker.financials.T.head(9)
    gm = (income["Total Revenue"] - income["Cost Of Revenue"]) / income["Total Revenue"]
    
    # dates are latest to earliest
    factors = gm[:-1].values / gm[1:].values
    factors = factors[~np.isnan(factors)]
    
    return np.prod(1 + factors / factors)**(1/len(factors)) - 1

print(f"Quality metric for LLY: {combine_metrics(selected_tickers['LLY'], (roc_8yr, mg_8yr))}")
print(f"Quality metric for NVO: {combine_metrics(selected_tickers['NVO'], (roc_8yr, mg_8yr))}")


#%%
# Question 2

sectors = {
    'Technology': 'XLK', 'Health Care': 'XLV', 'Financials': 'XLF',
    'Real Estate': 'XLRE', 'Energy': 'XLE', 'Materials': 'XLB',
    'Cons. Discretionary': 'XLY', 'Industrials': 'XLI', 'Utilities': 'XLU',
    'Cons. Staples': 'XLP', 'Communication': 'XLC'
}

data = []
for name, ticker in sectors.items():
    info = yf.Ticker(ticker).info
    metrics = {
        'Sector': name,
        'EV/EBITDA': info.get('enterpriseToEbitda'),
        'EV/Revenue': info.get('enterpriseToRevenue'),
        'Trailing P/E': info.get('trailingPE'),
        'Forward P/E': info.get('forwardPE'),
        'PEG Ratio': info.get('pegRatio'),
        'Price/Sales': info.get('priceToSalesTrailing12Months'),
        'Price/Book': info.get('priceToBook')
    }
    data.append(metrics)

df = pd.DataFrame(data).set_index('Sector')
df['Total_Valuation_Score'] = df.sum(axis=1)

print("\n--GICS Sector Relative Valuation")
print(df['Total_Valuation_Score'].sort_values())

mean_val = df['Total_Valuation_Score'].mean()
print(f"\nSector Average Score: {mean_val:.2f}")

#%%
# Question 3
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

df = pd.read_excel("ie_data.xls", sheet_name="Data", skiprows=7)
print(df.head())

def find_col(df, keywords):
    cols = list(df.columns)
    lk = [c.lower() for c in cols]
    for k in keywords:
        for i, c in enumerate(lk):
            if k in c:
                return cols[i]
    return None

# Parse Shiller date format YYYY.MM into proper datetime index
date_col = df.columns[0]
df[date_col] = df[date_col].astype(str).str.strip()
# split on '.', handle cases without month
parts = df[date_col].str.split(".", expand=True)
years = parts[0]
months = parts[1].fillna("01").str.zfill(2)
df.index = pd.to_datetime(years + "-" + months + "-01", errors="coerce")
df = df[~df.index.isna()].sort_index()

# locate columns (robust heuristics)
price_col = find_col(df, ["price", "sp", "s&p", "s&p composite"])
earn_col = find_col(df, ["earn", "realearn", "real earnings", "earnings"])
cape_col  = find_col(df, ["cape", "pe10", "p/e10"])

if price_col is None or earn_col is None:
    raise RuntimeError("Could not locate price or earnings columns in the Shiller DataFrame. Columns found: " + ", ".join(df.columns))

# coerce numeric, handle '.' markers
price = pd.to_numeric(df[price_col].replace('.', pd.NA), errors="coerce").astype(float)
earn  = pd.to_numeric(df[earn_col].replace('.', pd.NA), errors="coerce").astype(float)

# trailing P/E (price / earnings)
trailing_pe = price / earn.replace({0: pd.NA})

# CAPE: use column if present else compute price / 10yr avg earnings
if cape_col is not None:
    cape = pd.to_numeric(df[cape_col].replace('.', pd.NA), errors="coerce").astype(float)
else:
    avg_10yr = earn.rolling(window=120, min_periods=60).mean()
    cape = price / avg_10yr.replace({0: pd.NA})

# assemble result DF
res = pd.DataFrame({
    "price": price,
    "earnings": earn,
    "trailing_pe": trailing_pe,
    "cape": cape
}).dropna(subset=["trailing_pe", "cape"], how="all")

# compute 120-month (10-year) moving averages and z-scores
MA = 120
res["pe_ma"] = res["trailing_pe"].rolling(window=MA, min_periods=24).mean()
res["cape_ma"] = res["cape"].rolling(window=MA, min_periods=24).mean()
res["pe_z"] = (res["trailing_pe"] - res["trailing_pe"].mean()) / res["trailing_pe"].std()
res["cape_z"] = (res["cape"] - res["cape"].mean()) / res["cape"].std()

# identify sustained periods (>= 36 months)
def identify_periods(series, long_mean, min_months=36):
    s = series.dropna()
    state = (s > long_mean).astype(int) - (s < long_mean).astype(int)  # 1 over, -1 under, 0 near
    periods = []
    cur = None; start = None; prev = None
    for idx, st in state.items():
        if st != cur:
            if cur is not None:
                periods.append((cur, start, prev))
            cur = st; start = idx
        prev = idx
    if cur is not None:
        periods.append((cur, start, prev))
    # filter by min duration
    out = []
    for st, sidx, eidx in periods:
        if (eidx - sidx).days >= 30 * min_months:
            out.append(("Overvalued" if st==1 else "Undervalued" if st==-1 else "Near", sidx.date(), eidx.date()))
    return out

pe_mean = res["trailing_pe"].mean()
cape_mean = res["cape"].mean()
pe_periods = identify_periods(res["trailing_pe"], pe_mean)
cape_periods = identify_periods(res["cape"], cape_mean)

# save results
res.to_csv("shiller_pe_cape_series.csv")
with open("shiller_pe_cape_periods.txt", "w") as f:
    f.write(f"Latest date: {res.index[-1].date()}\n")
    f.write(f"Trailing P/E latest: {res['trailing_pe'].iloc[-1]:.2f}, mean {pe_mean:.2f}, z {res['pe_z'].iloc[-1]:.2f}\n")
    f.write(f"CAPE latest: {res['cape'].iloc[-1]:.2f}, mean {cape_mean:.2f}, z {res['cape_z'].iloc[-1]:.2f}\n\n")
    f.write("Sustained Trailing P/E periods (>=36 months):\n")
    if pe_periods:
        for p in pe_periods: f.write(f"- {p[0]}: {p[1]} -> {p[2]}\n")
    else:
        f.write("None\n")
    f.write("\nSustained CAPE periods (>=36 months):\n")
    if cape_periods:
        for p in cape_periods: f.write(f"- {p[0]}: {p[1]} -> {p[2]}\n")
    else:
        f.write("None\n")

# print summary and verdicts
print("Latest date:", res.index[-1].date())
print(f"Trailing P/E: {res['trailing_pe'].iloc[-1]:.2f} (mean {pe_mean:.2f}, z {res['pe_z'].iloc[-1]:.2f})")
print(f"CAPE: {res['cape'].iloc[-1]:.2f} (mean {cape_mean:.2f}, z {res['cape_z'].iloc[-1]:.2f})")
def status_from_z(z, ratio):
    if z > 0.5: return "Overvalued" if ratio in ("cape","pe") else "Undervalued"
    if z < -0.5: return "Undervalued" if ratio in ("cape","pe") else "Overvalued"
    return "Near average"
print("Trailing P/E status:", status_from_z(res['pe_z'].iloc[-1], "pe"))
print("CAPE status:", status_from_z(res['cape_z'].iloc[-1], "cape"))

# plot both series vs MA
fig, axes = plt.subplots(2,1, figsize=(12,8), sharex=True)
axes[0].plot(res.index, res["trailing_pe"], label="Trailing P/E", color="tab:blue")
axes[0].plot(res.index, res["pe_ma"], label=f"{MA}-month MA", color="tab:orange")
axes[0].axhline(pe_mean, color="gray", linestyle="--", label="Long-term mean")
axes[0].set_title("S&P500 Trailing P/E vs 10-year MA")
axes[0].legend(); axes[0].grid(True)
axes[1].plot(res.index, res["cape"], label="Shiller CAPE", color="tab:green")
axes[1].plot(res.index, res["cape_ma"], label=f"{MA}-month MA", color="tab:red")
axes[1].axhline(cape_mean, color="gray", linestyle="--", label="Long-term mean")
axes[1].set_title("Shiller CAPE vs 10-year MA")
axes[1].legend(); axes[1].grid(True)
axes[-1].xaxis.set_major_formatter(DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("shiller_pe_cape_plot.png", dpi=150)
plt.show()
#%%
# Question 4 

# Will be using the VOO P/E and the VIX to measure both valuation and volatility.
# Current Volatility and Valuation 
vix = yf.Ticker("^VIX")
current_vol = vix.history(period="1d")['Close'].iloc[-1]
print(current_vol)

voo = yf.Ticker("VOO")
info = voo.info

pe_ratio = info.get('forwardPE') or info.get('priceToEarnings') or info.get('trailingPE') 
print(pe_ratio)


# Historic Averages
#Historical average derived from Yahoo finance website as package couldn't scrape it

historic_pe_avg = 15.5

sdto = info.get('trailingPE') 

vix_total_hist = vix.history(period="max")
historic_vix_avg = vix_total_hist['Close'].mean()

print(historic_vix_avg)

# As the current VIX and PE ratios are significantly higher than the long running averages
# We can conclude that we are in a high bolatiltiy- high valuation regime.
# Our value strategy should be more bearish as as the valuations are already high and with high volatility it could easily lead to crashes.
# Our strategy could try an capture companeis we believe are overvalued compared to the market and therefore will see
# a larger correction when the market corrects in the future. 
