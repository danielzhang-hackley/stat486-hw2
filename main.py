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

#%%
# Question 4
