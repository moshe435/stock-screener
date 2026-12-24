"""נוסחת הקסם (ג'ואל גרינבלט): דירוג משולב של תשואה על ההון (ROC) ותשואת רווחים (EBIT/EV).
ROC = EBIT / (הון חוזר + רכוש קבוע נטו).   Earnings Yield = EBIT / שווי פעילות (EV).
הנתונים מ-Yahoo, שנתיים, ולא תמיד זמינים למניות ישראליות - מניה בלי נתונים מדולגת.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

EXCLUDED_SECTORS = ["Financial Services", "Utilities"]  # גרינבלט ממליץ להחריג פיננסים ותשתיות


def _row(df, names):
    """הערך האחרון של השורה הראשונה שקיימת (לפי שמות אפשריים) ב-DataFrame של yfinance."""
    if df is None or getattr(df, "empty", True):
        return np.nan
    for n in names:
        if n in df.index:
            s = df.loc[n].dropna()
            if len(s):
                return float(s.iloc[0])
    return np.nan


def extract(info, income, balance):
    """מחשב EBIT, הון מושקע ו-EV מהנתונים הגולמיים. פונקציה נקייה, ניתנת לבדיקה."""
    ebit = _row(income, ["EBIT", "Operating Income"])
    ca = _row(balance, ["Current Assets", "Total Current Assets"])
    cl = _row(balance, ["Current Liabilities", "Total Current Liabilities"])
    ppe = _row(balance, ["Net PPE", "Property Plant Equipment Net"])
    if not np.isnan(ca) and not np.isnan(cl) and not np.isnan(ppe):
        capital = (ca - cl) + ppe                      # ההגדרה של גרינבלט
    else:
        capital = _row(balance, ["Invested Capital"])  # קירוב אם חסרות שורות
    ev = info.get("enterpriseValue")
    ev = float(ev) if ev else np.nan
    return {"ebit": ebit, "capital": capital, "ev": ev,
            "roc": ebit / capital if capital and capital > 0 else np.nan,
            "earnings_yield": ebit / ev if ev and ev > 0 else np.nan}


def _fetch(ticker):
    import yfinance as yf
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        row = extract(info, t.income_stmt, t.balance_sheet)
        return {"ticker": ticker, "name": info.get("shortName", ticker),
                "sector": info.get("sector", "לא ידוע"), "mcap_m": (info.get("marketCap") or np.nan) / 1e6, **row}
    except Exception:
        return None


def fetch_fundamentals(tickers, workers=6):
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(_fetch, tickers) if r]
    return pd.DataFrame(rows)


def rank_magic(df, min_mcap_m=0, excluded=EXCLUDED_SECTORS, top=30):
    """דירוג: 1 = הכי טוב בכל מדד. הציון המשולב = סכום שני הדירוגים (נמוך = טוב)."""
    if df.empty:
        return df
    d = df[~df.sector.isin(excluded)]
    d = d[(d.ebit > 0) & (d.capital > 0) & (d.ev > 0)]
    d = d[d.mcap_m.fillna(0) >= min_mcap_m].copy()
    if d.empty:
        return d
    d["rank_roc"] = d.roc.rank(ascending=False, method="min")
    d["rank_ey"] = d.earnings_yield.rank(ascending=False, method="min")
    d["magic_rank"] = d.rank_roc + d.rank_ey
    return d.sort_values(["magic_rank", "earnings_yield"], ascending=[True, False]).head(top).reset_index(drop=True)
