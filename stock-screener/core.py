"""ליבת הניתוח - ללא תלות ב-Streamlit."""
import operator
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
import yfinance as yf


def load_rules(path="rules.yaml"):
    import os
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _ret(s, n):
    return s.iloc[-1] / s.iloc[-n - 1] - 1 if len(s) > n else np.nan


def fetch_one(ticker):
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="2y", auto_adjust=True)
        if hist is None or hist.empty:
            return None
        try:
            info = t.info or {}
        except Exception:
            info = {}
        return {"ticker": ticker, "hist": hist, "info": info}
    except Exception:
        return None


def fetch_all(tickers, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(fetch_one, tickers))
    return {r["ticker"]: r for r in res if r}


def fetch_benchmark(symbol):
    try:
        h = yf.Ticker(symbol).history(period="2y", auto_adjust=True)
        return h["Close"].dropna() if not h.empty else None
    except Exception:
        return None


def compute_metrics(data):
    rows = []
    for tk, d in data.items():
        h, info = d["hist"], d["info"]
        c = h["Close"].dropna()
        if len(c) < 60:
            continue
        k = 0.01 if info.get("currency") == "ILA" else 1.0  # מחירים באגורות -> שקלים
        r = c.pct_change().dropna()
        s200 = c.rolling(200).mean().iloc[-1] if len(c) >= 200 else np.nan
        mcap = info.get("marketCap")
        rg = info.get("revenueGrowth")
        rows.append({
            "ticker": tk,
            "name": info.get("shortName") or tk,
            "sector": info.get("sector") or "לא ידוע",
            "price": c.iloc[-1] * k,
            "mcap_m": mcap / 1e6 if mcap else np.nan,
            "pe": info.get("trailingPE", np.nan),
            "de_pct": info.get("debtToEquity", np.nan),
            "rev_growth_pct": rg * 100 if rg is not None else np.nan,
            "ret_1m": _ret(c, 21),
            "ret_3m": _ret(c, 63),
            "ret_12m": _ret(c, 252),
            "vol_pct": r.tail(252).std() * np.sqrt(252) * 100,
            "avg_value_m": (h["Close"] * h["Volume"]).tail(30).mean() * k / 1e6,
            "sma50": c.rolling(50).mean().iloc[-1] * k,
            "sma200": s200 * k,
            "rsi": rsi(c).iloc[-1],
        })
    df = pd.DataFrame(rows)
    for col in ("pe", "de_pct", "rev_growth_pct", "mcap_m"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# (שם כלל, עמודה, אופרטור)
SPECS = [
    ("min_market_cap_m", "mcap_m", operator.ge),
    ("max_pe", "pe", operator.le),
    ("max_debt_to_equity_pct", "de_pct", operator.le),
    ("min_revenue_growth_pct", "rev_growth_pct", operator.ge),
    ("max_volatility_pct", "vol_pct", operator.le),
    ("min_avg_daily_value_m", "avg_value_m", operator.ge),
    ("min_rsi", "rsi", operator.ge),
    ("max_rsi", "rsi", operator.le),
]


def apply_rules(df, rules):
    if df.empty:
        return df
    f = rules.get("filters", {}) or {}
    strict = bool(rules.get("strict_missing", False))
    checks = {}
    if f.get("sectors"):
        checks["sectors"] = df["sector"].isin(f["sectors"])
    for name, col, op in SPECS:
        v = f.get(name)
        if v is None:
            continue
        checks[name] = df[col].apply(lambda x: strict if pd.isna(x) else bool(op(x, v)))
    if f.get("require_above_sma200"):
        checks["above_sma200"] = df.apply(
            lambda r: strict if pd.isna(r.sma200) else r.price > r.sma200, axis=1)

    chk = pd.DataFrame(checks, index=df.index) if checks else pd.DataFrame(index=df.index)
    out = df.copy()
    out["passed"] = chk.all(axis=1) if checks else True
    out["failed_rules"] = chk.apply(lambda r: ", ".join(k for k, ok in r.items() if not ok), axis=1) \
        if checks else ""
    frac = chk.mean(axis=1) if checks else pd.Series(1.0, index=df.index)

    w = rules.get("weights", {}) or {}
    mom = out["ret_3m"].rank(pct=True).fillna(0)
    trend = ((out.price > out.sma50) & (out.sma50 > out.sma200)).astype(float)
    out["score"] = 100 * (w.get("criteria", .4) * frac + w.get("momentum", .35) * mom
                          + w.get("trend", .25) * trend)
    return out.sort_values(["passed", "score"], ascending=False).reset_index(drop=True)


def sector_summary(df, bench_close=None):
    if df.empty:
        return df
    g = df.groupby("sector").agg(
        stocks=("ticker", "count"),
        passed=("passed", "sum"),
        ret_1m=("ret_1m", "mean"),
        ret_3m=("ret_3m", "mean"),
        ret_12m=("ret_12m", "mean"),
        avg_pe=("pe", "median"),
        avg_score=("score", "mean"),
    ).reset_index()
    if bench_close is not None and len(bench_close) > 63:
        g["vs_bench_3m"] = g["ret_3m"] - _ret(bench_close, 63)
    return g.sort_values("ret_3m", ascending=False)


def fetch_news(query, n=8):
    """כותרות מ-Google News (RSS) בעברית."""
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(query)
           + "&hl=he&gl=IL&ceid=IL:he")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            root = ET.fromstring(r.read())
        return [{"title": i.findtext("title"), "link": i.findtext("link"),
                 "date": i.findtext("pubDate")} for i in root.iter("item")][:n]
    except Exception:
        return []
