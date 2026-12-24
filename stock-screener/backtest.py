"""שלב 1: בדיקה על נתוני עבר (Backtest). אין כאן שום חיבור לכסף אמיתי.

הנחות:
- נתונים יומיים. האות מחושב בסגירת יום t, והעסקה מתבצעת בפתיחת יום t+1 (ללא הצצה לעתיד).
- לונג בלבד, פוזיציה מלאה בכל מניה (או 0).
- עלויות: עמלה + החלקת מחיר, לכל כיוון (קנייה / מכירה).
הרצה:  python backtest.py --tickers TEVA.TA,ICL.TA,NICE.TA --years 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

DAYS = 252


# ---------- אסטרטגיות: מחזירות סדרה של 0/1 (פוזיציה רצויה בסוף היום) ----------
def sma_cross(df, fast=50, slow=200):
    c = df["Close"]
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(int)


def rsi_dip(df, n=2, entry=10, exit_=60, trend=200):
    """קנייה בנסיגה חדה בתוך מגמת עלייה, יציאה כשה-RSI מתאושש."""
    c = df["Close"]
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    ok = (c > c.rolling(trend).mean()).values
    r = rsi.values
    pos = np.zeros(len(c), dtype=int)
    cur = 0
    for i in range(len(c)):
        if np.isnan(r[i]):
            pos[i] = 0
            continue
        if cur == 0 and r[i] < entry and ok[i]:
            cur = 1
        elif cur == 1 and r[i] > exit_:
            cur = 0
        pos[i] = cur
    return pd.Series(pos, index=c.index)


def breakout(df, n=20, exit_n=10):
    c = df["Close"].values
    hi = pd.Series(c).rolling(n).max().shift(1).values
    lo = pd.Series(c).rolling(exit_n).min().shift(1).values
    pos = np.zeros(len(c), dtype=int)
    cur = 0
    for i in range(len(c)):
        if cur == 0 and not np.isnan(hi[i]) and c[i] > hi[i]:
            cur = 1
        elif cur == 1 and not np.isnan(lo[i]) and c[i] < lo[i]:
            cur = 0
        pos[i] = cur
    return pd.Series(pos, index=df.index)


STRATEGIES = {
    "חציית ממוצעים (SMA)": (sma_cross, {"fast": 50, "slow": 200}),
    "קנייה בנסיגה (RSI)": (rsi_dip, {"n": 2, "entry": 10, "exit_": 60, "trend": 200}),
    "פריצת שיא (Breakout)": (breakout, {"n": 20, "exit_n": 10}),
}


# ---------- מנוע ----------
def run_single(df, signal, cost_per_side=0.002):
    """תשואה יומית נטו. cost_per_side: עמלה + החלקה כשבר (0.002 = 0.2% לכל כיוון)."""
    o, c = df["Open"], df["Close"]
    held = signal.shift(1).fillna(0).astype(int)      # הפוזיציה שמוחזקת במהלך היום
    prev = held.shift(1).fillna(0).astype(int)
    c1 = c.shift(1)
    ret = np.where((prev == 1) & (held == 1), c / c1 - 1,
          np.where((prev == 0) & (held == 1), c / o - 1,
          np.where((prev == 1) & (held == 0), o / c1 - 1, 0.0)))
    ret = pd.Series(ret, index=df.index).fillna(0.0)
    trades = (held != prev).astype(int)
    ret = ret - trades * cost_per_side
    return ret, held, trades


def trade_returns(ret, held):
    """תשואה לכל עסקה (מקטעים רצופים של החזקה)."""
    seg = (held != held.shift(1)).cumsum()
    out = [(1 + ret[(seg == s) & (held == 1)]).prod() - 1 for s in seg[held == 1].unique()]
    return np.array(out)


def metrics(ret, held=None, trades=None):
    ret = ret.fillna(0.0)
    if len(ret) < 30:
        return {}
    eq = (1 + ret).cumprod()
    years = len(ret) / DAYS
    dd = (eq / eq.cummax() - 1).min()
    sd = ret.std()
    m = {"total_ret_pct": (eq.iloc[-1] - 1) * 100,
         "cagr_pct": (eq.iloc[-1] ** (1 / years) - 1) * 100 if eq.iloc[-1] > 0 else -100.0,
         "max_dd_pct": dd * 100,
         "sharpe": ret.mean() / sd * np.sqrt(DAYS) if sd > 0 else np.nan}
    if held is not None:
        tr = trade_returns(ret, held)
        m["trades"] = len(tr)
        m["win_rate_pct"] = (tr > 0).mean() * 100 if len(tr) else np.nan
        m["time_in_market_pct"] = held.mean() * 100
    return m


def fetch_history(tickers, years=8, workers=8):
    import yfinance as yf

    def one(t):
        try:
            h = yf.Ticker(t).history(period=f"{years}y", auto_adjust=True)
            return t, h[["Open", "High", "Low", "Close", "Volume"]].dropna() if not h.empty else None
        except Exception:
            return t, None
    with ThreadPoolExecutor(workers) as ex:
        return {t: h for t, h in ex.map(one, tickers) if h is not None and len(h) > 300}


def backtest(data, strategy, params=None, cost_per_side=0.002, oos_fraction=0.3):
    """מריץ על כל המניות. מחזיר: טבלה לכל מניה, עקומת תיק (שווה משקל), מדדים בתוך/מחוץ למדגם."""
    fn, default = STRATEGIES[strategy]
    params = {**default, **(params or {})}
    rows, rets, bh_rets = [], {}, {}
    for t, df in data.items():
        sig = fn(df, **params)
        ret, held, trades = run_single(df, sig, cost_per_side)
        m = metrics(ret, held, trades)
        bh = df["Close"].pct_change().fillna(0.0)
        mb = metrics(bh)
        rows.append({"ticker": t, **m, "buyhold_cagr_pct": mb.get("cagr_pct"),
                     "cost_paid_pct": trades.sum() * cost_per_side * 100})
        rets[t], bh_rets[t] = ret, bh
    port = pd.DataFrame(rets).mean(axis=1)          # תיק שווה משקל, איזון יומי (פישוט)
    bh_port = pd.DataFrame(bh_rets).mean(axis=1)
    cut = int(len(port) * (1 - oos_fraction))
    split = {"in_sample": metrics(port.iloc[:cut]), "out_of_sample": metrics(port.iloc[cut:]),
             "buyhold_out_of_sample": metrics(bh_port.iloc[cut:])}
    return (pd.DataFrame(rows), (1 + port).cumprod(), (1 + bh_port).cumprod(),
            metrics(port), metrics(bh_port), split)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", required=True)
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--cost", type=float, default=0.2, help="עלות לכיוון באחוזים (עמלה+החלקה)")
    a = ap.parse_args()
    data = fetch_history([t.strip() for t in a.tickers.split(",")], a.years)
    for name in STRATEGIES:
        tbl, eq, bh, m, mb, sp = backtest(data, name, cost_per_side=a.cost / 100)
        print(f"\n=== {name} ===")
        print(f"אסטרטגיה: CAGR {m['cagr_pct']:.1f}%  ירידה מקס' {m['max_dd_pct']:.1f}%  שארפ {m['sharpe']:.2f}")
        print(f"קנה-והחזק: CAGR {mb['cagr_pct']:.1f}%  ירידה מקס' {mb['max_dd_pct']:.1f}%  שארפ {mb['sharpe']:.2f}")
        print(f"בתוך המדגם CAGR {sp['in_sample'].get('cagr_pct', float('nan')):.1f}% | "
              f"מחוץ למדגם {sp['out_of_sample'].get('cagr_pct', float('nan')):.1f}% "
              f"(קנה-והחזק באותה תקופה {sp['buyhold_out_of_sample'].get('cagr_pct', float('nan')):.1f}%)")
