"""ניתוח טכני: אינדיקטורים, רמות תמיכה/התנגדות, סיכום אותות וסורק לכל הרשימה.
הכל תיאור מצב של המחיר ולא המלצה. ראיות לכך שאינדיקטורים לבדם מנבאים תשואה הן חלשות -
כדי לבדוק רעיון אמיתי, השתמש בלשונית "בדיקת אסטרטגיה" על נתוני עבר.
"""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.where(~((dn == 0) & (up > 0)), 100.0)


def macd(s, fast=12, slow=26, sig=9):
    line = ema(s, fast) - ema(s, slow)
    signal = ema(line, sig)
    return line, signal, line - signal


def bollinger(s, n=20, k=2.0):
    m = sma(s, n)
    sd = s.rolling(n).std()
    return m - k * sd, m, m + k * sd


def atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    d = df.copy()
    c = d["Close"]
    for n in (20, 50, 200):
        d[f"sma{n}"] = sma(c, n)
    d["bb_lo"], d["bb_mid"], d["bb_up"] = bollinger(c)
    d["rsi"] = rsi(c)
    d["macd"], d["macd_sig"], d["macd_hist"] = macd(c)
    d["atr"] = atr(d)
    d["vol_avg20"] = d["Volume"].rolling(20).mean()
    return d


def levels(df, window=5, lookback=250, n=3):
    """רמות תמיכה/התנגדות מתוך שיאים ושפלים מקומיים (פיבוטים) בשנה האחרונה."""
    d = df.tail(lookback)
    hi, lo, price = d["High"], d["Low"], d["Close"].iloc[-1]
    w = 2 * window + 1
    ph = hi[(hi == hi.rolling(w, center=True).max())].iloc[:-window] if len(d) > w else hi.iloc[0:0]
    pl = lo[(lo == lo.rolling(w, center=True).min())].iloc[:-window] if len(d) > w else lo.iloc[0:0]
    def merge(vals):  # מאחד רמות שקרובות פחות מ-1% זו לזו
        out = []
        for v in vals:
            if not out or abs(v / out[-1] - 1) > 0.01:
                out.append(float(v))
        return out
    res = merge(sorted(v for v in ph.values if v > price))[:n]
    sup = merge(sorted((v for v in pl.values if v < price), reverse=True))[:n]
    return {"support": sup, "resistance": res}


def _cross_recent(a, b, bars):
    """האם a חצתה את b בכוון כלשהו ב-bars הימים האחרונים: מחזיר 'up'/'down'/None."""
    diff = (a - b).dropna().tail(bars + 1)
    if len(diff) < 2:
        return None
    s = np.sign(diff.values)
    for i in range(len(s) - 1, 0, -1):
        if s[i] != s[i - 1] and s[i] != 0:
            return "up" if s[i] > 0 else "down"
    return None


def signals(df):
    """טבלת מצב: (קטגוריה, ערך, פירוש, כיוון) כאשר כיוון ∈ {+1, 0, -1}."""
    d = add_indicators(df).dropna(subset=["sma50"])
    if d.empty:
        return pd.DataFrame(columns=["אינדיקטור", "ערך", "פירוש", "כיוון"])
    r = d.iloc[-1]
    c = r.Close
    rows = []

    # מגמה
    if not np.isnan(r.sma200):
        pos = (c > r.sma50) + (c > r.sma200)
        txt = {2: "מעל ממוצע 50 ו-200 (מגמה עולה)", 1: "בין הממוצעים (מעורב)", 0: "מתחת לשני הממוצעים (מגמה יורדת)"}[int(pos)]
        rows.append(("מגמה", f"{(c / r.sma200 - 1) * 100:+.1f}% מממוצע 200", txt, int(pos) - 1))
        cr = _cross_recent(d["sma50"], d["sma200"], 20)
        if cr:
            rows.append(("חציית ממוצעים (20 ימים)", "50 מול 200",
                         "חציית זהב כלפי מעלה" if cr == "up" else "חציית מוות כלפי מטה", 1 if cr == "up" else -1))
    # מומנטום
    v = r.rsi
    if not np.isnan(v):
        rows.append(("RSI(14)", f"{v:.0f}", "קניית יתר" if v > 70 else "מכירת יתר" if v < 30 else "אזור ניטרלי",
                     -1 if v > 70 else 1 if v < 30 else 0))
    cr = _cross_recent(d["macd"], d["macd_sig"], 5)
    rows.append(("MACD", f"היסטוגרמה {r.macd_hist:+.2f}",
                 ("חציה כלפי מעלה לאחרונה" if cr == "up" else "חציה כלפי מטה לאחרונה" if cr == "down"
                  else ("MACD מעל קו האות" if r.macd > r.macd_sig else "MACD מתחת לקו האות")),
                 1 if (cr == "up" or (cr is None and r.macd > r.macd_sig)) else -1))
    # תנודתיות
    width = r.bb_up - r.bb_lo
    if width > 0:
        pb = (c - r.bb_lo) / width
        rows.append(("בולינגר %B", f"{pb:.2f}", "מעל הרצועה העליונה" if pb > 1 else "מתחת לרצועה התחתונה" if pb < 0
                     else "בתוך הרצועות", 0))
    rows.append(("ATR (תנודתיות יומית)", f"{r.atr / c * 100:.1f}%", "טווח תנועה יומי ממוצע", 0))
    # נפח
    if r.vol_avg20 and r.vol_avg20 > 0:
        ratio = r.Volume / r.vol_avg20
        rows.append(("נפח מסחר", f"{ratio:.1f}x מהממוצע", "נפח חריג" if ratio > 1.8 else "נפח רגיל", 0))
    # שיאים
    y = d.tail(252)
    hi, lo = y["High"].max(), y["Low"].min()
    rows.append(("מרחק משיא 52 שבועות", f"{(c / hi - 1) * 100:.1f}%", "קרוב לשיא" if c / hi > 0.95 else "רחוק מהשיא", 0))
    rows.append(("מרחק משפל 52 שבועות", f"{(c / lo - 1) * 100:+.1f}%", "", 0))
    return pd.DataFrame(rows, columns=["אינדיקטור", "ערך", "פירוש", "כיוון"])


def scan(data):
    """טבלה אחת: מצב טכני של כל המניות. data = {ticker: {"hist": DataFrame}}"""
    out = []
    for t, d in data.items():
        h = d["hist"] if isinstance(d, dict) else d
        h = h.dropna(subset=["Close"])
        if len(h) < 210:
            continue
        x = add_indicators(h)
        r = x.iloc[-1]
        c = r.Close
        cm = _cross_recent(x["macd"], x["macd_sig"], 5)
        cg = _cross_recent(x["sma50"], x["sma200"], 20)
        hi = x["High"].tail(252).max()
        out.append({"ticker": t, "vs_sma200_pct": (c / r.sma200 - 1) * 100, "vs_sma50_pct": (c / r.sma50 - 1) * 100,
                    "rsi": r.rsi, "macd": "↑ חציה" if cm == "up" else "↓ חציה" if cm == "down"
                    else ("חיובי" if r.macd > r.macd_sig else "שלילי"),
                    "cross_50_200": "זהב" if cg == "up" else "מוות" if cg == "down" else "",
                    "from_52w_high_pct": (c / hi - 1) * 100,
                    "volume_x": r.Volume / r.vol_avg20 if r.vol_avg20 else np.nan,
                    "atr_pct": r.atr / c * 100})
    return pd.DataFrame(out)


def make_chart(df, show=None, bars=250, lv=None):
    """גרף נרות עם ממוצעים/בולינגר, ופאנלים של נפח, MACD ו-RSI."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    show = {"sma": True, "bb": False, "volume": True, "macd": True, "rsi": True, **(show or {})}
    d = add_indicators(df).tail(bars)
    panels = ["price"] + [p for p in ("volume", "macd", "rsi") if show[p]]
    heights = {"price": 0.55, "volume": 0.12, "macd": 0.16, "rsi": 0.14}
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[heights[p] for p in panels])
    fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="מחיר"), 1, 1)
    if show["sma"]:
        for n, col in ((20, "#f59e0b"), (50, "#3b82f6"), (200, "#8b5cf6")):
            fig.add_trace(go.Scatter(x=d.index, y=d[f"sma{n}"], name=f"SMA {n}", line=dict(width=1.2, color=col)), 1, 1)
    if show["bb"]:
        for k in ("bb_up", "bb_lo"):
            fig.add_trace(go.Scatter(x=d.index, y=d[k], name="בולינגר" if k == "bb_up" else "", showlegend=k == "bb_up",
                                     line=dict(width=1, dash="dot", color="gray")), 1, 1)
    if lv:
        for v in lv["support"]:
            fig.add_hline(y=v, line=dict(color="green", dash="dash", width=1), row=1, col=1)
        for v in lv["resistance"]:
            fig.add_hline(y=v, line=dict(color="red", dash="dash", width=1), row=1, col=1)
    row = 2
    if show["volume"]:
        fig.add_trace(go.Bar(x=d.index, y=d.Volume, name="נפח", marker_color="#94a3b8"), row, 1); row += 1
    if show["macd"]:
        fig.add_trace(go.Bar(x=d.index, y=d.macd_hist, name="היסטוגרמה", marker_color="#94a3b8"), row, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d.macd, name="MACD", line=dict(width=1.2)), row, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d.macd_sig, name="אות", line=dict(width=1.2)), row, 1); row += 1
    if show["rsi"]:
        fig.add_trace(go.Scatter(x=d.index, y=d.rsi, name="RSI", line=dict(width=1.2, color="#0ea5e9")), row, 1)
        for y in (30, 70):
            fig.add_hline(y=y, line=dict(color="gray", dash="dot", width=1), row=row, col=1)
    fig.update_layout(height=250 + 170 * len(panels), xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.02))
    return fig
