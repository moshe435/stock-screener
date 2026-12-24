"""תעלות מחיר בשלושה טווחי זמן (יומי / שבועי / חודשי).
סוגים: ערוץ רגרסיה, דונצ'יאן, קלטנר.  הכל תיאור מצב של המחיר ולא המלצה.
"""
import numpy as np
import pandas as pd

import technical as ta

TIMEFRAMES = ["יומי", "שבועי", "חודשי"]
BARS_PER_YEAR = {"יומי": 252, "שבועי": 52, "חודשי": 12}
DEFAULT_N = {"יומי": 100, "שבועי": 52, "חודשי": 36}          # ערוץ רגרסיה
DEFAULT_DONCHIAN = {"יומי": 20, "שבועי": 26, "חודשי": 12}
KINDS = ["ערוץ רגרסיה", "דונצ'יאן", "קלטנר"]


def resample(df, tf):
    """מאחד נתונים יומיים לשבועי / חודשי. הנר האחרון עשוי להיות חלקי (תקופה שעוד לא הסתיימה)."""
    if tf == "יומי":
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    rule = "W-FRI" if tf == "שבועי" else "ME"
    try:
        g = df.resample(rule)
    except ValueError:               # גרסאות pandas ישנות
        g = df.resample("M")
    return g.agg(agg).dropna(subset=["Close"])


def regression_channel(df, n, k=2.0, tf="יומי"):
    """רגרסיה לינארית על לוגריתם המחיר ב-n הנרות האחרונים, עם גבולות ±k סטיות תקן."""
    d = df.tail(n)
    if len(d) < max(10, n // 2):
        return None
    y = np.log(d["Close"].values)
    x = np.arange(len(y))
    slope, icpt = np.polyfit(x, y, 1)
    fit = icpt + slope * x
    resid = y - fit
    sd = resid.std(ddof=2) if len(y) > 2 else np.nan
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
    lines = pd.DataFrame({"mid": np.exp(fit), "up": np.exp(fit + k * sd), "lo": np.exp(fit - k * sd)}, index=d.index)
    last = lines.iloc[-1]
    c = d["Close"].iloc[-1]
    return {"lines": lines, "position_pct": (c - last.lo) / (last.up - last.lo) * 100,
            "slope_annual_pct": (np.exp(slope * BARS_PER_YEAR[tf]) - 1) * 100,
            "r2": r2, "width_pct": (last.up / last.lo - 1) * 100, "price": c}


def donchian(df, n):
    """הגבולות מחושבים על n הנרות הקודמים (בלי הנר הנוכחי), כדי ששבירה תהיה נראית."""
    up = df["High"].rolling(n).max().shift(1)
    lo = df["Low"].rolling(n).min().shift(1)
    lines = pd.DataFrame({"up": up, "lo": lo, "mid": (up + lo) / 2}, index=df.index).dropna()
    if lines.empty:
        return None
    last, c = lines.iloc[-1], df["Close"].iloc[-1]
    return {"lines": lines, "position_pct": (c - last.lo) / (last.up - last.lo) * 100 if last.up > last.lo else np.nan,
            "width_pct": (last.up / last.lo - 1) * 100, "price": c}


def keltner(df, n=20, k=2.0):
    mid = ta.ema(df["Close"], n)
    a = ta.atr(df, n)
    lines = pd.DataFrame({"mid": mid, "up": mid + k * a, "lo": mid - k * a}, index=df.index).dropna()
    if lines.empty:
        return None
    last, c = lines.iloc[-1], df["Close"].iloc[-1]
    return {"lines": lines, "position_pct": (c - last.lo) / (last.up - last.lo) * 100,
            "width_pct": (last.up / last.lo - 1) * 100, "price": c}


def compute(df, kind, tf, n=None, k=2.0):
    n = n or (DEFAULT_N[tf] if kind == KINDS[0] else DEFAULT_DONCHIAN[tf] if kind == KINDS[1] else 20)
    if kind == KINDS[0]:
        return regression_channel(df, n, k, tf)
    if kind == KINDS[1]:
        return donchian(df, n)
    return keltner(df, n, k)


def reading(res, kind):
    """פירוש מילולי קצר של מיקום המחיר בערוץ."""
    if res is None:
        return "אין מספיק נתונים"
    p = res["position_pct"]
    if np.isnan(p):
        return "אין מספיק נתונים"
    if p > 100:
        s = "מעל הגבול העליון (פריצה למעלה / קצה קיצוני)"
    elif p < 0:
        s = "מתחת לגבול התחתון (שבירה למטה / קצה קיצוני)"
    elif p >= 85:
        s = "קרוב לגבול העליון"
    elif p <= 15:
        s = "קרוב לגבול התחתון"
    else:
        s = "באמצע הערוץ"
    if kind == KINDS[0]:
        s += " | מגמה " + ("עולה" if res["slope_annual_pct"] > 2 else "יורדת" if res["slope_annual_pct"] < -2 else "כמעט שטוחה")
        s += " | " + ("ערוץ אמין יחסית" if res["r2"] >= 0.6 else "ערוץ חלש (R² נמוך)" if res["r2"] < 0.3 else "ערוץ בינוני")
    return s


def multi_timeframe(df_daily, kind, k=2.0):
    """אותו סוג ערוץ בשלושת הטווחים, לטבלה אחת."""
    rows = []
    for tf in TIMEFRAMES:
        d = resample(df_daily, tf)
        res = compute(d, kind, tf, k=k)
        rows.append({"טווח": tf,
                     "מיקום בערוץ %": None if res is None else round(res["position_pct"], 0),
                     "רוחב ערוץ %": None if res is None else round(res["width_pct"], 1),
                     "שיפוע שנתי %": None if res is None or "slope_annual_pct" not in res else round(res["slope_annual_pct"], 1),
                     "R²": None if res is None or "r2" not in res else round(res["r2"], 2),
                     "פירוש": reading(res, kind)})
    return pd.DataFrame(rows)


def scan(data, k=2.0):
    """סורק לכל הרשימה: מיקום בערוץ רגרסיה (יומי + שבועי) ובדונצ'יאן, מתוך נתונים יומיים."""
    out = []
    for t, d in data.items():
        h = (d["hist"] if isinstance(d, dict) else d).dropna(subset=["Close"])
        if len(h) < 150:
            continue
        row = {"ticker": t}
        for tf, tag in (("יומי", "D"), ("שבועי", "W")):
            x = resample(h, tf)
            r = compute(x, KINDS[0], tf, k=k)
            dn = compute(x, KINDS[1], tf)
            row[f"reg_pos_{tag}"] = None if r is None else r["position_pct"]
            row[f"reg_slope_{tag}"] = None if r is None else r["slope_annual_pct"]
            row[f"donch_pos_{tag}"] = None if dn is None else dn["position_pct"]
        out.append(row)
    return pd.DataFrame(out)


def make_chart(df, res, kind, bars=None, title=""):
    import plotly.graph_objects as go
    d = df.tail(bars) if bars else df
    fig = go.Figure(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="מחיר"))
    if res is not None:
        L = res["lines"].reindex(d.index) if kind != KINDS[0] else res["lines"]
        fig.add_trace(go.Scatter(x=L.index, y=L["up"], name="גבול עליון", line=dict(color="#ef4444", width=1.5)))
        fig.add_trace(go.Scatter(x=L.index, y=L["lo"], name="גבול תחתון", line=dict(color="#16a34a", width=1.5),
                                 fill="tonexty", fillcolor="rgba(100,116,139,0.10)"))
        fig.add_trace(go.Scatter(x=L.index, y=L["mid"], name="קו אמצע", line=dict(color="#3b82f6", width=1.2, dash="dot")))
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                      title=title, legend=dict(orientation="h", y=1.05))
    return fig


# ====================== סורק: אילו מניות עוברות תנאי ערוץ ======================
def features(data, k=2.0):
    """לכל מניה: מיקום/שיפוע/R² בערוץ רגרסיה, מיקום בדונצ'יאן ובקלטנר - ביומי ובשבועי."""
    rows = []
    for t, d in data.items():
        h = (d["hist"] if isinstance(d, dict) else d).dropna(subset=["Close"])
        if len(h) < 150:
            continue
        f = {"ticker": t}
        for tf, tag in (("יומי", "D"), ("שבועי", "W")):
            x = resample(h, tf)
            r = compute(x, KINDS[0], tf, k=k)
            dn = compute(x, KINDS[1], tf)
            kl = compute(x, KINDS[2], tf, k=k)
            f[f"pos_{tag}"] = np.nan if r is None else r["position_pct"]
            f[f"slope_{tag}"] = np.nan if r is None else r["slope_annual_pct"]
            f[f"r2_{tag}"] = np.nan if r is None else r["r2"]
            f[f"donch_{tag}"] = np.nan if dn is None else dn["position_pct"]
            f[f"kelt_{tag}"] = np.nan if kl is None else kl["position_pct"]
        rows.append(f)
    return pd.DataFrame(rows)


# כל תנאי מקבל את טבלת המאפיינים F ופרמטרים p (r2 מינימלי, סף "נמוך", סף "גבוה") ומחזיר מסכה בוליאנית
PRESETS = {
    "נסיגה בתוך ערוץ עולה": {
        "desc": "ערוץ רגרסיה יומי עולה ואמין (R² מעל הסף), והמחיר בחלק התחתון שלו; גם הערוץ השבועי עולה.",
        "test": lambda F, p: (F.slope_D > 0) & (F.r2_D >= p["r2"]) & F.pos_D.between(0, p["low"]) & (F.slope_W > 0)},
    "צמוד לתקרת ערוץ עולה": {
        "desc": "ערוץ רגרסיה יומי עולה ואמין, והמחיר בחלק העליון שלו אבל עדיין בתוכו (מומנטום).",
        "test": lambda F, p: (F.slope_D > 0) & (F.r2_D >= p["r2"]) & F.pos_D.between(p["high"], 100)},
    "פריצה כלפי מעלה (דונצ'יאן)": {
        "desc": "הסגירה היומית מעל השיא של התקופה הקודמת, והמחיר גם בחלק העליון של הטווח השבועי.",
        "test": lambda F, p: (F.donch_D > 100) & (F.donch_W >= p["high"])},
    "פריצה מעל רצועת קלטנר": {
        "desc": "הסגירה היומית מעל הרצועה העליונה של קלטנר (תנועה חריגה ביחס לתנודתיות), כשהערוץ השבועי עולה.",
        "test": lambda F, p: (F.kelt_D > 100) & (F.slope_W > 0)},
    "יישור יומי + שבועי": {
        "desc": "ערוצי רגרסיה עולים ואמינים גם ביומי וגם בשבועי, והמחיר ביומי לא גבוה מדי בערוץ (עד אמצעו).",
        "test": lambda F, p: (F.slope_D > 0) & (F.slope_W > 0) & (F.r2_D >= p["r2"]) & (F.r2_W >= p["r2"]) & F.pos_D.between(0, 50)},
    "שבירה כלפי מטה (להימנע)": {
        "desc": "הסגירה מתחת לגבול התחתון של ערוץ הרגרסיה היומי או מתחת לשפל של התקופה הקודמת.",
        "test": lambda F, p: (F.pos_D < 0) | (F.donch_D < 0)},
}
DEFAULT_PARAMS = {"r2": 0.6, "low": 25, "high": 85}


def run_preset(F, name, params=None):
    """מחזיר רק את המניות שעוברות את התנאי, ממוינות. F = תוצאת features()."""
    if F is None or F.empty:
        return F
    p = {**DEFAULT_PARAMS, **(params or {})}
    mask = PRESETS[name]["test"](F, p).fillna(False)
    out = F[mask].copy()
    key = "pos_D" if "pos_D" in out else out.columns[1]
    return out.sort_values(key).reset_index(drop=True) if name.startswith("נסיגה") else \
        out.sort_values("r2_D", ascending=False).reset_index(drop=True)
