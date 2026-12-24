import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="סורק מניות", layout="wide")
st.markdown("<style>html{direction:rtl}</style>", unsafe_allow_html=True)

rules = core.load_rules()
f = rules["filters"]


@st.cache_data(ttl=1800, show_spinner="מושך נתונים...")
def load(tickers, bench):
    return core.fetch_all(list(tickers)), core.fetch_benchmark(bench)


def num(label, key, default, step=1.0):
    v = st.sidebar.number_input(label, value=float(default) if default is not None else 0.0, step=step)
    return v if st.sidebar.checkbox("פעיל", value=default is not None, key=key) else None


st.sidebar.header("הכללים שלי")
tickers = st.sidebar.text_area("סימולים (מופרדים בפסיק)", ", ".join(rules["tickers"])).replace("\n", "")
tickers = tuple(t.strip() for t in tickers.split(",") if t.strip())

f["sectors"] = st.sidebar.text_input("ענפים (אנגלית, פסיק; ריק=הכל)", ", ".join(f["sectors"] or [])).strip()
f["sectors"] = [s.strip() for s in f["sectors"].split(",") if s.strip()]
f["min_market_cap_m"] = num("שווי שוק מינימלי (מ')", "a", f.get("min_market_cap_m"), 100.0)
f["max_pe"] = num("מכפיל רווח מקסימלי", "b", f.get("max_pe"))
f["max_debt_to_equity_pct"] = num("חוב להון מקס' (%)", "c", f.get("max_debt_to_equity_pct"), 10.0)
f["min_revenue_growth_pct"] = num("צמיחת הכנסות מינ' (%)", "d", f.get("min_revenue_growth_pct"))
f["max_volatility_pct"] = num("תנודתיות שנתית מקס' (%)", "e", f.get("max_volatility_pct"))
f["min_avg_daily_value_m"] = num("מחזור יומי מינ' (מ')", "g", f.get("min_avg_daily_value_m"))
f["max_rsi"] = num("RSI מקסימלי", "h", f.get("max_rsi"))
f["min_rsi"] = num("RSI מינימלי", "i", f.get("min_rsi"))
f["require_above_sma200"] = st.sidebar.checkbox("רק מעל ממוצע 200 יום", f.get("require_above_sma200", False))
rules["strict_missing"] = st.sidebar.checkbox("לפסול מניה אם חסר נתון", rules.get("strict_missing", False))

data, bench = load(tickers, rules["benchmark"])
df = core.apply_rules(core.compute_metrics(data), rules)

st.title("סורק מניות - בורסת תל אביב")
missing = set(tickers) - set(data)
if missing:
    st.warning("לא נמצאו נתונים עבור: " + ", ".join(sorted(missing)))
if df.empty:
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("נסרקו", len(df))
c2.metric("עברו את כל הכללים", int(df.passed.sum()))
if bench is not None:
    c3.metric("מדד ייחוס, 3 חודשים", f"{core._ret(bench, 63):.1%}")

HE = {"ticker": "סימול", "name": "שם", "sector": "ענף", "price": "מחיר ₪", "mcap_m": "שווי שוק (מ')",
      "pe": "מכפיל", "de_pct": "חוב/הון %", "rev_growth_pct": "צמיחה %", "ret_1m": "חודש",
      "ret_3m": "3 חודשים", "ret_12m": "שנה", "vol_pct": "תנודתיות %", "avg_value_m": "מחזור יומי (מ')",
      "rsi": "RSI", "score": "ציון", "passed": "עבר", "failed_rules": "כללים שנכשלו"}

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["מניות", "ענפים", "מניה לעומק", "משקיעים גדולים", "בדיקת אסטרטגיה", "נוסחת הקסם"])

with tab1:
    only = st.checkbox("הצג רק מניות שעברו", True)
    view = df[df.passed] if only else df
    show = view[["ticker", "name", "sector", "price", "score", "ret_1m", "ret_3m", "ret_12m", "pe",
                 "rev_growth_pct", "de_pct", "vol_pct", "rsi", "mcap_m", "avg_value_m", "passed",
                 "failed_rules"]].rename(columns=HE)
    st.dataframe(show, use_container_width=True, hide_index=True, column_config={
        "ציון": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        "חודש": st.column_config.NumberColumn(format="percent"),
        "3 חודשים": st.column_config.NumberColumn(format="percent"),
        "שנה": st.column_config.NumberColumn(format="percent")})
    st.download_button("הורד CSV", show.to_csv(index=False).encode("utf-8-sig"), "screen.csv")

with tab2:
    sec = core.sector_summary(df, bench)
    fig = go.Figure(go.Bar(x=sec.sector, y=sec.ret_3m * 100))
    fig.update_layout(title="תשואה ממוצעת ל-3 חודשים לפי ענף (%)", height=350)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sec.rename(columns={
        "sector": "ענף", "stocks": "מניות", "passed": "עברו", "ret_1m": "חודש", "ret_3m": "3 חודשים",
        "ret_12m": "שנה", "avg_pe": "מכפיל חציוני", "avg_score": "ציון ממוצע",
        "vs_bench_3m": "פער מהמדד (3ח')"}), use_container_width=True, hide_index=True)

with tab3:
    pick = st.selectbox("בחר מניה", df.ticker, format_func=lambda t: f"{t} - {df.set_index('ticker').name[t]}")
    h = data[pick]["hist"]["Close"].dropna()
    k = 0.01 if data[pick]["info"].get("currency") == "ILA" else 1
    h = h * k
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h, name="מחיר")
    fig.add_scatter(x=h.index, y=h.rolling(50).mean(), name="ממוצע 50")
    fig.add_scatter(x=h.index, y=h.rolling(200).mean(), name="ממוצע 200")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("כותרות אחרונות")
    name = df.set_index("ticker").name[pick]
    for n in core.fetch_news(f"{name} מניה") or []:
        st.markdown(f"- [{n['title']}]({n['link']})  \n  <small>{n['date']}</small>", unsafe_allow_html=True)

with tab4:
    import tracker
    st.write("אחזקות של מנהלי קרנות גדולים לפי דוחות 13F (ארה\"ב). הנתונים רבעוניים ומאוחרים בעד 45 יום, "
             "ואינם כוללים שורטים או החזקות מחוץ לארה\"ב.")
    if st.button("טען / רענן נתוני משקיעים"):
        with st.spinner("מושך מ-SEC (עשוי לקחת כמה דקות)..."):
            st.session_state["inv"] = tracker.run_all(tracker.load_cfg())
    inv = st.session_state.get("inv")
    if inv is not None and not inv.empty:
        st.subheader("מניות שכמה משקיעים מחזיקים / קנו")
        st.dataframe(tracker.consensus(inv), use_container_width=True, hide_index=True)
        who = st.selectbox("משקיע", sorted(inv.manager.unique()))
        v = inv[inv.manager == who][["issuer", "ticker", "weight_pct", "status", "shares_chg_pct"]]
        st.dataframe(v, use_container_width=True, hide_index=True)

with tab5:
    import backtest as bt
    st.warning("בדיקה על נתוני עבר בלבד, ללא כסף אמיתי. ביצועי עבר אינם מבטיחים תוצאות עתידיות.")
    strat = st.selectbox("אסטרטגיה", list(bt.STRATEGIES))
    cost = st.number_input("עלות לכל כיוון (%): עמלה + החלקת מחיר", value=0.2, step=0.05)
    years = st.slider("שנות היסטוריה", 3, 15, 8)
    which = st.radio("על אילו מניות", ["אלה שעברו את הכללים", "כל הרשימה"], horizontal=True)
    if st.button("הרץ בדיקה"):
        tk = list(df[df.passed].ticker) if which.startswith("אלה") else list(df.ticker)
        with st.spinner("מושך היסטוריה ומריץ..."):
            hist = bt.fetch_history(tk, years)
            st.session_state["bt"] = bt.backtest(hist, strat, cost_per_side=cost / 100) if hist else None
    r = st.session_state.get("bt")
    if r:
        tbl, eq, bh, m, mb, sp = r
        a, b, c = st.columns(3)
        a.metric("אסטרטגיה: תשואה שנתית", f"{m['cagr_pct']:.1f}%")
        b.metric("קנה-והחזק: תשואה שנתית", f"{mb['cagr_pct']:.1f}%")
        c.metric("ירידה מקסימלית (אסטרטגיה)", f"{m['max_dd_pct']:.1f}%")
        fig = go.Figure()
        fig.add_scatter(x=eq.index, y=eq, name="אסטרטגיה")
        fig.add_scatter(x=bh.index, y=bh, name="קנה והחזק")
        fig.update_layout(height=380, title="צמיחת 1 ש\"ח (תיק שווה משקל)")
        st.plotly_chart(fig, use_container_width=True)
        i, o = sp["in_sample"], sp["out_of_sample"]
        st.info(f"בדיקת התאמת-יתר: תשואה שנתית בתקופה הראשונה {i.get('cagr_pct', float('nan')):.1f}% "
                f"לעומת התקופה האחרונה (שלא כוונו עליה) {o.get('cagr_pct', float('nan')):.1f}%. "
                "פער גדול = סימן אזהרה.")
        st.dataframe(tbl.round(2), use_container_width=True, hide_index=True)
    elif r is None and "bt" in st.session_state:
        st.error("לא נמצאה היסטוריה מספקת.")

with tab6:
    import magic
    st.write("נוסחת הקסם של גרינבלט: דירוג לפי תשואה על ההון ותשואת רווחים (EBIT/EV), הסכום הנמוך ביותר הוא הטוב ביותר. "
             "הספר ממליץ על 20-30 מניות מתוך אלפי חברות, והחזקה של שנה. ברשימה קטנה כמו ת\"א 125 הדירוג פחות משמעותי.")
    mm = st.number_input("שווי שוק מינימלי (מ')", value=500.0, step=100.0, key="mm")
    topn = st.slider("כמה להציג", 5, 30, 15)
    if st.button("חשב נוסחת קסם"):
        with st.spinner("מושך דוחות כספיים..."):
            st.session_state["magic"] = magic.fetch_fundamentals(list(tickers))
    mg = st.session_state.get("magic")
    if mg is not None:
        res = magic.rank_magic(mg, mm, top=topn)
        st.caption(f"נתונים זמינים ל-{len(mg)} מתוך {len(tickers)} מניות; אחרי החרגת פיננסים/תשתיות ורווח תפעולי חיובי: {len(res)}")
        if not res.empty:
            st.dataframe(res.rename(columns={"ticker": "סימול", "name": "שם", "sector": "ענף", "roc": "ROC",
                "earnings_yield": "תשואת רווחים", "rank_roc": "דירוג ROC", "rank_ey": "דירוג רווחים",
                "magic_rank": "דירוג משולב", "mcap_m": "שווי שוק (מ')"})[["סימול", "שם", "ענף", "ROC", "תשואת רווחים",
                "דירוג ROC", "דירוג רווחים", "דירוג משולב", "שווי שוק (מ')"]], use_container_width=True, hide_index=True,
                column_config={"ROC": st.column_config.NumberColumn(format="percent"),
                               "תשואת רווחים": st.column_config.NumberColumn(format="percent")})

st.caption("הכלי מארגן ומסנן נתונים בלבד ואינו ייעוץ השקעות. נתוני Yahoo עלולים להיות מאוחרים או חסרים - "
           "יש לאמת מול מקור רשמי (הבורסה/מאיה) לפני כל החלטה.")
