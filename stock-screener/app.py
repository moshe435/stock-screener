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

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs(["מניות", "ענפים", "מניה לעומק", "משקיעים גדולים", "בדיקת אסטרטגיה", "נוסחת הקסם", "ניתוח טכני", "תעלות", "סורק תעלות"])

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

with tab7:
    import technical as ta
    st.caption("תיאור מצב של המחיר, לא המלצה. כדי לבדוק אם רעיון טכני באמת עובד, הרץ אותו בלשונית 'בדיקת אסטרטגיה'.")
    tpick = st.selectbox("מניה", list(data), format_func=lambda t: f"{t} - {data[t]['info'].get('shortName', '')}", key="tapick")
    cA, cB, cC, cD = st.columns(4)
    period = cA.selectbox("טווח", ["3 חודשים", "6 חודשים", "שנה", "שנתיים"], index=2)
    show = {"sma": cB.checkbox("ממוצעים נעים", True), "bb": cB.checkbox("בולינגר", False),
            "volume": cC.checkbox("נפח", True), "macd": cC.checkbox("MACD", True), "rsi": cD.checkbox("RSI", True)}
    show_lv = cD.checkbox("תמיכה / התנגדות", True)
    hh = data[tpick]["hist"].dropna(subset=["Close"]).copy()
    kk = 0.01 if data[tpick]["info"].get("currency") == "ILA" else 1.0
    hh[["Open", "High", "Low", "Close"]] = hh[["Open", "High", "Low", "Close"]] * kk
    bars = {"3 חודשים": 63, "6 חודשים": 126, "שנה": 252, "שנתיים": 500}[period]
    lv = ta.levels(hh) if show_lv else None
    st.plotly_chart(ta.make_chart(hh, show, bars, lv), use_container_width=True)
    sg = ta.signals(hh)
    if not sg.empty:
        icon = {1: "🟢", 0: "⚪", -1: "🔴"}
        sg["אינדיקטור"] = sg["כיוון"].map(icon) + " " + sg["אינדיקטור"]
        st.dataframe(sg.drop(columns="כיוון"), use_container_width=True, hide_index=True)
    if lv and (lv["support"] or lv["resistance"]):
        st.write("תמיכה: " + (", ".join(f"{v:.2f}" for v in lv["support"]) or "-") +
                 "  |  התנגדות: " + (", ".join(f"{v:.2f}" for v in lv["resistance"]) or "-"))
    st.subheader("סורק טכני לכל הרשימה")
    sc = ta.scan(data)
    if not sc.empty:
        c1, c2, c3 = st.columns(3)
        f1 = c1.checkbox("מעל ממוצע 200")
        f2 = c2.checkbox("RSI בין 40 ל-65")
        f3 = c3.checkbox("עד 10% משיא 52 שבועות")
        if f1: sc = sc[sc.vs_sma200_pct > 0]
        if f2: sc = sc[sc.rsi.between(40, 65)]
        if f3: sc = sc[sc.from_52w_high_pct > -10]
        st.dataframe(sc.rename(columns={"ticker": "סימול", "vs_sma200_pct": "מול ממוצע 200 %", "vs_sma50_pct": "מול ממוצע 50 %",
            "rsi": "RSI", "macd": "MACD", "cross_50_200": "חציית 50/200", "from_52w_high_pct": "משיא שנתי %",
            "volume_x": "נפח (x ממוצע)", "atr_pct": "תנודתיות יומית %"}).round(1), use_container_width=True, hide_index=True)

with tab8:
    import channels as ch
    st.caption("תעלות מחיר לפי טווח זמן. תיאור מצב בלבד, לא המלצה: מחיר שנוגע בגבול ערוץ לא חייב להיהפך, ופריצה לא חייבת להימשך.")

    @st.cache_data(ttl=3600, show_spinner="מושך היסטוריה ארוכה...")
    def long_hist(t):
        import backtest as _bt
        h = _bt.fetch_history([t], 12)
        return h.get(t)

    cpick = st.selectbox("מניה", list(data), format_func=lambda t: f"{t} - {data[t]['info'].get('shortName', '')}", key="chpick")
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("סוג ערוץ", ch.KINDS)
    tf = c2.selectbox("טווח", ch.TIMEFRAMES)
    kk2 = c3.number_input("רוחב (סטיות תקן / ATR)", value=2.0, step=0.5)
    n_override = c4.number_input("אורך חישוב (0 = ברירת מחדל)", value=0, step=5)
    hist_long = long_hist(cpick)
    if hist_long is None:
        hist_long = data[cpick]["hist"].dropna(subset=["Close"])
        st.warning("לא נמצאה היסטוריה ארוכה, משתמש ב-שנתיים. הטווח החודשי יהיה מוגבל.")
    unit = 0.01 if data[cpick]["info"].get("currency") == "ILA" else 1.0
    hist_long = hist_long.copy()
    hist_long[["Open", "High", "Low", "Close"]] *= unit
    dfx = ch.resample(hist_long, tf)
    res = ch.compute(dfx, kind, tf, n=int(n_override) or None, k=kk2)
    if res is None:
        st.info("אין מספיק נתונים לטווח הזה.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("מיקום בערוץ (0%=תחתון, 100%=עליון)", f"{res['position_pct']:.0f}%")
        m2.metric("רוחב הערוץ", f"{res['width_pct']:.1f}%")
        if "slope_annual_pct" in res:
            m3.metric("שיפוע שנתי | R²", f"{res['slope_annual_pct']:+.1f}% | {res['r2']:.2f}")
        st.write("**פירוש:** " + ch.reading(res, kind))
        show_bars = {"יומי": 260, "שבועי": 156, "חודשי": 120}[tf]
        st.plotly_chart(ch.make_chart(dfx, res, kind, show_bars, f"{cpick} - {kind} - {tf}"), use_container_width=True)
        if tf != "יומי":
            st.caption("הנר האחרון בטווח שבועי/חודשי עשוי להיות חלקי (התקופה עוד לא הסתיימה).")
    st.subheader("אותו ערוץ בשלושת הטווחים")
    st.dataframe(ch.multi_timeframe(hist_long, kind, kk2), use_container_width=True, hide_index=True)
    st.subheader("סורק לכל הרשימה (יומי + שבועי)")
    scn = ch.scan(data, kk2)
    if not scn.empty:
        st.dataframe(scn.rename(columns={"ticker": "סימול", "reg_pos_D": "רגרסיה יומי: מיקום %", "reg_slope_D": "רגרסיה יומי: שיפוע שנתי %",
            "donch_pos_D": "דונצ'יאן יומי: מיקום %", "reg_pos_W": "רגרסיה שבועי: מיקום %",
            "reg_slope_W": "רגרסיה שבועי: שיפוע שנתי %", "donch_pos_W": "דונצ'יאן שבועי: מיקום %"}).round(0),
            use_container_width=True, hide_index=True)

with tab9:
    import channels as ch
    st.write("לחץ על סוג תנאי, והכלי יציג אילו מניות מהרשימה עומדות בו. זה תיאור מצב ולא המלצה לקנות או למכור.")
    p1, p2, p3, p4 = st.columns(4)
    r2min = p1.slider("אמינות ערוץ מינימלית (R²)", 0.0, 1.0, 0.6, 0.05)
    lowt = p2.slider("'חלק תחתון' = עד (%)", 5, 50, 25)
    hight = p3.slider("'חלק עליון' = מ- (%)", 50, 95, 85)
    kk9 = p4.number_input("רוחב ערוץ (סטיות תקן)", value=2.0, step=0.5, key="k9")
    F = ch.features(data, kk9)
    names = list(ch.PRESETS)
    cols = st.columns(3)
    for i, nm in enumerate(names):
        if cols[i % 3].button(nm, use_container_width=True, key=f"pre{i}"):
            st.session_state["preset"] = nm
    sel = st.session_state.get("preset")
    if F.empty:
        st.info("אין מספיק נתונים לסריקה.")
    elif not sel:
        st.info("בחר אחד מהתנאים למעלה.")
    else:
        res9 = ch.run_preset(F, sel, {"r2": r2min, "low": lowt, "high": hight})
        st.subheader(sel)
        st.caption(ch.PRESETS[sel]["desc"])
        only_rules = st.checkbox("רק מניות שעברו גם את הכללים הכלליים שלי (הלשונית הראשונה)")
        if only_rules and not res9.empty:
            res9 = res9[res9.ticker.isin(df[df.passed].ticker)]
        st.metric("עברו את התנאי", f"{len(res9)} מתוך {len(F)}")
        if res9.empty:
            st.warning("אף מניה לא עומדת בתנאי כרגע. אפשר להקל על הספים או לנסות תנאי אחר.")
        else:
            nm_map = {t: data[t]["info"].get("shortName", t) for t in res9.ticker}
            show9 = res9.assign(name=res9.ticker.map(nm_map))[["ticker", "name", "pos_D", "slope_D", "r2_D", "pos_W", "slope_W", "donch_D", "kelt_D"]]
            st.dataframe(show9.rename(columns={"ticker": "סימול", "name": "שם", "pos_D": "מיקום יומי %", "slope_D": "שיפוע יומי שנתי %",
                "r2_D": "R² יומי", "pos_W": "מיקום שבועי %", "slope_W": "שיפוע שבועי שנתי %", "donch_D": "דונצ'יאן יומי %",
                "kelt_D": "קלטנר יומי %"}).round(1), use_container_width=True, hide_index=True)
            pick9 = st.selectbox("הצג גרף של", list(res9.ticker), key="pick9")
            tf9 = st.radio("טווח", ch.TIMEFRAMES[:2], horizontal=True, key="tf9")
            hh9 = data[pick9]["hist"].dropna(subset=["Close"]).copy()
            u9 = 0.01 if data[pick9]["info"].get("currency") == "ILA" else 1.0
            hh9[["Open", "High", "Low", "Close"]] *= u9
            dd9 = ch.resample(hh9, tf9)
            kind9 = ch.KINDS[1] if "דונצ" in sel or "פריצה" in sel else ch.KINDS[0]
            rr9 = ch.compute(dd9, kind9, tf9, k=kk9)
            st.plotly_chart(ch.make_chart(dd9, rr9, kind9, 200 if tf9 == "יומי" else 104, f"{pick9} - {kind9} - {tf9}"), use_container_width=True)
        st.caption("הסריקה כאן על ביומי ושבועי בלבד (מנתוני שנתיים). הטווח החודשי זמין בלשונית 'תעלות' למניה בודדת.")

st.caption("הכלי מארגן ומסנן נתונים בלבד ואינו ייעוץ השקעות. נתוני Yahoo עלולים להיות מאוחרים או חסרים - "
           "יש לאמת מול מקור רשמי (הבורסה/מאיה) לפני כל החלטה.")
