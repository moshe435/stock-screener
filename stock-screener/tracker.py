"""מעקב אחרי אחזקות של משקיעים גדולים לפי דוחות 13F (SEC EDGAR, חינמי וחוקי).
הרצה:  python tracker.py --check   (אימות CIK)    |    python tracker.py   (הדפסת סיכום)
"""
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import yaml

CACHE = Path(".cache_tracker"); CACHE.mkdir(exist_ok=True)


def _get(url, ua, data=None, headers=None):
    h = {"User-Agent": ua, **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def load_cfg(path="managers.yaml"):
    import os
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def entity_name(cik, ua):
    j = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ua))
    return j.get("name")


def last_13f(cik, ua, k=2):
    """מחזיר את k דוחות 13F-HR האחרונים: [(accession, תאריך דיווח)]"""
    j = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ua))
    r = j["filings"]["recent"]
    out = [(a, d) for f, a, d in zip(r["form"], r["accessionNumber"], r["reportDate"]) if f == "13F-HR"]
    return out[:k]


def parse_infotable(xml_bytes):
    """מפרק XML של infotable לטבלה לפי CUSIP (ללא תלות ב-namespace)."""
    root = ET.fromstring(xml_bytes)
    rows = []
    for it in root.iter():
        if it.tag.split("}")[-1] != "infoTable":
            continue
        g = {c.tag.split("}")[-1]: c for c in it.iter()}
        def txt(tag):
            e = g.get(tag)
            return e.text.strip() if e is not None and e.text else None
        rows.append({"cusip": txt("cusip"), "issuer": txt("nameOfIssuer"),
                     "value": float(txt("value") or 0), "shares": float(txt("sshPrnamt") or 0)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.groupby("cusip", as_index=False).agg(
        issuer=("issuer", "first"), value=("value", "sum"), shares=("shares", "sum"))


def fetch_holdings(cik, accession, ua):
    f = CACHE / f"{cik}_{accession}.xml"
    if not f.exists():
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/"
        idx = json.loads(_get(base + "index.json", ua))
        names = [i["name"] for i in idx["directory"]["item"] if i["name"].lower().endswith(".xml")]
        cand = [n for n in names if n.lower() != "primary_doc.xml"]
        cand.sort(key=lambda n: "infotable" not in n.lower())  # מעדיפים קובץ infotable
        f.write_bytes(_get(base + cand[0], ua)); time.sleep(0.3)
    return parse_infotable(f.read_bytes())


def compare(cur, prev):
    """שינויים בין רבעון קודם לנוכחי. הערך בדולרים (מאז 2023)."""
    m = cur.merge(prev, on="cusip", how="outer", suffixes=("", "_p"))
    m["issuer"] = m["issuer"].fillna(m["issuer_p"])
    for c in ("value", "shares", "value_p", "shares_p"):
        m[c] = m[c].fillna(0)
    tot = m["value"].sum() or 1
    m["weight_pct"] = m["value"] / tot * 100
    def status(r):
        if r.shares_p == 0: return "חדש"
        if r.shares == 0: return "יצא"
        ch = r.shares / r.shares_p - 1
        return "הגדיל" if ch > 0.05 else "הקטין" if ch < -0.05 else "ללא שינוי"
    m["status"] = m.apply(status, axis=1)
    m["shares_chg_pct"] = (m["shares"] / m["shares_p"].replace(0, float("nan")) - 1) * 100
    return m.sort_values("value", ascending=False)


def cusip_to_ticker(cusips, ua):
    """OpenFIGI (חינמי, מוגבל קצב) - ממפה CUSIP לסימול. תוצאות נשמרות במטמון."""
    cf = CACHE / "cusip_map.json"
    mp = json.loads(cf.read_text()) if cf.exists() else {}
    todo = [c for c in cusips if c and c not in mp]
    for i in range(0, len(todo), 10):
        batch = todo[i:i + 10]
        body = json.dumps([{"idType": "ID_CUSIP", "idValue": c, "exchCode": "US"} for c in batch]).encode()
        try:
            res = json.loads(_get("https://api.openfigi.com/v3/mapping", ua, body,
                                  {"Content-Type": "application/json"}))
        except Exception:
            break
        for c, r in zip(batch, res):
            mp[c] = (r.get("data") or [{}])[0].get("ticker")
        time.sleep(2.5)  # מגבלת קצב ללא מפתח
    cf.write_text(json.dumps(mp))
    return mp


def run_all(cfg, with_tickers=True):
    ua = cfg["sec_user_agent"]
    frames = []
    for m in cfg["managers"]:
        try:
            fl = last_13f(m["cik"], ua)
            if not fl:
                continue
            cur = fetch_holdings(m["cik"], fl[0][0], ua)
            prev = fetch_holdings(m["cik"], fl[1][0], ua) if len(fl) > 1 else cur.iloc[0:0]
            cmp_ = compare(cur, prev) if len(fl) > 1 else cur.assign(weight_pct=0, status="חדש")
            cmp_["manager"], cmp_["report_date"] = m["name"], fl[0][1]
            frames.append(cmp_)
        except Exception as e:
            print(f"שגיאה ב-{m['name']}: {e}", file=sys.stderr)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if with_tickers:
        mp = cusip_to_ticker(df.cusip.dropna().unique()[:300], ua)
        df["ticker"] = df.cusip.map(mp)
    return df


def consensus(df):
    """מניות שמוחזקות/נקנו בידי כמה שיותר מנהלים."""
    d = df[df.status != "יצא"]
    g = d.groupby(["cusip", "issuer"]).agg(
        managers=("manager", "nunique"),
        new_buys=("status", lambda s: (s == "חדש").sum()),
        added=("status", lambda s: (s == "הגדיל").sum()),
        avg_weight_pct=("weight_pct", "mean"),
        ticker=("ticker", "first") if "ticker" in d else ("cusip", "first")).reset_index()
    return g.sort_values(["managers", "new_buys", "added"], ascending=False)


if __name__ == "__main__":
    cfg = load_cfg()
    if "--check" in sys.argv:
        for m in cfg["managers"]:
            print(f"{m['name']:28} CIK {m['cik']:>8} -> {entity_name(m['cik'], cfg['sec_user_agent'])}")
    else:
        df = run_all(cfg)
        print(consensus(df).head(30).to_string(index=False))
