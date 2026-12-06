import sqlite3
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yfinance as yf
import feedparser
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, roc_auc_score

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "rare_earth_ai.sqlite3"

TICKERS = {
    "USAR": "USA Rare Earth",
    "CRML": "Critical Metals",
    "MP": "MP Materials",
    "UUUU": "Energy Fuels",
    "NB": "NioCorp",
    "METC": "Ramaco Resources",
    "AREC": "American Resources",
    "IDR": "Idaho Strategic Resources",
}
BENCHMARKS = {
    "S&P 500": "^GSPC",
    "NASDAQ": "^IXIC",
    "VIX 변동성지수": "^VIX",
    "미국 10년물 금리": "^TNX",
    "달러지수 대용": "DX-Y.NYB",
    "희토류 ETF": "REMX",
}
# External context series used as model inputs.
CTX_TICKERS = {"market": "^GSPC", "remx": "REMX", "vix": "^VIX",
               "tnx": "^TNX", "usd": "DX-Y.NYB"}

MIN_BARS = 80            # minimum daily bars for a ticker to enter the model
SIGNAL_MARGIN = 0.04     # |p - base rate| needed before a direction is called
TRADE_COST = 0.001       # 0.1% per entry/exit in the backtest
GATE_TICKER_AUC = 0.55   # validation gates (see gate())
GATE_POOLED_AUC = 0.52

st.set_page_config(page_title="RARE EARTH AI", page_icon="🧲", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px;}
[data-testid="stMetric"] {background: rgba(120,120,120,.08); padding: 12px; border-radius: 12px;}
.small-note {font-size: .82rem; opacity: .78;}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- DB
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            ticker TEXT NOT NULL, signal_date TEXT NOT NULL, close REAL,
            probability_up REAL, direction TEXT, model TEXT, created_at TEXT,
            validated INTEGER, base_rate REAL,
            PRIMARY KEY(ticker, signal_date))""")
        con.execute("""CREATE TABLE IF NOT EXISTS outcomes (
            ticker TEXT NOT NULL, signal_date TEXT NOT NULL, next_date TEXT,
            next_close REAL, actual_return REAL, correct INTEGER,
            PRIMARY KEY(ticker, signal_date))""")
        # Daily snapshots of data that has no free history (options, short interest,
        # news tone). They become usable model inputs only after months of logging.
        con.execute("""CREATE TABLE IF NOT EXISTS snapshots (
            ticker TEXT NOT NULL, snap_date TEXT NOT NULL,
            put_call_vol REAL, put_call_oi REAL, short_pct_float REAL,
            short_ratio REAL, news_kw_score REAL, av_sentiment REAL, created_at TEXT,
            PRIMARY KEY(ticker, snap_date))""")
        for col, typ in (("validated", "INTEGER"), ("base_rate", "REAL")):
            try:  # migrate databases created by older versions
                con.execute(f"ALTER TABLE predictions ADD COLUMN {col} {typ}")
            except sqlite3.OperationalError:
                pass
init_db()

def db_read(query, params=()):
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(query, con, params=params)

def db_write(sql, params):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(sql, params)
        con.commit()

def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None

# ------------------------------------------------------------------------- data
@st.cache_data(ttl=900, show_spinner=False)
def get_history(symbol, period="5y"):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("Date").reset_index()
    needed = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    df = df[needed].dropna(subset=["Close"]).copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df.sort_values("Date").reset_index(drop=True)

def completed_bars(df):
    if df.empty:
        return df
    now_et = datetime.now(ZoneInfo("America/New_York"))
    last_date = pd.Timestamp(df.iloc[-1]["Date"]).date()
    # During a US trading day, avoid using today's still-forming daily candle.
    if now_et.weekday() < 5 and now_et.hour < 16 and last_date == now_et.date():
        return df.iloc[:-1].copy()
    return df.copy()

# ---------------------------------------------------------------------- features
FEATURE_COLS = [
    "ret1", "ret3", "ret5", "ret10", "ret1_lag1", "ret1_z",
    "sma5_gap", "sma20_gap", "sma50_gap", "rsi14", "macd_gap",
    "volatility20", "volume_z", "intraday_range", "close_position",
    "gap1", "dist_high",
    "market_ret1", "market_ret1_lag1", "remx_ret1", "vix_chg1", "tnx_chg1",
    "usd_ret1", "peer_ret1", "is_mon", "is_fri",
]

def rsi(series, n=14):
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def make_features(df, ctx=None):
    """ctx: optional dict of daily frames (Date, Close) keyed market/remx/vix/tnx/usd,
    plus 'peer_ret' (a Series of the other tickers' same-day mean return)."""
    ctx = ctx or {}
    x = df.copy()
    c, v = x["Close"], x["Volume"]
    x["ret1"] = c.pct_change()
    x["ret3"] = c.pct_change(3)
    x["ret5"] = c.pct_change(5)
    x["ret10"] = c.pct_change(10)
    x["ret1_lag1"] = x["ret1"].shift(1)
    x["sma5_gap"] = c / c.rolling(5).mean() - 1
    x["sma20_gap"] = c / c.rolling(20).mean() - 1
    x["sma50_gap"] = c / c.rolling(50).mean() - 1
    x["rsi14"] = rsi(c)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    x["macd_gap"] = (ema12 - ema26) / c
    x["volatility20"] = x["ret1"].rolling(20).std()
    x["ret1_z"] = x["ret1"] / x["volatility20"].replace(0, np.nan)
    vmean = v.rolling(20).mean()
    x["volume_z"] = (v / vmean.replace(0, np.nan)) - 1
    x["intraday_range"] = (x["High"] - x["Low"]) / c
    x["close_position"] = (c - x["Low"]) / (x["High"] - x["Low"]).replace(0, np.nan)
    x["gap1"] = x["Open"] / c.shift(1) - 1                      # overnight gap
    x["dist_high"] = c / c.rolling(252, min_periods=60).max() - 1
    dow = x["Date"].dt.dayofweek
    x["is_mon"] = (dow == 0).astype(float)
    x["is_fri"] = (dow == 4).astype(float)

    x = x.set_index("Date")
    zero = pd.Series(0.0, index=x.index)

    def aligned(key, how):
        d = ctx.get(key)
        if d is None or len(d) == 0:
            return zero
        s = d.set_index("Date")["Close"]
        ch = s.pct_change() if how == "pct" else s.diff()
        return ch.reindex(x.index).fillna(0.0)

    mk = aligned("market", "pct")
    x["market_ret1"] = mk
    x["market_ret1_lag1"] = mk.shift(1).fillna(0.0)
    x["remx_ret1"] = aligned("remx", "pct")
    x["vix_chg1"] = aligned("vix", "pct")
    x["tnx_chg1"] = aligned("tnx", "diff")
    x["usd_ret1"] = aligned("usd", "pct")
    peer = ctx.get("peer_ret")
    x["peer_ret1"] = zero if peer is None else peer.reindex(x.index).fillna(0.0)
    x = x.reset_index()
    x[FEATURE_COLS] = x[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    return x, FEATURE_COLS

def rule_score(df):
    # Transparent fallback score; not represented as a trained AI probability.
    f, _ = make_features(df)
    z = f.dropna().iloc[-1]
    score = 0
    reasons = []
    if z["sma20_gap"] > 0: score += 1; reasons.append("20일선 위")
    else: score -= 1; reasons.append("20일선 아래")
    if z["sma50_gap"] > 0: score += 1; reasons.append("50일선 위")
    else: score -= 1; reasons.append("50일선 아래")
    if z["macd_gap"] > 0: score += 1; reasons.append("MACD 양호")
    else: score -= 1; reasons.append("MACD 약세")
    if z["rsi14"] < 35: score += 1; reasons.append("RSI 과매도 반등 후보")
    elif z["rsi14"] > 70: score -= 1; reasons.append("RSI 과열")
    p = min(0.68, max(0.32, 0.5 + score*0.045))
    return p, reasons, z

# ------------------------------------------------------------------------ models
def new_lr():
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(C=0.05, max_iter=1000))])

def new_gb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          random_state=0)

def fit_models(X, y):
    return new_lr().fit(X, y), new_gb().fit(X, y)

def predict_models(models, X):
    p_lr = models[0].predict_proba(X)[:, 1]
    p_gb = models[1].predict_proba(X)[:, 1]
    return p_lr, p_gb, (p_lr + p_gb) / 2

def direction_from(p, base):
    rel = p - base
    if rel >= SIGNAL_MARGIN: return "상승"
    if rel <= -SIGNAL_MARGIN: return "하락"
    return "중립"

def safe_auc(y, p):
    y = np.asarray(y)
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))

def oof_metrics(o):
    """Out-of-fold quality of the ensemble for one slice of rows (or all rows)."""
    if len(o) < 40 or o["target"].nunique() < 2:
        return None
    y = o["target"].to_numpy()
    m = {"n": int(len(o)),
         "auc": safe_auc(y, o["p"]), "auc_lr": safe_auc(y, o["p_lr"]),
         "auc_gb": safe_auc(y, o["p_gb"]),
         "brier": float(brier_score_loss(y, o["p"])),
         "brier_base": float(brier_score_loss(y, o["base"]))}
    m["brier_skill"] = 1 - m["brier"] / m["brier_base"] if m["brier_base"] > 0 else None
    rel = (o["p"] - o["base"]).to_numpy()
    up, dn = rel >= SIGNAL_MARGIN, rel <= -SIGNAL_MARGIN
    sig = up | dn
    m["n_signal"] = int(sig.sum())
    m["acc_signal"] = m["acc_base_signal"] = None
    if sig.sum() >= 10:
        m["acc_signal"] = float((up[sig].astype(int) == y[sig]).mean())
        m["acc_base_signal"] = float(((o["base"].to_numpy()[sig] >= 0.5).astype(int) == y[sig]).mean())
    return m

def gate(m, pooled):
    """A direction is only shown when validation supports it. Provisional, not proof."""
    reasons = []
    if m is None:
        return False, ["검증 표본이 부족합니다"]
    if m["auc"] is None or m["auc"] < GATE_TICKER_AUC:
        reasons.append(f"종목 AUC {('N/A' if m['auc'] is None else format(m['auc'], '.3f'))} < {GATE_TICKER_AUC}")
    if m["brier_skill"] is None or m["brier_skill"] <= 0:
        reasons.append("확률 오차(Brier)가 '평균만 찍기'보다 낫지 않음")
    if pooled is None or pooled["auc"] is None or pooled["auc"] < GATE_POOLED_AUC:
        reasons.append(f"전체 통합 AUC가 {GATE_POOLED_AUC} 미만")
    return (not reasons), reasons

def backtest(o):
    """Long-only on days the model called 상승, cash otherwise, with trading costs."""
    o = o.sort_values("Date")
    if len(o) < 20:
        return None
    pos = ((o["p"] - o["base"]) >= SIGNAL_MARGIN).astype(float).to_numpy()
    prev = np.r_[0.0, pos[:-1]]
    nr = o["next_ret"].to_numpy()
    ret = pos * nr - TRADE_COST * np.abs(pos - prev)
    on = pos == 1
    return {
        "dates": o["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "strategy": np.cumprod(1 + ret).tolist(),
        "buyhold": np.cumprod(1 + nr).tolist(),
        "n_days": int(len(o)), "n_signal_days": int(on.sum()),
        "n_entries": int(((pos == 1) & (prev == 0)).sum()),
        "signal_win": float((nr[on] > 0).mean()) if on.sum() else None,
        "signal_avg": float(nr[on].mean()) if on.sum() else None,
        "other_avg": float(nr[~on].mean()) if (~on).sum() else None,
    }

def build_panel_result(hists, ctx):
    """Train ONE model on all tickers together (many more samples than any single stock),
    validate it with expanding-window folds by calendar date, and score each ticker."""
    retdf = pd.DataFrame({s: h.set_index("Date")["Close"].pct_change() for s, h in hists.items()})
    frames, latest = [], {}
    for s, h in hists.items():
        c = dict(ctx or {})
        c["peer_ret"] = retdf.drop(columns=[s]).mean(axis=1) if retdf.shape[1] > 1 else None
        f, cols = make_features(h, c)
        nxt = f["Close"].shift(-1)
        f["target"] = (nxt > f["Close"]).astype(float).where(nxt.notna())
        f["next_ret"] = nxt / f["Close"] - 1
        f["ticker"] = s
        ok = f.dropna(subset=cols)
        if ok.empty:
            continue
        last = ok.iloc[-1]
        latest[s] = {"row": last[cols].astype(float), "date": pd.Timestamp(last["Date"]),
                     "close": float(last["Close"]),
                     "tech": {k: float(last[k]) for k in ("rsi14", "sma20_gap", "sma50_gap", "macd_gap")}}
        frames.append(ok)
    if not frames:
        return None
    lab = pd.concat(frames, ignore_index=True).dropna(subset=["target"]).copy()
    if len(lab) < 150 or lab["target"].nunique() < 2:
        return None

    cols = FEATURE_COLS
    dates = np.sort(lab["Date"].drop_duplicates().to_numpy())
    test_size, min_train = 40, 120
    n_splits = min(6, (len(dates) - min_train) // test_size)
    oof = []
    for k in range(max(n_splits, 0)):
        start = len(dates) - n_splits * test_size
        d0 = pd.Timestamp(dates[start + k * test_size])
        d1 = pd.Timestamp(dates[start + (k + 1) * test_size - 1])
        tr = lab[lab["Date"] < d0]
        te = lab[(lab["Date"] >= d0) & (lab["Date"] <= d1)]
        if te.empty or tr["target"].nunique() < 2:
            continue
        models = fit_models(tr[cols], tr["target"])
        p_lr, p_gb, p = predict_models(models, te[cols])
        o = te[["Date", "ticker", "target", "next_ret"]].copy()
        o["p_lr"], o["p_gb"], o["p"] = p_lr, p_gb, p
        o["base"] = o["ticker"].map(tr.groupby("ticker")["target"].mean()).fillna(tr["target"].mean())
        oof.append(o)
    oof = pd.concat(oof, ignore_index=True) if oof else pd.DataFrame()
    pooled = oof_metrics(oof) if not oof.empty else None

    models = fit_models(lab[cols], lab["target"])
    base_all = lab.groupby("ticker")["target"].mean()
    out = {}
    for s, L in latest.items():
        X = pd.DataFrame([L["row"]])[cols]
        p_lr, p_gb, p = predict_models(models, X)
        base = float(base_all.get(s, lab["target"].mean()))
        o_s = oof[oof["ticker"] == s] if not oof.empty else oof
        m = oof_metrics(o_s) if len(o_s) else None
        ok, why = gate(m, pooled)
        out[s] = {"p": float(p[0]), "p_lr": float(p_lr[0]), "p_gb": float(p_gb[0]),
                  "base": base, "validated": bool(ok), "gate_reasons": why,
                  "metrics": m, "backtest": backtest(o_s) if len(o_s) else None,
                  "signal_date": L["date"].strftime("%Y-%m-%d"), "tech": L["tech"],
                  "n_train": int((lab["ticker"] == s).sum())}
    return {"tickers": out, "pooled": pooled, "n_rows": int(len(lab)),
            "n_tickers": int(lab["ticker"].nunique()), "n_folds": int(n_splits)}

@st.cache_data(ttl=900, show_spinner="모델 학습 중… (최초 1회는 수십 초 걸릴 수 있어요)")
def run_panel(symbols):
    ctx = {}
    for k, t in CTX_TICKERS.items():
        try:
            ctx[k] = completed_bars(get_history(t, "5y"))
        except Exception:
            ctx[k] = pd.DataFrame()
    hists = {}
    for s in symbols:
        try:
            h = completed_bars(get_history(s))
            if len(h) >= MIN_BARS:
                hists[s] = h
        except Exception:
            pass
    if not hists:
        return None
    return build_panel_result(hists, ctx)

def vol_forecast(hist, lam=0.94, window=120):
    """Next-day 80% price band from EWMA volatility. Volatility is far more predictable
    than direction. Coverage is checked out-of-sample (quantiles use only past data)."""
    r = hist["Close"].pct_change().dropna().reset_index(drop=True)
    if len(r) < 100:
        return None
    sig = np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=False).mean())
    z = (r.shift(-1) / sig).dropna().reset_index(drop=True)
    if len(z) < 100:
        return None
    inside = []
    for i in range(max(60, len(z) - window), len(z)):
        past = z.iloc[:i]
        inside.append(bool(past.quantile(0.10) <= z.iloc[i] <= past.quantile(0.90)))
    return {"sigma": float(sig.iloc[-1]),
            "q_lo": float(z.quantile(0.10)), "q_hi": float(z.quantile(0.90)),
            "coverage": float(np.mean(inside)) if inside else None, "n_cov": len(inside)}

# ------------------------------------------------------------------- news & co
@st.cache_data(ttl=900, show_spinner=False)
def get_news(query):
    url = "https://news.google.com/rss/search"
    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    try:
        r = requests.get(url, params=params, timeout=15,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        feed = feedparser.parse(r.content)
    except Exception:
        return []  # a news outage must not take down the whole page
    rows = []
    for e in feed.entries[:12]:
        rows.append({"title": e.get("title", ""), "link": e.get("link", ""),
                     "published": e.get("published", ""), "summary": e.get("summary", "")})
    return rows

@st.cache_data(ttl=3600, show_spinner=False)
def get_av_news_sentiment(symbol, api_key):
    """Optional Alpha Vantage news sentiment; availability/rate limits depend on plan."""
    if not api_key:
        return None
    try:
        url = "https://www.alphavantage.co/query"
        params = {"function": "NEWS_SENTIMENT", "tickers": symbol,
                  "limit": 10, "apikey": api_key}
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        feed = data.get("feed", [])
        if not feed:
            return {"items": [], "score": None, "note": data.get("Note") or data.get("Information") or data.get("Error Message")}
        scores = []
        items = []
        for item in feed:
            ticker_scores = item.get("ticker_sentiment", [])
            match = [x for x in ticker_scores if x.get("ticker") == symbol]
            if match:
                try:
                    scores.append(float(match[0].get("ticker_sentiment_score")))
                except (TypeError, ValueError):
                    pass
            items.append({"title": item.get("title", ""), "url": item.get("url", ""),
                          "time": item.get("time_published", ""),
                          "sentiment": item.get("overall_sentiment_label", "")})
        return {"items": items, "score": float(np.mean(scores)) if scores else None, "note": None}
    except Exception as e:
        return {"items": [], "score": None, "note": str(e)}

def sentiment_score(items):
    positive = ["contract", "funding", "grant", "approval", "production", "commission",
                "partnership", "investment", "expansion", "positive", "record", "award",
                "supply agreement", "subsidy", "permit", "deal"]
    negative = ["dilution", "offering", "delay", "lawsuit", "investigation", "loss",
                "suspension", "bankruptcy", "default", "shortfall", "negative", "downgrade",
                "debt", "selloff", "halt"]
    score, used = 0, []
    for item in items:
        title = item["title"].lower()
        p = sum(w in title for w in positive)
        n = sum(w in title for w in negative)
        if p or n:
            score += p-n
            used.append((item["title"], p-n))
    return score, used

@st.cache_data(ttl=1800, show_spinner=False)
def get_options_summary(symbol):
    try:
        t = yf.Ticker(symbol)
        expiries = list(t.options)
        if not expiries:
            return None
        today = pd.Timestamp.now("UTC").date()
        expiry = min(expiries, key=lambda x: abs((pd.Timestamp(x).date()-today).days-30))
        chain = t.option_chain(expiry)
        callv = float(chain.calls["volume"].fillna(0).sum())
        putv = float(chain.puts["volume"].fillna(0).sum())
        calloi = float(chain.calls["openInterest"].fillna(0).sum())
        putoi = float(chain.puts["openInterest"].fillna(0).sum())
        return {"expiry": expiry, "call_volume": callv, "put_volume": putv,
                "put_call_volume": putv/callv if callv else None,
                "call_oi": calloi, "put_oi": putoi,
                "put_call_oi": putoi/calloi if calloi else None}
    except Exception:
        return None

@st.cache_data(ttl=1800, show_spinner=False)
def get_short_data(symbol):
    try:
        info = yf.Ticker(symbol).info
        return {
            "shortPercentOfFloat": info.get("shortPercentOfFloat"),
            "shortRatio": info.get("shortRatio"),
            "sharesShort": info.get("sharesShort"),
            "sharesShortPriorMonth": info.get("sharesShortPriorMonth"),
            "dateShortInterest": info.get("dateShortInterest")
        }
    except Exception:
        return {}

@st.cache_data(ttl=21600, show_spinner=False)
def get_next_earnings(symbol):
    """Next earnings date if Yahoo provides it (earnings days are far more volatile)."""
    try:
        cal = yf.Ticker(symbol).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not dates:
            return None
        today = datetime.now(ZoneInfo("America/New_York")).date()
        future = sorted(d for d in dates if d >= today)
        return future[0].isoformat() if future else None
    except Exception:
        return None

def save_snapshot(symbol, opt, short, news_score, av_score):
    snap_date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    opt, short = opt or {}, short or {}
    db_write("""INSERT OR REPLACE INTO snapshots
        (ticker,snap_date,put_call_vol,put_call_oi,short_pct_float,short_ratio,
         news_kw_score,av_sentiment,created_at) VALUES(?,?,?,?,?,?,?,?,?)""",
        (symbol, snap_date, _f(opt.get("put_call_volume")), _f(opt.get("put_call_oi")),
         _f(short.get("shortPercentOfFloat")), _f(short.get("shortRatio")),
         _f(news_score), _f(av_score), datetime.now(timezone.utc).isoformat()))

# ------------------------------------------------------------------ prediction log
def save_prediction(symbol, date, close, p, direction, model, validated, base):
    db_write("""INSERT OR REPLACE INTO predictions
        (ticker,signal_date,close,probability_up,direction,model,created_at,validated,base_rate)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (symbol, date, close, p, direction, model, datetime.now(timezone.utc).isoformat(),
         int(validated), base))

def update_outcomes(symbol, hist):
    preds = db_read("SELECT * FROM predictions WHERE ticker=?", (symbol,))
    if preds.empty or hist.empty:
        return
    prices = hist.set_index(hist["Date"].dt.strftime("%Y-%m-%d"))["Close"]
    rows = []
    for _, row in preds.iterrows():
        d = row["signal_date"]
        future = prices[prices.index > d]
        if future.empty:
            continue
        nd, nc = future.index[0], float(future.iloc[0])
        ret = nc / float(row["close"]) - 1
        if row["direction"] == "중립":
            correct = None  # no call was made, so it is neither a hit nor a miss
        else:
            correct = int((ret > 0 and row["direction"] == "상승") or
                          (ret <= 0 and row["direction"] == "하락"))
        rows.append((symbol, d, nd, nc, ret, correct))
    if rows:
        with sqlite3.connect(DB_PATH) as con:
            con.executemany("""INSERT OR REPLACE INTO outcomes
                (ticker,signal_date,next_date,next_close,actual_return,correct)
                VALUES(?,?,?,?,?,?)""", rows)

# ------------------------------------------------------------------------ analysis
def analyze_stock(symbol, panel):
    """Score one ticker from the shared model and log the prediction."""
    hist = completed_bars(get_history(symbol))
    if len(hist) < MIN_BARS:
        return None
    signal_date = pd.Timestamp(hist.iloc[-1]["Date"]).strftime("%Y-%m-%d")
    t = ((panel or {}).get("tickers") or {}).get(symbol)
    if t and t["signal_date"] == signal_date:
        p, base, validated = t["p"], t["base"], t["validated"]
        z, reasons, model_name = t["tech"], [], "통합 학습: 로지스틱 + 그래디언트 부스팅 앙상블"
    else:
        p, reasons, z = rule_score(hist)
        base, validated, t = 0.5, False, None
        model_name = "기술적 규칙 기반 대체 모델"
    direction = direction_from(p, base)
    close = float(hist.iloc[-1]["Close"])
    prev = float(hist.iloc[-2]["Close"])
    save_prediction(symbol, signal_date, close, p, direction, model_name, validated, base)
    update_outcomes(symbol, hist)
    try:
        vol = vol_forecast(hist)
    except Exception:
        vol = None
    return {"hist": hist, "p": p, "base": base, "validated": validated, "t": t,
            "model_name": model_name, "z": z, "reasons": reasons, "close": close,
            "chg": close/prev-1, "direction": direction, "vol": vol}

def verdict(a):
    if a["t"] is None:
        return "판단 보류"
    return a["direction"] if a["validated"] else "판단 보류"

def render_stock(symbol, company, a, av_key):
    st.subheader(f"{symbol} · {company}")
    if a is None:
        st.warning("가격 데이터를 충분히 가져오지 못했습니다(상장 기간이 짧거나 데이터 지연). 잠시 후 다시 시도해 주세요.")
        return
    hist, p, base, t = a["hist"], a["p"], a["base"], a["t"]
    close, chg, vol = a["close"], a["chg"], a["vol"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("최근 종가", f"${close:,.2f}", f"{chg*100:+.2f}%")
    c2.metric("다음 거래일 상승 확률", f"{p*100:.1f}%",
              f"평소 상승 비율 {base*100:.0f}% 대비 {(p-base)*100:+.1f}%p", delta_color="off")
    c3.metric("모델 판단", verdict(a))
    c4.metric("학습 표본", f"{t['n_train']:,}일(통합 {st.session_state.get('n_rows', 0):,})" if t else "규칙 모델")
    st.progress(int(round(min(max(p, 0), 1)*100)))

    if t is None:
        st.warning("이 종목은 통합 모델에 아직 쓸 데이터가 부족해 단순 규칙 점수만 표시합니다. 방향 판단은 보류됩니다.")
    elif a["validated"]:
        if a["direction"] == "중립":
            st.success("검증 통과(잠정) 종목이지만, 오늘은 상승·하락 어느 쪽도 뚜렷하지 않아 '중립'입니다.")
        else:
            st.success(f"검증 통과(잠정): 과거 시간순 검증에서 평균 찍기보다 나았습니다. 오늘 판단: {a['direction']}")
    else:
        st.warning("판단 보류 — 검증 미달: " + " / ".join(t["gate_reasons"]) +
                   f". (확률만 보면 방향은 '{a['direction']}'이지만 신뢰하기 어렵습니다.)")

    if vol:
        lo = close * (1 + vol["q_lo"] * vol["sigma"])
        hi = close * (1 + vol["q_hi"] * vol["sigma"])
        v1, v2, v3 = st.columns(3)
        v1.metric("내일 예상 변동폭(1σ)", f"±{vol['sigma']*100:.1f}%")
        v2.metric("내일 종가 80% 구간", f"${lo:,.2f} ~ ${hi:,.2f}")
        v3.metric("과거 구간 적중률",
                  f"{vol['coverage']*100:.0f}%" if vol["coverage"] is not None else "N/A",
                  "목표 80%", delta_color="off")
        st.caption("변동폭은 방향보다 훨씬 예측하기 쉬운 값입니다. 구간 적중률이 80%에서 많이 벗어나면 구간을 믿지 마세요.")
    earn = get_next_earnings(symbol)
    if earn:
        days = (pd.Timestamp(earn).date() - datetime.now(ZoneInfo("America/New_York")).date()).days
        msg = f"다음 실적 발표 예정: {earn} (D-{days})"
        (st.warning if days <= 3 else st.caption)(msg + (" — 발표 전후는 변동성이 커서 모델이 더 틀리기 쉽습니다." if days <= 3 else ""))

    z = a["z"]
    if a["reasons"]:
        st.write("판단 근거: " + " · ".join(a["reasons"]))
    else:
        st.write(f"기술지표: RSI {float(z['rsi14']):.1f} · "
                 f"20일선 괴리 {float(z['sma20_gap'])*100:+.1f}% · "
                 f"50일선 괴리 {float(z['sma50_gap'])*100:+.1f}% · "
                 f"MACD 괴리 {float(z['macd_gap'])*100:+.2f}%")
    chart = go.Figure()
    chart.add_trace(go.Candlestick(x=hist["Date"], open=hist["Open"], high=hist["High"],
                                   low=hist["Low"], close=hist["Close"], name=symbol))
    chart.add_trace(go.Scatter(x=hist["Date"], y=hist["Close"].rolling(20).mean(),
                               name="20일선", line={"width": 1.5}))
    chart.update_layout(height=330, margin=dict(l=5, r=5, t=20, b=5),
                        xaxis_rangeslider_visible=False)
    st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})

    with st.expander("검증 상세 · 백테스트 (과거 시간순 검증 구간)"):
        m = t["metrics"] if t else None
        if not m:
            st.info("이 종목은 검증에 쓸 표본이 부족합니다.")
        else:
            st.write(f"검증 표본 {m['n']}일 · AUC **{m['auc']:.3f}** "
                     f"(로지스틱 {m['auc_lr']:.3f} / 부스팅 {m['auc_gb']:.3f}) · "
                     f"Brier 개선율 **{m['brier_skill']*100:+.1f}%**")
            if m["acc_signal"] is not None:
                st.write(f"방향을 제시한 {m['n_signal']}일의 적중률 {m['acc_signal']*100:.1f}% "
                         f"vs 기준선 {m['acc_base_signal']*100:.1f}%")
            st.caption("AUC 0.50은 동전 던지기, 0.55 이상이면 약한 신호입니다. Brier 개선율이 0 이하면 "
                       "'평소 상승 비율만 찍기'보다 못하다는 뜻입니다.")
        bt = t["backtest"] if t else None
        if bt:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bt["dates"], y=bt["strategy"], name="모델 신호 따라 매매(비용 반영)"))
            fig.add_trace(go.Scatter(x=bt["dates"], y=bt["buyhold"], name="그냥 보유"))
            fig.update_layout(height=260, margin=dict(l=5, r=5, t=20, b=5))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.write(f"모델 {(bt['strategy'][-1]-1)*100:+.1f}% vs 보유 {(bt['buyhold'][-1]-1)*100:+.1f}% · "
                     f"신호일 {bt['n_signal_days']}/{bt['n_days']}일 · 진입 {bt['n_entries']}회")
            if bt["signal_avg"] is not None and bt["other_avg"] is not None:
                st.write(f"다음날 평균 수익률: 신호일 {bt['signal_avg']*100:+.2f}% / 그 외 {bt['other_avg']*100:+.2f}%")
            st.caption(f"매수·청산마다 {TRADE_COST*100:.1f}% 비용을 가정한 롱 온리 시뮬레이션입니다. "
                       "슬리피지와 세금은 빠져 있고, 검증 구간이 짧아 우연일 수 있습니다.")

    with st.expander("옵션·공매도 데이터"):
        opt = get_options_summary(symbol)
        if opt:
            x, y, w = st.columns(3)
            x.metric("풋/콜 거래량", f"{opt['put_call_volume']:.2f}" if opt["put_call_volume"] is not None else "N/A")
            y.metric("풋/콜 미결제약정", f"{opt['put_call_oi']:.2f}" if opt["put_call_oi"] is not None else "N/A")
            w.metric("옵션 만기", opt["expiry"])
            st.caption(f"콜 거래량 {opt['call_volume']:,.0f} · 풋 거래량 {opt['put_volume']:,.0f}. "
                       "Yahoo Finance에서 제공되는 체인 기준이며 실시간 전체 시장 데이터가 아닐 수 있습니다.")
        else:
            st.info("현재 옵션 체인을 가져오지 못했습니다. 데이터 미제공은 중립 신호로 처리합니다.")
        short = get_short_data(symbol)
        if any(v is not None for v in short.values()):
            st.write("공매도 관련 공개 필드(갱신 주기·기준일이 일정하지 않을 수 있음)")
            st.json({k: v for k, v in short.items() if v is not None})
        else:
            st.info("공매도 데이터가 제공되지 않았습니다. 공매도 잔고를 실시간 데이터처럼 추정하지 않습니다.")

    news = get_news(f'"{symbol}" OR "{company}" rare earth')
    ns, used = sentiment_score(news)
    st.write(f"최근 뉴스 제목 기반 키워드 점수: **{ns:+d}** (정밀 감성 AI가 아닌 참고용)")
    av_news = get_av_news_sentiment(symbol, av_key)
    if av_key:
        if av_news and av_news.get("score") is not None:
            st.write(f"Alpha Vantage 종목 뉴스 감성 점수: **{av_news['score']:+.3f}**")
            for item in av_news["items"][:4]:
                st.markdown(f"- [{item['title']}]({item['url']}) · {item['sentiment']}")
        else:
            st.caption("Alpha Vantage 뉴스 감성을 가져오지 못했습니다: " + str((av_news or {}).get("note") or "응답 데이터 없음"))
    if news:
        for item in news[:6]:
            st.markdown(f"- [{item['title']}]({item['link']})")
    else:
        st.caption("관련 뉴스 RSS를 가져오지 못했습니다.")
    try:  # log today's snapshot so these inputs gain a history over time
        save_snapshot(symbol, opt, short, ns, (av_news or {}).get("score"))
    except Exception:
        pass

    with st.expander("예측 기록"):
        rec = db_read("SELECT * FROM predictions WHERE ticker=? ORDER BY signal_date DESC LIMIT 20", (symbol,))
        if not rec.empty:
            st.dataframe(rec, use_container_width=True, hide_index=True)
        out = db_read("SELECT * FROM outcomes WHERE ticker=? AND correct IS NOT NULL ORDER BY signal_date DESC LIMIT 60", (symbol,))
        if not out.empty:
            st.metric("기록된 방향 적중률", f"{out['correct'].mean()*100:.1f}%", f"신호 {len(out)}회")

# ---------------------------------------------------------------------------- UI
st.title("🧲 RARE EARTH AI")
st.caption("희토류·핵심광물 관련 미국 상장 종목 | 다음 거래일 방향·변동폭 분석 · 모바일 최적화")
st.info("데이터는 지연·누락될 수 있습니다. 예측 확률은 매매 성공 확률을 보장하지 않으며, 자동 주문 기능은 없습니다.")

with st.sidebar:
    st.header("설정")
    st.write("데이터 갱신: 페이지 진입 및 15분 간격")
    st.write("기본 가격 데이터: Yahoo Finance")
    av_key = st.text_input("Alpha Vantage API 키 (선택)", type="password",
                           help="뉴스 감성 데이터를 추가로 조회할 때 사용합니다.")
    st.caption("입력한 키는 Alpha Vantage 뉴스 감성 조회에 사용됩니다. API 플랜별 호출 제한이 적용됩니다.")
    if st.button("캐시 새로고침", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if st.button("🔄 지금 전체 데이터 다시 분석", type="primary", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

# Auto-rerun while the dashboard session is open; hosting sleep limits still apply.
st_autorefresh(interval=15 * 60 * 1000, key="rare-earth-auto-refresh")

benchmark_data = {}
for label, ticker in BENCHMARKS.items():
    try:
        benchmark_data[ticker] = completed_bars(get_history(ticker, "5y"))
    except Exception:
        benchmark_data[ticker] = pd.DataFrame()

try:
    panel = run_panel(tuple(TICKERS))
except Exception:
    panel = None
st.session_state["n_rows"] = (panel or {}).get("n_rows", 0)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["종목별 분석", "시장 환경", "예측 성적", "기록·백업", "KRX 상위20"])
with tab1:
    analyses = {}
    for symbol in TICKERS:
        try:
            analyses[symbol] = analyze_stock(symbol, panel)
        except Exception:
            analyses[symbol] = None  # one bad ticker must not break the others
    rows = []
    for symbol, company in TICKERS.items():
        a = analyses[symbol]
        if a is None:
            rows.append({"종목": symbol, "회사": company, "종가": None, "전일비": None,
                         "상승확률": None, "판단": "데이터 부족", "검증": "-", "예상변동": None})
        else:
            rows.append({"종목": symbol, "회사": company, "종가": round(a["close"], 2),
                         "전일비": f"{a['chg']*100:+.2f}%",
                         "상승확률": f"{a['p']*100:.1f}%", "판단": verdict(a),
                         "검증": "통과" if a["validated"] else "미달",
                         "예상변동": f"±{a['vol']['sigma']*100:.1f}%" if a["vol"] else None})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    pooled = (panel or {}).get("pooled")
    with st.expander("모델 검증 요약 (전 종목 통합)"):
        if not panel or not pooled:
            st.info("검증에 쓸 데이터가 아직 부족합니다.")
        else:
            st.write(f"{panel['n_tickers']}개 종목 · 학습 {panel['n_rows']:,}행 · 검증 {pooled['n']:,}건 "
                     f"({panel['n_folds']}개 시간 구간, 매 구간 과거만으로 학습)")
            q1, q2, q3 = st.columns(3)
            q1.metric("통합 AUC", f"{pooled['auc']:.3f}", "0.50 = 동전 던지기", delta_color="off")
            q2.metric("Brier 개선율", f"{pooled['brier_skill']*100:+.1f}%", "0% 이하 = 평균 찍기와 동급", delta_color="off")
            q3.metric("신호 제시 비율", f"{pooled['n_signal']/pooled['n']*100:.0f}%")
            st.caption(f"로지스틱 AUC {pooled['auc_lr']:.3f} · 부스팅 AUC {pooled['auc_gb']:.3f}. "
                       "AUC가 0.52 안팎이면 사실상 예측력이 거의 없다는 뜻입니다. 통과 기준은 잠정적이며 "
                       "통과해도 미래 수익을 보장하지 않습니다.")
            tab_rows = []
            for s, tt in panel["tickers"].items():
                mm = tt["metrics"]
                tab_rows.append({"종목": s, "검증표본": mm["n"] if mm else 0,
                                 "AUC": round(mm["auc"], 3) if mm and mm["auc"] else None,
                                 "Brier개선%": round(mm["brier_skill"]*100, 1) if mm and mm["brier_skill"] is not None else None,
                                 "검증": "통과" if tt["validated"] else "미달"})
            st.dataframe(pd.DataFrame(tab_rows), use_container_width=True, hide_index=True)

    choice = st.selectbox("상세 분석 종목", list(TICKERS),
                          format_func=lambda k: f"{k} · {TICKERS[k]}")
    render_stock(choice, TICKERS[choice], analyses[choice], av_key)

with tab2:
    st.subheader("시장·희토류 관련 참고 지표")
    cols = st.columns(2)
    for i, (label, ticker) in enumerate(BENCHMARKS.items()):
        d = benchmark_data.get(ticker, pd.DataFrame())
        with cols[i % 2]:
            if not d.empty and len(d) > 1:
                last, prev = float(d.iloc[-1]["Close"]), float(d.iloc[-2]["Close"])
                st.metric(label, f"{last:,.2f}", f"{(last/prev-1)*100:+.2f}%")
            else:
                st.metric(label, "데이터 없음")
    st.caption("REMX는 희토류·전략금속 관련 ETF의 대용 지표이며 현물 희토류 가격이 아닙니다. "
               "^TNX는 10년물 국채 수익률 지수입니다. 이 지표들의 당일 변화는 모델 입력으로도 쓰입니다.")

with tab3:
    st.subheader("누적 예측 성적 (실제 다음 거래일 종가 기준)")
    outcomes = db_read("""SELECT o.*, p.validated, p.direction FROM outcomes o
                          LEFT JOIN predictions p ON o.ticker=p.ticker AND o.signal_date=p.signal_date
                          ORDER BY o.signal_date DESC""")
    sig = outcomes.dropna(subset=["correct"]) if not outcomes.empty else outcomes
    if sig.empty:
        st.info("아직 방향을 제시하고 다음 거래일 종가까지 확정된 기록이 없습니다. "
                "앱을 여는 날마다 예측이 저장되며 성적이 쌓입니다. '중립' 예측은 적중률에서 제외됩니다.")
    else:
        g1, g2 = st.columns(2)
        g1.metric("전체 방향 적중률", f"{sig['correct'].mean()*100:.1f}%", f"신호 {len(sig)}회", delta_color="off")
        ver = sig[sig["validated"] == 1]
        g2.metric("검증 통과 신호만", f"{ver['correct'].mean()*100:.1f}%" if len(ver) else "N/A",
                  f"신호 {len(ver)}회", delta_color="off")
        summary = sig.groupby("ticker").agg(
            신호횟수=("correct", "count"),
            방향적중률=("correct", "mean"),
            평균다음날수익률=("actual_return", "mean")
        ).reset_index()
        summary["방향적중률"] = (summary["방향적중률"]*100).round(1).astype(str)+"%"
        summary["평균다음날수익률"] = (summary["평균다음날수익률"]*100).round(2).astype(str)+"%"
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.dataframe(outcomes, use_container_width=True, hide_index=True)
        st.caption("표본이 수십 회 미만이면 적중률은 우연과 구분하기 어렵습니다.")

with tab4:
    st.subheader("기록 백업 · 데이터 스냅샷")
    st.write("Streamlit Cloud는 재시작되면 이 기록이 사라질 수 있습니다. 주기적으로 CSV로 내려받아 보관하세요.")
    for name, table in (("예측 기록", "predictions"), ("결과 기록", "outcomes"), ("스냅샷", "snapshots")):
        df_t = db_read(f"SELECT * FROM {table}")
        st.download_button(f"{name} CSV 내려받기 ({len(df_t)}행)",
                           df_t.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{table}.csv", mime="text/csv",
                           key=f"dl_{table}", use_container_width=True)
    st.caption("스냅샷은 옵션 풋/콜 비율, 공매도 비율, 뉴스 점수의 일별 기록입니다. 이 데이터는 무료로 "
               "과거 이력을 구할 수 없어서, 지금부터 쌓아야 몇 달 뒤 모델 입력으로 검증해 볼 수 있습니다. "
               "상세 분석 종목을 열면 그 종목이 자동 저장됩니다.")
    if st.button("전 종목 옵션·뉴스 스냅샷 저장", use_container_width=True):
        saved = 0
        for s, comp in TICKERS.items():
            try:
                o_ = get_options_summary(s)
                sh_ = get_short_data(s)
                nws = get_news(f'"{s}" OR "{comp}" rare earth')
                save_snapshot(s, o_, sh_, sentiment_score(nws)[0],
                              (get_av_news_sentiment(s, av_key) or {}).get("score"))
                saved += 1
            except Exception:
                pass
        st.success(f"{saved}개 종목 스냅샷을 저장했습니다.")
    snaps = db_read("SELECT * FROM snapshots ORDER BY snap_date DESC, ticker LIMIT 40")
    if not snaps.empty:
        st.dataframe(snaps, use_container_width=True, hide_index=True)

with tab5:
    try:
        from krx_view import render_krx_tab
        render_krx_tab()
    except Exception as e:  # 이 탭의 오류가 다른 화면을 막지 않도록
        st.error(f"KRX 탭을 불러오지 못했습니다: {type(e).__name__}: {e}")

st.caption("모델: 8개 종목 통합 학습(로지스틱 회귀 + 그래디언트 부스팅 평균) + 시장·섹터·VIX·금리·달러 입력. "
           "뉴스 키워드, 옵션 체인, 공매도 필드는 보조 정보이며 모델 확률에 반영되지 않습니다. "
           "확률의 신뢰도는 충분한 표본과 장기간의 실거래 전 검증이 필요합니다.")
