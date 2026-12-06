#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""코스피·코스닥 전 종목 일일 수익률 예측 순위 (1일/1주/1개월/3개월/6개월/1년).

매일 GitHub Actions에서 실행되어 data/krx/ 아래에 결과를 저장합니다.

  1) 종목 목록과 일봉(종가·거래량)을 수집
  2) 종목 간 순위(cross-section) 기반 특징을 만들고, 기간별로 '시장 대비 초과수익'을 예측하는 모델 학습
  3) 과거 시간순 검증(정보 누수 차단)으로 순위 예측력(IC)과 상위 20 성과를 측정
  4) 기간별 상위 20 종목을 저장하고, 과거에 뽑았던 종목의 실제 성과를 누적 기록

주의: 연구용 도구입니다. 과거 검증은 '현재 상장 종목'만 대상이라 생존편향으로 실제보다 좋게 나옵니다.
"""
import argparse
import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONS = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "6m": 126, "1y": 252}
STRIDE = 5                 # 학습/검증 표본은 5거래일마다 한 번씩(겹침 완화, 메모리 절약)
TOPN = 20
MAX_TRAIN_ROWS = 300_000
N_FOLDS = 4
MIN_TRAIN_DATES = 40       # 학습에 필요한 최소 표본 날짜 수
MIN_CROSS = 30             # 하루 순위 평가에 필요한 최소 종목 수
VALIDATE_EVERY_DAYS = 6    # 검증은 일주일에 한 번만 다시 계산(속도)
ART_JUMP = 0.35            # 하루 ±35% 초과 변동은 액면분할 등 데이터 오류로 보고 그 이전 구간을 버림
GATE_IC, GATE_T = 0.02, 1.5
VERSION = 1


# ----------------------------------------------------------------------------
# 종목 목록
# ----------------------------------------------------------------------------
def _listing_fdr():
    import FinanceDataReader as fdr
    frames = []
    for mk in ("KOSPI", "KOSDAQ"):
        df = fdr.StockListing(mk)
        cc = "Code" if "Code" in df.columns else "Symbol"
        d = pd.DataFrame({"code": df[cc].astype(str).str.strip(),
                          "name": df["Name"].astype(str), "market": mk})
        if "Marcap" in df.columns:
            d["marcap_eok"] = pd.to_numeric(df["Marcap"], errors="coerce") / 1e8
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def _listing_kind():
    import requests
    frames = []
    for mk, mt in (("KOSPI", "stockMkt"), ("KOSDAQ", "kosdaqMkt")):
        url = ("https://kind.krx.co.kr/corpgeneral/corpList.do"
               f"?method=download&searchType=13&marketType={mt}")
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        r.encoding = "euc-kr"
        t = pd.read_html(io.StringIO(r.text), header=0)[0]
        frames.append(pd.DataFrame({"code": t["종목코드"].astype(str).str.strip().str.zfill(6),
                                    "name": t["회사명"].astype(str), "market": mk}))
    return pd.concat(frames, ignore_index=True)


def load_universe(out_dir, include_preferred=False):
    uni = None
    for fn in (_listing_fdr, _listing_kind):
        try:
            uni = fn()
            if uni is not None and len(uni) > 500:
                print(f"[종목목록] {fn.__name__}: {len(uni)}개")
                break
            uni = None
        except Exception as e:  # noqa: BLE001
            print(f"[종목목록] {fn.__name__} 실패: {type(e).__name__}: {e}")
    cache = Path(out_dir) / "universe.csv"
    if uni is None:
        if cache.exists():
            uni = pd.read_csv(cache, dtype={"code": str})
            print(f"[종목목록] 저장된 목록 사용: {len(uni)}개 (최신이 아닐 수 있음)")
        else:
            raise SystemExit("종목 목록을 가져오지 못했습니다. (FinanceDataReader/KIND 접속 실패)")
    else:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        uni.to_csv(cache, index=False, encoding="utf-8-sig")
    uni = uni.drop_duplicates("code")
    uni = uni[uni["code"].str.fullmatch(r"[0-9A-Z]{6}")]
    uni = uni[~uni["name"].str.contains("스팩|제\\d+호", regex=True, na=False)]  # SPAC 제외
    if not include_preferred:
        uni = uni[uni["code"].str.endswith("0")]  # 우선주 제외(보통주만)
    return uni.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 가격 수집
# ----------------------------------------------------------------------------
def _fdr_one(code, start):
    import FinanceDataReader as fdr
    for attempt in range(3):
        try:
            df = fdr.DataReader(code, start)
            if df is not None and len(df) and "Close" in df.columns:
                vol = df["Volume"] if "Volume" in df.columns else pd.Series(0.0, index=df.index)
                out = pd.DataFrame({"Close": df["Close"], "Volume": vol})
                out.index = pd.to_datetime(out.index).tz_localize(None)
                return code, out
            return code, None
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
    return code, None


def fetch_fdr(codes, start, workers):
    res = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for code, df in ex.map(lambda c: _fdr_one(c, start), codes):
            done += 1
            if df is not None:
                res[code] = df
            if done % 200 == 0:
                print(f"  가격 수집 {done}/{len(codes)} (성공 {len(res)})", flush=True)
    return res


def fetch_yahoo(uni, start):
    import yfinance as yf
    res = {}
    tick = {r.code: r.code + (".KS" if r.market == "KOSPI" else ".KQ") for r in uni.itertuples()}
    inv = {v: k for k, v in tick.items()}
    syms = list(tick.values())
    for i in range(0, len(syms), 100):
        chunk = syms[i:i + 100]
        try:
            data = yf.download(chunk, start=start, auto_adjust=True, group_by="ticker",
                               threads=True, progress=False)
        except Exception as e:  # noqa: BLE001
            print(f"  야후 묶음 실패: {e}")
            continue
        for s in chunk:
            try:
                sub = data[s] if isinstance(data.columns, pd.MultiIndex) else data
                sub = sub[["Close", "Volume"]].dropna(subset=["Close"])
                if len(sub):
                    sub.index = pd.to_datetime(sub.index).tz_localize(None)
                    res[inv[s]] = sub
            except Exception:  # noqa: BLE001
                continue
        print(f"  야후 수집 {min(i + 100, len(syms))}/{len(syms)} (성공 {len(res)})", flush=True)
        time.sleep(1.0)
    return res


def fetch_prices(uni, start, source, workers):
    codes = uni["code"].tolist()
    if source in ("fdr", "auto"):
        probe = codes[: min(20, len(codes))]
        ok = sum(1 for c in probe if _fdr_one(c, start)[1] is not None)
        print(f"[가격] 네이버(FDR) 점검: {ok}/{len(probe)} 성공")
        if ok >= max(1, int(len(probe) * 0.5)) or source == "fdr":
            return fetch_fdr(codes, start, workers)
        print("[가격] FDR 실패 → 야후 파이낸스로 대체")
    return fetch_yahoo(uni, start)


def to_wide(res):
    close = pd.concat({c: d["Close"] for c, d in res.items()}, axis=1)
    volume = pd.concat({c: d["Volume"] for c, d in res.items()}, axis=1)
    return close, volume


# ----------------------------------------------------------------------------
# 전처리 · 특징 · 목표
# ----------------------------------------------------------------------------
def cut_artifacts(close):
    ret = close / close.shift(1) - 1
    bad = ret.abs() > ART_JUMP
    for col in bad.columns[bad.any().to_numpy()]:
        last = bad.index[bad[col].to_numpy()][-1]
        i = close.index.get_loc(last)
        close.iloc[:i, close.columns.get_loc(col)] = np.nan
    return close


def clean_panel(close, volume):
    close = close.sort_index().astype("float64")
    volume = volume.reindex(index=close.index, columns=close.columns).astype("float64")
    cover = close.notna().mean(axis=1)
    keep = (cover >= 0.5 * cover.median()).to_numpy()   # 휴장·부분 데이터 날짜 제거
    close, volume = close[keep].copy(), volume[keep].copy()
    close = cut_artifacts(close)
    close = close.ffill(limit=5)
    volume = volume.fillna(0.0)
    alive = close.notna().any(axis=0)
    return close.loc[:, alive], volume.loc[:, alive]


def build_features(close, volume, min_tv, min_price):
    p = lambda n: close / close.shift(n) - 1  # noqa: E731
    ret = p(1)
    f = {f"r{n}": p(n) for n in (1, 5, 20, 60, 120, 250)}
    f["mom12_1"] = close.shift(21) / close.shift(252) - 1
    f["vol20"] = ret.rolling(20, min_periods=15).std()
    f["vol60"] = ret.rolling(60, min_periods=40).std()
    f["hi52"] = close / close.rolling(252, min_periods=120).max() - 1
    f["ma20"] = close / close.rolling(20, min_periods=15).mean() - 1
    f["ma60"] = close / close.rolling(60, min_periods=40).mean() - 1
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    value = close * volume
    tv20 = value.rolling(20, min_periods=15).mean()
    f["logtv20"] = np.log1p(tv20)
    f["tv_ratio"] = value.rolling(5, min_periods=3).mean() / value.rolling(60, min_periods=40).mean().replace(0, np.nan)
    traded = (volume > 0).rolling(20, min_periods=15).mean()
    eligible = (tv20 >= min_tv) & (close >= min_price) & (traded >= 0.95)
    # 유동성 있는 종목끼리의 순위(0~1)로 바꿔 시장 국면에 덜 흔들리게 함
    ranks = {k: v.where(eligible).rank(axis=1, pct=True).astype("float32") for k, v in f.items()}
    return ranks, eligible, tv20


def build_targets(close, eligible):
    ys, fs = {}, {}
    for hz, h in HORIZONS.items():
        fwd = (close.shift(-h) / close - 1).where(eligible)
        ex = fwd.sub(fwd.median(axis=1), axis=0)
        lo, hi = ex.quantile(0.02, axis=1), ex.quantile(0.98, axis=1)
        ys[hz] = ex.clip(lower=lo, upper=hi, axis=0).astype("float32")   # 학습용(극단값 제한한 초과수익)
        fs[hz] = fwd.astype("float32")                                     # 평가용(실제 수익률)
    return ys, fs


def to_long(frames, pos, codes):
    T, N = len(pos), len(codes)
    out = {"date_pos": np.repeat(pos, N), "code": np.tile(np.asarray(codes), T)}
    for k, fr in frames.items():
        out[k] = fr.iloc[pos].to_numpy(dtype="float32").ravel()
    return pd.DataFrame(out)


def build_panel(close, ranks, eligible, ys, fs):
    n = len(close)
    pos = np.arange(n - 1, 119, -STRIDE)[::-1]     # 마지막 날짜를 포함해 5거래일 간격
    codes = close.columns.to_numpy()
    frames = dict(ranks)
    for hz in HORIZONS:
        frames[f"y_{hz}"] = ys[hz]
        frames[f"f_{hz}"] = fs[hz]
    panel = to_long(frames, pos, codes)
    elig = eligible.iloc[pos].to_numpy().ravel()
    panel = panel[elig].reset_index(drop=True)
    return panel


# ----------------------------------------------------------------------------
# 모델 · 검증
# ----------------------------------------------------------------------------
def _fit(df, feats, target):
    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(MAX_TRAIN_ROWS, random_state=0)
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150,
                                      min_samples_leaf=200, l2_regularization=5.0,
                                      early_stopping=False, random_state=0)
    return m.fit(df[feats], df[target])


def validate_horizon(panel, hz, h, feats):
    ycol, fcol = f"y_{hz}", f"f_{hz}"
    lab = panel[panel[ycol].notna()]
    sd = np.sort(lab["date_pos"].unique())
    if len(sd) < MIN_TRAIN_DATES + 8:
        return {"status": "insufficient", "reason": "라벨이 있는 표본 날짜가 부족합니다"}
    start = max(int(len(sd) * 0.4), MIN_TRAIN_DATES)
    test_dates = sd[start:]
    n_folds = max(1, min(N_FOLDS, len(test_dates) // 4))
    rows = []
    for blk in np.array_split(test_dates, n_folds):
        if len(blk) == 0:
            continue
        d0 = blk[0]
        tr = lab[lab["date_pos"] + h <= d0]        # 라벨이 검증 시작 전에 이미 확정된 행만 학습(정보 누수 차단)
        if tr["date_pos"].nunique() < MIN_TRAIN_DATES:
            continue
        te = lab[lab["date_pos"].isin(blk)]
        model = _fit(tr, feats, ycol)
        rows.append(pd.DataFrame({"date_pos": te["date_pos"].to_numpy(),
                                  "pred": model.predict(te[feats]),
                                  "f": te[fcol].to_numpy()}))
    if not rows:
        return {"status": "insufficient", "reason": "학습할 과거 구간이 부족합니다"}
    oof = pd.concat(rows, ignore_index=True)
    per = []
    for _, g in oof.groupby("date_pos"):
        if len(g) < MIN_CROSS:
            continue
        ic = g["pred"].rank().corr(g["f"].rank())
        per.append((ic, g.nlargest(TOPN, "pred")["f"].mean(), g["f"].mean()))
    if len(per) < 3:
        return {"status": "insufficient", "reason": "순위를 평가할 날짜가 부족합니다"}
    a = np.array(per, dtype=float)
    ic_mean = float(np.nanmean(a[:, 0]))
    ic_std = float(np.nanstd(a[:, 0], ddof=1))
    eff_n = max(1.0, len(a) * min(1.0, STRIDE / h))   # 기간이 겹치는 만큼 실효 표본 축소
    ic_t = ic_mean / (ic_std / np.sqrt(eff_n)) if ic_std > 0 else 0.0
    excess = float(np.mean(a[:, 1] - a[:, 2]))
    return {"status": "ok", "n_dates": int(len(a)), "eff_n": round(eff_n, 1),
            "ic_mean": round(ic_mean, 4), "ic_t": round(float(ic_t), 2),
            "top20_ret": round(float(np.mean(a[:, 1])), 4),
            "universe_ret": round(float(np.mean(a[:, 2])), 4),
            "top20_excess": round(excess, 4),
            "win_rate": round(float(np.mean(a[:, 1] > a[:, 2])), 3),
            "passed": bool(ic_mean >= GATE_IC and ic_t >= GATE_T and excess > 0)}


def make_picks(panel, hz, feats, last_pos):
    ycol = f"y_{hz}"
    lab = panel[panel[ycol].notna()]
    if lab["date_pos"].nunique() < MIN_TRAIN_DATES:
        return None
    model = _fit(lab, feats, ycol)
    cur = panel[panel["date_pos"] == last_pos]
    if len(cur) < TOPN:
        return None
    out = cur[["code"]].copy()
    out["pred"] = model.predict(cur[feats])
    return out.nlargest(TOPN, "pred").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 기록
# ----------------------------------------------------------------------------
def update_track_record(out_dir, close, eligible):
    log_p = Path(out_dir) / "picks_log.csv"
    if not log_p.exists():
        return None
    log = pd.read_csv(log_p, dtype={"code": str})
    idx = close.index
    rows = []
    for (as_of, hz), g in log.groupby(["as_of", "horizon"]):
        h = HORIZONS.get(hz)
        ts = pd.Timestamp(as_of)
        if h is None or ts not in idx:
            continue
        i = idx.get_loc(ts)
        if i + h > len(idx) - 1:
            continue
        fwd = close.iloc[i + h] / close.iloc[i] - 1
        picks = fwd.reindex(g["code"]).dropna()
        uni = fwd[eligible.iloc[i]].dropna()
        if len(picks) < 5 or len(uni) < MIN_CROSS:
            continue
        rows.append({"as_of": as_of, "horizon": hz, "n_picks": int(len(picks)),
                     "top20_ret": float(picks.mean()), "universe_ret": float(uni.mean())})
    if not rows:
        return None
    tr = pd.DataFrame(rows)
    tr["excess"] = tr["top20_ret"] - tr["universe_ret"]
    tr.to_csv(Path(out_dir) / "track_record.csv", index=False, encoding="utf-8-sig")
    return tr


def run_pipeline(close, volume, uni, out_dir, min_tv=5e8, min_price=1000, force_validate=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    close, volume = clean_panel(close, volume)
    if close.shape[0] < 400:
        raise SystemExit(f"가격 이력이 너무 짧습니다({close.shape[0]}일). 최소 400거래일이 필요합니다.")
    ranks, eligible, tv20 = build_features(close, volume, min_tv, min_price)
    n_elig_now = int(eligible.iloc[-1].sum())
    if n_elig_now < TOPN * 2:
        raise SystemExit(f"조건을 통과한 종목이 {n_elig_now}개뿐입니다. 데이터 수집을 확인하세요.")
    ys, fs = build_targets(close, eligible)
    panel = build_panel(close, ranks, eligible, ys, fs)
    feats = list(ranks)
    last_pos = len(close) - 1
    as_of = close.index[-1].strftime("%Y-%m-%d")
    print(f"[패널] 기준일 {as_of} · 종목 {close.shape[1]} · 조건통과 {n_elig_now} · 학습행 {len(panel):,}")

    # 검증은 주 1회만 다시 계산
    val_p = out_dir / "validation.json"
    prev_val = json.loads(val_p.read_text(encoding="utf-8")) if val_p.exists() else None
    reuse = False
    if prev_val and not force_validate:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(prev_val["validated_at"])).days
        reuse = age < VALIDATE_EVERY_DAYS and prev_val.get("version") == VERSION
    if reuse:
        validation = prev_val["horizons"]
        validated_at = prev_val["validated_at"]
        print("[검증] 최근 결과 재사용")
    else:
        validation = {}
        for hz, h in HORIZONS.items():
            t0 = time.time()
            validation[hz] = validate_horizon(panel, hz, h, feats)
            print(f"[검증] {hz}: {validation[hz].get('status')} "
                  f"IC={validation[hz].get('ic_mean')} ({time.time() - t0:.0f}s)", flush=True)
        validated_at = datetime.now(timezone.utc).isoformat()

    last = pd.DataFrame({
        "code": close.columns,
        "close": close.iloc[-1].to_numpy(),
        "tv20_eok": (tv20.iloc[-1] / 1e8).to_numpy(),
        "r20_pct": ((close.iloc[-1] / close.iloc[-21] - 1) * 100).to_numpy(),
        "r250_pct": ((close.iloc[-1] / close.iloc[-251] - 1) * 100).to_numpy() if len(close) > 251 else np.nan,
    })
    info = uni.merge(last, on="code", how="inner")
    picks_rows = []
    for hz in HORIZONS:
        pk = make_picks(panel, hz, feats, last_pos)
        if pk is None:
            continue
        pk = pk.merge(info, on="code", how="left")
        pk.insert(0, "rank", np.arange(1, len(pk) + 1))
        pk.insert(0, "horizon", hz)
        pk.insert(0, "as_of", as_of)
        pk["pred_excess_pct"] = pk["pred"] * 100
        picks_rows.append(pk)
    if not picks_rows:
        raise SystemExit("모델 학습에 쓸 데이터가 부족해 상위 종목을 만들지 못했습니다.")
    picks = pd.concat(picks_rows, ignore_index=True)
    cols = ["as_of", "horizon", "rank", "code", "name", "market", "close", "pred_excess_pct",
            "tv20_eok", "r20_pct", "r250_pct"] + (["marcap_eok"] if "marcap_eok" in picks.columns else [])
    picks[cols].to_csv(out_dir / "latest_top20.csv", index=False, encoding="utf-8-sig")

    # 뽑은 종목 기록(중복 방지) → 기간이 지나면 실제 성과 계산
    log_p = out_dir / "picks_log.csv"
    new = picks[["as_of", "horizon", "code", "close"]]
    log = pd.concat([pd.read_csv(log_p, dtype={"code": str}), new]) if log_p.exists() else new
    log.drop_duplicates(["as_of", "horizon", "code"]).to_csv(log_p, index=False, encoding="utf-8-sig")
    tr = update_track_record(out_dir, close, eligible)
    track = {}
    if tr is not None:
        for hz, g in tr.groupby("horizon"):
            track[hz] = {"n_dates": int(len(g)), "top20_ret": round(float(g["top20_ret"].mean()), 4),
                         "universe_ret": round(float(g["universe_ret"].mean()), 4),
                         "excess": round(float(g["excess"].mean()), 4),
                         "win_rate": round(float((g["excess"] > 0).mean()), 3)}

    val_p.write_text(json.dumps({"version": VERSION, "validated_at": validated_at, "horizons": validation},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"version": VERSION, "as_of": as_of, "generated_at": datetime.now(timezone.utc).isoformat(),
            "universe_total": int(close.shape[1]), "eligible_now": n_elig_now,
            "params": {"min_trade_value_won": min_tv, "min_price": float(min_price), "topn": TOPN,
                       "stride": STRIDE, "horizons": HORIZONS},
            "track_record": track}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[완료] {out_dir} 저장")
    return picks, validation


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/krx")
    ap.add_argument("--limit", type=int, default=0, help="테스트용 종목 수 제한(0=전 종목)")
    ap.add_argument("--source", choices=["auto", "fdr", "yahoo"], default="auto")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--min-tv-eok", type=float, default=5.0, help="20일 평균 거래대금 하한(억원)")
    ap.add_argument("--min-price", type=float, default=1000)
    ap.add_argument("--include-preferred", action="store_true")
    ap.add_argument("--force-validate", action="store_true")
    ap.add_argument("--force", action="store_true", help="이미 최신이어도 다시 계산")
    a = ap.parse_args()

    out_dir = Path(a.out + ("_test" if a.limit else ""))   # 테스트 실행은 실제 결과를 건드리지 않음
    out_dir.mkdir(parents=True, exist_ok=True)
    uni = load_universe(out_dir, a.include_preferred)
    if a.limit:
        uni = uni.sample(min(a.limit, len(uni)), random_state=0).reset_index(drop=True)
    start = (pd.Timestamp.today() - pd.DateOffset(years=a.years)).strftime("%Y-%m-%d")

    meta_p = out_dir / "meta.json"
    if not a.force and meta_p.exists() and a.source != "yahoo":
        try:   # 삼성전자 마지막 거래일이 이미 반영돼 있으면 쉬기(휴장일·중복 실행 방지)
            _, probe = _fdr_one("005930", (pd.Timestamp.today() - pd.Timedelta(days=15)).strftime("%Y-%m-%d"))
            prev = json.loads(meta_p.read_text(encoding="utf-8")).get("as_of")
            if probe is not None and probe.index[-1].strftime("%Y-%m-%d") == prev:
                print(f"이미 {prev} 기준으로 최신입니다. 종료합니다.")
                return
        except Exception:  # noqa: BLE001
            pass

    res = fetch_prices(uni, start, a.source, a.workers)
    print(f"[가격] 수집 완료: {len(res)}/{len(uni)} 종목")
    if len(res) < max(30, 0.5 * len(uni)):
        raise SystemExit("가격을 충분히 수집하지 못했습니다(50% 미만). 접속 제한을 확인하세요.")
    close, volume = to_wide(res)
    uni = uni[uni["code"].isin(close.columns)]
    run_pipeline(close, volume, uni, out_dir, min_tv=a.min_tv_eok * 1e8, min_price=a.min_price,
                 force_validate=a.force_validate)


if __name__ == "__main__":
    sys.exit(main())
