# -*- coding: utf-8 -*-
"""'KRX 상위20' 탭: krx_update.py가 매일 저장하는 결과(data/krx/)를 보여줍니다."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data" / "krx"
HZ_LABEL = {"1d": "1일 후", "1w": "1주 후", "1m": "1개월 후",
            "3m": "3개월 후", "6m": "6개월 후", "1y": "1년 후"}


def _mtime(name):
    p = DATA / name
    return p.stat().st_mtime if p.exists() else 0


@st.cache_data(ttl=600, show_spinner=False)
def _load(_key):
    out = {"top": None, "meta": None, "val": None, "track": None}
    p = DATA / "latest_top20.csv"
    if p.exists():
        out["top"] = pd.read_csv(p, dtype={"code": str}, encoding="utf-8-sig")
    for k, f in (("meta", "meta.json"), ("val", "validation.json")):
        q = DATA / f
        if q.exists():
            out[k] = json.loads(q.read_text(encoding="utf-8"))
    return out


def _pct(x, d=1):
    return "N/A" if x is None else f"{x * 100:+.{d}f}%"


def render_krx_tab():
    st.subheader("코스피·코스닥 상위 20 (예상 초과수익 순)")
    d = _load((_mtime("latest_top20.csv"), _mtime("meta.json"), _mtime("validation.json")))
    top, meta, val = d["top"], d["meta"], d["val"]
    if top is None or meta is None:
        st.info("아직 첫 자동 실행 결과가 없습니다. GitHub 저장소의 Actions 탭에서 "
                "'KRX daily top20'을 한 번 실행해 주세요. (README의 'KRX 상위20 설정' 참고)")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("기준일(종가)", meta["as_of"])
    c2.metric("분석 대상", f"{meta['eligible_now']:,}종목", f"전체 {meta['universe_total']:,} 중", delta_color="off")
    c3.metric("갱신", meta["generated_at"][:16].replace("T", " ") + " UTC")
    mv = meta["params"]["min_trade_value_won"] / 1e8
    mp = meta["params"].get("min_price", 1000)
    st.caption(f"조건: 20일 평균 거래대금 {mv:,.0f}억 원 이상 · 주가 {mp:,.0f}원 이상 · 보통주 · 스팩 제외. "
               "예상 값은 '유동성 있는 종목 평균 대비 초과수익'이며 절대 수익률 예측이 아닙니다.")

    hz = st.radio("예측 기간", list(HZ_LABEL), format_func=lambda k: HZ_LABEL[k], horizontal=True)
    v = (val or {}).get("horizons", {}).get(hz, {})
    if v.get("status") == "ok":
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("순위 예측력(IC)", f"{v['ic_mean']:.3f}", "0이면 무작위", delta_color="off")
        v2.metric("통계 신뢰(t)", f"{v['ic_t']:.1f}", "1.5 이상이 최소 기준", delta_color="off")
        v3.metric("과거 상위20 초과수익", _pct(v["top20_excess"]), f"평균 {_pct(v['top20_ret'])}", delta_color="off")
        v4.metric("평균 이긴 날 비율", f"{v['win_rate'] * 100:.0f}%")
        if v["passed"]:
            st.success("검증 통과(잠정): 과거 시간순 검증에서 순위 예측력이 있었습니다. "
                       "다만 생존편향으로 실제보다 좋게 나온 값이고, 미래를 보장하지 않습니다.")
        else:
            st.warning("검증 미달: 이 기간의 순위는 무작위와 구분되지 않았습니다. 아래 목록은 참고용으로만 보세요.")
    else:
        st.warning("이 기간은 검증할 데이터가 부족해 신뢰도를 판단할 수 없습니다. 아래 목록은 참고용으로만 보세요.")
    if hz in ("1d", "1w"):
        st.caption("1일·1주 순위는 상한가·하한가(±30%) 등 우연의 영향이 커서 예측하기 가장 어렵습니다.")

    t = top[top["horizon"] == hz].sort_values("rank")
    show = pd.DataFrame({
        "순위": t["rank"], "종목": t["name"], "코드": t["code"], "시장": t["market"],
        "종가(원)": t["close"].round(0).astype("Int64"),
        "예상 초과수익(%)": t["pred_excess_pct"].round(2),
        "20일 평균거래대금(억)": t["tv20_eok"].round(0).astype("Int64"),
        "최근 1개월(%)": t["r20_pct"].round(1),
        "최근 1년(%)": t["r250_pct"].round(1),
    })
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("이 목록 CSV 내려받기", show.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"krx_top20_{hz}_{meta['as_of']}.csv", mime="text/csv",
                       key=f"dl_krx_{hz}")

    with st.expander("실제로 뽑았던 종목의 사후 성적 (매일 누적)"):
        tr = meta.get("track_record") or {}
        if not tr:
            st.info("아직 사후 성적이 없습니다. 뽑은 날로부터 해당 기간(1일, 1주, …)이 지나면 실제 수익률로 채워집니다. "
                    "이 표가 이 프로그램이 정말 쓸만한지 보여주는 가장 정직한 기록입니다.")
        else:
            rows = [{"기간": HZ_LABEL[k], "평가한 날 수": x["n_dates"],
                     "상위20 평균": _pct(x["top20_ret"]), "전체 평균": _pct(x["universe_ret"]),
                     "초과수익": _pct(x["excess"]), "이긴 날 비율": f"{x['win_rate'] * 100:.0f}%"}
                    for k, x in tr.items() if k in HZ_LABEL]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("평가한 날 수가 수십 개 미만이면 우연과 구분하기 어렵습니다.")

    with st.expander("이 순위를 읽는 법과 한계"):
        st.markdown(
            "- **예상 초과수익**: 같은 날 유동성 있는 종목들의 평균보다 얼마나 더 오를 것으로 모델이 보는지입니다. "
            "시장 전체가 빠지는 날에는 상위 종목도 같이 빠질 수 있습니다.\n"
            "- **IC**: 모델 순위와 실제 수익률 순위의 상관입니다. 0.02~0.05만 되어도 약한 신호이고, 0 근처면 무작위입니다.\n"
            "- **생존편향**: 과거 검증은 현재 상장된 종목만 대상이라, 중간에 상장폐지된 종목이 빠져 실제보다 좋게 나옵니다. "
            "그래서 '사후 성적' 표가 더 믿을 만합니다.\n"
            "- **빠진 정보**: 재무제표, 수급(외국인·기관), 공시, 뉴스는 모델에 없습니다. 가격과 거래량만 씁니다.\n"
            "- 연구용 도구이며 투자 권유가 아닙니다. 거래비용·세금·체결 가능성은 반영하지 않았습니다.")
