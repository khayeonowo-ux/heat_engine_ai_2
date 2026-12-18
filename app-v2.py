"""웹 화면: streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

from advisor import explain, over_limit, recommend, roadmap
from model import train
from physics import (FLUIDS, HEAT_RATE_RANGE, NONE_OPTION, PARTS, PRESSURES,
                     RPM_RANGE, SHAFT_POWER_RANGE, TC_RANGE, TH_RANGE,
                     carnot_efficiency, options_with_none)

# 처음 화면에 선택돼 있는 재료
DEFAULT = {
    "regenerator": "No. 120 와이어 메시", "heater": "SUS304",
    "cooler": "알루미늄 합금", "seal": "카본 그라파이트",
    "displacer": "중공 스테인리스", "bearing": "강철 볼베어링",
}

st.set_page_config(page_title="스털링 엔진 효율 AI", page_icon="🔥")


@st.cache_resource(show_spinner="AI를 학습하고 있어요 (처음 한 번만)")
def load():
    return train()


predict, scores = load()

st.title("스털링 엔진 효율 AI")
st.caption("조건을 입력하면 AI가 열효율을 예측하고, 그 이유와 높이는 방법을 알려줘요.")

mode = st.radio("온도 입력 방식", ["고온·저온 온도", "온도 차이 + 저온 온도"],
                horizontal=True)

with st.form("engine_form"):
    st.subheader("1. 온도")
    left, right = st.columns(2)
    if mode == "고온·저온 온도":
        TH = left.slider("고온 열원 (K)", TH_RANGE[0], TH_RANGE[1], 900, 10)
        TC = right.slider("저온 열원 (K)", *TC_RANGE, 320, 5)
    else:
        gap = left.slider("온도 차이 (K)", 30, 700, 580, 10)
        TC = right.slider("저온 열원 (K)", *TC_RANGE, 320, 5)
        TH = TC + gap
        st.caption("온도 차이만으로는 효율이 정해지지 않아 저온 온도도 필요해요.")

    st.subheader("2. 기체와 운전 조건")
    fluid_opts = options_with_none(FLUIDS)
    fluid = st.selectbox("작동 유체", fluid_opts,
                         index=fluid_opts.index("공기"))

    left, right = st.columns(2)
    pressure_opts = options_with_none(PRESSURES)
    pressure_sel = left.select_slider("평균 봉입 압력 (MPa)", pressure_opts, value=2)
    pressure = np.nan if pressure_sel == NONE_OPTION else pressure_sel

    rpm_use = right.checkbox("회전수 입력", value=True)
    rpm_val = right.slider("운전 회전수 (RPM)", *RPM_RANGE, 1500, 100)
    rpm = float(rpm_val) if rpm_use else np.nan

    st.subheader("3. 열전달률 및 공급 축출력")
    left, right = st.columns(2)
    q_mode = left.selectbox("열전달률 (W)", [NONE_OPTION, "직접 입력"])
    q_val = left.number_input("열전달률 값 (W)",
                              min_value=float(HEAT_RATE_RANGE[0]),
                              max_value=float(HEAT_RATE_RANGE[1]),
                              value=12000.0, step=500.0)
    heat_transfer_rate = np.nan if q_mode == NONE_OPTION else float(q_val)

    p_mode = right.selectbox("공급 축출력 (W)", [NONE_OPTION, "직접 입력"])
    p_val = right.number_input("공급 축출력 값 (W)",
                               min_value=float(SHAFT_POWER_RANGE[0]),
                               max_value=float(SHAFT_POWER_RANGE[1]),
                               value=3500.0, step=250.0)
    shaft_power = np.nan if p_mode == NONE_OPTION else float(p_val)

    st.subheader("4. 부품 재료")
    columns = st.columns(2)
    parts = {}
    for i, (key, (label, table)) in enumerate(PARTS.items()):
        names = options_with_none(table)
        default_name = DEFAULT.get(key, NONE_OPTION)
        parts[key] = columns[i % 2].selectbox(
            label, names, index=names.index(default_name))

    if st.form_submit_button("열효율 예측하기", type="primary"):
        st.session_state["engine"] = {
            "TH": float(TH), "TC": float(TC),
            "pressure": pressure, "rpm": rpm,
            "heat_transfer_rate": heat_transfer_rate,
            "shaft_power": shaft_power,
            "fluid": fluid, **parts,
        }

if "engine" not in st.session_state:
    st.info("값을 고른 뒤 '열효율 예측하기'를 눌러 주세요.")
    st.stop()

x = st.session_state["engine"]
eta = float(predict(pd.DataFrame([x]))[0])
carnot = carnot_efficiency(x["TH"], x["TC"])
plan = roadmap(predict, x)

st.divider()
for message in over_limit(x):
    st.error(message)

one, two, three = st.columns(3)
one.metric("AI 예측 열효율", f"{eta:.1%}")
two.metric("카르노 상한", f"{carnot:.1%}")
if plan:
    three.metric("개선하면", f"{plan[-1]['eta']:.1%}",
                 f"+{(plan[-1]['eta'] - eta) * 100:.1f}%p")
else:
    three.metric("개선하면", f"{eta:.1%}")

why_tab, how_tab, info_tab = st.tabs(["왜 이렇게 나왔나", "효율 올리기", "모델 정보"])

with why_tab:
    rows = explain(x, eta)
    st.markdown(
        f"온도가 허용하는 최대 **{carnot:.1%}** 중에서 "
        f"**{(carnot - eta) * 100:.1f}%p**를 잃고 **{eta:.1%}**가 남았어요. "
        f"가장 큰 원인은 **{rows[0][0]}**, 그다음은 **{rows[1][0]}**예요.")
    st.caption("카르노 상한은 1 − 저온/고온으로 정해져요. "
               "온도 차이가 같아도 저온이 낮을수록 높아요.")
    if x["TH"] - x["TC"] < 200:
        st.caption("온도 차이가 작아 만드는 일이 적고, 마찰과 열 누설의 비중이 커요.")
    denom = rows[0][1] if rows[0][1] > 0 else 1.0
    for name, value, reason in rows:
        st.progress(min(value / denom, 1.0),
                    text=f"**{name}** · −{value * 100:.1f}%p")
        st.caption(reason)

with how_tab:
    if not plan:
        st.success("0.3%p 넘게 올릴 방법을 찾지 못했어요. 이미 좋은 조건이에요.")
    else:
        st.write("위에서부터 차례로 적용하면 효과가 큰 순서예요.")
        for i, step in enumerate(plan, 1):
            with st.container(border=True):
                st.markdown(f"**{i}단계 · {step['label']}**")
                st.markdown(f"효율 {step['before']:.1%} → **{step['eta']:.1%}**")
                st.caption(step["how"])
                if step["caution"]:
                    st.caption("⚠️ " + step["caution"])
        with st.expander("한 가지만 바꾼다면?"):
            st.dataframe(pd.DataFrame(
                [{"바꿀 것": r["label"], "예상 효율": f"{r['eta']:.1%}",
                  "상승": f"+{r['gain'] * 100:.1f}%p"}
                 for r in recommend(predict, x)]), hide_index=True)

with info_tab:
    st.markdown(
        "- **온도의 영향**은 카르노 식으로 계산해요.\n"
        "- **나머지 영향**은 AI(그래디언트 부스팅)가 가상 데이터 2만 개로 학습했어요.\n"
        "- **이유와 방안**은 손실 모델로 원인을 나눠 보여줘요.")
    st.write("처음 보는 가상 데이터로 평가한 오차")
    st.dataframe(pd.DataFrame(scores))
    st.markdown(
        "**손실 크기의 기준:** [NASA GPU-3 스털링 엔진 시험]"
        "(https://www.osti.gov/biblio/6321358)의 6.9 MPa, 1500 rpm 결과"
        "(헬륨 21.3%, 수소 26.4%)에 맞췄어요. 저온 288 K와 재료 구성은 가정이에요.")
    st.warning("재료 값과 손실 식은 가정이에요. 위 오차는 가상 데이터를 얼마나 "
               "잘 배웠는지이며, 실제 엔진을 검증한 결과가 아니에요. "
               "열전달률·공급 축출력의 가중치도 시뮬레이션용 가정값이에요.")
