"""스털링 엔진 물리 모델 (시뮬레이션용)

1) 재생기가 불완전한 이상 스털링 사이클 (열역학 식)
     효율 = (TH-TC) / (TH + (1-열회수율) x (Cv/R) x (TH-TC) / ln(압축비))
   열회수율이 100%면 카르노 효율 1 - TC/TH 와 같다.
2) 열전달, 마찰, 누설, 열 새는 손실, 유동 저항을 더해 실제 효율을 흉내 낸다.
   각 손실의 모양과 재료 값은 가정값이고,
   전체 크기(LOSS_SCALE, FLOW_SCALE)만 NASA GPU-3 엔진의 측정 효율에 맞췄다.
     https://www.osti.gov/biblio/6321358
     6.9 MPa, 1500 rpm, 가열기 677 ℃: 헬륨 21.3%, 수소 26.4%
"""
import numpy as np
import pandas as pd

NONE_OPTION = "선택안함"

COMPRESSION_RATIO = 1.5   # 입력 변수가 아니므로 고정 (가정)
LOSS_SCALE = 0.520         # 열전달, 마찰, 누설, 열 누설의 크기
FLOW_SCALE = 0.564        # 유동 저항의 크기

# cv: 정적 몰비열 / 기체상수 (열역학 값)
# heat(열전달), flow(유동 저항), leak(누설): 헬륨을 1로 둔 가정값
FLUIDS = {
    "헬륨 (He)": {"cv": 1.5, "heat": 1.00, "flow": 1.0, "leak": 1.0},
    "수소 (H₂)": {"cv": 2.5, "heat": 1.50, "flow": 0.5, "leak": 1.3},
    "질소 (N₂)": {"cv": 2.5, "heat": 0.60, "flow": 4.0, "leak": 0.4},
    "공기": {"cv": 2.5, "heat": 0.60, "flow": 4.1, "leak": 0.4},
}

# 재생기 값: 기준 조건에서의 열회수율 (클수록 좋음)
# 나머지 부품 값: 손실 배수 (1.0 기준, 작을수록 좋음)
PARTS = {
    "regenerator": ("재생기", {
        "스테인리스 메시 (SUS316)": 0.965,
        "스테인리스 메시 (SUS304)": 0.955,
        "No. 120 와이어 메시": 0.945,
        "다공성 세라믹": 0.930,
        "구리 폼": 0.900,
        "재생기 없음": 0.100,
    }),
    "heater": ("가열기", {
        "인코넬 625": 1.00,
        "SUS310S": 1.05,
        "SUS304": 1.12,
        "구리 합금": 0.85,
        "알루미늄 합금": 0.90,
    }),
    "cooler": ("냉각기", {
        "구리 합금": 1.00,
        "알루미늄 합금": 1.07,
        "스테인리스강": 1.45,
    }),
    "seal": ("피스톤 씰", {
        "PTFE+카본 복합재": 1.00,
        "카본 그라파이트": 1.12,
        "주철 피스톤 링": 1.55,
    }),
    "displacer": ("디스플레이서", {
        "지르코니아 세라믹": 0.90,
        "중공 스테인리스": 1.00,
        "티타늄 합금": 1.10,
        "알루미늄 합금": 2.00,
    }),
    "bearing": ("베어링", {
        "세라믹 베어링": 0.90,
        "강철 볼베어링": 1.00,
        "미끄럼 베어링": 1.80,
    }),
}

# 뜨거운 쪽 부품의 사용 온도 한계 [K] (대략적인 가정값)
TEMP_LIMIT = {
    "heater": {"인코넬 625": 1150, "SUS310S": 1100, "SUS304": 950,
               "구리 합금": 600, "알루미늄 합금": 500},
    "regenerator": {"스테인리스 메시 (SUS316)": 1100,
                    "스테인리스 메시 (SUS304)": 1000,
                    "No. 120 와이어 메시": 1050,
                    "다공성 세라믹": 1300, "구리 폼": 700},
    "displacer": {"지르코니아 세라믹": 1300, "중공 스테인리스": 1100,
                  "티타늄 합금": 850, "알루미늄 합금": 500},
}

# 입력 범위
TH_RANGE = (400, 1100)
TC_RANGE = (270, 370)
RPM_RANGE = (100, 4000)
PRESSURES = [0.1, 0.2, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20]  # MPa
HEAT_RATE_RANGE = (100, 50000)     # W (열전달률)
SHAFT_POWER_RANGE = (50, 25000)    # W (공급 축출력)

# 손실 크기를 맞춘 기준 (GPU-3 시험 조건, 저온 288 K와 재료 구성은 가정)
REFERENCE = {
    "TH": 950, "TC": 288, "pressure": 6.9, "rpm": 1500, "fluid": "헬륨 (He)",
    "regenerator": "스테인리스 메시 (SUS304)", "heater": "SUS310S",
    "cooler": "스테인리스강", "seal": "PTFE+카본 복합재",
    "displacer": "중공 스테인리스", "bearing": "강철 볼베어링",
    "heat_transfer_rate": 12000.0,
    "shaft_power": 3500.0,
}


def is_missing(value):
    if value is None or value == NONE_OPTION:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False


def options_with_none(items):
    return [NONE_OPTION, *items]


def carnot_efficiency(TH, TC):
    TH_arr = np.asarray(TH, dtype=float)
    TC_arr = np.asarray(TC, dtype=float)
    return 1 - TC_arr / TH_arr


def _num_series(d, col, default):
    if col not in d.columns:
        return np.full(len(d), float(default), dtype=float)
    s = pd.to_numeric(d[col], errors="coerce")
    return s.fillna(float(default)).to_numpy(dtype=float)


def _cat_values(d, column, table, default_val):
    if column not in d.columns:
        return np.full(len(d), float(default_val), dtype=float)
    mapped = d[column].map(table)
    return pd.to_numeric(mapped, errors="coerce").fillna(float(default_val)).to_numpy(dtype=float)


def loss_terms(d):
    """열회수율과 손실 항 계산. 손실 항 F는 '쓸모 있는 일 1에 대한 손실의 양'"""
    TH = _num_series(d, "TH", REFERENCE["TH"])
    TC = _num_series(d, "TC", REFERENCE["TC"])
    pressure = _num_series(d, "pressure", REFERENCE["pressure"])
    rpm = _num_series(d, "rpm", REFERENCE["rpm"])
    q_rate = _num_series(d, "heat_transfer_rate", REFERENCE["heat_transfer_rate"])
    p_shaft = _num_series(d, "shaft_power", REFERENCE["shaft_power"])

    x = pressure / REFERENCE["pressure"]
    n = rpm / REFERENCE["rpm"]

    fluid = {
        key: _cat_values(d, "fluid", {k: v[key] for k, v in FLUIDS.items()},
                         FLUIDS[REFERENCE["fluid"]][key])
        for key in ("heat", "flow", "leak")
    }
    part = {
        key: _cat_values(d, key, table, table[REFERENCE[key]])
        for key, (_, table) in PARTS.items()
    }

    # 열을 주고받기 빠듯한 정도 (빠르게 돌고, 압력이 높고, 열전달이 느릴수록 큼)
    busy = np.sqrt(n) * x ** 0.2 / fluid["heat"]
    eps = np.where(part["regenerator"] < 0.5, part["regenerator"],
                   1 - (1 - part["regenerator"]) * (0.5 + 0.5 * busy))
    eps = np.clip(eps, 0.0, 0.995)

    # 한 번 돌 때 만드는 일의 크기 (압력이 높고 온도 차이가 클수록 큼)
    ref = (REFERENCE["TH"] - REFERENCE["TC"]) / (REFERENCE["TH"] + REFERENCE["TC"])
    work = x * ((TH - TC) / (TH + TC)) / ref
    friction = 0.6 + 0.4 / work ** 0.8

    # 열전달률·공급 축출력 반영 계수 (선택안함/기본값일 때 1.0 근처)
    q_ratio = np.clip(q_rate / REFERENCE["heat_transfer_rate"], 0.1, 10.0)
    heat_factor = np.clip(q_ratio ** -0.25, 0.6, 1.5)

    power_ratio = np.clip(p_shaft / REFERENCE["shaft_power"], 0.1, 10.0)
    shaft_factor = np.clip(power_ratio ** -0.15, 0.75, 1.35)

    F = {
        "가열기·냉각기 열전달": LOSS_SCALE * 0.45 * heat_factor
        * (part["heater"] + part["cooler"]) / 2 * (0.15 + 0.85 * busy),
        "씰 마찰·누설": LOSS_SCALE * part["seal"]
        * (0.20 * friction + 0.08 * fluid["leak"] * x / n),
        "디스플레이서 열 누설": LOSS_SCALE * part["displacer"]
        * (0.05 + 0.40 / (np.sqrt(work) * n)),
        "구동계 마찰": LOSS_SCALE * 0.05 * part["bearing"] * friction * shaft_factor,
        "유동 저항": FLOW_SCALE * fluid["flow"] * n ** 1.75,
    }
    return eps, F


def regenerator_efficiency_limit(d, eps):
    """재생기만 불완전하고 다른 손실이 없는 이상 사이클의 효율"""
    TH = _num_series(d, "TH", REFERENCE["TH"])
    TC = _num_series(d, "TC", REFERENCE["TC"])
    cv = _cat_values(d, "fluid", {k: v["cv"] for k, v in FLUIDS.items()},
                     FLUIDS[REFERENCE["fluid"]]["cv"])
    dT = TH - TC
    return dT / (TH + (1 - eps) * cv * dT / np.log(COMPRESSION_RATIO))


def simulated_efficiency(d):
    eps, F = loss_terms(d)
    eta = regenerator_efficiency_limit(d, eps)
    for value in F.values():
        eta = eta / (1 + value)
    return eta


def random_conditions(n, seed):
    rng = np.random.default_rng(seed)
    TC = rng.uniform(*TC_RANGE, n)
    fluid_choices = options_with_none(FLUIDS)
    d = {
        "TC": TC,
        "TH": rng.uniform(TC + 30, TH_RANGE[1]),
        "pressure": np.exp(rng.uniform(np.log(0.1), np.log(20), n)),
        "rpm": rng.uniform(*RPM_RANGE, n),
        "heat_transfer_rate": np.exp(
            rng.uniform(np.log(HEAT_RATE_RANGE[0]), np.log(HEAT_RATE_RANGE[1]), n)),
        "shaft_power": np.exp(
            rng.uniform(np.log(SHAFT_POWER_RANGE[0]), np.log(SHAFT_POWER_RANGE[1]), n)),
        "fluid": rng.choice(fluid_choices, n),
    }
    for key, (_, table) in PARTS.items():
        d[key] = rng.choice(options_with_none(table), n)
    return pd.DataFrame(d)


def generate_data(n=20000, seed=42):
    """가상 실험 데이터 (측정 오차 2% 추가)"""
    d = random_conditions(n, seed)
    noise = np.random.default_rng(seed + 1).normal(1, 0.02, n)
    d["efficiency"] = simulated_efficiency(d) * noise
    return d


if __name__ == "__main__":
    for gas in ("헬륨 (He)", "수소 (H₂)"):
        d = pd.DataFrame([{**REFERENCE, "fluid": gas}])
        print(f"기준 조건 {gas}: {simulated_efficiency(d)[0] * 100:.1f}%")
