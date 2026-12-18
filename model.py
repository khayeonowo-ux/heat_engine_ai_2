"""AI 학습과 예측

물리+AI: AI는 '카르노 효율의 몇 %를 달성하는가'를 학습하고,
         카르노 효율은 물리식으로 계산해 곱한다.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from physics import (FLUIDS, PARTS, carnot_efficiency, generate_data,
                     options_with_none)

NUMERIC = ["TH", "TC", "pressure", "rpm", "heat_transfer_rate", "shaft_power"]
CHOICES = {
    "fluid": options_with_none(FLUIDS),
    **{key: options_with_none(table) for key, (_, table) in PARTS.items()},
}


def encode(d):
    """글자로 된 선택 항목(기체, 재료)을 번호로, 미선택 수치를 NaN으로 바꾼다"""
    X = pd.DataFrame(index=d.index)
    for col in NUMERIC:
        if col in d.columns:
            X[col] = pd.to_numeric(d[col], errors="coerce")
        else:
            X[col] = np.nan
    for column, names in CHOICES.items():
        mapping = {name: i for i, name in enumerate(names)}
        if column in d.columns:
            X[column] = d[column].map(mapping).astype(float)
        else:
            X[column] = np.nan
    return X


def _forest():
    return HistGradientBoostingRegressor(
        categorical_features=[False] * len(NUMERIC) + [True] * len(CHOICES),
        max_iter=600, learning_rate=0.08, early_stopping=False,
        random_state=42,
    )


def train():
    """예측 함수와 성능표를 돌려준다"""
    data = generate_data()
    train_set, test_set = train_test_split(data, test_size=0.2,
                                           random_state=42)
    X_train, X_test = encode(train_set), encode(test_set)
    y_train, y_test = train_set["efficiency"], test_set["efficiency"]

    alone = _forest().fit(X_train, y_train)
    hybrid = _forest().fit(
        X_train,
        y_train / carnot_efficiency(train_set["TH"], train_set["TC"]))

    def predict(d):
        carnot = np.asarray(carnot_efficiency(d["TH"], d["TC"]), dtype=float)
        ratio = np.clip(hybrid.predict(encode(d)), 0, 0.95)
        return ratio * carnot

    scores = {
        name: {"평균 오차 MAE (%p)": round(mean_absolute_error(y_test, p) * 100, 3),
               "결정계수 R²": round(r2_score(y_test, p), 4)}
        for name, p in (("AI 단독", alone.predict(X_test)),
                        ("물리+AI (사용)", predict(test_set)))
    }
    return predict, scores


if __name__ == "__main__":
    print(pd.DataFrame(train()[1]))
