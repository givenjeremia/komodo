"""Registry lima metode regresi dan ruang pencarian hiperparameternya.

Ruang pencarian mengikuti tabel spesifikasi penelitian:
- Linear: fit_intercept {True, False}
- Polynomial: degree 1..5
- Ridge: alpha 0.001..10.0
- SVR: C 0.1..100, kernel {linear, rbf}, epsilon 0.1..1.0
- Random Forest: n_estimators 10..200, max_depth 1..50

KMA bekerja pada vektor kontinu; parameter integer/kategorikal/boolean
akan diproyeksikan ke domain valid melalui decode_parameters().
"""
import math

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR

MODEL_REGISTRY = {
    "linear": {
        "label": "Linear Regression",
        "class": LinearRegression,
        "space": [("fit_intercept", "choice", [True, False], None)],
    },
    "polynomial": {
        "label": "Polynomial Regression",
        "class": LinearRegression,
        "polynomial": True,
        "space": [("degree", "int", 1, 5)],
    },
    "ridge": {
        "label": "Ridge Regression",
        "class": Ridge,
        "space": [("alpha", "float", 0.001, 10.0)],
    },
    "svr": {
        "label": "Support Vector Regression",
        "class": SVR,
        "space": [
            ("C", "float", 0.1, 100.0),
            ("kernel", "choice", ["linear", "rbf"], None),
            ("epsilon", "float", 0.1, 1.0),
        ],
    },
    "random_forest": {
        "label": "Random Forest Regression",
        "class": RandomForestRegressor,
        "space": [
            ("n_estimators", "int", 10, 200),
            ("max_depth", "int", 1, 50),
        ],
    },
}


def decode_parameters(vector, space):
    """Decode posisi kontinu KMA menjadi parameter sklearn yang valid."""
    params = {}
    for value, spec in zip(vector, space):
        name, kind, low, high = spec
        print(spec)
        if kind == "int":
            params[name] = int(round(float(value)))
        elif kind == "float":
            params[name] = float(value)
        elif kind == "log":
            params[name] = float(math.exp(float(value)))
        elif kind == "choice":
            choices = low
            index = int(round(float(value)))
            index = max(0, min(index, len(choices) - 1))
            params[name] = choices[index]
        else:
            raise ValueError(f"Jenis parameter tidak dikenal: {kind}")
    return params


def bounds_for_space(space):
    bounds = []
    for _name, kind, low, high in space:
        if kind == "choice":
            bounds.append((0.0, float(len(low) - 1)))
        elif kind == "log":
            bounds.append((math.log(float(low)), math.log(float(high))))
        else:
            bounds.append((float(low), float(high)))
    return bounds
