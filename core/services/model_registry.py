import math
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR


MODEL_REGISTRY = {
    "linear": {
        "label": "Linear Regression",
        "class": LinearRegression,
        "space": [
            ("fit_intercept", "choice", [True, False], None),
        ],
    },
    "polynomial": {
        "label": "Polynomial Regression",
        "class": LinearRegression,
        "polynomial": True,
        "space": [
            ("degree", "int", 1, 5),
        ],
    },
    "ridge": {
        "label": "Ridge Regression",
        "class": Ridge,
        "space": [
            ("alpha", "log", 0.001, 10.0),
        ],
    },
    "svr": {
        "label": "Support Vector Regression",
        "class": SVR,
        "space": [
            ("C", "log", 0.1, 100.0),
            ("kernel", "choice", [
                "linear",
                "poly",
                "rbf",
                "sigmoid",
            ], None),
            ("degree", "int", 2, 5),
            ("gamma", "choice", [
                "scale",
                "auto",
            ], None),
            ("epsilon", "float", 0.1, 1.0),
            ("coef0", "float", 0.0, 1.0),
        ],
    },

    # 5. Random Forest Regression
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

    if len(vector) != len(space):
        raise ValueError(
            f"Dimensi vector ({len(vector)}) tidak sesuai "
            f"dengan search space ({len(space)})."
        )

    params = {}

    for value, spec in zip(vector, space):

        name, kind, low, high = spec

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(
                f"Nilai parameter {name} tidak valid."
            )

        # Integer parameter
        if kind == "int":

            value = min(max(value, low), high)

            params[name] = int(round(value))

        # Continuous parameter
        elif kind == "float":

            value = min(max(value, low), high)

            params[name] = float(value)

        # Logarithmic parameter
        elif kind == "log":

            if low <= 0 or high <= 0 or low > high:
                raise ValueError(
                    f"Batas log parameter {name} tidak valid."
                )

            log_value = min(
                max(value, math.log(low)),
                math.log(high)
            )

            params[name] = float(math.exp(log_value))

        # Categorical / Boolean parameter
        elif kind == "choice":

            if not low:
                raise ValueError(
                    f"Pilihan parameter {name} kosong."
                )

            index = int(round(value))

            index = max(
                0,
                min(index, len(low) - 1)
            )

            params[name] = low[index]

        else:

            raise ValueError(
                f"Jenis parameter tidak dikenal: {kind}"
            )

    # SVR kernel-specific parameters
    if "kernel" in params:

        kernel = params["kernel"]

        # Degree hanya digunakan oleh polynomial kernel
        if kernel != "poly":
            params.pop("degree", None)

        # Gamma tidak digunakan oleh linear kernel
        if kernel == "linear":
            params.pop("gamma", None)

        # Coef0 hanya digunakan oleh poly dan sigmoid
        if kernel not in ("poly", "sigmoid"):
            params.pop("coef0", None)

    return params


def bounds_for_space(space):
    """
    Menghasilkan batas bawah dan atas untuk
    setiap dimensi posisi kontinu KMA.
    """

    bounds = []

    for name, kind, low, high in space:

        if kind == "choice":

            if not low:
                raise ValueError(
                    f"Pilihan parameter {name} kosong."
                )

            bounds.append((
                0.0,
                float(len(low) - 1)
            ))

        elif kind == "log":

            if low <= 0 or high <= 0 or low > high:
                raise ValueError(
                    f"Batas log parameter {name} tidak valid."
                )

            bounds.append((
                math.log(float(low)),
                math.log(float(high))
            ))

        else:

            if low > high:
                raise ValueError(
                    f"Batas parameter {name} tidak valid."
                )

            bounds.append((
                float(low),
                float(high)
            ))

    return bounds
