"""Optional NVIDIA cuML estimator factories; absent/inactive installs fall back."""


def available():
    try:
        from cuml.ensemble import RandomForestRegressor  # noqa: F401
        from cuml.linear_model import LinearRegression, Ridge  # noqa: F401
        from cuml.svm import SVR  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def make_estimator(model_type, params):
    """Build the equivalent cuML model, returning None if cuML is unavailable."""
    try:
        from cuml.ensemble import RandomForestRegressor
        from cuml.linear_model import LinearRegression, Ridge
        from cuml.svm import SVR
    except (ImportError, OSError):
        return None

    if model_type == "linear":
        return LinearRegression(
            fit_intercept=params.get("fit_intercept", True), output_type="numpy",
        )
    if model_type == "ridge":
        return Ridge(alpha=params["alpha"], output_type="numpy")
    if model_type == "svr":
        return SVR(**params, output_type="numpy")
    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=params.get("random_state", 42),
            output_type="numpy",
        )
    return None
