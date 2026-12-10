"""Small sklearn-compatible linear estimators backed by PyTorch."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .device_backend import torch_device


class TorchLinearRegressor(RegressorMixin, BaseEstimator):
    """Linear/Ridge regression that fits and predicts on CUDA or Apple MPS."""

    def __init__(self, alpha=0.0, fit_intercept=True, device="auto"):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.device = device

    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True, dtype=np.float32)
        device_name = torch_device(self.device)
        if not device_name:
            raise RuntimeError("PyTorch tidak tersedia untuk estimator GPU.")
        import torch

        self.device_ = device_name
        x_tensor = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=device_name)
        y_tensor = torch.as_tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32, device=device_name)
        if self.fit_intercept:
            ones = torch.ones((x_tensor.shape[0], 1), dtype=torch.float32, device=device_name)
            design = torch.cat((ones, x_tensor), dim=1)
        else:
            design = x_tensor

        gram = design.T @ design
        rhs = design.T @ y_tensor
        if self.alpha:
            penalty = torch.eye(gram.shape[0], dtype=gram.dtype, device=device_name) * float(self.alpha)
            if self.fit_intercept:
                penalty[0, 0] = 0.0
            if device_name == "mps":
                # MPS currently lacks linalg_solve_ex; solve this small system
                # on CPU, then keep the fitted estimator usable with MPS.
                weights = torch.linalg.solve((gram + penalty).cpu(), rhs.cpu()).to(device_name)
            else:
                weights = torch.linalg.solve(gram + penalty, rhs)
        else:
            weights = torch.linalg.pinv(design) @ y_tensor

        weights = weights.detach().to("cpu").numpy()
        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = weights
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, ("coef_", "intercept_"))
        X = check_array(X, dtype=np.float32)
        # Artifacts can move between machines, so resolve auto against the
        # device available at prediction time instead of requiring the fit host.
        device_name = torch_device(self.device)
        if device_name is None:
            return X @ self.coef_ + self.intercept_
        import torch

        x_tensor = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=device_name)
        coef = torch.as_tensor(self.coef_, dtype=torch.float32, device=device_name)
        pred = x_tensor @ coef + float(self.intercept_)
        return pred.detach().to("cpu").numpy()
