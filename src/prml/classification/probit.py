"""Probit activation, the cumulative Gaussian (PRML Section 4.3.5)."""

import numpy as np
from scipy.special import log_ndtr, ndtr


class ProbitRegression:
    """Binary probit regression, p(t = 1 | x) = Phi(w^T x), fitted by MLE."""

    def __init__(self, tolerance=1e-8, max_iterations=100):
        self.tolerance = tolerance
        self.max_iterations = max_iterations

    def fit(self, features, targets):
        """Fit the weights by Newton's method with a backtracking line search."""
        X = self._design_matrix(features)
        t = np.array(targets)
        if set(np.unique(t)) != {0, 1}:
            raise ValueError("targets must contain both classes, 0 and 1.")
        w = np.zeros(X.shape[1])
        self.converged_ = False
        self.loss_history_ = [self._loss(w, X, t)]
        for _ in range(self.max_iterations):
            gradient, hessian = self._derivative(w, X, t)
            if np.max(np.abs(gradient)) <= self.tolerance:
                self.converged_ = True
                break
            step = np.linalg.solve(hessian, gradient)
            # Halve the step until the loss decreases enough (Armijo).
            step_size, loss = 1.0, self.loss_history_[-1]
            while self._loss(w - step_size * step, X, t) > loss - 1e-4 * step_size * (
                gradient @ step
            ):
                step_size *= 0.5
                if step_size < 1e-10:
                    raise RuntimeError("Line search failed.")
            w = w - step_size * step
            self.loss_history_.append(self._loss(w, X, t))
        self.w_ = w  # w_[0] is the bias
        return self

    def predict_proba(self, features):
        """return p(t=1 |x)"""
        return ndtr(np.matmul(self._design_matrix(features), self.w_))

    def predict(self, features):
        """Return class labels, 1 where p(t = 1 | x) >= 0.5 and 0 elsewhere."""
        return (self.predict_proba(features) >= 0.5).astype(int)

    @staticmethod
    def _design_matrix(features):
        """add a columnb of ones for the bias"""
        features = np.asarray(features)
        return np.column_stack((np.ones(len(features)), features))

    @staticmethod
    def _loss(w, X, t):
        """Mean negative log-likelihood, using 1 - Phi(a) = Phi(-a)"""
        a = np.matmul(X, w)
        return -np.mean(t * log_ndtr(a) + (1 - t) * log_ndtr(-a))

    @staticmethod
    def _derivative(w, X, t):
        """Gradient and Hessian of the loss"""
        a = np.matmul(X, w)
        log_pdf = -0.5 * a**2 - 0.5 * np.log(2 * np.pi)
        lam1 = np.exp(log_pdf - log_ndtr(a))  # N(a) / Phi(a), used when t = 1
        lam0 = np.exp(log_pdf - log_ndtr(-a))  # N(a) / Phi(-a), used when t = 0
        gradient = -X.T @ (t * lam1 - (1 - t) * lam0) / len(t)
        weights = t * lam1 * (lam1 + a) + (1 - t) * lam0 * (lam0 - a)
        hessian = X.T @ (weights[:, None] * X) / len(t)
        return gradient, hessian
