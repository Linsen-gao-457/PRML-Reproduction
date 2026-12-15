"""Least-squares classification with one-hot targets (PRML Section 4.1.3)."""

import numpy as np


class LeastSquaresClassifier:
    """Multiclass linear classifier fitted by least squares.

    Targets are encoded one-hot and a linear model is fitted to them by
    minimizing the sum-of-squares error (equation 4.15). A new input is
    assigned to the class with the largest score.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to learn a bias term for every class.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels in score-column order.
    coef_ : ndarray of shape (n_classes, n_features)
        Weights for each class.
    intercept_ : ndarray of shape (n_classes,)
        Bias for each class (zeros when ``fit_intercept`` is False).
    """

    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.intercept_ = None
        self.coef_ = None
        self.classes_ = None
        self._weights = None
        self.n_features = None

    def fit(self, features, targets):
        """Fit the weights by least squares.

        Parameters
        ----------
        features : array_like of shape (n_samples, n_features)
            Training inputs.
        targets : array_like of shape (n_samples,)
            Class labels; at least two distinct classes are required.

        Returns
        -------
        LeastSquaresClassifier
            Fitted classifier.
        """
        features, targets = self._validate_training_data(features, targets)
        self.classes_, indices = np.unique(targets, return_inverse=True)
        if self.classes_.size < 2:
            raise ValueError("targets must contain at least two classes")
        targets_matrix = np.eye(N=self.classes_.size, dtype=float)[indices]
        design_matrix = self._create_design_matrix(features)
        self._weights, _, _, _ = np.linalg.lstsq(
            design_matrix, targets_matrix, rcond=None
        )
        self.n_features = features.shape[1]
        if self.fit_intercept:
            self.intercept_ = self._weights[0].copy()
            self.coef_ = self._weights[1:].T.copy()
        else:
            self.intercept_ = np.zeros(
                self.classes_.size,
                dtype=float,
            )
            self.coef_ = self._weights.T.copy()
        return self

    def predict(self, features):
        """Predict the class with the largest score.

        Parameters
        ----------
        features : array_like of shape (n_samples, n_features)
            Inputs to classify.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels.
        """
        features = self._validate_prediction_data(features)
        scores = self.decision_function(features)
        indices = np.argmax(scores, axis=1)
        return self.classes_[indices]

    def decision_function(self, features):
        """Return the linear score of every class.

        Parameters
        ----------
        features : ndarray of shape (n_samples, n_features)
            Validated inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Scores in ``classes_`` order.
        """
        design_matrix = self._create_design_matrix(features)
        return np.dot(design_matrix, self._weights)

    def _create_design_matrix(self, features):
        if not self.fit_intercept:
            return features
        else:
            return np.column_stack(
                (
                    np.ones(features.shape[0]),
                    features,
                )
            )

    def _validate_training_data(self, features, targets):
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets)

        if features.ndim != 2:
            raise ValueError("features must be two-dimensional")

        if targets.ndim != 1:
            raise ValueError("targets must be one-dimensional")

        if features.shape[0] != targets.size:
            raise ValueError(
                "features and targets must have the same number of samples"
            )

        if features.shape[0] == 0:
            raise ValueError("training data must not be empty")

        if features.shape[1] == 0:
            raise ValueError("features must contain at least one feature")

        if not np.all(np.isfinite(features)):
            raise ValueError("features must contain only finite values")

        return features, targets

    def _validate_prediction_data(self, features):
        if self._weights is None:
            raise RuntimeError("fit must be called before prediction")

        features = np.asarray(features, dtype=float)

        if features.ndim != 2:
            raise ValueError("features must be two-dimensional")

        if features.shape[1] != self.n_features:
            raise ValueError(f"features must contain {self.n_features} columns")

        if not np.all(np.isfinite(features)):
            raise ValueError("features must contain only finite values")

        return features
