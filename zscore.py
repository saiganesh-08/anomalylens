import numpy as np
import pandas as pd


class ZScoreDetector:
    """
    Anomaly detection using Z-Score (standard deviation-based thresholding).
    Flags data points that deviate significantly from the mean.
    """

    def __init__(self, threshold: float = 3.0):
        """
        Args:
            threshold: Z-score threshold above which a point is flagged as anomaly.
                       Default is 3.0 (3 standard deviations from mean).
        """
        self.threshold = threshold
        self.mean_ = None
        self.std_ = None

    def fit(self, X: pd.DataFrame) -> "ZScoreDetector":
        """Compute mean and std from training data."""
        self.mean_ = X.mean()
        self.std_ = X.std().replace(0, 1e-8)  # Avoid division by zero
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        """
        Compute anomaly score (max absolute Z-score across features).
        Higher score = more anomalous.
        """
        z_scores = ((X - self.mean_) / self.std_).abs()
        return z_scores.max(axis=1)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predict anomaly labels.
        Returns: 1 for anomaly, 0 for normal.
        """
        scores = self.score(X)
        return (scores > self.threshold).astype(int)

    def fit_predict(self, X: pd.DataFrame) -> pd.Series:
        """Fit and predict in one step."""
        return self.fit(X).predict(X)
