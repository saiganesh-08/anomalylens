import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    """
    Anomaly detection using Isolation Forest.
    Isolates anomalies by randomly partitioning data — anomalies are isolated faster.
    """

    def __init__(self, contamination: float = 0.05, n_estimators: int = 100, random_state: int = 42):
        """
        Args:
            contamination: Expected proportion of anomalies in the dataset.
            n_estimators:  Number of isolation trees.
            random_state:  Seed for reproducibility.
        """
        self.contamination = contamination
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame) -> "IsolationForestDetector":
        """Train the Isolation Forest model."""
        self.model.fit(X)
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        """
        Compute anomaly score.
        Returns negated decision function so higher = more anomalous.
        """
        raw_scores = self.model.decision_function(X)
        return pd.Series(-raw_scores, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predict anomaly labels.
        Returns: 1 for anomaly, 0 for normal.
        """
        preds = self.model.predict(X)
        # sklearn uses -1 for anomaly, 1 for normal
        return pd.Series((preds == -1).astype(int), index=X.index)

    def fit_predict(self, X: pd.DataFrame) -> pd.Series:
        """Fit and predict in one step."""
        return self.fit(X).predict(X)
