import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class AutoencoderDetector:
    """
    Lightweight NumPy-based Autoencoder for anomaly detection.
    Anomalies are flagged when reconstruction error exceeds a threshold.
    No deep learning framework required.
    """

    def __init__(
        self,
        hidden_dim: int = 8,
        epochs: int = 100,
        learning_rate: float = 0.01,
        threshold_percentile: float = 95.0,
        random_state: int = 42,
    ):
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = learning_rate
        self.threshold_percentile = threshold_percentile
        self.random_state = random_state
        self.scaler = MinMaxScaler()
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.threshold_ = None

    def _relu(self, x):
        return np.maximum(0, x)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _forward(self, X):
        h = self._relu(X @ self.W1 + self.b1)
        out = self._sigmoid(h @ self.W2 + self.b2)
        return h, out

    def _reconstruction_error(self, X, X_hat):
        return np.mean((X - X_hat) ** 2, axis=1)

    def fit(self, X: pd.DataFrame) -> "AutoencoderDetector":
        """Train the autoencoder and set the anomaly threshold."""
        np.random.seed(self.random_state)
        X_scaled = self.scaler.fit_transform(X)
        n_features = X_scaled.shape[1]

        # Initialize weights
        self.W1 = np.random.randn(n_features, self.hidden_dim) * 0.01
        self.b1 = np.zeros((1, self.hidden_dim))
        self.W2 = np.random.randn(self.hidden_dim, n_features) * 0.01
        self.b2 = np.zeros((1, n_features))

        # Training loop
        for _ in range(self.epochs):
            h, X_hat = self._forward(X_scaled)
            error = X_hat - X_scaled

            # Backprop
            dW2 = h.T @ error / len(X_scaled)
            db2 = error.mean(axis=0, keepdims=True)
            dh = (error @ self.W2.T) * (h > 0)
            dW1 = X_scaled.T @ dh / len(X_scaled)
            db1 = dh.mean(axis=0, keepdims=True)

            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1

        # Set threshold from training reconstruction errors
        _, X_hat = self._forward(X_scaled)
        train_errors = self._reconstruction_error(X_scaled, X_hat)
        self.threshold_ = np.percentile(train_errors, self.threshold_percentile)
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        """Return reconstruction error as anomaly score."""
        X_scaled = self.scaler.transform(X)
        _, X_hat = self._forward(X_scaled)
        errors = self._reconstruction_error(X_scaled, X_hat)
        return pd.Series(errors, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict anomaly labels: 1 for anomaly, 0 for normal."""
        scores = self.score(X)
        return (scores > self.threshold_).astype(int)

    def fit_predict(self, X: pd.DataFrame) -> pd.Series:
        """Fit and predict in one step."""
        return self.fit(X).predict(X)
