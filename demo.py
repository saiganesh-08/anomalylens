"""
Example: Run all three detectors on synthetic transaction data and compare results.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from anomalylens.detectors import ZScoreDetector, IsolationForestDetector, AutoencoderDetector
from anomalylens.data_generator import generate_transaction_data
from anomalylens.visualizer import plot_comparison, plot_agreement_heatmap

# ── 1. Generate synthetic data ──────────────────────────────────────────────
print("Generating synthetic transaction data...")
df = generate_transaction_data(n_normal=1000, n_anomalies=50, random_state=42)
true_labels = df.pop("true_label")
X = df

print(f"Dataset shape: {X.shape}")
print(f"True anomalies: {true_labels.sum()}\n")

# ── 2. Run all detectors ─────────────────────────────────────────────────────
detectors = {
    "Z-Score":          ZScoreDetector(threshold=3.0),
    "Isolation Forest": IsolationForestDetector(contamination=0.05),
    "Autoencoder":      AutoencoderDetector(epochs=150),
}

scores, predictions = {}, {}

for name, detector in detectors.items():
    print(f"Running {name}...")
    detector.fit(X)
    scores[name] = detector.score(X)
    predictions[name] = detector.predict(X)
    n = predictions[name].sum()
    print(f"  → Flagged {n} anomalies ({n/len(X)*100:.1f}%)")

# ── 3. Evaluate against ground truth ────────────────────────────────────────
print("\n── Evaluation vs Ground Truth ──")
for name, pred in predictions.items():
    tp = ((pred == 1) & (true_labels == 1)).sum()
    fp = ((pred == 1) & (true_labels == 0)).sum()
    fn = ((pred == 0) & (true_labels == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    print(f"{name:20s}  Precision={precision:.2f}  Recall={recall:.2f}  F1={f1:.2f}")

# ── 4. Visualize ─────────────────────────────────────────────────────────────
print("\nGenerating plots...")
plot_comparison(scores, predictions, true_labels=true_labels)
plot_agreement_heatmap(predictions)
