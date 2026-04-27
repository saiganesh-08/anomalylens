# 🔍 AnomalyLens

**Multi-method anomaly detection engine** that combines three powerful techniques into one clean, modular Python toolkit — with a CLI, visualizations, and plug-and-play support for custom datasets.

---

## ✨ Features

| Method | Approach | Best For |
|---|---|---|
| **Z-Score** | Statistical thresholding | Fast, interpretable baselines |
| **Isolation Forest** | Tree-based isolation | High-dimensional tabular data |
| **Autoencoder** | Neural reconstruction error | Complex, non-linear patterns |

- 🔄 Compare all three methods side-by-side
- 📊 Built-in visualization: score plots + agreement heatmap
- 🧪 Synthetic data generator for quick experimentation
- 📂 Plug in your own CSV with one flag
- 🖥️ Simple CLI — no code needed to get started

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the demo

```bash
python -m anomalylens.cli --demo
```

### 3. Use your own data

```bash
python -m anomalylens.cli --file your_data.csv --label-col fraud_flag
```

### 4. Choose specific methods

```bash
python -m anomalylens.cli --demo --methods zscore isolation_forest
```

---

## 🧪 Run the example script

```bash
python examples/demo.py
```

This generates synthetic transaction data, runs all three detectors, evaluates against ground truth, and plots results.

---

## 📁 Project Structure

```
anomalylens/
├── anomalylens/
│   ├── detectors/
│   │   ├── zscore.py             # Z-Score detector
│   │   ├── isolation_forest.py   # Isolation Forest detector
│   │   └── autoencoder.py        # Lightweight NumPy autoencoder
│   ├── data_generator.py         # Synthetic data & CSV loader
│   ├── visualizer.py             # Score plots & agreement heatmap
│   └── cli.py                    # CLI entry point
├── examples/
│   └── demo.py                   # Full example with evaluation
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🛠️ Python API

```python
from anomalylens.detectors import ZScoreDetector, IsolationForestDetector, AutoencoderDetector
from anomalylens.data_generator import generate_transaction_data

df = generate_transaction_data()
true_labels = df.pop("true_label")

detector = IsolationForestDetector(contamination=0.05)
predictions = detector.fit_predict(df)
scores = detector.score(df)
```

---

## 📋 CLI Options

| Flag | Description |
|---|---|
| `--demo` | Run with synthetic data |
| `--file PATH` | Path to your CSV file |
| `--label-col COL` | Column name for true labels |
| `--methods` | Space-separated list: `zscore isolation_forest autoencoder` |
| `--no-plot` | Skip visualization |
| `--save-plot PATH` | Save plot to file instead of showing |

---

## 📄 License

MIT License — free to use, modify, and distribute.
