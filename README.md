# Machine Learning Model Monitoring with Evidently AI

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![Evidently](https://img.shields.io/badge/Evidently-0.4%2B-orange.svg)](https://github.com/evidentlyai/evidently)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

This project implements a production-ready machine learning pipeline with comprehensive model monitoring capabilities using Evidently AI. It demonstrates best practices for detecting data drift, monitoring data quality, and tracking classification model performance in production environments.

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Monitoring Metrics](#monitoring-metrics)
- [Project Structure](#project-structure)
- [Usage Examples](#usage-examples)
- [Output Interpretation](#output-interpretation)
- [Contributing](#contributing)
- [License](#license)

## Key Features

### 🤖 **Machine Learning Model**
- **Algorithm**: Random Forest Classifier
- **Task**: Binary Classification
- **Training Data**: Synthetic dataset with configurable complexity
- **Performance**: ~86% accuracy on test data

### 📊 **Comprehensive Monitoring**
- **Data Drift Detection**: Identifies distribution shifts in input features using statistical tests
- **Data Quality Assessment**: Monitors missing values, duplicates, type consistency, and data integrity
- **Performance Tracking**: Real-time classification metrics including accuracy, precision, recall, and F1-score

### 🎯 **Production Simulation**
- Realistic data drift simulation
- Reference vs. production data comparison
- Interactive HTML reporting dashboard

## Architecture

```
┌─────────────────┐
│  Data Generator │
└────────┬────────┘
         │
         v
┌─────────────────┐      ┌──────────────────┐
│ Training Phase  │─────>│ Random Forest    │
│ (Reference Data)│      │ Classifier       │
└─────────────────┘      └────────┬─────────┘
                                  │
         ┌────────────────────────┘
         │
         v
┌─────────────────┐      ┌──────────────────┐
│ Production Data │─────>│ Evidently AI     │
│ (With Drift)    │      │ Monitoring       │
└─────────────────┘      └────────┬─────────┘
                                  │
                                  v
                         ┌─────────────────┐
                         │ HTML Report     │
                         │ Dashboard       │
                         └─────────────────┘
```

## Prerequisites

- Python 3.7 or higher
- pip package manager
- Virtual environment (recommended)

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd model_monitoring
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required Packages:**
- `pandas>=1.3.0` - Data manipulation and analysis
- `numpy>=1.21.0` - Numerical computing
- `scikit-learn>=1.0.0` - Machine learning algorithms
- `evidently>=0.4.0` - ML monitoring and observability

## Quick Start

### Basic Usage

```bash
python model_monitoring.py
```

### Expected Output

The script will execute the following pipeline:

1. ✅ Generate synthetic classification dataset (2,000 samples, 10 features)
2. ✅ Split data into training/test/production sets
3. ✅ Train Random Forest classifier
4. ✅ Evaluate model performance
5. ✅ Simulate production data drift
6. ✅ Generate Evidently monitoring report
7. ✅ Save interactive HTML dashboard

**Console Output:**
```
============================================================
Classification Model with Evidently Monitoring
============================================================

1. Generating synthetic dataset...
   Dataset shape: (2000, 11)
   Class distribution:
   target
   0    1009
   1     991

2. Splitting data...
   Reference set: 1200 samples
   Test set: 400 samples
   Production set: 400 samples

3. Training model...
   Training Random Forest Classifier...
   Training completed!

4. Evaluating model on test set...
   Model Accuracy: 0.8600

...

✓ Report saved as 'model_monitoring_report.html'
```

## Monitoring Metrics

### 1. Data Drift Detection (`DataDriftPreset`)

Monitors statistical distribution changes in features:

- **Drift Score**: Quantifies magnitude of distribution shift
- **Statistical Tests**: Kolmogorov-Smirnov, Wasserstein distance
- **Per-Feature Analysis**: Individual drift detection for each input feature
- **Visualization**: Distribution plots comparing reference vs. current data

### 2. Data Quality Monitoring (`DataSummaryPreset`)

Tracks data integrity and quality issues:

- Missing value counts and percentages
- Duplicate row detection
- Column type consistency
- Value range analysis
- Correlation changes

### 3. Classification Performance (`ClassificationPreset`)

Comprehensive model performance metrics:

- **Accuracy**: Overall prediction correctness
- **Precision**: Positive prediction reliability
- **Recall**: True positive detection rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed prediction breakdown
- **ROC Curve**: Model discrimination capability
- **PR Curve**: Precision-recall trade-off

## Project Structure

```
model_monitoring/
│
├── model_monitoring.py          # Main application script
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── model_monitoring_report.html # Generated monitoring report
│
└── .venv/                       # Virtual environment (not in repo)
```

## Usage Examples

### Customize Dataset Parameters

```python
# In model_monitoring.py
df = generate_dataset(
    n_samples=5000,      # Increase sample size
    n_features=20,       # More features
    random_state=42
)
```

### Adjust Drift Intensity

```python
# In model_monitoring.py
X_prod_drifted = simulate_data_drift(
    X_prod, 
    drift_intensity=0.8  # Increase drift (0.0 - 1.0)
)
```

### Modify Model Hyperparameters

```python
model = RandomForestClassifier(
    n_estimators=200,    # More trees
    max_depth=15,        # Deeper trees
    min_samples_split=5,
    random_state=42
)
```

## Output Interpretation

### HTML Report Dashboard

Open `model_monitoring_report.html` in your browser to access:

#### **Data Drift Tab**
- Feature-by-feature drift scores
- Distribution comparison plots
- Statistical test results
- Drift detection summary

#### **Data Quality Tab**
- Missing value analysis
- Duplicate detection
- Column statistics
- Type consistency checks

#### **Classification Performance Tab**
- Confusion matrix heatmap
- ROC and PR curves
- Per-class metrics table
- Performance comparison (reference vs. current)

### Key Indicators

🔴 **High Alert**: Drift score > 0.7, significant quality degradation  
🟡 **Warning**: Drift score 0.3-0.7, minor quality issues  
🟢 **Healthy**: Drift score < 0.3, no quality concerns

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- **Evidently AI**: For the excellent model monitoring framework
- **scikit-learn**: For robust machine learning implementations
- **Python Community**: For continuous support and contributions

## Contact & Support

For questions, issues, or suggestions:
- 📧 Email: [your-email@example.com](mailto:your-email@example.com)
- 🐛 Issues: [GitHub Issues](https://github.com/your-repo/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/your-repo/discussions)

---

**Last Updated**: December 2025  
**Version**: 1.0.0
