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
- **Feature Drift Detection**: Identifies distribution shifts in input features using statistical tests (DataDriftPreset)
- **Prediction Drift**: Monitors changes in model prediction distributions over time
- **Target Drift**: Tracks shifts in actual label distributions (concept drift detection)
- **Data Quality Assessment**: Monitors missing values, duplicates, type consistency, and data integrity
- **Performance Tracking**: Real-time classification metrics including accuracy, precision, recall, and F1-score

### 🚨 **Intelligent Alerting System**
- **Automated Detection**: Real-time monitoring with configurable thresholds
- **Multi-Level Alerts**: INFO, WARNING, CRITICAL severity levels
- **Multiple Outputs**: Console, JSON reports, and persistent log files
- **Integration Ready**: Examples for Slack, email, PagerDuty, and custom webhooks
- **Threshold Customization**: Easily adjustable for different use cases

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

1. ✅ Configure alert thresholds
2. ✅ Generate synthetic classification dataset (2,000 samples, 10 features)
3. ✅ Split data into training/test/production sets
4. ✅ Train Random Forest classifier
5. ✅ Evaluate model performance
6. ✅ Simulate production data drift
7. ✅ Run automated alert detection
8. ✅ Generate comprehensive monitoring reports
9. ✅ Save interactive HTML dashboard and alert logs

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

### 1. Feature Drift Detection (`DataDriftPreset`)

Monitors statistical distribution changes in input features:

- **Drift Score**: Quantifies magnitude of distribution shift (0-1 scale)
- **Statistical Tests**: Kolmogorov-Smirnov, Wasserstein distance
- **Per-Feature Analysis**: Individual drift detection for each input feature
- **Visualization**: Distribution plots comparing reference vs. current data
- **Drifted Columns Count**: Number of features showing significant drift

### 2. Prediction Drift Monitoring (`ValueDrift`)

**NEW**: Tracks changes in model prediction distributions:

- **Prediction Distribution Shift**: Monitors how model outputs change over time
- **Early Warning System**: Detects issues before labeled data is available
- **Confidence Tracking**: Monitors prediction probability distributions
- **Use Case**: Identify model behavior changes without ground truth

**Alert Thresholds**:
- 🟢 < 5% drift: Healthy
- 🟡 5-10% drift: Caution
- 🔴 > 10% drift: Warning

### 3. Target Drift Detection (`ValueDrift`)

**NEW**: Monitors changes in actual label distributions:

- **Class Balance Tracking**: Detects shifts in target class proportions
- **Concept Drift Indicator**: Identifies when underlying patterns change
- **Business Impact**: Signals changing user behavior or market conditions
- **Retraining Trigger**: Automated alerts for when retraining is needed

### 4. Data Quality Monitoring (`DataSummaryPreset`)

Tracks data integrity and quality issues:

- Missing value counts and percentages
- Duplicate row detection
- Column type consistency
- Value range analysis
- Correlation changes
- Dataset-level quality score

### 5. Classification Performance (`ClassificationPreset`)

Comprehensive model performance metrics:

- **Accuracy**: Overall prediction correctness
- **Precision**: Positive prediction reliability
- **Recall**: True positive detection rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed prediction breakdown
- **ROC Curve**: Model discrimination capability
- **PR Curve**: Precision-recall trade-off
- **Per-Class Metrics**: Individual class performance analysis

### 6. Automated Monitoring Summary

**NEW**: Console output includes real-time summary:

```
📊 MONITORING SUMMARY
🔮 Prediction Drift: 4.78%
🎯 Target Distribution: Class 0: 50.42%, Class 1: 49.58%
📈 Feature Drift Summary: 12 features monitored
✅ Performance: Reference 97.58% → Current 85.00% (-12.89%)
🚦 Alert Status: ⚠️ WARNING - Action required
```

## 🚨 Alerting System

### Overview

The integrated alerting system provides automated detection and notification of drift and performance issues with configurable thresholds.

### Alert Types

| Alert Type | What It Monitors | Warning Threshold | Critical Threshold |
|------------|------------------|-------------------|-------------------|
| **Prediction Drift** | Model output distribution changes | 10% | 20% |
| **Target Drift** | Label distribution shifts | 15% | 30% |
| **Performance Drop** | Accuracy degradation | 5% drop | 10% drop |
| **Feature Drift** | Number of drifted features | 3 features | 5 features |

### Alert Levels

- 🟢 **HEALTHY**: No issues detected
- 🔵 **INFO**: Informational messages
- 🟡 **WARNING**: First threshold exceeded - monitor closely
- 🔴 **CRITICAL**: Second threshold exceeded - immediate action required

### Customizing Thresholds

```python
from model_monitoring import AlertThresholds

# Strict thresholds for high-stakes applications
strict_thresholds = AlertThresholds(
    prediction_drift_warning=0.05,   # 5%
    prediction_drift_critical=0.10,  # 10%
    accuracy_drop_warning=3.0,       # 3%
    accuracy_drop_critical=5.0       # 5%
)

# Use custom thresholds
snapshot, alerts = create_monitoring_report(
    ...,
    alert_thresholds=strict_thresholds
)
```

### Alert Outputs

1. **Console Output**: Real-time alert display with recommended actions
2. **alerts_report.json**: Machine-readable JSON for automation
3. **model_monitoring_alerts.log**: Persistent log file for audit trail

Example alert report:
```json
{
  "timestamp": "2025-12-12T13:58:19.967376",
  "total_alerts": 2,
  "critical_count": 1,
  "warning_count": 1,
  "alerts": [
    {
      "level": "CRITICAL",
      "metric": "Performance Degradation",
      "message": "Accuracy dropped by 15.97%",
      "value": 15.97,
      "threshold": 10.0
    }
  ]
}
```

### Integration Examples

See [ALERTING_GUIDE.md](ALERTING_GUIDE.md) for detailed examples of:
- Email notifications
- Slack integration
- PagerDuty incident management
- Custom webhook integration
- CI/CD quality gates

## Project Structure

```
model_monitoring/
│
├── model_monitoring.py              # Main application with monitoring & alerting
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
├── ALERTING_GUIDE.md                # Comprehensive alerting system guide
├── MONITORING_GUIDE.md              # Detailed monitoring metrics guide
│
├── model_monitoring_report.html    # Interactive HTML monitoring dashboard
├── model_monitoring_report.json    # JSON report for programmatic access
├── alerts_report.json               # Alert details and history (JSON)
├── model_monitoring_alerts.log      # Alert activity log (persistent)
│
└── .venv/                           # Virtual environment (not in repo)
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

### Interactive HTML Report Dashboard

Open `model_monitoring_report.html` in your browser to access comprehensive visualizations:

#### **📊 Data Drift Tab**
- Feature-by-feature drift scores with severity indicators
- Interactive distribution comparison plots
- Statistical test results (KS, Wasserstein)
- Overall drift detection summary
- **NEW**: Prediction drift visualization
- **NEW**: Target drift analysis

#### **✅ Data Quality Tab**
- Missing value analysis with heatmaps
- Duplicate detection
- Column statistics (min, max, mean, std)
- Type consistency checks
- Correlation matrix changes

#### **🎯 Classification Performance Tab**
- Interactive confusion matrix heatmap
- ROC and PR curves with AUC scores
- Per-class metrics table (precision, recall, F1)
- Performance comparison (reference vs. current)
- Lift and gain charts

#### **📈 Additional Metrics**
- Drifted columns count
- Dataset-level quality score
- Alert threshold indicators

### JSON Report (Programmatic Access)

The `model_monitoring_report.json` file contains:
- All metrics in machine-readable format
- Suitable for CI/CD integration
- Alert system integration
- Time-series database storage

### Key Indicators & Alert Levels

#### Drift Severity
🔴 **Critical**: Drift score > 0.5 - Immediate investigation required  
🟡 **Warning**: Drift score 0.3-0.5 - Monitor closely, plan intervention  
🟢 **Healthy**: Drift score < 0.3 - Normal operation

#### Performance Status
🔴 **Degraded**: > 10% accuracy drop - Model retraining needed  
🟡 **Declining**: 5-10% accuracy drop - Investigate root cause  
🟢 **Stable**: < 5% accuracy change - Acceptable variation

#### Data Quality
🔴 **Poor**: > 10% missing values or type inconsistencies  
🟡 **Fair**: 5-10% quality issues  
🟢 **Good**: < 5% quality issues

### Automated Alerts

The system automatically evaluates:
```python
if prediction_drift > 20% OR accuracy_drop > 10%:
    Status: ⚠️ WARNING - Action required
elif prediction_drift > 10% OR accuracy_drop > 5%:
    Status: ⚡ CAUTION - Monitor closely
else:
    Status: ✅ HEALTHY - Normal operation
```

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

## What's New in v1.1.0 🎉

### Enhanced Monitoring Capabilities

✨ **Prediction Drift Detection**: Track model output distribution changes over time  
✨ **Target Drift Monitoring**: Detect concept drift through label distribution analysis  
✨ **Automated Alert System**: Built-in threshold-based alerting with severity levels  
✨ **JSON Report Export**: Programmatic access for CI/CD and alerting integrations  
✨ **Real-time Summary**: Console dashboard with key metrics at a glance  
✨ **Comprehensive Metrics**: 8+ monitoring metrics covering all aspects of model health

### Documentation

📚 See `MONITORING_GUIDE.md` for:
- Detailed metric explanations
- Interpretation guidelines
- Alert threshold recommendations
- Integration examples
- Troubleshooting guide

---

**Last Updated**: December 2025  
**Version**: 1.1.0 (Enhanced Monitoring)
