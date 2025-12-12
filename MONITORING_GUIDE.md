# Advanced Monitoring Metrics Guide

## Overview

This guide explains the enhanced monitoring capabilities implemented in the model monitoring system using Evidently AI.

## Implemented Monitoring Metrics

### 1. **Feature Drift Detection** (DataDriftPreset)

**Purpose**: Detects distribution changes in input features between reference and production data.

**Metrics Included**:
- Statistical tests (Kolmogorov-Smirnov, Wasserstein distance)
- Per-feature drift scores
- Visual distribution comparisons
- Drift alerts for individual features

**Use Case**: Identify when input data characteristics change, which may indicate:
- Changes in data collection process
- Seasonal variations
- Data quality issues
- Upstream pipeline changes

---

### 2. **Prediction Drift** (ValueDrift on 'prediction' column)

**Purpose**: Monitors changes in the distribution of model predictions.

**What It Detects**:
- Shifts in prediction probabilities
- Changes in predicted class distributions
- Model behavior changes even without ground truth

**Why It Matters**:
- Early warning sign before performance degrades
- Can detect issues before labels are available
- Indicates model's response to data changes

**Alert Thresholds**:
- 🟢 Healthy: < 5% drift
- 🟡 Caution: 5-10% drift
- 🔴 Warning: > 10% drift

---

### 3. **Target Drift** (ValueDrift on 'target' column)

**Purpose**: Monitors changes in the distribution of actual target labels.

**What It Detects**:
- Class imbalance changes
- Label distribution shifts
- Concept drift indicators

**Business Impact**:
- Changing user behavior
- Shifting business conditions
- Need for model retraining

**Example**:
```
Reference: Class 0: 50.42%, Class 1: 49.58%
Current:   Class 0: 60.00%, Class 1: 40.00%
→ Significant class imbalance shift detected!
```

---

### 4. **Data Quality Monitoring** (DataSummaryPreset)

**Purpose**: Comprehensive data integrity assessment.

**Metrics Included**:
- **Missing Values**: Count and percentage per column
- **Duplicate Rows**: Exact duplicate detection
- **Column Types**: Type consistency checks
- **Value Ranges**: Min/max/mean/std statistics
- **Correlations**: Feature correlation changes

**Data Quality Issues Detected**:
- ❌ Missing data patterns
- ❌ Type inconsistencies
- ❌ Unexpected null values
- ❌ Duplicate records
- ❌ Outliers and anomalies

---

### 5. **Classification Performance** (ClassificationPreset)

**Purpose**: Comprehensive model performance evaluation.

**Metrics Included**:

#### **Overall Metrics**:
- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean of Precision and Recall

#### **Visual Metrics**:
- **Confusion Matrix**: Detailed prediction breakdown
- **ROC Curve**: True Positive Rate vs False Positive Rate
- **Precision-Recall Curve**: Precision vs Recall trade-offs
- **Lift Curve**: Model effectiveness over random

#### **Per-Class Metrics**:
- Class-specific precision, recall, F1-score
- Support (number of samples) per class
- Per-class confusion matrices

---

### 6. **Dataset-Level Metrics**

#### **DriftedColumnsCount**
- Total count of features showing significant drift
- Quick overview of drift severity
- Useful for alerting systems

#### **DatasetMissingValueCount**
- Total missing values across entire dataset
- Percentage of data completeness
- Trend monitoring over time

---

## Monitoring Dashboard

### HTML Report Features

The generated `model_monitoring_report.html` includes:

1. **Interactive Visualizations**
   - Distribution plots
   - Time series trends
   - Correlation heatmaps
   - Performance curves

2. **Detailed Tables**
   - Feature-by-feature drift scores
   - Statistical test results
   - Performance metrics breakdown

3. **Alert Indicators**
   - Color-coded drift warnings
   - Threshold violations
   - Anomaly highlights

### JSON Report (Programmatic Access)

The `model_monitoring_report.json` file contains:
- Machine-readable metrics
- Suitable for automation
- Integration with alerting systems
- Time-series tracking

---

## Alert System

### Automated Alert Levels

```python
🚦 Alert Status Calculation:

if prediction_drift > 20% OR accuracy_drop > 10%:
    Status: ⚠️ WARNING - Immediate action required
    
elif prediction_drift > 10% OR accuracy_drop > 5%:
    Status: ⚡ CAUTION - Monitor closely
    
else:
    Status: ✅ HEALTHY - System operating normally
```

---

## Integration Examples

### 1. CI/CD Pipeline Integration

```python
# In your deployment pipeline
report = create_monitoring_report(...)

# Check drift threshold
if prediction_drift > threshold:
    raise DeploymentBlockedException("High drift detected")
```

### 2. Scheduled Monitoring

```python
# Daily monitoring cron job
import schedule

def daily_monitoring():
    report = create_monitoring_report(...)
    send_alert_if_needed(report)

schedule.every().day.at("09:00").do(daily_monitoring)
```

### 3. Real-time Alerting

```python
# Integration with alerting systems
from evidently.metrics import ValueDrift

def check_and_alert(current_data):
    snapshot = report.run(reference_data, current_data)
    
    # Parse JSON for programmatic access
    with open('model_monitoring_report.json') as f:
        metrics = json.load(f)
    
    if metrics['prediction_drift'] > 0.15:
        send_pagerduty_alert("High prediction drift detected")
```

---

## Best Practices

### 1. **Establish Baselines**
- Use stable historical data as reference
- Update reference data periodically
- Document baseline characteristics

### 2. **Set Appropriate Thresholds**
- Domain-specific thresholds
- Balance sensitivity vs noise
- Iteratively adjust based on false alerts

### 3. **Monitor Continuously**
- Schedule regular monitoring runs
- Track metrics over time
- Build trend dashboards

### 4. **Action Protocol**
```
Drift Detected → Investigate Root Cause → 
Decision: Retrain vs Fix Data vs Accept → 
Update Baselines → Document
```

### 5. **Version Control**
- Track model versions
- Link metrics to model versions
- Maintain audit trail

---

## Metrics Interpretation Guide

### Feature Drift Score
- **0.0 - 0.1**: No drift (stable)
- **0.1 - 0.3**: Minor drift (monitor)
- **0.3 - 0.5**: Moderate drift (investigate)
- **0.5+**: Severe drift (action required)

### Prediction Drift Impact
| Drift Level | Performance Impact | Action Required |
|------------|-------------------|-----------------|
| < 5% | Minimal | Routine monitoring |
| 5-10% | Low | Increase monitoring |
| 10-20% | Moderate | Investigate & plan |
| > 20% | High | Immediate action |

### Data Quality Thresholds
- **Missing Values**: < 5% acceptable
- **Duplicates**: < 1% acceptable
- **Type Inconsistencies**: 0% (critical)

---

## Troubleshooting

### Common Issues

**Issue**: High feature drift but stable performance
- **Cause**: Features not important for predictions
- **Action**: Feature importance analysis, remove noisy features

**Issue**: Low feature drift but degraded performance
- **Cause**: Concept drift (relationship changed)
- **Action**: Model retraining required

**Issue**: Prediction drift without performance metrics
- **Cause**: Delayed label availability
- **Action**: Use prediction drift as early warning, validate when labels arrive

---

## Future Enhancements

### Planned Additional Metrics

1. **Model Explainability Monitoring**
   - SHAP value distributions
   - Feature importance stability

2. **Fairness Metrics**
   - Bias detection across groups
   - Disparate impact monitoring

3. **Performance Latency**
   - Inference time tracking
   - Throughput monitoring

4. **Custom Business Metrics**
   - Revenue impact
   - Cost per prediction
   - Business KPI tracking

---

## Resources

- **Evidently Documentation**: https://docs.evidentlyai.com/
- **Model Monitoring Best Practices**: https://ml-ops.org/
- **Statistical Tests**: Kolmogorov-Smirnov, Wasserstein Distance

---

**Last Updated**: December 2025
**Version**: 1.0.0
