# Quick Reference Guide

## 🚀 Quick Start

```bash
# Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Run
python model_monitoring.py

# View Results
model_monitoring_report.html  # Open in browser
model_monitoring_report.json  # Programmatic access
```

---

## 📊 Monitoring Metrics at a Glance

| Metric | Purpose | Alert Threshold |
|--------|---------|----------------|
| **Feature Drift** | Input data distribution changes | > 0.3 |
| **Prediction Drift** | Model output changes | > 10% |
| **Target Drift** | Label distribution shifts | > 10% |
| **Data Quality** | Missing values, duplicates | > 5% |
| **Accuracy** | Model performance | -10% drop |

---

## 🚦 Alert Levels

```
🟢 HEALTHY     < 5% drift, < 5% accuracy change
🟡 CAUTION     5-10% drift, 5-10% accuracy change
🔴 WARNING     > 10% drift, > 10% accuracy drop
```

---

## 📁 Output Files

| File | Format | Use Case |
|------|--------|----------|
| `model_monitoring_report.html` | Interactive | Visual analysis, exploration |
| `model_monitoring_report.json` | Structured | Automation, CI/CD, alerts |

---

## 🔧 Common Customizations

### Adjust Drift Intensity
```python
X_prod_drifted = simulate_data_drift(
    X_prod, 
    drift_intensity=0.8  # 0.0-1.0
)
```

### Change Alert Thresholds
```python
# In print_monitoring_summary()
if pred_drift > 0.15:  # Custom threshold
    print("HIGH DRIFT ALERT")
```

### Increase Dataset Size
```python
df = generate_dataset(
    n_samples=5000,   # More samples
    n_features=20     # More features
)
```

---

## 📈 Metric Interpretation

### Prediction Drift
- **< 5%**: Normal variation
- **5-10%**: Monitor closely
- **10-20%**: Investigate cause
- **> 20%**: Immediate action

### Data Quality Score
- **> 95%**: Excellent
- **90-95%**: Good
- **85-90%**: Fair
- **< 85%**: Poor

### Accuracy Change
- **± 5%**: Acceptable
- **± 5-10%**: Concerning
- **> ±10%**: Critical

---

## 🔍 Troubleshooting

### High Drift, Stable Performance
✅ **Status**: Acceptable  
📝 **Cause**: Non-critical features drifting  
🔧 **Action**: Monitor, update baseline

### Low Drift, Poor Performance
⚠️ **Status**: Critical  
📝 **Cause**: Concept drift (relationship changed)  
🔧 **Action**: Retrain model immediately

### Missing Values Increasing
⚠️ **Status**: Data Quality Issue  
📝 **Cause**: Upstream pipeline problem  
🔧 **Action**: Check data sources

---

## 🔗 Integration Examples

### CI/CD Pipeline
```python
# In deployment script
if prediction_drift > 0.15:
    raise Exception("Deployment blocked - high drift")
```

### Scheduled Monitoring
```bash
# Cron job (daily at 9 AM)
0 9 * * * cd /path/to/project && python model_monitoring.py
```

### Alerting System
```python
import json

with open('model_monitoring_report.json') as f:
    metrics = json.load(f)
    
if metrics['alert_level'] == 'WARNING':
    send_alert("Model drift detected")
```

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| `README.md` | Main documentation, installation |
| `MONITORING_GUIDE.md` | Deep dive into all metrics |
| `CHANGELOG.md` | Version history, changes |
| `QUICK_REFERENCE.md` | This document |

---

## 💡 Best Practices

1. ✅ **Update Reference Data** quarterly
2. ✅ **Monitor Daily** in production
3. ✅ **Set Custom Thresholds** for your domain
4. ✅ **Document Baselines** when establishing
5. ✅ **Version Control** all configurations
6. ✅ **Test Alerts** before deploying
7. ✅ **Review Reports** weekly minimum
8. ✅ **Track Trends** over time

---

## 🎯 When to Take Action

### Retrain Model
- Accuracy drops > 10%
- Consistent high drift (> 2 weeks)
- Major concept drift detected

### Update Data Pipeline
- Data quality < 90%
- Missing values increasing
- Type inconsistencies

### Investigate Further
- Unexpected drift patterns
- Performance degradation
- Alert threshold breaches

---

## 📞 Getting Help

1. Check `MONITORING_GUIDE.md` for details
2. Review `CHANGELOG.md` for recent changes
3. Open issue on GitHub
4. Check Evidently AI docs: https://docs.evidentlyai.com/

---

## 🔄 Workflow

```
Generate Data → Train Model → Simulate Drift → 
Run Monitoring → Review Reports → Take Action → Update Baselines
```

---

**Version**: 1.1.0  
**Last Updated**: December 2025
