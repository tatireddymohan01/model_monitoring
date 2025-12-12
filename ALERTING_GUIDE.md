# Alerting System Guide

## Overview

The enhanced model monitoring system includes a comprehensive alerting mechanism that automatically detects drift, data quality issues, and performance degradation based on configurable thresholds.

## Table of Contents

- [Alert Types](#alert-types)
- [Alert Levels](#alert-levels)
- [Default Thresholds](#default-thresholds)
- [Customization](#customization)
- [Alert Outputs](#alert-outputs)
- [Integration Examples](#integration-examples)
- [Best Practices](#best-practices)

## Alert Types

### 1. Prediction Drift Alerts

**What it monitors**: Distribution shifts in model predictions

**Detection method**: Compares mean prediction values between reference and current datasets

**When to trigger**:
- **WARNING**: Drift ≥ 10% from reference
- **CRITICAL**: Drift ≥ 20% from reference

**Example alert**:
```
WARNING: Prediction drift (17.75%) exceeds warning threshold
```

### 2. Target Drift Alerts

**What it monitors**: Changes in target variable distribution (class balance)

**Detection method**: Total Variation Distance between class distributions

**When to trigger**:
- **WARNING**: Distribution difference ≥ 15%
- **CRITICAL**: Distribution difference ≥ 30%

**Example alert**:
```
WARNING: Target distribution drift (18.50%) exceeds warning threshold
```

### 3. Performance Degradation Alerts

**What it monitors**: Model accuracy drops compared to reference performance

**Detection method**: Percentage change in accuracy metric

**When to trigger**:
- **WARNING**: Accuracy drop ≥ 5%
- **CRITICAL**: Accuracy drop ≥ 10%

**Example alert**:
```
CRITICAL: Accuracy dropped by 15.97% (from 97.58% to 82.00%)
```

### 4. Feature Drift Alerts

**What it monitors**: Number of individual features experiencing significant drift

**Detection method**: Statistical comparison (mean shift / std deviation) per feature

**When to trigger**:
- **WARNING**: ≥ 3 features drifted
- **CRITICAL**: ≥ 5 features drifted

**Example alert**:
```
WARNING: 4 out of 10 features have drifted
```

## Alert Levels

### 🟢 HEALTHY
- No thresholds exceeded
- System operating normally
- Continue regular monitoring

### 🔵 INFO
- Informational messages
- No action required
- For logging purposes

### 🟡 WARNING
- First threshold exceeded
- Monitor closely
- Prepare for potential action
- Investigate trends

### 🔴 CRITICAL
- Second threshold exceeded
- Immediate attention required
- Consider:
  - Model retraining
  - Data pipeline investigation
  - On-call team notification

## Default Thresholds

```python
AlertThresholds(
    # Prediction drift thresholds
    prediction_drift_warning=0.10,      # 10%
    prediction_drift_critical=0.20,     # 20%
    
    # Target drift thresholds
    target_drift_warning=0.15,          # 15%
    target_drift_critical=0.30,         # 30%
    
    # Feature drift thresholds
    feature_drift_warning=0.15,         # 15%
    feature_drift_critical=0.25,        # 25%
    
    # Performance thresholds
    accuracy_drop_warning=5.0,          # 5% drop
    accuracy_drop_critical=10.0,        # 10% drop
    
    # Data quality thresholds
    missing_values_warning=0.05,        # 5% missing
    missing_values_critical=0.10,       # 10% missing
    
    # Feature count thresholds
    drifted_features_warning=3,         # 3 features
    drifted_features_critical=5         # 5 features
)
```

## Customization

### Basic Customization

Modify thresholds when initializing the monitoring system:

```python
from model_monitoring import AlertThresholds

# Create custom thresholds
custom_thresholds = AlertThresholds(
    prediction_drift_warning=0.05,      # More sensitive
    prediction_drift_critical=0.15,
    accuracy_drop_warning=3.0,          # More strict
    accuracy_drop_critical=7.0
)

# Use in monitoring
snapshot, alerting_system = create_monitoring_report(
    reference_data=ref_df,
    current_data=curr_df,
    reference_target=y_ref,
    current_target=y_curr,
    reference_prediction=pred_ref,
    current_prediction=pred_curr,
    alert_thresholds=custom_thresholds
)
```

### Domain-Specific Customization

#### High-Stakes Applications (Healthcare, Finance)
```python
# Very sensitive thresholds
strict_thresholds = AlertThresholds(
    prediction_drift_warning=0.03,      # 3%
    prediction_drift_critical=0.08,     # 8%
    accuracy_drop_warning=2.0,          # 2%
    accuracy_drop_critical=5.0          # 5%
)
```

#### Experimental/Development Models
```python
# Relaxed thresholds for testing
relaxed_thresholds = AlertThresholds(
    prediction_drift_warning=0.20,      # 20%
    prediction_drift_critical=0.40,     # 40%
    accuracy_drop_warning=10.0,         # 10%
    accuracy_drop_critical=20.0         # 20%
)
```

## Alert Outputs

### 1. Console Output

Real-time alerts displayed during execution:
```
============================================================
🚨 ALERT SUMMARY
============================================================

📊 Total Alerts: 2
   🔴 Critical: 1
   🟡 Warnings: 1

🔴 CRITICAL ALERTS:
   • CRITICAL: Accuracy dropped by 15.97%

🟡 WARNING ALERTS:
   • WARNING: Prediction drift (17.75%) exceeds threshold
============================================================
```

### 2. JSON Alert Report (`alerts_report.json`)

Machine-readable format for automation:
```json
{
  "timestamp": "2025-12-12T13:58:19.967376",
  "total_alerts": 2,
  "critical_count": 1,
  "warning_count": 1,
  "alerts": [
    {
      "timestamp": "2025-12-12T13:58:19.963666",
      "level": "WARNING",
      "metric": "Prediction Drift",
      "message": "WARNING: Prediction drift (17.75%) exceeds warning threshold",
      "value": 0.17747,
      "threshold": 0.1
    }
  ]
}
```

### 3. Log File (`model_monitoring_alerts.log`)

Persistent logging for audit trail:
```
2025-12-12 13:58:19,966 - WARNING - Prediction Drift: WARNING: Prediction drift (17.75%) exceeds warning threshold
2025-12-12 13:58:19,967 - CRITICAL - Performance Degradation: CRITICAL: Accuracy dropped by 15.97%
```

## Integration Examples

### Email Notifications

```python
import smtplib
from email.mime.text import MIMEText

def send_alert_email(alerting_system, recipient_email):
    """Send email notification for critical alerts"""
    critical_alerts = [a for a in alerting_system.alerts 
                      if a.level == AlertLevel.CRITICAL]
    
    if critical_alerts:
        subject = f"🚨 CRITICAL: {len(critical_alerts)} ML Model Alerts"
        body = "\n\n".join([a.message for a in critical_alerts])
        
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = 'ml-monitoring@company.com'
        msg['To'] = recipient_email
        
        # Send email (configure SMTP server)
        with smtplib.SMTP('smtp.company.com', 587) as server:
            server.send_message(msg)

# Usage
send_alert_email(alerting_system, 'data-science-team@company.com')
```

### Slack Integration

```python
import requests

def send_slack_alert(alerting_system, webhook_url):
    """Send Slack notification for alerts"""
    if not alerting_system.alerts:
        return
    
    critical_count = sum(1 for a in alerting_system.alerts 
                        if a.level == AlertLevel.CRITICAL)
    warning_count = sum(1 for a in alerting_system.alerts 
                       if a.level == AlertLevel.WARNING)
    
    color = "danger" if critical_count > 0 else "warning"
    
    message = {
        "attachments": [{
            "color": color,
            "title": "🚨 Model Monitoring Alert",
            "fields": [
                {"title": "Critical Alerts", "value": str(critical_count), "short": True},
                {"title": "Warnings", "value": str(warning_count), "short": True}
            ],
            "text": "\n".join([f"• {a.message}" for a in alerting_system.alerts[:5]])
        }]
    }
    
    requests.post(webhook_url, json=message)

# Usage
send_slack_alert(alerting_system, 'https://hooks.slack.com/services/YOUR/WEBHOOK/URL')
```

### PagerDuty Integration

```python
import requests

def trigger_pagerduty_incident(alerting_system, routing_key):
    """Trigger PagerDuty incident for critical alerts"""
    critical_alerts = [a for a in alerting_system.alerts 
                      if a.level == AlertLevel.CRITICAL]
    
    if critical_alerts:
        payload = {
            "routing_key": routing_key,
            "event_action": "trigger",
            "payload": {
                "summary": f"{len(critical_alerts)} Critical ML Model Alerts",
                "severity": "critical",
                "source": "ml-monitoring-system",
                "custom_details": {
                    "alerts": [a.to_dict() for a in critical_alerts]
                }
            }
        }
        
        requests.post(
            'https://events.pagerduty.com/v2/enqueue',
            json=payload
        )

# Usage
trigger_pagerduty_incident(alerting_system, 'YOUR_PAGERDUTY_ROUTING_KEY')
```

## Best Practices

### 1. Threshold Tuning

- **Start Conservative**: Begin with sensitive thresholds and relax as needed
- **Iterate Based on History**: Analyze false positives and adjust
- **Consider Business Impact**: More critical models need stricter thresholds
- **Document Changes**: Keep a log of threshold modifications and rationale

### 2. Alert Fatigue Prevention

- **Don't Over-Alert**: Too many warnings lead to ignoring important alerts
- **Use Tiered Approach**: INFO → WARNING → CRITICAL escalation
- **Set Cooldown Periods**: Avoid repeated alerts for the same issue
- **Aggregate Similar Alerts**: Group related alerts together

### 3. Response Procedures

#### For WARNING Alerts:
1. Review the monitoring dashboard
2. Check recent data pipeline changes
3. Monitor for trend continuation
4. Document observations
5. Escalate if trend worsens

#### For CRITICAL Alerts:
1. **Immediate**: Acknowledge the alert
2. **Within 1 hour**: Investigate root cause
3. **Within 4 hours**: Implement mitigation (rollback, retrain, etc.)
4. **Within 24 hours**: Post-mortem and prevention plan
5. **Document**: Record in incident log

### 4. Continuous Improvement

- **Regular Review**: Weekly review of alert patterns
- **Threshold Optimization**: Monthly calibration based on data
- **False Positive Analysis**: Track and reduce false alerts
- **Team Training**: Ensure team knows how to respond
- **Automated Actions**: Gradually automate responses for known issues

### 5. Integration with CI/CD

```python
# Example: Fail CI/CD pipeline on critical alerts
def check_model_quality_gate(alerting_system):
    """Quality gate for deployment pipeline"""
    critical_count = sum(1 for a in alerting_system.alerts 
                        if a.level == AlertLevel.CRITICAL)
    
    if critical_count > 0:
        print("❌ DEPLOYMENT BLOCKED: Critical alerts detected")
        sys.exit(1)  # Fail the pipeline
    
    warning_count = sum(1 for a in alerting_system.alerts 
                       if a.level == AlertLevel.WARNING)
    
    if warning_count > 2:
        print("⚠️  WARNING: Multiple alerts - manual approval required")
        # Require manual approval before deployment
    
    print("✅ Quality gate passed")
```

## Monitoring the Monitoring System

### Health Checks

```python
def monitoring_system_health_check(alerting_system):
    """Verify the alerting system is functioning"""
    checks = {
        'alerts_file_exists': os.path.exists('alerts_report.json'),
        'log_file_exists': os.path.exists('model_monitoring_alerts.log'),
        'alerting_system_initialized': alerting_system is not None,
        'thresholds_configured': alerting_system.thresholds is not None
    }
    
    if all(checks.values()):
        logger.info("✅ Monitoring system health check passed")
        return True
    else:
        logger.error(f"❌ Monitoring system health check failed: {checks}")
        return False
```

## Troubleshooting

### Alert Not Triggering

1. **Check threshold configuration**: Verify thresholds are not too relaxed
2. **Verify data quality**: Ensure reference and current data are valid
3. **Check alert logic**: Review the specific check function
4. **Test with synthetic data**: Create known drift to verify detection

### Too Many False Positives

1. **Analyze historical patterns**: Review past alerts
2. **Adjust thresholds**: Make less sensitive
3. **Add contextual rules**: Consider time of day, seasonality
4. **Implement cooldown**: Prevent alert spam

### Missing Alerts

1. **Review log files**: Check for errors in alert generation
2. **Verify notification delivery**: Test email/Slack/PagerDuty connections
3. **Check system resources**: Ensure monitoring system has resources
4. **Test alert paths**: Run end-to-end tests

---

## Support

For questions or issues with the alerting system:
- 📧 Email: ml-platform@company.com
- 📚 Documentation: Internal wiki
- 🐛 Issues: GitHub Issues
- 💬 Chat: #ml-monitoring Slack channel

**Last Updated**: December 2025  
**Version**: 2.0.0
