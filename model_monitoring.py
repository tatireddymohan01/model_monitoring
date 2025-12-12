"""
Simple Classification Model with Evidently AI Monitoring

This script demonstrates:
- Training a Random Forest classification model
- Monitoring with Evidently AI metrics:
  * DataDriftPreset - Detects distribution changes in input features
  * DataSummaryPreset - Monitors data quality (missing values, duplicates, etc.)
  * ClassificationPreset - Tracks classification performance metrics

The script simulates a production scenario where data drift occurs and 
generates an interactive HTML report showing all monitoring metrics.
"""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Optional
from enum import Enum

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from evidently import Report, BinaryClassification, Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataSummaryPreset, ClassificationPreset
from evidently.metrics import (
    ValueDrift,
    DriftedColumnsCount,
    DatasetMissingValueCount
)
from evidently.metrics.classification import (
    ClassificationQualityMetric,
    ClassificationConfusionMatrix,
    ClassificationQualityByLabel
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('model_monitoring_alerts.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    """Alert severity levels"""
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"
    HEALTHY = "HEALTHY"


@dataclass
class AlertThresholds:
    """Configuration for alert thresholds"""
    # Drift thresholds
    prediction_drift_warning: float = 0.10  # 10% drift triggers warning
    prediction_drift_critical: float = 0.20  # 20% drift triggers critical alert
    target_drift_warning: float = 0.15
    target_drift_critical: float = 0.30
    feature_drift_warning: float = 0.15
    feature_drift_critical: float = 0.25
    
    # Performance thresholds
    accuracy_drop_warning: float = 5.0  # 5% accuracy drop triggers warning
    accuracy_drop_critical: float = 10.0  # 10% accuracy drop triggers critical
    
    # Data quality thresholds
    missing_values_warning: float = 0.05  # 5% missing values
    missing_values_critical: float = 0.10  # 10% missing values
    
    # Number of drifted features threshold
    drifted_features_warning: int = 3
    drifted_features_critical: int = 5


@dataclass
class Alert:
    """Alert message structure"""
    timestamp: str
    level: AlertLevel
    metric: str
    message: str
    value: float
    threshold: float
    
    def to_dict(self):
        return {
            'timestamp': self.timestamp,
            'level': self.level.value,
            'metric': self.metric,
            'message': self.message,
            'value': self.value,
            'threshold': self.threshold
        }


class AlertingSystem:
    """System for monitoring and alerting on model drift"""
    
    def __init__(self, thresholds: Optional[AlertThresholds] = None):
        self.thresholds = thresholds or AlertThresholds()
        self.alerts: List[Alert] = []
        
    def check_prediction_drift(self, ref_pred, curr_pred) -> Optional[Alert]:
        """Check for prediction drift"""
        ref_mean = np.mean(ref_pred)
        curr_mean = np.mean(curr_pred)
        drift = abs(curr_mean - ref_mean) / (ref_mean + 1e-10)
        
        if drift >= self.thresholds.prediction_drift_critical:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.CRITICAL,
                metric="Prediction Drift",
                message=f"CRITICAL: Prediction drift ({drift*100:.2f}%) exceeds critical threshold",
                value=drift,
                threshold=self.thresholds.prediction_drift_critical
            )
        elif drift >= self.thresholds.prediction_drift_warning:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.WARNING,
                metric="Prediction Drift",
                message=f"WARNING: Prediction drift ({drift*100:.2f}%) exceeds warning threshold",
                value=drift,
                threshold=self.thresholds.prediction_drift_warning
            )
        return None
    
    def check_target_drift(self, ref_target, curr_target) -> Optional[Alert]:
        """Check for target distribution drift"""
        ref_dist = pd.Series(ref_target).value_counts(normalize=True).sort_index()
        curr_dist = pd.Series(curr_target).value_counts(normalize=True).sort_index()
        
        # Calculate distribution difference (Total Variation Distance)
        drift = 0.5 * sum(abs(ref_dist.get(i, 0) - curr_dist.get(i, 0)) for i in set(ref_dist.index) | set(curr_dist.index))
        
        if drift >= self.thresholds.target_drift_critical:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.CRITICAL,
                metric="Target Drift",
                message=f"CRITICAL: Target distribution drift ({drift*100:.2f}%) exceeds critical threshold",
                value=drift,
                threshold=self.thresholds.target_drift_critical
            )
        elif drift >= self.thresholds.target_drift_warning:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.WARNING,
                metric="Target Drift",
                message=f"WARNING: Target distribution drift ({drift*100:.2f}%) exceeds warning threshold",
                value=drift,
                threshold=self.thresholds.target_drift_warning
            )
        return None
    
    def check_performance_degradation(self, ref_target, curr_target, ref_pred, curr_pred) -> Optional[Alert]:
        """Check for model performance degradation"""
        ref_accuracy = accuracy_score(ref_target, ref_pred)
        curr_accuracy = accuracy_score(curr_target, curr_pred)
        accuracy_change = ((curr_accuracy - ref_accuracy) / ref_accuracy) * 100
        
        if accuracy_change < -self.thresholds.accuracy_drop_critical:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.CRITICAL,
                metric="Performance Degradation",
                message=f"CRITICAL: Accuracy dropped by {abs(accuracy_change):.2f}% (from {ref_accuracy*100:.2f}% to {curr_accuracy*100:.2f}%)",
                value=abs(accuracy_change),
                threshold=self.thresholds.accuracy_drop_critical
            )
        elif accuracy_change < -self.thresholds.accuracy_drop_warning:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.WARNING,
                metric="Performance Degradation",
                message=f"WARNING: Accuracy dropped by {abs(accuracy_change):.2f}% (from {ref_accuracy*100:.2f}% to {curr_accuracy*100:.2f}%)",
                value=abs(accuracy_change),
                threshold=self.thresholds.accuracy_drop_warning
            )
        return None
    
    def check_feature_drift(self, ref_data, curr_data) -> Optional[Alert]:
        """Check for feature-level drift across the dataset"""
        drifted_features = 0
        total_features = ref_data.shape[1]
        
        for col in ref_data.columns:
            # Simple statistical test: compare means and stds
            ref_mean = ref_data[col].mean()
            curr_mean = curr_data[col].mean()
            ref_std = ref_data[col].std()
            
            if ref_std > 0:
                drift_score = abs(curr_mean - ref_mean) / ref_std
                if drift_score > 0.5:  # Threshold for considering a feature drifted
                    drifted_features += 1
        
        if drifted_features >= self.thresholds.drifted_features_critical:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.CRITICAL,
                metric="Feature Drift",
                message=f"CRITICAL: {drifted_features} out of {total_features} features have drifted significantly",
                value=float(drifted_features),
                threshold=float(self.thresholds.drifted_features_critical)
            )
        elif drifted_features >= self.thresholds.drifted_features_warning:
            return Alert(
                timestamp=datetime.now().isoformat(),
                level=AlertLevel.WARNING,
                metric="Feature Drift",
                message=f"WARNING: {drifted_features} out of {total_features} features have drifted",
                value=float(drifted_features),
                threshold=float(self.thresholds.drifted_features_warning)
            )
        return None
    
    def run_all_checks(self, ref_data, curr_data, ref_target, curr_target, ref_pred, curr_pred):
        """Run all alert checks and collect results"""
        self.alerts.clear()
        
        # Run all checks
        checks = [
            self.check_prediction_drift(ref_pred, curr_pred),
            self.check_target_drift(ref_target, curr_target),
            self.check_performance_degradation(ref_target, curr_target, ref_pred, curr_pred),
            self.check_feature_drift(ref_data, curr_data)
        ]
        
        # Collect non-None alerts
        for alert in checks:
            if alert:
                self.alerts.append(alert)
                self._log_alert(alert)
        
        return self.alerts
    
    def _log_alert(self, alert: Alert):
        """Log alert to file and console"""
        if alert.level == AlertLevel.CRITICAL:
            logger.critical(f"{alert.metric}: {alert.message}")
        elif alert.level == AlertLevel.WARNING:
            logger.warning(f"{alert.metric}: {alert.message}")
        else:
            logger.info(f"{alert.metric}: {alert.message}")
    
    def save_alerts_report(self, filename: str = "alerts_report.json"):
        """Save alerts to JSON file"""
        alerts_dict = {
            'timestamp': datetime.now().isoformat(),
            'total_alerts': len(self.alerts),
            'critical_count': sum(1 for a in self.alerts if a.level == AlertLevel.CRITICAL),
            'warning_count': sum(1 for a in self.alerts if a.level == AlertLevel.WARNING),
            'alerts': [alert.to_dict() for alert in self.alerts]
        }
        
        with open(filename, 'w') as f:
            json.dump(alerts_dict, f, indent=2)
        
        logger.info(f"Alerts report saved to {filename}")
    
    def print_alert_summary(self):
        """Print a formatted summary of alerts"""
        if not self.alerts:
            print("\n" + "="*60)
            print("🟢 No alerts triggered - All systems healthy!")
            print("="*60)
            return
        
        print("\n" + "="*60)
        print("🚨 ALERT SUMMARY")
        print("="*60)
        
        critical_alerts = [a for a in self.alerts if a.level == AlertLevel.CRITICAL]
        warning_alerts = [a for a in self.alerts if a.level == AlertLevel.WARNING]
        
        print(f"\n📊 Total Alerts: {len(self.alerts)}")
        print(f"   🔴 Critical: {len(critical_alerts)}")
        print(f"   🟡 Warnings: {len(warning_alerts)}")
        
        if critical_alerts:
            print("\n🔴 CRITICAL ALERTS:")
            for alert in critical_alerts:
                print(f"   • {alert.message}")
        
        if warning_alerts:
            print("\n🟡 WARNING ALERTS:")
            for alert in warning_alerts:
                print(f"   • {alert.message}")
        
        print("\n" + "="*60)
        print("💡 Recommended Actions:")
        if critical_alerts:
            print("   1. Investigate root cause of critical drift immediately")
            print("   2. Consider retraining the model with recent data")
            print("   3. Review data pipeline for issues")
        if warning_alerts:
            print("   1. Monitor trends closely over next evaluation period")
            print("   2. Prepare for potential model retraining")
        print("="*60)


def generate_dataset(n_samples=1000, n_features=10, random_state=42):
    """Generate synthetic classification dataset"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=7,
        n_redundant=2,
        n_classes=2,
        random_state=random_state,
        flip_y=0.1
    )
    
    # Create feature names
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df


def train_model(X_train, y_train):
    """Train a Random Forest classifier"""
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Training completed!")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return y_pred


def create_monitoring_report(reference_data, current_data, reference_target, current_target, 
                             reference_prediction, current_prediction, 
                             alert_thresholds: Optional[AlertThresholds] = None):
    """
    Create Evidently monitoring report with comprehensive metrics and alerting:
    - DataDriftPreset: Feature distribution drift
    - DataSummaryPreset: Data quality metrics
    - ClassificationPreset: Model performance
    - Prediction Drift: Distribution of predictions
    - Target Drift: Distribution of target variable
    - Additional granular metrics for deep analysis
    - Automated alerting based on configurable thresholds
    """
    print("\n" + "="*60)
    print("Creating Enhanced Evidently Monitoring Report...")
    print("="*60)
    
    # Initialize alerting system
    alerting_system = AlertingSystem(alert_thresholds)
    
    # Prepare reference dataset
    reference_df = reference_data.copy()
    reference_df['target'] = reference_target
    reference_df['prediction'] = reference_prediction
    
    # Prepare current dataset
    current_df = current_data.copy()
    current_df['target'] = current_target
    current_df['prediction'] = current_prediction
    
    # Define the task configuration
    classification_task = BinaryClassification(target='target', prediction_labels='prediction')
    data_def = DataDefinition(classification=[classification_task])
    
    # Create Dataset objects with task definition
    reference_dataset = Dataset.from_pandas(reference_df, data_definition=data_def)
    current_dataset = Dataset.from_pandas(current_df, data_definition=data_def)
    
    # Create comprehensive report with presets and additional metrics
    report = Report(metrics=[
        # Standard Presets (include all core monitoring)
        DataDriftPreset(),        # Feature drift detection
        DataSummaryPreset(),      # Data quality metrics
        ClassificationPreset(),   # Classification performance
        
        # Additional Drift Metrics
        ValueDrift(column='prediction'),  # Prediction drift
        ValueDrift(column='target'),      # Target drift
        DriftedColumnsCount(),            # Count of drifted features
        DatasetMissingValueCount(),       # Missing values monitoring
    ])
    
    # Run the report
    print("\n📊 Running comprehensive monitoring analysis...")
    print("   ✓ Feature drift detection")
    print("   ✓ Prediction drift analysis")
    print("   ✓ Target drift detection")
    print("   ✓ Data quality assessment")
    print("   ✓ Classification performance metrics")
    
    snapshot = report.run(
        reference_data=reference_dataset,
        current_data=current_dataset
    )
    
    # Save reports in multiple formats
    snapshot.save_html("model_monitoring_report.html")
    snapshot.save_json("model_monitoring_report.json")
    print("\n✓ Enhanced report saved as 'model_monitoring_report.html'")
    print("✓ JSON report saved as 'model_monitoring_report.json' (for programmatic access)")
    
    # Run alerting checks
    print("\n" + "="*60)
    print("🔍 Running Alert Detection System...")
    print("="*60)
    
    alerts = alerting_system.run_all_checks(
        reference_df, current_df, 
        reference_target, current_target,
        reference_prediction, current_prediction
    )
    
    # Save alerts report
    alerting_system.save_alerts_report("alerts_report.json")
    
    # Print alert summary
    alerting_system.print_alert_summary()
    
    # Print detailed monitoring summary
    print_monitoring_summary(reference_df, current_df, reference_target, current_target, 
                            reference_prediction, current_prediction)
    
    return snapshot, alerting_system


def print_monitoring_summary(ref_data, curr_data, ref_target, curr_target, ref_pred, curr_pred):
    """Print a summary of key monitoring metrics"""
    print("\n" + "="*60)
    print("📊 MONITORING SUMMARY")
    print("="*60)
    
    # Prediction drift
    ref_pred_mean = np.mean(ref_pred)
    curr_pred_mean = np.mean(curr_pred)
    pred_drift = abs(curr_pred_mean - ref_pred_mean) / (ref_pred_mean + 1e-10)
    
    print(f"\n🔮 Prediction Drift:")
    print(f"   Reference mean prediction: {ref_pred_mean:.4f}")
    print(f"   Current mean prediction: {curr_pred_mean:.4f}")
    print(f"   Drift magnitude: {pred_drift*100:.2f}%")
    
    # Target drift (class distribution)
    ref_class_dist = pd.Series(ref_target).value_counts(normalize=True).sort_index()
    curr_class_dist = pd.Series(curr_target).value_counts(normalize=True).sort_index()
    
    print(f"\n🎯 Target Distribution:")
    print(f"   Reference - Class 0: {ref_class_dist.get(0, 0)*100:.2f}%, Class 1: {ref_class_dist.get(1, 0)*100:.2f}%")
    print(f"   Current   - Class 0: {curr_class_dist.get(0, 0)*100:.2f}%, Class 1: {curr_class_dist.get(1, 0)*100:.2f}%")
    
    # Feature drift summary
    drift_count = 0
    total_features = ref_data.shape[1]
    
    print(f"\n📈 Feature Drift Summary:")
    print(f"   Total features monitored: {total_features}")
    print(f"   Features with potential drift: Will be shown in detailed report")
    
    # Prediction accuracy comparison
    ref_accuracy = accuracy_score(ref_target, ref_pred)
    curr_accuracy = accuracy_score(curr_target, curr_pred)
    accuracy_change = ((curr_accuracy - ref_accuracy) / ref_accuracy) * 100
    
    print(f"\n✅ Performance Comparison:")
    print(f"   Reference accuracy: {ref_accuracy*100:.2f}%")
    print(f"   Current accuracy: {curr_accuracy*100:.2f}%")
    print(f"   Change: {accuracy_change:+.2f}%")
    
    # Alert status
    print(f"\n🚦 Alert Status:")
    if pred_drift > 0.2 or abs(accuracy_change) > 10:
        print("   ⚠️  WARNING: Significant drift or performance degradation detected!")
    elif pred_drift > 0.1 or abs(accuracy_change) > 5:
        print("   ⚡ CAUTION: Moderate drift or performance change detected")
    else:
        print("   ✅ HEALTHY: Model performance is stable")
    
    print("="*60)


def simulate_data_drift(X, drift_intensity=0.3):
    """Simulate data drift by adding noise to features"""
    X_drifted = X.copy()
    n_features_to_drift = int(X.shape[1] * 0.5)  # Drift 50% of features
    
    for i in range(n_features_to_drift):
        mean_shift = np.random.randn() * drift_intensity
        X_drifted[:, i] = X_drifted[:, i] + mean_shift
    
    return X_drifted


def main():
    print("="*60)
    print("Classification Model with Evidently Monitoring + Alerting")
    print("="*60)
    
    # Configure alert thresholds (customize as needed)
    thresholds = AlertThresholds(
        prediction_drift_warning=0.10,
        prediction_drift_critical=0.20,
        target_drift_warning=0.15,
        target_drift_critical=0.30,
        accuracy_drop_warning=5.0,
        accuracy_drop_critical=10.0,
        drifted_features_warning=3,
        drifted_features_critical=5
    )
    
    print("\n📋 Alert Thresholds Configured:")
    print(f"   Prediction Drift: {thresholds.prediction_drift_warning*100:.0f}% (warn), {thresholds.prediction_drift_critical*100:.0f}% (critical)")
    print(f"   Target Drift: {thresholds.target_drift_warning*100:.0f}% (warn), {thresholds.target_drift_critical*100:.0f}% (critical)")
    print(f"   Accuracy Drop: {thresholds.accuracy_drop_warning:.0f}% (warn), {thresholds.accuracy_drop_critical:.0f}% (critical)")
    print(f"   Drifted Features: {thresholds.drifted_features_warning} (warn), {thresholds.drifted_features_critical} (critical)")
    
    # Step 1: Generate dataset
    print("\n1. Generating synthetic dataset...")
    df = generate_dataset(n_samples=2000, n_features=10)
    print(f"   Dataset shape: {df.shape}")
    print(f"   Class distribution:\n{df['target'].value_counts()}")
    
    # Step 2: Split data - reference (training) and production (test + simulated drift)
    print("\n2. Splitting data...")
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    # Split: 60% reference, 20% test, 20% production (with drift)
    X_ref, X_temp, y_ref, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_test, X_prod, y_test, y_prod = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"   Reference set: {X_ref.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    print(f"   Production set: {X_prod.shape[0]} samples")
    
    # Step 3: Train model
    print("\n3. Training model...")
    model = train_model(X_ref, y_ref)
    
    # Step 4: Evaluate on test set
    print("\n4. Evaluating model on test set...")
    y_test_pred = evaluate_model(model, X_test, y_test)
    
    # Step 5: Simulate production data with drift
    print("\n5. Simulating production data with drift...")
    X_prod_drifted = simulate_data_drift(X_prod, drift_intensity=0.5)
    y_prod_pred = model.predict(X_prod_drifted)
    
    # Convert to DataFrames for Evidently
    feature_names = [f'feature_{i}' for i in range(X_ref.shape[1])]
    
    reference_df = pd.DataFrame(X_ref, columns=feature_names)
    current_df = pd.DataFrame(X_prod_drifted, columns=feature_names)
    
    reference_pred = model.predict(X_ref)
    
    # Step 6: Create monitoring report with alerting
    print("\n6. Creating monitoring report with alerting system...")
    snapshot, alerting_system = create_monitoring_report(
        reference_data=reference_df,
        current_data=current_df,
        reference_target=y_ref,
        current_target=y_prod,
        reference_prediction=reference_pred,
        current_prediction=y_prod_pred,
        alert_thresholds=thresholds
    )
    
    print("\n" + "="*60)
    print("✓ Enhanced Monitoring Complete!")
    print("="*60)
    print("\n📈 Comprehensive Metrics Included:")
    print("\n  🔍 Feature Monitoring:")
    print("     • Feature Drift Detection (all input features)")
    print("     • Statistical distribution analysis")
    print("     • Dataset-level drift score")
    print("\n  🎯 Prediction Monitoring:")
    print("     • Prediction Drift - Distribution of model outputs")
    print("     • Prediction statistics and summaries")
    print("\n  📊 Target Monitoring:")
    print("     • Target Drift - Distribution shifts in actual labels")
    print("     • Class balance changes")
    print("\n  ✅ Data Quality:")
    print("     • Missing values detection")
    print("     • Duplicate records")
    print("     • Data type consistency")
    print("\n  🎯 Classification Performance:")
    print("     • Accuracy, Precision, Recall, F1-Score")
    print("     • Confusion Matrix")
    print("     • Per-class performance metrics")
    print("     • Quality by class analysis")
    print("\n  🚨 Alerting System:")
    print("     • Automated drift detection alerts")
    print("     • Performance degradation warnings")
    print("     • Configurable thresholds")
    print("     • Alert logging and reporting")
    print("\n" + "="*60)
    print("📁 Generated Files:")
    print("   • model_monitoring_report.html - Interactive monitoring dashboard")
    print("   • model_monitoring_report.json - Machine-readable metrics")
    print("   • alerts_report.json - Alert details and history")
    print("   • model_monitoring_alerts.log - Alert activity log")
    print("\n💡 Next Steps:")
    if alerting_system.alerts:
        critical_count = sum(1 for a in alerting_system.alerts if a.level == AlertLevel.CRITICAL)
        if critical_count > 0:
            print("   ⚠️  URGENT: Address critical alerts immediately")
            print("   📞 Consider notifying the on-call team")
            print("   🔄 Plan for model retraining")
        else:
            print("   📊 Review warning alerts and monitor trends")
            print("   📈 Track metrics over next evaluation period")
    else:
        print("   ✅ Continue monitoring - system is healthy")
        print("   📅 Schedule next evaluation")
    print("="*60)


if __name__ == "__main__":
    main()
