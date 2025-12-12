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
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from evidently import Report, BinaryClassification, Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataSummaryPreset, ClassificationPreset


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
                             reference_prediction, current_prediction):
    """
    Create Evidently monitoring report with:
    - DataDriftMetric
    - DataQualityMetric
    - ClassificationPerformanceMetric
    """
    print("\n" + "="*60)
    print("Creating Evidently Monitoring Report...")
    print("="*60)
    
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
    
    # Create report with specific metrics/presets
    report = Report(metrics=[
        DataDriftPreset(),
        DataSummaryPreset(),
        ClassificationPreset()
    ])
    
    # Run the report
    snapshot = report.run(
        reference_data=reference_dataset,
        current_data=current_dataset
    )
    
    # Save report
    snapshot.save_html("model_monitoring_report.html")
    print("\n✓ Report saved as 'model_monitoring_report.html'")
    
    return report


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
    print("Classification Model with Evidently Monitoring")
    print("="*60)
    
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
    
    # Step 6: Create monitoring report
    print("\n6. Creating monitoring report with Evidently...")
    report = create_monitoring_report(
        reference_data=reference_df,
        current_data=current_df,
        reference_target=y_ref,
        current_target=y_prod,
        reference_prediction=reference_pred,
        current_prediction=y_prod_pred
    )
    
    print("\n" + "="*60)
    print("✓ Monitoring Complete!")
    print("="*60)
    print("\nMetrics included:")
    print("  • DataDriftMetric - Detects distribution changes in features")
    print("  • DataQualityMetric - Monitors data quality issues")
    print("  • ClassificationPerformanceMetric - Tracks model performance")
    print("\nOpen 'model_monitoring_report.html' in your browser to view results.")


if __name__ == "__main__":
    main()
