#!/usr/bin/env python3
"""
Reproducible CLI script for training an Iris classification model.
"""

import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def load_data():
    """Load the Iris dataset from scikit-learn."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def create_output_dir(output_dir):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Train a Random Forest classifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_names, output_dir):
    """Evaluate the model and save results."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Save confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()

    return accuracy


def plot_feature_importance(model, feature_names, output_dir):
    """Plot and save feature importance."""
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance, x='importance', y='feature')
    plt.title('Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
    plt.close()

    # Save feature importance as CSV
    feature_importance.to_csv(
        os.path.join(output_dir, 'feature_importance.csv'),
        index=False
    )

    print("\nFeature Importance:")
    print(feature_importance)


def save_model(model, output_dir, model_name='iris_model.pkl'):
    """Save the trained model."""
    model_path = os.path.join(output_dir, model_name)
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description='Train Iris classification model')
    parser.add_argument('--output-dir', default='outputs',
                       help='Output directory for model and plots')
    parser.add_argument('--n-estimators', type=int, default=100,
                       help='Number of trees in Random Forest')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size (0.0-1.0)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility')
    parser.add_argument('--model-name', default='iris_model.pkl',
                       help='Name of the saved model file')

    args = parser.parse_args()

    print("Loading Iris dataset...")
    X, y, feature_names, target_names = load_data()
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {list(feature_names)}")
    print(f"Target classes: {list(target_names)}")

    print(f"\nSplitting data (test_size={args.test_size})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")

    print(f"\nTraining Random Forest (n_estimators={args.n_estimators})...")
    model = train_model(X_train, y_train, args.n_estimators, args.random_state)

    print("\nCreating output directory...")
    create_output_dir(args.output_dir)

    print("\nEvaluating model...")
    accuracy = evaluate_model(model, X_test, y_test, target_names, args.output_dir)

    print("\nGenerating feature importance plot...")
    plot_feature_importance(model, feature_names, args.output_dir)

    print("\nSaving model...")
    model_path = save_model(model, args.output_dir, args.model_name)

    print(f"\nTraining complete! Final accuracy: {accuracy:.4f}")
    print(f"All outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()