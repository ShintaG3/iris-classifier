#!/usr/bin/env python3
"""
Train a Decision Tree on the Iris dataset, mirroring the
flow used in notebooks/iris_model.ipynb. Usage example:

  python src/train.py --test-size 0.2 --random-state 42
"""

import argparse
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Decision Tree on Iris dataset")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proportion for test split")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("outputs") / "decision_tree_model.pkl",
        help="Path to save the trained model (.pkl)",
    )
    args = parser.parse_args()

    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    print("Loaded Iris dataset")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Classes: {list(target_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    model = DecisionTreeClassifier(random_state=args.random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Print metrics
    print(f"\nAccuracy: {acc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Save confusion matrix figure to outputs/confusion_matrix.png
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    fig_path = out_dir / "confusion_matrix.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nSaved confusion-matrix figure to: {fig_path}")

    # Save trained model
    model_path: Path = args.model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved trained model to: {model_path}")


if __name__ == "__main__":
    main()
