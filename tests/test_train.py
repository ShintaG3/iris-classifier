"""
Basic pytest tests for the train.py module.
"""

import os
import tempfile
import shutil
from unittest.mock import patch
import pytest
import numpy as np
import joblib
from sklearn.datasets import load_iris

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from train import (
    load_data,
    train_model,
    evaluate_model,
    plot_feature_importance,
    save_model,
    create_output_dir
)


class TestLoadData:
    def test_load_data_returns_correct_shapes(self):
        X, y, feature_names, target_names = load_data()

        assert X.shape == (150, 4), "X should have shape (150, 4)"
        assert y.shape == (150,), "y should have shape (150,)"
        assert len(feature_names) == 4, "Should have 4 feature names"
        assert len(target_names) == 3, "Should have 3 target names"

    def test_load_data_returns_correct_types(self):
        X, y, feature_names, target_names = load_data()

        assert isinstance(X, np.ndarray), "X should be numpy array"
        assert isinstance(y, np.ndarray), "y should be numpy array"
        assert isinstance(feature_names, list), "feature_names should be list"
        assert isinstance(target_names, list), "target_names should be list"


class TestTrainModel:
    def test_train_model_returns_fitted_model(self):
        X, y, _, _ = load_data()
        X_train, y_train = X[:100], y[:100]

        model = train_model(X_train, y_train)

        assert hasattr(model, 'predict'), "Model should have predict method"
        assert hasattr(model, 'feature_importances_'), "Model should have feature_importances_"

    def test_train_model_with_custom_parameters(self):
        X, y, _, _ = load_data()
        X_train, y_train = X[:100], y[:100]

        model = train_model(X_train, y_train, n_estimators=50, random_state=123)

        assert model.n_estimators == 50, "Model should have correct n_estimators"
        assert model.random_state == 123, "Model should have correct random_state"


class TestEvaluateModel:
    def test_evaluate_model_returns_accuracy(self):
        X, y, _, target_names = load_data()
        X_train, X_test = X[:100], X[100:]
        y_train, y_test = y[:100], y[100:]

        model = train_model(X_train, y_train)

        with tempfile.TemporaryDirectory() as temp_dir:
            accuracy = evaluate_model(model, X_test, y_test, target_names, temp_dir)

            assert isinstance(accuracy, float), "Accuracy should be float"
            assert 0 <= accuracy <= 1, "Accuracy should be between 0 and 1"

            # Check if confusion matrix plot was saved
            assert os.path.exists(os.path.join(temp_dir, 'confusion_matrix.png'))


class TestPlotFeatureImportance:
    def test_plot_feature_importance_creates_files(self):
        X, y, feature_names, _ = load_data()
        X_train, y_train = X[:100], y[:100]

        model = train_model(X_train, y_train)

        with tempfile.TemporaryDirectory() as temp_dir:
            plot_feature_importance(model, feature_names, temp_dir)

            # Check if files were created
            assert os.path.exists(os.path.join(temp_dir, 'feature_importance.png'))
            assert os.path.exists(os.path.join(temp_dir, 'feature_importance.csv'))


class TestSaveModel:
    def test_save_model_creates_file(self):
        X, y, _, _ = load_data()
        X_train, y_train = X[:100], y[:100]

        model = train_model(X_train, y_train)

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = save_model(model, temp_dir, 'test_model.pkl')

            assert os.path.exists(model_path), "Model file should be created"

            # Test that saved model can be loaded and used
            loaded_model = joblib.load(model_path)
            predictions = loaded_model.predict(X[:5])
            assert len(predictions) == 5, "Loaded model should make predictions"


class TestCreateOutputDir:
    def test_create_output_dir_creates_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            test_dir = os.path.join(temp_dir, 'test_output')

            create_output_dir(test_dir)

            assert os.path.exists(test_dir), "Output directory should be created"
            assert os.path.isdir(test_dir), "Created path should be a directory"

    def test_create_output_dir_handles_existing_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Directory already exists, should not raise error
            create_output_dir(temp_dir)
            assert os.path.exists(temp_dir)


class TestIntegration:
    def test_full_training_pipeline(self):
        """Test the complete training pipeline."""
        X, y, feature_names, target_names = load_data()

        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        with tempfile.TemporaryDirectory() as temp_dir:
            # Train model
            model = train_model(X_train, y_train)

            # Evaluate model
            accuracy = evaluate_model(model, X_test, y_test, target_names, temp_dir)

            # Plot feature importance
            plot_feature_importance(model, feature_names, temp_dir)

            # Save model
            model_path = save_model(model, temp_dir)

            # Verify all outputs exist
            assert os.path.exists(os.path.join(temp_dir, 'confusion_matrix.png'))
            assert os.path.exists(os.path.join(temp_dir, 'feature_importance.png'))
            assert os.path.exists(os.path.join(temp_dir, 'feature_importance.csv'))
            assert os.path.exists(model_path)

            # Verify accuracy is reasonable
            assert accuracy > 0.7, "Model should achieve reasonable accuracy"


if __name__ == "__main__":
    pytest.main([__file__])