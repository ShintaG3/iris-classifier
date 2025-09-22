# Iris Classifier

A machine learning project for classifying iris flowers using the famous Iris dataset from scikit-learn.

## Project Structure

```
iris-classifier/
├── data/                    # (empty – Iris is loaded from scikit-learn)
├── notebooks/
│   └── iris_model.ipynb    # Interactive walk-through notebook
├── src/
│   └── train.py           # Reproducible CLI script
├── tests/
│   └── test_train.py      # Basic pytest tests
├── outputs/               # Created automatically (model & figures)
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Features

- **Interactive Notebook**: Jupyter notebook with step-by-step analysis and visualization
- **CLI Training Script**: Reproducible command-line interface for model training
- **Automated Testing**: pytest-based test suite
- **Visualization**: Feature importance plots and confusion matrices
- **Model Persistence**: Save and load trained models

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd iris-classifier
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Interactive Notebook

Open the Jupyter notebook for an interactive walkthrough:

```bash
jupyter notebook notebooks/iris_model.ipynb
```

### CLI Training Script

Train a model using the command-line interface:

```bash
python src/train.py
```

#### CLI Options

- `--output-dir`: Output directory for model and plots (default: outputs)
- `--n-estimators`: Number of trees in Random Forest (default: 100)
- `--test-size`: Test set size fraction (default: 0.2)
- `--random-state`: Random state for reproducibility (default: 42)
- `--model-name`: Name of the saved model file (default: iris_model.pkl)

#### Example Usage

```bash
# Basic usage
python src/train.py

# Custom parameters
python src/train.py --n-estimators 200 --test-size 0.3 --output-dir my_outputs

# Help
python src/train.py --help
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest tests/ --cov=src
```

## Model Performance

The Random Forest classifier typically achieves >95% accuracy on the Iris dataset. The model outputs include:

- **Confusion Matrix**: Visual representation of classification performance
- **Feature Importance**: Ranking of input features by importance
- **Classification Report**: Precision, recall, and F1-score for each class

## Output Files

After training, the following files are generated in the `outputs/` directory:

- `iris_model.pkl`: Trained model (pickle format)
- `confusion_matrix.png`: Confusion matrix visualization
- `feature_importance.png`: Feature importance plot
- `feature_importance.csv`: Feature importance values

## Dataset

The Iris dataset consists of:
- **150 samples** of iris flowers
- **4 features**: sepal length, sepal width, petal length, petal width
- **3 classes**: Iris setosa, Iris versicolor, Iris virginica

## Requirements

- Python 3.7+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- joblib
- pytest (for testing)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.