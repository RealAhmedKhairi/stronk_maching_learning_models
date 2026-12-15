import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from processor import load_data
from linearRegression import (
    train_linear_regression,
    evaluate_regression_model,
    plot_actual_vs_pred,
)


class ScratchLinearRegression:
    def __init__(self, learning_rate=0.05, n_iters=1500):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y

            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.weights + self.bias


def tune_scratch_lr(X_train, y_train, X_val, y_val):
    lr_values = [0.001, 0.01, 0.05, 0.1]
    val_scores = {}

    for lr in lr_values:
        model = ScratchLinearRegression(learning_rate=lr, n_iters=1500)
        model.fit(X_train, y_train)
        val_preds = model.predict(X_val)
        val_scores[lr] = mean_absolute_error(y_val, val_preds)

    best_lr = min(val_scores, key=val_scores.get)
    return best_lr, val_scores


def run_scratch_pipeline():
    X_train, X_val, X_test, y_train, y_val, y_test, _ = load_data()

    best_lr, val_scores = tune_scratch_lr(X_train, y_train, X_val, y_val)
    print(f"Best learning_rate on validation set: {best_lr} (Val MAE = {val_scores[best_lr]:.2f})")

    scratch_model = ScratchLinearRegression(learning_rate=best_lr, n_iters=1500)
    scratch_model.fit(X_train, y_train)

    sklearn_model = train_linear_regression(X_train, y_train)

    scratch_preds, scratch_metrics = evaluate_regression_model(scratch_model, X_test, y_test)
    _, sklearn_metrics = evaluate_regression_model(sklearn_model, X_test, y_test)

    plot_actual_vs_pred(
        y_test,
        scratch_preds,
        f"Scratch Linear Regression (lr={best_lr}): Actual vs. Predicted Charges",
        "numerical/plots/scratch_lr_actual_vs_pred.png",
    )

    comparison_df = pd.DataFrame([
        {"Model": f"NumPy Scratch Linear Regression (lr={best_lr})", **scratch_metrics},
        {"Model": "Scikit-Learn Linear Regression", **sklearn_metrics},
    ])

    print("\nScratch vs Scikit-Learn Test Set Comparison:")
    print(comparison_df.to_string(index=False))

    return scratch_model, comparison_df


if __name__ == "__main__":
    run_scratch_pipeline()
