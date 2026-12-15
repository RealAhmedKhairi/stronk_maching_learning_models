import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from processor import load_data

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_linear_regression(X_train, y_train):
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    return lr_model


def evaluate_regression_model(model, X, y):
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }

    return preds, metrics


def plot_actual_vs_pred(
    y_test, y_pred, model_title, output_path
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(7, 6))
    plt.scatter(
        y_test, y_pred,
        alpha=0.65,
        edgecolors="k",
        linewidth=0.4
    )

    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        label="Ideal Fit (y_pred = y_test)"
    )

    plt.xlabel("Actual Charges")
    plt.ylabel("Predicted Charges")
    plt.title(model_title)

    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def save_model(lr_model, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)

    joblib.dump(
        lr_model,
        os.path.join(models_dir, "linear_regression_model.joblib")
    )


def run_linear_regression_pipeline():
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        _
    ) = load_data()

    lr_model = train_linear_regression(X_train, y_train)

    _, val_metrics = evaluate_regression_model(lr_model, X_val, y_val)
    print(f"Validation MAE = {val_metrics['MAE']:.2f}")

    lr_preds, lr_metrics = evaluate_regression_model(
        lr_model, X_test, y_test
    )

    plot_actual_vs_pred(
        y_test,
        lr_preds,
        "Linear Regression: Actual vs. Predicted Charges",
        "numerical/plots/linear_regression_actual_vs_pred.png"
    )

    save_model(lr_model, models_dir="models")

    summary_df = pd.DataFrame([
        {
            "Model": "Linear Regression",
            **lr_metrics
        }
    ])

    print("\nLinear Regression Test Set Evaluation Summary:")
    print(summary_df.to_string(index=False))

    return lr_model, summary_df


if __name__ == "__main__":
    run_linear_regression_pipeline()
