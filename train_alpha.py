import os
import pandas as pd

from src.learn_alpha import train_eval
from src.plots_ml import plot_pred_vs_true


def main():
    os.makedirs("results/figures", exist_ok=True)

    X_test, y_test, results, models, preds = train_eval(
        csv_path="results/alpha_dataset.csv",
        seed=42,
        test_size=0.2,
    )

    # Save metrics
    metrics_df = pd.DataFrame([
        {"model": name, **m} for name, m in results.items()
    ])
    metrics_df.to_csv("results/ml_metrics.csv", index=False)
    print("Saved: results/ml_metrics.csv")
    print(metrics_df)

    # Save plots
    for name, y_pred in preds.items():
        out = f"results/figures/pred_vs_true_{name}.png"
        plot_pred_vs_true(y_test, y_pred, out, title=f"Predicting log(alpha*): {name}")
        print("Saved:", out)


if __name__ == "__main__":
    main()
