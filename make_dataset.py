import os
from src.build_dataset import build_alpha_dataset

def main():
    os.makedirs("results", exist_ok=True)
    df = build_alpha_dataset(
        n_samples=1200,
        noise_sigmas=(0.01, 0.03, 0.05, 0.08, 0.10),
        seed=42,
        out_csv="results/alpha_dataset.csv",
    )
    print("Saved:", "results/alpha_dataset.csv")
    print(df.head())

if __name__ == "__main__":
    main()
