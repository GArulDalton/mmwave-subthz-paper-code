"""
Reproduces the Section III illustration: trains the neural-network
large-scale parameter predictor on synthetic "ray-tracing" data, reports
prediction accuracy on held-out data, and plots predicted vs. true
delay spread / angular spread / K-factor, plus one example generated
channel's power-angle-delay profile.

Run:
    python -m experiments.run_channel_model_experiment
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel_model import (
    train_test_predictor, TARGET_COLS, generate_channel_matrix,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Training neural-network large-scale parameter predictor ...")
    predictor, train_df, test_df = train_test_predictor(n_samples=4000, seed=0)
    pred_df = predictor.predict(test_df)

    print("\nHeld-out prediction error (mean absolute error):")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, TARGET_COLS):
        true_vals = test_df[col].values
        pred_vals = pred_df[col].values
        mae = np.mean(np.abs(true_vals - pred_vals))
        print(f"  {col:20s}: MAE = {mae:.3f}")

        ax.scatter(true_vals, pred_vals, s=8, alpha=0.4)
        lims = [min(true_vals.min(), pred_vals.min()), max(true_vals.max(), pred_vals.max())]
        ax.plot(lims, lims, "r--", linewidth=1)
        ax.set_xlabel(f"True {col}")
        ax.set_ylabel(f"NN-predicted {col}")
        ax.set_title(f"{col}\nMAE={mae:.2f}")

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "channel_model_prediction_accuracy.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved figure: {out_path}")

    # Generate one example channel realization using NN-predicted params
    # for a specific scenario, and inspect its cluster delay/angle spread.
    example = test_df.iloc[[0]]
    example_pred = predictor.predict(example).iloc[0]
    print("\nExample environment:", example.iloc[0].to_dict())
    print("NN-predicted large-scale params:", example_pred.to_dict())

    realization = generate_channel_matrix(
        delay_spread_ns=example_pred["delay_spread_ns"],
        angular_spread_deg=example_pred["angular_spread_deg"],
        k_factor_db=example_pred["k_factor_db"],
        n_tx=32, n_rx=1, seed=1,
    )

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.stem(realization["cluster_delays_ns"], realization["cluster_centers_aod_deg"])
    ax2.set_xlabel("Cluster excess delay (ns)")
    ax2.set_ylabel("Cluster AoD (deg)")
    ax2.set_title("Example GSCM cluster delay/angle structure")
    fig2.tight_layout()
    out_path2 = os.path.join(RESULTS_DIR, "channel_model_example_clusters.png")
    fig2.savefig(out_path2, dpi=150)
    print(f"Saved figure: {out_path2}")


if __name__ == "__main__":
    main()
