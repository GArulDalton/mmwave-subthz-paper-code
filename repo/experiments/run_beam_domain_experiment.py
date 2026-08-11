"""
Reproduces the Section IV / Section VI illustration: sweeps the
beam-domain compression ratio and plots the resulting trade-off between
achieved sum rate and per-drop wall-clock evaluation time, relative to
the full-dimension baseline.

Run:
    python -m experiments.run_beam_domain_experiment
"""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.beam_domain_reduction import run_complexity_accuracy_sweep

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Running beam-domain complexity/accuracy sweep "
          "(this evaluates several hundred Monte Carlo drops per point) ...")
    results = run_complexity_accuracy_sweep(
        n_tx=256, n_users=16, n_drops=300,
        beam_fractions=(0.05, 0.1, 0.2, 0.35, 0.5, 1.0),
        seed=0,
    )
    df = pd.DataFrame(results)
    df["speedup_vs_full"] = df["mean_time_s"].iloc[-1] / df["mean_time_s"]
    df["rate_retained_pct"] = 100.0 * df["mean_sum_rate"] / df["mean_sum_rate"].iloc[-1]

    csv_path = os.path.join(RESULTS_DIR, "beam_domain_sweep.csv")
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved table: {csv_path}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(df["beam_fraction"], df["mean_sum_rate"], marker="o")
    ax1.set_xlabel("Fraction of beams retained")
    ax1.set_ylabel("Mean sum rate (bits/s/Hz)")
    ax1.set_title("Achieved sum rate vs. beam-domain compression")
    ax1.grid(True, alpha=0.3)

    ax2.plot(df["beam_fraction"], df["speedup_vs_full"], marker="o", color="tab:orange")
    ax2.set_xlabel("Fraction of beams retained")
    ax2.set_ylabel("Speedup vs. full-dimension baseline (x)")
    ax2.set_title("Evaluation-time speedup vs. beam-domain compression")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "beam_domain_tradeoff.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
