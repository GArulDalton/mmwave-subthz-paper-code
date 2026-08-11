"""
Reproduces the Section V / Section VI illustration: compares the static,
worst-case separation-distance policy against the proposed Q-learning
cognitive coexistence policy on a shared simulated environment with an
intermittent incumbent, reporting mean throughput and interference
protection-threshold violation rate for both.

Run:
    python -m experiments.run_coexistence_experiment
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.coexistence_rl import compare_policies

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def moving_average(x, window=200):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Running static vs. cognitive (Q-learning) coexistence comparison ...")
    results = compare_policies(n_steps=40000, n_eval_steps=10000, seed=0)

    print("\nStatic separation-distance policy:")
    print(f"  mean throughput   = {results['static']['mean_throughput']:.3f} bits/s/Hz")
    print(f"  violation rate    = {results['static']['violation_rate']*100:.2f}%")

    print("\nProposed cognitive (Q-learning) policy:")
    print(f"  mean throughput   = {results['rl']['mean_throughput']:.3f} bits/s/Hz")
    print(f"  violation rate    = {results['rl']['violation_rate']*100:.2f}%")

    gain_pct = 100.0 * (results["rl"]["mean_throughput"] - results["static"]["mean_throughput"]) \
        / max(results["static"]["mean_throughput"], 1e-9)
    print(f"\nThroughput gain of cognitive policy over static baseline: {gain_pct:.1f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    rl_train_ma = moving_average(results["rl_train_series"]["throughput"], window=500)
    ax1.plot(rl_train_ma, label="Cognitive (Q-learning), training", color="tab:orange", alpha=0.85)
    ax1.axhline(results["static"]["mean_throughput"], color="tab:blue", linestyle="--",
                label="Static separation-distance (converged)")
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Throughput (500-step moving avg, bits/s/Hz)")
    ax1.set_title("Cognitive policy learning curve vs. static baseline")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    labels = ["Static\nseparation-distance", "Cognitive\n(Q-learning)"]
    throughputs = [results["static"]["mean_throughput"], results["rl"]["mean_throughput"]]
    violations = [results["static"]["violation_rate"] * 100, results["rl"]["violation_rate"] * 100]

    x = np.arange(2)
    ax2.bar(x - 0.2, throughputs, width=0.4, label="Mean throughput (bits/s/Hz)")
    ax2b = ax2.twinx()
    ax2b.bar(x + 0.2, violations, width=0.4, color="tab:red", alpha=0.7, label="Violation rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Mean throughput (bits/s/Hz)")
    ax2b.set_ylabel("Interference violation rate (%)")
    ax2.set_title("Throughput vs. protection-threshold violations")

    fig.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "coexistence_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved figure: {out_path}")


if __name__ == "__main__":
    main()
