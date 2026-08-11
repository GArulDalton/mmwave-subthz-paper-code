"""
Runs all three paper-section experiments back to back and saves their
outputs (figures + CSV tables) under results/.

Usage:
    python run_all.py
"""
from experiments import run_channel_model_experiment
from experiments import run_beam_domain_experiment
from experiments import run_coexistence_experiment


def main():
    print("=" * 70)
    print("Section III -- ML-assisted sub-THz channel model")
    print("=" * 70)
    run_channel_model_experiment.main()

    print("\n" + "=" * 70)
    print("Section IV -- Beam-domain reduced-complexity evaluation")
    print("=" * 70)
    run_beam_domain_experiment.main()

    print("\n" + "=" * 70)
    print("Section V -- Cognitive spectrum coexistence")
    print("=" * 70)
    run_coexistence_experiment.main()


if __name__ == "__main__":
    main()
