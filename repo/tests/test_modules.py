import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.channel_model import (
    path_loss_db, generate_ground_truth_dataset, LargeScaleParamPredictor,
    generate_channel_matrix,
)
from src.beam_domain_reduction import (
    dft_beam_dictionary, generate_mu_channel, sparsify_beam_domain, zf_sum_rate,
)
from src.coexistence_rl import CoexistenceEnv, StaticSeparationPolicy, QLearningCoexistenceAgent, run_policy


def test_path_loss_increases_with_distance():
    pl_near = path_loss_db(f_ghz=140.0, d_m=5.0, sigma_db=0.0)[0]
    pl_far = path_loss_db(f_ghz=140.0, d_m=100.0, sigma_db=0.0)[0]
    assert pl_far > pl_near


def test_predictor_reduces_error_vs_dummy():
    df = generate_ground_truth_dataset(n_samples=500, seed=1)
    predictor = LargeScaleParamPredictor(hidden_layer_sizes=(16,), random_state=1).fit(df)
    pred = predictor.predict(df)
    mae = np.mean(np.abs(pred["delay_spread_ns"].values - df["delay_spread_ns"].values))
    naive_mae = np.mean(np.abs(df["delay_spread_ns"].mean() - df["delay_spread_ns"].values))
    assert mae < naive_mae


def test_channel_matrix_shape_and_finite():
    realization = generate_channel_matrix(
        delay_spread_ns=20.0, angular_spread_deg=15.0, k_factor_db=5.0,
        n_tx=8, n_rx=2, seed=0,
    )
    H = realization["H"]
    assert H.shape == (2, 8)
    assert np.all(np.isfinite(H))


def test_beam_sparsification_reduces_dimension():
    n_tx = 32
    dictionary = dft_beam_dictionary(n_tx, oversampling=2)
    H = generate_mu_channel(n_tx, n_users=4, delay_spread_ns=15, angular_spread_deg=10,
                             k_factor_db=4, seed=0)
    H_reduced, active_beams, H_recon = sparsify_beam_domain(H, dictionary, n_active_beams=8)
    assert H_reduced.shape == (4, 8)
    assert H_recon.shape == H.shape
    rate_full = zf_sum_rate(H)
    rate_reduced = zf_sum_rate(H_reduced)
    assert rate_full > 0 and rate_reduced > 0


def test_coexistence_static_never_violates_worst_case_assumption():
    env = CoexistenceEnv(seed=0)
    policy = StaticSeparationPolicy(env)
    # Force the incumbent to always be active to test the worst case.
    env.incumbent_active = True
    env.p_aa = 1.0
    env.p_ia = 1.0
    results = run_policy(env, policy, n_steps=500, learn=False)
    assert results["violated"].mean() == 0.0


def test_qlearning_agent_learns_something():
    env = CoexistenceEnv(seed=0)
    agent = QLearningCoexistenceAgent(n_states=env.n_states, n_actions=env.n_actions,
                                       epsilon_decay_steps=1000, seed=0)
    run_policy(env, agent, n_steps=3000, learn=True)
    assert not np.allclose(agent.Q, 0.0)


if __name__ == "__main__":
    test_path_loss_increases_with_distance()
    test_predictor_reduces_error_vs_dummy()
    test_channel_matrix_shape_and_finite()
    test_beam_sparsification_reduces_dimension()
    test_coexistence_static_never_violates_worst_case_assumption()
    test_qlearning_agent_learns_something()
    print("All tests passed.")
