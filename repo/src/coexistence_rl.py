"""
Section V -- Adaptive Coexistence Framework via Cognitive Spectrum Sharing
=============================================================================

Implements a simplified simulation environment and tabular Q-learning
agent for the cognitive coexistence framework described in the paper:

    maximize   sum_k log2(1 + SINR_k)
    subject to I_incumbent <= I_th

An incumbent (e.g. a radiolocation radar or fixed-service receiver)
alternates between active and inactive periods (a two-state Markov
chain, i.e. an intermittent duty cycle). A base-station agent senses
the incumbent's state (with sensing noise) and selects a transmit
power level each time step.

Two policies are compared, matching the discussion in Section V-A/V-B
of the paper:

  * StaticSeparationPolicy -- the conventional fixed, worst-case
    separation-distance approach: always transmits at the maximum power
    level that keeps interference below the protection threshold under
    the *worst-case* assumption that the incumbent is always active.
    This is conservative and never adapts to sensed activity.

  * QLearningCoexistenceAgent -- the proposed cognitive policy: learns,
    from sensed incumbent state and observed reward/violations, when it
    is safe to transmit at higher power and when it should back off.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Environment: intermittent incumbent + shared channel
# --------------------------------------------------------------------------
class CoexistenceEnv:
    def __init__(self,
                 n_power_levels: int = 6,
                 p_max: float = 1.0,
                 g_user: float = 1.0,
                 g_incumbent: float = 0.4,
                 noise_power: float = 0.1,
                 interference_threshold: float = 0.1,
                 p_active_to_active: float = 0.85,
                 p_inactive_to_active: float = 0.15,
                 sensing_error_prob: float = 0.10,
                 violation_penalty: float = 5.0,
                 seed: int | None = None):
        """
        g_user        : channel gain from BS to its own served user
        g_incumbent   : channel gain from BS to the protected incumbent
                        receiver (coupling loss)
        p_active_to_active / p_inactive_to_active:
                        two-state Markov chain transition probabilities
                        governing the incumbent's intermittent activity
        sensing_error_prob:
                        probability that the BS's sensed incumbent state
                        differs from the true state (imperfect sensing)
        """
        self.power_levels = np.linspace(0.0, p_max, n_power_levels)
        self.g_user = g_user
        self.g_incumbent = g_incumbent
        self.noise_power = noise_power
        self.i_th = interference_threshold
        self.p_aa = p_active_to_active
        self.p_ia = p_inactive_to_active
        self.sensing_error_prob = sensing_error_prob
        self.violation_penalty = violation_penalty
        self.rng = np.random.default_rng(seed)

        self.incumbent_active = False

    def reset(self):
        self.incumbent_active = bool(self.rng.integers(0, 2))
        return self._sense()

    def _sense(self) -> int:
        true_state = int(self.incumbent_active)
        if self.rng.random() < self.sensing_error_prob:
            return 1 - true_state
        return true_state

    def _advance_incumbent(self):
        if self.incumbent_active:
            self.incumbent_active = self.rng.random() < self.p_aa
        else:
            self.incumbent_active = self.rng.random() < self.p_ia

    def step(self, action_idx: int):
        """
        action_idx indexes into self.power_levels.
        Returns (next_sensed_state, reward, info_dict).
        """
        p = self.power_levels[action_idx]

        throughput = np.log2(1 + (p * self.g_user) / self.noise_power)

        interference_at_incumbent = p * self.g_incumbent
        violated = self.incumbent_active and (interference_at_incumbent > self.i_th)

        reward = throughput - (self.violation_penalty if violated else 0.0)

        self._advance_incumbent()
        next_state = self._sense()

        info = {
            "throughput": throughput,
            "violated": violated,
            "power": p,
            "incumbent_active_true": self.incumbent_active,
        }
        return next_state, reward, info

    @property
    def n_actions(self) -> int:
        return len(self.power_levels)

    @property
    def n_states(self) -> int:
        return 2  # sensed incumbent state: {inactive, active}

    def max_safe_power_worst_case(self) -> float:
        """Highest power level that satisfies the interference constraint
        even if the incumbent is (worst-case) always active -- this is
        what a static separation-distance rule would use."""
        safe_levels = [p for p in self.power_levels if p * self.g_incumbent <= self.i_th]
        return max(safe_levels) if safe_levels else 0.0


# --------------------------------------------------------------------------
# Baseline: static, worst-case separation-distance policy
# --------------------------------------------------------------------------
class StaticSeparationPolicy:
    """Always transmits at the highest power that is safe under the
    worst-case (always-active) incumbent assumption -- mirrors the fixed
    separation-distance rules described in Section V-A of the paper."""

    def __init__(self, env: CoexistenceEnv):
        p_safe = env.max_safe_power_worst_case()
        self.action_idx = int(np.argmin(np.abs(env.power_levels - p_safe)))

    def act(self, state: int) -> int:
        return self.action_idx

    def update(self, *args, **kwargs):
        pass  # no learning


# --------------------------------------------------------------------------
# Proposed: tabular Q-learning cognitive coexistence agent
# --------------------------------------------------------------------------
class QLearningCoexistenceAgent:
    def __init__(self, n_states: int, n_actions: int,
                 alpha: float = 0.15, gamma: float = 0.9,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                 epsilon_decay_steps: int = 5000, seed: int | None = None):
        self.Q = np.zeros((n_states, n_actions))
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = epsilon_start
        self.eps_end = epsilon_end
        self.eps_decay_steps = epsilon_decay_steps
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def _epsilon(self) -> float:
        frac = min(1.0, self.t / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state: int) -> int:
        self.t += 1
        if self.rng.random() < self._epsilon():
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, state: int, action: int, reward: float, next_state: int):
        best_next = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error


# --------------------------------------------------------------------------
# Simulation driver
# --------------------------------------------------------------------------
def run_policy(env: CoexistenceEnv, policy, n_steps: int, learn: bool = False):
    state = env.reset()
    throughputs = np.zeros(n_steps)
    violations = np.zeros(n_steps, dtype=bool)

    for t in range(n_steps):
        action = policy.act(state)
        next_state, reward, info = env.step(action)
        if learn:
            policy.update(state, action, reward, next_state)
        throughputs[t] = info["throughput"]
        violations[t] = info["violated"]
        state = next_state

    return {"throughput": throughputs, "violated": violations}


def compare_policies(n_steps: int = 20000, n_eval_steps: int = 10000, seed: int = 0) -> dict:
    """
    Trains the Q-learning cognitive policy for `n_steps`, then evaluates
    the learned (greedy) policy for a further `n_eval_steps` with
    exploration disabled and learning turned off, so that reported
    statistics reflect the converged policy rather than the exploration
    process. The static separation-distance baseline is evaluated over
    the same number of steps as the RL evaluation phase for a fair
    comparison, matching the discussion in Section VI.
    """
    # --- train the cognitive policy ---
    env_rl_train = CoexistenceEnv(seed=seed)
    rl_agent = QLearningCoexistenceAgent(
        n_states=env_rl_train.n_states, n_actions=env_rl_train.n_actions,
        epsilon_decay_steps=int(0.6 * n_steps), epsilon_end=0.02, seed=seed,
    )
    train_results = run_policy(env_rl_train, rl_agent, n_steps, learn=True)

    # --- evaluate the learned (greedy) policy on a fresh environment ---
    env_rl_eval = CoexistenceEnv(seed=seed + 1)
    rl_agent.eps_start = 0.0
    rl_agent.eps_end = 0.0
    rl_agent.eps_decay_steps = 1
    rl_eval_results = run_policy(env_rl_eval, rl_agent, n_eval_steps, learn=False)

    # --- evaluate the static baseline on an equivalent environment ---
    env_static = CoexistenceEnv(seed=seed + 1)
    static_policy = StaticSeparationPolicy(env_static)
    static_results = run_policy(env_static, static_policy, n_eval_steps, learn=False)

    def summarize(res):
        return {
            "mean_throughput": float(np.mean(res["throughput"])),
            "violation_rate": float(np.mean(res["violated"])),
        }

    return {
        "static": summarize(static_results),
        "rl": summarize(rl_eval_results),
        "static_series": static_results,
        "rl_series": rl_eval_results,
        "rl_train_series": train_results,
        "q_table": rl_agent.Q,
    }
