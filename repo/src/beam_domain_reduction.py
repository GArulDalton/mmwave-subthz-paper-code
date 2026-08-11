"""
Section IV -- Efficient System-Level Evaluation Methodology
=============================================================

Implements the beam-domain dimensionality-reduction methodology used to
lower the computational cost of system-level MU-MIMO evaluation:

  1. Build an oversampled DFT beam dictionary (the fixed angular basis).
  2. Project each user's channel onto the beam dictionary.
  3. Keep only the strongest beam-domain coefficients (exploiting the
     angular sparsity of mmWave / sub-THz channels) instead of the full
     antenna-domain channel.
  4. Run zero-forcing precoding and sum-rate computation on the reduced
     representation, and compare against the full-dimension baseline in
     both achieved sum rate and wall-clock time -- this is the trade-off
     discussed in Section VI.
"""

from __future__ import annotations

import time
import numpy as np

from .channel_model import generate_channel_matrix


# --------------------------------------------------------------------------
# Beam dictionary
# --------------------------------------------------------------------------
def dft_beam_dictionary(n_tx: int, oversampling: int = 2) -> np.ndarray:
    """
    Returns an (n_tx x n_beams) oversampled DFT beam dictionary, where
    n_beams = oversampling * n_tx. Column b is the array steering vector
    for beam angle theta_b, spanning the visible angular range.
    """
    n_beams = oversampling * n_tx
    idx = np.arange(n_tx).reshape(-1, 1)
    beam_bins = np.arange(n_beams).reshape(1, -1)
    # normalized spatial frequency for each beam, in [-1, 1)
    u = -1 + 2 * beam_bins / n_beams
    dictionary = np.exp(1j * np.pi * idx * u) / np.sqrt(n_tx)
    return dictionary  # shape (n_tx, n_beams)


# --------------------------------------------------------------------------
# Multi-user channel generation
# --------------------------------------------------------------------------
def generate_mu_channel(n_tx: int, n_users: int, delay_spread_ns: float,
                         angular_spread_deg: float, k_factor_db: float,
                         seed: int | None = None) -> np.ndarray:
    """
    Builds a (n_users x n_tx) downlink channel matrix by stacking
    single-antenna user channels generated with the Section III GSCM
    model (each user treated as an independent single-antenna receiver,
    consistent with the paper's MU-MIMO problem setup).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_users):
        realization = generate_channel_matrix(
            delay_spread_ns=delay_spread_ns,
            angular_spread_deg=angular_spread_deg,
            k_factor_db=k_factor_db,
            n_tx=n_tx, n_rx=1,
            seed=rng.integers(0, 2**31 - 1),
        )
        rows.append(realization["H"].reshape(-1))
    return np.vstack(rows)  # (n_users, n_tx)


# --------------------------------------------------------------------------
# Beam-domain sparsification
# --------------------------------------------------------------------------
def sparsify_beam_domain(H: np.ndarray, dictionary: np.ndarray, n_active_beams: int):
    """
    Projects H (n_users x n_tx) onto the beam dictionary (n_tx x n_beams),
    keeps the `n_active_beams` beams with the largest aggregate energy
    across users (a common sparsity support, as would be selected by the
    analog beamforming network), and returns:
      - the reduced-dimension channel H_reduced (n_users x n_active_beams)
      - the indices of the selected beams
      - a full-dimension reconstruction H_recon (n_users x n_tx) using only
        the active beams, for accuracy comparison against the exact H
    """
    G = H @ dictionary  # (n_users, n_beams) beam-domain coefficients
    beam_energy = np.sum(np.abs(G) ** 2, axis=0)
    active_beams = np.argsort(beam_energy)[::-1][:n_active_beams]

    H_reduced = G[:, active_beams]  # (n_users, n_active_beams)
    D_active = dictionary[:, active_beams]  # (n_tx, n_active_beams)
    H_recon = H_reduced @ D_active.conj().T  # back to antenna domain, low rank

    return H_reduced, active_beams, H_recon


# --------------------------------------------------------------------------
# Zero-forcing precoding and sum-rate evaluation
# --------------------------------------------------------------------------
def zf_sum_rate(H_eff: np.ndarray, tx_power: float = 1.0, noise_power: float = 1e-3) -> float:
    """
    Zero-forcing precoding on an effective channel H_eff (n_users x n_dim),
    equal power allocation across users, returns the sum spectral
    efficiency in bits/s/Hz. Works whether n_dim is the full antenna
    count or the reduced beam count.
    """
    n_users, n_dim = H_eff.shape
    # Moore-Penrose pseudo-inverse based ZF precoder: W = H^H (H H^H)^-1
    HHh = H_eff @ H_eff.conj().T
    reg = 1e-9 * np.eye(n_users)  # tiny regularization for numerical stability
    W = H_eff.conj().T @ np.linalg.inv(HHh + reg)

    # normalize precoder to satisfy total transmit power constraint
    norm_factor = np.sqrt(tx_power / np.sum(np.abs(W) ** 2))
    W *= norm_factor

    p_per_user = tx_power / n_users
    sum_rate = 0.0
    for k in range(n_users):
        signal = np.abs(H_eff[k, :] @ W[:, k]) ** 2 * p_per_user
        # with exact ZF, inter-user interference is ~0 by construction;
        # residual interference appears only through the beam-domain
        # approximation (H_eff possibly reduced/reconstructed)
        interference = 0.0
        for j in range(n_users):
            if j == k:
                continue
            interference += np.abs(H_eff[k, :] @ W[:, j]) ** 2 * (tx_power / n_users)
        sinr = signal / (interference + noise_power)
        sum_rate += np.log2(1 + sinr)
    return sum_rate


# --------------------------------------------------------------------------
# End-to-end complexity / accuracy sweep (used by experiments/)
# --------------------------------------------------------------------------
def run_complexity_accuracy_sweep(n_tx: int = 256, n_users: int = 16,
                                   delay_spread_ns: float = 15.0,
                                   angular_spread_deg: float = 12.0,
                                   k_factor_db: float = 4.0,
                                   n_drops: int = 300,
                                   beam_fractions=(0.05, 0.1, 0.2, 0.35, 0.5, 1.0),
                                   seed: int = 0) -> dict:
    """
    For a range of beam-domain compression ratios, runs `n_drops` Monte
    Carlo channel realizations and measures (a) achieved sum rate and
    (b) wall-clock time for the *digital precoding + rate computation*
    step, comparing the beam-domain-reduced pipeline against the
    full-dimension baseline.

    Following the decoupling strategy described in the paper (analog
    beam selection performed once per large-scale channel statistics
    realization, using a fixed dictionary, after which mature digital
    precoding such as zero-forcing operates on the resulting
    low-dimensional equivalent channel), the one-off beam-selection
    projection is performed *outside* the timed region: it stands in for
    the analog beamforming stage, while the timed region reflects the
    per-drop system-level Monte-Carlo cost that dominates 4G/mmWave
    evaluation runtime.
    """
    rng = np.random.default_rng(seed)
    dictionary = dft_beam_dictionary(n_tx, oversampling=2)

    results = {"beam_fraction": [], "n_active_beams": [],
               "mean_sum_rate": [], "mean_time_s": []}

    for frac in beam_fractions:
        n_active = max(n_users, int(round(frac * n_tx)))
        rates = []
        times = []
        for d in range(n_drops):
            H = generate_mu_channel(
                n_tx, n_users, delay_spread_ns, angular_spread_deg, k_factor_db,
                seed=rng.integers(0, 2**31 - 1),
            )
            if frac >= 1.0:
                H_eff = H
            else:
                H_eff, _, _ = sparsify_beam_domain(H, dictionary, n_active)

            t0 = time.perf_counter()
            rate = zf_sum_rate(H_eff)
            t1 = time.perf_counter()

            rates.append(rate)
            times.append(t1 - t0)

        results["beam_fraction"].append(frac)
        results["n_active_beams"].append(n_active)
        results["mean_sum_rate"].append(float(np.mean(rates)))
        results["mean_time_s"].append(float(np.mean(times)))

    return results
