"""
Section III -- Machine Learning-Assisted Sub-THz Channel Model
================================================================

Implements:

  * A simplified, frequency-dependent path-loss model
        PL(f, d) [dB] = FSPL(f, d) + A_gas(f) * d + X_sigma
    (Eq. in Section III-A of the paper), including an illustrative
    atmospheric-absorption term and log-normal shadow fading.

  * A synthetic "ground truth" generator for large-scale channel
    parameters (delay spread, angular spread, Rician K-factor) that
    stands in for a full ray-tracing / measurement campaign. This is
    the data source that, in the paper, would come from ray tracing.

  * A lightweight neural-network predictor (scikit-learn MLPRegressor)
    that learns to map {frequency, distance, scenario, clutter density}
    -> {delay spread, angular spread, K-factor} directly, avoiding the
    need to re-run ray tracing for every simulated drop (Section III-B).

  * A GSCM-style cluster/sub-path generator that consumes the predicted
    (or ground-truth) large-scale parameters and produces a complex
    MIMO channel matrix, combining a deterministic LOS/specular
    component with a stochastic diffuse-scattering component.

Everything here is a compact, runnable stand-in for the full pipeline
described in the paper -- it is meant to demonstrate the *methodology*
(hybrid deterministic/stochastic structure + ML-based parameter
prediction) end to end, not to reproduce measured sub-THz statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

C = 299_792_458.0  # speed of light, m/s

SCENARIOS = ["street_canyon", "indoor_hotspot", "indoor_factory", "rural_backhaul"]
SCENARIO_TO_ID = {s: i for i, s in enumerate(SCENARIOS)}


# --------------------------------------------------------------------------
# Path loss (Section III-A)
# --------------------------------------------------------------------------
def free_space_path_loss_db(f_ghz: np.ndarray, d_m: np.ndarray) -> np.ndarray:
    """FSPL(f, d) in dB, f in GHz, d in meters."""
    f_hz = f_ghz * 1e9
    d_m = np.maximum(d_m, 1.0)
    return 20 * np.log10(4 * np.pi * d_m * f_hz / C)


def gas_absorption_coeff_db_per_m(f_ghz: np.ndarray) -> np.ndarray:
    """
    Simplified illustrative atmospheric absorption coefficient A_gas(f),
    in dB/m. Captures the qualitative shape of the oxygen absorption
    peak near 60 GHz and water-vapor peaks near 183 GHz and 325 GHz
    using a sum of Gaussian bumps on top of a slowly-growing baseline.
    This is NOT a substitute for ITU-R P.676 -- it is a lightweight,
    physically-motivated approximation sufficient for illustrating the
    modeling methodology.
    """
    f_ghz = np.asarray(f_ghz, dtype=float)
    baseline = 1e-5 * (f_ghz / 100.0) ** 1.5

    def peak(center, width, height):
        return height * np.exp(-0.5 * ((f_ghz - center) / width) ** 2)

    absorption = (
        baseline
        + peak(60, 5, 0.015)   # O2 peak
        + peak(183, 6, 0.06)   # H2O peak
        + peak(325, 8, 0.09)   # H2O peak
    )
    return absorption


def shadow_fading_db(n_samples: int, sigma_db: float = 4.0, rng: np.random.Generator = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.normal(0.0, sigma_db, size=n_samples)


def path_loss_db(f_ghz: np.ndarray, d_m: np.ndarray, sigma_db: float = 4.0,
                  rng: np.random.Generator = None) -> np.ndarray:
    """PL(f, d) = FSPL(f, d) + A_gas(f) * d + X_sigma, all in dB."""
    f_ghz = np.atleast_1d(np.asarray(f_ghz, dtype=float))
    d_m = np.atleast_1d(np.asarray(d_m, dtype=float))
    fspl = free_space_path_loss_db(f_ghz, d_m)
    a_gas = gas_absorption_coeff_db_per_m(f_ghz)
    shadow = shadow_fading_db(len(d_m), sigma_db, rng)
    return fspl + a_gas * d_m + shadow


# --------------------------------------------------------------------------
# Synthetic "ray-tracing / measurement" ground truth for large-scale params
# --------------------------------------------------------------------------
def _scenario_base_params(scenario: str):
    """Rough, illustrative base large-scale parameters per scenario."""
    table = {
        # (ds_ns_base, as_deg_base, k_factor_db_base)
        "street_canyon":   (30.0, 20.0, 3.0),
        "indoor_hotspot":  (15.0, 35.0, 6.0),
        "indoor_factory":  (25.0, 45.0, 1.0),
        "rural_backhaul":  (8.0, 5.0, 12.0),
    }
    return table[scenario]


def generate_ground_truth_dataset(n_samples: int = 4000, seed: int = 0) -> pd.DataFrame:
    """
    Synthesizes a dataset of (frequency, distance, scenario, clutter_density)
    -> (delay_spread_ns, angular_spread_deg, k_factor_db), representing what
    would otherwise be obtained from ray tracing / measurement campaigns.
    Frequencies span 90-350 GHz to cover the sub-THz range discussed in
    the paper.
    """
    rng = np.random.default_rng(seed)

    freq_ghz = rng.uniform(90, 350, n_samples)
    dist_m = rng.uniform(2, 200, n_samples)
    clutter = rng.uniform(0, 1, n_samples)  # normalized clutter density
    scenario_ids = rng.integers(0, len(SCENARIOS), n_samples)
    scenarios = np.array(SCENARIOS)[scenario_ids]

    ds = np.zeros(n_samples)
    ang = np.zeros(n_samples)
    kfac = np.zeros(n_samples)

    for i in range(n_samples):
        ds_base, as_base, k_base = _scenario_base_params(scenarios[i])
        f = freq_ghz[i]
        d = dist_m[i]
        c = clutter[i]

        # Delay spread: grows with distance and clutter, mildly shrinks
        # with frequency (narrower, more specular beams at higher freq).
        ds[i] = ds_base * (1 + 0.6 * c) * (1 + 0.01 * d) * (100.0 / f) ** 0.15
        ds[i] *= rng.lognormal(mean=0.0, sigma=0.15)

        # Angular spread: grows with clutter, shrinks with frequency
        # (more specular / sparse propagation at higher frequency).
        ang[i] = as_base * (1 + 0.8 * c) * (100.0 / f) ** 0.25
        ang[i] = np.clip(ang[i] * rng.lognormal(0.0, 0.15), 1.0, 90.0)

        # Rician K-factor: higher at higher frequency / longer range with
        # low clutter (LOS-dominated), lower with clutter/blockage.
        kfac[i] = k_base + 0.02 * f - 8.0 * c - 0.01 * d
        kfac[i] += rng.normal(0.0, 1.0)

    return pd.DataFrame({
        "frequency_ghz": freq_ghz,
        "distance_m": dist_m,
        "clutter_density": clutter,
        "scenario": scenarios,
        "delay_spread_ns": ds,
        "angular_spread_deg": ang,
        "k_factor_db": kfac,
    })


# --------------------------------------------------------------------------
# Neural-network large-scale parameter predictor (Section III-B)
# --------------------------------------------------------------------------
FEATURE_COLS = ["frequency_ghz", "distance_m", "clutter_density", "scenario_id"]
TARGET_COLS = ["delay_spread_ns", "angular_spread_deg", "k_factor_db"]


class LargeScaleParamPredictor:
    """
    Lightweight feed-forward network that predicts large-scale channel
    parameters from a compact environment feature vector, replacing a
    full ray-tracing run at simulation time (Section III-B).
    """

    def __init__(self, hidden_layer_sizes=(32, 32), random_state: int = 0):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=2000,
            random_state=random_state,
            early_stopping=True,
        )
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self._fitted = False

    @staticmethod
    def _to_feature_matrix(df: pd.DataFrame) -> np.ndarray:
        scenario_id = df["scenario"].map(SCENARIO_TO_ID).values.astype(float)
        return np.column_stack([
            df["frequency_ghz"].values,
            df["distance_m"].values,
            df["clutter_density"].values,
            scenario_id,
        ])

    def fit(self, df: pd.DataFrame):
        X = self._to_feature_matrix(df)
        y = df[TARGET_COLS].values
        Xs = self.x_scaler.fit_transform(X)
        ys = self.y_scaler.fit_transform(y)
        self.model.fit(Xs, ys)
        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._to_feature_matrix(df)
        Xs = self.x_scaler.transform(X)
        ys_pred = self.model.predict(Xs)
        y_pred = self.y_scaler.inverse_transform(ys_pred)
        return pd.DataFrame(y_pred, columns=TARGET_COLS, index=df.index)


def train_test_predictor(n_samples: int = 4000, test_size: float = 0.2, seed: int = 0):
    """Convenience wrapper: generate data, split, train, return everything."""
    df = generate_ground_truth_dataset(n_samples=n_samples, seed=seed)
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)
    predictor = LargeScaleParamPredictor(random_state=seed).fit(train_df)
    return predictor, train_df, test_df


# --------------------------------------------------------------------------
# GSCM-style cluster / sub-path channel generation (Section III-A)
# --------------------------------------------------------------------------
def generate_channel_matrix(delay_spread_ns: float, angular_spread_deg: float,
                             k_factor_db: float, n_tx: int = 16, n_rx: int = 4,
                             n_clusters: int = 8, n_subpaths: int = 20,
                             seed: int | None = None) -> dict:
    """
    Generates a single narrowband MIMO channel realization H (n_rx x n_tx)
    combining:
      - a deterministic LOS/specular component (uniform linear arrays,
        single dominant angle-of-arrival/departure), weighted by the
        Rician K-factor, and
      - a stochastic diffuse component built from `n_clusters` clusters
        of `n_subpaths` sub-paths each, with angles drawn from a Laplacian
        distribution of width `angular_spread_deg` around random cluster
        centers and delays drawn from an exponential distribution with
        mean `delay_spread_ns`, following the WINNER/3GPP GSCM structure.

    Returns a dict with the channel matrix and the underlying cluster
    parameters (useful for the beam-domain analysis in Section IV).
    """
    rng = np.random.default_rng(seed)
    k_lin = 10 ** (k_factor_db / 10.0)

    tx_idx = np.arange(n_tx)
    rx_idx = np.arange(n_rx)

    def steering_vector(n_elems, angle_deg):
        idx = np.arange(n_elems)
        return np.exp(1j * np.pi * idx * np.sin(np.deg2rad(angle_deg)))

    # --- deterministic LOS component ---
    aod_los = rng.uniform(-60, 60)
    aoa_los = rng.uniform(-60, 60)
    a_tx_los = steering_vector(n_tx, aod_los)
    a_rx_los = steering_vector(n_rx, aoa_los)
    H_los = np.outer(a_rx_los, np.conj(a_tx_los))

    # --- stochastic diffuse component (clusters of sub-paths) ---
    H_nlos = np.zeros((n_rx, n_tx), dtype=complex)
    cluster_centers_aod = rng.uniform(-90, 90, n_clusters)
    cluster_centers_aoa = rng.uniform(-90, 90, n_clusters)
    cluster_delays_ns = rng.exponential(delay_spread_ns, n_clusters)
    cluster_delays_ns.sort()

    for c in range(n_clusters):
        # Laplacian-distributed sub-path angles around the cluster center
        subpath_aod = cluster_centers_aod[c] + rng.laplace(0, angular_spread_deg / 2, n_subpaths)
        subpath_aoa = cluster_centers_aoa[c] + rng.laplace(0, angular_spread_deg / 2, n_subpaths)
        subpath_gain = (rng.normal(size=n_subpaths) + 1j * rng.normal(size=n_subpaths)) / np.sqrt(2 * n_subpaths)

        for p in range(n_subpaths):
            a_tx = steering_vector(n_tx, subpath_aod[p])
            a_rx = steering_vector(n_rx, subpath_aoa[p])
            H_nlos += subpath_gain[p] * np.outer(a_rx, np.conj(a_tx))

    H_nlos /= np.sqrt(n_clusters)

    H = np.sqrt(k_lin / (k_lin + 1)) * H_los + np.sqrt(1 / (k_lin + 1)) * H_nlos
    H /= np.sqrt(n_tx * n_rx)

    return {
        "H": H,
        "aod_los_deg": aod_los,
        "aoa_los_deg": aoa_los,
        "cluster_centers_aod_deg": cluster_centers_aod,
        "cluster_centers_aoa_deg": cluster_centers_aoa,
        "cluster_delays_ns": cluster_delays_ns,
    }
