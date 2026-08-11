# ML-Assisted Channel Modeling and Adaptive Spectrum Coexistence for mmWave / Sub-THz Cellular Networks

Reference implementation accompanying the paper:

> **Machine Learning-Assisted Channel Modeling and Adaptive Spectrum
> Coexistence Framework for Millimeter-Wave and Sub-Terahertz Cellular
> Networks**

This repository provides a compact, runnable implementation of the three
methodological contributions of the paper, each corresponding to one paper
section:

| Paper section | Module | What it does |
|---|---|---|
| III — ML-assisted sub-THz channel model | [`src/channel_model.py`](src/channel_model.py) | Hybrid deterministic (LOS/specular) + stochastic (GSCM cluster) channel generator, with a neural network that predicts large-scale parameters (delay spread, angular spread, K-factor) from environment features instead of full ray tracing. |
| IV — Efficient system-level evaluation | [`src/beam_domain_reduction.py`](src/beam_domain_reduction.py) | DFT beam-domain dictionary, beam-domain sparsification of the MU-MIMO channel, and a zero-forcing sum-rate evaluator used to quantify the accuracy/complexity trade-off of reduced-dimension system-level Monte Carlo evaluation. |
| V — Cognitive spectrum coexistence | [`src/coexistence_rl.py`](src/coexistence_rl.py) | A simulated shared-spectrum environment with an intermittently active incumbent, a fixed worst-case **static separation-distance** baseline policy, and a tabular **Q-learning** cognitive policy that adapts transmit power to sensed incumbent activity. |

Everything is implemented in plain NumPy / scikit-learn so the whole
repository runs in a few minutes on a laptop with no GPU and no external
datasets.

> **Note on scope.** The channel statistics, path-loss coefficients, and
> environment/reward parameters used here are illustrative and
> physically-motivated stand-ins for full ray-tracing/measurement campaigns
> and a real coexistence testbed (see Section VI of the paper). The code is
> meant to demonstrate the proposed *methodology* end to end — hybrid
> channel modeling with ML-predicted parameters, beam-domain dimensionality
> reduction, and sensing-driven adaptive coexistence — and to provide a
> concrete, extensible starting point for validation against measured
> data, not to reproduce specific published numerical results.

## Repository layout

```
.
├── src/
│   ├── channel_model.py         # Section III
│   ├── beam_domain_reduction.py # Section IV
│   └── coexistence_rl.py        # Section V
├── experiments/
│   ├── run_channel_model_experiment.py
│   ├── run_beam_domain_experiment.py
│   └── run_coexistence_experiment.py
├── tests/
│   └── test_modules.py
├── results/                     # figures / tables written here
├── run_all.py                   # runs all three experiments
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

## Quickstart

Run everything and populate `results/`:

```bash
python run_all.py
```

Or run each experiment individually:

```bash
python -m experiments.run_channel_model_experiment    # Section III
python -m experiments.run_beam_domain_experiment       # Section IV
python -m experiments.run_coexistence_experiment       # Section V
```

Run the unit tests:

```bash
python tests/test_modules.py
# or, if pytest is installed:
pytest tests/
```

## What each experiment produces

**`run_channel_model_experiment.py`** trains the neural-network large-scale
parameter predictor on a synthetic ray-tracing-style dataset spanning
90–350 GHz across four scenarios (street canyon, indoor hotspot, indoor
factory, rural backhaul), reports held-out mean absolute error for delay
spread / angular spread / K-factor, and plots predicted-vs-true scatter
plots plus one example channel's cluster delay/angle structure.

**`run_beam_domain_experiment.py`** sweeps the fraction of beams retained
in the beam-domain representation of a 256-antenna, 16-user MU-MIMO
downlink, and reports achieved sum rate and per-drop zero-forcing
evaluation time relative to the full-dimension baseline — the
speed/accuracy trade-off discussed in Section VI.

**`run_coexistence_experiment.py`** trains the Q-learning cognitive
coexistence agent against an intermittently active incumbent, then
compares its converged (greedy) policy to the static, worst-case
separation-distance baseline on mean throughput and interference
protection-threshold violation rate.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{author2026mlmmwave,
  title     = {Machine Learning-Assisted Channel Modeling and Adaptive
               Spectrum Coexistence Framework for Millimeter-Wave and
               Sub-Terahertz Cellular Networks},
  author    = {[Author Name] and [Author Name]},
  year      = {2026}
}
```

which extends:

```bibtex
@inproceedings{meng2026modeling,
  title     = {Modeling and Performance Evaluation Research on Cellular
               Wireless Communication Systems},
  author    = {Meng, Xi and Liu, Gang},
  booktitle = {2026 International Wireless Communications and Mobile
               Computing (IWCMC)},
  pages     = {608--611},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
