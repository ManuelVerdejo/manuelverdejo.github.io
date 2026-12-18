# Chaotic Neural Dynamics Model (Autoencoder + Neural ODE in JAX)

Generative modeling of chaotic dynamical systems (**Lorenz** and **Rössler** attractors) using a hybrid **Autoencoder + Neural ODE** architecture built on **JAX**, **Diffrax**, **Equinox**, and **TensorFlow/Keras**—with leak-free train-only normalization before windowing and invariant chaotic property evaluation (Lyapunov exponents, Poincaré sections, and power spectra).

## Visual Results

| Phase Portraits (2D) | Multi-Angle 3D Attractor |
| :---: | :---: |
| ![Phase Portraits](results/figures/2d/phase_portraits.png) | ![Multi-Angle Attractor](results/figures/3d/multi_angle_attractor.png) |

| Trajectory Growth (Animation) | Error Evolution |
| :---: | :---: |
| ![Trajectory Growth](results/figures/animations/trajectory_growth.gif) | ![Error Evolution](results/figures/analysis/error_evolution.png) |

## Repository Structure
- `src/` — Simulators (`lorenz.py`, `rossler.py`), models (`autoencoder.py`, `neural_ode.py`), training & evaluation utilities.
- `configs/` — YAML experiment configurations (`lorenz_baseline.yaml`, `quick_test.yaml`).
- `notebooks/` — Interactive training, evaluation, and sampling Jupyter notebooks.
- `models/` — Saved autoencoder weights (`.h5`, `.npz`) and Neural ODE weights (`.pkl`).
- `results/figures/` — 2D/3D attractors, Poincaré sections, power spectra, comparisons, GIF animations, and interactive Plotly dashboard ([`dashboard.html`](results/figures/interactive/dashboard.html)).
- [`tests/test_chaotic_dynamics.py`](tests/test_chaotic_dynamics.py) — Automated `pytest` suite validating attractor integration, dynamic lag/Lyapunov metrics, and config loading.
- Documentation PDFs: [`Manual.pdf`](Manual.pdf), [`README.md.pdf`](README.md.pdf), [`QUICKSTART.md.pdf`](QUICKSTART.md.pdf), [`PORTFOLIO_GUIDE.md.pdf`](PORTFOLIO_GUIDE.md.pdf).

## Quick Start
```bash
pip install -r requirements.txt
python run_pipeline.py --all --config configs/quick_test.yaml
python evaluate_model.py
python advanced_visualizations.py
pytest tests/ -v
```
