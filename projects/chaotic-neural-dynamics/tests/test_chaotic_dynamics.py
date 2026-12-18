import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import TrainingConfig, get_lorenz_config
from models.autoencoder import prepare_sequences
from utils.metrics import (
    compute_lyapunov_exponent,
    lyapunov_preservation_score,
    reconstruction_mse,
    reconstruction_mae,
    temporal_correlation,
)
from advanced_visualizations import compute_poincare_points


def _rk4_lorenz(n_steps: int = 400, dt: float = 0.01, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    state = np.array([1.0, 1.0, 1.0], dtype=float) + rng.normal(0, 0.05, size=3)
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def deriv(s):
        x, y, z = s
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    traj = np.zeros((n_steps, 3), dtype=float)
    for i in range(n_steps):
        traj[i] = state
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt * k1)
        k3 = deriv(state + 0.5 * dt * k2)
        k4 = deriv(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return traj


def test_config_yaml_roundtrip(tmp_path):
    for name in ("lorenz_baseline.yaml", "quick_test.yaml"):
        cfg = TrainingConfig.load_yaml(str(PROJECT_DIR / "configs" / name))
        assert isinstance(cfg.system.t_span, tuple)
        assert len(cfg.system.t_span) == 2

    baseline = get_lorenz_config()
    out_yaml = tmp_path / "roundtrip.yaml"
    baseline.save_yaml(str(out_yaml))
    text = out_yaml.read_text(encoding="utf-8")
    assert "!!python/tuple" not in text
    reloaded = TrainingConfig.load_yaml(str(out_yaml))
    assert reloaded.system.t_span == baseline.system.t_span


def test_prepare_sequences_and_metrics():
    traj_short = _rk4_lorenz(n_steps=100, dt=0.01, seed=1)
    traj_long = _rk4_lorenz(n_steps=400, dt=0.01, seed=2)

    trajectories = np.stack([traj_long, _rk4_lorenz(n_steps=400, dt=0.01, seed=3)], axis=0)
    seqs = prepare_sequences(trajectories, seq_length=100, stride=50)
    assert seqs.ndim == 3
    assert seqs.shape[1:] == (100, 3)

    # Lyapunov handles both short (n_steps == 100) and longer (n_steps == 400) trajectories cleanly
    lyap_short = compute_lyapunov_exponent(traj_short, dt=0.01, max_lag=100)
    lyap_long = compute_lyapunov_exponent(traj_long, dt=0.01, max_lag=100)
    assert np.isfinite(lyap_short)
    assert np.isfinite(lyap_long)

    noisy = trajectories + 0.01
    assert reconstruction_mse(trajectories, noisy) > 0
    assert reconstruction_mae(trajectories, noisy) > 0
    assert temporal_correlation(trajectories, noisy) > 0.99

    t_lyap, p_lyap, corr = lyapunov_preservation_score(trajectories, noisy, dt=0.01, seed=42)
    assert np.isfinite(t_lyap) and np.isfinite(p_lyap) and np.isfinite(corr)


def test_poincare_points_empty_and_crossing():
    no_crossing = np.zeros((2, 20, 3), dtype=float)
    empty_pts = compute_poincare_points(no_crossing, z_plane=27.0)
    assert empty_pts.shape == (0, 2)

    crossing = np.array([[[1.0, 2.0, 26.0], [3.0, 4.0, 28.0]]])
    pts = compute_poincare_points(crossing, z_plane=27.0)
    assert pts.shape == (1, 2)
    assert np.allclose(pts[0], [2.0, 3.0])
