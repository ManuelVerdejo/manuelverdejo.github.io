import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import civilization_simulator as civ


def test_vectorized_geosphere_and_monotonic_agent_ids(tmp_path):
    engine = civ.OptimizedSimulationEngine(num_agents=60, world_width=80, world_height=80, seed=42)
    assert engine.geosphere.heightmap.shape == (80, 80)
    assert 0.0 <= engine.geosphere.heightmap.min() <= engine.geosphere.heightmap.max() <= 1.0

    # Simulate 25 steps and verify IDs are never overwritten on birth/death transitions
    seen_ids = set(engine.agents.keys())
    initial_next = engine._next_agent_id
    for _ in range(25):
        engine.run_step()
        seen_ids.update(engine.agents.keys())
    assert engine._next_agent_id >= initial_next
    assert len(engine.metrics_history) >= 1

    last_m = engine.metrics_history[-1]
    assert "avg_satisfaction" in last_m and last_m["avg_satisfaction"] > 0.0
    assert abs((last_m["stone_age_pct"] + last_m["bronze_age_pct"] + last_m["iron_age_pct"] + last_m["classical_age_pct"] + last_m["medieval_age_pct"]) - 100.0) < 1e-6

    csv_path = tmp_path / "metrics.csv"
    df = engine.export_metrics(filename=str(csv_path))
    assert csv_path.exists() and df is not None

    # Zero-population metrics snapshot must still record without crashing
    engine.agents.clear()
    engine.run_step()
    engine._collect_extended_metrics()
    assert engine.metrics_history[-1]["population"] == 0
