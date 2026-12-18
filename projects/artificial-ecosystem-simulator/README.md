# Artificial Ecosystem Simulator (A* Pathfinding & Evolutionary Genetics)

Real-time 2D ecological simulation engine in Python (`pygame` + `--headless` CLI mode) modeling a 200x200 terrain grid with multi-species dynamics, terrain-weighted **A\* pathfinding** (admissible octile heuristic), evolutionary genetics, seasonal cycles, vegetation regrowth, and disease spread.

## Files
- [`Simulador_Ecosistema.py`](Simulador_Ecosistema.py) — Agent-based simulation engine, cached terrain renderer, and headless CLI runner.
- [`tests/test_ecosystem_simulator.py`](tests/test_ecosystem_simulator.py) — Headless `pytest` suite covering A* pathfinding, genetics, and deterministic simulation turns.
- [`Manual.pdf`](Manual.pdf) — Simulation architecture and rules manual.

## Quick Start
```bash
pip install pygame pytest
python Simulador_Ecosistema.py --headless --turns 200 --seed 42
python Simulador_Ecosistema.py
pytest tests/ -v
```
