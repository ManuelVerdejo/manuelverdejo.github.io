# Procedural Civilization Evolutionary Simulator

Agent- and grid-based procedural civilization simulator modeling dynamic climate, geological events, spatial territory expansion, demographic pyramids, migrations, diplomacy, wars, trade, religions, and technological eras.

## Simulation Outputs

| Final Spatial Dashboard | Final Metrics Dashboard |
| :---: | :---: |
| ![Spatial Dashboard](Resultados/final_spatial_dashboard.png) | ![Final Dashboard](Resultados/final_dashboard.png) |

| Diplomatic Network | Territorial Control |
| :---: | :---: |
| ![Diplomatic Network](Resultados/diplomatic_network.png) | ![Territorial Control](Resultados/territorial_control.png) |

## Files
- [`civilization_simulator.py`](civilization_simulator.py) — Simulation engine, spatial dynamics, and visualization generator.
- [`Manual.pdf`](Manual.pdf) — Technical specification.
- [`Resultado.txt`](Resultado.txt) — Sample simulation run log.
- `Resultados/` — 11 analytical figures (climate timeline, demographics, migration heatmap, tech progress, diplomacy, etc.).

## Quick Start
```bash
pip install numpy pandas scipy matplotlib networkx
python civilization_simulator.py --agents 500 --steps 100 --seed 42 --no-plots
```
