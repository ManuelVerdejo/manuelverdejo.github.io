# Mathematical & Route Optimization in Python (OR-Tools)

Operations research and combinatorial optimization solvers built with **Google OR-Tools**, **NetworkX**, and **Matplotlib**.

## Scripts Included
- [`facility_location_optimization.py`](facility_location_optimization.py) — Mixed-Integer Linear Programming (Uncapacitated, Capacitated, and p-Median **MILP** via OR-Tools `CBC` / `pywraplp`) for warehouse facility location & customer assignment, with bipartite graph visualization (`NetworkX`).
- [`cdarp_tw_route_optimization.py`](cdarp_tw_route_optimization.py) — Capacitated Dial-a-Ride Problem with Time Windows (**CDARP-TW**) solved with OR-Tools Constraint Programming (`pywrapcp`) enforcing pickup-delivery precedence, same-vehicle assignment, capacity, and time windows.
- [`tests/test_route_optimization.py`](tests/test_route_optimization.py) — Automated `pytest` suite validating feasible capacitated generators, result schemas, and MILP solvers.

## Quick Start
```bash
pip install ortools networkx matplotlib numpy pytest
python facility_location_optimization.py --no-plot
python cdarp_tw_route_optimization.py --time-limit 5 --no-plot
pytest tests/ -v
```
