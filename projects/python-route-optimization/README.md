# Mathematical & Route Optimization in Python (OR-Tools)

Operations research and combinatorial optimization solvers built with **Google OR-Tools**, **NetworkX**, and **Matplotlib**.

## Scripts Included
- [`facility_location_optimization.py`](facility_location_optimization.py) — Mixed-Integer Linear Programming (MILP via `pywraplp`) for warehouse facility location & customer assignment, with bipartite graph visualization (`NetworkX`).
- [`cdarp_tw_route_optimization.py`](cdarp_tw_route_optimization.py) — Dial-a-Ride / Vehicle Routing with Time Windows and Capacity constraints (**CDARP-TW**) solved with OR-Tools Constraint Programming (`pywrapcp`) and route geometry plotting.

## Quick Start
```bash
pip install ortools networkx matplotlib numpy
python facility_location_optimization.py
python cdarp_tw_route_optimization.py
```
