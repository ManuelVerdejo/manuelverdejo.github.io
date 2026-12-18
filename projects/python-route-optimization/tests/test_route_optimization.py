import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import facility_location_optimization as flo
import cdarp_tw_route_optimization as cdarp


def test_generators_feasible_without_ortools():
    c, f, q, d, l = flo.generate_random_data(n=4, m=5, seed=42)
    assert len(c) == 4 and len(c[0]) == 5
    assert sum(q) >= sum(d)
    for j in range(5):
        assert sum(l[i][j] for i in range(4)) >= d[j]

    data = cdarp.generate_random_data(num_requests=3, time_window_width=60, seed=42)
    assert data["num_locations"] == 7
    assert sum(data["demands"]) == 0
    assert data["close_time"][0] >= max(data["close_time"][1:])
    for req in range(1, 4):
        assert data["open_time"][2 * req] >= data["open_time"][2 * req - 1]


def test_ortools_solvers_if_installed():
    if not (flo.ORTOOLS_AVAILABLE and cdarp.ORTOOLS_AVAILABLE):
        pytest.skip("ortools not installed in environment")

    c, f, q, d, l = flo.generate_random_data(n=4, m=5, seed=42)
    res_uncap = flo.localización_sin_capacidad(4, 5, c, f, p=3, plot=False)
    res_cap = flo.localización_con_capacidad(4, 5, c, f, q, d, l, p=3, plot=False)
    res_pmed = flo.localización_p_mediana(4, 5, c, f, d, p=2, plot=False)
    assert res_uncap["status"] in {"OPTIMAL", "FEASIBLE"}
    assert res_cap["status"] in {"OPTIMAL", "FEASIBLE"}
    assert len(res_pmed["selected"]) == 2

    data = cdarp.generate_random_data(num_requests=3, time_window_width=120, seed=42)
    manager, routing, solution = cdarp.solve_cdarp_tw(data, time_limit=5)
    assert solution is not None
    cap_dim = routing.GetDimensionOrDie("Capacity")
    assert solution.Value(cap_dim.CumulVar(routing.End(0))) == 0
