from __future__ import annotations

"""
Optimización de Localización de Instalaciones (MILP)
==================================================
Modelos sin capacidad, con capacidad y p-mediana implementados en Python
con Google OR-Tools (pywraplp) y visualización de grafos con NetworkX.

Autor: Manuel Verdejo García
"""

import argparse
import math
import random
from typing import Optional, Dict, Any

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    nx = None
    NETWORKX_AVAILABLE = False

try:
    from ortools.linear_solver import pywraplp
    ORTOOLS_AVAILABLE = True
except ImportError:
    pywraplp = None
    ORTOOLS_AVAILABLE = False


def plot_solution(n, m, selected, assignments, title, save_path: Optional[str] = None, show: bool = False):
    if not (MATPLOTLIB_AVAILABLE and NETWORKX_AVAILABLE):
        return
    G = nx.Graph()
    pos = {}
    for i in range(n):
        pos[f'A{i}'] = (0, -i)
        G.add_node(f'A{i}', color='red' if i in selected else 'gray', type='warehouse')
    for j in range(m):
        pos[f'C{j}'] = (1, -j)
        G.add_node(f'C{j}', color='blue', type='customer')

    for (i, j) in assignments:
        G.add_edge(f'A{i}', f'C{j}', weight=assignments[(i, j)] if isinstance(assignments, dict) else 1)

    colors = [G.nodes[node]['color'] for node in G.nodes]
    fig = plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_size=1000, node_color=colors, edge_color='black', font_size=10)
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def _create_cbc_solver() -> Any:
    if not ORTOOLS_AVAILABLE:
        raise ImportError("ortools es requerido para resolver modelos MILP.")
    solver = pywraplp.Solver.CreateSolver('CBC')
    if solver is None:
        raise RuntimeError("No se pudo inicializar el solver CBC de OR-Tools.")
    return solver


def _solve_status_label(status: int) -> str:
    if status == pywraplp.Solver.OPTIMAL:
        return "OPTIMAL"
    if status == pywraplp.Solver.FEASIBLE:
        return "FEASIBLE"
    return f"NON_OPTIMAL_{status}"


def localización_sin_capacidad(n, m, c, f, p=None, plot: bool = False) -> Dict[str, Any]:
    solver = _create_cbc_solver()
    y = {i: solver.BoolVar(f'y[{i}]') for i in range(n)}
    z = {(i, j): solver.BoolVar(f'z[{i},{j}]') for i in range(n) for j in range(m)}
    
    solver.Minimize(solver.Sum(c[i][j] * z[i, j] for i in range(n) for j in range(m)) +
                    solver.Sum(f[i] * y[i] for i in range(n)))
    
    for j in range(m):
        solver.Add(solver.Sum(z[i, j] for i in range(n)) == 1)
    for i in range(n):
        for j in range(m):
            solver.Add(z[i, j] <= y[i])
    if p is not None:
        solver.Add(solver.Sum(y[i] for i in range(n)) <= min(p, n))
    
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"localización_sin_capacidad no convergió (status={status})")
    
    selected_plants = [i for i in range(n) if y[i].solution_value() > 0.5]
    assignments = [(i, j) for i in range(n) for j in range(m) if z[i, j].solution_value() > 0.5]
    obj = float(solver.Objective().Value())
    print(f"Costo total = {obj:.4f} en {solver.WallTime()/1000:.3f} s")
    print("Plantas seleccionadas:", selected_plants)
    print("Asignaciones óptimas:", assignments)
    if plot:
        plot_solution(n, m, selected_plants, assignments, "Localización sin capacidad")
    return {
        "status": _solve_status_label(status),
        "objective": obj,
        "selected": selected_plants,
        "assignments": assignments,
    }


def localización_con_capacidad(n, m, c, f, q, d, l, p=None, plot: bool = False) -> Dict[str, Any]:
    solver = _create_cbc_solver()
    y = {i: solver.BoolVar(f'y[{i}]') for i in range(n)}
    x = {(i, j): solver.NumVar(0, l[i][j], f'x[{i},{j}]') for i in range(n) for j in range(m)}
    
    solver.Minimize(solver.Sum(c[i][j] * x[i, j] for i in range(n) for j in range(m)) +
                    solver.Sum(f[i] * y[i] for i in range(n)))
    
    for j in range(m):
        solver.Add(solver.Sum(x[i, j] for i in range(n)) == d[j])
    for i in range(n):
        solver.Add(solver.Sum(x[i, j] for j in range(m)) <= q[i] * y[i])
    for i in range(n):
        for j in range(m):
            solver.Add(x[i, j] <= l[i][j] * y[i])
    if p is not None:
        solver.Add(solver.Sum(y[i] for i in range(n)) <= min(p, n))
    
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"localización_con_capacidad infactible o no convergió (status={status})")
    
    selected = [i for i in range(n) if y[i].solution_value() > 0.5]
    assignments = {
        (i, j): float(x[i, j].solution_value())
        for i in range(n) for j in range(m)
        if x[i, j].solution_value() > 1e-6
    }
    obj = float(solver.Objective().Value())
    print(f"Costo total = {obj:.4f} en {solver.WallTime()/1000:.3f} s")
    print("Almacenes seleccionados:", selected)
    print("Asignaciones óptimas:", assignments)
    if plot:
        plot_solution(n, m, selected, assignments, "Localización con capacidad")
    return {
        "status": _solve_status_label(status),
        "objective": obj,
        "selected": selected,
        "assignments": assignments,
    }


def localización_p_mediana(n, m, c, f, d, p, plot: bool = False) -> Dict[str, Any]:
    if p > n:
        raise ValueError(f"p ({p}) no puede exceder el número de plantas ({n})")
    solver = _create_cbc_solver()
    y = {i: solver.BoolVar(f'y[{i}]') for i in range(n)}
    z = {(i, j): solver.BoolVar(f'z[{i},{j}]') for i in range(n) for j in range(m)}
    
    solver.Minimize(solver.Sum(c[i][j] * d[j] * z[i, j] for i in range(n) for j in range(m)) +
                    solver.Sum(f[i] * y[i] for i in range(n)))
    
    for j in range(m):
        solver.Add(solver.Sum(z[i, j] for i in range(n)) == 1)
    for i in range(n):
        for j in range(m):
            solver.Add(z[i, j] <= y[i])
    solver.Add(solver.Sum(y[i] for i in range(n)) == p)
    
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"localización_p_mediana no convergió (status={status})")
    
    selected_plants = [i for i in range(n) if y[i].solution_value() > 0.5]
    assignments = {(i, j) for i in range(n) for j in range(m) if z[i, j].solution_value() > 0.5}
    obj = float(solver.Objective().Value())
    print(f"Costo total = {obj:.4f} en {solver.WallTime()/1000:.3f} s")
    print("Plantas seleccionadas:", selected_plants)
    print("Asignaciones óptimas:", assignments)
    if plot:
        plot_solution(n, m, selected_plants, assignments, "Localización p-Mediana")
    return {
        "status": _solve_status_label(status),
        "objective": obj,
        "selected": selected_plants,
        "assignments": assignments,
    }


def generate_random_data(n: int, m: int, seed: Optional[int] = 42):
    """Genera instancia aleatoria factible para transporte y p-mediana."""
    rng = random.Random(seed)
    locations_plants = [(rng.random(), rng.random()) for _ in range(n)]
    locations_customers = [(rng.random(), rng.random()) for _ in range(m)]
    
    c = [[math.sqrt((locations_plants[i][0] - locations_customers[j][0])**2 + 
                    (locations_plants[i][1] - locations_customers[j][1])**2) 
          for j in range(m)] for i in range(n)]
    
    f = [rng.randint(30, 100) for _ in range(n)]
    d = [rng.randint(5, 20) for _ in range(m)]
    total_demand = sum(d)
    min_cap = max(25, math.ceil(total_demand / max(1, min(n, 2))) + 10)
    q = [rng.randint(min_cap, min_cap + 25) for _ in range(n)]
    l = [[rng.randint(d[j], d[j] + 15) for j in range(m)] for _ in range(n)]
    return c, f, q, d, l


def main(seed: int = 42, plot: bool = False):
    n = 4
    m = 5
    c, f, q, d, l = generate_random_data(n, m, seed=seed)
    p = 3

    localización_sin_capacidad(n, m, c, f, p, plot=plot)
    localización_con_capacidad(n, m, c, f, q, d, l, p, plot=plot)
    localización_p_mediana(n, m, c, f, d, p, plot=plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Facility Location Optimization (MILP)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Mostrar gráficos NetworkX")
    parser.add_argument("--no-plot", action="store_true", help="Ejecución sin ventanas gráficas (default)")
    args = parser.parse_args()
    main(seed=args.seed, plot=args.plot and not args.no_plot)
