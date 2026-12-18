"""
Capacitated Dial-a-Ride Problem with Time Windows (CDARP-TW)
============================================================
Solver de enrutamiento de vehículos con restricciones de capacidad y ventanas
temporales implementado con Google OR-Tools Constraint Programming (pywrapcp).
Tiempo de ejecución estimado: ~30 segundos para instancias completas.

Autor: Manuel Verdejo García
"""


from __future__ import annotations

import argparse
try:
    from ortools.constraint_solver import routing_enums_pb2
    from ortools.constraint_solver import pywrapcp
    ORTOOLS_AVAILABLE = True
except ImportError:
    routing_enums_pb2 = None
    pywrapcp = None
    ORTOOLS_AVAILABLE = False

import numpy as np
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

import random
from datetime import datetime, timedelta


def generate_random_data(num_requests, grid_size=10, time_window_width=120, vehicle_capacity=3, seed=None):    
    """Genera datos aleatorios factibles para el problema CDARP-TW."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    
    num_locations = 2 * num_requests + 1
    locations = rng.integers(0, grid_size, size=(num_locations, 2))
    
    distances = np.zeros((num_locations, num_locations), dtype=float)
    for i in range(num_locations):
        for j in range(i + 1, num_locations):
            dist = float(np.linalg.norm(locations[i] - locations[j]))
            distances[i][j] = dist
            distances[j][i] = dist
    
    service_time = [int(x) for x in rng.integers(1, 5, size=num_locations)]
    service_time[0] = 0
    
    start_time = datetime.strptime("08:00", "%H:%M")
    open_time = [start_time for _ in range(num_locations)]
    close_time = [start_time + timedelta(minutes=240) for _ in range(num_locations)]
    
    for i in range(1, num_requests + 1):
        pickup_idx = 2 * i - 1
        delivery_idx = 2 * i
        travel_time = int(round(distances[pickup_idx][delivery_idx] * 2))
        
        pickup_open = start_time + timedelta(minutes=py_rng.randint(0, 60))
        pickup_close = pickup_open + timedelta(minutes=time_window_width)
        open_time[pickup_idx] = pickup_open
        close_time[pickup_idx] = pickup_close
        
        delivery_open = pickup_open + timedelta(minutes=service_time[pickup_idx] + travel_time)
        delivery_close = max(delivery_open, pickup_close + timedelta(minutes=service_time[pickup_idx] + travel_time)) + timedelta(minutes=time_window_width)
        open_time[delivery_idx] = delivery_open
        close_time[delivery_idx] = delivery_close
    
    max_close_min = max((t - start_time).total_seconds() / 60.0 for t in close_time)
    close_time[0] = start_time + timedelta(minutes=max(480, int(max_close_min + 120)))
    
    open_time_min = [int((t - start_time).total_seconds() // 60) for t in open_time]
    close_time_min = [int((t - start_time).total_seconds() // 60) for t in close_time]
    
    demands = [0] * num_locations
    for i in range(1, num_requests + 1):
        demands[2 * i - 1] = 1
        demands[2 * i] = -1
    
    location_names = ["Depósito"]
    for i in range(1, num_requests + 1):
        location_names.append(f"Pickup {i}")
        location_names.append(f"Delivery {i}")
    
    return {
        'num_requests': num_requests,
        'num_locations': num_locations,
        'locations': locations,
        'distances': distances,
        'service_time': service_time,
        'open_time': open_time_min,
        'close_time': close_time_min,
        'demands': demands,
        'vehicle_capacity': int(vehicle_capacity),
        'location_names': location_names,
        'start_time': start_time
    }


def plot_problem(data, show: bool = False):
    """Visualiza las ubicaciones del problema."""
    if not MATPLOTLIB_AVAILABLE:
        return
    fig = plt.figure(figsize=(10, 8))
    
    # Dibujar el depósito
    plt.scatter(data['locations'][0, 0], data['locations'][0, 1], 
                c='red', s=200, marker='s', label='Depósito')
    
    # Dibujar pickups y deliveries
    for i in range(1, data['num_locations']):
        if i % 2 == 1:  # Pickup
            plt.scatter(data['locations'][i, 0], data['locations'][i, 1], 
                        c='blue', s=100, marker='^', label='Pickup' if i == 1 else "")
        else:  # Delivery
            plt.scatter(data['locations'][i, 0], data['locations'][i, 1], 
                        c='green', s=100, marker='v', label='Delivery' if i == 2 else "")
    
    # Conectar pickups con sus deliveries
    for i in range(1, data['num_requests'] + 1):
        pickup_idx = 2*i - 1
        delivery_idx = 2*i
        plt.plot([data['locations'][pickup_idx, 0], data['locations'][delivery_idx, 0]],
                 [data['locations'][pickup_idx, 1], data['locations'][delivery_idx, 1]],
                 'k--', alpha=0.3)
    
    plt.title(f"Problema CDARP-TW con {data['num_requests']} solicitudes")
    plt.xlabel("Coordenada X")
    plt.ylabel("Coordenada Y")
    plt.grid(True)
    plt.legend()
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    # Mostrar información de las ventanas de tiempo
    print("\nVentanas de tiempo:")
    for i in range(data['num_locations']):
        open_time = data['start_time'] + timedelta(minutes=int(data['open_time'][i]))
        close_time = data['start_time'] + timedelta(minutes=int(data['close_time'][i]))
        print(f"{data['location_names'][i]}: {open_time.strftime('%H:%M')} - {close_time.strftime('%H:%M')}")
        
def solve_cdarp_tw(data, time_limit=30):
    """Resuelve el problema CDARP-TW usando OR-Tools."""
    if not ORTOOLS_AVAILABLE:
        raise ImportError("ortools es requerido para solve_cdarp_tw.")
    manager = pywrapcp.RoutingIndexManager(
        data['num_locations'],
        1,
        0
    )
    routing = pywrapcp.RoutingModel(manager)
    
    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(round(data['distances'][from_node][to_node] * 10))
    
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return int(data['demands'][from_node])
    
    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        [int(data['vehicle_capacity'])],
        True,
        'Capacity'
    )
    
    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        travel_time = int(round(data['distances'][from_node][to_node] * 2))
        service_time = int(data['service_time'][from_node])
        return travel_time + service_time
    
    time_callback_index = routing.RegisterTransitCallback(time_callback)
    max_horizon = int(max(data['close_time'])) + 120
    
    routing.AddDimension(
        time_callback_index,
        int(120),
        int(max_horizon),
        False,
        'Time'
    )
    time_dimension = routing.GetDimensionOrDie('Time')
    
    for location_idx in range(data['num_locations']):
        index = manager.NodeToIndex(location_idx)
        time_dimension.CumulVar(index).SetRange(
            int(data['open_time'][location_idx]),
            int(data['close_time'][location_idx])
        )
    end_idx = routing.End(0)
    time_dimension.CumulVar(end_idx).SetRange(int(data['open_time'][0]), int(data['close_time'][0]))
    
    for request in range(1, data['num_requests'] + 1):
        pickup_index = manager.NodeToIndex(2 * request - 1)
        delivery_index = manager.NodeToIndex(2 * request)
        routing.AddPickupAndDelivery(pickup_index, delivery_index)
        routing.solver().Add(routing.VehicleVar(pickup_index) == routing.VehicleVar(delivery_index))
        routing.solver().Add(
            time_dimension.CumulVar(pickup_index) <= time_dimension.CumulVar(delivery_index)
        )
    
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = time_limit
    search_parameters.log_search = False
    
    solution = routing.SolveWithParameters(search_parameters)
    return manager, routing, solution
        
def print_solution(data, manager, routing, solution):
    """Imprime la solución en la consola."""
    if not solution:
        print("No se encontró solución!")
        return
    
    print(f"Distancia total: {solution.ObjectiveValue() / 10.0:.2f} unidades")
    
    time_dimension = routing.GetDimensionOrDie('Time')
    total_time = 0
    capacity_dimension = routing.GetDimensionOrDie('Capacity')
    
    for vehicle_id in range(1):
        index = routing.Start(vehicle_id)
        plan_output = f"Ruta del vehículo {vehicle_id}:\n"
        route_time = 0
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            time_var = time_dimension.CumulVar(index)
            load_var = capacity_dimension.CumulVar(index)
            
            location_name = data['location_names'][node_index]
            time_min = solution.Min(time_var)
            time_max = solution.Max(time_var)
            load = solution.Value(load_var)
            
            arrival_time = data['start_time'] + timedelta(minutes=int(time_min))
            departure_time = data['start_time'] + timedelta(minutes=int(time_max))
            
            plan_output += (
                f"{location_name} "
                f"Llegada: {arrival_time.strftime('%H:%M')} "
                f"Salida: {departure_time.strftime('%H:%M')} "
                f"Carga: {load}\n"
            )
            
            route_time = time_max
            index = solution.Value(routing.NextVar(index))
        
        node_index = manager.IndexToNode(index)
        time_var = time_dimension.CumulVar(index)
        load_var = capacity_dimension.CumulVar(index)
        time_min = solution.Min(time_var)
        final_load = solution.Value(load_var)
        arrival_time = data['start_time'] + timedelta(minutes=int(time_min))
        route_time = int(solution.Max(time_var))
        
        plan_output += (
            f"{data['location_names'][node_index]} "
            f"Llegada: {arrival_time.strftime('%H:%M')}\n"
            f"Tiempo total de la ruta: {route_time} minutos\n"
            f"Carga final: {final_load}\n"
        )
        
        print(plan_output)
        total_time += route_time
    
    print(f"Tiempo total de todas las rutas: {total_time} minutos")

def plot_solution(data, manager, routing, solution, show: bool = False):
    """Visualiza la solución gráficamente."""
    if not MATPLOTLIB_AVAILABLE:
        return
    if not solution:
        print("No hay solución para visualizar")
        return
    
    fig = plt.figure(figsize=(10, 8))
    
    # Dibujar todas las ubicaciones
    for i in range(data['num_locations']):
        if i == 0:  # Depósito
            plt.scatter(data['locations'][i, 0], data['locations'][i, 1], 
                        c='red', s=200, marker='s', label='Depósito')
        elif i % 2 == 1:  # Pickup
            plt.scatter(data['locations'][i, 0], data['locations'][i, 1], 
                        c='blue', s=100, marker='^', label='Pickup' if i == 1 else "")
        else:  # Delivery
            plt.scatter(data['locations'][i, 0], data['locations'][i, 1], 
                        c='green', s=100, marker='v', label='Delivery' if i == 2 else "")
    
    # Dibujar la ruta
    index = routing.Start(0)
    route_x = []
    route_y = []
    
    while not routing.IsEnd(index):
        node_index = manager.IndexToNode(index)
        route_x.append(data['locations'][node_index, 0])
        route_y.append(data['locations'][node_index, 1])
        index = solution.Value(routing.NextVar(index))
    
    # Añadir el depósito al final
    node_index = manager.IndexToNode(index)
    route_x.append(data['locations'][node_index, 0])
    route_y.append(data['locations'][node_index, 1])
    
    plt.plot(route_x, route_y, 'r-', linewidth=2, label='Ruta')
    
    plt.title(f"Solución CDARP-TW con {data['num_requests']} solicitudes")
    plt.xlabel("Coordenada X")
    plt.ylabel("Coordenada Y")
    plt.grid(True)
    plt.legend()
    if show:
        plt.show()
    else:
        plt.close(fig)


def main(time_limit: int = 5, seed: int = 42, plot: bool = False):
    data = generate_random_data(num_requests=3, time_window_width=60, seed=seed)
    manager, routing, solution = solve_cdarp_tw(data, time_limit=time_limit)
    if plot:
        plot_problem(data, show=True)
    print_solution(data, manager, routing, solution)
    if plot:
        plot_solution(data, manager, routing, solution, show=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CDARP-TW Route Optimization (OR-Tools)")
    parser.add_argument("--time-limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    main(time_limit=args.time_limit, seed=args.seed, plot=args.plot and not args.no_plot)