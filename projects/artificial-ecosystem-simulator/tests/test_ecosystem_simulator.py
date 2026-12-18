import random
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import Simulador_Ecosistema as eco


def test_astar_pathfinding_cache_and_octile():
    cache = eco.PathfindingCache(max_cache_size=10, cache_duration=5)
    terrain_map = {(x, y): eco.TerrainType.GRASSLAND for x in range(10) for y in range(10)}
    path = eco.Pathfinder.find_path((0, 0), (4, 4), terrain_map, 10, 10, is_herbivore=True, max_iterations=200)
    assert path is not None and path[0] == (0, 0) and path[-1] == (4, 4)
    assert eco.Pathfinder.heuristic((0, 0), (4, 4)) <= len(path) - 1 + 1e-6 or len(path) <= 5

    cache.set_path((0, 0), (4, 4), path, current_turn=1, is_herbivore=True)
    assert cache.get_path((0, 0), (4, 4), current_turn=2, is_herbivore=True) == path
    assert cache.get_path((0, 0), (4, 4), current_turn=2, is_herbivore=False) is None
    cache.invalidate_around((0, 0), radius=1)
    assert cache.get_path((0, 0), (4, 4), current_turn=2, is_herbivore=True) is None


def test_headless_ecosystem_and_empty_population_safe():
    world = eco.run_headless_simulation(turns=15, seed=42, width=40, height=40)
    assert world.turn == 15
    assert len(world.stats["herbivores"]) == 15

    # Regression: empty self.animals must not raise UnboundLocalError inside update()
    world.animals.clear()
    world.update()
    assert world.turn == 16
    assert world.stats["herbivores"][-1] == 0

    # Regression: Genetics.mutate preserves drought_susceptibility & preferred_plant_type
    random.seed(42)
    g = eco.Genetics(
        max_energy_alleles=(eco.Allele(50.0, True), eco.Allele(50.0, False)),
        speed_alleles=(eco.Allele(1.2, True), eco.Allele(1.2, False)),
        efficiency_alleles=(eco.Allele(1.0, True), eco.Allele(1.0, False)),
        reproduction_rate_alleles=(eco.Allele(1.0, True), eco.Allele(1.0, False)),
        vision_range_alleles=(eco.Allele(5.0, True), eco.Allele(5.0, False)),
        preferred_plant_type=eco.PlantType.BUSH,
        drought_susceptibility=0.25,
    )
    mutated = g.mutate()
    assert mutated.preferred_plant_type == eco.PlantType.BUSH
    assert mutated.drought_susceptibility == 0.25
