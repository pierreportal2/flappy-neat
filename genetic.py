import json
import math
import random
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple


FitnessFunc = Callable[[Sequence[float]], float]


@dataclass
class GAConfig:
    pop_size: int = 50
    elite_frac: float = 0.1
    tournament_k: int = 3
    mutation_rate: float = 0.1
    mutation_scale: float = 0.2
    crossover_rate: float = 0.5  # for uniform crossover: probability gene comes from parent B
    init_scale: float = 0.5
    seed: int | None = 123


class GeneticAlgorithm:
    def __init__(self, genome_size: int, cfg: GAConfig):
        assert genome_size > 0
        self.cfg = cfg
        self.genome_size = genome_size
        self.rng = random.Random(cfg.seed)
        self.population: List[List[float]] = [
            [self.rng.gauss(0.0, cfg.init_scale) for _ in range(genome_size)]
            for _ in range(cfg.pop_size)
        ]
        self.fitness: List[float] = [float("nan")] * cfg.pop_size

    def evaluate(self, fitness_fn: FitnessFunc):
        for i, g in enumerate(self.population):
            self.fitness[i] = fitness_fn(g)

    def best(self) -> Tuple[List[float], float, int]:
        best_idx = max(range(len(self.population)), key=lambda i: self.fitness[i])
        return self.population[best_idx], self.fitness[best_idx], best_idx

    def next_generation(self):
        cfg = self.cfg
        # Rank by fitness
        idxs = list(range(len(self.population)))
        idxs.sort(key=lambda i: self.fitness[i], reverse=True)
        elite_count = max(1, int(cfg.elite_frac * len(self.population)))
        elites = [self.population[i][:] for i in idxs[:elite_count]]

        # Prepare mating pool using tournament selection
        def tournament() -> List[float]:
            k = min(cfg.tournament_k, len(self.population))
            sample = self.rng.sample(idxs, k)
            winner_idx = max(sample, key=lambda i: self.fitness[i])
            return self.population[winner_idx]

        # Refill the rest via crossover + mutation
        children: List[List[float]] = []
        while len(elites) + len(children) < cfg.pop_size:
            p1 = tournament()
            p2 = tournament()
            child = self._crossover_uniform(p1, p2, cfg.crossover_rate)
            self._mutate(child, cfg.mutation_rate, cfg.mutation_scale)
            children.append(child)

        self.population = elites + children
        self.fitness = [float("nan")] * len(self.population)

    # --- Operators ---
    def _crossover_uniform(self, a: Sequence[float], b: Sequence[float], p_b: float) -> List[float]:
        child = [0.0] * self.genome_size
        for i in range(self.genome_size):
            if self.rng.random() < p_b:
                child[i] = b[i]
            else:
                child[i] = a[i]
        return child

    def _mutate(self, g: List[float], p: float, scale: float):
        for i in range(len(g)):
            if self.rng.random() < p:
                g[i] += self.rng.gauss(0.0, scale)

    # --- Persistence ---
    @staticmethod
    def save_vector(path: str, vec: Sequence[float]):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(list(vec), f)

    @staticmethod
    def load_vector(path: str) -> List[float]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return list(map(float, data))

