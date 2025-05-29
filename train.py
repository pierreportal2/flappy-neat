import math
import statistics
from typing import Sequence

from .flappy_env import Flappy1DEnv, FlappyConfig
from .mlp import MLP
from .genetic import GeneticAlgorithm, GAConfig


def evaluate_agent(weights: Sequence[float], env: Flappy1DEnv, sizes=(4, 8, 1)) -> float:
    model = MLP(sizes)
    model.load_from_vector(weights)
    obs, _ = env.reset()
    fitness = 0.0
    done = False
    while not done:
        out = model.forward(obs)[0]
        action = 1 if out > 0.0 else 0
        obs, reward, done, info = env.step(action)
        fitness += reward
    # Slightly weight passes higher to encourage progress
    fitness += 0.5 * info.get("passed", 0)
    return fitness


def run_training(
    generations: int = 30,
    pop_size: int = 60,
    seed: int | None = 42,
    save_path: str = "best_genome.json",
):
    sizes = (4, 8, 1)
    env = Flappy1DEnv(FlappyConfig(), seed=seed)

    ga = GeneticAlgorithm(
        genome_size=MLP.num_params(sizes),
        cfg=GAConfig(
            pop_size=pop_size,
            elite_frac=0.12,
            tournament_k=3,
            mutation_rate=0.08,
            mutation_scale=0.25,
            crossover_rate=0.5,
            init_scale=0.4,
            seed=seed,
        ),
    )

    for gen in range(1, generations + 1):
        ga.evaluate(lambda w: evaluate_agent(w, env, sizes))
        best_vec, best_fit, best_idx = ga.best()
        mean_fit = statistics.mean(ga.fitness)
        passed = int(evaluate_passes(best_vec, env, sizes))
        print(f"Gen {gen:02d} | best={best_fit:7.2f} mean={mean_fit:7.2f} passes={passed}")
        ga.next_generation()

    # Final evaluation & save best
    ga.evaluate(lambda w: evaluate_agent(w, env, sizes))
    best_vec, best_fit, _ = ga.best()
    GeneticAlgorithm.save_vector(save_path, best_vec)
    final_passes = int(evaluate_passes(best_vec, env, sizes))
    print(f"Saved best genome to {save_path} (fitness={best_fit:.2f}, passes={final_passes})")


def evaluate_passes(weights: Sequence[float], env: Flappy1DEnv, sizes=(4, 8, 1)) -> int:
    model = MLP(sizes)
    model.load_from_vector(weights)
    obs, _ = env.reset()
    done = False
    last_info = {}
    while not done:
        out = model.forward(obs)[0]
        action = 1 if out > 0.0 else 0
        obs, _, done, info = env.step(action)
        last_info = info
    return int(last_info.get("passed", 0))


if __name__ == "__main__":
    run_training()

