import os
import statistics
from typing import Iterable, List, Sequence

from .flappy_env import Flappy1DEnv, FlappyConfig
from .mlp import MLP
from .genetic import GeneticAlgorithm, GAConfig
from .train import evaluate_agent, evaluate_passes
from .play import play as play_once
from .gif_demo import frames_for_genome, compose_side_by_side, save_gif, RenderCfg


def train_with_snapshots(
    generations: int = 15,
    pop_size: int = 40,
    snapshot_gens: Sequence[int] = (1, 5, 10, 15),
    seed: int | None = 42,
    snapshot_dir: str = "snapshots",
    sizes=(4, 8, 1),
):
    os.makedirs(snapshot_dir, exist_ok=True)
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

    saved: dict[int, str] = {}

    for gen in range(1, generations + 1):
        ga.evaluate(lambda w: evaluate_agent(w, env, sizes))
        best_vec, best_fit, _ = ga.best()
        mean_fit = statistics.mean(ga.fitness)
        passed = int(evaluate_passes(best_vec, env, sizes))
        print(f"Gen {gen:02d} | best={best_fit:7.2f} mean={mean_fit:7.2f} passes={passed}")

        if gen in snapshot_gens:
            path = os.path.join(snapshot_dir, f"gen_{gen:03d}.json")
            GeneticAlgorithm.save_vector(path, best_vec)
            saved[gen] = path

        ga.next_generation()

    # Save final snapshot too if not included
    ga.evaluate(lambda w: evaluate_agent(w, env, sizes))
    best_vec, best_fit, _ = ga.best()
    final_path = os.path.join(snapshot_dir, f"gen_{generations:03d}.json")
    if generations not in saved:
        GeneticAlgorithm.save_vector(final_path, best_vec)
        saved[generations] = final_path
    return saved


def snapshot_metrics(paths: dict[int, str], demo_seed: int = 999, sizes=(4, 8, 1)) -> List[tuple[int, float, int]]:
    env = Flappy1DEnv(FlappyConfig(), seed=demo_seed)
    rows: List[tuple[int, float, int]] = []
    for gen in sorted(paths.keys()):
        vec = GeneticAlgorithm.load_vector(paths[gen])
        fit = evaluate_agent(vec, env, sizes)
        passes = int(evaluate_passes(vec, env, sizes))
        rows.append((gen, fit, passes))
    return rows


def run_experiment(
    generations: int = 15,
    pop_size: int = 40,
    snapshot_gens: Sequence[int] = (1, 5, 10, 15),
    train_seed: int | None = 42,
    demo_seed: int = 999,
    snapshot_dir: str = "snapshots",
    show_demos: bool = True,
    showcase_gens: Sequence[int] = (1, 10, 15),
    steps_per_demo: int = 8,
    rows: int = 16,
    cols: int = 46,
):
    print("== Training with snapshots ==")
    paths = train_with_snapshots(
        generations=generations,
        pop_size=pop_size,
        snapshot_gens=snapshot_gens,
        seed=train_seed,
        snapshot_dir=snapshot_dir,
    )

    print("\n== Snapshot metrics on a fixed demo seed ==")
    metrics = snapshot_metrics(paths, demo_seed=demo_seed)
    for gen, fit, passes in metrics:
        print(f"gen {gen:03d}: fitness={fit:7.2f} passes={passes}")

    if show_demos:
        print("\n== Short demos (same seed, few steps) ==")
        for gen in showcase_gens:
            if gen not in paths:
                continue
            print(f"\n--- Demo for gen {gen} ---")
            play_once(paths[gen], delay=0.0, max_steps=steps_per_demo, rows=rows, cols=cols, seed=demo_seed)

    return paths


def make_comparison_gif(paths: dict[int, str], gens: Sequence[int], out_path: str = "comparison.gif", steps: int = 240, seed: int = 2025):
    cfg = RenderCfg(width=320, height=220)
    seqs = []
    labels = []
    for g in gens:
        if g not in paths:
            continue
        vec = GeneticAlgorithm.load_vector(paths[g])
        frames = frames_for_genome(vec, steps=steps, seed=seed, cfg=cfg)
        seqs.append(frames)
        labels.append(f"gen {g}")
    composed = compose_side_by_side(seqs, labels)
    save_gif(composed, out_path)
    print(f"Saved GIF to {out_path} ({len(composed)} frames)")


if __name__ == "__main__":
    run_experiment()
