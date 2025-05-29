# flappy-neat

NEAT-style genetic algorithm to play a simple flappy bird clone. No pytorch/tensorflow, just vanilla python.

## what is this

Evolves a small neural net (4-8-1) to play flappy bird using a basic GA. Wanted to understand neuroevolution without all the framework overhead.

## running it

```bash
# train
python -c "from train import run_training; run_training(generations=15, pop_size=40)"

# watch it play
python -c "from play import play; play('best_genome.json', delay=0.03)"
```

## files

- `flappy_env.py` - the game env
- `mlp.py` - tiny feedforward net
- `genetic.py` - GA stuff (selection, crossover, mutation)
- `train.py` - training loop
- `play.py` - ascii visualizer

## how it works

Input: [y_pos, velocity, gap_center, distance_to_pipe] (normalized)
Output: flap or not (threshold at 0)

GA uses tournament selection + elitism. Usually learns to pass pipes after ~10-15 gens.

## notes

The env is 1D (just vertical movement) to keep it simple. Could extend to 2D but this was mostly for learning.
