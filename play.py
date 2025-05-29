import time
from typing import Sequence

from .flappy_env import Flappy1DEnv, FlappyConfig
from .mlp import MLP
from .genetic import GeneticAlgorithm


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def ascii_board(
    y: float,
    gap_center: float,
    gap_size: float,
    height: float,
    dist: float,
    D: float,
    w: float,
    rows: int = 20,
    cols: int = 40,
    player_col: int = 4,
) -> str:
    """
    Draw a 2D board: player at a fixed column, pipe approaching from the right.
    - '#' = pipe body
    - 'o' = player
    - ' ' = free space (gap or sky)
    """

    def to_row(val: float) -> int:
        r = int((1.0 - (val / height)) * (rows - 1))
        return _clamp(r, 0, rows - 1)

    # Map world distance to screen column anchored at the player column.
    # When dist = D, pipe at right edge; when dist = 0, pipe at player_col;
    # when dist < 0, pipe moves left of player (may go off-screen).
    scale_right = max(1, (cols - 1) - player_col)
    pipe_col = int(player_col + (dist / D) * scale_right)
    pipe_w_cols = max(1, int(round((w / D) * scale_right)))

    gap_half = 0.5 * gap_size * height
    gap_top_r = to_row(gap_center + gap_half)
    gap_bot_r = to_row(gap_center - gap_half)
    # Ensure correct ordering for inclusive gap range
    gap_r_lo = min(gap_top_r, gap_bot_r)
    gap_r_hi = max(gap_top_r, gap_bot_r)
    player_r = to_row(y)

    # Initialize empty board
    grid = [[" " for _ in range(cols)] for _ in range(rows)]

    # Draw pipe
    for c in range(max(0, pipe_col), min(cols, pipe_col + pipe_w_cols)):
        for r in range(rows):
            if gap_r_lo <= r <= gap_r_hi:
                continue
            grid[r][c] = "#"

    # Draw player (over pipe if overlapping)
    pcol = _clamp(player_col, 0, cols - 1)
    grid[player_r][pcol] = "o"

    # Add borders
    top_border = "+" + ("-" * cols) + "+"
    bottom_border = top_border
    body = ["|" + "".join(row) + "|" for row in grid]

    return "\n".join([top_border, *body, bottom_border])


def play(path: str = "best_genome.json", delay: float = 0.03, max_steps: int = 500, rows: int = 20, cols: int = 40, seed: int | None = None):
    env = Flappy1DEnv(FlappyConfig(), seed=seed)
    vec = GeneticAlgorithm.load_vector(path)
    model = MLP((4, 8, 1))
    model.load_from_vector(vec)
    obs, _ = env.reset()
    done = False
    steps = 0
    while not done and steps < max_steps:
        out = model.forward(obs)[0]
        action = 1 if out > 0.0 else 0
        obs, reward, done, info = env.step(action)
        # Map normalized back to real units for drawing
        y_n, v_n, gap_n, dist_n = obs
        y_real = y_n * env.cfg.height
        gap_c = gap_n * env.cfg.height
        dist_real = (dist_n * (env.cfg.pipe_distance + env.cfg.pipe_width)) - env.cfg.pipe_width

        board = ascii_board(
            y=y_real,
            gap_center=gap_c,
            gap_size=env.cfg.pipe_gap,
            height=env.cfg.height,
            dist=dist_real,
            D=env.cfg.pipe_distance,
            w=env.cfg.pipe_width,
            rows=rows,
            cols=cols,
            player_col=4,
        )
        header = f"steps={steps} passed={info.get('passed', 0)} reward={reward:.2f} dist={dist_real:5.2f}"
        print("\x1b[2J\x1b[H" + header + "\n" + board)
        time.sleep(delay)
        steps += 1
    print("Done.")


if __name__ == "__main__":
    play()
