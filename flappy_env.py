import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class FlappyConfig:
    height: float = 1.0            # Vertical space [0, height]
    gravity: float = -0.0035       # Constant downward acceleration per step
    flap_strength: float = 0.045   # Upward velocity added when flapping
    max_speed: float = 0.08        # Clamp vertical speed
    pipe_gap: float = 0.24         # Size of the gap as a fraction of height
    pipe_width: float = 0.08       # Thickness of the pipe overlap window (x)
    pipe_distance: float = 1.0     # Distance to next pipe after one passes
    pipe_speed: float = 0.025      # Speed the pipe approaches the player
    max_steps: int = 2000          # Safety cap on episode length
    gap_margin: float = 0.05       # Avoid gaps too close to top/bottom
    # Harder dynamics: drift the gap center slightly each step (as fraction of height)
    gap_move_std: float = 0.003
    # Randomize starting height a bit (fraction of height)
    start_y_jitter: float = 0.06
    living_reward: float = 0.1     # Small reward each alive step
    pass_reward: float = 1.0       # Bonus for passing a pipe


class Flappy1DEnv:
    """
    Minimal 1D “Flappy” environment.

    - Player has vertical position y in [0, height] and vertical velocity v.
    - At each step, a pipe with a vertical gap approaches from the right at
      fixed speed. The player is at x=0.
    - When the pipe overlaps the player (leading edge within pipe_width),
      the player must be within the gap region or it is game over.

    Observation (4 floats):
      [ y_norm, v_norm, gap_center_norm, dist_norm ]
    Action: 0 = no flap, 1 = flap (adds upward velocity)
    """

    def __init__(self, config: FlappyConfig | None = None, seed: int | None = None):
        self.cfg = config or FlappyConfig()
        self.rng = random.Random(seed)
        self.reset()

    def reset(self, seed: int | None = None) -> Tuple[Tuple[float, float, float, float], Dict]:
        if seed is not None:
            self.rng = random.Random(seed)
        # Start near center with some jitter
        jitter = self.cfg.start_y_jitter * self.cfg.height
        self.y = self.cfg.height * 0.5 + self.rng.uniform(-jitter, jitter)
        self.v = 0.0
        self.steps = 0
        self.dist = self.cfg.pipe_distance
        self.gap_center = self._sample_gap_center()
        self.passed = 0
        obs = self._obs()
        return obs, {"passed": self.passed}

    def step(self, action: int) -> Tuple[Tuple[float, float, float, float], float, bool, Dict]:
        # Apply action (flap)
        if action == 1:
            self.v += self.cfg.flap_strength

        # Physics update
        self.v += self.cfg.gravity
        # Clamp velocity
        if self.v > self.cfg.max_speed:
            self.v = self.cfg.max_speed
        if self.v < -self.cfg.max_speed:
            self.v = -self.cfg.max_speed
        self.y += self.v

        # Update pipe distance
        self.dist -= self.cfg.pipe_speed

        # Make gap move a little each step for the active pipe
        if self.cfg.gap_move_std > 0.0 and self.dist >= -self.cfg.pipe_width:
            self.gap_center += self.rng.gauss(0.0, self.cfg.gap_move_std * self.cfg.height)
            # Clamp gap center within margins
            margin = self.cfg.gap_margin * self.cfg.height
            lo = margin + 0.5 * self.cfg.pipe_gap * self.cfg.height
            hi = self.cfg.height - margin - 0.5 * self.cfg.pipe_gap * self.cfg.height
            if self.gap_center < lo:
                self.gap_center = lo
            if self.gap_center > hi:
                self.gap_center = hi

        done = False
        reward = self.cfg.living_reward

        # Check boundaries
        if self.y <= 0.0 or self.y >= self.cfg.height:
            done = True

        # Check collision with pipe when overlapping player (leading edge in [-w, 0])
        if not done:
            if -self.cfg.pipe_width <= self.dist <= 0.0:
                gap_half = 0.5 * self.cfg.pipe_gap * self.cfg.height
                if abs(self.y - self.gap_center) > gap_half:
                    done = True

        # If the pipe fully passed, count and spawn a new one
        if not done and self.dist < -self.cfg.pipe_width:
            self.passed += 1
            reward += self.cfg.pass_reward
            self.dist = self.cfg.pipe_distance
            self.gap_center = self._sample_gap_center()

        self.steps += 1
        if self.steps >= self.cfg.max_steps:
            done = True

        obs = self._obs()
        info = {"passed": self.passed}
        return obs, reward, done, info

    # --- Helpers ---
    def _sample_gap_center(self) -> float:
        margin = self.cfg.gap_margin * self.cfg.height
        lo = margin + 0.5 * self.cfg.pipe_gap * self.cfg.height
        hi = self.cfg.height - margin - 0.5 * self.cfg.pipe_gap * self.cfg.height
        return self.rng.uniform(lo, hi)

    def _obs(self) -> Tuple[float, float, float, float]:
        # Normalize values to [0,1] or small ranges
        y_norm = self.y / self.cfg.height
        v_norm = 0.5 + self.v / (2.0 * self.cfg.max_speed)  # map [-max,max] -> [0,1]
        gap_norm = self.gap_center / self.cfg.height
        # dist in [-w, D] -> map to [0,1]
        D = self.cfg.pipe_distance
        w = self.cfg.pipe_width
        dist_norm = (self.dist + w) / (D + w)
        # Clip for safety
        if dist_norm < 0.0:
            dist_norm = 0.0
        if dist_norm > 1.0:
            dist_norm = 1.0
        return (y_norm, v_norm, gap_norm, dist_norm)
