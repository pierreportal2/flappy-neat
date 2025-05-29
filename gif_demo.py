from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from .flappy_env import Flappy1DEnv, FlappyConfig
from .mlp import MLP
from .genetic import GeneticAlgorithm


@dataclass
class RenderCfg:
    width: int = 360
    height: int = 240
    bg: Tuple[int, int, int] = (20, 20, 24)
    pipe: Tuple[int, int, int] = (60, 200, 90)
    gap: Tuple[int, int, int] = (20, 20, 24)
    player: Tuple[int, int, int] = (230, 70, 70)
    text: Tuple[int, int, int] = (230, 230, 230)
    player_x_frac: float = 0.15  # relative X position of player
    line_w: int = 2
    font_size: int = 12


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSansMono.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_frame(env: Flappy1DEnv, label: str, cfg: RenderCfg) -> Image.Image:
    W, H = cfg.width, cfg.height
    img = Image.new("RGB", (W, H), cfg.bg)
    drw = ImageDraw.Draw(img)
    font = _load_font(cfg.font_size)

    # World -> screen mapping
    px = int(cfg.player_x_frac * W)
    # Convert current env state from normalized observation back to world units
    y = env.y  # in [0, height]
    gap_center = env.gap_center
    gap_half = 0.5 * env.cfg.pipe_gap * env.cfg.height
    top = gap_center + gap_half
    bot = gap_center - gap_half

    # Map vertical values to pixels (y=0 at bottom -> invert for screen)
    def y_to_px(yv: float) -> int:
        yv = max(0.0, min(env.cfg.height, yv))
        return int((1.0 - yv / env.cfg.height) * (H - 1))

    # Pipe x from distance
    # dist = 0 -> at player x; dist = D -> at right edge
    D = env.cfg.pipe_distance
    w = env.cfg.pipe_width
    pipe_x = int(px + (env.dist / D) * (W - px - 1))
    pipe_w_px = max(2, int((w / D) * (W - px - 1)))

    # Draw pipe as two rectangles leaving a gap
    gap_top = y_to_px(top)
    gap_bot = y_to_px(bot)
    y1, y2 = sorted((gap_top, gap_bot))
    # Left/right of pipe
    x1 = pipe_x
    x2 = min(W - 1, pipe_x + pipe_w_px)
    # Top pipe
    drw.rectangle([x1, 0, x2, max(0, y1 - 1)], fill=cfg.pipe)
    # Bottom pipe
    drw.rectangle([x1, min(H - 1, y2 + 1), x2, H - 1], fill=cfg.pipe)

    # Draw player as a circle
    py = y_to_px(y)
    r = 5
    drw.ellipse([px - r, py - r, px + r, py + r], fill=cfg.player)

    # HUD text
    hud = f"steps={env.steps} passed={env.passed} v={env.v:+.3f}"
    drw.text((6, 6), f"{label} | {hud}", fill=cfg.text, font=font)
    return img


def frames_for_genome(vec: Sequence[float], steps: int, seed: int, cfg: RenderCfg) -> List[Image.Image]:
    env = Flappy1DEnv(FlappyConfig(), seed=seed)
    model = MLP((4, 8, 1))
    model.load_from_vector(vec)
    obs, _ = env.reset(seed)
    frames: List[Image.Image] = []
    for _ in range(steps):
        out = model.forward(obs)[0]
        action = 1 if out > 0.0 else 0
        obs, _r, done, _info = env.step(action)
        frames.append(render_frame(env, label="", cfg=cfg))
        if done:
            break
    return frames


def compose_side_by_side(rows: List[List[Image.Image]], labels: List[str]) -> List[Image.Image]:
    # Pad each sequence to the max length by repeating last frame
    max_len = max(len(r) for r in rows)
    for i, seq in enumerate(rows):
        if not seq:
            continue
        last = seq[-1]
        while len(seq) < max_len:
            # Copy to avoid shared references
            seq.append(last.copy())

    # Compose frames horizontally with labels
    composed: List[Image.Image] = []
    n = len(rows)
    widths = [seq[0].width if seq else 0 for seq in rows]
    heights = [seq[0].height if seq else 0 for seq in rows]
    total_w = sum(widths) + max(0, n - 1) * 4
    H = max(heights) if heights else 0
    font = _load_font(12)

    for t in range(max_len):
        canvas = Image.new("RGB", (total_w, H), (12, 12, 14))
        x = 0
        for i, seq in enumerate(rows):
            if not seq:
                continue
            frame = seq[t]
            canvas.paste(frame, (x, 0))
            # Label overlay in each pane
            drw = ImageDraw.Draw(canvas)
            drw.text((x + 6, 6), labels[i], fill=(230, 230, 230), font=font)
            x += frame.width + 4
        composed.append(canvas)
    return composed


def save_gif(frames: List[Image.Image], out_path: str, duration_ms: int = 60):
    if not frames:
        raise ValueError("No frames to save")
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        optimize=False,
        loop=0,
        duration=duration_ms,
        format="GIF",
        disposal=2,
    )

