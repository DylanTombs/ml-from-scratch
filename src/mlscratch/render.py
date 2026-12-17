"""Write a matplotlib animation to an mp4 file."""

from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation

SUFFIX = ".mp4"


def save(anim: FuncAnimation, path: str | Path, fps: int = 30, dpi: int = 100) -> Path:
    """Render ``anim`` to ``path`` (must end in .mp4) and close its figure."""
    if not isinstance(anim, FuncAnimation):
        raise TypeError(f"expected a FuncAnimation, got {type(anim).__name__}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    target = Path(path)
    if target.suffix.lower() != SUFFIX:
        raise ValueError(f"output must be an {SUFFIX} file, got '{target.name}'")
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=fps, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"])
    try:
        anim.save(target, writer=writer, dpi=dpi)
    finally:
        plt.close(anim._fig)
    return target
