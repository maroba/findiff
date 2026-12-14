"""Creates the animations of the gallery in docs/source/images.

    python docs/source/gallery/make_animations.py

The examples write their animations with matplotlib. Here the files are
stored again with one palette for all frames and without dithering, which
makes them two to three times smaller.
"""

from pathlib import Path

import double_slit
import tunneling
from PIL import Image, ImageSequence

IMAGES = Path(__file__).resolve().parent.parent / "images"


def compress(path, colors):
    with Image.open(path) as animation:
        duration = animation.info.get("duration", 100)
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(animation)]
    # the last frame shows the most, so its colors serve all frames
    palette = frames[-1].quantize(colors=colors, dither=Image.Dither.NONE)
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=duration, loop=0
    )


if __name__ == "__main__":
    for example, colors in ((double_slit, 48), (tunneling, 32)):
        path = IMAGES / (example.__name__ + ".gif")
        example.animate(*example.simulate(), path)
        compress(path, colors)
        print(f"{path.name}: {path.stat().st_size // 1024} kB")
