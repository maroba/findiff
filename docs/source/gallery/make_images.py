"""Creates the images of the gallery in docs/source/images/gallery.

    python docs/source/gallery/make_images.py [name ...]

Without names, all examples are run. Every example writes its figure or
animation itself. Here the images are stored again with a palette, which
makes them two to three times smaller, and a small preview image for the
overview page is added.
"""

import importlib
import sys
from pathlib import Path

from PIL import Image, ImageSequence

IMAGES = Path(__file__).resolve().parent.parent / "images" / "gallery"

FIGURES = [
    "convergence",
    "error_estimate",
    "boundary_layer",
    "short_waves",
    "kepler",
    "critical_points",
    "curvature",
    "edges",
    "field_lines",
    "vortices",
    "polar",
    "ocean_fronts",
    "stencils",
    "matrices",
    "oscillator",
    "laplace_poisson",
    "heat_plate",
    "advection_diffusion",
    "heat_equation",
    "bratu",
    "fisher_kpp",
    "allen_cahn",
    "stiff_integrators",
    "adi",
    "absorbing_layers",
    "drum",
    "double_well",
    "coefficients",
    "error_along_grid",
    "modified_wavenumber",
    "boundary_stability",
    "stability_regions",
    "fill_in",
    "multigrid",
    "matrix_free",
    "difference_calculus",
    "noisy_data",
    "helmholtz",
    "strain",
    "ground_temperature",
    "hydrogen",
    "capacitor",
    "projection",
    "advection_schemes",
    "flux_limiters",
    "burgers",
    "filtering",
    "mehrstellen",
    "periodic_peak",
    "cylinder_flow",
    "embedded_boundary",
    "sbp_advection",
    "fractional",
    "staggered_compact",
    "layered_wall",
    "timoshenko_beam",
    "stokes",
    "finite_volume",
    "ball_modes",
    "step_size",
]
# name: number of colors of the palette
ANIMATIONS = {
    "double_slit": 48,
    "tunneling": 32,
    "dispersion": 32,
    "plucked_string": 32,
    "yee_cavity": 32,
    "gray_scott": 48,
}

PREVIEW_SIZE = (480, 320)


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


def shrink(path):
    """Stores a figure with a palette of 256 colors, which halves its size."""
    with Image.open(path) as image:
        figure = image.convert("RGB")
    figure.quantize(colors=256, dither=Image.Dither.NONE).save(path, optimize=True)


def preview(path):
    """Writes the image, or the last frame of the animation, in a small size
    on a white background of the same shape for all examples."""
    with Image.open(path) as image:
        image.seek(getattr(image, "n_frames", 1) - 1)
        frame = image.convert("RGB")
    frame.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", PREVIEW_SIZE, "white")
    canvas.paste(
        frame,
        ((PREVIEW_SIZE[0] - frame.width) // 2, (PREVIEW_SIZE[1] - frame.height) // 2),
    )
    canvas = canvas.quantize(colors=128, dither=Image.Dither.NONE)
    canvas.save(path.with_name(path.stem + "_preview.png"), optimize=True)


def make(name):
    example = importlib.import_module(name)
    if name in ANIMATIONS:
        path = IMAGES / (name + ".gif")
        example.animate(*example.simulate(), path)
        compress(path, ANIMATIONS[name])
    else:
        path = IMAGES / (name + ".png")
        example.plot(example.compute(), path)
        shrink(path)
    preview(path)
    print(f"{path.name}: {path.stat().st_size // 1024} kB")


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES + list(ANIMATIONS):
        make(name)
