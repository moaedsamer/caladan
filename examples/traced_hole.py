"""Trace a rounded hole in a gray-scale image and use it as a polygon.

Run `python examples/traced_hole.py`. Replace `image()` with your micrograph,
its pixel size and the pixel coordinates of the hole center.
"""

import math

import numpy as np
from scipy.ndimage import map_coordinates

import caladan as cal

PERIOD = 295e-9
PIXEL = 1e-9


def image():
    """Return a synthetic micrograph of a dark triangular hole with round corners."""
    y, x = (np.indices((295, 295)) - 147) * PIXEL
    angles = math.tau * np.arange(3)[:, None, None] / 3
    # Why: A soft maximum of the three side distances rounds the corners.
    sides = (np.cos(angles) * -x + np.sin(angles) * y) / 8e-9
    distance = 8e-9 * np.log(np.sum(np.exp(sides), axis=0)) - 45e-9
    return 1 / (1 + np.exp(-distance / 2e-9)), (147, 147)


def trace(picture, center, count):
    """Return count outline points where the gray level crosses halfway.

    Every ray from the center must cross the outline once.
    """
    level = (picture.min() + picture.max()) / 2
    row, column = center
    radii = np.arange(0, min(picture.shape) / 2 - 1, 0.25)
    vertices = []
    for angle in math.tau * np.arange(count) / count:
        c, s = math.cos(angle), math.sin(angle)
        samples = map_coordinates(
            picture, [row + radii * s, column + radii * c], order=1
        )
        i = np.argmax(samples > level)
        radius = np.interp(level, samples[i - 1 : i + 1], radii[i - 1 : i + 1])
        vertices.append((radius * c * PIXEL, radius * s * PIXEL))
    return vertices


def main():
    gaas = cal.Material("GaAs", 3.5)
    air = cal.Material("air", 1)
    picture, center = image()
    print("vertices  coefficient (1, 0)  coefficient (2, 0)")
    for count in (12, 24, 48, 96, 192):
        hole = cal.Polygon(trace(picture, center, count), air)
        structure = cal.Structure(
            cal.Lattice.square(PERIOD), [cal.Layer(gaas, 150e-9, pattern=hole)]
        )
        first, second = (structure.epsilon_fourier(0, m, 0) for m in (1, 2))
        print(f"{count:8}  {first:.4f}  {second:.4f}")


if __name__ == "__main__":
    main()
