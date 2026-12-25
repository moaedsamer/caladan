"""Translate a Caladan structure into full-wave geometry in units of |a1|."""

import math

import numpy as np

import caladan as cal


def _layers(structure):
    if structure.lower is None or structure.upper is None:
        raise ValueError("specify both exterior materials")
    return structure.layers


def _vertices(hole, a):
    p = hole.outline() / a
    x, y = p.T
    if x @ np.roll(y, -1) < y @ np.roll(x, -1):
        p = p[::-1]
    return p


def s4_simulation(structure, requested):
    """Return an unexcited S4 simulation, incident from below and exiting above."""
    import S4

    layers = _layers(structure)
    lattice = structure.lattice
    a = math.hypot(*lattice.a1)
    basis = tuple((x / a, y / a) for x, y in (lattice.a1, lattice.a2))
    sim = S4.New(Lattice=basis, NumBasis=requested)

    def material(name, medium):
        sim.SetMaterial(Name=name, Epsilon=medium.epsilon)
        return name

    sim.AddLayer(
        Name="incident", Thickness=0, Material=material("lower", structure.lower)
    )
    for i, layer in enumerate(layers):
        name = f"film{i}"
        sim.AddLayer(
            Name=name,
            Thickness=layer.thickness / a,
            Material=material(f"host{i}", layer.material),
        )
        for j, hole in enumerate(layer.holes):
            fill = material(f"hole{i}_{j}", hole.material)
            center = tuple(x / a for x in hole.center)
            if isinstance(hole, cal.Circle):
                sim.SetRegionCircle(
                    Layer=name, Material=fill, Center=center, Radius=hole.radius / a
                )
            elif isinstance(hole, cal.Ellipse):
                sim.SetRegionEllipse(
                    Layer=name,
                    Material=fill,
                    Center=center,
                    Angle=math.degrees(hole.angle),
                    Halfwidths=(hole.radius_x / a, hole.radius_y / a),
                )
            else:
                vertices = tuple(map(tuple, _vertices(hole, a)))
                sim.SetRegionPolygon(
                    Layer=name, Material=fill, Center=(0, 0), Angle=0, Vertices=vertices
                )
    sim.AddLayer(Name="exit", Thickness=0, Material=material("upper", structure.upper))
    return sim


def meep_geometry(structure, padding):
    """Return (cell size, geometry) for a rectangular periodic cell.

    The stack is centered at z=0. Padding on each side includes any PML and
    uses units of |a1|. Use periodic x and y boundaries. Elliptical cylinders
    are inscribed 360-sided prisms. Only real, positive permittivities are supported.
    """
    import meep as mp

    layers = _layers(structure)
    (a, y), (x, b) = structure.lattice.a1, structure.lattice.a2
    if x or y or a <= 0 or b <= 0:
        raise ValueError("Meep needs an axis-aligned rectangular lattice")
    if not math.isfinite(padding) or padding <= 0:
        raise ValueError("padding must be positive and finite")
    total = sum(layer.thickness for layer in layers) / a
    cell = mp.Vector3(1, b / a, total + 2 * padding)
    geometry = []

    def medium(m):
        if m.epsilon.imag or m.epsilon.real <= 0:
            raise ValueError("Meep needs positive real permittivity")
        return mp.Medium(epsilon=m.epsilon.real)

    def block(z, height, m):
        geometry.append(
            mp.Block(
                size=mp.Vector3(mp.inf, mp.inf, height),
                center=mp.Vector3(0, 0, z + height / 2),
                material=medium(m),
            )
        )

    z = -total / 2
    block(z - padding, padding, structure.lower)
    for layer in layers:
        height = layer.thickness / a
        block(z, height, layer.material)
        for hole in layer.holes:
            fill = medium(hole.material)
            if isinstance(hole, cal.Circle):
                cx, cy = hole.center
                geometry.append(
                    mp.Cylinder(
                        hole.radius / a,
                        height=height,
                        center=mp.Vector3(cx / a, cy / a, z + height / 2),
                        material=fill,
                    )
                )
            else:
                vertices = [mp.Vector3(u, v, z) for u, v in _vertices(hole, a)]
                geometry.append(
                    mp.Prism(
                        vertices, height=height, axis=mp.Vector3(0, 0, 1), material=fill
                    )
                )
        z += height
    block(z, padding, structure.upper)
    return cell, geometry
