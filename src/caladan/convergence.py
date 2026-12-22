"""Error of a finite cavity from each numerical setting."""

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import c

from .coupling import Coupling, _tail, solve_coupling
from .finite import FiniteMode, solve_finite
from .geometry import Structure, _integer
from .lasing import _sample, solve_lasing
from .mode import solve_bragg

NAMES = ("wavelength", "power_loss", "margin")


@dataclass(frozen=True, slots=True)
class Estimate:
    """Converged value of one result, and the error at the setting in use.

    error is the result in use minus the converged value. uncertainty is that of the
    converged value: the distance to the finest result. All three are nan if the
    results do not settle, and spread is then the only guide. It is the difference
    between the largest and the smallest result.
    """

    value: float
    error: float
    uncertainty: float
    spread: float

    @property
    def converged(self) -> bool:
        """Whether the results settle well enough to extrapolate them."""
        return math.isfinite(self.value)


@dataclass(frozen=True, slots=True)
class Study:
    """Results for three values of one setting, of which the second is in use.

    wavelength is the vacuum wavelength of the lasing mode in metres, power_loss its
    loss and margin the extra loss of the next mode, both in inverse metres.
    """

    setting: str
    values: tuple[int, int, int]
    wavelength: tuple[float, float, float]
    power_loss: tuple[float, float, float]
    margin: tuple[float, float, float]

    def estimate(self, name: str) -> Estimate:
        """Estimate the converged wavelength, power_loss or margin."""
        if name not in NAMES:
            raise ValueError(f"name must be one of {', '.join(NAMES)}")
        first, used, last = getattr(self, name)
        spread = max(first, used, last) - min(first, used, last)
        before, after = used - first, last - used
        # Why: Smaller changes than this are rounding errors.
        if spread <= 1e-7 * abs(last):
            return Estimate(last, used - last, abs(after), spread)
        # Why: The settings grow by a constant factor, so an error that is a power of
        # Why: the setting shrinks by a constant ratio.
        ratio = after / before if before else math.inf
        if not abs(ratio) <= 0.75:
            return Estimate(math.nan, math.nan, math.nan, spread)
        value = last + after * ratio / (1 - ratio)
        return Estimate(value, used - value, abs(last - value), spread)


@dataclass(frozen=True, slots=True)
class Convergence:
    """Studies of the quadrature order, the Fourier cutoff and the sections."""

    order: Study
    cutoff: Study
    sections: Study

    def __str__(self) -> str:
        lines = [
            "setting    values          result       in use   converged       error"
        ]
        # Why: Nanometres and inverse centimetres are the usual units of a report.
        scales = {"wavelength": (1e9, "nm"), "power_loss": (0.01, "/cm")}
        for study in (self.order, self.cutoff, self.sections):
            label = f"{study.setting:<9}  {', '.join(map(str, study.values)):<14}"
            for name in NAMES:
                scale, unit = scales.get(name, (0.01, "/cm"))
                used = scale * getattr(study, name)[1]
                estimate = study.estimate(name)
                row = f"{label}  {name:<10}  {used:9.4f}"
                if estimate.converged:
                    row += f"  {scale * estimate.value:10.4f}"
                    row += f"  {scale * estimate.error:+10.5f} {unit}"
                else:
                    row += f"  not settled, spread {scale * estimate.spread:.4f} {unit}"
                lines.append(row)
                label = " " * 25
        return "\n".join(lines)


def check_convergence(
    structure: Structure,
    length: float | tuple[float, float],
    *,
    order: int = 16,
    cutoff: int | None = None,
    sections: int = 28,
    mode: int | None = None,
    reflectivity: complex | tuple[complex, ...] = 0,
) -> Convergence:
    """Vary each numerical setting of a cavity alone and follow its two lowest modes.

    The arguments are those of solve_coupling and solve_lasing, with the values in
    use. order and cutoff are halved and doubled, and sections changes by a factor of
    √2 each way. sections is the number per side, also for a rectangle. Without
    cutoff, the extrapolation of solve_coupling is checked instead of a plain sum.
    Raise RuntimeError if a mode cannot be followed.

    The study covers numerical errors. It says nothing about the model itself.
    """
    order = _integer(order, "quadrature order", 2)
    sections = _integer(sections, "sections", 20)
    middle = 20 if cutoff is None else _integer(cutoff, "cutoff", 2)
    reference = solve_bragg(structure, mode=mode)

    def couple(order, cutoff=cutoff):
        return solve_coupling(structure, order=order, cutoff=cutoff, mode=mode)

    used = couple(order)
    modes = solve_lasing(
        used, length, sections=sections, reflectivity=reflectivity
    ).modes[:2]

    def results(coupling, count):
        first, second = (
            _follow(m, coupling, length, count, reflectivity) for m in modes
        )
        k = (reference.omega / c) + first.detuning / reference.effective_index
        return math.tau / k, first.power_loss, second.power_loss - first.power_loss

    def study(name, values, cases):
        columns = zip(*(results(*case) for case in cases), strict=True)
        return Study(name, values, *(tuple(map(float, x)) for x in columns))

    orders = (order // 2, order, 2 * order)
    cutoffs = (middle // 2, middle, 2 * middle)
    # Why: The largest sum contains all smaller ones.
    full = couple(order, 2 * middle)
    counts = tuple(round(sections * f) for f in (math.sqrt(0.5), 1, math.sqrt(2)))
    return Convergence(
        study("order", orders, [(couple(n), sections) for n in orders]),
        study(
            "cutoff",
            cutoffs,
            [(_truncate(full, n, cutoff is None), sections) for n in cutoffs],
        ),
        study("sections", counts, [(used, n) for n in counts]),
    )


def _truncate(coupling: Coupling, cutoff: int, extrapolate: bool) -> Coupling:
    """Return the coupling that solve_coupling gives with a smaller cutoff."""
    orders = {
        (m, n): v
        for (m, n), v in coupling.orders.items()
        if max(abs(m), abs(n)) <= cutoff
    }
    return replace(
        coupling, orders=orders, tail=_tail(orders, cutoff) if extrapolate else None
    )


def _follow(mode: FiniteMode, coupling, length, sections, reflectivity) -> FiniteMode:
    """Find the same mode for another coupling matrix or grid."""
    # Why: In a reciprocal cavity the adjoint mode has all waves reversed, which gives
    # Why: the first-order change of the value.
    fields = mode.fields.reshape(4, -1)
    adjoint = fields[[1, 0, 3, 2]]
    change = np.sum(adjoint * ((coupling.total - mode.coupling.total) @ fields))
    candidates = solve_finite(
        coupling,
        length,
        sections=sections,
        target=mode.value + mode.scale * change / np.sum(adjoint * fields),
        count=6,
        reflectivity=reflectivity,
    )
    sample = _sample(mode)
    overlaps = [abs(np.vdot(sample, _sample(m))) for m in candidates]
    if max(overlaps) < 0.7:
        raise RuntimeError(
            f"cannot follow the mode at {mode.value:.4f} to {sections} sections"
        )
    return candidates[int(np.argmax(overlaps))]
