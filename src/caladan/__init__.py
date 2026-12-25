"""Periodic optical structures for PCSEL modeling."""

from importlib.metadata import version as _version

from .beam import FarField, Stokes, solve_far_field
from .burning import (
    ModeLimit,
    OperatingPoint,
    solve_mode_limit,
    solve_operating_point,
)
from .carriers import CarrierMap, GainMedium, solve_carriers
from .cell import CellField, solve_cell_field
from .coefficients import CouplingCoefficients, coupling_coefficients
from .convergence import Convergence, Estimate, Study, check_convergence
from .coupling import Coupling, solve_coupling
from .finite import FiniteMode, solve_finite
from .gds import write_gds
from .geometry import (
    Circle,
    Ellipse,
    EquilateralTriangle,
    Lattice,
    Layer,
    Material,
    Polygon,
    RightIsoscelesTriangle,
    Structure,
    liang_indices,
)
from .lasing import (
    LasingModes,
    ThresholdGain,
    solve_lasing,
    solve_threshold_gain,
)
from .materials import algaas_index
from .mode import (
    BraggReference,
    TEMode,
    solve_bragg,
    solve_dispersive_bragg,
    solve_te,
    solve_te_modes,
)
from .output import LightCurrent, Linewidth, solve_light_current, solve_linewidth
from .periodic import PeriodicMode, solve_bands, solve_periodic, track_modes
from .sensitivity import Sensitivity, solve_sensitivities
from .stack import Incidence, StackResponse, solve_source, solve_stack
from .storage import SavedResults, load_results, save_results
from .tracking import FiniteTrack, track_finite_modes

__version__ = _version("caladan")

__all__ = [
    "__version__",
    "BraggReference",
    "CarrierMap",
    "CellField",
    "Circle",
    "Convergence",
    "Coupling",
    "CouplingCoefficients",
    "Ellipse",
    "Estimate",
    "EquilateralTriangle",
    "FarField",
    "FiniteMode",
    "FiniteTrack",
    "GainMedium",
    "Incidence",
    "Lattice",
    "LasingModes",
    "LightCurrent",
    "Linewidth",
    "Layer",
    "Material",
    "ModeLimit",
    "OperatingPoint",
    "PeriodicMode",
    "Polygon",
    "RightIsoscelesTriangle",
    "SavedResults",
    "Sensitivity",
    "StackResponse",
    "Stokes",
    "Structure",
    "Study",
    "TEMode",
    "ThresholdGain",
    "algaas_index",
    "check_convergence",
    "coupling_coefficients",
    "liang_indices",
    "load_results",
    "save_results",
    "solve_bands",
    "solve_bragg",
    "solve_carriers",
    "solve_cell_field",
    "solve_coupling",
    "solve_dispersive_bragg",
    "solve_far_field",
    "solve_finite",
    "solve_lasing",
    "solve_light_current",
    "solve_linewidth",
    "solve_mode_limit",
    "solve_operating_point",
    "solve_periodic",
    "solve_sensitivities",
    "solve_source",
    "solve_stack",
    "solve_te",
    "solve_te_modes",
    "solve_threshold_gain",
    "track_finite_modes",
    "track_modes",
    "write_gds",
]
