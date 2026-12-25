"""The radiative Q of Caladan's modes, defined once for every benchmark."""

import math

import numpy as np
from scipy.constants import c


def radiative_q(mode, reference, terms):
    """Return ω over the rate at which radiation alone drains the mode's energy.

    A power loss 2α per length drains energy at the rate 2α c / n_g, with the group
    index n_g, so Q = ω n_g / (2α c). It equals f / (2 |Im f|) of a complex resonance
    frequency f. Only the power that leaves through both surfaces counts. The
    power_loss of the mode would also include absorption. Q is infinite for a mode
    that radiates no more than rounding errors.
    """
    waves = mode.amplitudes
    radiated = np.vdot(waves, (terms.upward + terms.downward) @ waves).real
    loss = radiated / np.vdot(waves, waves).real
    k = mode.omega / c
    return k * reference.group_index / loss if loss > 1e-12 * k else math.inf
