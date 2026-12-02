"""Slender-cylinder correction of natural convection, Popiel (2008, Heat Transfer Eng. 29:521)."""
import numpy as np

from .thermal import PR


def popiel_factor(gr, H, D):
    """Ratio Nu_cylinder / Nu_plate for a vertical cylinder of height H and diameter D (m) at Grashof number gr."""
    B = 0.0571322 + 0.20305 * PR ** -0.43
    C = 0.9165 - 0.0043 * PR ** 0.5 + 0.01333 * np.log(PR) + 0.0004809 / PR
    return 1 + B * (32 ** 0.5 * gr ** -0.25 * H / D) ** C
