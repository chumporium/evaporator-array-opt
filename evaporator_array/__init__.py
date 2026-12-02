"""Reduced-order model and NSGA-II optimization of 3D solar evaporator pillar arrays."""
from .materials import MATERIALS, pillar_material
from .model import A_POW_MAIN, LAM_F_MAX, Design, Scenario, make_design
from .optics import Frustum, SqFrustum
from .thermal import Material

__version__ = "1.0.0"
__all__ = ["A_POW_MAIN", "LAM_F_MAX", "MATERIALS", "Design", "Frustum", "Material", "Scenario", "SqFrustum",
           "make_design", "pillar_material"]
