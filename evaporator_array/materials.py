"""Wet pillar-material properties used in the material co-optimization (model values).

E_wet (Pa), strength_wet (Pa), rho_wet (kg m-3), d_fab_min (m, smallest manufacturable diameter), H_max (m),
k_wet (W m-1 K-1), alpha (-), K (m2), Pc (Pa).
"""
from .thermal import Material

_WOOD = dict(E_wet=7.2e9, strength_wet=34e6, rho_wet=1110.0, d_fab_min=0.008, H_max=0.4,
             k_wet=0.15, alpha=0.95, K=1e-12, Pc=1250.0)

MATERIALS = {
    "wood": dict(_WOOD),
    "woodfine": dict(_WOOD, d_fab_min=0.004),          # 4 mm wood rods
    "woodlowhyd": dict(_WOOD, K=1e-13, Pc=3950.0),     # Leverett-paired hydraulic variants
    "woodhighhyd": dict(_WOOD, K=1e-11, Pc=395.0),
    "carbwood": dict(E_wet=7.0e9, strength_wet=15e6, rho_wet=1150.0, d_fab_min=0.015, H_max=0.4,
                     k_wet=0.4, alpha=0.96, K=5e-12, Pc=3000.0),
    "pva": dict(E_wet=37e3, strength_wet=210e3, rho_wet=1030.0, d_fab_min=0.014, H_max=0.4,
                k_wet=0.35, alpha=0.96, K=1.9e-12, Pc=4800.0),
    "melamine": dict(E_wet=30e3, strength_wet=11e3, rho_wet=1000.0, d_fab_min=0.025, H_max=0.4,
                     k_wet=0.6, alpha=0.95, K=1.3e-9, Pc=1200.0),
    "cellulose": dict(E_wet=30e3, strength_wet=10e3, rho_wet=1000.0, d_fab_min=0.008, H_max=0.4,
                      k_wet=0.44, alpha=0.92, K=1.3e-12, Pc=1400.0),
}

BASE_PLATE = dict(k_base=0.3, alpha_base=0.95)


def pillar_material(key=None, liquid="water", w0=None):
    """Material for a table key (None = idealized wick) with the common base plate; w0 = feed salt mass fraction."""
    kw = {}
    if key is not None:
        mm = MATERIALS[key]
        kw = dict(k_m=mm["k_wet"], alpha=mm["alpha"], K=mm["K"], Pc=mm["Pc"], **BASE_PLATE)
    kw["liquid"] = liquid
    if w0 is not None:
        kw["w0"] = w0
    return Material(**kw)
