"""Viscosity and density of aqueous NaCl at 0.1 MPa.

Kestin, Khalifa and Correia, J. Phys. Chem. Ref. Data 10 (1981) 71 (viscosity); Rowe and Chou (1970) (density).
"""
import numpy as np

A_ = (3.324e-2, 3.624e-3, -1.879e-4)
B_ = (-3.96e-2, 1.02e-2, -7.02e-4)
AL = (1.2378, -1.303e-3, 3.06e-6, 2.55e-8)
RC_A = {-2: 1.006741e2, -1: -1.127522, 0: 5.916365e-3, 1: -1.035794e-5, 2: 9.270048e-9}
RC_B = {-2: 1.042948, -1: -1.1933677e-2, 0: 5.307535e-5, 1: -1.0688768e-7, 2: 8.492739e-11}
RC = dict(C=(1.23268e-9, -6.861928e-12, 0.0), D=(-2.5166e-3, 1.11766e-5, -1.70552e-8),
          E=(2.84851e-3, -1.54305e-5, 2.23982e-8), F=(-1.5106e-5, 8.4605e-8, -1.2715e-10),
          G=(2.7676e-5, -1.5694e-7, 2.3102e-10), H=(6.4633e-8, -4.1671e-10, 6.8599e-13))


def molal(w):
    """Molality (mol kg-1) from salt mass fraction w."""
    return w / (1 - w) / 0.058443


def mu_water_rel20(t):
    """Viscosity of pure water at t (C) relative to 20 C."""
    s = sum(a * (20 - t) ** (i + 1) for i, a in enumerate(AL))
    return 10 ** (s / (96 + t))


def mu_rel(w, t=25.0):
    """Brine viscosity relative to pure water at the same temperature t (C)."""
    m = molal(w)
    A = sum(a * m ** (i + 1) for i, a in enumerate(A_))
    B = sum(b * m ** (i + 1) for i, b in enumerate(B_))
    return 10 ** (A + B * np.log10(mu_water_rel20(t)))


def rho(w, t=25.0, p=0.1):
    """Brine density (kg m-3) at salt mass fraction w, temperature t (C) and pressure p (MPa)."""
    T = t + 273.15
    a = sum(c * T ** i for i, c in RC_A.items())
    b = sum(c * T ** i for i, c in RC_B.items())
    f = {k: sum(c * T ** i for i, c in enumerate(v)) for k, v in RC.items()}
    v = a - b * p - f["C"] * p ** 2 + w * f["D"] + w ** 2 * f["E"] - w * f["F"] * p - w ** 2 * f["G"] * p - 0.5 * f["H"] * p ** 2
    return 1.0 / v
