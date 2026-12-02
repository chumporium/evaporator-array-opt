"""Beam-theory strength checks of wet round frustum pillars: self-weight buckling, wind bending, tip deflection.

Diameter d(z) = d_b + (d_t - d_b) z / H; SI units.
"""
import numpy as np
from scipy.linalg import eigh

G_ACC, RHO_AIR = 9.81, 1.2


def section(db, dt, H, n):
    """Nodes z (m), diameter (m), area (m2) and second moment of area (m4) at n + 1 stations."""
    z = np.linspace(0.0, H, n + 1)
    d = db + (dt - db) * z / H
    return z, d, np.pi * d ** 2 / 4, np.pi * d ** 4 / 64


def buckling_factor(db, dt, H, E, rho_w, n=200):
    """Gravity multiplier at self-weight buckling (Greenhill problem, clamped base, free tip), Rayleigh-Ritz."""
    z, d, A, I = section(db, dt, H, n)
    dz = H / n
    q = rho_w * G_ACC * A
    N = np.concatenate([np.cumsum(0.5 * (q[1:] + q[:-1])[::-1] * dz)[::-1], [0.0]])
    m = 12
    k = np.arange(1, m + 1)[:, None]
    a = (2 * k - 1) * np.pi / (2 * H)  # basis 1 - cos(a z): clamped-free
    dphi = a * np.sin(a * z)
    ddphi = a ** 2 * np.cos(a * z)
    w = np.full(n + 1, dz); w[0] = w[-1] = dz / 2
    K = (ddphi * (E * I * w)) @ ddphi.T
    Gm = (dphi * (N * w)) @ dphi.T
    lam = eigh(K, Gm, eigvals_only=True)
    lam = lam[lam > 0]
    return float(lam.min()) if lam.size else np.inf


def wind_profile(z, H, u_ref, kind="canopy", lam_f=0.5, a_pow=(1.63, 0.52)):
    """Wind speed (m s-1): 'free' uniform u_ref, or 'canopy' u_H exp(a (z/H - 1)) with a = c lambda_f^n."""
    if kind == "free":
        return np.full_like(z, u_ref)
    a = a_pow[0] * lam_f ** a_pow[1]
    return u_ref * np.exp(a * (z / H - 1.0))


def wind_stress(db, dt, H, u_ref, kind="canopy", lam_f=0.5, Cd=1.2, n=400):
    """Maximum bending stress (Pa), its height (m) and the base moment (N m) under wind."""
    z, d, A, I = section(db, dt, H, n)
    u = wind_profile(z, H, u_ref, kind, lam_f)
    f = 0.5 * RHO_AIR * Cd * u ** 2 * d
    M = np.array([np.trapezoid(f[i:] * (z[i:] - z[i]), z[i:]) if i < n else 0.0 for i in range(n + 1)])
    S = np.pi * np.maximum(d, 1e-9) ** 3 / 32
    sig = M / S
    i = int(np.argmax(sig[:-1]))
    return float(sig[i]), float(z[i]), float(M[0])


def u_max(db, dt, H, sigma_allow, SF=3.0, kind="canopy", lam_f=0.5, Cd=1.2):
    """Largest admissible wind speed (m s-1) for allowable stress sigma_allow (Pa) and safety factor SF."""
    s1, _, _ = wind_stress(db, dt, H, 1.0, kind, lam_f, Cd)
    return float(np.sqrt(sigma_allow / (SF * s1))) if s1 > 0 else np.inf


def tip_deflection(db, dt, H, E, u_ref, kind="canopy", lam_f=0.5, Cd=1.2, n=400):
    """Linear tip deflection (m) under wind."""
    z, d, A, I = section(db, dt, H, n)
    u = wind_profile(z, H, u_ref, kind, lam_f)
    f = 0.5 * RHO_AIR * Cd * u ** 2 * d
    M = np.array([np.trapezoid(f[i:] * (z[i:] - z[i]), z[i:]) if i < n else 0.0 for i in range(n + 1)])
    kap = M / (E * np.maximum(I, 1e-30))
    slope = np.concatenate([[0.0], np.cumsum(0.5 * (kap[1:] + kap[:-1]) * np.diff(z))])
    w = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(z))])
    return float(w[-1])


if __name__ == "__main__":
    E, rho, d, L = 1e9, 1000.0, 0.01, 1.0
    lam = buckling_factor(d, d, L, E, rho)
    I = np.pi * d ** 4 / 64; q = rho * G_ACC * np.pi * d ** 2 / 4
    print(f"Greenhill check: lambda q L^3/EI = {lam * q * L ** 3 / (E * I):.3f} (exact 7.837)")
    s, zs, M0 = wind_stress(d, d, L, 1.0, "free")
    M_exact = 0.5 * RHO_AIR * 1.2 * 1.0 * d * L ** 2 / 2
    print(f"base moment check: {M0:.4e} vs {M_exact:.4e}")
    wt = tip_deflection(d, d, L, E, 1.0, "free")
    print(f"tip deflection check: {wt:.4e} vs {0.5 * RHO_AIR * 1.2 * d * L ** 4 / (8 * E * I):.4e}")
