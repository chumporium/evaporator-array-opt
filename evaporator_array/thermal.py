"""Energy and evaporation balance of a wetted pillar (1D fin) and of the evaporating base plate.

Transfer correlations, moist-air properties and the pillar material. SI units throughout.
"""
import numpy as np

from .brine import mu_rel, rho as rho_brine

SIGMA = 5.67e-8
M_W, R_GAS = 0.018015, 8.314
H_LV = 2.43e6
RHO_A, CP_A = 1.18, 1006.0
K_A, NU_A, PR = 0.0262, 1.57e-5, 0.71
LE = 0.85
LW_NEIGHBOR_OFFSET = 0.0   # K, long-wave partner of the non-sky view at T_air - offset (sensitivity)
P_ATM, R_DA, R_V = 101325.0, 287.05, 461.5


def p_sat(T):
    """Saturation vapour pressure (Pa) at T (K)."""
    return 610.94 * np.exp(17.625 * (T - 273.15) / (T - 30.11))


def rho_v_sat(T):
    """Saturation vapour density (kg m-3) at T (K)."""
    return p_sat(T) * M_W / (R_GAS * T)


def a_w(w):
    """Water activity of NaCl solution at salt mass fraction w."""
    w = np.clip(w, 0.0, 0.35)
    m = w / (0.05844 * (1.0 - w))
    return 1.0 - 0.0326 * m - 0.00135 * m ** 2


def _w(rhov, T):
    """Vapour mass fraction of moist air from vapour density (kg m-3) and temperature (K)."""
    pv = rhov * R_V * T
    return rhov / ((P_ATM - pv) / (R_DA * T) + rhov)


def evap_flux(h, T, aw, T_air, rhov_air):
    """Evaporation flux (kg m-2 s-1) and its T derivative, heat-mass analogy with a mass-fraction driving force."""
    c = h / (CP_A * LE ** (2.0 / 3.0))
    ws = lambda TT: _w(aw * rho_v_sat(TT), TT)
    wa = _w(rhov_air, T_air)
    j = c * (ws(T) - wa)
    dj = c * (ws(T + 0.01) - ws(T - 0.01)) / 0.02
    return j, dj


def h_plate(u, L):
    """Mean laminar flat-plate heat-transfer coefficient (W m-2 K-1) at speed u (m s-1), length L (m)."""
    re = np.maximum(u * L / NU_A, 1.0)
    return 0.664 * re ** 0.5 * PR ** (1 / 3) * K_A / L


def h_bank(u_max, D, arr="inline", St_Sl=1.0):
    """Tube-bank heat-transfer coefficient (W m-2 K-1), Zukauskas (1987), in-line or staggered."""
    re = np.maximum(u_max * D / NU_A, 1.0)
    if arr == "inline":
        f = np.maximum(0.52 * re ** 0.5, 0.27 * re ** 0.63)
    else:
        c2 = 0.35 * St_Sl ** 0.2 if St_Sl < 2 else 0.40
        f = np.maximum(0.71 * re ** 0.5, c2 * re ** 0.6)
    return PR ** 0.36 * f * K_A / D


def h_nat(L, face, dT=3.0, T=300.0):
    """Natural-convection coefficient (W m-2 K-1): 'side' Churchill-Chu (L = height), 'flat' Lloyd-Moran (L = A/P)."""
    g, al = 9.81, 2.2e-5
    ra = g * dT / T * L ** 3 / (NU_A * al)
    if face == "side":
        nu = (0.825 + 0.387 * ra ** (1 / 6) / (1 + (0.492 / PR) ** (9 / 16)) ** (8 / 27)) ** 2
    else:
        nu = 0.54 * ra ** 0.25
    return nu * K_A / L


def mixed(h_f, h_n):
    """Combined forced and natural convection (Churchill, exponent 3)."""
    return (h_f ** 3 + h_n ** 3) ** (1 / 3)


def h_cyl(u, D):
    """Isolated-cylinder heat-transfer coefficient (W m-2 K-1), simplified Churchill-Bernstein."""
    re = np.maximum(u * D / NU_A, 1e-3)
    nu = 0.3 + 0.62 * re ** 0.5 * PR ** (1 / 3) / (1 + (0.4 / PR) ** (2 / 3)) ** 0.25
    return nu * K_A / D


class Material:
    """Wet pillar and base-plate material: k_m (W m-1 K-1), K (m2), Pc (Pa), feed salt fraction w0, liquid."""

    def __init__(self, k_m=0.3, alpha=0.95, emis=0.95, K=1e-10, Pc=5e3, w0=0.035, h_bot=100.0, t_base=0.02,
                 k_base=None, alpha_base=None, liquid="water"):
        self.k_m, self.alpha, self.emis = k_m, alpha, emis
        if liquid == "feed":
            self.mu_l, self.rho_l = mu_rel(w0, 20.0) * 1.002e-3, rho_brine(w0, 20.0)
        else:
            self.mu_l, self.rho_l = 1.0e-3, 1000.0
        self.K, self.Pc = K, Pc
        self.w0 = w0
        self.h_bot, self.t_base = h_bot, t_base
        self.k_base = k_m if k_base is None else k_base
        self.alpha_base = alpha if alpha_base is None else alpha_base
        self.aw_side = None    # optional per-node water activity of the sidewall (nz,)
        self.aw_top = None     # optional water activity of the top face
        self.aw_base = None    # optional water activity of the base plate
        self.wet_side = None   # optional per-node wetness of the sidewall (1 evaporating, 0 dry crust)
        self.wet_top = None    # optional wetness of the top face


class FinGeom:
    """Height discretisation of one pillar for the fin model (nz sidewall nodes + top node)."""

    def __init__(self, shape, nz=24):
        self.nz, self.H = nz, shape.H
        zf = np.linspace(0, shape.H, nz + 1)
        self.zf, self.zc, self.dz = zf, 0.5 * (zf[1:] + zf[:-1]), shape.H / nz
        if hasattr(shape, "ab"):
            a = lambda z: shape.ab + shape.k * z
            slant = np.sqrt(1 + shape.k ** 2)
            self.per = 8 * a(self.zc)
            self.A_side = self.per * self.dz * slant
            self.Ac_f = (2 * a(zf)) ** 2
            self.width = 2 * a(self.zc)
            self.A_top = (2 * shape.at) ** 2
            self.L_top = max(2 * shape.at, 1e-4)
            Ab, At = (2 * shape.ab) ** 2, (2 * shape.at) ** 2
            self.vol = shape.H / 3 * (Ab + np.sqrt(Ab * At) + At)
            self.foot = (2 * max(shape.ab, shape.at)) ** 2
        else:
            r = lambda z: shape.rb + shape.k * z
            slant = np.sqrt(1 + shape.k ** 2)
            self.per = 2 * np.pi * r(self.zc)
            self.A_side = self.per * self.dz * slant
            self.Ac_f = np.pi * r(zf) ** 2
            self.width = 2 * r(self.zc)
            self.A_top = np.pi * shape.rt ** 2
            self.L_top = max(2 * shape.rt, 1e-4)
            self.vol = np.pi * shape.H / 3 * (shape.rb ** 2 + shape.rb * shape.rt + shape.rt ** 2)
            self.foot = np.pi * max(shape.rb, shape.rt) ** 2

    def cond(self, mat):
        """Axial conductances (W K-1): between sidewall nodes, to the top node and to the reservoir."""
        kA = mat.k_m * self.Ac_f
        g_int = kA[1:-1] / self.dz
        g_top = kA[-1] / (0.5 * self.dz)
        kb = max(kA[0], 1e-12)
        A0 = kb / mat.k_m
        g_bot = 1.0 / (1.0 / (mat.h_bot * A0) + mat.t_base / (mat.k_base * A0) + 0.5 * self.dz / kb)
        return g_int, g_top, g_bot


def thomas(a, b, c, d):
    """Batched tridiagonal solver; a sub-, b main and c super-diagonal (B, n), d right-hand side."""
    n = b.shape[1]
    cp, dp = np.empty_like(b), np.empty_like(b)
    cp[:, 0] = c[:, 0] / b[:, 0]
    dp[:, 0] = d[:, 0] / b[:, 0]
    for i in range(1, n):
        m = b[:, i] - a[:, i] * cp[:, i - 1]
        cp[:, i] = c[:, i] / m
        dp[:, i] = (d[:, i] - a[:, i] * dp[:, i - 1]) / m
    x = np.empty_like(b)
    x[:, -1] = dp[:, -1]
    for i in range(n - 2, -1, -1):
        x[:, i] = dp[:, i] - cp[:, i] * x[:, i + 1]
    return x


def surface(T, G, F, T_air, rhov_air, T_sky, h, aw, mat, wet=1.0):
    """Net heat flux into a surface (W m-2), its T derivative and the evaporation flux (kg m-2 s-1)."""
    j, dj = evap_flux(h, T, aw, T_air, rhov_air)
    j, dj = j * wet, dj * wet
    rad = mat.emis * SIGMA * (F * (T ** 4 - T_sky ** 4) + (1 - F) * (T ** 4 - (T_air - LW_NEIGHBOR_OFFSET) ** 4))
    q = mat.alpha * G - h * (T - T_air) - rad - H_LV * j
    dq = -h - 4 * mat.emis * SIGMA * T ** 3 - H_LV * dj
    return q, dq, j


def solve_fin(geo, mat, G_side, G_top, F_side, F_top, T_air, rhov_air, T_sky,
              h_side, h_top, T_air_top=None, rhov_top=None, T_b=None, T0=None, tol=1e-6):
    """Pillar temperatures T (B, nz+1) in K and fluxes j_side (B, nz), j_top (B,) in kg m-2 s-1 for B conditions."""
    B, nz = G_side.shape
    T_air_top = T_air if T_air_top is None else T_air_top
    rhov_top = rhov_air if rhov_top is None else rhov_top
    T_b = T_air if T_b is None else T_b
    aw = a_w(mat.w0)
    aw_s = aw if mat.aw_side is None else np.asarray(mat.aw_side, float)[None, :]
    aw_t = aw if mat.aw_top is None else float(mat.aw_top)
    ws = 1.0 if mat.wet_side is None else np.asarray(mat.wet_side, float)[None, :]
    wt = 1.0 if mat.wet_top is None else float(mat.wet_top)
    g_int, g_top, g_bot = geo.cond(mat)
    n = nz + 1
    T = np.repeat(T_air[:, None], n, axis=1).astype(float) if T0 is None else T0.copy()
    Ta, rv, Ts = T_air[:, None], rhov_air[:, None], T_sky[:, None]
    for _ in range(60):
        qs, dqs, _ = surface(T[:, :nz], G_side, F_side[None, :], Ta, rv, Ts, h_side, aw_s, mat, ws)
        qt, dqt, _ = surface(T[:, nz], G_top, F_top, T_air_top, rhov_top, T_sky, h_top, aw_t, mat, wt)
        R = np.zeros((B, n)); a = np.zeros((B, n)); b = np.zeros((B, n)); c = np.zeros((B, n))
        R[:, :nz] = geo.A_side * qs
        b[:, :nz] = geo.A_side * dqs
        R[:, 0] += g_bot * (T_b - T[:, 0]); b[:, 0] -= g_bot
        for i in range(nz - 1):
            g = g_int[i]
            R[:, i] += g * (T[:, i + 1] - T[:, i]); b[:, i] -= g; c[:, i] += g
            R[:, i + 1] += g * (T[:, i] - T[:, i + 1]); b[:, i + 1] -= g; a[:, i + 1] += g
        R[:, nz - 1] += g_top * (T[:, nz] - T[:, nz - 1]); b[:, nz - 1] -= g_top; c[:, nz - 1] += g_top
        R[:, nz] = g_top * (T[:, nz - 1] - T[:, nz]) + geo.A_top * qt
        b[:, nz] = -g_top + geo.A_top * dqt
        a[:, nz] = g_top
        if geo.A_top <= 0:  # pointed tip: top node follows the uppermost sidewall node
            b[:, nz] = -max(g_top, 1e-9); R[:, nz] = g_top * (T[:, nz - 1] - T[:, nz])
        dT = thomas(a, b, c, -R)
        s = np.minimum(1.0, 5.0 / np.maximum(np.abs(dT).max(axis=1, keepdims=True), 1e-12))
        T = np.clip(T + s * dT, 250.0, 380.0)
        if np.abs(dT).max() < tol:
            break
    _, _, js = surface(T[:, :nz], G_side, F_side[None, :], Ta, rv, Ts, h_side, aw_s, mat, ws)
    _, _, jt = surface(T[:, nz], G_top, F_top, T_air_top, rhov_top, T_sky, h_top, aw_t, mat, wt)
    if geo.A_top <= 0:
        jt = np.zeros(B)
    return T, js, jt


def solve_base(G, F, T_air, rhov_air, T_sky, h, mat, T_b=None):
    """Evaporating base plate over the reservoir: temperature (K), evaporation (kg m-2 s-1), sensible flux (W m-2)."""
    T_b = T_air if T_b is None else T_b
    aw = a_w(mat.w0) if mat.aw_base is None else float(mat.aw_base)
    alpha, U = mat.alpha_base, 1.0 / (1.0 / mat.h_bot + mat.t_base / mat.k_base)
    T = T_air.copy()
    for _ in range(50):
        j, dj = evap_flux(h, T, aw, T_air, rhov_air)
        rad = mat.emis * SIGMA * (F * (T ** 4 - T_sky ** 4) + (1 - F) * (T ** 4 - (T_air - LW_NEIGHBOR_OFFSET) ** 4))
        q = alpha * G - h * (T - T_air) - rad - H_LV * j - U * (T - T_b)
        dq = -h - 4 * mat.emis * SIGMA * T ** 3 - U - H_LV * dj
        dT = -q / dq
        T = np.clip(T + np.clip(dT, -5, 5), 250.0, 380.0)
        if np.abs(dT).max() < 1e-7:
            break
    j = evap_flux(h, T, aw, T_air, rhov_air)[0]
    return T, j, h * (T - T_air)
