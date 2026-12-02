"""Daily evaporation of a 3D solar evaporator pillar array: optics, pillar fins, base plate and in-array air.

Scenario defines site, day and weather; Design defines pillar shape, lattice and material.
"""
import numpy as np
import pandas as pd
import pvlib
from scipy.optimize import brentq

from .natconv import popiel_factor
from .optics import Frustum, Lattice, SqFrustum, sun_dir, trace_dir, trace_sky
from .thermal import (CP_A, NU_A, RHO_A, FinGeom, Material, h_bank, h_cyl, h_nat, h_plate, mixed, rho_v_sat,
                      solve_base, solve_fin)

RHO_W, G = 1000.0, 9.81
A_POW_MAIN = (1.63, 0.52)   # in-array closure a = 1.63 lambda_f^0.52, fitted to Poggi et al. (2004)
LAM_F_MAX = 0.51            # validated range of the closure
CLOSURES = ("main", "macdonald", "free")


class Scenario:
    """Site, day and weather: clear-sky irradiance (pvlib), air and dew point (C), wind (m s-1), device length (m)."""

    def __init__(self, lat=-7.25, lon=112.75, tz="Asia/Jakarta", date="2026-03-21",
                 Ta_mean=29.0, Ta_amp=4.0, Tdew=23.0, wind=1.0, L_dev=1.0, nt=24, cloud=0.0):
        self.cloud = cloud
        self.lat, self.lon, self.tz, self.date = lat, lon, tz, date
        self.Ta_mean, self.Ta_amp, self.Tdew = Ta_mean, Ta_amp, Tdew
        self.wind, self.L_dev, self.nt = wind, L_dev, nt
        self._weather()

    def _weather(self):
        dt = 24 / self.nt
        times = pd.date_range(self.date, periods=self.nt, freq=f"{int(dt*60)}min", tz=self.tz) \
            + pd.Timedelta(minutes=dt * 30)
        loc = pvlib.location.Location(self.lat, self.lon, self.tz)
        sp = loc.get_solarposition(times)
        cs = loc.get_clearsky(times, model="ineichen", solar_position=sp)
        self.dt_h = dt
        self.hour = (times.hour + times.minute / 60).values
        self.zen = sp["apparent_zenith"].values
        self.azi = sp["azimuth"].values
        self.dni = cs["dni"].values
        self.dhi = cs["dhi"].values
        self.ghi = cs["ghi"].values
        if self.cloud > 0:  # Kasten-Czeplak (1980) GHI, Erbs (1982) diffuse fraction
            ghi = self.ghi * (1 - 0.75 * self.cloud ** 3.4)
            cz = np.maximum(np.cos(np.radians(self.zen)), 1e-3)
            g0 = 1361.0 * cz
            kt = np.clip(np.where(g0 > 1, ghi / g0, 0.0), 0, 1)
            fd = np.where(kt <= 0.22, 1 - 0.09 * kt,
                          np.where(kt <= 0.80, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3
                                   + 12.336 * kt ** 4, 0.165))
            dhi = fd * ghi
            self.dni = np.where(self.zen < 89.5, (ghi - dhi) / cz, 0.0)
            self.dhi, self.ghi = dhi, ghi
        self.Ta = 273.15 + self.Ta_mean + self.Ta_amp * np.cos(2 * np.pi * (self.hour - 14.5) / 24)
        rhov = rho_v_sat(np.array([273.15 + self.Tdew]))[0]
        self.rhov = np.full(self.nt, rhov)
        tdp = self.Tdew
        eps_sky = 0.711 + 0.56 * tdp / 100 + 0.73 * (tdp / 100) ** 2   # Berdahl-Martin
        eps_sky = (1 - self.cloud) * eps_sky + self.cloud
        self.Tsky = eps_sky ** 0.25 * self.Ta
        self.RH = self.rhov / rho_v_sat(self.Ta)


class Design:
    """Pillar array: shape, cross-/along-wind spacings S_t, S_l (m), array azimuth (deg), arrangement and material."""

    a_coef = 9.6           # Macdonald (2000) closure a = a_coef lambda_f, used when a_pow is None
    a_pow = A_POW_MAIN     # closure a = c lambda_f^n
    canopy = True          # False: in-array speed equals the free-stream speed u_H
    air_mult = 1.0         # multiplier on the in-array air capacity (sensitivity)
    h_base_mult = 1.0      # multiplier on the base-plate transfer coefficient (sensitivity)
    h_side_mult = 1.0      # multiplier on the sidewall transfer coefficient (sensitivity)
    Tw_offset = 0.0        # K, reservoir temperature relative to the hourly air temperature (sensitivity)
    side_corr = "bank"     # sidewall correlation: "bank" (Zukauskas) or "single" (isolated cylinder)
    dT_nat = 3.0           # K, reference temperature difference of the natural-convection floor
    top_mode = "ambient"   # top face sees "ambient" free-stream air or "inarray" air
    wind_rel_deg = 0.0     # wind direction relative to the array axis (deg)
    base_len = "L"         # base-plate length: "L" (device length) or "Sl"
    stag_ratio = 0.73      # staggered / in-line canopy speed at lambda_f = stag_lam0 (RANS calibration)
    stag_lam0 = 0.5
    record = False         # store per-row fields in self.rec
    _stag_cache = {}

    def __init__(self, shape, S_t, S_l, azim_deg=0.0, mat=None, nz_fin=24, arr="inline"):
        self.shape, self.S_t, self.S_l = shape, S_t, S_l
        self.arr = arr
        self.azim = azim_deg
        self.mat = Material() if mat is None else mat
        p = np.radians(azim_deg)
        ey = np.array([np.sin(p), np.cos(p)])
        ex = np.array([np.cos(p), -np.sin(p)])
        shift = 0.5 * S_t if arr == "staggered" else 0.0
        self.lat = Lattice(S_t * ex, S_l * ey + shift * ex)
        if hasattr(shape, "set_azim"):
            shape.set_azim(-p)
        self.geo = FinGeom(shape, nz=nz_fin)
        self.A_cell = S_t * S_l
        self.A_base = self.A_cell - self.geo.foot
        self.nz_opt = shape.nz

    def _side_bands(self, Aeff):
        s = self.shape
        nsec = (len(Aeff) - 1) // s.nz
        a = Aeff[1:].reshape(s.nz, nsec).sum(axis=1)
        A = s.area[1:].reshape(s.nz, nsec).sum(axis=1)
        return a, A

    def _to_fin(self, band_val):
        zf_opt = np.linspace(0, self.shape.H, self.nz_opt + 1)
        idx = np.clip(np.searchsorted(zf_opt, self.geo.zc) - 1, 0, self.nz_opt - 1)
        return band_val[idx]

    def optics(self, sc, npts_beam=40, sky=(10, 24, 20)):
        """Hourly irradiance (W m-2) of sidewall nodes, top and base plate, and their sky view factors."""
        sky_full = trace_sky(self.shape, self.lat, *sky, seed=1)
        a_d, A_b = self._side_bands(sky_full)
        F_side = self._to_fin(a_d / A_b)
        F_top = sky_full[0] / max(self.shape.area[0], 1e-12) if self.shape.area[0] > 0 else 1.0
        diff_ground = (self.A_cell - sky_full.sum())
        F_base = np.clip(diff_ground / self.A_base, 0, 1)
        nt = sc.nt
        Gs = np.zeros((nt, self.geo.nz)); Gt = np.zeros(nt); Gb = np.zeros(nt)
        for i in range(nt):
            beam_side = np.zeros(self.nz_opt); beam_top = 0.0; beam_ground = 0.0
            if sc.zen[i] < 89.5 and sc.dni[i] > 0:
                d = sun_dir(sc.zen[i], sc.azi[i])
                Ab = trace_dir(self.shape, self.lat, d, npts_beam)
                flux = sc.dni[i] * np.cos(np.radians(sc.zen[i]))
                bs, _ = self._side_bands(Ab)
                beam_side = flux * bs
                beam_top = flux * Ab[0]
                beam_ground = flux * (self.A_cell - Ab.sum())
            side_W = beam_side + sc.dhi[i] * a_d
            Gs[i] = self._to_fin(side_W / A_b)
            Gt[i] = (beam_top + sc.dhi[i] * sky_full[0]) / max(self.shape.area[0], 1e-12)
            Gb[i] = (beam_ground + sc.dhi[i] * diff_ground) / self.A_base
        self.opt = dict(Gs=Gs, Gt=Gt, Gb=Gb, F_side=F_side, F_top=F_top, F_base=F_base)
        return self.opt

    def canopy_speed(self, u_H, canopy=True):
        """Height-averaged in-array speed (m s-1) for free-stream speed u_H at the pillar top (m s-1)."""
        if not canopy:
            return u_H
        lam_f = self.geo.width.mean() * self.geo.H / self.A_cell
        if self.arr == "staggered":
            lam_f *= self.stag_mult()
        a = self._a_of(lam_f)
        return u_H * (1 - np.exp(-a)) / a if a > 1e-9 else u_H

    def _a_of(self, lam_f):
        return self.a_coef * lam_f if self.a_pow is None else self.a_pow[0] * lam_f ** self.a_pow[1]

    def stag_mult(self):
        """Effective frontal-density multiplier of staggered arrays for the active closure."""
        key = (self.a_coef, self.a_pow, self.stag_ratio, self.stag_lam0)
        if key not in Design._stag_cache:
            f = lambda a: (1 - np.exp(-a)) / a
            target = self.stag_ratio * f(self._a_of(self.stag_lam0))
            m = 1.0 if self.stag_ratio >= 1 else brentq(
                lambda m: f(self._a_of(m * self.stag_lam0)) - target, 1.0, 20.0)
            Design._stag_cache[key] = m
        return Design._stag_cache[key]

    def spacing_wind(self):
        """Effective cross-wind and along-wind spacings (m) for wind at wind_rel_deg to the array axis."""
        th = np.radians(self.wind_rel_deg)
        if abs(np.sin(th)) < 1e-9:
            return self.S_t, self.S_l
        w = np.array([np.sin(th), np.cos(th)])
        shift = 0.5 * self.S_t if self.arr == "staggered" else 0.0
        a1, a2 = np.array([self.S_t, 0.0]), np.array([shift, self.S_l])
        St = max(abs(a1[0] * w[1] - a1[1] * w[0]), abs(a2[0] * w[1] - a2[1] * w[0]))
        return St, self.A_cell / St

    def coeffs(self, u_in, u_top):
        """Heat-transfer coefficients (W m-2 K-1) of sidewall nodes, top face and base plate."""
        g = self.geo
        St, Sl = self.spacing_wind()
        W = g.width
        amp = 1.0 / (1.0 - self.geo.foot / self.A_cell)   # pore velocity u / (1 - lambda_p), Nepf (1999)
        umax = u_in * amp
        hs = h_bank(umax, W, arr=self.arr, St_Sl=St / Sl) if self.side_corr == "bank" else h_cyl(u_in, W)
        ht = h_plate(u_top, g.L_top)
        Lb = {"L": getattr(self, "_L_dev", 1.0), "Sl": Sl}[self.base_len]
        hb = h_plate(u_in, Lb)
        dT = self.dT_nat
        hn_side = h_nat(g.H, "side", dT=dT)
        gr = 9.81 * dT / 300.0 * g.H ** 3 / NU_A ** 2
        hn_side = hn_side * popiel_factor(gr, g.H, max(float(np.mean(g.width)), 1e-3))
        hs = mixed(hs, hn_side) * self.h_side_mult
        ht = mixed(ht, h_nat(max(g.L_top / 4, 1e-3), "flat", dT=dT))
        Ln = getattr(self, "_L_dev", 1.0) / 4
        hb = mixed(hb, h_nat(Ln, "flat", dT=dT)) * self.h_base_mult
        return hs, ht, hb

    def simulate(self, sc, n_macro=12, canopy=None):
        """Daily simulation: yield (kg m-2 day-1), supply ratio Pi, solutal Rayleigh number, volume (m3 m-2)."""
        if canopy is None:
            canopy = self.canopy
        if not hasattr(self, "opt"):
            self.optics(sc)
        o, g, m = self.opt, self.geo, self.mat
        nt = sc.nt
        self._L_dev = sc.L_dev
        u_in = self.canopy_speed(sc.wind, canopy)
        top_in = self.top_mode == "inarray"
        hs, ht, hb = self.coeffs(u_in, u_in if top_in else sc.wind)
        hs_b = np.repeat(hs[None, :], nt, axis=0)
        ht_b = np.full(nt, ht)
        hb_b = np.full(nt, hb)
        St_w, Sl_w = self.spacing_wind()
        N_eff = max(sc.L_dev / Sl_w, 1.0)   # continuous number of rows, last row fractional
        N = int(np.ceil(N_eff - 1e-9))
        mdot_air = RHO_A * u_in * St_w * g.H * self.air_mult
        T_b = sc.Ta + self.Tw_offset

        def row(Tair, rv, T0=None):
            T, js, jt = solve_fin(g, m, o["Gs"], o["Gt"], o["F_side"], o["F_top"], Tair, rv,
                                  sc.Tsky, hs_b, ht_b, T_air_top=Tair if top_in else sc.Ta,
                                  rhov_top=rv if top_in else sc.rhov, T_b=T_b, T0=T0)
            Tb, jb, qb = solve_base(o["Gb"], o["F_base"], Tair, rv, sc.Tsky, hb_b, m, T_b=T_b)
            side_evap = (js * g.A_side).sum(axis=1)
            side_sens = (hs_b * (T[:, :g.nz] - Tair[:, None]) * g.A_side).sum(axis=1)
            evap = side_evap + jt * g.A_top + jb * self.A_base
            d_rv = (side_evap + jb * self.A_base) / (mdot_air / RHO_A)
            d_T = (side_sens + qb * self.A_base) / (mdot_air * CP_A)
            return dict(T=T, js=js, jt=jt, jb=jb, Tb=Tb, evap=evap, d_rv=d_rv, d_T=d_T,
                        comp=np.stack([side_evap, jt * g.A_top, jb * self.A_base]))

        clamped = [False]

        def clamp(T, r):
            Tc = np.clip(T, sc.Ta - 15.0, sc.Ta + 15.0)
            rc = np.clip(r, 0.0, rho_v_sat(Tc))
            if np.any(Tc != T) or np.any(rc != r):
                clamped[0] = True
            return Tc, rc

        cap = (rho_v_sat(sc.Ta) - sc.rhov).min() * mdot_air / RHO_A
        if N > n_macro and cap < 1e-7 * N:
            n_macro = N
        edges = np.unique(np.round(np.linspace(0, N, min(N, n_macro) + 1)).astype(int))
        Tair, rv = sc.Ta.copy(), sc.rhov.copy()
        self.rec = []
        total = np.zeros(nt)
        comp = np.zeros((3, nt))
        T0 = None
        for a, b in zip(edges[:-1], edges[1:]):   # row marching (Heun) in macro steps
            n = b - a
            r1 = row(Tair, rv, T0)
            T0 = r1["T"]
            if self.record:
                self.rec.append(dict(row=a, js=r1["js"].copy(), jt=r1["jt"].copy(), jb=r1["jb"].copy(),
                                     T=r1["T"].copy(), Tb=r1["Tb"].copy(), Tair=Tair.copy(), rv=rv.copy()))
            if n == 1:
                total += r1["evap"]
                comp += r1["comp"]
                Tair, rv = clamp(Tair + r1["d_T"], rv + r1["d_rv"])
                last = r1
                continue
            Tp, rp = clamp(Tair + n * r1["d_T"], rv + n * r1["d_rv"])
            r2 = row(Tp, rp, T0)
            w = np.arange(n) / n
            total += (1 - w).sum() * r1["evap"] + w.sum() * r2["evap"]
            comp += (1 - w).sum() * r1["comp"] + w.sum() * r2["comp"]
            Tair, rv = clamp(Tair + n * 0.5 * (r1["d_T"] + r2["d_T"]),
                             rv + n * 0.5 * (r1["d_rv"] + r2["d_rv"]))
            last = r2
        if N > N_eff:
            total -= (N - N_eff) * last["evap"]
            comp -= (N - N_eff) * last["comp"]
        per_fp = total / (N_eff * self.A_cell)
        daily = per_fp.sum() * sc.dt_h * 3600
        r0 = row(sc.Ta.copy(), sc.rhov.copy())   # Darcy supply and salt criterion: first row, peak hour
        k = np.argmax(r0["js"].sum(axis=1) + r0["jt"])
        Fz = np.concatenate([np.cumsum((r0["js"][k] * g.A_side)[::-1])[::-1], [0]]) + r0["jt"][k] * g.A_top
        A_c = np.maximum(g.Ac_f, 1e-9)
        dp = np.sum(m.mu_l * 0.5 * (Fz[1:] + Fz[:-1]) * g.dz / (RHO_W * m.K * 0.5 * (A_c[1:] + A_c[:-1])))
        Pi = m.Pc / (dp + m.rho_l * G * g.H)
        E_max = max(r0["jt"].max(), r0["js"].max(), 1e-12) / RHO_W
        R_salt = m.K * G * 1025 * 0.7 * m.w0 / (m.mu_l * E_max)
        daily_comp = comp.sum(axis=1) / (N_eff * self.A_cell) * sc.dt_h * 3600
        return dict(daily=daily, daily_side=daily_comp[0], daily_top=daily_comp[1], daily_base=daily_comp[2],
                    per_fp_hourly=per_fp * 3600, Pi=Pi, R_salt=R_salt,
                    vol_per_fp=g.vol / self.A_cell,
                    wet_per_fp=(g.A_side.sum() + g.A_top + self.A_base) / self.A_cell,
                    T_air_out=Tair, RH_out=rv / rho_v_sat(Tair), N_rows=N_eff, u_in=u_in, air_clamped=clamped[0])


def make_design(H, rb, tau, St, Sl, psi=0.0, pillar="round", arrangement="inline", mat=None, closure="main"):
    """Array design from H, base radius rb, St, Sl (m), taper tau = r_top/r_base and azimuth psi (deg)."""
    if closure not in CLOSURES or pillar not in ("round", "square") or arrangement not in ("inline", "staggered"):
        raise ValueError("closure: main|macdonald|free, pillar: round|square, arrangement: inline|staggered")
    rt = tau * rb
    shp = SqFrustum(rb, rt, H, nz=8) if pillar == "square" else Frustum(rb, rt, H, nz=8, nphi=8)
    d = Design(shp, St, Sl, azim_deg=psi, mat=mat, arr=arrangement)
    if closure == "macdonald":
        d.a_pow = None
    d.canopy = closure != "free"
    return d
