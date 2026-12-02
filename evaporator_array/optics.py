"""Ray tracing of direct and isotropic diffuse radiation in an infinite periodic pillar array.

Reflections are neglected. Coordinates: x east, y north, z up (m).
"""
import numpy as np

EPS = 1e-12


class Frustum:
    """Round truncated cone of base radius rb, top radius rt and height H (m); rt = rb is a cylinder."""

    def __init__(self, rb, rt, H, nz=8, nphi=8):
        self.rb, self.rt, self.H, self.nz, self.nphi = rb, rt, H, nz, nphi
        self.k = (rt - rb) / H
        self.R = max(rb, rt)
        zf = np.linspace(0, H, nz + 1)
        r_mid = rb + self.k * 0.5 * (zf[1:] + zf[:-1])
        slant = np.sqrt(1 + self.k ** 2)
        side = (2 * np.pi / nphi) * r_mid * (H / nz) * slant
        self.area = np.concatenate([[np.pi * rt ** 2], np.repeat(side, nphi)])  # element 0 = top, then [iz, iphi]
        self.n_elem = len(self.area)

    def intersect(self, o, d):
        """First hit distance t (N,) and surface element index (N,; -1 = miss) for rays o + t d in the object frame."""
        d = np.broadcast_to(d, o.shape)
        x0, y0, z0 = o[:, 0], o[:, 1], o[:, 2]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        rb, k, H = self.rb, self.k, self.H
        t_best = np.full(len(o), np.inf)
        if self.rt > 0:
            tt = (H - z0) / np.where(np.abs(dz) > EPS, dz, -EPS)
            xt, yt = x0 + tt * dx, y0 + tt * dy
            ok = (tt > EPS) & (xt ** 2 + yt ** 2 <= self.rt ** 2)
            t_best = np.where(ok, tt, t_best)
        el = np.where(np.isfinite(t_best), 0, -1)
        rz0 = rb + k * z0
        A = dx ** 2 + dy ** 2 - (k * dz) ** 2
        B = 2 * (x0 * dx + y0 * dy - k * rz0 * dz)
        C = x0 ** 2 + y0 ** 2 - rz0 ** 2
        disc = B ** 2 - 4 * A * C
        good = disc >= 0
        sq = np.sqrt(np.where(good, disc, 0.0))
        Asafe = np.where(np.abs(A) > EPS, A, EPS)
        for sgn in (-1.0, 1.0):
            ts = np.where(np.abs(A) > EPS, (-B + sgn * sq) / (2 * Asafe),
                          -C / np.where(np.abs(B) > EPS, B, EPS))
            zs = z0 + ts * dz
            ok = good & (ts > EPS) & (zs >= 0) & (zs <= H) & (rb + k * zs >= 0) & (ts < t_best)
            t_best = np.where(ok, ts, t_best)
            iz = np.clip((zs / H * self.nz).astype(int), 0, self.nz - 1)
            ph = np.mod(np.arctan2(y0 + ts * dy, x0 + ts * dx), 2 * np.pi)
            ip = np.clip((ph / (2 * np.pi) * self.nphi).astype(int), 0, self.nphi - 1)
            el = np.where(ok, 1 + iz * self.nphi + ip, el)
        return t_best, el


class SqFrustum:
    """Square truncated pyramid of base half-width ab, top half-width at and height H (m)."""

    def __init__(self, ab, at, H, nz=8, azim=0.0):
        self.ab, self.at, self.H, self.nz = ab, at, H, nz
        self.k = (at - ab) / H
        self.R = np.sqrt(2.0) * max(ab, at)
        zf = np.linspace(0, H, nz + 1)
        a_mid = ab + self.k * 0.5 * (zf[1:] + zf[:-1])
        slant = np.sqrt(1 + self.k ** 2)
        side = 2 * a_mid * (H / nz) * slant
        self.area = np.concatenate([[(2 * at) ** 2], np.repeat(side, 4)])  # element 0 = top, then [iz, face]
        self.n_elem = len(self.area)
        self.set_azim(azim)

    def set_azim(self, azim):
        """Rotate the local x axis by azim (rad) from east, counter-clockwise."""
        self.azim, self.c, self.s = azim, np.cos(azim), np.sin(azim)

    def intersect(self, o, d):
        """First hit distance t (N,) and surface element index (N,; -1 = miss) for rays o + t d in the object frame."""
        d = np.broadcast_to(d, o.shape)
        c, s, k = self.c, self.s, self.k
        xl = c * o[:, 0] + s * o[:, 1]
        yl = -s * o[:, 0] + c * o[:, 1]
        zl = o[:, 2]
        dxl = c * d[:, 0] + s * d[:, 1]
        dyl = -s * d[:, 0] + c * d[:, 1]
        dzl = d[:, 2]
        nx = np.array([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # half-spaces n.p <= b: -x, +x, -y, +y, top, bottom
        ny = np.array([0.0, 0.0, -1.0, 1.0, 0.0, 0.0])
        nzv = np.array([-k, -k, -k, -k, 1.0, -1.0])
        b = np.array([self.ab, self.ab, self.ab, self.ab, self.H, 0.0])
        no = xl[:, None] * nx + yl[:, None] * ny + zl[:, None] * nzv
        nd = dxl[:, None] * nx + dyl[:, None] * ny + dzl[:, None] * nzv
        par = np.abs(nd) <= EPS
        tq = (b - no) / np.where(par, 1.0, nd)
        t_in_c = np.where(nd < -EPS, tq, -np.inf)
        t_out_c = np.where(nd > EPS, tq, np.inf)
        miss = (par & (no > b)).any(axis=1)
        t_in = t_in_c.max(axis=1)
        pl = t_in_c.argmax(axis=1)
        t_out = t_out_c.min(axis=1)
        ok = ~miss & (t_in <= t_out) & (t_in > EPS) & (pl != 5)
        zh = zl + t_in * dzl
        iz = np.clip((zh / self.H * self.nz).astype(int), 0, self.nz - 1)
        el = np.where(pl == 4, 0, 1 + iz * 4 + np.minimum(pl, 3))
        el = np.where(ok, el, -1)
        t = np.where(ok, t_in, np.inf)
        return t, el


class Lattice:
    """Two-dimensional Bravais lattice with lattice vectors a1, a2 (m)."""

    def __init__(self, a1, a2):
        self.a1, self.a2 = np.asarray(a1, float), np.asarray(a2, float)
        self.area = abs(self.a1[0] * self.a2[1] - self.a1[1] * self.a2[0])
        corners = np.array([0.5 * (i * self.a1 + j * self.a2) for i in (-1, 1) for j in (-1, 1)])
        self.Rcell = np.max(np.hypot(corners[:, 0], corners[:, 1]))

    def points(self, n):
        """n x n stratified points (sub-cell centres) in the unit cell centred at the origin."""
        u = (np.arange(n) + 0.5) / n - 0.5
        U, V = np.meshgrid(u, u, indexing="ij")
        return U.ravel()[:, None] * self.a1 + V.ravel()[:, None] * self.a2

    def offsets(self, dh, s, Rb):
        """Lattice sites whose object a ray of horizontal direction dh and horizontal reach s can hit."""
        reach = s + Rb + self.Rcell
        hmin = self.area / max(np.linalg.norm(self.a1), np.linalg.norm(self.a2))
        nmax = int(np.ceil(reach / hmin)) + 2
        n = np.arange(-nmax, nmax + 1)
        N1, N2 = np.meshgrid(n, n, indexing="ij")
        C = N1.ravel()[:, None] * self.a1 + N2.ravel()[:, None] * self.a2
        nrm = np.linalg.norm(dh)
        if nrm < EPS:
            keep = np.hypot(C[:, 0], C[:, 1]) <= Rb + self.Rcell
        else:
            u = dh / nrm
            along = C @ u
            perp = np.abs(C[:, 0] * u[1] - C[:, 1] * u[0])
            keep = (perp <= Rb + self.Rcell) & (along >= -(Rb + self.Rcell)) & (along <= reach)
        return C[keep]


def trace_dir(shape, lat, d, npts=48, chunk=2_000_000, shift=None):
    """Effective area (m2) of each surface element for downward ray direction d; power = horizontal flux x area."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    z0 = shape.H * 1.0001 + 1e-9
    P = lat.points(npts)
    if shift is not None:
        P = P + (shift[0] - 0.5) / npts * lat.a1 + (shift[1] - 0.5) / npts * lat.a2
    O = np.column_stack([P, np.full(len(P), z0)])
    s = z0 * np.hypot(d[0], d[1]) / max(-d[2], EPS)
    C = lat.offsets(d[:2], s, shape.R)
    t_best = np.full(len(O), np.inf)
    el_best = np.full(len(O), -1)
    per = max(1, chunk // len(O))
    for i in range(0, len(C), per):
        Cc = C[i:i + per]
        Ob = (O[None, :, :] - np.column_stack([Cc, np.zeros(len(Cc))])[:, None, :]).reshape(-1, 3)
        t, el = shape.intersect(Ob, d)
        t = t.reshape(len(Cc), len(O))
        el = el.reshape(len(Cc), len(O))
        j = t.argmin(axis=0)
        tm = t[j, np.arange(len(O))]
        better = tm < t_best
        t_best = np.where(better, tm, t_best)
        el_best = np.where(better, el[j, np.arange(len(O))], el_best)
    hit = el_best >= 0
    cnt = np.bincount(el_best[hit], minlength=shape.n_elem)
    return cnt * lat.area / len(O)


def trace_sky(shape, lat, nth=10, nph=24, npts=24, seed=0):
    """Effective area (m2 per unit DHI) of each element under an isotropic sky, cosine-weighted stratified sampling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(shape.n_elem)
    for i in range(nth):
        for j in range(nph):
            u1 = (i + rng.random()) / nth
            th = np.arcsin(np.sqrt(min(u1, 0.9999)))
            ph = 2 * np.pi * (j + rng.random()) / nph
            d = np.array([-np.sin(th) * np.cos(ph), -np.sin(th) * np.sin(ph), -np.cos(th)])
            acc += trace_dir(shape, lat, d, npts, shift=rng.random(2))
    return acc / (nth * nph)


def sun_dir(zenith_deg, azimuth_deg):
    """Downward unit vector of the solar beam; azimuth from north, clockwise (pvlib convention)."""
    z, a = np.radians(zenith_deg), np.radians(azimuth_deg)
    toward_sun = np.array([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)])
    return -toward_sun
