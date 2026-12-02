"""NSGA-II optimization of pillar shape and array layout: maximize daily yield, minimize pillar volume.

Command line: python -m evaporator_array.optimize --help
"""
import argparse
import csv
import glob
import json
import multiprocessing as mp
import os
import tempfile
import time
import warnings
from collections import namedtuple

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize

try:
    from pymoo.parallelization import StarmapParallelization
except ImportError:
    from pymoo.core.problem import StarmapParallelization

from .materials import MATERIALS, pillar_material
from .model import CLOSURES, LAM_F_MAX, Scenario, make_design
from .strength import buckling_factor, u_max

VAR_NAMES = ["H_m", "rb_m", "tau", "St_m", "Sl_m", "psi_deg"]
XL_DEFAULT = (0.01, 0.005, 0.05, 0.02, 0.02, 0.0)
XU_DEFAULT = (0.15, 0.030, 1.5, 1.00, 1.00, 90.0)
SF_STRENGTH = 3.0     # safety factor on buckling and wind bending
U_REQUIRED = 10.0     # m s-1, design free-stream wind for bending
R_MIN = 15.0          # minimum solutal Rayleigh number
GAP_MIN = 1.2         # minimum nearest-neighbour distance / largest pillar diameter
LOG_COLUMNS = VAR_NAMES + ["yield_kg_m2_day", "volume_L_m2", "Pi", "R", "u_in_m_s", "RH_out_max"]

OptimizationResult = namedtuple("OptimizationResult", "front designs history")


class ArrayProblem(ElementwiseProblem):
    """Maximize yield and minimize volume over x = (H, rb, tau, St, Sl, psi) subject to the design constraints."""

    def __init__(self, scenario=None, material=None, salt_constraint=True, pi_min=1.0, feed_salinity=None,
                 liquid="water", closure="main", pillar="round", arrangement="inline", log_dir=None, **kw):
        if closure not in CLOSURES or pillar not in ("round", "square") or arrangement not in ("inline", "staggered"):
            raise ValueError("closure: main|macdonald|free, pillar: round|square, arrangement: inline|staggered")
        if liquid not in ("water", "feed"):
            raise ValueError("liquid: water|feed")
        self.sc = Scenario() if scenario is None else scenario
        self.material, self.liquid, self.feed_salinity = material, liquid, feed_salinity
        self.salt_constraint, self.pi_min = salt_constraint, pi_min
        self.closure, self.pillar, self.arrangement = closure, pillar, arrangement
        self.log_dir = log_dir
        xl, xu = np.array(XL_DEFAULT), np.array(XU_DEFAULT)
        self.strength = self.tip_min = None
        if material is not None:
            mm = MATERIALS[material]
            self.strength = (mm["E_wet"], mm["strength_wet"], mm["rho_wet"])
            self.tip_min = mm["d_fab_min"]
            xl[1] = 0.5 * mm["d_fab_min"]
            xu[1] = 0.04
            xu[0] = mm.get("H_max", 0.40)
            xl[3] = xl[4] = 0.01
        self.lam_max = LAM_F_MAX if closure != "free" else None
        n_ieq = (5 if self.strength else 3) + (1 if self.lam_max else 0) + (1 if self.tip_min else 0)
        super().__init__(n_var=6, n_obj=2, n_ieq_constr=n_ieq, xl=xl, xu=xu, **kw)

    def gap_margin(self, x):
        """Nearest-neighbour distance over the largest pillar diameter minus GAP_MIN (>= 0 feasible)."""
        H, rb, tau, St, Sl, psi = x
        rt = tau * rb
        Dmax = 2 * max(rb, rt)
        near = min(St, Sl)
        if self.arrangement == "staggered":
            near = min(St, np.hypot(Sl, 0.5 * St))
            if self.pillar == "square":
                Dmax *= np.sqrt(2.0)
        return near / Dmax - GAP_MIN

    def simulate(self, x):
        """Daily simulation result of design x (see model.Design.simulate)."""
        H, rb, tau, St, Sl, psi = x
        mat = pillar_material(self.material, self.liquid, self.feed_salinity)
        d = make_design(H, rb, tau, St, Sl, psi, self.pillar, self.arrangement, mat=mat, closure=self.closure)
        return d.simulate(self.sc)

    def _log(self, row):
        if self.log_dir is None:
            return
        fn = os.path.join(self.log_dir, f"log_{os.getpid()}.csv")
        new = not os.path.exists(fn)
        with open(fn, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(LOG_COLUMNS)
            w.writerow([float(v) for v in row])

    def _evaluate(self, x, out, *args, **kwargs):
        H, rb, tau, St, Sl, psi = x
        rt = tau * rb
        gs = []
        if self.strength:
            E, sig, rho = self.strength
            gs = [1.0 - buckling_factor(2 * rb, 2 * rt, H, E, rho) / SF_STRENGTH,
                  1.0 - u_max(2 * rb, 2 * rt, H, sig, SF_STRENGTH, "free") / U_REQUIRED]
        if self.lam_max:
            gs = gs + [(rb + rt) * H / (St * Sl) / self.lam_max - 1.0]
        if self.tip_min:
            gs = gs + [1.0 - 2 * min(rb, rt) / self.tip_min]
        gap = self.gap_margin(x)
        if gap < 0 or (gs and max(gs) > 0):  # infeasible without simulation
            out["F"], out["G"] = [0.0, 1e3], [1.0, 1.0, max(-gap, 0.0) + 1e-3] + [max(g_, 1e-3) for g_ in gs]
            return
        try:
            r = self.simulate(x)
            f = [-r["daily"], r["vol_per_fp"] * 1e3]
            g = [1.0 - r["Pi"] / self.pi_min, (1.0 - r["R_salt"] / R_MIN) if self.salt_constraint else -1.0,
                 -gap] + gs
            if not np.isfinite(r["daily"]):
                raise ValueError("non-finite yield")
            self._log(list(x) + [r["daily"], r["vol_per_fp"] * 1e3, r["Pi"], r["R_salt"], r["u_in"],
                                 float(r["RH_out"].max())])
        except Exception as e:
            f, g = [0.0, 1e3], [1.0, 1.0, 1.0] + [1.0] * len(gs)
            warnings.warn(f"design {x} failed: {e}")
        out["F"], out["G"] = f, g


def run_optimization(pop=100, gen=80, seed=1, nproc=1, material=None, salt_constraint=True, pi_min=1.0,
                     feed_salinity=None, liquid="water", closure="main", pillar="round", arrangement="inline",
                     scenario=None, out=None, verbose=True):
    """Run NSGA-II and return (front, designs, history) DataFrames; also written as CSV to directory out if given."""
    t0 = time.time()
    pool = None
    kw = {}
    if nproc > 1:
        pool = mp.Pool(nproc)
        kw = dict(elementwise_runner=StarmapParallelization(lambda f, a: pool.starmap(f, a, chunksize=1)))
    hv = HV(ref_point=np.array([0.0, 10.0]))
    hist = []

    def callback(alg):
        F = alg.opt.get("F")
        G = alg.opt.get("G")
        ok = np.all(G <= 0, axis=1) if G is not None else np.ones(len(F), bool)
        h = float(hv(F[ok])) if ok.any() else 0.0
        hist.append(dict(generation=alg.n_gen, n_evals=alg.evaluator.n_eval, hypervolume=h,
                         best_yield_kg_m2_day=float(-F[ok, 0].min()) if ok.any() else 0.0))
        if verbose:
            print(f"gen {alg.n_gen:3d}  evals {alg.evaluator.n_eval:5d}  HV {h:8.3f}  {time.time() - t0:6.0f} s",
                  flush=True)

    with tempfile.TemporaryDirectory() as log_dir:
        problem = ArrayProblem(scenario=scenario, material=material, salt_constraint=salt_constraint, pi_min=pi_min,
                               feed_salinity=feed_salinity, liquid=liquid, closure=closure, pillar=pillar,
                               arrangement=arrangement, log_dir=log_dir, **kw)
        try:
            res = minimize(problem, NSGA2(pop_size=pop), ("n_gen", gen), seed=seed, verbose=False,
                           callback=callback)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        files = sorted(glob.glob(os.path.join(log_dir, "log_*.csv")))
        logs = [pd.read_csv(fn, float_precision="round_trip") for fn in files]
    designs = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=LOG_COLUMNS)
    designs["rt_m"] = designs["tau"] * designs["rb_m"]
    history = pd.DataFrame(hist)
    if res.X is None:
        front = pd.DataFrame(columns=VAR_NAMES + ["rt_m", "yield_kg_m2_day", "volume_L_m2", "Pi", "R"])
    else:
        X, F = np.atleast_2d(res.X), np.atleast_2d(res.F)
        front = pd.DataFrame(X, columns=VAR_NAMES)
        front["rt_m"] = X[:, 2] * X[:, 1]
        front["yield_kg_m2_day"], front["volume_L_m2"] = -F[:, 0], F[:, 1]
        front = front.merge(designs.drop_duplicates(VAR_NAMES)[VAR_NAMES + ["Pi", "R"]], on=VAR_NAMES, how="left")
        front = front.sort_values("volume_L_m2").reset_index(drop=True)
    if out is not None:
        os.makedirs(out, exist_ok=True)
        front.to_csv(os.path.join(out, "pareto_front.csv"), index=False)
        designs.to_csv(os.path.join(out, "designs_all.csv"), index=False)
        history.to_csv(os.path.join(out, "history.csv"), index=False)
        cfg = dict(pop=pop, gen=gen, seed=seed, material=material, salt_constraint=salt_constraint, pi_min=pi_min,
                   feed_salinity=feed_salinity, liquid=liquid, closure=closure, pillar=pillar,
                   arrangement=arrangement, time_s=round(time.time() - t0))
        with open(os.path.join(out, "run_config.json"), "w") as fh:
            json.dump(cfg, fh, indent=1)
    return OptimizationResult(front, designs, history)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m evaporator_array.optimize", description=__doc__.splitlines()[0])
    p.add_argument("--pop", type=int, default=100, help="population size")
    p.add_argument("--gen", type=int, default=80, help="number of generations")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--nproc", type=int, default=1, help="worker processes")
    p.add_argument("--material", choices=sorted(MATERIALS), default=None,
                   help="pillar material with strength and fabrication constraints (default: idealized wick)")
    p.add_argument("--no-salt-constraint", action="store_true", help="report R but do not impose R >= 15")
    p.add_argument("--pi-min", type=float, default=1.0, help="minimum capillary supply ratio")
    p.add_argument("--feed-salinity", type=float, default=None, help="feed NaCl mass fraction (default 0.035)")
    p.add_argument("--liquid", choices=["water", "feed"], default="water",
                   help="liquid viscosity and density in Pi and R: pure water or the NaCl feed")
    p.add_argument("--closure", choices=list(CLOSURES), default="main", help="in-array wind closure")
    p.add_argument("--pillar", choices=["round", "square"], default="round")
    p.add_argument("--arrangement", choices=["inline", "staggered"], default="inline")
    p.add_argument("--out", default="results", help="output directory")
    a = p.parse_args(argv)
    r = run_optimization(pop=a.pop, gen=a.gen, seed=a.seed, nproc=a.nproc, material=a.material,
                         salt_constraint=not a.no_salt_constraint, pi_min=a.pi_min, feed_salinity=a.feed_salinity,
                         liquid=a.liquid, closure=a.closure, pillar=a.pillar, arrangement=a.arrangement, out=a.out)
    best = float(r.front["yield_kg_m2_day"].max()) if len(r.front) else float("nan")
    print(json.dumps(dict(n_front=len(r.front), best_yield_kg_m2_day=best, out=a.out)))


if __name__ == "__main__":
    main()
