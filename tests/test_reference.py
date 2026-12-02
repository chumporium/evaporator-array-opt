"""Reference values of the paper (Surabaya, 21 March, clear sky, wind 1 m s-1, 1 m device, main closure)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaporator_array as ea
from evaporator_array import brine, strength
from evaporator_array.optimize import run_optimization

CONVENTIONAL = dict(H=0.10, rb=0.0125, tau=1.0, St=0.10, Sl=0.05, psi=0.0)
COMPROMISE = dict(H=0.1498471732816293, rb=0.0050041870006372, tau=0.0502202272034722, St=0.0206216188556154,
                  Sl=0.1520906549276321, psi=43.04665719872708)


@pytest.fixture(scope="module")
def scenario():
    return ea.Scenario()


def _simulate(x, sc, **kw):
    return ea.make_design(x["H"], x["rb"], x["tau"], x["St"], x["Sl"], x["psi"], **kw).simulate(sc)


def test_conventional_array(scenario):
    r = _simulate(CONVENTIONAL, scenario)
    assert abs(r["daily"] - 10.506) < 1e-3
    assert abs(r["vol_per_fp"] * 1e3 - 9.8175) < 1e-4
    assert r["Pi"] > 1 and r["R_salt"] > 15


def test_compromise_design(scenario):
    r = _simulate(COMPROMISE, scenario)
    assert abs(r["daily"] - 9.752) < 1e-3
    assert abs(r["vol_per_fp"] * 1e3 - 1.3190) < 1e-4
    assert r["Pi"] > 1 and r["R_salt"] > 15


def test_free_stream_exceeds_canopy(scenario):
    assert _simulate(CONVENTIONAL, scenario, closure="free")["daily"] > _simulate(CONVENTIONAL, scenario)["daily"]


def test_greenhill_buckling():
    E, rho, d, L = 1e9, 1000.0, 0.01, 1.0
    I, q = np.pi * d ** 4 / 64, rho * strength.G_ACC * np.pi * d ** 2 / 4
    assert abs(strength.buckling_factor(d, d, L, E, rho) * q * L ** 3 / (E * I) - 7.837) < 2e-3


def test_brine_properties():
    assert abs(brine.mu_rel(0.0, 20.0) - 1.0) < 1e-12
    assert abs(brine.rho(0.0, 20.0) - 998.2) < 0.1
    assert brine.mu_rel(0.035, 20.0) > 1.0 and brine.rho(0.035, 20.0) > 1020.0


def test_small_optimization():
    r = run_optimization(pop=8, gen=1, seed=1, verbose=False)
    assert len(r.front) >= 1 and len(r.designs) >= 1
    assert (r.front["Pi"] >= 1).all() and (r.front["R"] >= 15).all()
