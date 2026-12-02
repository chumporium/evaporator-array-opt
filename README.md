# evaporator-array-opt

Reduced-order model and multi-objective optimization of 3D solar evaporator arrays: truncated-cone (or truncated-pyramid) pillars of a porous, wetted material on a rectangular lattice over an evaporating base plate. For a given site, day and wind, the model traces direct and diffuse sunlight through the infinite periodic array (with mutual shading), solves the energy and evaporation balance of each pillar as a 1D fin and of the base plate, and marches the in-array air row by row so that downstream rows see warmer, more humid air. The in-array wind speed follows a canopy closure a = 1.63 λ_f^0.52 fitted to rod-canopy measurements. The model returns the daily yield per footprint, the pillar material volume, the capillary supply ratio Π and the solutal Rayleigh number R. NSGA-II (pymoo) then trades daily yield against pillar volume over pillar height, diameter, taper, spacings and array azimuth, subject to Π ≥ 1, R ≥ 15, a minimum gap and the validated closure range λ_f ≤ 0.51. For real pillar materials it adds self-weight buckling, wind-bending and fabrication-size constraints.

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/chumporium/evaporator-array-opt.git
cd evaporator-array-opt
pip install -r requirements.txt
```

Run the commands below from the repository root, or add it to `PYTHONPATH`.

## Quick start

### Evaluate one design

```python
import evaporator_array as ea

sc = ea.Scenario()            # Surabaya (7.25 S, 112.75 E), 21 March, clear sky, wind 1 m/s, 1 m device
d = ea.make_design(H=0.10, rb=0.0125, tau=1.0, St=0.10, Sl=0.05, psi=0.0)   # conventional cylinder array
r = d.simulate(sc)
print(r["daily"], r["vol_per_fp"] * 1e3, r["Pi"], r["R_salt"])
# 10.506 kg m-2 day-1, 9.82 L m-2, Pi 5.09, R 89.5
```

Material, pillar shape, arrangement and wind closure are options:

```python
mat = ea.pillar_material("wood", liquid="feed")          # wet wood, seawater viscosity and density in Pi and R
d = ea.make_design(0.12, 0.006, 0.8, 0.03, 0.10, 30.0, pillar="square", arrangement="staggered",
                   mat=mat, closure="macdonald")
r = d.simulate(sc)
```

### Run an optimization

```bash
python -m evaporator_array.optimize --pop 20 --gen 5 --seed 1 --nproc 4 --out results/demo
```

or from Python:

```python
from evaporator_array.optimize import run_optimization

res = run_optimization(pop=20, gen=5, seed=1, nproc=1, out="results/demo")
print(res.front[["H_m", "rb_m", "tau", "St_m", "Sl_m", "psi_deg", "yield_kg_m2_day", "volume_L_m2"]])
```

With `nproc > 1`, call `run_optimization` under `if __name__ == "__main__":` (required by multiprocessing on Windows and macOS).

## Reproducing the paper's designs

Main front (idealized wick, round in-line pillars, main closure; NSGA-II population 100, 80 generations, seed 1):

```bash
python -m evaporator_array.optimize --pop 100 --gen 80 --seed 1 --nproc 8 --out results/main
```

The compromise design is the TOPSIS choice on this front (Hwang and Yoon 1981, equal weights on yield and volume, both normalized linearly to [0, 1]):

```python
import numpy as np, pandas as pd

f = pd.read_csv("results/main/pareto_front.csv").sort_values("volume_L_m2").reset_index(drop=True)
X = np.c_[f["yield_kg_m2_day"], f["volume_L_m2"]]
W = 0.5 * (X - X.min(0)) / (X.max(0) - X.min(0))
best, worst = np.array([W[:, 0].max(), W[:, 1].min()]), np.array([W[:, 0].min(), W[:, 1].max()])
dp, dm = np.linalg.norm(W - best, axis=1), np.linalg.norm(W - worst, axis=1)
print(f.loc[int(np.argmax(dm / (dp + dm)))])
```

| Design | H (cm) | D_base (cm) | τ | S_t (cm) | S_l (cm) | ψ (°) | Yield (kg m⁻² day⁻¹) | Volume (L m⁻²) |
|---|---|---|---|---|---|---|---|---|
| Conventional array | 10.0 | 2.50 | 1.00 | 10.0 | 5.0 | 0 | 10.506 | 9.82 |
| Compromise design | 14.98 | 1.001 | 0.0502 | 2.06 | 15.21 | 43.0 | 9.752 | 1.319 |

The exact parameters of both designs are in `tests/test_reference.py`.

Material co-optimization (strength and fabrication constraints, salt criterion reported but not imposed, supply and salt criteria with seawater properties), for example wood with seeds 1–3:

```bash
python -m evaporator_array.optimize --pop 100 --gen 80 --seed 1 --material wood --no-salt-constraint --liquid feed --out results/wood_s1
```

Further runs of the paper: `--pi-min 1.3` (supply margin), `--feed-salinity 0.15` (brine feed), `--pillar square`, `--arrangement staggered`, `--closure macdonald` and `--closure free`.

## Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--pop`, `--gen`, `--seed` | 100, 80, 1 | NSGA-II population, generations, random seed |
| `--nproc` | 1 | worker processes (results do not depend on it) |
| `--material` | none | pillar material from `evaporator_array.materials.MATERIALS`; adds buckling, wind-bending (safety factor 3, wind 10 m s⁻¹) and tip/base diameter ≥ d_fab constraints and widens the bounds (D ≤ 8 cm, H ≤ H_max, S ≥ 1 cm). Without it the pillar is an idealized wick (K = 10⁻¹⁰ m², P_c = 5 kPa, k = 0.3 W m⁻¹ K⁻¹) |
| `--no-salt-constraint` | off | report R but do not impose R ≥ 15 |
| `--pi-min` | 1.0 | minimum supply ratio Π |
| `--feed-salinity` | 0.035 | feed NaCl mass fraction (water activity, R, feed properties) |
| `--liquid` | water | viscosity and density in Π and R: `water` or `feed` (NaCl solution at the feed salinity, 20 °C) |
| `--closure` | main | in-array wind: `main` (a = 1.63 λ_f^0.52), `macdonald` (a = 9.6 λ_f, Macdonald 2000) or `free` (u_in = u_H; no λ_f limit) |
| `--pillar` | round | `round` (truncated cone) or `square` (truncated pyramid, faces normal to the array axis) |
| `--arrangement` | inline | `inline` or `staggered` (alternate rows shifted by S_t/2) |
| `--out` | results | output directory |

Decision variables and default bounds: H 1–15 cm, base radius r_b 0.5–3 cm (D 1–6 cm), taper τ = r_top/r_base 0.05–1.5, S_t and S_l 2–100 cm, array azimuth ψ 0–90° from north. For square pillars r_b and r_top are half-widths.

## Outputs

`pareto_front.csv` (non-dominated feasible designs, sorted by volume) and `designs_all.csv` (every simulated design; designs rejected before simulation by the gap, closure-range, strength or fabrication checks are not listed):

| Column | Unit | Meaning |
|---|---|---|
| `H_m` | m | pillar height |
| `rb_m`, `rt_m` | m | base and top radius (half-width for square pillars) |
| `tau` | – | taper r_top / r_base |
| `St_m`, `Sl_m` | m | cross-wind and along-wind spacing |
| `psi_deg` | ° | array-axis (wind) azimuth from north, clockwise |
| `yield_kg_m2_day` | kg m⁻² day⁻¹ | daily evaporation per footprint |
| `volume_L_m2` | L m⁻² | pillar material volume per footprint |
| `Pi` | – | capillary supply ratio (first row, peak hour) |
| `R` | – | solutal Rayleigh number |
| `u_in_m_s` | m s⁻¹ | in-array air speed (`designs_all.csv` only) |
| `RH_out_max` | – | maximum hourly relative humidity of the air leaving the array (`designs_all.csv` only) |

`history.csv`: `generation`, `n_evals`, `hypervolume` (feasible front, reference point yield 0 and volume 10 L m⁻²) and `best_yield_kg_m2_day`. `run_config.json` records the options.

## Package layout

| Module | Content |
|---|---|
| `evaporator_array/model.py` | `Scenario` (site, day, clear-sky irradiance via pvlib, air temperature, dew point, wind, device length, cloud fraction), `Design` (array model and daily simulation) and `make_design` |
| `evaporator_array/optics.py` | `Frustum`, `SqFrustum`, periodic `Lattice`, ray tracing of beam and isotropic diffuse radiation |
| `evaporator_array/thermal.py` | transfer correlations (Zukauskas tube bank, flat plate, Churchill-Chu, Lloyd-Moran), moist-air properties, `Material`, fin and base-plate solvers |
| `evaporator_array/natconv.py` | slender-cylinder natural-convection correction (Popiel 2008) |
| `evaporator_array/brine.py` | NaCl solution viscosity (Kestin et al. 1981) and density (Rowe and Chou 1970) |
| `evaporator_array/strength.py` | self-weight buckling, wind-bending stress and tip deflection of frustum pillars; `python -m evaporator_array.strength` runs analytical checks |
| `evaporator_array/materials.py` | wet properties of the pillar materials and `pillar_material` |
| `evaporator_array/optimize.py` | NSGA-II problem, `run_optimization` and the command-line interface |

`Design.simulate(sc)` returns a dictionary with `daily` (kg m⁻² day⁻¹) and its components `daily_side`, `daily_top`, `daily_base`, `per_fp_hourly` (kg m⁻² h⁻¹), `Pi`, `R_salt`, `vol_per_fp` (m³ m⁻²), `wet_per_fp` (wetted area per footprint), `u_in` (m s⁻¹), `T_air_out` (K) and `RH_out` of the air leaving the array, `N_rows`, and `air_clamped`. Class attributes of `Design` (`h_side_mult`, `h_base_mult`, `air_mult`, `dT_nat`, `top_mode`, `side_corr`, `wind_rel_deg`, `base_len`, `Tw_offset`) control the sensitivity cases; their defaults are the main model.

## Pillar materials

Wet properties (model values) used with `--material`:

| Key | E_wet (Pa) | Strength (Pa) | ρ_wet (kg m⁻³) | d_fab (mm) | k (W m⁻¹ K⁻¹) | α | K (m²) | P_c (Pa) |
|---|---|---|---|---|---|---|---|---|
| `wood` | 7.2 × 10⁹ | 34 × 10⁶ | 1110 | 8 | 0.15 | 0.95 | 1 × 10⁻¹² | 1250 |
| `woodfine` | as wood | | | 4 | | | | |
| `woodlowhyd` | as wood | | | | | | 1 × 10⁻¹³ | 3950 |
| `woodhighhyd` | as wood | | | | | | 1 × 10⁻¹¹ | 395 |
| `carbwood` | 7.0 × 10⁹ | 15 × 10⁶ | 1150 | 15 | 0.40 | 0.96 | 5 × 10⁻¹² | 3000 |
| `pva` | 3.7 × 10⁴ | 2.1 × 10⁵ | 1030 | 14 | 0.35 | 0.96 | 1.9 × 10⁻¹² | 4800 |
| `melamine` | 3.0 × 10⁴ | 1.1 × 10⁴ | 1000 | 25 | 0.60 | 0.95 | 1.3 × 10⁻⁹ | 1200 |
| `cellulose` | 3.0 × 10⁴ | 1.0 × 10⁴ | 1000 | 8 | 0.44 | 0.92 | 1.3 × 10⁻¹² | 1400 |

All materials allow heights up to 40 cm. The base plate keeps k = 0.3 W m⁻¹ K⁻¹ and α = 0.95.

## Tests

```bash
python -m pytest tests
```

## Citation

Munandar E., Nurbillah A., Nasruddin N., Co-optimizing pillar material, shape and layout of 3D solar evaporator arrays for seawater and brine evaporation, submitted to Desalination (2026).

## License

MIT, see `LICENSE`.
