# EvQuench-Sim

**A physics-based event-camera simulator for observing thermal-shock fracture in ceramics.**

EvQuench-Sim predicts what an event camera (Prophesee EVK4 / Sony IMX636 class) records while a hot
ceramic plate is quenched and cracks. It couples five physics modules:

1. **Heat flow:** 2D transient conduction in an edge-quenched plate, with temperature-dependent properties, a convective or boiling quench law and radiative face losses.
2. **Thermo-elastic fracture:** a disordered spring lattice with Weibull bond strength, quasi-static crack growth and microsecond crack timing.
3. **Radiometry:** Planck emission through an 850 nm band-pass filter, slit-cavity emission of open cracks, and optional 850 nm LED illumination.
4. **Optics:** the camera equation, sub-pixel crack rasterisation and a point-spread function, giving 1280 × 720 pixels at 8 µm per pixel.
5. **Event sensor:** a log photoreceptor with photocurrent-dependent bandwidth, threshold mismatch, refractory period, shot-noise and leak events, and an event-rate controller.

Every simulated event carries a ground-truth label (thermal, crack or noise). The full temperature field
and every crack's initiation time and opening are known exactly.

![EvQuench-Sim modules and outputs](results/figures/fig1_pipeline.png)

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/<your-account>/evquench-sim.git
cd evquench-sim
pip install -r requirements.txt
# optional: install the package itself
pip install -e .
```

## Quick start

```python
from evquench.scenario import PhysicsConfig, simulate_physics, ObsConfig, observe

# 1. physics: alumina quenched from 800 °C into water, 300 ms
trace = simulate_physics(PhysicsConfig(material="alumina", T0_C=800, cooling="water_quench", t_end=0.3))

# 2. observation: replay the same physics through different camera set-ups
obs_glow = observe(trace, ObsConfig(led=False))   # thermal glow only
obs_led  = observe(trace, ObsConfig(led=True))    # 850 nm LED ring, 10 W/m^2

ev = obs_led.events   # structured array: t [us], x, y, p (+1/-1), label (0 thermal, 1 crack, 2 noise)
print(len(ev), "events;", trace.stats["n_broken"], "broken bonds")
```

A complete minimal example is in [`examples/quickstart.py`](examples/quickstart.py). It runs in about two
minutes on a laptop.

Physics and observation are separate stages. A physics trace takes about 1 min to compute. It can then be
replayed through any optics or sensor configuration, about 1–1.5 min each.

## Reproducing the results

All results in `results/` can be regenerated with the scripts in `experiments/`, run from that folder.
Scripts that take `<job> <njobs>` can be run as parallel shards (`python run_physics.py 0 2` and
`python run_physics.py 1 2`).

| Step | Command | Output |
|---|---|---|
| Module verification | `python exp_verify.py` | `results/raw/verify.json` |
| Observability map | `python exp_visibility.py` | `results/raw/visibility.json` |
| Physics traces (26 runs) | `python run_physics.py 0 1` | `data/traces/` |
| Crack-initiation threshold vs Biot number | `python exp_dtc.py 0 1` | `results/raw/dtc_0.json` |
| Crack-pattern statistics | `python eval_fracture.py` | `results/raw/fracture.json` |
| Passive and LED observations | `python run_observe.py 0 1` | `data/observations/` |
| Crack detection and timing | `python eval_detection.py` | `results/raw/detection.json` |
| Event thermometry | `python eval_thermometry.py` | `results/raw/thermometry.json` |
| Event camera vs high-speed camera | `python exp_frames.py` | `results/raw/frames.json` |
| Sensitivity study | `python run_robust.py 0 1` | `results/raw/robust_0.json` |
| Figures and tables | `python make_figures.py`, `python make_tables.py` | `results/figures/`, `results/tables/` |

The full pipeline takes several hours on two CPU cores and needs about 1.5 GB of disk for `data/`.

## Repository layout

```
evquench/            simulator package
  materials.py       alumina, 3Y-TZP zirconia, SiC property models
  thermal.py         heat solver, quench laws, analytic slab solution
  fracture.py        thermo-elastic spring lattice with brittle bond failure
  radiometry.py      Planck radiometry, filter, QE, LED illumination
  render.py          scene-to-pixel rendering and crack rasterisation
  sensor.py          event-sensor model
  scenario.py        physics trace, observation, ground-truth maps, calibration reference
  analysis.py        thermometry, threshold calibration, crack detection, timing, metrics
experiments/         scripts that produce every result
examples/            minimal runnable example
results/
  raw/               result files (JSON) behind every table and figure
  tables/            result tables (CSV)
  figures/           figures (PNG)
```

## Data

- **Included in this repository:** the final results (`results/raw/*.json`, `results/tables/*.csv`) and figures. These are enough to check every reported number without rerunning the simulations.

## Authors

- **Muhammad Hamza Zafar**, Department of Engineering Sciences, University of Agder, Norway
- **Naureen Akhtar**, Department of Engineering Sciences, University of Agder, Norway
