"""E0: module verification against analytic references."""
import time, copy
from common import *
import numpy as np
from evquench.materials import ALUMINA, get_material
from evquench.thermal import PlateGeometry, HeatSolver, CoolingModel, time_schedule, slab_robin_analytic
from evquench.fracture import SpringLattice, LatticeConfig
from evquench.radiometry import Radiometer, wien_dT_per_event, FilterConfig
from evquench.sensor import EventSensor, SensorConfig

import sys
PARTS = sys.argv[1:] or ["heat", "elastic", "law", "latency"]
try:
    out = jload("verify.json")
except Exception:
    out = {}

# ---------------------------------------------------------------- heat -------
m = copy.copy(ALUMINA)
m.k = lambda T: np.full_like(np.asarray(T, float), 10.0)
m.cp = lambda T: np.full_like(np.asarray(T, float), 1000.0)
alpha_d = 10.0 / (m.rho * 1000.0)
heat = {}
for ny in ((72, 144, 288) if "heat" in PARTS else ()):
    g = PlateGeometry(nx=16, ny=ny)
    for h in (3e3, 3e4):
        s = HeatSolver(g, m, CoolingModel("constant", h_const=h, patchiness=0), T0=1273.15, face_losses=False)
        ts = time_schedule(0.5)
        snaps = {}
        for i in range(1, len(ts)):
            s.step(ts[i] - ts[i - 1])
            for tt in (0.01, 0.05, 0.2, 0.5):
                if abs(ts[i] - tt) < 1e-9 or (ts[i - 1] < tt <= ts[i] and tt not in snaps):
                    snaps[tt] = (ts[i], s.T[:, 0].copy())
        x, y = g.cell_centres()
        errs = {}
        prof = {}
        for tt, (tact, Tn) in snaps.items():
            Ta = slab_robin_analytic(y, tact, g.H, alpha_d, 10.0, h, 1273.15, 293.15)
            errs[str(tt)] = float(np.abs(Tn - Ta).max())
            prof[str(tt)] = dict(y=y.tolist(), num=Tn.tolist(), ana=Ta.tolist(), t=tact)
        heat[f"ny{ny}_h{int(h)}"] = dict(max_abs_err_K=errs, profiles=prof if ny == 144 else None)
        print("heat", ny, h, errs, flush=True)
if heat: out["heat"] = heat

# ------------------------------------------------------ lattice elasticity ---
g = PlateGeometry()
res_el = {}
for disorder in ((0.0, 0.2) if "elastic" in PARTS else ()):
    lat = SpringLattice(g.W, g.H, ALUMINA, T0=1073.15, cfg=LatticeConfig(ncol=256, disorder=disorder),
                        rng=np.random.default_rng(1))
    prof = lambda yy: 1073.15 - 300 * np.exp(-yy / 1e-3)
    Tn = prof(lat.X[:, 1])
    lat.step(Tn, 0, 1e-3, allow_break=False)
    dT = lat.bond_dT(Tn)
    eps = lat.mech_strain(dT)
    hmask = np.abs(lat.n[:, 0]) > 0.95
    y = lat.mid[hmask, 1]
    yy = np.linspace(0, lat.X[:, 1].max(), 20001)
    Tbar = np.trapezoid(prof(yy), yy) / yy[-1]
    Tb = 0.5 * (Tn[lat.P] + Tn[lat.Q])[hmask]
    ana = ALUMINA.alpha * (Tbar - Tb)
    bins = np.linspace(0, g.H, 41)
    ib = np.digitize(y, bins)
    yc, num, an = [], [], []
    for k in range(1, len(bins)):
        mm = ib == k
        if mm.sum() > 5:
            yc.append(float(y[mm].mean())); num.append(float(eps[hmask][mm].mean())); an.append(float(ana[mm].mean()))
    num, an = np.array(num), np.array(an)
    rel = float(np.abs(num - an).max() / np.abs(an).max())
    res_el[f"disorder{disorder}"] = dict(y=yc, lattice=num.tolist(), analytic=an.tolist(), max_rel_err=rel,
                                         edge_rel_err=float((num[0] - an[0]) / an[0]))
    print("elastic disorder", disorder, "max rel err", rel, flush=True)
if res_el: out["elastic"] = res_el

# ----------------------------------------------- event-per-kelvin law --------
law = {}
for C in ((0.1, 0.2, 0.3) if "law" in PARTS else ()):
    for lamc in (650e-9, 850e-9, 950e-9):
        R = Radiometer(filt=FilterConfig(center=lamc))
        sc = SensorConfig(width=64, height=64, C=C, sigma_C=0.0, noise_scale=0.0, r_leak=0.0)
        sens = EventSensor(sc, rng=np.random.default_rng(0))
        mat = get_material("sic")      # grey body: isolates the Planck term
        t = np.linspace(0, 50.0, 2001)                # slow cooling 1100 C -> 300 C
        Tk = 1373.15 - 800 * t / t[-1]
        for k in range(len(t)):
            r = np.full((64, 64), R.pixel_rate(np.array([Tk[k]]), mat)[0])
            if k == 0: sens.reset(t[k], r, r)
            else: sens.advance(t[k], r, r)
        ev = sens.events()
        tev = ev["t"] * 1e-6
        Tev = np.interp(tev, t, Tk)
        # cumulative events per pixel vs temperature, against the Planck integral
        Tq = np.arange(1100, 399, -10) + 273.15
        tq = np.interp(-Tq, -Tk, t)
        Nmeas = np.array([(tev <= tt).sum() / (64 * 64) for tt in tq])
        logr = np.log(R.pixel_rate(Tq, mat))
        Npred = (logr[0] - logr) / C
        Tc = Tq
        exact = C / np.array([R.dlogr_dT(T, mat) for T in Tc])
        vis = Tq >= 600 + 273.15
        dev = float(np.abs(Nmeas - Npred)[vis].max())
        law[f"C{C}_lam{int(lamc*1e9)}"] = dict(T_C=(Tc - 273.15).tolist(), N_measured=Nmeas.tolist(),
                                               N_predicted=Npred.tolist(), dT_exact=exact.tolist(),
                                               dT_wien=wien_dT_per_event(C, lamc, Tc).tolist(),
                                               max_dev_events_T_ge_600C=dev,
                                               rel_dev_T_ge_600C=float(dev / Npred[vis].max()))
        print("law", C, lamc, "max deviation (events) above 600 C:", dev, "of", Npred[vis].max(), flush=True)
if law: out["event_law"] = law

# ---------------------------------------------------- latency vs light -------
lat_res = []
for r_level in (np.logspace(2.5, 7.5, 11) if "latency" in PARTS else ()):
    sc = SensorConfig(width=200, height=1, sigma_C=0.0, noise_scale=0.0, r_leak=0.0)
    sens = EventSensor(sc, rng=np.random.default_rng(0))
    r0 = np.full((1, 200), r_level)
    sens.reset(0.0, r0, r0)
    sens.advance(1e-3, r0, r0)
    r1 = r0 * np.exp(0.5)                              # +0.5 log step at t = 1 ms
    sens.advance(1e-3, r1, r1)
    sens.advance(1e-3 + 0.2, r1, r1)
    ev = sens.events()
    first = (ev["t"].min() * 1e-6 - 1e-3) if len(ev) else np.nan
    tau = sc.tau_min + sc.Q_tau / r_level
    lat_res.append(dict(r=float(r_level), latency_s=float(first),
                        predicted_s=float(tau * np.log(0.5 / (0.5 - sc.C)))))
if lat_res: out["latency"] = lat_res
print("latency", [(round(d['r']), d['latency_s']) for d in lat_res])
jdump(out, "verify.json")
