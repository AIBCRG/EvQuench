"""E1a: critical quench temperature difference for crack initiation.

Lattice: elastic lattice (no breaking) records max_t max_b eps_b/eps_c,b;
crack initiation at dT_c = dT / peak_ratio (fixed-point refined once because
of temperature-dependent properties). Three strength seeds per case.

References:
 (i) beam theory + weakest link, evaluated with the solver's own temperature
     field:  sigma_edge(t) = E alpha (Tbar - T_edge),  strength of the edge row
     sigma_eff = sigma_f (N_h / N_edge)^(1/m)
 (ii) Manson's closed form for a convectively cooled slab (half thickness H,
     beta = h H / k):  dT_c = (sigma_eff / E alpha)(1.5 + 3.25/beta - 0.5 exp(-16/beta)).
Usage: exp_dtc.py <job> <njobs>
"""
import sys, time
from common import *
import numpy as np
from evquench.materials import get_material
from evquench.thermal import PlateGeometry, HeatSolver, CoolingModel, time_schedule
from evquench.fracture import SpringLattice, LatticeConfig


def peak_ratio(mat, h, dT, seed, t_end):
    g = PlateGeometry()
    T0 = 293.15 + dT
    rng = np.random.default_rng(seed)
    hs = HeatSolver(g, mat, CoolingModel("constant", h_const=h, patchiness=0.0), T0, rng=rng)
    lat = SpringLattice(g.W, g.H, mat, T0, LatticeConfig(ncol=256), rng=rng)
    ts = time_schedule(t_end, dt0=2e-5, growth=1.06, dt_max=t_end / 60)
    edge = lat.X[:, 1] < 1e-9
    hb = np.abs(lat.n[:, 0]) > 0.8
    edge_b = hb & (lat.mid[:, 1] < 0.5 * lat.a)
    rmax, tmax, psi_max = 0.0, 0.0, 0.0
    for i in range(1, len(ts)):
        hs.step(ts[i] - ts[i - 1])
        Tn = lat.interp_nodes(hs.T, g)
        lat.step(Tn, ts[i - 1], ts[i], allow_break=False)
        r = lat.r_prev.max()
        if r > rmax:
            rmax, tmax = float(r), float(ts[i])
        Tbar = hs.T.mean()
        psi = (Tbar - Tn[edge].mean()) / dT
        psi_max = max(psi_max, float(psi))
    N_h = int(hb.sum()); N_e = int(edge_b.sum())
    return rmax, tmax, psi_max, N_h, N_e, float(mat.k(np.array([T0 - 0.5 * dT]))[0])


cases = []
for mname in ("alumina", "zirconia", "sic"):
    for h in (3e3, 1e4, 3e4, 1e5):
        for seed in (0, 1):
            cases.append((mname, h, seed))
k, n = int(sys.argv[1]), int(sys.argv[2])
results = []
for j, (mname, h, seed) in enumerate(cases):
    if j % n != k:
        continue
    t0 = time.time()
    mat = get_material(mname)
    g = PlateGeometry()
    k_ref = float(mat.k(np.array([600.0]))[0])
    Bi = h * g.H / k_ref
    t_end = float(np.clip(0.5 * g.H ** 2 / mat.diffusivity(np.array([600.0]))[0] * (1 if Bi > 3 else 2), 0.05, 4.0))
    dT = 400.0
    r1, *_ = peak_ratio(mat, h, dT, seed, t_end)
    dT1 = float(np.clip(dT / r1, 30, 1500))
    r2, tpk, psi, N_h, N_e, k_mean = peak_ratio(mat, h, dT1, seed, t_end)
    dTc = dT1 / r2
    sig_eff = mat.sigma_f * (N_h / N_e) ** (1 / mat.weibull_m)
    beam = sig_eff / (mat.E * mat.alpha * psi) * (dT1 / dT1)
    beta = h * g.H / k_mean
    manson = sig_eff / (mat.E * mat.alpha) * (1.5 + 3.25 / beta - 0.5 * np.exp(-16 / beta))
    rec = dict(material=mname, h=h, seed=seed, Bi=beta, dTc_lattice=dTc, t_peak=tpk, psi_max=psi,
               dTc_beam_weakest_link=beam, dTc_manson=manson, sigma_eff=sig_eff, N_h=N_h, N_edge=N_e,
               wall=time.time() - t0)
    results.append(rec)
    print(rec, flush=True)
jdump(results, f"dtc_{k}.json")
