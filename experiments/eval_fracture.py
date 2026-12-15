"""E1b: crack-pattern statistics from the quench-severity sweep (alumina, h = 3e4).
Crack spacing at depth y: number of distinct cracks crossing the line y
(broken-bond midpoints within +-a of y, clustered within 3a along x)."""
import glob, os
from common import *
import numpy as np
from evquench.scenario import load_trace


def n_cracks_at(mid, y, a, W):
    sel = np.abs(mid[:, 1] - y) < a
    if not sel.any():
        return 0
    x = np.sort(mid[sel, 0])
    gaps = np.diff(np.r_[x, x[0] + W])
    return int((gaps > 3 * a).sum()) if len(x) > 1 else 1


out = dict(runs=[])
for f in sorted(glob.glob(os.path.join(TR, 'alumina_T*_water_quench_s1[01]_t500ms.pkl'))):
    tr = load_trace(f)
    a = tr.lattice_a; W = tr.geom.W
    depths = np.arange(0.1e-3, 3.0e-3, 0.1e-3)
    ncr = [n_cracks_at(tr.mid, y, a, W) for y in depths]
    spacing = [W / n if n > 0 else None for n in ncr]
    first_t = float(tr.break_time.min()) if len(tr.break_time) else None
    # crack length distribution: depth reached by each crack (cluster by cascade and edge contact)
    rec = dict(file=os.path.basename(f), T0=tr.cfg.T0_C, dT=tr.cfg.T0_C - 20, seed=tr.cfg.seed,
               n_broken=int(tr.stats['n_broken']), depth_mm=(depths * 1e3).tolist(), n_cracks=ncr,
               spacing_mm=[s * 1e3 if s else None for s in spacing],
               max_depth_mm=float(tr.mid[:, 1].max() * 1e3) if len(tr.mid) else 0.0,
               first_crack_ms=first_t * 1e3 if first_t is not None else None,
               T_surface_at_first=None)
    if first_t is not None:
        i = np.searchsorted(tr.times, first_t)
        rec['T_surface_at_first'] = float(tr.T_surface[min(i, len(tr.T_surface) - 1)] - 273.15)
    out['runs'].append(rec)
    print(rec['file'], rec['n_broken'], 'edge cracks', ncr[1], 'max depth', round(rec['max_depth_mm'], 2), flush=True)
# crack initiation in boiling vs effective-h quench
for f in sorted(glob.glob(os.path.join(TR, 'alumina_T800_water_*_s0_*.pkl'))):
    tr = load_trace(f)
    out.setdefault('cooling_compare', []).append(dict(
        file=os.path.basename(f), cooling=tr.cfg.cooling, t=tr.times.tolist(),
        T_surface_C=(tr.T_surface - 273.15).tolist(),
        break_time_ms=(tr.break_time * 1e3).tolist(), n_broken=int(tr.stats['n_broken'])))
# crack opening at birth vs final, and delay until optical emergence
births = []
for f in sorted(glob.glob(os.path.join(TR, 'alumina_T*_water_quench_s[012]_t300ms.pkl'))):
    tr = load_trace(f)
    first_w, t1, t2 = {}, {}, {}
    for key in tr.keys:
        t, i, frac, jump, ids, w = key
        for b, ww in zip(ids, w):
            b = int(b)
            if b not in first_w: first_w[b] = ww
            if ww >= 1e-6 and b not in t1: t1[b] = t
            if ww >= 2e-6 and b not in t2: t2[b] = t
    bt = dict(zip(map(int, tr.bonds), tr.break_time))
    births.append(dict(T0=tr.cfg.T0_C, seed=tr.cfg.seed,
                       w_birth_um=[first_w[b] * 1e6 for b in bt],
                       w_final_um=(tr.opening_final * 1e6).tolist(),
                       delay_1um_ms=[(t1[b] - bt[b]) * 1e3 for b in bt if b in t1],
                       delay_2um_ms=[(t2[b] - bt[b]) * 1e3 for b in bt if b in t2],
                       frac_reach_1um=len(t1) / max(len(bt), 1), frac_reach_2um=len(t2) / max(len(bt), 1)))
    print('birth', os.path.basename(f), np.median(births[-1]['w_birth_um']), np.median(births[-1]['delay_1um_ms']) if births[-1]['delay_1um_ms'] else None)
out['births'] = births
jdump(out, 'fracture.json')
