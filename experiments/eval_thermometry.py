"""E4: event thermometry accuracy (passive mode)."""
import glob, os
from common import *
import numpy as np

files = sorted(glob.glob(os.path.join(OBS, 'alumina_T*_water_quench_*_passive.npz')))
bins = np.arange(300, 1051, 50)
out = dict(per_run=[], vs_T={})
acc = {m: [[] for _ in range(len(bins) - 1)] for m in ('T_nom', 'T_cal')}
for f in files:
    d = np.load(f)
    Tg = d['T_gt'] - 273.15
    for m in ('T_nom', 'T_cal'):
        Te = d[m] - 273.15
        vis = (Tg >= 550) & np.isfinite(Te)
        err = (Te - Tg)[vis]
        if len(err) == 0:
            continue
        rec = dict(file=os.path.basename(f), method=m, rmse=float(np.sqrt(np.mean(err ** 2))),
                   bias=float(np.mean(err)), p95_abs=float(np.percentile(np.abs(err), 95)),
                   coverage=float(np.isfinite(Te)[Tg >= 550].mean()))
        # per evaluation time
        rec['rmse_per_time'] = [float(np.sqrt(np.nanmean(((Te[k] - Tg[k])[Tg[k] >= 550]) ** 2))) for k in range(len(Tg))]
        out['per_run'].append(rec)
        for b in range(len(bins) - 1):
            sel = (Tg >= bins[b]) & (Tg < bins[b + 1]) & np.isfinite(Te)
            acc[m][b].append((Te - Tg)[sel])
        print(rec['file'], m, round(rec['rmse'], 2), round(rec['bias'], 2))
for m in acc:
    rm, bi, nn = [], [], []
    for b in range(len(bins) - 1):
        e = np.concatenate(acc[m][b]) if acc[m][b] else np.array([])
        rm.append(float(np.sqrt(np.mean(e ** 2))) if len(e) else None)
        bi.append(float(np.mean(e)) if len(e) else None)
        nn.append(int(len(e)))
    out['vs_T'][m] = dict(T_bin_lo=bins[:-1].tolist(), rmse=rm, bias=bi, n=nn)
jdump(out, 'thermometry.json')
