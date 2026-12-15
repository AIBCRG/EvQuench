"""E6: event camera vs simulated high-speed frame camera on the same scene ROI.

Both sensors see the same photo-electron rate (same optics, object-side NA and QE).
Frame camera: global shutter, exposure 0.9/fps, Poisson shot noise, 5 e- read
noise, 20 ke- full well, 12-bit ADC. Both detectors integrate: events by cumulative excess over side windows, frames
by the spatially high-passed change since the first frame. Timing is evaluated on ground-truth crack
pixels for both sensors (oracle localisation), so only *when* each sensor first
registers the crack is compared."""
import os
from common import *
import numpy as np
from scipy.ndimage import gaussian_filter
from evquench.analysis import crack_times_signed
from scipy.ndimage import binary_dilation

FULL_WELL, READ_E, BITS = 20000.0, 5.0, 12
FPS = [250, 1000, 5000, 20000]
out = {}
for mode, pol in (('led', -1), ('passive', +1)):
    fn = os.path.join(OBS, f'alumina_T800_water_quench_s1_t300ms_{mode}.npz')
    d = np.load(fn)
    kt = d['key_times'].astype(float).copy()
    for i in range(1, len(kt)):                        # make jump keys strictly increasing
        if kt[i] <= kt[i - 1]:
            kt[i] = kt[i - 1] + 1e-9
    LR = d['roi_logr'].astype(float)                   # (nk, h, w) log e-/s
    r0, r1, c0, c1 = d['roi']
    init = d['init'][r0:r1, c0:c1].astype(float)
    gt = np.isfinite(init)
    gt_idx = np.flatnonzero(gt.ravel())
    t_gt = init.ravel()[gt_idx]
    # matched crack-free control pixels: same rows, >= 12 px from any crack
    far = ~binary_dilation(d['mask'][r0:r1, c0:c1], iterations=12)
    rows_gt = np.unique(np.nonzero(gt)[0])
    ctrl = far & np.isin(np.arange(gt.shape[0])[:, None] * np.ones((1, gt.shape[1]), int), rows_gt)
    rngc = np.random.default_rng(1)
    cidx = np.flatnonzero(ctrl.ravel())
    cidx = rngc.choice(cidx, size=min(len(cidx), 2 * len(gt_idx)), replace=False)
    ctrl = np.zeros(gt.size, bool); ctrl[cidx] = True; ctrl = ctrl.reshape(gt.shape)
    h, w = LR.shape[1:]
    flat = LR.reshape(len(kt), -1)
    t_end = float(kt[-1])
    res = {}
    # ---------------- event camera (same ROI) ----------------
    ev = d['events']
    m = (ev['y'] >= r0) & (ev['y'] < r1) & (ev['x'] >= c0) & (ev['x'] < c1)
    evr = np.zeros(int(m.sum()), dtype=[('t', np.int64), ('x', np.int64), ('y', np.int64), ('p', np.int8)])
    evr['t'] = ev['t'][m]; evr['x'] = ev['x'][m].astype(np.int64) - c0; evr['y'] = ev['y'][m].astype(np.int64) - r0
    evr['p'] = ev['p'][m]
    from scipy.ndimage import minimum_filter
    from skimage.morphology import disk as _disk
    tmin = minimum_filter(np.where(gt, init, np.inf), footprint=_disk(3), mode='constant', cval=np.inf).ravel()

    def pick(curve, fa_max=0.05):
        """Operating point: highest hit rate with false-alarm fraction <= fa_max."""
        ok = [c for c in curve if c['false_alarm_frac'] <= fa_max]
        best = max(ok, key=lambda c: c['hit_frac']) if ok else min(curve, key=lambda c: c['false_alarm_frac'])
        return {k: v for k, v in best.items()}

    def summarise(td_gt, td_ctrl, n_gt, n_ctrl):
        errs = np.array([td_gt[p] - tmin[p] for p in td_gt if np.isfinite(tmin[p])])
        tp = errs[errs >= -1e-3] if len(errs) else errs            # not earlier than 1 ms before the crack
        return dict(hit_frac=float(len(tp) / max(n_gt, 1)), early_frac=float((errs < -1e-3).mean()) if len(errs) else 0.0,
                    false_alarm_frac=float(len(td_ctrl) / max(n_ctrl, 1)),
                    abs_median_err_s=float(np.median(np.abs(tp))) if len(tp) else None,
                    median_err_s=float(np.median(tp)) if len(tp) else None)

    EXC = [2, 3, 4, 6, 8, 12, 16, 24, 32]
    tg = crack_times_signed(evr, gt, pol, width=w, excess=EXC)
    tc = crack_times_signed(evr, ctrl, pol, width=w, excess=EXC)
    ev_rate = len(evr) * 4 / t_end                     # bytes/s at 4 bytes per event
    curve = [dict(threshold=e, **summarise({p: t * 1e-6 for p, t in tg[e].items()}, tc[e], len(gt_idx), int(ctrl.sum())))
             for e in EXC]
    res['events'] = dict(bytes_per_s=ev_rate, n_events=int(len(evr)), curve=curve, **pick(curve))
    print(mode, 'events', res['events'], flush=True)
    rng = np.random.default_rng(0)
    for fps in FPS:
        texp = 0.9 / fps
        nfr = int(t_end * fps)
        all_idx = np.r_[gt_idx, np.flatnonzero(ctrl.ravel())]
        ZS = [3, 4, 5, 6, 8, 10, 14]
        first = np.full((len(ZS), len(all_idx)), np.nan)
        prev = None
        nsub = 4
        gain = FULL_WELL / (2 ** BITS - 1)
        for k in range(nfr):
            ta = k / fps
            ts = ta + (np.arange(nsub) + 0.5) / nsub * texp
            # interpolate log-rate in time (piecewise linear between key instants)
            j = np.searchsorted(kt, ts).clip(1, len(kt) - 1)
            wgt = ((ts - kt[j - 1]) / (kt[j] - kt[j - 1])).clip(0, 1)
            rbar = np.mean([np.exp(flat[jj - 1] * (1 - ww) + flat[jj] * ww) for jj, ww in zip(j, wgt)], axis=0)
            e = rng.poisson(np.minimum(rbar * texp, 5 * FULL_WELL)).astype(float) + rng.normal(0, READ_E, rbar.size)
            dn = np.clip(np.round(e / gain), 0, 2 ** BITS - 1)
            F = np.log(np.maximum(dn, 0.5) * gain).reshape(h, w)
            if prev is None:
                F0 = F.copy()
            else:
                # cumulative change since the first frame, spatially high-passed
                # (the frame-camera analogue of integrating events)
                dF = (F - F0) * pol
                resid = dF - gaussian_filter(dF, 4)
                s = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9
                rz = resid.ravel()[all_idx] / s
                for iz, zz in enumerate(ZS):
                    hp = (rz > zz) & np.isnan(first[iz])
                    first[iz, hp] = ta + texp / 2
            prev = F
        ng = len(gt_idx)
        curve = []
        for iz, zz in enumerate(ZS):
            fz = first[iz]
            td_gt = {int(p): fz[i] for i, p in enumerate(gt_idx) if np.isfinite(fz[i])}
            td_c = {int(p): fz[ng + i] for i, p in enumerate(all_idx[ng:]) if np.isfinite(fz[ng + i])}
            curve.append(dict(threshold=zz, **summarise(td_gt, td_c, ng, int(ctrl.sum()))))
        res[str(fps)] = dict(bytes_per_s=h * w * fps * BITS / 8, frames=nfr, exposure_s=texp, curve=curve, **pick(curve))
        print(mode, fps, res[str(fps)], flush=True)
    res['roi_shape'] = [int(h), int(w)]
    res['duration_s'] = t_end
    res['n_gt_pixels'] = int(len(gt_idx))
    out[mode] = res
jdump(out, 'frames.json')
