"""E3/E5: crack detection and timing.
Threshold (z_high, z_low = z_high/2) tuned on seed-0 alumina runs per mode,
then frozen and reported on held-out seeds 1-2 and on the other materials."""
import glob, os
from common import *
import numpy as np
from evquench.analysis import detect_cracks, pixel_metrics, crack_times_signed, timing_errors
from evquench.scenario import load_trace, opening_time_map

files = sorted(glob.glob(os.path.join(OBS, '*.npz')))
MODES = {
    'led': ('_led', 'L_nom', -1),
    'passive_nominal': ('_passive', 'L_nom', +1),
    'passive_cal_est': ('_passive', 'L_cal_est', +1),
    'passive_cal_true': ('_passive', 'L_cal_true', +1),
}
ZGRID = [3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
W_BINS = [0, 0.5, 1, 2, 5, 1e9]


def parse(fn):
    b = os.path.basename(fn)
    mat = b.split('_')[0]
    T0 = int(b.split('_T')[1].split('_')[0])
    seed = int(b.split('_s')[1].split('_')[0])
    cool = 'water_boiling' if 'boiling' in b else 'water_quench'
    return mat, T0, seed, cool


cache = {}
def get(fn, key):
    if (fn, key) not in cache:
        cache[(fn, key)] = np.load(fn, allow_pickle=False)[key]
    return cache[(fn, key)]


out = dict(tuning={}, test={}, other={}, recall_vs_opening={}, timing={})
for mode, (suffix, key, pol) in MODES.items():
    fs = [f for f in files if f.endswith(suffix + '.npz')]
    train = [f for f in fs if parse(f)[0] == 'alumina' and parse(f)[2] == 0 and parse(f)[3] == 'water_quench']
    test = [f for f in fs if parse(f)[0] == 'alumina' and parse(f)[2] in (1, 2) and parse(f)[3] == 'water_quench']
    other = [f for f in fs if parse(f)[0] != 'alumina' or parse(f)[3] != 'water_quench']
    # ---- tuning
    tun = {}
    for z in ZGRID:
        f1s = []
        for f in train:
            det, _ = detect_cracks(get(f, key), pol, z_high=z, z_low=z / 2)
            f1s.append(pixel_metrics(det, get(f, 'mask'))['f1'])
        tun[z] = float(np.mean(f1s))
    zbest = max(tun, key=tun.get)
    out['tuning'][mode] = dict(grid=tun, z_high=zbest)
    print(mode, 'tuned z', zbest, tun, flush=True)
    # ---- test + recall vs opening
    rows = []
    hit = np.zeros(len(W_BINS) - 1); tot = np.zeros(len(W_BINS) - 1)
    errs_all = []
    errs_vis_all = []
    from scipy.ndimage import binary_dilation
    from skimage.morphology import disk
    for f in test + other:
        mat, T0, seed, cool = parse(f)
        det, _ = detect_cracks(get(f, key), pol, z_high=zbest, z_low=zbest / 2)
        gt = get(f, 'mask')
        m = pixel_metrics(det, gt)
        rec = dict(material=mat, T0=T0, seed=seed, cooling=cool, **m)
        if f in test:
            wmap = get(f, 'wmap') * 1e6
            det_d = binary_dilation(det, disk(3))
            for b in range(len(W_BINS) - 1):
                sel = gt & (wmap >= W_BINS[b]) & (wmap < W_BINS[b + 1])
                hit[b] += (sel & det_d).sum(); tot[b] += sel.sum()
        if mode == 'led':
            ev = np.load(f)['events']
            td = crack_times_signed(ev, det, pol, excess=8)
            e = timing_errors(td, get(f, 'init'), det)
            tname = os.path.basename(f).replace('_led.npz', '.pkl')
            e_vis = timing_errors(td, opening_time_map(load_trace(os.path.join(TR, tname)), 1e-6), det)
            if len(e_vis):
                rec.update(timing_vis1um_abs_median_us=float(np.median(np.abs(e_vis))))
                if f in test:
                    errs_vis_all.append(e_vis)
            if len(e):
                rec.update(timing_median_us=float(np.median(e)), timing_abs_median_us=float(np.median(np.abs(e))),
                           timing_frac_within_1ms=float(np.mean(np.abs(e) < 1000)), timing_n=int(len(e)))
                if f in test:
                    errs_all.append(e)
        (out['test'] if f in test else out['other']).setdefault(mode, []).append(rec)
        print(' ', mode, os.path.basename(f), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    out['recall_vs_opening'][mode] = dict(bins_um=W_BINS[:-1], recall=(hit / np.maximum(tot, 1)).tolist(), n=tot.tolist())
    if errs_all:
        e = np.concatenate(errs_all)
        out['timing'][mode] = dict(errors_us=e.tolist(), median=float(np.median(e)),
                                   abs_median=float(np.median(np.abs(e))),
                                   p10=float(np.percentile(e, 10)), p90=float(np.percentile(e, 90)),
                                   frac_within_100us=float(np.mean(np.abs(e) < 100)),
                                   frac_within_1ms=float(np.mean(np.abs(e) < 1000)),
                                   frac_within_10ms=float(np.mean(np.abs(e) < 10000)),
                                   frac_early_1ms=float(np.mean(e < -1000)))
        if errs_vis_all:
            ev_ = np.concatenate(errs_vis_all)
            out['timing'][mode + '_vs_opening1um'] = dict(errors_us=ev_.tolist(), median=float(np.median(ev_)),
                abs_median=float(np.median(np.abs(ev_))), frac_within_1ms=float(np.mean(np.abs(ev_) < 1000)),
                frac_within_10ms=float(np.mean(np.abs(ev_) < 10000)))
jdump(out, 'detection.json')
