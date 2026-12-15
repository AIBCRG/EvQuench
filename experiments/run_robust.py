"""E7: sensitivity of crack detection / timing to uncertain optical and sensor
parameters, replaying the same physics trace (alumina, 800 C, seed 1).
Passive mode is evaluated with perfect threshold calibration (upper bound),
LED mode with nominal thresholds. Detection thresholds are the ones tuned in
eval_detection.py (frozen). Usage: run_robust.py <job> <njobs>"""
import sys, os, time, copy
from common import *
import numpy as np
from dataclasses import replace
from evquench.scenario import load_trace, observe, ObsConfig
from evquench.sensor import SensorConfig, EventSensor
from evquench.radiometry import OpticsConfig
from evquench.materials import scaled
from evquench.analysis import integrated_log_map, detect_cracks, pixel_metrics, crack_times_signed as crack_times_from_events, timing_errors

tr = load_trace(os.path.join(TR, 'alumina_T800_water_quench_s1_t300ms.pkl'))
try:
    z = jload('detection.json')['tuning']
    Z = dict(led=z['led']['z_high'], passive=z['passive_cal_true']['z_high'])
except Exception:
    Z = dict(led=4.0, passive=4.0)

base_s = SensorConfig()
jobs = [('led', 'baseline', {}, {}, None), ('passive', 'baseline', {}, {}, None)]
for mode in ('led', 'passive'):
    for C in (0.1, 0.15, 0.3):
        jobs.append((mode, f'C={C}', dict(C=C), {}, None))
    for sc_ in (0.0, 0.06):
        jobs.append((mode, f'sigma_C={sc_}', dict(sigma_C=sc_), {}, None))
    for ns in (0.01, 0.2):
        jobs.append((mode, f'noise x{ns/0.05:g}', dict(noise_scale=ns), {}, None))
    for q in (0.3, 3.0):
        jobs.append((mode, f'Q_tau x{q}', dict(Q_tau=base_s.Q_tau * q), {}, None))
    jobs.append((mode, 'defocus 1.0 px', {}, dict(optics=OpticsConfig(defocus_sigma_px=1.0)), None))
for ec in (0.6, 1.0):
    jobs.append(('passive', f'eps_cav={ec}', {}, dict(eps_cav=ec), None))
for E in (3.0, 30.0):
    jobs.append(('led', f'LED {E:g} W/m2', {}, dict(led_irradiance=E), None))
k, n = int(sys.argv[1]), int(sys.argv[2])
results = []
for j, (mode, name, sk, ok, mat) in enumerate(jobs):
    if j % n != k:
        continue
    t0 = time.time()
    s = replace(base_s, **sk)
    oc = ObsConfig(led=(mode == 'led'), sensor=s, keep_roi=False, **ok)
    if mat is not None:
        oc.mat_override = scaled(tr.mat, **{mat[0]: mat[1]})
    ob = observe(tr, oc)
    ev = ob.events
    if mode == 'led':
        L = integrated_log_map(ev)
        det, _ = detect_cracks(L, -1, z_high=Z['led'], z_low=Z['led'] / 2)
    else:
        ref = EventSensor(s, rng=np.random.default_rng(oc.seed))       # same fixed pattern
        L = integrated_log_map(ev, C_on=ref.C_on.reshape(720, 1280), C_off=ref.C_off.reshape(720, 1280))
        det, _ = detect_cracks(L, +1, z_high=Z['passive'], z_low=Z['passive'] / 2)
    m = pixel_metrics(det, ob.crack_mask)
    rec = dict(mode=mode, variant=name, n_events=int(len(ev)), wall=time.time() - t0, **m)
    pol = -1 if mode == 'led' else 1
    best = max(((zz, pixel_metrics(detect_cracks(L, pol, z_high=zz, z_low=zz / 2)[0], ob.crack_mask))
                for zz in (3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0)), key=lambda t: t[1]['f1'])
    rec.update(best_z=best[0], best_f1=best[1]['f1'], best_precision=best[1]['precision'], best_recall=best[1]['recall'])
    np.savez_compressed(os.path.join(OBS, f"robust_{mode}_{name.replace(' ', '_').replace('/', '')}.npz"),
                        L=L.astype(np.float32), mask=ob.crack_mask)
    if mode == 'led':
        e = timing_errors(crack_times_from_events(ev, det, -1), ob.crack_init_map, det)
        if len(e):
            rec.update(timing_abs_median_us=float(np.median(np.abs(e))), timing_frac_1ms=float(np.mean(np.abs(e) < 1000)))
    results.append(rec)
    print(rec, flush=True)
jdump(results, f'robust_{k}.json')
