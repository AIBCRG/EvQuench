"""Observe physics traces with the event camera (passive thermal and 850 nm LED modes).
Usage: run_observe.py <job> <njobs>"""
import sys, os, time, glob, pickle
from common import *
import numpy as np
from evquench.scenario import load_trace, observe, ObsConfig, gt_maps, calibration_reference
from evquench.analysis import integrated_log_map, event_thermometry, gt_temperature_maps
from evquench.radiometry import Radiometer
from evquench.render import Renderer

CAL = os.path.join(DATA, 'calibration_seed1000.npz')
if not os.path.exists(CAL):
    if sys.argv[1] == '0':
        t0 = time.time()
        Con, Coff, sens = calibration_reference(ObsConfig())
        np.savez_compressed(CAL, C_on_est=Con.astype(np.float32), C_off_est=Coff.astype(np.float32),
                            C_on_true=sens.C_on.reshape(720, 1280).astype(np.float32),
                            C_off_true=sens.C_off.reshape(720, 1280).astype(np.float32))
        print('calibration done', time.time() - t0, flush=True)
    else:
        while not os.path.exists(CAL):
            time.sleep(10)
        time.sleep(5)
cal = np.load(CAL)
traces = sorted(glob.glob(os.path.join(TR, '*_t300ms.pkl'))) + sorted(glob.glob(os.path.join(TR, '*boiling*')))
k, n = int(sys.argv[1]), int(sys.argv[2])
jobs = [(t, led) for t in traces for led in (False, True)]
for j, (tp, led) in enumerate(jobs):
    if j % n != k:
        continue
    name = os.path.basename(tp)[:-4] + ('_led' if led else '_passive')
    outp = os.path.join(OBS, name + '.npz')
    if os.path.exists(outp):
        continue
    t0 = time.time()
    tr = load_trace(tp)
    oc = ObsConfig(led=led, keep_roi=('T800' in name and '_s1_' in name))
    ob = observe(tr, oc)
    ev = ob.events
    mask, init, wmap = gt_maps(tr, with_opening=True)
    save = dict(mask=mask, init=init.astype(np.float32), wmap=wmap.astype(np.float32),
                L_nom=integrated_log_map(ev).astype(np.float32),
                stats=np.array([ob.stats['n_signal'], ob.stats['n_noise'], ob.stats['n_dropped'], len(ev)]),
                label_counts=np.bincount(ev['label'], minlength=3),
                psf=ob.psf_sigma_px, r_led0=ob.r_led0, wall=time.time() - t0)
    if not led:
        save['L_cal_est'] = integrated_log_map(ev, C_on=cal['C_on_est'], C_off=cal['C_off_est']).astype(np.float32)
        save['L_cal_true'] = integrated_log_map(ev, C_on=cal['C_on_true'], C_off=cal['C_off_true']).astype(np.float32)
        # event thermometry
        R = Radiometer()
        rend = Renderer(tr.geom, R, tr.mat)
        t_eval_s = np.array([0.01, 0.03, 0.1, 0.2, 0.29]) * (tr.times[-1] / 0.3)
        T0 = tr.cfg.T0_C + 273.15
        save['t_eval'] = t_eval_s
        save['T_gt'] = gt_temperature_maps(tr, rend, t_eval_s).astype(np.float32)
        save['T_nom'] = event_thermometry(ev, t_eval_s * 1e6, T0, R, tr.mat).astype(np.float32)
        save['T_cal'] = event_thermometry(ev, t_eval_s * 1e6, T0, R, tr.mat, C_on=cal['C_on_est'],
                                          C_off=cal['C_off_est']).astype(np.float32)
    if led or '_s0_' in name or 'boiling' in name or 'zirconia' in name or 'sic' in name or ('T800' in name and '_s1_' in name):
        save['events'] = ev
    if ob.roi_logr is not None:
        save['roi_logr'] = ob.roi_logr; save['roi_logr_nocrack'] = ob.roi_logr_nocrack
        save['key_times'] = ob.key_times; save['roi'] = np.array(oc.roi)
    np.savez_compressed(outp, **save)
    print(f"[{k}] {name} events={len(ev)} labels={np.bincount(ev['label'], minlength=3)} wall={time.time()-t0:.0f}s", flush=True)
