"""Generate physics traces (heat + fracture). Usage: run_physics.py <job-index> <n-jobs>"""
import sys, os, time
from common import *
from evquench.scenario import PhysicsConfig, simulate_physics, save_trace
jobs = []
for T0 in (600, 800, 1000):
    for seed in (0, 1, 2):
        jobs.append(('alumina', T0, 'water_quench', seed, 0.3))
jobs += [('zirconia', 800, 'water_quench', 0, 0.3), ('sic', 800, 'water_quench', 0, 0.3)]
# crack-pattern study (fracture statistics vs quench severity)
for T0 in (250, 300, 400, 500, 600, 800, 1000):
    for seed in (10, 11):
        jobs.append(('alumina', T0, 'water_quench', seed, 0.5))
jobs.append(('alumina', 800, 'water_boiling', 0, 1.0))
k, n = int(sys.argv[1]), int(sys.argv[2])
for j, (mat, T0, cool, seed, te) in enumerate(jobs):
    if j % n != k: continue
    fn = os.path.join(TR, trace_name(mat, T0, cool, seed, te))
    if os.path.exists(fn): continue
    t0 = time.time()
    tr = simulate_physics(PhysicsConfig(material=mat, T0_C=T0, cooling=cool, seed=seed, t_end=te,
                                        dt_max=0.01 if te <= 0.5 else 0.02))
    save_trace(tr, fn)
    print(f"[{k}] {os.path.basename(fn)} broken={tr.stats['n_broken']} wall={time.time()-t0:.0f}s", flush=True)
