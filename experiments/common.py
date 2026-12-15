import os, sys, json, pickle, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, 'data'); RES = os.path.join(ROOT, 'results')
TR = os.path.join(DATA, 'traces'); OBS = os.path.join(DATA, 'observations')
for d in (TR, OBS, os.path.join(RES, 'tables'), os.path.join(RES, 'figures'), os.path.join(RES, 'raw')):
    os.makedirs(d, exist_ok=True)
def jdump(obj, name):
    with open(os.path.join(RES, 'raw', name), 'w') as f:
        json.dump(obj, f, indent=1, default=float)
def jload(name):
    with open(os.path.join(RES, 'raw', name)) as f:
        return json.load(f)
def trace_name(mat, T0, cool, seed, t_end):
    return f"{mat}_T{int(T0)}_{cool}_s{seed}_t{int(t_end*1000)}ms.pkl"
