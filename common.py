import json, os, sys, time, numpy as np, multiprocessing as mp
import evseal as V, data as D
ROOT = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures'); os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
K = bytes(range(32)); W = H = 128            # test key; sensor of the gesture recordings
def save(n, o): json.dump(o, open(os.path.join(RES, n + '.json'), 'w'), indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v))
def res(n): return json.load(open(os.path.join(RES, n + '.json')))
def pmap(f, L, n=4):
    with mp.Pool(n) as p: return p.map(f, L, chunksize=1)
