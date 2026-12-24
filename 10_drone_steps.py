"""Constant and stepped rate for the high-resolution recording."""
from importlib import import_module; from common import *
Steps = import_module('03_cost_of_hiding').Steps
if __name__ == '__main__':
    U = D.evt3(os.path.join(D.ROOT, 'drone_events.raw')); t = U['t']; c = np.bincount(t // 10000); top = int(np.percentile(c, 99)); P = V.Params(1280, 720, top); R = {}
    for n, k in (('constant', top), ('steps 2', Steps(top, 2, 100)), ('steps 4', Steps(top, 4, 100))):
        G = V.segment(t, k, P); w = np.repeat(np.arange(len(G)), G[:, 2] - G[:, 1]); d = ((w + 1) * 10000 - t) / 1000; R[n] = dict(ratio=float(G[:, 3].sum() / len(t)), p99=float(np.percentile(d, 99)), max=float(d.max())); print(n, R[n])
    R['C'] = top; R['mean'] = float(c.mean()); save('drone_steps', R)
