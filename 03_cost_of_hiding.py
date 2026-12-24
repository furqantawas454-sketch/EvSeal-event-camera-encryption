"""Data volume and delay of the constant and the stepped rate, and what the rate attack still learns."""
from rate import *
P0 = V.Params(128, 128, 1)
class Steps:
    """Size of the next windows: chosen once per epoch from a short public ladder, from the past only."""
    def __init__(s, top, levels, epoch): s.L = [int(round(top / 2**i)) for i in range(levels)][::-1]; s.e = epoch; s.h = []; s.c = s.L[-1]
    def __call__(s, u, back, new):
        s.h.append(new)
        if u and u % s.e == 0: need = 1.4 * np.mean(s.h[-s.e:]) + back / 10; s.c = next((l for l in s.L if l >= need), s.L[-1])
        return s.c
def plan(a):
    f, cfg, full = a; t = D.gesture(f)['t']; o = []; t0 = int(t[0]) // 10000
    for c in cfg:
        if not full and isinstance(c, int): o.append(None); continue                    # a constant rate has nothing to train on
        G = V.segment(t, c if isinstance(c, int) else Steps(*c), P0, t0 * 10000)
        if not full: o.append((0, 0, 0, 0, G[:, 3])); continue
        n = G[:, 2] - G[:, 1]; d = (t0 + np.repeat(np.arange(len(G)), n) + 1) * 10000 - t; o.append((int(G[:, 3].sum()), len(t), np.bincount(np.minimum(d // 1000, 9999), minlength=10000).astype('i8'), int(d.max()), G[:, 3]))
    return o
if __name__ == '__main__':
    A, ya, pa = counts('Train'); allc = np.concatenate(A); q = {k: int(np.percentile(allc, k)) for k in (90, 95, 97, 99, 99.9)}; print('train percentiles', q); top = q[99]
    cfg = [q[90], q[95], q[97], q[99], q[99.9]] + [(top, l, e) for l in (2, 3, 4) for e in (100, 400)]; name = ['constant p%g' % k for k in q] + ['steps %d, %.0f s' % (l, e / 100) for l in (2, 3, 4) for e in (100, 400)]
    FT, FE = D.gesture_files('Train'), D.gesture_files('Test'); r = pmap(plan, [(f[0], cfg, k < len(FE)) for k, f in enumerate(FE + FT)]); te, tr = r[:len(FE)], r[len(FE):]; yb = np.array([f[3] for f in FE]); R = {}
    for i, n in enumerate(name):
        h = sum(x[i][2] for x in te); cs = np.cumsum(h) / h.sum(); z = dict(C=cfg[i] if isinstance(cfg[i], int) else cfg[i][0], ratio=sum(x[i][0] for x in te) / sum(x[i][1] for x in te), mean=float((h * (np.arange(10000) + .5)).sum() / h.sum()), p99=int(np.searchsorted(cs, .99)) + 1, max=max(x[i][3] for x in te) / 1000)
        if not isinstance(cfg[i], int): a = attack([x[i][4] for x in tr], ya, [x[i][4] for x in te], yb, which=('kernels',)); z['attack'] = {k: dict(window=v[0], clip=v[1]) for k, v in a.items()}; z['bits_per_s'] = float(np.log2(cfg[i][1]) / (cfg[i][2] / 100))
        R[n] = z; print(n, z, flush=True)
    save('cost', dict(percentiles=q, rows=R))
