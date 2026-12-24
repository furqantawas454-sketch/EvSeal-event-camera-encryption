"""Rate attack on the streams of Zhang et al. (Du et al. keep every time stamp, so their counts are those of the plain stream)."""
from rate import *; import old_methods as O
def one(a):
    f, i = a; E = D.gesture(f); rng = np.random.default_rng(i); t0 = E['t'] // 1_000_000; n = int(E['t'][-1]) // 10000 + 1; c = np.zeros(n, 'i8'); o = np.bincount(E['t'] // 10000, minlength=n); m = 0
    for s in np.unique(t0): X, _ = O.zhang(E[t0 == s], W, H, rng); m += len(X); c += np.bincount(np.minimum(X['t'] // 10000, n - 1), minlength=n)
    return c, float(np.corrcoef(c, o)[0, 1]), m / len(E)
if __name__ == '__main__':
    A, B = D.gesture_files('Train'), D.gesture_files('Test'); r = pmap(one, [(f[0], i) for i, f in enumerate(A + B)]); n = len(A); y = np.array([f[3] for f in A + B]); q = attack([x[0] for x in r[:n]], y[:n], [x[0] for x in r[n:]], y[n:])
    R = dict(attack={k: dict(window=v[0], clip=v[1]) for k, v in q.items()}, corr=float(np.mean([x[1] for x in r[n:]])), ratio=float(np.mean([x[2] for x in r[n:]]))); print(R); save('rate_old', R)
