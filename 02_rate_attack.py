"""What does the event rate alone reveal? Training on 23 persons, test on 6 other persons."""
from rate import *
if __name__ == '__main__':
    A, ya, pa = counts('Train'); B, yb, pb = counts('Test'); print(len(A), len(B), set(pa) & set(pb)); R = {}
    def go(n, f=lambda c: c, y=ya, level=True):
        r = attack([f(c) for c in A], y, [f(c) for c in B], yb, level); R[n] = {k: dict(window=v[0], clip=v[1]) for k, v in r.items()}; print(n, R[n], flush=True); return r
    r = go('visible'); R['confusion'] = {k: np.histogram2d(v[2], v[3], bins=(range(12), range(12)))[0].astype(int) for k, v in r.items()}
    go('no level', level=False); go('shuffled', y=np.random.default_rng(0).permutation(ya)); go('power of two', lambda c: 2**np.ceil(np.log2(np.maximum(c, 1))))
    R['n'] = dict(train=len(A), test=len(B), train_persons=len(set(pa)), test_persons=len(set(pb)), majority=float(np.bincount(yb).max() / len(yb))); save('rate_attack', R)
