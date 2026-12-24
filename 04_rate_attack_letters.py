"""The same attack on the sign language letters of ASL-DVS: 1 s windows, one of the five persons left out in turn."""
import rate; rate.L = 100
from rate import *
if __name__ == '__main__':
    z = np.load(os.path.join(RES, 'counts_ASL.npz')); X = np.log1p(z['c'].reshape(len(z['c']), 100, 10).sum(2).astype(float)); y0, g, rec = z['y'], z['person'], z['rec']; lab, y = np.unique(y0, return_inverse=True); R = {}
    print(len(y), len(lab), np.unique(g, return_counts=True))
    A, B = rocket(X, n=300), rocket(X, False, n=300)
    for n, F, t in (('visible', A, y), ('no level', B, y), ('shuffled', A, None)):
        W, C = [], []
        for u in np.unique(g):
            te = g == u; ty = y[~te]
            if t is None: m = np.random.default_rng(0).permutation(len(lab)); q = np.unique(rec[~te], return_inverse=True)[1]; rl = np.array([ty[q == i][0] for i in range(q.max() + 1)]); ty = np.random.default_rng(1).permutation(rl)[q]
            S = StandardScaler().fit(F[~te]); d = RidgeClassifierCV(np.logspace(1, 5, 5)).fit(S.transform(F[~te]), ty).decision_function(S.transform(F[te])); d = np.exp(2 * (d - d.max(1, keepdims=True))); s = score(d / d.sum(1, keepdims=True), y[te], np.unique(rec[te], return_inverse=True)[1]); W.append(s[0]); C += list(s[2] == s[3])
        R[n] = dict(window=float(np.mean(W)), per_person=W, clip=float(np.mean(C)), clips=len(C)); print(n, R[n], flush=True)
    R['classes'] = len(lab); R['windows'] = len(y); save('rate_attack_letters', R)
