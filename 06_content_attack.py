"""Recognition of gestures from the positions of the encrypted events (2 s of data), and a known-plaintext test."""
from common import *; import old_methods as O
from sklearn.ensemble import ExtraTreesClassifier
P = V.Params(W, H, res('cost')['percentiles']['99'])
N = 10
def img(E): return np.log1p(np.histogram2d(E['y'], E['x'], bins=16, range=((0, H), (0, W)))[0]).ravel()
def feat(E, E0): m = E['p'] == 1; a, b = img(E[m]), img(E[~m]); return np.r_[a, b]
def one(a):
    f, y, i = a; E = D.gesture(f); s = int(E['t'][len(E) // 2]) - 1_000_000; E = E[(E['t'] >= s) & (E['t'] < s + 2_000_000)]; E['t'] -= max(s, 0) if s > 0 else 0; rng = np.random.default_rng(i); o = {'plain': feat(E, E), 'Du': feat(O.Du(W, H).encrypt(E), E)}      # one secret key for all recordings
    q = np.random.default_rng([9, i]).random(3); o['Du, new key each time'] = feat(O.Du(W, H, *q).encrypt(E), E)
    X, _ = O.zhang(E, W, H, rng); o['Zhang'] = feat(X, E); flip = (O.szudzik(X['x'].astype('i8'), X['y'].astype('i8')) & 1).astype('i1'); X['p'] ^= flip; o['Zhang, polarity undone'] = feat(X, E)
    
    for k in range(N):      # independent encryptions, once with all windows and once with the 200 windows that are sent during the 2 s
        Z = V.seal(K, E, P, tags=False); o['EvSeal, all windows %d' % k] = feat(Z.E, E); o['EvSeal %d' % k] = feat(Z.E[Z.win < 200], E)
    o['windows'] = np.array([Z.win.max() + 1.])
    return o
def known():
    """Du et al.: a table of all pairs that the attacker has seen; EvSeal: the same attack."""
    E = V.canonical(D.gesture(D.gesture_files('Test')[3][0]), P); per = 112157; E = E[:per]; X = O.Du(W, H).encrypt(E); a, b = V.pack(E, P), V.pack(X, P); r = []
    for k in (100, 1000, 5000, 20000, 50000): T = np.full(P.B, -1, 'i8'); T[b[:k]] = a[:k]; r.append(dict(known=k, share=float((T[b[k:]] == a[k:]).mean())))
    # EvSeal: pairs (encrypted, true) from the first windows used on the later windows
    Z = V.seal(K, E, P, tags=False); ke = V.subkeys(K, Z.N, P)[0]; w = Z.win; A, B = V.Perm(ke, P.T, P.B).run(w, Z.E['t'] - w * P.T, V.pack(Z.E, P), True); real = A // P.S < P.L - 1; c = V.pack(Z.E, P)[real]; B = B[real]
    s = [];
    for k in (100, 1000, 5000, 20000, 50000): T = np.full(P.B, -1, 'i8'); T[c[:k]] = B[:k]; s.append(dict(known=k, share=float((T[c[k:]] == B[k:]).mean())))
    top = np.bincount(a, minlength=P.B); return dict(Du=r, EvSeal=s, period=per)
if __name__ == '__main__':
    A, B = D.gesture_files('Train'), D.gesture_files('Test'); r = pmap(one, [(f[0], f[3], i) for i, f in enumerate(A + B)]); y = np.array([f[3] for f in A + B]); n = len(A); R = {}
    w = np.array([q.pop('windows')[0] for q in r]); long = w[n:] > 200; R['longer recordings'] = int(long.sum()); R['longer recordings named'] = []
    for k in r[0]:
        X = np.array([q[k] for q in r]); ok = ExtraTreesClassifier(500, random_state=0, n_jobs=4, class_weight='balanced').fit(X[:n], y[:n]).predict(X[n:]) == y[n:]; R[k] = float(ok.mean()); print(k, R[k], flush=True)
        if k == 'plain': original = ExtraTreesClassifier(500, random_state=0, n_jobs=4, class_weight='balanced').fit(X[:n], y[:n])
        if k in ('Du', 'Zhang'): R[k + ', attacker trained on original events'] = float((original.predict(X[n:]) == y[n:]).mean())
        if 'all windows' in k: R['longer recordings named'].append(int(ok[long].sum()))
    R['EvSeal'] = float(np.mean([R['EvSeal %d' % k] for k in range(N)])); R['EvSeal, all windows'] = float(np.mean([R['EvSeal, all windows %d' % k] for k in range(N)])); R['known'] = known(); print(R['known']); save('content', R)
