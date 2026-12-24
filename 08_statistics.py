"""Statistics of encrypted streams, key sensitivity, and mixing of the permutation over its rounds."""
from common import *; import old_methods as O
P = V.Params(W, H, res('cost')['percentiles']['99'])
def stats(X):
    c = np.bincount(X['y'].astype('i8') * W + X['x'], minlength=W * H); n = c.sum(); q = c[c > 0] / n; I = c.reshape(H, W).astype(float); cc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]); x, y = X['x'].astype(float), X['y'].astype(float)
    e = n / (W * H); return dict(entropy=float(-(q * np.log2(q)).sum() + np.log2(np.e) * (W * H - 1) / 2 / n), chi2=float(((c - e)**2 / e).sum() / (W * H - 1)), image=(cc(I[:, 1:], I[:, :-1]) + cc(I[1:], I[:-1])) / 2, x=cc(x[1:], x[:-1]), y=cc(y[1:], y[:-1]), polarity=float((X['p'] == 1).mean()))
def one(a):
    f, i = a; E = V.canonical(D.gesture(f), P); E = E[E['t'] < 3_000_000]; X, _ = O.zhang(E, W, H, np.random.default_rng(i)); Z = V.seal(K, E, P, tags=False).E; r = dict(plain=stats(E), Du=stats(O.Du(W, H).encrypt(E)), Zhang=stats(X), EvSeal=stats(Z)); T = P.T
    r['EvSeal']['time_ks'] = float(np.abs(np.sort(Z['t'] % T) / T - np.arange(len(Z)) / len(Z)).max() * np.sqrt(len(Z))); h = lambda t: np.bincount(t // 10000, minlength=310)[:300]
    r['Du']['rate'] = 1.0; r['plain']['rate'] = 1.0; r['Zhang']['rate'] = float(np.corrcoef(h(E['t']), h(X['t']))[0, 1]); return r
def keys():
    E = V.canonical(D.gesture(D.gesture_files('Test')[3][0]), P); E = E[E['t'] < 1_000_000]; N = bytes(16); Z = V.seal(K, E, P, N, tags=False); code = lambda A: A['t'] * P.B + V.pack(A, P); z = code(Z.E); w = Z.win; same, right = [], []; a0 = {int(k): 0 for k in np.unique(w)}
    t = V.Perm(V.subkeys(K, N, P)[0], P.T, P.B).run(w, Z.E['t'] - w * P.T, V.pack(Z.E, P), True)
    for i in range(256):
        k = bytearray(K); k[i // 8] ^= 1 << (i % 8); k = bytes(k); same.append(float(np.isin(code(V.seal(k, E, P, N, tags=False).E), z).mean())); b = V.Perm(V.subkeys(k, N, P)[0], P.T, P.B).run(w, Z.E['t'] - w * P.T, V.pack(Z.E, P), True); right.append(float(((b[0] == t[0]) & (b[1] == t[1])).mean()))
    n2 = float(np.isin(code(V.seal(K, E, P, bytes([1]) + bytes(15), tags=False).E), z).mean()); return dict(same_cipher=same, right_plain=right, other_nonce=n2, chance=P.C / (P.T * P.B))
def rounds():
    """Change the time by 1 us or the position by one pixel; test the uniformity of the output differences (64 x 64 cells)."""
    rng = np.random.default_rng(5); n = 400_000; a, b = rng.integers(0, P.T - 1, n), rng.integers(0, P.B - 2, n); R = []
    for r in range(1, 13):
        Q = V.Perm(K, P.T, P.B, r); A, B = Q.run(7, a, b); o = [r]
        for da, db in ((1, 0), (0, 2)): A2, B2 = Q.run(7, a + da, b + db); c = np.histogram2d((A2 - A) % P.T, (B2 - B) % P.B, bins=64, range=((0, P.T), (0, P.B)))[0]; e = n / 4096; o.append(float(((c - e)**2 / e).sum() / 4095))
        R.append(o)
    return R
if __name__ == '__main__':
    F = [f[0] for f in D.gesture_files('Test')][::11]; r = pmap(one, [(f, i) for i, f in enumerate(F)]); R = dict(clips=len(F), stats={m: {k: float(np.mean([q[m][k] for q in r])) for k in r[0][m]} for m in r[0]}); 
    for m, v in R['stats'].items(): print(m, {k: round(x, 4) for k, x in v.items()})
    R['keys'] = keys(); R['rounds'] = rounds(); print({k: (np.mean(v), np.max(v)) for k, v in R['keys'].items()}); print(R['rounds']); save('statistics', R)
