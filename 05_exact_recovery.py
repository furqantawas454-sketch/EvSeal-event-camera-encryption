"""Seal and open every test recording and the high-resolution recording; lossy channels; tampering."""
from common import *
C = res('cost')['percentiles']['99']; P = V.Params(W, H, C)
def one(f):
    E = V.canonical(D.gesture(f), P); Z = V.seal(K, E, P); Y, g, r = V.open_(K, Z); u, n = np.unique(V.pack(E, P) + E['t'] * P.B, return_counts=True)
    ok = np.array_equal(Y, E) and g.all() and r['missing'] == 0; val = Z.E['x'].min() >= 0 and Z.E['x'].max() < W and Z.E['y'].min() >= 0 and Z.E['y'].max() < H and (np.diff(Z.E['t']) >= 0).all(); cst = (np.bincount(Z.win) == C).all(); dist = (np.diff(V.pack(Z.E, P) + Z.E['t'] * P.B) != 0).all()
    return [len(E), len(Z.E), ok, val, cst, dist, int(n.max()), int((n - 1).sum())]
def lossy(a):
    f, kind, q = a; E = V.canonical(D.gesture(f), P); Z = V.seal(K, E, P); rng = np.random.default_rng([7, int(1000 * q)]); key = lambda A: A['t'] * P.B + V.pack(A, P)
    if kind == 'packet': X = V.drop_packets(Z, {k for k in Z.rec if rng.random() < q}); kept = len(X.rec) / len(Z.rec)
    if kind == 'event': X = V.take(Z, rng.random(len(Z.E)) >= q); kept = len(X.E) / len(Z.E)
    if kind == 'shuffle': X = V.take(Z, rng.permutation(len(Z.E))); kept = 1
    if kind == 'cut': n = Z.win.max() + 1; s = int(rng.integers(0, max(1, int(n * (1 - q))))); e = s + int(n * q); X = V.take(Z, (Z.win >= s) & (Z.win < e)); X.rec = {k: v for k, v in Z.rec.items() if s <= k[0] < e}; kept = q
    Y, g, r = V.open_(K, X); a_, b_ = key(Y), key(E); ua, na = np.unique(a_, return_counts=True); ub, nb = np.unique(b_, return_counts=True); i = np.searchsorted(ub, ua).clip(0, len(ub) - 1); wrong = int(((ub[i] != ua) | (na > nb[i])).sum())
    return dict(kind=kind, q=q, kept=kept, read=len(Y) / len(E), verified=float(g.mean()) if len(g) else 0, wrong=wrong)
def tamper(f):
    E = D.gesture(f); E = E[E['t'] < 2_000_000]; Z = V.seal(K, E, P); rng = np.random.default_rng(3); R = {}; ks = list(Z.rec)
    def test(n, change, hit=1):
        bad = 0; N_ = 40
        for _ in range(N_): X = V.Sealed(P, Z.N, Z.E.copy(), Z.win, Z.pk, dict(Z.rec)); change(X); Y, g, r = V.open_(K, X); bad += r['bad_packets'] == hit
        R[n] = bad / N_
    def ev(X, c, v): i = rng.integers(len(X.E)); X.E[c][i] = v(int(X.E[c][i]))
    test('position of one event', lambda X: ev(X, 'x', lambda v: v ^ 1)); test('polarity of one event', lambda X: ev(X, 'p', lambda v: v ^ 1)); test('time of one event by 1 us', lambda X: ev(X, 't', lambda v: v ^ 1))
    def rm(X): i = rng.integers(len(X.E)); m = np.arange(len(X.E)) != i; X.E, X.win, X.pk = X.E[m], X.win[m], X.pk[m]
    test('one event removed', rm)
    def rec(X): k = ks[rng.integers(len(ks))]; h, t = X.rec[k]; h = bytearray(h); h[int(rng.integers(32))] ^= 1; X.rec[k] = (bytes(h), t)
    test('one bit of a record', rec)
    def swap(X): a, b = ks[int(rng.integers(len(ks)))], ks[int(rng.integers(len(ks)))]; b = a if a[0] == b[0] else b; b = b if b != a else ((a[0] + 5) % 200, a[1]); X.rec[a], X.rec[b] = X.rec[b], X.rec[a]
    test('records of two windows exchanged', swap, 2); return R
if __name__ == '__main__':
    F = [f[0] for f in D.gesture_files('Test')]; A = np.array(pmap(one, F)); R = dict(clips=len(A), events=int(A[:, 0].sum()), sealed=int(A[:, 1].sum()), all_exact=bool(A[:, 2].all()), valid=bool(A[:, 3].all()), constant=bool(A[:, 4].all()), distinct=bool(A[:, 5].all()), max_copies=int(A[:, 6].max()), copies=int(A[:, 7].sum())); print(R)
    S = F[::22]; J = [(f, k, q) for f in S for k, q in [('packet', x) for x in (.01, .05, .1, .3, .5)] + [('event', x) for x in (.0001, .001, .01, .1, .5)] + [('shuffle', 1.), ('cut', .1), ('cut', .3)]]; L = pmap(lossy, J); R['loss'] = [dict(kind=k, q=q, **{c: float(np.mean([l[c] for l in L if l['kind'] == k and l['q'] == q])) for c in ('kept', 'read', 'verified')}, wrong=sum(l['wrong'] for l in L if l['kind'] == k and l['q'] == q)) for k, q in dict.fromkeys(j[1:] for j in J)]
    for l in R['loss']: print(l)
    R['loss_clips'] = len(S); R['tamper'] = tamper(F[3]); print(R['tamper']); save('recovery', R)
