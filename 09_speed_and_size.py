"""Speed on one processor core, file sizes, and a recording of a 1280 x 720 camera. Run on an idle computer."""
from common import *; import old_methods as O, formats, tempfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
C = res('cost')['percentiles']['99']; P = V.Params(W, H, C)
def best(f, n=3): r = []; [(lambda s: (f(), r.append(time.perf_counter() - s)))(time.perf_counter()) for _ in range(n)]; return min(r)
def gcm(E, P):
    """The plain alternative: 4-byte events, windows filled with zeros to C events, AES-256-GCM."""
    G = V.segment(E['t'], P.C, P, 0); g = AESGCM(K); w = (((E['t'] % 64) << 23) | V.pack(E, P)).astype('<u4').tobytes(); n = 4 * P.C; s = 0
    for u, (a, i, j, c) in enumerate(G.tolist()): d = w[4 * i:4 * j]; s += len(g.encrypt(V._gcm_nonce(u), d + bytes(n - len(d) + 12), None))
    return s
def through_file(E, P):
    """Write an encrypted stream as a normal EVT 2.0 file and read it with the independent library evlib."""
    import evlib
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'a.raw'); formats.evt2(E, P.W, P.H, f); r = evlib.load_events(f); r = r.collect() if hasattr(r, 'collect') else r; t = r['t'].dt.total_microseconds().to_numpy() if str(r['t'].dtype).startswith('Duration') else r['t'].to_numpy()
        X = np.empty(len(t), V.EV); X['t'], X['x'], X['y'], X['p'] = t, r['x'].to_numpy(), r['y'].to_numpy(), r['polarity'].to_numpy() > 0; return X
def study(E, P, old):
    E = V.canonical(E, P); n = len(E); Z = V.seal(K, E, P); Y, g, r = V.open_(K, Z); X = through_file(Z.E, P); same = np.array_equal(V.canonical(X, P), Z.E); dur = float(E['t'][-1] / 1e6); o = dict(events=n, seconds=dur, C=P.C, sealed=len(Z.E), exact=bool(np.array_equal(Y, E) and g.all()), file_same=bool(same), windows=int(Z.win.max()) + 1, packets=len(Z.rec))
    o['bytes'] = dict(plain=formats.evt2(E, P.W, P.H), EvSeal=formats.evt2(Z.E, P.W, P.H) + 48 * len(Z.rec), records=48 * len(Z.rec), GCM=gcm(E, P))
    T = dict(seal=best(lambda: V.seal(K, E, P)), open=best(lambda: V.open_(K, Z)), seal_no_dummies=best(lambda: V.seal(K, E, P, tags=False, plan=nodummy(E, P))), GCM=best(lambda: gcm(E, P)))
    if old: T['Du'] = best(lambda: O.Du(P.W, P.H).encrypt(E)); rng = np.random.default_rng(0); T['Zhang'] = best(lambda: [O.zhang(E[(E['t'] >= s) & (E['t'] < s + 1_000_000)], P.W, P.H, rng) for s in range(0, int(E['t'][-1]) + 1, 1_000_000) if ((E['t'] >= s) & (E['t'] < s + 1_000_000)).any()], 1)
    o['times'] = T; w = np.repeat(np.arange(len(G := V.segment(E['t'], P.C, P, int(E['t'][0]) // P.delta * P.delta))), G[:, 2] - G[:, 1]); d = int(E['t'][0]) // P.delta * P.delta + (w + 1) * P.delta - E['t']; o['delay'] = dict(mean=float(d.mean() / 1000), p99=float(np.percentile(d, 99) / 1000), max=float(d.max() / 1000)); return o
def nodummy(E, P): G = V.segment(E['t'], P.C, P, int(E['t'][0]) // P.delta * P.delta); G[:, 3] = G[:, 2] - G[:, 1]; return G
if __name__ == '__main__':
    F = D.gesture_files('Test'); R = dict(gestures=[study(D.gesture(f[0]), P, True) for f in F[::33]]); U = D.evt3(os.path.join(D.ROOT, 'drone_events.raw')); c = np.bincount(U['t'] // 10000); Q = V.Params(1280, 720, int(np.percentile(c, 99))); R['drone'] = study(U, Q, False); R['drone']['mean_rate'] = float(len(U) / (U['t'][-1] / 1e6)); R['drone']['peak'] = int(c.max())
    for r in R['gestures'][:2] + [R['drone']]: print(r)
    save('speed', R)
