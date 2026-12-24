"""Our Python versions of the two published methods, written from the text of the papers.
Choices that the papers leave open are marked with OPEN."""
import numpy as np
class Du:
    """Du et al., Sensors 2021: position scrambling and polarity flipping with sequences of the 2D-SIMM map."""
    def __init__(s, W, H, x0=.3141, y0=.2718, Hk=.5772, G=(11, 23, 37, 41, 53, 67), period=112157):      # period: Eq. (12) with score 8.4 and K = 36,694,061 (Raspberry Pi) for 128 x 128 pixels
        s.W, s.H, s.period = W, H, period; s.st = [((x0 + g * Hk) % 1, (y0 + g * Hk) % 1) for g in G]
    def _seq(s, i, n):
        x, y = s.st[i]; o = np.empty(n)
        for k in range(n + (200 if s.first else 0)):             # OPEN: 200 first values are skipped
            x = np.sin(np.pi * y) * np.sin(5 / (x or 1e-9)); y = np.sin(np.pi * x) * np.sin(5 / (y or 1e-9)); o[k % n] = x
        s.st[i] = (x, y); return o
    def tables(s):
        W, H = s.W, s.H; r = [s._seq(i, n) for i, n in enumerate((W, H, W, H, 2 * H, 2 * W))]; I = [np.floor(np.abs(v) * 1e10).astype('i8') for v in r[:4]]     # OPEN: how real numbers become shifts
        x, y, p = (a.ravel() for a in np.meshgrid(np.arange(W), np.arange(H), np.arange(2), indexing='ij')); x0, y0, p0 = x, y, p
        for a, b in ((0, 1), (2, 3)): y = (y + I[a][x]) % H; x = (x + I[b][y]) % W
        S5, S6 = np.argsort(np.argsort(r[4])), np.argsort(np.argsort(r[5]))       # place of each element in the sorted sequence, Eqs. (10) and (11)
        q = S5[p * H + y]; p, y = q // H, q % H; q = S6[p * W + x]; p, x = q // W, q % W
        return ((y0 * W + x0) * 2 + p0), ((y * W + x) * 2 + p)
    def encrypt(s, E):
        X = E.copy(); s.first = True; k = (E['y'].astype('i8') * s.W + E['x']) * 2 + E['p']; o = np.empty_like(k)
        for i in range(0, len(E), s.period):
            a, b = s.tables(); M = np.empty(2 * s.W * s.H, 'i8'); M[a] = b; o[i:i + s.period] = M[k[i:i + s.period]]; s.first = False
        X['p'] = o & 1; o >>= 1; X['x'], X['y'] = o % s.W, o // s.W; return X
def szudzik(a, b): return np.where(a >= b, a * a + a + b, b * b + a)
def zhang(E, W, H, rng, sigma=.05, Tt=1000):
    """Zhang et al., Neuromorph. Comput. Eng. 2024: noise events around the true ones, then a polarity mapping without a key."""
    ex, ey, et, ep = (E[c].astype('i8') for c in 'xytp'); has = np.zeros((H, W), bool); has[ey, ex] = True; src = np.full((H, W), -1, 'i8'); f = np.flatnonzero(has); src.flat[f] = f; true = has.copy(); dist = np.zeros((H, W), 'i8')
    while not has.all():
        got = False
        for dy, dx in rng.permutation([(0, 1), (0, -1), (1, 0), (-1, 0)]):
            a = np.zeros_like(has); s_ = np.full_like(src, -1); d_ = np.zeros_like(dist); Y, X = np.nonzero(has); Y2, X2 = Y + dy, X + dx; m = (Y2 >= 0) & (Y2 < H) & (X2 >= 0) & (X2 < W); Y, X, Y2, X2 = Y[m], X[m], Y2[m], X2[m]
            m = ~has[Y2, X2] & ~a[Y2, X2]; s_[Y2[m], X2[m]] = src[Y[m], X[m]]; d_[Y2[m], X2[m]] = dist[Y[m], X[m]] + 1; a[Y2[m], X2[m]] = True; new = a & ~has; src[new] = s_[new]; dist[new] = d_[new]; has |= new; got |= new.any()
        if not got: break
    pix = ey * W + ex; o = np.argsort(pix, kind='stable'); cnt = np.bincount(pix, minlength=W * H); st = np.cumsum(cnt) - cnt; q = np.flatnonzero(~true); c = cnt[src.flat[q]]; r = np.repeat(np.arange(len(q)), c); ofs = np.arange(len(r)) - np.repeat(np.cumsum(c) - c, c)
    e = o[st[src.flat[q[r]]] + ofs]; j = np.clip(rng.normal(0, sigma, len(r)) * dist.flat[q[r]] * Tt, -Tt, Tt)      # OPEN: time shift of the noise events
    X = np.empty(len(E) + len(r), E.dtype); n = len(E); X[:n] = E; X['t'][n:] = np.maximum(0, et[e] + j); X['x'][n:], X['y'][n:] = q[r] % W, q[r] // W; X['p'][n:] = rng.integers(0, 2, len(r))
    X['p'] ^= (szudzik(X['x'].astype('i8'), X['y'].astype('i8')) & 1).astype('i1'); real = np.r_[np.ones(n, bool), np.zeros(len(r), bool)]; s = np.argsort(X['t'], kind='stable'); return X[s], real[s]
