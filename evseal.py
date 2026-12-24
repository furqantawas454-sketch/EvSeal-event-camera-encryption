"""EvSeal: encryption of event camera streams with a hidden event rate.

A stream is cut into segments. The events of a segment are mapped by a keyed permutation to
events of one encrypted window. Dummy events fill every window to the same size C, so each
window is a random-looking set of C valid events. Packets of a window carry their own tags."""
import os, struct
from dataclasses import dataclass, field
import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

EV = np.dtype([('t', '<i8'), ('x', '<i2'), ('y', '<i2'), ('p', 'i1')])

@dataclass(frozen=True)
class Params:
    W: int; H: int              # sensor size
    C: int                      # events per encrypted window
    delta: int = 10_000         # one window is sent every delta microseconds
    S: int = 12_500             # longest segment in microseconds (S > delta lets the sender catch up)
    L: int = 8                  # lanes: 0..L-2 for copies of equal events, L-1 for dummies
    pkt: int = 256              # events per packet
    rounds: int = 10
    @property
    def T(s): return s.L * s.S              # length of an encrypted window on the encrypted clock
    @property
    def B(s): return 2 * s.W * s.H
    def info(s): return struct.pack('<9I', s.W, s.H, s.C, s.delta, s.S, s.L, s.pkt, s.rounds, 1)

def subkeys(K, N, P):
    k = HKDF(hashes.SHA256(), 96, N, b'EvSeal' + P.info()).derive(K)
    return k[:32], k[32:64], k[64:]          # events, records, packets

class Perm:
    """Keyed permutation of [0,T) x [0,B) with the window number as tweak (alternating Feistel, AES-256)."""
    def __init__(s, key, T, B, rounds=10): s.k, s.T, s.B, s.r = key, T, B, rounds
    def _f(s, enc, u, r, v):
        b = np.empty((len(v), 2), '<u8'); b[:, 0] = u; b[:, 1] = (v.astype('<u8') << np.uint64(8)) | np.uint64(r)
        return np.frombuffer(enc.update(b.tobytes()), '<u8')[::2]
    def run(s, u, a, b, inverse=False, chunk=1 << 16):
        a, b = np.array(a, 'i8'), np.array(b, 'i8'); u = np.broadcast_to(np.asarray(u, 'u8'), a.shape)
        enc = Cipher(algorithms.AES(s.k), modes.ECB()).encryptor(); sg = -1 if inverse else 1
        for i in range(0, len(a), chunk):
            x, y, w = a[i:i + chunk], b[i:i + chunk], u[i:i + chunk]
            for r in (range(s.r - 1, -1, -1) if inverse else range(s.r)):
                if r % 2 == 0: x[:] = (x + sg * (s._f(enc, w, r, y) % np.uint64(s.T)).astype('i8')) % s.T
                else:          y[:] = (y + sg * (s._f(enc, w, r, x) % np.uint64(s.B)).astype('i8')) % s.B
        return a, b

def pack(E, P): return (E['y'].astype('i8') * P.W + E['x']) * 2 + E['p']
def unpack(t, b, P):
    E = np.empty(len(t), EV); E['t'] = t; q = b >> 1; E['x'] = q % P.W; E['y'] = q // P.W; E['p'] = b & 1; return E
def canonical(E, P): return E[np.lexsort((pack(E, P), E['t']))]

def segment(t, C, P, t0=0, pad=100):
    """Causal plan. C: number, or one size per window (function of the past). Returns start time, first and last index of every segment."""
    a, i, u, out = t0, 0, 0, []; n = len(t); size = C if callable(C) else (lambda u, back, seen: C); seen = 0
    first = np.searchsorted(t, t0 + P.delta * np.arange(1, (int(t[-1]) - t0) // P.delta + 2 if n else 1), 'left').tolist()      # events seen before each sending time
    while i < n or u % pad:
        e = t0 + (u + 1) * P.delta; now = first[u] if u < len(first) else n; c = size(u, now - i, now - seen); seen = now
        j = min(i + c, now); j = j if j == i or t[j - 1] < a + P.S else int(np.searchsorted(t, a + P.S, 'left')); out.append((a, i, j, c)); i = j
        a = max(a, min(e, int(t[i])) if i < n else e); u += 1
    return np.array(out, 'i8').reshape(-1, 4)

@dataclass
class Sealed:
    P: Params; N: bytes; E: np.ndarray; win: np.ndarray; pk: np.ndarray; rec: dict; sizes: np.ndarray = field(default=None)

def _gcm_nonce(u, j=0): return struct.pack('<QI', int(u), int(j))
def _body(E): return E.tobytes()

def seal(K, E, P, N=None, C=None, tags=True, plan=None):
    """E: events sorted by time. Returns the encrypted events, their window and packet numbers and the packet records."""
    N = N or os.urandom(16); ke, kr, kp = subkeys(K, N, P); E = canonical(E, P); t0 = int(E['t'][0]) // P.delta * P.delta if len(E) else 0
    G = segment(E['t'], C or P.C, P, t0) if plan is None else plan; a, i, j, c = G.T; m = j - i; U = len(G)
    u = np.repeat(np.arange(U), m); tau = E['t'] - np.repeat(a, m); b = pack(E, P)
    new = np.r_[True, (np.diff(u) != 0) | (np.diff(tau) != 0) | (np.diff(b) != 0)] if len(E) else np.zeros(0, bool)      # copies of one event get lanes 0, 1, 2, ...
    first = np.maximum.accumulate(np.where(new, np.arange(len(E)), 0)); lane = np.arange(len(E)) - first
    if len(E) and lane.max() > P.L - 2: raise ValueError('more equal events than lanes: raise L')
    d = c - m; ud = np.repeat(np.arange(U), d); jd = np.arange(len(ud)) - np.repeat(np.cumsum(d) - d, d)
    ua = np.r_[u, ud]; A = np.r_[lane * P.S + tau, (P.L - 1) * P.S + jd // P.B]; Bv = np.r_[b, jd % P.B]
    A, Bv = Perm(ke, P.T, P.B, P.rounds).run(ua, A, Bv); o = np.lexsort((Bv, A, ua)); ua = ua[o]
    X = unpack(ua * P.T + A[o], Bv[o], P); off = np.cumsum(c) - c; pk = (np.arange(len(X)) - off[ua]) // P.pkt; rec = {}
    if tags:
        gr, gp = AESGCM(kr), AESGCM(kp)
        for w in range(U):
            h = gr.encrypt(_gcm_nonce(w), struct.pack('<qII', int(a[w]), int(m[w]), int(c[w])), None)
            for q in range(-(-int(c[w]) // P.pkt)):
                s = off[w] + q * P.pkt; rec[w, q] = (h, gp.encrypt(_gcm_nonce(w, q), b'', _body(X[s:min(s + P.pkt, off[w] + c[w])]) + h))
    return Sealed(P, N, X, ua, pk, rec, c)

def take(Z, m):
    """The part of a sealed stream whose events are selected by the mask m, with all packet records."""
    return Sealed(Z.P, Z.N, Z.E[m], Z.win[m], Z.pk[m], Z.rec, Z.sizes)

def drop_packets(Z, lost):
    """Remove whole packets, given as a set of (window, packet)."""
    n = int(Z.pk.max()) + 1; ids = Z.win.astype('i8') * n + Z.pk; m = ~np.isin(ids, [w * n + q for w, q in lost])
    Y = take(Z, m); Y.rec = {k: v for k, v in Z.rec.items() if k not in lost}; return Y

def open_(K, Z, strict=False):
    """Decrypt what was received. Returns the events in time order, a flag per event (True: its packet was
    verified) and a report. strict=True returns verified events only."""
    P = Z.P; ke, kr, kp = subkeys(K, Z.N, P); gr, gp = AESGCM(kr), AESGCM(kp); n = max([q for _, q in Z.rec], default=0) + 1
    b = pack(Z.E, P); ids = Z.win.astype('i8') * n + Z.pk; o = np.lexsort((b, Z.E['t'], ids)); X, b, w, ids = Z.E[o], b[o], Z.win[o], ids[o]
    ui, s0 = np.unique(ids, return_index=True); s1 = np.r_[s0[1:], len(ids)]; span = {int(i): (int(s), int(e)) for i, s, e in zip(ui, s0, s1)}
    head, good = {}, np.zeros(len(X), bool); rep = dict(packets=len(Z.rec), bad_records=0, bad_packets=0)
    for (k, q), (h, tag) in Z.rec.items():
        try: v = gr.decrypt(_gcm_nonce(k), h, None)
        except InvalidTag: rep['bad_records'] += 1; rep['bad_packets'] += 1; continue
        head.setdefault(k, struct.unpack('<qII', v)); s, e = span.get(k * n + q, (0, 0))
        try: gp.decrypt(_gcm_nonce(k, q), tag, _body(X[s:e]) + h); good[s:e] = True
        except InvalidTag: rep['bad_packets'] += 1
    keys = np.array(sorted(head), 'i8'); a0 = np.array([head[k][0] for k in keys.tolist()], 'i8')
    have = np.isin(w, keys) & (X['t'] // P.T == w) & (good if strict else True); w = w[have]
    A, Bv = Perm(ke, P.T, P.B, P.rounds).run(w, X['t'][have] - w * P.T, b[have], True); real = A // P.S < P.L - 1
    a = a0[np.searchsorted(keys, w[real])] if real.any() else w[real]; Y = unpack(a + A[real] % P.S, Bv[real], P); g = good[have][real]; o = np.lexsort((pack(Y, P), Y['t']))
    rep.update(windows=len(head), expected=sum(h[1] for h in head.values()), events=len(Y)); rep['missing'] = rep['expected'] - len(Y); return Y[o], g[o], rep
