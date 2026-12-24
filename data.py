"""Loading of the recordings. All loaders return events sorted by time, in microseconds."""
import glob, os, numpy as np
from evseal import EV
ROOT = os.environ.get('EVSEAL_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
GESTURES = ['hand clapping', 'right hand wave', 'left hand wave', 'right arm clockwise', 'right arm counter-clockwise', 'left arm clockwise', 'left arm counter-clockwise', 'arm roll', 'air drums', 'air guitar', 'other']
def make(t, x, y, p):
    E = np.empty(len(t), EV); E['t'], E['x'], E['y'], E['p'] = t, x, y, p; return E[np.argsort(E['t'], kind='stable')]
def gesture_files(split):
    r = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'ibmGesture' + split, '*', '*.npy'))):
        d = os.path.basename(os.path.dirname(f)); r.append((f, int(d[4:6]), d[7:], int(os.path.basename(f)[:-4])))
    return r                                                    # file, person, light, gesture
def gesture(f): a = np.load(f); return make(np.rint(a[:, 3] * 1000), a[:, 0], a[:, 1], a[:, 2])
def evt3(f):
    """Reader for Prophesee EVT 3.0 files (camera with 1280 x 720 pixels)."""
    b = open(f, 'rb').read(); k = 0
    while b[k:k + 1] == b'%': k = b.index(b'\n', k) + 1
    w = np.frombuffer(b[k:k + (len(b) - k) // 2 * 2], '<u2'); ty, v = w >> 12, (w & 0xfff).astype('i8'); n = len(w); ix = np.arange(n)
    last = lambda m: np.maximum.accumulate(np.where(m, ix, -1))
    hi = last(ty == 8); H = np.where(hi >= 0, v[hi], 0); jump = np.zeros(n, 'i8'); q = np.flatnonzero(ty == 8); jump[q[1:]] = np.diff(v[q]) < -2048; H = H + 4096 * np.cumsum(jump)
    lo = last(ty == 6); Lw = np.where(lo > hi, v[lo], 0); t = H * 4096 + Lw; y = v[last(ty == 0)] & 2047
    out = []; m = (ty == 2) & (last(ty == 0) >= 0) & (hi >= 0); out.append((t[m], v[m] & 2047, y[m], v[m] >> 11))
    vec = (ty == 4) | (ty == 5); step = np.where(ty == 4, 12, np.where(ty == 5, 8, 0)); base = last(ty == 3); cs = np.cumsum(step) - step; bx = (v[base] & 2047) + cs - cs[base]; bp = v[base] >> 11
    for i in range(12): m = vec & (base >= 0) & (hi >= 0) & ((v >> i) & 1 == 1) & (i < step); out.append((t[m], bx[m] + i, y[m], bp[m]))
    t, x, y, p = (np.concatenate(c) for c in zip(*out)); ok = (x < 1280) & (y < 720); return make(t[ok] - t[ok].min(), x[ok], y[ok], p[ok])
