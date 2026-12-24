"""Writer for Prophesee EVT 2.0 files: 32-bit words, one per event, and a time word whenever the upper time bits change."""
import numpy as np
def evt2(E, W, H, path=None):
    t = E['t'].astype('u8'); hi = t >> np.uint64(6); new = np.r_[True, np.diff(hi) != 0] if len(E) else np.zeros(0, bool); pos = np.arange(len(E)) + np.cumsum(new); o = np.empty(len(E) + int(new.sum()), '<u4')
    o[pos] = (E['p'].astype('u4') << 28) | ((t & np.uint64(63)).astype('u4') << 22) | (E['x'].astype('u4') << 11) | E['y'].astype('u4'); o[pos[new] - 1] = (8 << 28) | (hi[new] & np.uint64(0xfffffff)).astype('u4')
    head = ('%% evt 2.0\n%% format EVT2;height=%d;width=%d\n%% geometry %dx%d\n%% end\n' % (H, W, W, H)).encode(); path and open(path, 'wb').write(head + o.tobytes()); return o.nbytes
