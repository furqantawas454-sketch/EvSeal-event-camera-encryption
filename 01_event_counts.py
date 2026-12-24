"""Number of events per millisecond of every gesture recording (all that the rate attack needs)."""
from common import *
def one(a): t = D.gesture(a[0])['t']; return np.bincount(t // 1000).astype('u2')
if __name__ == '__main__':
    for s in ('Train', 'Test'):
        F = D.gesture_files(s); C = pmap(one, F); np.savez_compressed(os.path.join(RES, 'counts_%s.npz' % s), c=np.concatenate(C), n=[len(c) for c in C], person=[f[1] for f in F], light=[f[2] for f in F], y=[f[3] for f in F]); print(s, len(F), sum(c.sum(dtype='i8') for c in C), len({f[1] for f in F}))
