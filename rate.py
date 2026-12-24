"""Rate attack: features and classifiers that see only event counts per 10 ms window."""
from common import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler
L, STEP = 200, 50                               # 2 s windows, one every 0.5 s
def counts(split):
    z = np.load(os.path.join(RES, 'counts_%s.npz' % split)); e = np.cumsum(z['n']); o = []
    for c in np.split(z['c'].astype('i8'), e[:-1]): c = c[:len(c) // 10 * 10].reshape(-1, 10).sum(1); o.append(c)
    return o, z['y'], z['person']
def cut(C, y):
    X, Y, R = [], [], []
    for i, c in enumerate(C):
        for a in range(0, max(len(c) - L, 0) + 1, STEP):
            w = c[a:a + L]; w = np.pad(w, (0, L - len(w)), 'edge'); X.append(w); Y.append(y[i]); R.append(i)
    return np.log1p(np.array(X, float)), np.array(Y), np.array(R)
def feats(s, level=True):
    m = s.mean(1, keepdims=True); z = s - m; F = np.abs(np.fft.rfft(z * np.hanning(L)))[:, 1:40]; F /= F.sum(1, keepdims=True) + 1e-9
    f = np.fft.rfft(z, 2 * L); ac = np.fft.irfft(np.abs(f)**2)[:, :100:3]; ac /= ac[:, :1] + 1e-9; e = [F, ac, z.std(1, keepdims=True), np.abs(np.diff(z)).mean(1, keepdims=True)]
    return np.hstack(e + ([m, np.percentile(s, [5, 25, 50, 75, 95], axis=1).T] if level else []))
def rocket(s, level=True, n=1500, seed=0):
    """Random convolution kernels (Dempster et al.): share of positive values and maximum of each filtered signal."""
    rng = np.random.default_rng(seed); z = s - (0 if level else s.mean(1, keepdims=True)); z = (z - z.mean()) / (z.std() + 1e-9); f = np.fft.rfft(z, 2 * L); o = []
    for _ in range(n):
        k = rng.choice([7, 9, 11]); w = rng.normal(size=k); w -= w.mean(); d = int(2**rng.uniform(0, np.log2((L - 1) / (k - 1)))); q = np.zeros(2 * L); q[np.arange(k) * d] = w
        y = np.fft.irfft(f * np.fft.rfft(q), 2 * L)[:, (k - 1) * d:L] + rng.uniform(-1, 1); o += [(y > 0).mean(1), y.max(1)]
    return np.array(o).T
def score(P, y, r):
    """accuracy per window and per recording (mean of the window scores)"""
    u = np.unique(r); q = np.array([P[r == i].mean(0).argmax() for i in u]); t = np.array([y[r == i][0] for i in u]); return float((P.argmax(1) == y).mean()), float((q == t).mean()), t, q
def attack(Ctr, ytr, Cte, yte, level=True, which=('trees', 'kernels')):
    a, ya, ra = cut(Ctr, ytr); b, yb, rb = cut(Cte, yte); out = {}
    if 'trees' in which: out['trees'] = score(ExtraTreesClassifier(500, min_samples_leaf=2, class_weight='balanced', random_state=0, n_jobs=4).fit(feats(a, level), ya).predict_proba(feats(b, level)), yb, rb)
    if 'kernels' in which:
        S = StandardScaler().fit(A := rocket(a, level)); m = RidgeClassifierCV(np.logspace(0, 5, 11)).fit(S.transform(A), ya); d = m.decision_function(S.transform(rocket(b, level))); d = np.exp(2 * (d - d.max(1, keepdims=True))); out['kernels'] = score(d / d.sum(1, keepdims=True), yb, rb)
    return out
