"""Triadic-interaction mining matching infocore.Theta_score_null_model, with the randomization null
cached per edge (it does not depend on the regulator Z) and edges scored in parallel."""
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from joblib import Parallel, delayed


def _mi(x, y, n_neighbors=3):
    return mutual_info_regression(x.reshape(-1, 1), y, discrete_features=False, n_neighbors=n_neighbors)[0]


def _blocks(n, num):
    dt = n // num
    return [slice(i * dt, (i + 1) * dt) for i in range(num)]


def _sigma_t_tn(x_ord, y_ord, blocks, mi):
    miz = np.array([mi(x_ord[b], y_ord[b]) for b in blocks])
    return np.std(miz), miz.max() - miz.min(), np.abs(np.diff(miz)).max(), miz


def observed_scores(x, y, z, num, mi=_mi):
    """Sigma, T, Tn and the per-bin MI profile of the triple (X, Y binned by sorted Z)."""
    idx = z.argsort()
    return _sigma_t_tn(x[idx], y[idx], _blocks(len(z), num), mi)


def randomization_null(x, y, num, nrunmax, rng, mi=_mi):
    """Null Sigma/T/Tn under random equipartition of the (X, Y) cloud; independent of Z, so cached per edge."""
    blocks = _blocks(len(x), num)
    sig, t, tn = np.empty(nrunmax), np.empty(nrunmax), np.empty(nrunmax)
    for r in range(nrunmax):
        p = rng.permutation(len(x))
        sig[r], t[r], tn[r], _ = _sigma_t_tn(x[p], y[p], blocks, mi)
    return sig, t, tn


def gaussian_null(x, y, z, num, nrunmax, rng, mi=_mi):
    """Null Sigma/T/Tn from the 3x3 Gaussian model of (X, Y, Z)."""
    data = np.vstack([x, y, z])
    samples = rng.multivariate_normal(data.mean(1), np.cov(data), size=(nrunmax, len(x)))
    blocks = _blocks(len(x), num)
    sig, t, tn = np.empty(nrunmax), np.empty(nrunmax), np.empty(nrunmax)
    for r in range(nrunmax):
        s = samples[r]
        idx = s[:, 2].argsort()
        sig[r], t[r], tn[r], _ = _sigma_t_tn(s[idx, 0], s[idx, 1], blocks, mi)
    return sig, t, tn


def _theta_p(obs, null):
    p = np.count_nonzero(null > obs) / len(null)
    return abs(obs - null.mean()) / null.std(), (p if p > 0 else 1.0 / len(null))


def _mine_edge(ts, edge, regulators, num, nrunmax, null, seed, mi):
    i, j = edge
    x, y = ts[i], ts[j]
    rng = np.random.default_rng(seed)
    zs = regulators if regulators is not None else [k for k in range(ts.shape[0]) if k not in (i, j)]
    shared = randomization_null(x, y, num, nrunmax, rng, mi) if null == "randomization" else None
    rows = []
    for k in zs:
        o_sig, o_t, o_tn, miz = observed_scores(x, y, ts[k], num, mi)
        n_sig, n_t, n_tn = shared if shared is not None else gaussian_null(x, y, ts[k], num, nrunmax, rng, mi)
        th_s, p_s = _theta_p(o_sig, n_sig)
        th_t, p_t = _theta_p(o_t, n_t)
        th_tn, p_tn = _theta_p(o_tn, n_tn)
        rows.append(dict(X=i, Y=j, Z=k, MIC=float(miz.mean()), Sigma=float(o_sig),
                         Theta_S=float(th_s), P=float(p_s), Theta_T=float(th_t), P_T=float(p_t),
                         Theta_Tn=float(th_tn), P_Tn=float(p_tn)))
    return rows


def mine(timeseries, edges=None, regulators=None, num=5, nrunmax=1000,
         null="randomization", n_jobs=-1, seed=0, mi=_mi):
    """Score every (edge, regulator) triple, one dict per triple with MIC, Sigma, Theta_S/P and the T/Tn variants.

    edges default to all node pairs, regulators to all other nodes; null is "randomization" or "gaussian".
    """
    ts = np.asarray(timeseries, dtype=float)
    n = ts.shape[0]
    if edges is None:
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    seeds = np.random.SeedSequence(seed).spawn(len(edges))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_mine_edge)(ts, e, regulators, num, nrunmax, null, s, mi) for e, s in zip(edges, seeds))
    return [row for rows in out for row in rows]
