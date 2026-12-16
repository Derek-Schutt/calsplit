"""Splitting measurements with calibrated noise: per-record likelihood surfaces, station
averages, and tests.

With the calibrated noise model the weighted transverse energy Q(phi, dt) of a record is, up to a
constant, minus its log-likelihood: ln L = -Q.  This replaces the Silver & Chan (1991) F-test
contour, whose degrees of freedom are approximate, by a likelihood whose scale is set by the noise.
"""
import numpy as np
from scipy.stats import chi2, f as fdist, t as tdist
from scipy.optimize import minimize
from .record import D2R, split_operator
from .noise import NoiseModel, energy, loglike
from .sensor import Sensor, rotate


class Surface:
    """Log-likelihood on a (phi, dt) grid.  phi in deg (0-180), dt in s."""

    def __init__(self, phi, dt, loglike):
        self.phi, self.dt, self.loglike = phi, dt, loglike

    @property
    def best(self):
        i, j = np.unravel_index(np.argmax(self.loglike), self.loglike.shape)
        return float(self.phi[i]), float(self.dt[j])

    def region(self, level=0.95):
        """Likelihood-ratio confidence region: 2 (lnL_max - lnL) <= chi2_2(level)."""
        return 2 * (self.loglike.max() - self.loglike) <= chi2.ppf(level, 2)

    def posterior(self):
        p = np.exp(self.loglike - self.loglike.max())
        return p / p.sum()

    def intervals(self, level=0.95):
        """Marginal intervals from the region (fast axis may wrap through 0/180)."""
        m = self.region(level)
        dts = self.dt[m.any(axis=0)]
        ph = np.sort(self.phi[m.any(axis=1)])
        gaps = np.diff(np.r_[ph, ph[0] + 180.0])
        k = np.argmax(gaps)
        lo, hi = ph[(k + 1) % len(ph)], ph[k]
        return dict(phi=(float(lo), float(hi)), dt=(float(dts.min()), float(dts.max())))

    def __add__(self, other):
        return Surface(self.phi, self.dt, self.loglike + other.loglike)


def grid(nphi=180, ndt=126, dtmax=2.5):
    return (np.arange(nphi) + 0.5) * 180.0 / nphi, np.linspace(0.0, dtmax, ndt)


def surface(rec, model=None, phi=None, dt=None):
    """Per-record log-likelihood surface for one layer."""
    model = model or NoiseModel()
    if phi is None:
        phi, dt = grid()
    P, T = np.meshgrid(phi, dt, indexing='ij')
    L = loglike(rec, model, [(P.reshape(-1, 1) * D2R, T.reshape(-1, 1))])
    return Surface(phi, dt, L.reshape(P.shape))


def station_surface(recs, model=None, sensor=None, phi=None, dt=None):
    """Summed log-likelihood of all records of one station, maximised over the sensor direction (one angle
    shared by every record).  sensor: a Sensor; None = not checked, Sensor().  Returns (Surface, best angle)."""
    sensor = sensor or Sensor()
    if phi is None:
        phi, dt = grid()
    best, at = None, None
    for th in sensor.grid(1.0):
        L = sum(surface(rotate(r, th), model, phi, dt).loglike for r in recs) - float(sensor.penalty(th))
        if best is None or L.max() > at[0]:
            at = (L.max(), th)
        best = L if best is None else np.maximum(best, L)
    return Surface(phi, dt, best), float(at[1])


def null_check(rec, model=None):
    """Is there splitting at all?  Likelihood ratio of the best layer against dt = 0
    (chi-square with 2 d.o.f. when the noise is calibrated).  Returns (stat, p)."""
    s = surface(rec, model)
    stat = 2 * (s.loglike.max() - s.loglike[:, 0].max())
    return float(stat), float(chi2.sf(stat, 2))


def station_average(recs, model=None, robust=True, nu=4.0, phi=None, dt=None):
    """Station average of one-layer splitting: sum of the record log-likelihoods.

    With a model whose level spread nu is set (noise.dispersion), each record already enters with a
    heavy-tailed likelihood and `robust`/`nu` are ignored.  Otherwise:
    robust=False : product of Gaussian record likelihoods (ln L = -sum Q_i).
    robust=True  : each record enters as -(nu + M_i) * log(1 + Q_i / nu) (fixed nu), so that one
                   discordant record cannot dominate.
    Returns a Surface."""
    model = model or NoiseModel()
    if phi is None:
        phi, dt = grid()
    P, T = np.meshgrid(phi, dt, indexing='ij')
    th = [(P.reshape(-1, 1) * D2R, T.reshape(-1, 1))]
    total = np.zeros(P.shape)
    for r in recs:
        if np.isfinite(model.nu_rec(r)):
            total += loglike(r, model, th).reshape(P.shape)
            continue
        Q = energy(r, model, th).reshape(P.shape)
        if robust:
            total -= (nu + model.dof(r)) * np.log1p(Q / nu)
        else:
            total -= Q
    return Surface(phi, dt, total)


def station_region(recs, model=None, width=20.0, nboot=400, level=0.95, seed=0, phi=None, dt=None, sensor=None):
    """Station average with an uncertainty that allows for scatter between directions.

    Records are grouped in backazimuth bins of `width` degrees (width=None: one group per earthquake).  Whole groups
    are drawn with replacement, the summed log-likelihood is maximised for each draw, and the covariance of the
    resulting splitting vectors (dt cos 2phi, dt sin 2phi) is used with Hotelling's T^2 threshold for the number of groups.
    Earthquakes from one direction share part of their signal-generated noise, so grouping by earthquake gives regions
    that are too small.
    sensor: a Sensor.  The sensor direction (one angle for the station) is fitted as well, and in every draw the centre of
    its prior is drawn from the prior, so that its uncertainty is part of cov.  None = not checked, Sensor() (usual error about
    3 deg, sometimes more than 10); Sensor(theta, sd) = measured; Sensor(0, 0) = exact.
    Returns dict(best, vector, cov, threshold, n_groups, sensor); needs at least 4 groups."""
    model = model or NoiseModel()
    sensor = Sensor() if sensor is None else sensor
    free = not sensor.exact
    if phi is None:
        phi, dt = grid(90, 51) if free else grid(360, 201)
    P, T = np.meshgrid(phi, dt, indexing='ij')
    X, Y = (T * np.cos(2 * D2R * P)).ravel(), (T * np.sin(2 * D2R * P)).ravel()
    g = [str(r.event_id) if width is None else int(r.baz % 360 // width) for r in recs]
    g = np.unique(g, return_inverse=True)[1]
    n = int(g.max()) + 1
    if n < 4:
        raise ValueError(f'only {n} groups; at least 4 are needed')
    if free:
        return _region_sensor(recs, g, n, model, sensor, phi, dt, X, Y, P.ravel(), T.ravel(), nboot, level, seed)
    if sensor.theta:
        recs = [rotate(r, sensor.theta) for r in recs]
    S = np.zeros((n, X.size), np.float32)
    for r, i in zip(recs, g):
        S[i] += surface(r, model, phi, dt).loglike.ravel()
    k = int(np.argmax(S.sum(axis=0)))
    W = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=nboot).astype(np.float32)
    b = np.argmax(W @ S, axis=1)
    cov = np.cov(np.stack([X[b], Y[b]])) + 1e-6 * np.eye(2)
    return dict(best=(float(P.ravel()[k]), float(T.ravel()[k])), vector=np.array([X[k], Y[k]]), cov=cov, n_groups=n,
                threshold=float(2 * (n - 1) / (n - 2) * fdist.ppf(level, 2, n - 2)))


def _region_sensor(recs, g, n, model, sensor, phi, dt, X, Y, P, T, nboot, level, seed):
    rng = np.random.default_rng(seed)
    th = sensor.grid(2.0 if sensor.sd is None else max(0.5 * sensor.sd, 0.25))
    S = np.zeros((th.size, n, X.size), np.float32)
    for k, t in enumerate(th):
        for r, i in zip(recs, g):
            S[k, i] += surface(rotate(r, t), model, phi, dt).loglike.ravel()
    best = [S[k].sum(0) - sensor.penalty(t) for k, t in enumerate(th)]
    k = int(np.argmax([b.max() for b in best]))
    j = int(np.argmax(best[k]))
    W = rng.multinomial(n, np.ones(n) / n, size=nboot).astype(np.float32)
    dev = sensor.scale * rng.standard_t(sensor.dof, nboot) if sensor.sd is None else sensor.sd * rng.standard_normal(nboot)
    dev = np.clip(dev, th[0] - sensor.theta, th[-1] - sensor.theta)
    val, at = np.full(nboot, -np.inf), np.zeros(nboot, int)
    for m, t in enumerate(th):
        L = W @ S[m]
        i = np.argmax(L, axis=1)
        v = L[np.arange(nboot), i] - sensor.penalty(t - dev)
        up = v > val
        val[up], at[up] = v[up], i[up]
    cov = np.cov(np.stack([X[at], Y[at]])) + 1e-6 * np.eye(2)
    return dict(best=(float(P[j]), float(T[j])), vector=np.array([X[j], Y[j]]), cov=cov, n_groups=n, sensor=float(th[k]),
                threshold=float(2 * (n - 1) / (n - 2) * fdist.ppf(level, 2, n - 2)))


def in_station_region(region, phi, dt):
    """Is (phi in deg, dt in s) inside the region returned by station_region?"""
    d = region['vector'] - dt * np.array([np.cos(2 * D2R * phi), np.sin(2 * D2R * phi)])
    return bool(d @ np.linalg.solve(region['cov'], d) <= region['threshold'])


def pair_consistency(recs, model=None):
    """Calibration check from the data: records of the same earthquake (SKS, SKKS, PKS) sample
    nearly the same mantle beneath the station.  For each pair, the likelihood-ratio statistic
    for 'both share one (phi, dt)' is chi-square with 2 d.o.f. if the noise model is right.
    Returns list of (event_id, phases, stat, p).  About 5% of p should fall below 0.05."""
    model = model or NoiseModel()
    by = {}
    for r in recs:
        by.setdefault(r.event_id, []).append(r)
    out = []
    for eid, rs in by.items():
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                si, sj = surface(rs[i], model), surface(rs[j], model)
                stat = 2 * (si.loglike.max() + sj.loglike.max() - (si + sj).loglike.max())
                out.append((eid, (rs[i].phase, rs[j].phase), float(stat), float(chi2.sf(stat, 2))))
    return out


# -- one layer against two: cross-validation over earthquakes --------------------------------
class _Stack:
    """All records of a station joined into one long whitened spectrum, so that the misfit of every
    record is found in one numpy call instead of one call per record."""

    def __init__(self, recs, model):
        W = [model.weights(r) for r in recs]
        self.Fn = np.concatenate([r.Fn * w for r, w in zip(recs, W)])
        self.Fe = np.concatenate([r.Fe * w for r, w in zip(recs, W)])
        self.w = np.concatenate([r.w for r in recs])
        p = np.concatenate([np.full(r.w.size, r.pol * D2R) for r in recs])
        self.sp, self.cp = np.sin(p), np.cos(p)
        self.start = np.r_[0, np.cumsum([r.w.size for r in recs])[:-1]]
        self.nu = np.array([model.nu_rec(r) for r in recs])
        self.dof = np.array([model.dof(r) for r in recs])
        self.heavy = np.isfinite(self.nu) & (self.nu <= 1e7)

    def misfit(self, th, theta=0.0):
        """Minus log-likelihood of each record for one model th = (phi1, dt1[, phi2, dt2]), top layer first.
        theta: sensor rotation; fast axes are then relative to the sensor (true azimuth = phi + theta)."""
        Un, Ue = self.Fn, self.Fe
        for k in range(0, len(th), 2):
            Un, Ue = split_operator(Un, Ue, self.w, th[k] * D2R, th[k + 1], -1)
        if theta:                                # sensor turned by theta: see two_vs_one
            c, s = np.cos(theta * D2R), np.sin(theta * D2R)
            T = (self.cp * c + self.sp * s) * Ue - (self.sp * c - self.cp * s) * Un
        else:
            T = self.cp * Ue - self.sp * Un
        Q = np.add.reduceat(T.real ** 2 + T.imag ** 2, self.start)
        if self.heavy.any():
            h = self.heavy
            Q[h] = (self.nu[h] + self.dof[h]) * np.log1p(Q[h] / self.nu[h])
        return Q


def _two_layer_grid(rec, model, phis, dts):
    """Minus log-likelihood of one record for every pair of layers on the grid phis x dts (each layer),
    in the order (phi1, dt1, phi2, dt2), top layer first.

    T = v2 . u1, with u1 the spectrum after removing the top layer and v2 the transverse response of the
    lower layer's correction to unit north and east input.  |v2 . u1|^2 summed over frequency is a product
    of a matrix that depends on layer 2 only and one that depends on layer 1 only."""
    P, D = np.meshgrid(phis * D2R, dts, indexing='ij')
    P, D = P.reshape(-1, 1), D.reshape(-1, 1)
    W = model.weights(rec)
    un, ue = split_operator(rec.Fn * W, rec.Fe * W, rec.w, P, D, -1)
    one, zero = np.ones(rec.w.size), np.zeros(rec.w.size)
    sp, cp = np.sin(rec.pol * D2R), np.cos(rec.pol * D2R)
    an, ae = split_operator(one, zero, rec.w, P, D, -1)
    bn, be = split_operator(zero, one, rec.w, P, D, -1)
    vn, ve = cp * ae - sp * an, cp * be - sp * bn
    x, y = un * np.conj(ue), vn * np.conj(ve)
    U = np.hstack([np.abs(un) ** 2, np.abs(ue) ** 2, 2 * x.real, -2 * x.imag])
    V = np.hstack([np.abs(vn) ** 2, np.abs(ve) ** 2, y.real, y.imag])
    Q = np.maximum(U @ V.T, 0.0).ravel()
    nr = model.nu_rec(rec)
    if np.isfinite(nr) and nr <= 1e7:
        Q = (nr + model.dof(rec)) * np.log1p(Q / nr)
    return Q


def _clip(th, dtmax):
    """(phi, dt) pairs, with or without a sensor angle at the end."""
    th = np.array(th, float)
    n = th.size - th.size % 2
    th[0:n:2] %= 180.0
    th[1:n:2] = np.clip(th[1:n:2], 0.0, dtmax)
    return th


def _refine(f, starts, dtmax):
    best = (np.inf, None)
    for s in starts:
        r = minimize(lambda x: f(_clip(x, dtmax)), s, method='Nelder-Mead',
                     options=dict(xatol=1e-3, fatol=1e-6, maxiter=3000))
        th = _clip(r.x, dtmax)
        q = float(f(th))
        if q < best[0]:
            best = (q, th)
    return best


def two_vs_one(recs, model=None, dtmax=2.5, step2=(6.0, 0.1), nflip=20000, seed=0, groups=None, sensor=None):
    """Does a two-layer model predict left-out earthquakes better than one layer?

    Leave out one earthquake (all its records) at a time, fit both models by least squares to the
    rest, score the left-out records: D_j = Q_j(one) - Q_j(two).  Two layers is preferred if
    mean(D) > 0.  p-values: one-sided t-test over earthquakes, and random sign flips of D_j.
    Neither assumes the misfit is chi-square, and two layers can win even if it does not explain
    all of the data.
    groups: optional label per record; whole groups are left out instead of earthquakes (for example the
    backazimuth bin, so that a repeating misfit from one direction cannot help predict itself).
    sensor: a Sensor.  Both models then also fit the sensor direction (one angle for the station, held to its prior), so
    that a turned sensor is not taken for a second layer.  None = not checked, Sensor(); Sensor(theta, sd) = measured;
    Sensor(0, 0) = exact (faster, but a small unnoticed error can then look like a second layer).
    Returns dict with D, p_t, p_flip, the full-data fits and their sensor angles."""
    model = model or NoiseModel()
    sensor = Sensor() if sensor is None else sensor
    free = not sensor.exact
    if sensor.theta:
        recs = [rotate(r, sensor.theta) for r in recs]               # the rest is relative to the stated direction
    pen = (lambda t: float(sensor.penalty(sensor.theta + t))) if free else (lambda t: 0.0)
    P, T = np.meshgrid(np.arange(0, 180, 2.0), np.linspace(0, dtmax, 51), indexing='ij')
    G1 = np.c_[P.ravel(), T.ravel()]
    a, d = np.arange(0, 180, step2[0]), np.arange(0, dtmax + 1e-9, step2[1])
    G2 = np.array(np.meshgrid(a, d, a, d, indexing='ij')).reshape(4, -1).T
    Q1 = np.array([-loglike(r, model, [(G1[:, :1] * D2R, G1[:, 1:])]) for r in recs], np.float32)
    Q2 = np.array([_two_layer_grid(r, model, a, d) for r in recs], np.float32)
    T1, T2 = Q1.sum(0), Q2.sum(0)
    st = _Stack(recs, model)
    # works for one or two layers; with a free sensor the last element of x is its angle
    if free:
        f = lambda use, p=True: (lambda x: st.misfit(x[:-1], x[-1])[use].sum() + (pen(x[-1]) if p else 0.0))
        ext = lambda s: [np.r_[x, t] for x in s for t in (0.0, 6.0, -6.0)]
    else:
        f = lambda use, p=True: (lambda x: st.misfit(x)[use].sum())
        ext = list
    null2 = lambda x: [*x[:2], 0, 0, *x[2:]]                          # the one-layer solution as a two-layer start
    full1 = _refine(f(slice(None)), ext([G1[np.argmin(T1)]]), dtmax)
    full2 = _refine(f(slice(None)), ext(list(G2[np.argsort(T2)[:5 if not free else 3]])) + [null2(full1[1])], dtmax)
    lab = [r.event_id for r in recs] if groups is None else list(groups)
    eids = sorted(set(lab), key=str)
    D = []
    for e in eids:
        out = [i for i, r in enumerate(recs) if lab[i] == e]
        tr = np.array([x != e for x in lab])
        t1, t2 = T1 - Q1[out].sum(0), T2 - Q2[out].sum(0)
        a1 = _refine(f(tr), [G1[np.argmin(t1)]] if not free else [np.r_[G1[np.argmin(t1)], 0.0], full1[1]], dtmax)
        g = G2[np.argsort(t2)[:3]]
        a2 = _refine(f(tr), (list(g) if not free else [np.r_[x, 0.0] for x in g[:2]]) + [full2[1], null2(a1[1])], dtmax)
        if a2[0] > a1[0]:
            a2 = (a1[0], np.array(null2(a1[1])))
        D.append(float(f(~tr, False)(a1[1]) - f(~tr, False)(a2[1])))
    D = np.array(D)
    n = len(D)
    sd = D.std(ddof=1) if n > 1 else 0.0
    tstat = D.mean() / (sd / np.sqrt(n)) if sd > 0 else 0.0
    flips = (np.random.default_rng(seed).choice([-1, 1], (nflip, n)) * D).mean(1)
    return dict(n_events=n, D=D, mean=float(D.mean()), frac_better=float(np.mean(D > 0)),
                p_t=float(tdist.sf(tstat, n - 1)) if n > 1 else 1.0,
                p_flip=float((1 + np.sum(flips >= D.mean())) / (1 + nflip)),
                one=full1[1][:2], two=full2[1][:4],
                sensor=(float(full1[1][-1]), float(full2[1][-1])) if free else None)
