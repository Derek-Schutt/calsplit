"""Calibrated noise model for core-phase splitting.

Transverse noise power at frequency f for one record:
        N_eff(f) = a * N_pre(f) + eps^2 * (f / f0)^(2 beta) * S(f)
  N_pre  pre-arrival noise spectrum (Record.N)
  S      the record's own signal spectrum (Record.S)
  a      scales the pre-arrival noise (it is usually non-stationary and underestimated)
  eps    fraction of the signal amplitude that reaches the transverse component as energy no
         layered model explains (scattering, small-scale structure): signal-generated noise.
         It is the fraction at the reference frequency f0 (0.15 Hz).
  beta   the fraction grows with frequency as (f / f0)^beta.  Default 0.5, measured from the
         residuals of 62,752 records in three regions (0.45-0.56): the fraction needed more than doubles
         between periods over 12 s and under 5 s.  beta = 0 gives one fraction at all frequencies.

a and eps are estimated per station from the residual of a deliberately flexible model, a
separate one-layer fit in each backazimuth bin, so that real backazimuth-dependent splitting
is not counted as noise.

estimate_by_phase() does this separately for SKS, SKKS and PKS and returns a PhaseNoise, which can be
used wherever a NoiseModel can.  This is the recommended model and needs no calibration.  K is an
optional overall noise scale, 1 unless the replicate check (replicates.py) shows it is needed.
"""
import numpy as np
from .record import D2R


BETA, F0 = 0.5, 0.15
LEVEL_NU = 3.0         # spread of the noise level between records: about 30% in amplitude (see estimate)


def tilt(rec, beta=BETA, f0=F0):
    """(f / f0)^(2 beta): how the signal-generated noise POWER fraction varies with frequency."""
    if beta == 0:
        return 1.0
    return (rec.w / (2 * np.pi * f0)) ** (2 * beta)


class NoiseModel:
    """a, eps: see module docstring.  nu: the noise level in the analysis window is not exactly the
    level measured before it; its ratio to the prediction varies from record to record.  nu sets the
    spread (1/s ~ Gamma(nu, rate nu); var(ln s) ~ 1/nu), measured from noise-only windows by
    dispersion().  nu = inf: no spread (Gaussian likelihood).
    level_nu: the level of ALL the noise, signal-generated part included, varies from record to record
    about the station's value (1/s ~ Gamma(level_nu, rate level_nu)) and is integrated out.  inf: steady.
    K: optional calibration factor, multiplies all the noise and so divides every log-likelihood
    difference by K (error bars change by about sqrt(K)).  The taper g is left as it is for K = 1."""

    def __init__(self, a=1.0, eps=0.0, nu=np.inf, beta=BETA, f0=F0, K=1.0, level_nu=np.inf):
        self.a, self.eps, self.nu = float(a), float(eps), float(nu)
        self.beta, self.f0, self.K = float(beta), float(f0), float(K)
        self.level_nu = float(level_nu)
        if not self.K > 0:
            raise ValueError('K must be positive')

    def for_record(self, rec):
        return self

    def scaled(self, power=1.0):
        """The same model with the signal-generated noise POWER multiplied by `power`."""
        return NoiseModel(self.a, self.eps * power ** 0.5, self.nu, self.beta, self.f0, self.K, self.level_nu)

    def calibrated(self, K):
        """The same model with calibration factor K (replaces any earlier one)."""
        return NoiseModel(self.a, self.eps, self.nu, self.beta, self.f0, K, self.level_nu)

    def neff(self, rec):
        """Expected transverse noise power, including K."""
        return self.K * self._neff(rec)

    def _neff(self, rec):
        return self.a * rec.N + self.eps ** 2 * tilt(rec, self.beta, self.f0) * rec.S

    def weights(self, rec):
        """Whitening weights: sqrt(c / N_eff) times a Wiener taper g = S / (S + N_eff) so that
        frequencies without signal do not count."""
        ne = self._neff(rec)
        g = rec.S / (rec.S + ne)
        return np.sqrt(rec.c * g / (ne * self.K))

    def dof(self, rec):
        """Effective number of independent complex samples in the weighted transverse energy."""
        ne = self._neff(rec)
        return float(rec.c * np.sum(rec.S / (rec.S + ne)))

    def nu_rec(self, rec):
        """Spread applies to the background-noise part only; scale it by that part's share f of
        the noise (var(ln) ~ f^2 / nu).  level_nu applies to all of it."""
        if np.isfinite(self.level_nu):
            return self.level_nu
        if not np.isfinite(self.nu):
            return np.inf
        ne = self._neff(rec)
        g = rec.S / (rec.S + ne)
        f = np.sum(g * self.a * rec.N / ne) / max(np.sum(g), 1e-12)
        return float(min(self.nu / max(f, 1e-6) ** 2, 1e8))

    def __repr__(self):
        return f'NoiseModel(a={self.a:.2f}, eps={self.eps:.3f}, nu={self.nu:.3g}, level_nu={self.level_nu:.3g}, beta={self.beta:.2f}, K={self.K:.2f})'


class PhaseNoise:
    """One NoiseModel per phase; used wherever a NoiseModel can be.  Records of a phase that has no
    model of its own use `default`."""

    def __init__(self, models, default=None):
        self.models, self.default = dict(models), default or NoiseModel()

    def for_record(self, rec):
        return self.models.get(rec.phase, self.default)

    def calibrated(self, K):
        """Apply calibration factors {phase: K}; phases not named are unchanged."""
        unknown = set(K) - set(self.models)
        if unknown:
            raise ValueError(f'no noise model for phase(s) {sorted(unknown)}')
        return PhaseNoise({p: m.calibrated(K[p]) if p in K else m for p, m in self.models.items()}, self.default)

    @property
    def nu(self):
        return min(min(m.nu, m.level_nu) for m in [*self.models.values(), self.default])

    def neff(self, rec):
        return self.for_record(rec).neff(rec)

    def weights(self, rec):
        return self.for_record(rec).weights(rec)

    def dof(self, rec):
        return self.for_record(rec).dof(rec)

    def nu_rec(self, rec):
        return self.for_record(rec).nu_rec(rec)

    def __repr__(self):
        return 'PhaseNoise(' + ', '.join(f'{p}: {m}' for p, m in self.models.items()) + ')'


def loglike(rec, model, layers):
    """Log-likelihood (up to a constant) of one record for splitting `layers`.
    Gaussian noise: -Q.  With level spread (finite nu): -(nu_r + M) log(1 + Q / nu_r)."""
    Q = energy(rec, model, layers)
    nr = model.nu_rec(rec)
    if not np.isfinite(nr) or nr > 1e7:
        return -Q
    return -(nr + model.dof(rec)) * np.log1p(Q / nr)


def _noise_stats(recs, shape=None):
    """Weighted energy Q and d.o.f. M of each record's noise-only window, with the noise predicted
    from the noise before it (or, with `shape`, the station shape scaled to that noise)."""
    Q, M = [], []
    for r in recs:
        if getattr(r, 'nseg', None) is None:
            continue
        Nr = r.Nrest if shape is None else _scaled(shape, r.Nrest_full, r.keep)
        g = r.S / (r.S + r.N)
        q, m = r.c * np.sum(g * r.nseg / Nr), 2 * r.c * np.sum(g)
        if q > 0 and m > 0.5:
            Q.append(q); M.append(m)
    return np.array(Q), np.array(M)


def dispersion(recs, shape=None, nu_grid=None):
    """Maximum-likelihood (a0, nu) from the noise-only windows: Q ~ a0 * s * Gamma(M, 1),
    1/s ~ Gamma(nu, nu).  a0: mean ratio of actual to predicted noise; nu: its spread.
    Returns (a0, nu, n)."""
    from scipy.special import gammaln
    Q, M = _noise_stats(recs, shape)
    if Q.size < 5:
        return 1.0, np.inf, int(Q.size)
    nu_grid = np.exp(np.linspace(np.log(0.5), np.log(1e4), 80)) if nu_grid is None else nu_grid
    best = (-np.inf, 1.0, np.inf)
    for a0 in np.exp(np.linspace(np.log(0.3), np.log(10), 70)):
        q = Q / a0
        for nu in nu_grid:
            ll = np.sum(gammaln(M + nu) - gammaln(nu) + nu * np.log(nu) - (M + nu) * np.log(nu + q)
                        + (M - 1) * np.log(q) - np.log(a0))
            if ll > best[0]:
                best = (ll, a0, nu)
        # Gaussian limit
        ll = np.sum((M - 1) * np.log(q) - q - gammaln(M) - np.log(a0))
        if ll > best[0]:
            best = (ll, a0, np.inf)
    return float(best[1]), float(best[2]), int(Q.size)


def station_shape(recs):
    """Station noise spectrum shape: median over records of each record's pre-arrival spectrum
    normalised by its own level (full frequency grid; records must share npts and delta)."""
    n = np.bincount([r.Nfull.size for r in recs]).argmax()      # most common grid
    L = [np.log(r.Nfull / np.median(r.Nfull[r.keep])) for r in recs if r.Nfull.size == n]
    return np.exp(np.median(L, axis=0))


def _scaled(shape, Nfull, keep):
    if Nfull.size != shape.size:                 # record on a different grid: keep its own spectrum
        return Nfull[keep]
    return shape[keep] * np.median(Nfull[keep] / shape[keep])


def use_station_shape(recs, shape=None):
    """Replace each record's noise spectrum by the station shape scaled to the record's own level
    (more stable than a single short noise sample).  Returns the shape."""
    shape = station_shape(recs) if shape is None else shape
    for r in recs:
        r.N = np.maximum(_scaled(shape, r.Nfull, r.keep), 1e-12)
    return shape


def energy(rec, model, layers):
    """Noise-weighted transverse energy; layers may hold arrays for grid evaluation."""
    T = rec.transverse(layers, model.weights(rec))
    return np.sum(T.real ** 2 + T.imag ** 2, axis=-1)


def best_one_layer(recs, model=None, nphi=90, ndt=101, dtmax=2.5):
    model = model or NoiseModel()
    P, T = np.meshgrid(np.arange(nphi) * 180.0 / nphi, np.linspace(0, dtmax, ndt), indexing='ij')
    th = np.c_[P.ravel(), T.ravel()]
    Q = sum(energy(r, model, [(th[:, :1] * D2R, th[:, 1:])]) for r in recs)
    return th[np.argmin(Q)]


def estimate(recs, binwidth=20.0, a_grid=None, eps_grid=None, dtmax=2.5, nu=np.inf, beta=BETA, f0=F0, level_nu=LEVEL_NU):
    """Maximum-likelihood (a, eps) for one station.

    The residual of the per-bin fits is compared with N_eff; each bin's two fitted parameters
    reduce the expected residual, which is allowed for.  Bins need records from >= 2 earthquakes.
    nu (from dispersion): each record's noise level carries the spread s (1/s ~ Gamma(nu_r, nu_r)),
    integrated out, so that a is the scale of the typical record, consistent with loglike().
    level_nu: spread of the noise level between records, stored in the model and used by loglike().  a and eps are
    fitted for a steady level, so they describe the average noise power, not that of the typical record.  The default, 3,
    comes from the spread of the leftover energy in 63,000 records; inf gives a steady level (version 0.1).
    Returns NoiseModel (with this nu) and the number of records used."""
    from scipy.special import gammaln
    a_grid = np.exp(np.linspace(np.log(0.3), np.log(10.0), 60)) if a_grid is None else a_grid
    eps_grid = np.linspace(0.0, 1.2, 61) if eps_grid is None else eps_grid
    bins = {}
    for r in recs:
        bins.setdefault(int(r.baz // binwidth), []).append(r)
    R, N, S, C = [], [], [], []
    npar, ndof = 0, 0.0
    for b in bins.values():
        if len({r.event_id for r in b}) < 2:
            continue
        th = best_one_layer(b, dtmax=dtmax)
        npar += 2
        for r in b:
            T = r.transverse([(th[0] * D2R, th[1])])
            R.append(np.abs(T) ** 2); N.append(r.N); S.append(r.S * tilt(r, beta, f0)); C.append(r.c)
            ndof += r.c * T.size
    if not R:
        return NoiseModel(nu=nu, beta=beta, f0=f0, level_nu=level_nu), 0
    shrink = max(1.0 - npar / ndof, 0.5)
    best = (-np.inf, 1.0, 0.0)
    for a in a_grid:
        for eps in eps_grid:
            ll = 0.0
            for r2, n, s, c in zip(R, N, S, C):
                v = shrink * (a * n + eps ** 2 * s)
                if not np.isfinite(nu):
                    ll -= c * np.sum(np.log(v) + r2 / v)
                    continue
                f = np.mean(a * n / (a * n + eps ** 2 * s))
                nr = min(nu / max(f, 1e-6) ** 2, 1e8)
                M, Q = c * v.size, c * np.sum(r2 / v)
                ll += (-c * np.sum(np.log(v)) + nr * np.log(nr) - gammaln(nr) + gammaln(M + nr)
                       - (M + nr) * np.log(nr + Q))
            if ll > best[0]:
                best = (ll, a, eps)
    return NoiseModel(best[1], best[2], nu, beta, f0, level_nu=level_nu), len(R)


def estimate_by_phase(recs, min_records=15, min_residuals=10, **kw):
    """Noise model of one station, fitted separately for each phase.  A phase with fewer than
    min_records records, or fewer than min_residuals usable residuals, gets the fit to all records.
    kw: passed to estimate().  Returns a PhaseNoise."""
    default, _ = estimate(recs, **kw)
    models = {}
    for ph in sorted({r.phase for r in recs}):
        sub = [r for r in recs if r.phase == ph]
        m, n = estimate(sub, **kw) if len(sub) >= min_records else (default, 0)
        models[ph] = m if n >= min_residuals else default
    return PhaseNoise(models, default)


def fit(recs, use_shape=False, binwidth=20.0):
    """Fit the full noise model for one station: (a, eps) from the residuals of per-bin fits
    (estimate) and the level spread nu from noise-only windows (dispersion).
    use_shape: first replace each record's noise spectrum by the station shape (use_station_shape)."""
    shape = use_station_shape(recs) if use_shape else None
    _, nu, _ = dispersion(recs, shape)
    model, _ = estimate(recs, binwidth=binwidth, nu=nu)
    return model
