"""Optional check of the error bars on replicate earthquakes.

Two records of the same phase at one station, from different earthquakes within a few degrees of each
other, sample nearly the same path and should share one (phi, dt).  The statistic

    Lambda = 2 [max lnL1 + max lnL2 - max(lnL1 + lnL2)]

is chi-square with 2 d.o.f. if the error bars are right, so 5% of pairs should exceed 5.99.

    pairs = []
    for sta, recs in stations.items():               # records need dist= (epicentral distance)
        pairs += replicate_pairs(recs, estimate_by_phase(recs), station=sta)
    check = replicate_check(pairs)
    K = {ph: c['K'] for ph, c in check.items() if c['apply']}     # usually empty or close to 1
    model = model.calibrated(K)                                   # only if K is not empty

The noise model is meant to be used without K.  K is advised for a phase only if the proportion of
pairs beyond 5.99 differs from 5% by more than its own uncertainty and there are enough pairs.  K
measured on one region should not be carried to another.
"""
import numpy as np
from scipy.stats import chi2
from .measure import surface

LIMIT = chi2.ppf(0.95, 2)                            # 5.99


def replicate_pairs(recs, model, station=None, max_dbaz=3.0, max_ddist=3.0, max_pairs=600, seed=0, **grid):
    """Lambda for the replicate pairs of one station.  At most max_pairs, chosen at random.
    grid: phi, dt passed to surface().  Returns a list of dicts."""
    if any(r.dist is None for r in recs):
        raise ValueError('replicate_pairs needs the epicentral distance of every record: Record(..., dist=)')
    if any(r.event_id is None for r in recs):
        raise ValueError('replicate_pairs needs event_id for every record')
    cand = [(i, j) for i, a in enumerate(recs) for j, b in enumerate(recs[:i])
            if a.phase == b.phase and a.event_id != b.event_id
            and abs((a.baz - b.baz + 180) % 360 - 180) <= max_dbaz and abs(a.dist - b.dist) <= max_ddist]
    if len(cand) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(cand), max_pairs, replace=False)
        cand = [cand[k] for k in pick]
    S = {i: surface(recs[i], model, **grid).loglike for i in {k for c in cand for k in c}}
    out = []
    for i, j in cand:
        stat = max(0.0, 2 * float(S[i].max() + S[j].max() - (S[i] + S[j]).max()))
        out.append(dict(station=station, phase=recs[i].phase, event_ids=(recs[i].event_id, recs[j].event_id),
                        snr=min(recs[i].snr, recs[j].snr), stat=stat, p=float(chi2.sf(stat, 2))))
    return out


def replicate_check(pairs, min_pairs=200, nboot=2000, seed=0):
    """Per phase: do 5% of replicate pairs differ at the 5% level, and is a factor K advised?

    Pairs share records and are not independent, so the interval comes from resampling whole stations
    (10 or more stations) or whole earthquakes (fewer).
    Returns {phase: dict(n, percent, interval, K, apply, resampled)}.  apply is True only if there are at
    least min_pairs pairs and the 95% interval of percent excludes 5.  K = (95th percentile of Lambda) / 5.99."""
    rng = np.random.default_rng(seed)
    out = {}
    for ph in sorted({p['phase'] for p in pairs}):
        P = [p for p in pairs if p['phase'] == ph]
        st = np.array([p['stat'] for p in P])
        bad = (st > LIMIT).astype(float)
        names = sorted({str(p['station']) for p in P})
        if len(names) >= 10:
            unit, idx = 'stations', {s: i for i, s in enumerate(names)}
            g = np.array([[idx[str(p['station'])]] for p in P])
        else:
            unit, idx = 'earthquakes', {}
            g = np.array([[idx.setdefault(e, len(idx)) for e in p['event_ids']] for p in P])
        m, frac = len(idx), []
        for _ in range(nboot):
            w = np.bincount(rng.integers(0, m, m), minlength=m)[g].prod(axis=1)   # times each pair is drawn
            if w.sum() > 0:
                frac.append(100 * np.sum(w * bad) / w.sum())
        lo, hi = np.percentile(frac, [2.5, 97.5])
        out[ph] = dict(n=len(P), percent=float(100 * bad.mean()), interval=(float(lo), float(hi)),
                       K=float(np.percentile(st, 95) / LIMIT), resampled=unit,
                       apply=bool(len(P) >= min_pairs and not lo <= 5.0 <= hi))
    return out
