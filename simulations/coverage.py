"""Coverage of 95% splitting regions: SC91 (three nu variants) vs calsplit, per record and per
station (WS98 stack vs calsplit station average).

Usage: python coverage.py OUT.jsonl NSTATIONS NPROC [scenario ...]
Each output line is one synthetic station (one-layer truth, 40 records, random backazimuths).
"""
import sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit('/sims/', 1)[0] + '/src')
from calsplit.synthetic import make_record
from calsplit.classic import SCRecord, sc_record, sc_inside, ws98_stack, E4_COEF, f_factor
from calsplit.noise import NoiseModel, energy, estimate, dispersion, loglike
from calsplit.measure import surface, station_average
from calsplit.record import D2R
from scipy.stats import chi2

SCEN = {'gauss': dict(eps=0.0, win_noise=1.0),
        'sgn': dict(eps=0.3, beta=0.4, win_noise=1.0),
        'nonstat': dict(eps=0.0, win_noise=2.0),
        'both': dict(eps=0.3, beta=0.4, win_noise=1.5),
        'varlevel': dict(eps=0.0, noise_tau=0.36),                      # spread measured at real stations
        'realistic': dict(eps=0.25, beta=0.4, win_noise=1.2, noise_tau=0.36)}
PHI = (np.arange(180) + 0.5)
DT = np.linspace(0.0, 3.0, 151)
NREC = 40
CRIT = chi2.ppf(0.95, 2)


def ll_at(rec, model, phi, dt):
    return float(loglike(rec, model, [(np.array([[phi * D2R]]), np.array([[dt]]))])[0])


def station(args):
    scen, seed = args
    rng = np.random.default_rng(seed)
    phi0, dt0 = rng.uniform(0, 180), rng.uniform(0.5, 2.0)
    recs = [make_record([(phi0, dt0)], rng.uniform(0, 360), rng, event_id=i,
                        amp=float(np.exp(rng.uniform(np.log(0.3), np.log(3.0)))), **SCEN[scen])
            for i in range(NREC)]
    est, _ = estimate(recs)
    _, nu3, _ = dispersion(recs)
    v3, _ = estimate(recs, nu=nu3)
    pre = NoiseModel()
    out = dict(scen=scen, seed=seed, phi0=phi0, dt0=dt0, a=est.a, eps=est.eps, nu3=nu3, a3=v3.a, eps3=v3.eps,
               snr=[r.snr for r in recs], rec={}, area={}, sta={})
    cov = {k: [] for k in ['sc_' + v for v in E4_COEF] + ['cs_pre', 'cs_est', 'cs_v3']}
    area = {k: [] for k in cov}
    nus = {v: [] for v in E4_COEF}
    scs = []
    for r in recs:
        sr = SCRecord(r.raw[0], r.raw[1], r.delta, r.pol)
        s, nu = sc_record(sr, PHI, DT)
        scs.append((sr, s))
        for v in E4_COEF:
            nus[v].append(nu[v])
            cov['sc_' + v].append(bool(sc_inside(sr, s, nu[v], phi0, dt0)))
            area['sc_' + v].append(float(np.mean(s.E <= s.E.min() * f_factor(nu[v]))))
        for k, m in (('cs_pre', pre), ('cs_est', est), ('cs_v3', v3)):
            su = surface(r, m, PHI, DT)
            cov[k].append(bool(2 * (su.loglike.max() - ll_at(r, m, phi0, dt0)) <= CRIT))
            area[k].append(float(np.mean(su.region())))
    out['rec'], out['area'] = cov, area
    out['nu'] = nus
    # station level
    for v in E4_COEF:
        S, thr = ws98_stack([s for _, s in scs], nus[v])
        St = sum(float(sr.energy(np.array([[phi0]]), np.array([[dt0]]))[0]) / s.E.min() for sr, s in scs)
        out['sta']['ws98_' + v] = dict(inside=bool(St <= thr), area=float(np.mean(S <= thr)))
    for k, m, rob in (('cs_prod_pre', pre, False), ('cs_prod_est', est, False), ('cs_robust_est', est, True),
                      ('cs_v3', v3, False)):
        su = station_average(recs, m, robust=rob, phi=PHI, dt=DT)
        if rob:      # fixed nu = 4 (est has no level spread, so ll_at is -Q)
            lt = -sum((4.0 + m.dof(r)) * np.log1p(-ll_at(r, m, phi0, dt0) / 4.0) for r in recs)
        else:
            lt = sum(ll_at(r, m, phi0, dt0) for r in recs)
        out['sta'][k] = dict(inside=bool(2 * (su.loglike.max() - lt) <= CRIT), area=float(np.mean(su.region())),
                             best=su.best)
    return out


if __name__ == '__main__':
    outf, nsta, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    scens = sys.argv[4:] or list(SCEN)
    tasks = [(s, 1000 * i + j) for i, s in enumerate(scens) for j in range(nsta)]
    t0 = time.time()
    with Pool(nproc) as p, open(outf, 'w') as fo:
        for k, o in enumerate(p.imap_unordered(station, tasks)):
            fo.write(json.dumps(o) + '\n'); fo.flush()
            print(k + 1, len(tasks), o['scen'], f'{time.time() - t0:.0f}s', flush=True)
