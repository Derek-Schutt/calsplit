"""Tutorial part 1: a synthetic station whose structure is known.  No data or ObsPy needed.  See docs/TUTORIAL.md."""
import numpy as np
from calsplit import estimate_by_phase, surface, null_check, station_region, in_station_region, two_vs_one
from calsplit.synthetic import make_record


def station(layers, seed):
    rng = np.random.default_rng(seed)
    return [make_record(layers, baz, rng, noise=0.05, eps=0.15, beta=0.5, event_id=k, amp=np.exp(rng.uniform(-0.7, 0.7)))
            for k, baz in enumerate(np.arange(5.0, 360.0, 10.0))]


def analyse(name, recs):
    print(f'\n{name}: {len(recs)} records')
    model = estimate_by_phase(recs)
    for phase, m in model.models.items():
        print(f'  noise, {phase}: a = {m.a:.2f}, eps = {m.eps:.2f}')
    rec = max(recs, key=lambda r: r.snr)
    s = surface(rec, model); iv = s.intervals()
    print(f'  strongest record (baz {rec.baz:.0f}): phi = {s.best[0]:.0f} {tuple(round(v) for v in iv["phi"])}, '
          f'dt = {s.best[1]:.2f} {tuple(round(v, 2) for v in iv["dt"])}, null test p = {null_check(rec, model)[1]:.2g}')
    r = station_region(recs, model)
    print(f'  station average: phi = {r["best"][0]:.0f}, dt = {r["best"][1]:.2f}, size of uncertainty = {np.trace(r["cov"]) ** 0.5:.2f} s')
    ev = two_vs_one(recs, model, step2=(10.0, 0.25))
    di = two_vs_one(recs, model, step2=(10.0, 0.25), groups=[int(x.baz // 20) for x in recs])
    print(f'  two layers against one: p = {ev["p_t"]:.2g} leaving out earthquakes, p = {di["p_t"]:.2g} leaving out directions')
    print('  best two layers (top first): ' + ', '.join(f'{v:.2f}' for v in ev['two']))
    return r


if __name__ == '__main__':
    r = analyse('One layer, truth phi = 40, dt = 1.0', station([(40.0, 1.0)], 1))
    print('  truth inside the 95% region of the station average:', in_station_region(r, 40.0, 1.0))
    analyse('Two layers, truth (top) phi = 20, dt = 0.8 and (bottom) phi = 80, dt = 1.0', station([(20.0, 0.8), (80.0, 1.0)], 2))
