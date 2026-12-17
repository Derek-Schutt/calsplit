import numpy as np
import pytest
from calsplit import station_region, in_station_region, NoiseModel, estimate_noise, estimate_by_phase, replicate_pairs, replicate_check, surface, station_average, two_vs_one, pair_consistency
from calsplit.synthetic import make_record


def records(layers, n_events=24, eps=0.0, noise=0.1, seed=1, phases=('SKS',)):
    rng = np.random.default_rng(seed)
    bazs = np.linspace(0, 360, n_events, endpoint=False) + 7.0
    amps = np.exp(rng.uniform(np.log(0.3), np.log(3.0), n_events))   # real records vary in strength
    out = []
    for k, b in enumerate(bazs):
        for ph in phases:
            out.append(make_record(layers, b, rng, noise=noise, eps=eps, event_id=k, phase=ph, amp=amps[k]))
    return out


def test_single_record_recovers_layer():
    rng = np.random.default_rng(0)
    r = make_record([(40.0, 1.0)], 75.0, rng, noise=0.05)
    phi, dt = surface(r).best
    assert abs((phi - 40.0 + 90) % 180 - 90) < 6
    assert abs(dt - 1.0) < 0.15


def test_noise_estimate_finds_signal_generated_noise():
    rs = records([(40.0, 1.0)], n_events=36, eps=0.3, noise=0.05)
    m, n = estimate_noise(rs)
    assert n > 0
    assert 0.2 < m.eps < 0.4


def test_station_average():
    rs = records([(120.0, 0.8)], noise=0.1)
    s = station_average(rs, NoiseModel())
    phi, dt = s.best
    assert abs((phi - 120.0 + 90) % 180 - 90) < 4
    assert abs(dt - 0.8) < 0.1


def test_pair_consistency_calibrated():
    # signal-generated noise: pre-arrival noise alone makes SKS and SKKS of the same earthquake
    # look inconsistent far too often; the calibrated model gives about the nominal 5%
    rs = records([(40.0, 1.0)], n_events=40, eps=0.3, noise=0.05, seed=3, phases=('SKS', 'SKKS'))
    m, _ = estimate_noise(rs)
    p_cal = np.array([x[3] for x in pair_consistency(rs, m)])
    p_pre = np.array([x[3] for x in pair_consistency(rs, NoiseModel())])
    assert np.mean(p_cal < 0.05) < 0.12
    assert np.mean(p_pre < 0.05) > 0.5


def test_K_divides_loglikelihood():
    r = make_record([(40.0, 1.0)], 75.0, np.random.default_rng(0), eps=0.2)
    m = NoiseModel(1.2, 0.2)
    a, b = surface(r, m).loglike, surface(r, m.calibrated(2.0)).loglike
    assert np.allclose(a, 2 * b)
    assert np.allclose(m.calibrated(2.0).neff(r), 2 * m.neff(r))


def test_phase_noise():
    rng = np.random.default_rng(4)
    rs = [make_record([(40.0, 1.0)], b, rng, noise=0.05, eps=e, event_id=k, phase=ph)
          for k, b in enumerate(np.arange(3, 360, 10.0)) for ph, e in (('SKS', 0.1), ('PKS', 0.4))]
    m = estimate_by_phase(rs)
    assert m.models['PKS'].eps > 1.5 * m.models['SKS'].eps
    assert np.allclose(surface(rs[0], m).loglike, surface(rs[0], m.models['SKS']).loglike)
    c = m.calibrated({'PKS': 1.5})
    assert c.models['PKS'].K == 1.5 and c.models['SKS'].K == 1.0
    station_average(rs, c)


def test_replicate_check():
    # error bars that are right need no K; error bars that ignore signal-generated noise are flagged
    rng = np.random.default_rng(5)
    good, bad = [], []
    for sta in range(12):
        rs = [make_record([(40.0, 1.0)], 30.0 * (k % 4) + rng.uniform(0, 2), rng, noise=0.05, eps=0.3, event_id=k,
                          dist=90 + rng.uniform(0, 2)) for k in range(32)]
        good += replicate_pairs(rs, estimate_by_phase(rs, beta=0.0), station=sta, max_pairs=60)
        bad += replicate_pairs(rs, NoiseModel(), station=sta, max_pairs=60)
    g, b = replicate_check(good)['SKS'], replicate_check(bad)['SKS']
    assert 1.0 < g['percent'] < 10.0 and 0.6 < g['K'] < 1.4
    assert b['apply'] and b['K'] > 3


def test_two_layer_fast_paths_match_direct():
    from calsplit.measure import _two_layer_grid, _Stack
    from calsplit.noise import loglike
    from calsplit.record import D2R
    rng = np.random.default_rng(7)
    rs = [make_record([(10.0, 0.8), (70.0, 1.0)], b, rng, eps=0.2) for b in (20.0, 110.0, 250.0)]
    a, d = np.arange(0, 180, 30.0), np.arange(0, 2.6, 0.5)
    G = np.array(np.meshgrid(a, d, a, d, indexing='ij')).reshape(4, -1).T
    for m in (NoiseModel(1.1, 0.2), NoiseModel(1.1, 0.2, nu=4.0, K=1.3)):
        ref = np.array([-loglike(r, m, [(G[:, :1] * D2R, G[:, 1:2]), (G[:, 2:3] * D2R, G[:, 3:])]) for r in rs])
        assert np.allclose(ref, [_two_layer_grid(r, m, a, d) for r in rs])
        st = _Stack(rs, m)
        assert np.allclose(ref[:, 77], st.misfit(G[77]))


@pytest.mark.slow
def test_two_layers_detected():
    rs = records([(10.0, 0.8), (70.0, 1.0)], n_events=20, noise=0.05)
    out = two_vs_one(rs, NoiseModel(), step2=(10.0, 0.2))
    assert out['p_t'] < 0.05


def test_station_region_and_groups():
    inside = []
    for seed in range(10):                        # a 95% region: about 9 of 10 hold the truth
        rs = records([(120.0, 0.8)], noise=0.05, eps=0.1, n_events=36, seed=seed)
        s = station_region(rs, NoiseModel(1.0, 0.1))
        inside.append(in_station_region(s, 120.0, 0.8))
        assert s['n_groups'] == 18 and not in_station_region(s, 30.0, 0.8)
    assert sum(inside) >= 7
    o = two_vs_one(rs, NoiseModel(1.0, 0.1), step2=(20.0, 0.25), groups=[int(r.baz // 60) for r in rs])
    assert o['n_events'] == 6


def test_record_from_stream():
    try:
        from obspy import Stream, Trace, UTCDateTime
    except ImportError:
        return
    from calsplit import record_from_stream
    from calsplit.synthetic import wavelet, coloured_noise
    from calsplit.record import split_operator, D2R
    rng, d, n, t0, baz = np.random.default_rng(3), 0.05, 8400, UTCDateTime(2020, 1, 1), 100.0
    s = np.zeros(n); s[6000:6440] = wavelet(440, d)                     # pulse centre at 300 + 8.8 s
    S, w = np.fft.rfft(s), 2 * np.pi * np.fft.rfftfreq(n, d)
    N, E = split_operator(np.cos(baz * D2R) * S, np.sin(baz * D2R) * S, w, 40 * D2R, 1.0, +1)
    st = Stream([Trace(np.fft.irfft(X, n) + 0.02 * coloured_noise(rng, n, d), dict(delta=d, starttime=t0, channel='BH' + c))
                 for c, X in (('N', N), ('E', E))])
    r = record_from_stream(st, t0 + 305, baz, phase='SKS', event_id='x')
    assert abs(r.shift - 3.8) < 1.0 and r.peak_snr > 10 and r.phase == 'SKS' and r.npts == 220
    phi, dt = surface(r, NoiseModel(1.0, 0.0)).best
    assert abs(phi - 40) < 6 and abs(dt - 1.0) < 0.2


def test_level_spread_widens_tails_only():
    """With a varying noise level large misfits are penalised less; the best fit of one record is unchanged."""
    from calsplit import NoiseModel, surface
    r = make_record([(40.0, 1.0)], 100.0, np.random.default_rng(0), noise=0.05, eps=0.2, beta=0.5)
    a, b = surface(r, NoiseModel(1.0, 0.2)), surface(r, NoiseModel(1.0, 0.2, level_nu=3.0))
    assert a.best == b.best
    assert np.ptp(b.loglike) < np.ptp(a.loglike)


def test_sensor_direction():
    """A sensor turned by 8 deg: taken for a second layer if ignored, not if its uncertainty is included."""
    from calsplit import NoiseModel, Sensor, two_vs_one, station_region, in_station_region
    from calsplit.sensor import rotate
    rng = np.random.default_rng(3)
    recs = [rotate(make_record([(40.0, 1.0)], baz, rng, noise=0.06, eps=0.15, beta=0.5, event_id=k), -8.0)
            for k, baz in enumerate(np.linspace(5, 355, 24))]
    m = NoiseModel(1.0, 0.15)
    assert two_vs_one(recs, m, nflip=10, sensor=Sensor(0, 0))['p_t'] < 0.05
    free = two_vs_one(recs, m, nflip=10, sensor=Sensor())
    assert free['p_t'] > 0.05 and abs(free['sensor'][0] - 8.0) < 2.5
    assert in_station_region(station_region(recs, m, sensor=Sensor(), nboot=100), 40.0, 1.0)
    known = two_vs_one(recs, m, nflip=10, sensor=Sensor(8.0, 1.0))
    assert known['p_t'] > 0.05
