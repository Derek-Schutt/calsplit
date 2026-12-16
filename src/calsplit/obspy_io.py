"""Make a Record from ObsPy data, with the window and signal-to-noise ratio used in the paper."""
import numpy as np
from .record import Record, D2R


def record_from_stream(st, arrival, baz, before=8.0, after=14.0, search=8.0, noise_length=175.0,
                       noise_gap=15.0, fmin=0.05, fmax=0.5, rate=10.0, **kw):
    """st: ObsPy Stream with one north and one east trace (true north and east; rotate first, for example
    st.rotate('->ZNE', inventory=inv)), in the same units on both components.  It should start at least
    noise_length + 35 s before `arrival` and end at least 45 s after it.
    arrival: UTCDateTime of the predicted phase.  baz: backazimuth (deg).

    The data are band-passed (fmin to fmax, zero phase) and resampled to `rate` Hz.  The largest radial pulse
    (peak of the envelope) within `search` s of `arrival` is found, and the analysis window runs from `before` s
    before that peak to `after` s after it.  search=0 uses `arrival` itself.
    The noise sample is the noise_length seconds that end noise_gap seconds before `arrival`.  Check that no
    strong phase arrives in it.  Other arguments (event_id, phase, dist, pol) go to Record.

    Returns a Record with two extra attributes: peak_snr, the largest radial envelope in the window divided by
    the noise rms of one component, which is the ratio to use for selecting records, and shift, the pulse time minus `arrival` (s)."""
    from scipy.signal import hilbert
    lead, tail = noise_gap + noise_length, search + after + 1.0
    npts = int(round((lead + tail) * rate)) + 1
    x = []
    for c in 'NE':
        s = st.select(component=c)
        if len(s) != 1 or np.ma.is_masked(s[0].data):
            raise ValueError(f'need exactly one {c} trace without gaps')
        t = s[0].copy()
        if t.stats.starttime > arrival - lead - 20 or t.stats.endtime < arrival + tail + 20:
            raise ValueError('the stream is too short for the window, the noise sample and the taper')
        t.detrend('demean'); t.detrend('linear'); t.taper(max_percentage=None, max_length=20.0)
        t.filter('bandpass', freqmin=fmin, freqmax=fmax, corners=2, zerophase=True)
        t.interpolate(rate, method='lanczos', a=12, starttime=arrival - lead, npts=npts)
        x.append(t.data)
    n, e = x
    i0, nn, m = int(round(lead * rate)), int(round(noise_length * rate)), int(round(search * rate))
    pol = kw.get('pol')
    p = (baz if pol is None else pol) * D2R
    radial = np.cos(p) * n + np.sin(p) * e
    env = np.abs(hilbert(radial))
    k = i0 - m + int(np.argmax(env[i0 - m:i0 + m + 1]))
    i, j = k - int(round(before * rate)), k + int(round(after * rate))
    rec = Record(n[i:j], e[i:j], 1.0 / rate, baz, (n[:nn], e[:nn]), **kw)
    rec.peak_snr = float(env[i:j].max() / np.sqrt(0.5 * (n[:nn].var() + e[:nn].var())))
    rec.shift = (k - i0) / rate
    return rec
