"""Synthetic records for tests and calibration."""
import numpy as np
from .record import Record, split_operator, D2R


def wavelet(n, delta, period=8.0, t0=None):
    t = np.arange(n) * delta
    t0 = 0.4 * n * delta if t0 is None else t0
    x = (t - t0) / (period / 2)
    return np.exp(-x ** 2) * np.cos(np.pi * x)


def coloured_noise(rng, n, delta, fc=0.15):
    """Gaussian noise band-limited around the SKS band."""
    x = rng.standard_normal(4 * n)
    f = np.fft.rfftfreq(4 * n, delta)
    X = np.fft.rfft(x) * np.exp(-0.5 * (f / fc) ** 2) * (f > 0.03)
    return np.fft.irfft(X, 4 * n)[:n] / 0.3


def make_record(layers, baz, rng, delta=0.1, npts=220, noise=0.1, eps=0.0, period=8.0,
                event_id=None, phase='SKS', nnoise=1750, amp=1.0, win_noise=1.0, noise_tau=0.0, dist=None, beta=0.0, f0=0.15):
    """Radially polarised pulse split by `layers` [(phi_deg, dt), ... top first], plus
    pre-arrival-type noise of rms `noise` (relative to peak 1) and, optionally, signal-generated
    noise: a random-phase copy of the signal spectrum with relative amplitude eps on each
    component (so the transverse part has power eps^2 times the signal power).  beta: this amplitude varies as
    (f / f0)^beta.  amp scales the
    signal (not the pre-arrival noise).  win_noise scales the noise inside the window relative to
    the pre-arrival sample (non-stationary noise).  noise_tau: the noise amplitude also varies at random
    from one window-length stretch to the next (log-normal, sd noise_tau in ln units; power: 2*noise_tau), in the window
    and in the pre-arrival sample alike.  The raw window traces are kept as rec.raw."""
    s = amp * wavelet(npts, delta, period)
    p = baz * D2R
    npad = 2 * npts
    w = 2 * np.pi * np.fft.rfftfreq(npad, delta)
    S = np.fft.rfft(s, npad)
    Un, Ue = np.cos(p) * S, np.sin(p) * S
    # split: bottom layer acts first
    for phi, dt in reversed(layers):
        Un, Ue = split_operator(Un, Ue, w, phi * D2R, dt, +1)
    n = np.fft.irfft(Un, npad)[:npts]
    e = np.fft.irfft(Ue, npad)[:npts]
    if eps > 0:
        S1 = np.abs(np.fft.rfft(s, npts))          # same length as the window: energy is kept
        if beta:
            S1 = S1 * (np.fft.rfftfreq(npts, delta) / f0) ** beta
        for comp in (0, 1):
            ph = np.exp(2j * np.pi * rng.random(S1.size))
            g = np.fft.irfft(S1 * ph, npts) * eps
            if comp == 0:
                n = n + g
            else:
                e = e + g
    lw = np.exp(noise_tau * rng.standard_normal()) if noise_tau > 0 else 1.0
    n = n + lw * win_noise * noise * coloured_noise(rng, npts, delta)
    e = e + lw * win_noise * noise * coloured_noise(rng, npts, delta)
    env = np.ones(nnoise)
    if noise_tau > 0:
        nb = -(-nnoise // npts)
        env = np.repeat(np.exp(noise_tau * rng.standard_normal(nb)), npts)[-nnoise:]
    nn = noise * env * coloured_noise(rng, nnoise, delta)
    ne = noise * env * coloured_noise(rng, nnoise, delta)
    rec = Record(n, e, delta, baz, (nn, ne), event_id=event_id, phase=phase, dist=dist)
    rec.raw = (n, e)
    return rec
