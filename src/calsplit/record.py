"""One windowed core-phase record (SKS, SKKS, PKS) in the frequency domain.

The record keeps its raw horizontal spectra, the pre-arrival noise spectrum N_pre(f) and the
signal spectrum S(f), so that it can be re-weighted with any noise model (see noise.py).
"""
import numpy as np

D2R = np.pi / 180.0


def tukey(n, frac):
    w = np.ones(n)
    m = int(frac * n)
    if m > 0:
        r = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
        w[:m] = r
        w[-m:] = r[::-1]
    return w


def smooth(x, m):
    return np.convolve(np.pad(x, m // 2, mode='edge'), np.ones(m) / m, 'valid')


def split_operator(Un, Ue, w, phi, dt, sign):
    """Apply (sign=+1) or remove (sign=-1) splitting by a layer with fast axis phi (radians,
    clockwise from north) and delay dt (s).  Un, Ue: spectra; w: angular frequencies.
    phi and dt broadcast against the spectra, so grids can be evaluated in one call."""
    c, s = np.cos(phi), np.sin(phi)
    f = c * Un + s * Ue
    sl = -s * Un + c * Ue
    ph = np.exp(sign * 0.5j * w * dt)
    f = f * ph
    sl = sl * np.conj(ph)
    return c * f - s * sl, s * f + c * sl


class Record:
    """A windowed record.

    north, east : horizontal traces in the analysis window (true north / east, filtered)
    delta       : sample interval (s)
    baz         : backazimuth (deg)
    noise       : (north, east) pre-arrival noise, filtered like the data, ideally several
                  window lengths long
    pol         : initial polarisation (deg); default baz (radial, as for SKS, SKKS, PKS)
    event_id    : records of the same earthquake share noise and are grouped in tests
    phase       : label, e.g. 'SKS'
    dist        : epicentral distance (deg); only needed for the replicate check
    """

    def __init__(self, north, east, delta, baz, noise, pol=None, event_id=None, phase='',
                 taper=0.1, power_frac=0.999, s_thresh=4.0, fmin=None, fmax=None, dist=None):
        n = np.asarray(north, float)
        e = np.asarray(east, float)
        if n.size != e.size:
            raise ValueError('north and east must have the same length')
        self.npts, self.delta = n.size, float(delta)
        self.baz = float(baz)
        self.pol = float(baz if pol is None else pol)
        self.event_id, self.phase = event_id, phase
        self.dist = None if dist is None else float(dist)
        self.win = tukey(self.npts, taper)
        self.npad = 2 * self.npts
        f = np.fft.rfftfreq(self.npad, delta)
        Fn, Fe = self._spec(n), self._spec(e)
        keep = f > 0
        if fmin is not None:
            keep &= f >= fmin
        if fmax is not None:
            keep &= f <= fmax
        pw = np.where(keep, np.abs(Fn) ** 2 + np.abs(Fe) ** 2, 0.0)
        cum = np.cumsum(pw) / pw.sum()
        keep &= np.arange(f.size) <= np.searchsorted(cum, power_frac)
        self.keep = keep
        self.w = 2 * np.pi * f[keep]
        self.Fn, self.Fe = Fn[keep], Fe[keep]
        Nf = self._noise_psd(noise)
        Nf = np.maximum(Nf, 1e-6 * Nf[keep].max())
        Sf = np.maximum(smooth(np.abs(Fn) ** 2 + np.abs(Fe) ** 2, 5) - (2 + s_thresh) * Nf, 0.0)
        self.N, self.S = Nf[keep], Sf[keep]
        self.Nfull = Nf
        self.c = self._correlation_factor(Nf)
        self.snr = float(np.sqrt(self.S.sum() / self.N.sum()))
        self._noise_check(noise)

    def _noise_check(self, noise):
        """Noise-only test window: the last window-length stretch of the noise sample (next to the
        phase) is predicted from the noise before it.  Stores its spectrum and that prediction, so
        that the spread of real noise about the prediction can be measured (noise.dispersion)."""
        self.nseg = None
        x = [np.asarray(c, float) for c in noise]
        if min(c.size for c in x) < 2 * self.npts:
            return
        seg = [c[-self.npts:] for c in x]
        rest = [c[:-self.npts] for c in x]
        Nr = self._noise_psd(rest)
        Nr = np.maximum(Nr, 1e-6 * Nr[self.keep].max())
        self.nseg = sum(np.abs(self._spec(c)) ** 2 for c in seg)[self.keep]   # both components
        self.Nrest = Nr[self.keep]
        self.Nrest_full = Nr

    # -- spectra --------------------------------------------------------------------------
    def _spec(self, x):
        return np.fft.rfft((x - x.mean()) * self.win, self.npad)

    def _noise_psd(self, noise):
        """Welch spectrum of the noise sample, in the same units as |spectrum|^2 of the window
        (one horizontal component)."""
        P = []
        for x in noise:
            x = np.asarray(x, float)
            if x.size >= self.npts:
                for i in range(0, x.size - self.npts + 1, max(self.npts // 2, 1)):
                    P.append(np.abs(self._spec(x[i:i + self.npts])) ** 2)
            elif x.size >= self.npts // 4:
                w = tukey(x.size, 0.25)
                X = np.fft.rfft((x - x.mean()) * w, self.npad)
                P.append(np.abs(X) ** 2 * np.sum(self.win ** 2) / np.sum(w ** 2))
        if not P:
            raise ValueError('noise sample too short (needs >= 1/4 of the window)')
        return smooth(np.mean(P, axis=0), 5)

    def _correlation_factor(self, psd, nmc=500, seed=12345):
        """Neighbouring frequencies are correlated (taper, zero padding).  Returns c such that
        c * sum(|noise spectrum|^2 / psd) over the kept frequencies has variance equal to its
        mean, as for independent complex samples.  Found by simulation."""
        rng = np.random.default_rng(seed)
        L = 2 * self.npad
        amp = np.sqrt(np.interp(np.fft.rfftfreq(L), np.fft.rfftfreq(self.npad), psd))
        Z = (rng.standard_normal((nmc, amp.size)) + 1j * rng.standard_normal((nmc, amp.size))) * amp
        x = np.fft.irfft(Z, L, axis=1)[:, :self.npts]
        X = np.fft.rfft((x - x.mean(axis=1, keepdims=True)) * self.win, self.npad, axis=1)[:, self.keep]
        Q = np.sum(np.abs(X) ** 2 / psd[self.keep], axis=1)
        Q *= self.keep.sum() / Q.mean()
        return float(Q.mean() / Q.var())

    # -- splitting ------------------------------------------------------------------------
    def transverse(self, layers, weights=None):
        """Transverse spectrum after removing `layers` [(phi_rad, dt), ...] (top layer first).
        With `weights` (from noise.NoiseModel.weights) the spectrum is noise-whitened."""
        Un, Ue = self.Fn, self.Fe
        if weights is not None:
            Un, Ue = Un * weights, Ue * weights
        for phi, dt in layers:
            Un, Ue = split_operator(Un, Ue, self.w, phi, dt, -1)
        p = self.pol * D2R
        return -np.sin(p) * Un + np.cos(p) * Ue
