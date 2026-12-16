"""Reference implementations of the classical error analysis, for comparison.

Silver & Chan (1991, SC91) transverse-energy method for a phase of known polarisation (SKS),
with the three published variants of the degrees-of-freedom estimate (Walsh et al. 2013, WAS13):

    nu_hat = 2 (2 E2^2 / E4 - 1)                                   WAS13 eq. (31), SC91 (A12)
    E2 = sum_{i=0..n} a_i |Psi_i|^2,  a_0 = a_n = 1/2, else 1        WAS13 eq. (25)
    E4 = sum_{i=1..n-1} c |Psi_i|^4 + d (|Psi_0|^4 + |Psi_n|^4)
         'walsh'    c = 4/3, d = 1/3                                 WAS13 eq. (27)
         'sc_paper' c = 1,   d = 1/3                                 SC91 (A10) = WAS13 eq. (28)
         'sc_code'  c = 1,   d = 1/2                                 SC code, SplitLab, MFAST<2 (eq. 33)

Psi is the discrete Fourier transform of the corrected transverse trace in the window,
i = 0..n the one-sided frequencies.  The 100(1-alpha)% region is
    E(phi, dt) <= E_min [1 + k/(nu - k) F_{k, nu-k}(1-alpha)],  k = 2      SC91 eq. (16)

Wolfe & Silver (1998, WS98) station stack: sum of E_i / E_i,min with nu = sum nu_i.
"""
import numpy as np
from scipy.stats import f as fdist
from .record import D2R, split_operator

E4_COEF = {'walsh': (4.0 / 3.0, 1.0 / 3.0), 'sc_paper': (1.0, 1.0 / 3.0), 'sc_code': (1.0, 0.5)}


def nu_hat(x, variant='walsh'):
    """Degrees of freedom of the energy of trace x by SC91/WAS13."""
    A = np.abs(np.fft.rfft(np.asarray(x, float)))
    c, d = E4_COEF[variant]
    E2 = np.sum(A ** 2) - 0.5 * (A[0] ** 2 + A[-1] ** 2)
    E4 = c * np.sum(A[1:-1] ** 4) + d * (A[0] ** 4 + A[-1] ** 4)
    return float(2 * (2 * E2 ** 2 / E4 - 1))


def f_factor(nu, k=2, level=0.95):
    nu = max(nu, k + 1.0)
    return 1.0 + k / (nu - k) * fdist.ppf(level, k, nu - k)


class SCRecord:
    """Raw (unweighted) record for the SC91 transverse-energy method."""

    def __init__(self, north, east, delta, pol):
        self.n, self.e = np.asarray(north, float), np.asarray(east, float)
        self.npts, self.delta, self.pol = self.n.size, float(delta), float(pol)
        self.npad = 2 * self.npts
        self.w = 2 * np.pi * np.fft.rfftfreq(self.npad, delta)
        self.Fn = np.fft.rfft(self.n - self.n.mean(), self.npad)
        self.Fe = np.fft.rfft(self.e - self.e.mean(), self.npad)
        # one-sided Parseval weights for the padded series
        self.pw = np.full(self.w.size, 2.0)
        self.pw[0] = 1.0
        if self.npad % 2 == 0:
            self.pw[-1] = 1.0

    def _T(self, phi_deg, dt):
        Un, Ue = split_operator(self.Fn, self.Fe, self.w, phi_deg * D2R, dt, -1)
        p = self.pol * D2R
        return -np.sin(p) * Un + np.cos(p) * Ue

    def energy(self, phi_deg, dt):
        """Transverse energy after correction (phi, dt broadcast, shape (..., 1))."""
        T = self._T(phi_deg, dt)
        return np.sum(self.pw * (T.real ** 2 + T.imag ** 2), axis=-1) / self.npad

    def corrected_transverse(self, phi_deg, dt):
        return np.fft.irfft(self._T(phi_deg, dt), self.npad)[:self.npts]


class SCSurface:
    def __init__(self, phi, dt, E):
        self.phi, self.dt, self.E = phi, dt, E

    @property
    def imin(self):
        return np.unravel_index(np.argmin(self.E), self.E.shape)

    @property
    def best(self):
        i, j = self.imin
        return float(self.phi[i]), float(self.dt[j])


def sc_surface(rec, phi, dt):
    P, T = np.meshgrid(phi, dt, indexing='ij')
    E = rec.energy(P.reshape(-1, 1), T.reshape(-1, 1)).reshape(P.shape)
    return SCSurface(phi, dt, E)


def sc_record(rec, phi, dt, level=0.95):
    """SC91 analysis of one record.  Returns surface, best fit and nu for each variant."""
    s = sc_surface(rec, phi, dt)
    b = s.best
    x = rec.corrected_transverse(*b)
    nus = {v: nu_hat(x, v) for v in E4_COEF}
    return s, nus


def sc_inside(rec, s, nu, phi_true, dt_true, level=0.95):
    """Is (phi_true, dt_true) inside the SC91 region?"""
    e = float(rec.energy(np.array([[phi_true]]), np.array([[dt_true]]))[0])
    return e <= s.E.min() * f_factor(nu, 2, level)


def ws98_stack(surfaces, nus, level=0.95):
    """Wolfe & Silver (1998): sum of normalised surfaces; returns (stack, threshold)."""
    S = sum(s.E / s.E.min() for s in surfaces)
    return S, S.min() * f_factor(sum(nus), 2, level)
