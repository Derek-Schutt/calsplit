"""Uncertainty of the sensor direction.

A sensor turned by theta (deg, clockwise) from the direction in its metadata puts the same leakage on the
transverse component of every record of the station, which can look like splitting or like a second layer.
theta is treated as an unknown of the station with a prior, and the likelihood is maximised over it.

    Sensor()                 direction not checked: Student t (3 d.o.f.), scale 4 deg.  About 7-9% of sensors are then
                             off by more than 10 deg, as found for stations measured with Rayleigh waves.
    Sensor(theta, sd)        direction measured: correction theta to ADD to the metadata azimuth, with its
                             standard error sd (deg), Gaussian.
    Sensor(0, 0)             direction exact (no uncertainty).
"""
import numpy as np

SCALE, DOF = 4.0, 3.0


class Sensor:
    def __init__(self, theta=0.0, sd=None, scale=SCALE, dof=DOF):
        self.theta, self.sd, self.scale, self.dof = float(theta), sd, float(scale), float(dof)
        if sd is not None and sd < 0:
            raise ValueError('sd must not be negative')

    @property
    def exact(self):
        return self.sd == 0

    def penalty(self, theta):
        """Minus log prior (zero at the stated direction)."""
        x = np.asarray(theta, float) - self.theta
        if self.sd is None:
            return 0.5 * (self.dof + 1) * np.log1p(x ** 2 / (self.dof * self.scale ** 2))
        if self.sd == 0:
            return np.where(np.abs(x) < 1e-9, 0.0, np.inf)
        return 0.5 * (x / self.sd) ** 2

    def grid(self, step=1.0):
        """Angles worth trying (penalty up to 8)."""
        if self.exact:
            return np.array([self.theta])
        h = np.arange(0, 90 + step, step) if self.sd is None else np.arange(0, 4.0 * self.sd + step, min(step, max(self.sd, 0.05)))
        h = h[self.penalty(self.theta + h) <= 8.0]
        return self.theta + np.r_[-h[:0:-1], h]

    def __repr__(self):
        return (f'Sensor(unknown, t{self.dof:.0f} scale {self.scale:g} deg)' if self.sd is None else f'Sensor({self.theta:+.1f} +/- {self.sd:.1f} deg)')


def rotate(rec, theta):
    """A copy of the record with the metadata azimuths corrected by theta (deg, clockwise): the trace called
    north really points theta east of north."""
    import copy
    t = np.radians(theta)
    r = copy.copy(rec)
    r.Fn = np.cos(t) * rec.Fn - np.sin(t) * rec.Fe
    r.Fe = np.sin(t) * rec.Fn + np.cos(t) * rec.Fe
    return r
