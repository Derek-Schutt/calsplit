# calsplit

Shear-wave splitting of core phases (SKS, SKKS, PKS) with tested uncertainties.

Version 0.2.0. Accompanies a methods paper in preparation by D. L. Schutt.

## Install
    pip install git+https://github.com/Derek-Schutt/calsplit

- **Instructions:** [docs/INSTRUCTIONS.md](docs/INSTRUCTIONS.md)
- **Tutorial:** [docs/TUTORIAL.md](docs/TUTORIAL.md), with a synthetic station and a real one

## Why
Standard splitting error estimates take the noise from the pre-arrival window or from the
residual of the best fit, with an approximate number of degrees of freedom. Real records also
carry *signal-generated noise*: energy that arrives with the phase (scattering, small-scale
structure) and grows with the signal. Ignoring it makes error bars of strong records too small
and makes station averages and layer tests over-confident.

## Method
For each record the transverse noise spectrum is

    N_eff(f) = a * N_pre(f) + eps^2 * (f / f0)^(2 beta) * S(f)

with `N_pre` the pre-arrival noise spectrum, `S` the record's signal spectrum, `f0` = 0.15 Hz and
`beta` = 0.4. Small-scale structure affects short periods more than long ones, so the
signal-generated fraction grows with frequency; `beta` = 0 gives one fraction at all frequencies.
`a` and `eps` are estimated per station and per phase (`estimate_by_phase`) from the residual of a
flexible fit (one layer per backazimuth bin).

The noise level of a single record can differ from this. It is allowed to vary by about 30% in amplitude
(`level_nu` = 3, measured from the leftover energy of 63,000 records), which gives

    ln L = -(level_nu + M) * ln(1 + Q / level_nu)

with `Q` the weighted transverse energy and `M` the number of independent frequencies. `level_nu=np.inf` gives
the fixed level of version 0.1.0.

**The direction of the sensor** is uncertain too. A turned sensor puts the same leakage on every record, which can
look like a second layer. `station_region` and `two_vs_one` therefore fit one sensor angle per station, held to what is
known about it:

| Argument | Meaning |
|---|---|
| nothing | not checked. Half of sensors are assumed to be within 3 degrees and 9% to be off by more than 10 |
| `sensor=Sensor(theta, sd)` | measured. `theta` is the angle to add to the metadata azimuth, clockwise, and `sd` its standard error |
| `sensor=Sensor(0, 0)` | exact |

This gives

- per-record likelihood surfaces and confidence regions (`surface`),
- station averages with uncertainties from resampling groups of backazimuth (`station_region`;
  `station_average` gives the plain summed likelihood, whose region is usually too small),
- a cross-validation test of two layers against one (`two_vs_one`). Run it twice: leaving out earthquakes
  (default) asks whether one layer is enough; `groups=[int(r.baz // 20) for r in recs]` leaves out whole
  directions and asks whether two flat layers predict directions not used in the fit,
- an optional check of the error bars on replicate earthquakes (`replicate_pairs`, `replicate_check`).

## Example
```python
import numpy as np
from calsplit import estimate_by_phase, surface, station_region, Sensor
from calsplit.synthetic import make_record

rng = np.random.default_rng(0)
recs = [make_record([(40.0, 1.0)], baz, rng, noise=0.02, eps=0.1, beta=0.4, event_id=k,
                    amp=np.exp(rng.uniform(-1, 1)))
        for k, baz in enumerate(np.arange(5, 360, 10.0))]
model = estimate_by_phase(recs)
one = surface(max(recs, key=lambda r: r.snr), model)
print(one.best, one.intervals())
avg = station_region(recs, model)            # resamples 20-degree groups of backazimuth; direction not checked
# avg = station_region(recs, model, sensor=Sensor(2.5, 1.0))     # if the direction has been measured
print(model, avg)
```

## Optional: check the error bars
No calibration is needed. If your data set has earthquakes close to each other (within 3 degrees in
backazimuth and distance), you can check that 5% of such pairs differ at the 5% level:

```python
from calsplit import replicate_pairs, replicate_check
pairs = []
for sta, recs in stations.items():          # Record(..., dist=epicentral_distance)
    pairs += replicate_pairs(recs, estimate_by_phase(recs), station=sta)
check = replicate_check(pairs)              # percent, 95% interval and K for each phase
```

`K` multiplies all the noise (error bars change by about sqrt(K)). `apply` is True only if there are at
least 200 pairs and the interval excludes 5%. Then, and only then, use
`model.calibrated({phase: K})`. Do not carry K from one region to another.

## Changes
**0.2.0** The noise level varies between records (`level_nu`). The sensor direction has an uncertainty, which is on by
default in `station_region` and `two_vs_one` (`Sensor`), and `station_surface` is new. Results differ from 0.1.0. To reproduce
0.1.0 use `estimate_by_phase(recs, level_nu=np.inf)` and `sensor=Sensor(0, 0)`.

## Tests
    pip install -e .[test]
    pytest -m "not slow"

`simulations/` has the synthetic coverage and degrees-of-freedom tests.

## Licence
MIT. See `LICENSE`.
