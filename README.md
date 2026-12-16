# calsplit

Shear-wave splitting of core phases (SKS, SKKS, PKS) with tested uncertainties.

Version 0.1.0. Accompanies a methods paper in preparation by D. L. Schutt.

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
flexible fit (one layer per backazimuth bin). With this noise the weighted transverse energy is a
log-likelihood with a known scale, giving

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
from calsplit import estimate_by_phase, surface, station_region
from calsplit.synthetic import make_record

rng = np.random.default_rng(0)
recs = [make_record([(40.0, 1.0)], baz, rng, noise=0.02, eps=0.1, beta=0.4, event_id=k,
                    amp=np.exp(rng.uniform(-1, 1)))
        for k, baz in enumerate(np.arange(5, 360, 10.0))]
model = estimate_by_phase(recs)
one = surface(max(recs, key=lambda r: r.snr), model)
print(one.best, one.intervals())
avg = station_region(recs, model)            # resamples 20-degree groups of backazimuth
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

## Tests
    pip install -e .[test]
    pytest -m "not slow"

`simulations/` has the synthetic coverage and degrees-of-freedom tests.

## Licence
MIT. See `LICENSE`.
