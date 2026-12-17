# Instructions

## 1. Install
Python 3.9 or later, with NumPy and SciPy. ObsPy is needed only to read real data.

    pip install git+https://github.com/Derek-Schutt/calsplit
    pip install obspy

## 2. Choose the data
- **Phases:** SKS, SKKS and PKS. Their polarisation before splitting is radial, which the method assumes.
  For another phase give its polarisation with `pol=`, and check the results with care, because the
  package was tested on core phases only.
- **Window:** 8 s before to 14 s after the pulse. Avoid records in which another phase arrives within 15 s.
- **Frequency band:** 0.05-0.5 Hz. The growth of signal-generated noise with frequency (`beta` = 0.5) was
  measured in this band. Check it (step 7) if you use a different one.
- **Noise before the arrival:** 175 s is the default. It must be at least a quarter of the window, and several
  windows are better. It must be filtered in the same way as the data.
- **Signal-to-noise ratio:** the paper keeps records with `peak_snr` of at least 6. `rec.peak_snr` (from
  `record_from_stream`) is the radial peak divided by the noise rms. `rec.snr` is a different measure,
  based on the total power in the window, and is usually smaller.
- **Number of records:** the noise model needs at least 15 records per phase to be fitted separately for that phase.
  Phases with fewer use a fit to all the phases together.
- **Orientation:** rotate the records to north and east with the station metadata. Sensors are often a few degrees
  off and sometimes more than 10. By default the package allows for this (see step 5). Measuring the direction is
  better, for example from the polarisation of Rayleigh waves. The splitting data alone cannot tell you the direction reliably.

## 3. Make the records
With ObsPy:
```python
from calsplit import record_from_stream
rec = record_from_stream(st, arrival, baz, event_id='2016-04-13', phase='SKS', dist=dist)
```
`st` has one north and one east trace, `arrival` is the predicted time, and `baz` and `dist` are in degrees.

With arrays that you have already filtered and cut:
```python
from calsplit import Record
rec = Record(north, east, delta, baz, (noise_north, noise_east), event_id='2016-04-13', phase='SKS', dist=dist)
```
Give all the records of one earthquake the same `event_id`.

## 4. Analyse a station
| Step | Call | Result |
|---|---|---|
| Fit the noise | `model = estimate_by_phase(recs)` | `a` scales the noise before the arrival and `eps` is the signal-generated fraction at 0.15 Hz |
| One record | `s = surface(rec, model)` | `s.best`, `s.region()` (95% region on the grid), `s.intervals()` |
| No splitting? | `null_check(rec, model)` | statistic and p. A small p means that splitting is detected |
| Station average | `r = station_region(recs, model)` | `r['best']`, `r['cov']`; `in_station_region(r, phi, dt)` |
| Is one layer enough? | `two_vs_one(recs, model)` | `p_t` below 0.05 means that it is not |
| Do two flat layers explain it? | `two_vs_one(recs, model, groups=bins)` with `bins = [int(r.baz // 20) for r in recs]` | `p_t` below 0.05 supports two layers |

Angles are in degrees clockwise from north, and delay times are in seconds. Layers are listed from the top down.

## 5. Say what you know about the sensor
`station_region` and `two_vs_one` take `sensor=`, and fit one sensor angle for the station.

| You know | Use |
|---|---|
| nothing beyond the metadata | nothing, or `Sensor()`. Half of sensors are assumed to be within 3 degrees and 9% to be off by more than 10 |
| that errors are larger in this network | `Sensor(scale=8)` |
| the direction, from a measurement | `Sensor(theta, sd)`, with `theta` the angle to add to the metadata azimuth (clockwise) and `sd` its standard error |
| that the direction is exact | `Sensor(0, 0)` |

Use a realistic `sd`. Rayleigh-wave measurements are seldom better than 1.5 degrees. If a direction is taken as exact when it is
off by only a few degrees, a station with one layer will often appear to have two. If the direction changed
with time, rotate the records of each period first and then use `Sensor(0, sd)`.

Single records (`surface`) do not include the sensor error, because it is the same for all records of a station. Add it when you
compare stations or use a single record alone. `station_surface(recs, model, sensor)` does so for any list of records, including a list of one.

## 6. Read the results
- **Intervals of the fast direction can pass through 0 = 180.** `[148, 6]` means from 148 through 180 to 6.
  An interval such as `[2, 0]` covers all directions, so the direction is not resolved.
- **Near-null records** have regions that reach `dt` = 0 or the largest `dt` in the grid. This is correct, and
  such records still contribute to the station average.
- **`a` and `eps` trade off.** When the signals are strong, `a` is poorly determined and can be well above 1.
  The total noise is what matters.
- **Station averages:** `station_region` resamples groups of 20 degrees of backazimuth. It needs at least 4 groups, and with
  few groups the region is wide. In synthetic tests with the sensor uncertainty included these regions missed the truth at 2-8% of stations
  (5% is the target). Do not use the region of
  `station_average`, which assumes that all records share the same splitting and is usually much too small.
- **The two tests for layers** are meant to be read together:

| Leaving out earthquakes | Leaving out directions | Meaning |
|---|---|---|
| p above 0.05 | p above 0.05 | One layer is adequate for these data |
| p below 0.05 | p above 0.05 | Splitting varies with direction, but two flat layers are not supported. Do not interpret the two-layer parameters alone |
| p below 0.05 | p below 0.05 | Two flat layers are supported |

  The second test is strict. In synthetic tests it found about half of the true two-layer stations. Neither test
  excludes a model that was not tried, such as a dipping layer.

## 7. Check the error bars on your own data
If your earthquakes cluster, compare pairs that are within 3 degrees of each other in backazimuth and distance. About 5% of
them should differ at the 5% level. See "Optional: check the error bars" in the README. The check needs at least 200
pairs, and `dist=` must be set for every record. It cannot see an error that neighbouring earthquakes share.

## Time and memory
A station with 36 records takes a few seconds. The two-layer test with 150 records takes several minutes
and about 1 GB of memory. Set `step2=(10.0, 0.25)` in `two_vs_one` for a quicker look with a coarser starting grid.
`sensor=Sensor(0, 0)` is about twice as fast, at the cost described in step 5.

## Common errors
- `need exactly one N trace without gaps`: the data have a gap, or are not rotated to north and east.
- `the stream is too short`: request from 300 s before to 120 s after the arrival.
- `only 3 groups; at least 4 are needed`: the earthquakes come from too few directions for a station uncertainty.
