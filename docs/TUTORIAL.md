# Tutorial

There are two parts. The first uses synthetic records whose answer is known and needs no data. The second downloads SKS
records from a real station. Run both from the top folder of the repository. They should take about a minute and
about five minutes.

## Part 1: a synthetic station

    python examples/tutorial_synthetic.py

The script makes 36 earthquakes, one every 10 degrees of backazimuth, with noise before the arrival and with
signal-generated noise. It first uses one layer and then two. The output is

```
One layer, truth phi = 40, dt = 1.0: 36 records
  noise, SKS: a = 2.26, eps = 0.12
  strongest record (baz 15): phi = 38 (30, 54), dt = 1.14 (0.72, 1.66), null test p = 3e-07
  station average: phi = 39, dt = 1.05, size of uncertainty = 0.04 s
  two layers against one: p = 0.53 leaving out earthquakes, p = 0.65 leaving out directions
  best two layers (top first): 179.97, 0.11, 41.66, 1.01
  truth inside the 95% region of the station average: True
Two layers, truth (top) phi = 20, dt = 0.8 and (bottom) phi = 80, dt = 1.0: 36 records
  noise, SKS: a = 2.13, eps = 0.14
  strongest record (baz 235): phi = 154 (148, 180), dt = 1.54 (0.36, 2.5), null test p = 0.0021
  station average: phi = 51, dt = 0.85, size of uncertainty = 0.06 s
  two layers against one: p = 6.8e-06 leaving out earthquakes, p = 1.2e-05 leaving out directions
  best two layers (top first): 6.71, 0.77, 71.93, 1.23
```

Reading it from the top:

1. **Noise.** The signal-generated fraction that was put in is 0.15, and the fit finds 0.12 and 0.14. `a` is above the
   true value of 1 because the signals are strong and say little about the noise before the arrival.
2. **Strongest record.** With one layer, the 95% range of both parameters includes the truth (40 degrees, 1.0 s). The range
   is wide even though this is the strongest record, because its error comes mostly from the signal itself.
3. **Station average.** For one layer it is close to the truth, with a much smaller uncertainty. For two layers it is a single
   pair of numbers that describes neither layer, and nothing in it warns you. That is why the next step is needed.
4. **Two layers against one.** For the one-layer station both p values are large, so one layer is enough. The "best two layers"
   are then meaningless. For the two-layer station both are very small, and the fitted layers are within about 14 degrees and
   0.3 s of the truth.
5. **Sensor direction.** Nothing was said about the sensor, so both tests allowed for a turned one (`Sensor()`).

**Try it:** change the two layers to fast directions that differ by 90 degrees, or use only 10 earthquakes from one side, and
see when the test stops finding the second layer.

## Part 2: a real station

    python examples/tutorial_station.py

This needs ObsPy and an internet connection. It uses station IU.ANMO (Albuquerque, New Mexico) and open data from EarthScope.
For each earthquake of magnitude 6.3 or more at 88-130 degrees it

1. predicts the arrival time of SKS and skips the record if another phase arrives within 15 s,
2. downloads the data, divides by the instrument gain and rotates to true north and east,
3. makes a `Record` with `record_from_stream`, and keeps it if `peak_snr` is at least 6.

It then fits the noise, measures the five strongest records, and analyses the station. When this was written the output was

```
IU.ANMO: 71 of 231 earthquakes kept (signal-to-noise ratio at least 6)
  2016-07-29  baz   296  snr  58.0  phi   110 [2, 0]  dt 0.52 [0.00, 2.50]
  2015-06-23  baz   306  snr  42.6  phi   144 [132, 14]  dt 0.38 [0.12, 0.80]
  2016-08-04  baz   303  snr  42.6  phi   140 [130, 162]  dt 0.50 [0.22, 0.84]
  2016-04-13  baz   338  snr  35.8  phi    44 [36, 52]  dt 0.76 [0.56, 1.00]
  2015-05-30  baz   306  snr  27.5  phi   138 [128, 30]  dt 0.52 [0.06, 1.78]
10 groups of 20 degrees of backazimuth
station average: phi = 43, dt = 0.80, size of uncertainty = 0.33 s
two layers against one: p = 0.066 leaving out earthquakes, p = 0.046 leaving out directions
```

What to notice:

- **The strongest record does not resolve the splitting.** Its range covers all directions and every delay time, so it is close to a
  null. A high signal-to-noise ratio does not guarantee a useful measurement.
- **The strong records differ.** Three of them, from backazimuths near 305, prefer directions near 140, and one from 338
  prefers 44. The station average follows the whole set of records, and its uncertainty (0.33 s) reflects the scatter between directions.
- **The two tests are on either side of 0.05, so this is a borderline case.** Two layers are not established here. The best pair has
  nearly perpendicular layers (44 and 137 degrees) whose delays partly cancel, so it is hard to tell from one layer. Such a result
  calls for more data or other evidence, and not for a two-layer interpretation. With a fixed noise level (`level_nu=np.inf`) the
  p values are 0.88 and 0.96, so the result also depends on how much weight is given to the few records that fit worst.

For another station:

    python examples/tutorial_station.py NETWORK STATION 2010-01-01 2020-01-01

The script assumes location code `00` and `BH` channels, so edit those lines if your station differs.

## Your own data
Copy `examples/tutorial_station.py` and replace the download with your own files. The only call that matters is
`record_from_stream`, or `Record` if your traces are already filtered and cut. `docs/INSTRUCTIONS.md` lists every step and how to
read the results.
