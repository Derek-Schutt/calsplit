# Tutorial

There are two parts. The first uses synthetic records whose answer is known and needs no data. The second downloads SKS
records from a real station. Run both from the top folder of the repository. They should take well under a minute and
a few minutes.

## Part 1: a synthetic station

    python examples/tutorial_synthetic.py

The script makes 36 earthquakes, one every 10 degrees of backazimuth, with noise before the arrival and with
signal-generated noise. It first uses one layer and then two. The output is

```
One layer, truth phi = 40, dt = 1.0: 36 records
  noise, SKS: a = 2.26, eps = 0.12
  strongest record (baz 15): phi = 38 (28, 58), dt = 1.14 (0.64, 1.78), null test p = 3.1e-11
  station average: phi = 39, dt = 1.03, size of uncertainty = 0.04 s
  two layers against one: p = 0.89 leaving out earthquakes, p = 0.96 leaving out directions
  best two layers (top first): 131.25, 0.43, 39.78, 1.45
  truth inside the 95% region of the station average: True
Two layers, truth (top) phi = 20, dt = 0.8 and (bottom) phi = 80, dt = 1.0: 36 records
  noise, SKS: a = 2.13, eps = 0.14
  strongest record (baz 235): phi = 154 (148, 6), dt = 1.56 (0.32, 2.5), null test p = 0.0011
  station average: phi = 51, dt = 0.86, size of uncertainty = 0.08 s
  two layers against one: p = 4.2e-07 leaving out earthquakes, p = 8.7e-06 leaving out directions
  best two layers (top first): 8.72, 0.77, 73.16, 1.19
```

Reading it from the top:

1. **Noise.** The signal-generated fraction that was put in is 0.15, and the fit finds 0.12 and 0.14. `a` is above the
   true value of 1 because the signals are strong and say little about the noise before the arrival.
2. **Strongest record.** With one layer, the 95% range of both parameters includes the truth (40 degrees, 1.0 s). The range
   is wide even though this is the strongest record, because its error comes mostly from the signal itself.
3. **Station average.** For one layer it is close to the truth, with a much smaller uncertainty. For two layers it is a single
   pair of numbers that describes neither layer, and nothing in it warns you. That is why the next step is needed.
4. **Two layers against one.** For the one-layer station both p values are large, so one layer is enough. The "best two layers"
   are then meaningless. For the two-layer station both are very small, and the fitted layers are within about 12 degrees and
   0.2 s of the truth.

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
  2016-07-29  baz   296  snr  58.0  phi   108 [2, 0]  dt 0.44 [0.00, 2.50]
  2015-06-23  baz   306  snr  42.6  phi   144 [132, 10]  dt 0.38 [0.14, 0.78]
  2016-08-04  baz   303  snr  42.6  phi   140 [132, 158]  dt 0.50 [0.26, 0.80]
  2016-04-13  baz   338  snr  35.8  phi    44 [36, 52]  dt 0.74 [0.54, 0.98]
  2015-05-30  baz   306  snr  27.5  phi   138 [126, 32]  dt 0.52 [0.04, 2.00]
10 groups of 20 degrees of backazimuth
station average: phi = 42, dt = 0.76, size of uncertainty = 0.28 s
two layers against one: p = 0.888 leaving out earthquakes, p = 0.963 leaving out directions
```

What to notice:

- **The strongest record does not resolve the splitting.** Its range covers all directions and every delay time, so it is close to a
  null. A high signal-to-noise ratio does not guarantee a useful measurement.
- **The strong records differ.** Three of them, from backazimuths near 305, prefer directions near 140, and one from 338
  prefers 44. The station average follows the whole set of records, and its uncertainty (0.28 s) reflects the scatter between directions.
- **Both tests prefer one layer.** This says that two flat layers do not predict these data better. It does not prove
  that the structure is simple.

For another station:

    python examples/tutorial_station.py NETWORK STATION 2010-01-01 2020-01-01

The script assumes location code `00` and `BH` channels, so edit those lines if your station differs.

## Your own data
Copy `examples/tutorial_station.py` and replace the download with your own files. The only call that matters is
`record_from_stream`, or `Record` if your traces are already filtered and cut. `docs/INSTRUCTIONS.md` lists every step and how to
read the results.
