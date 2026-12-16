"""Tutorial part 2: SKS at a real station, downloaded with ObsPy.  See docs/TUTORIAL.md.
    python tutorial_station.py [NETWORK STATION START END]      (default IU ANMO 2012-01-01 2018-01-01)"""
import sys
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel
from calsplit import record_from_stream, estimate_by_phase, surface, station_region, two_vs_one

net, sta, t1, t2 = sys.argv[1:5] if len(sys.argv) > 4 else ('IU', 'ANMO', '2012-01-01', '2018-01-01')
client, catalogue, taup = Client('EARTHSCOPE'), Client('USGS'), TauPyModel('iasp91')
inv = client.get_stations(network=net, station=sta, location='00', channel='BH?', level='response', starttime=UTCDateTime(t1), endtime=UTCDateTime(t2))
la, lo = inv[0][0].latitude, inv[0][0].longitude
events = catalogue.get_events(starttime=UTCDateTime(t1), endtime=UTCDateTime(t2), minmagnitude=6.3, latitude=la, longitude=lo, minradius=88, maxradius=130, orderby='time-asc')
recs = []
for ev in events:
    o = ev.preferred_origin() or ev.origins[0]
    dist = locations2degrees(la, lo, o.latitude, o.longitude); baz = gps2dist_azimuth(la, lo, o.latitude, o.longitude)[1]
    arr = {}
    for a in taup.get_travel_times(max(o.depth, 0) / 1000.0, dist, phase_list=['SKS', 'SKKS', 'SKiKS', 'S', 'Sdiff', 'ScS', 'PS', 'SP']):
        arr.setdefault(a.name, a.time)
    if 'SKS' not in arr or any(abs(t - arr['SKS']) < 15 for k, t in arr.items() if k != 'SKS'):
        continue                                        # another phase falls in or near the window
    t = o.time + arr['SKS']
    try:
        st = client.get_waveforms(net, sta, '00', 'BH?', t - 300, t + 120)
        st.merge(); st.remove_sensitivity(inv); st.rotate('->ZNE', inventory=inv)
        rec = record_from_stream(st, t, baz, event_id=str(o.time), phase='SKS', dist=dist)
    except Exception as err:
        print('skipped', o.time.date, str(err).split('\n')[0][:70]); continue
    if rec.peak_snr >= 6:
        recs.append(rec)
print(f'{net}.{sta}: {len(recs)} of {len(events)} earthquakes kept (signal-to-noise ratio at least 6)')
model = estimate_by_phase(recs)
for r in sorted(recs, key=lambda r: -r.peak_snr)[:5]:
    s = surface(r, model); iv = s.intervals()
    print(f'  {r.event_id[:10]}  baz {r.baz:5.0f}  snr {r.peak_snr:5.1f}  phi {s.best[0]:5.0f} [{iv["phi"][0]:.0f}, {iv["phi"][1]:.0f}]  dt {s.best[1]:.2f} [{iv["dt"][0]:.2f}, {iv["dt"][1]:.2f}]')
bins = [int(r.baz // 20) for r in recs]
print(f'{len(set(bins))} groups of 20 degrees of backazimuth')
if len(set(bins)) >= 5:
    a = station_region(recs, model)
    print(f'station average: phi = {a["best"][0]:.0f}, dt = {a["best"][1]:.2f}, size of uncertainty = {np.trace(a["cov"]) ** 0.5:.2f} s')
    print(f'two layers against one: p = {two_vs_one(recs, model)["p_t"]:.3f} leaving out earthquakes, '
          f'p = {two_vs_one(recs, model, groups=bins)["p_t"]:.3f} leaving out directions')
