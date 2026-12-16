"""calsplit: shear-wave splitting of core phases (SKS, SKKS, PKS) with tested uncertainties.

    from calsplit import Record, estimate_by_phase, surface, station_region, two_vs_one

See README.md for the method and an example.
"""
from .record import Record
from .noise import NoiseModel, PhaseNoise, estimate as estimate_noise, estimate_by_phase, fit as fit_noise, dispersion, use_station_shape, loglike
from .measure import Surface, surface, station_average, station_region, in_station_region, null_check, pair_consistency, two_vs_one, station_surface
from .sensor import Sensor
from .obspy_io import record_from_stream
from .replicates import replicate_pairs, replicate_check

__version__ = '0.2.0'
__all__ = ["Record", "record_from_stream", "NoiseModel", "PhaseNoise", "estimate_noise", "estimate_by_phase", "replicate_pairs", "replicate_check", "fit_noise", "dispersion", "use_station_shape", "loglike", 'Surface', 'surface', 'station_average', 'station_region', 'in_station_region',
           'null_check', 'pair_consistency', 'two_vs_one', 'station_surface', 'Sensor']
