"""Stadium coordinates (lat, lon), used for travel distance and weather forecasts."""
from math import asin, cos, radians, sin, sqrt
from zoneinfo import ZoneInfo

COORDS = {
    "ATL00": (33.758, -84.401), "ATL97": (33.755, -84.401), "BAL00": (39.278, -76.623),
    "BOS00": (42.091, -71.264), "BOS99": (42.093, -71.267), "BRG00": (30.412, -91.184),
    "BUF00": (42.774, -78.787), "BUF01": (43.641, -79.389), "CAR00": (35.226, -80.853),
    "CHI98": (41.862, -87.617), "CHI99": (40.099, -88.236), "CIN00": (39.095, -84.516),
    "CIN99": (39.098, -84.507), "CLE00": (41.506, -81.700), "DAL00": (32.748, -97.093),
    "DAL99": (32.840, -96.911), "DEN00": (39.744, -105.020), "DEN99": (39.746, -105.022),
    "DET00": (42.340, -83.046), "DET99": (42.646, -83.255), "FRA00": (50.069, 8.645),
    "GER00": (48.219, 11.625), "MUN01": (48.219, 11.625), "GNB00": (44.501, -88.062),
    "HOU00": (29.685, -95.411), "IND00": (39.760, -86.164), "IND99": (39.764, -86.163),
    "JAX00": (30.324, -81.637), "KAN00": (39.049, -94.484), "LAX01": (33.953, -118.339),
    "LAX97": (33.864, -118.261), "LAX99": (34.014, -118.288), "LON00": (51.556, -0.280),
    "LON01": (51.456, -0.341), "LON02": (51.604, -0.066), "MAD01": (40.453, -3.688),
    "MEL00": (-37.820, 144.983), "MEX00": (19.303, -99.150), "MIA00": (25.958, -80.239),
    "MIN00": (44.974, -93.258), "MIN01": (44.974, -93.258), "MIN98": (44.976, -93.225),
    "NAS00": (36.166, -86.771), "NOR00": (29.951, -90.081), "NYC00": (40.812, -74.077),
    "NYC01": (40.813, -74.074), "OAK00": (37.752, -122.201), "PAR00": (48.924, 2.360),
    "PHI00": (39.901, -75.168), "PHI99": (39.907, -75.171), "PHO00": (33.528, -112.263),
    "PHO99": (33.426, -111.933), "PIT00": (40.447, -80.016), "PIT99": (40.447, -80.013),
    "RIO00": (-22.912, -43.230), "SAN00": (29.417, -98.479), "SAO00": (-23.545, -46.474),
    "SDG00": (32.783, -117.120), "SEA00": (47.595, -122.332), "SEA98": (47.595, -122.332),
    "SEA99": (47.650, -122.302), "SFO00": (37.714, -122.386), "SFO01": (37.403, -121.970),
    "STL00": (38.633, -90.188), "TAM00": (27.976, -82.503), "VEG00": (36.091, -115.184),
    "WAS00": (38.908, -76.864),
}


def stadium_key(stadium_id, stadium_name=""):
    """The feed occasionally files a London game under the home club's own stadium id."""
    if "Tottenham" in str(stadium_name):
        return "LON02"
    return stadium_id


def miles(a, b):
    if a not in COORDS or b not in COORDS:
        return 0.0
    (la1, lo1), (la2, lo2) = COORDS[a], COORDS[b]
    la1, lo1, la2, lo2 = map(radians, (la1, lo1, la2, lo2))
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 3959 * 2 * asin(sqrt(h))


def hours_east(origin, dest):
    """Approximate time-zone shift from longitude; positive means travelling east."""
    if origin not in COORDS or dest not in COORDS:
        return 0.0
    d = (COORDS[dest][1] - COORDS[origin][1]) / 15
    return (d + 12) % 24 - 12


# Real time zones, shown on the page. See experiments/ for why they are not extra model inputs.
E, C, M, P = "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"
ZONE = {**dict.fromkeys("ATL00 ATL97 BAL00 BOS00 BOS99 BUF00 BUF01 CAR00 CIN00 CIN99 CLE00 DET00 DET99 JAX00 MIA00 NYC00 NYC01 PHI00 PHI99 PIT00 PIT99 TAM00 WAS00".split(), E),
        **dict.fromkeys("BRG00 CHI98 CHI99 DAL00 DAL99 GNB00 HOU00 KAN00 MIN00 MIN01 MIN98 NAS00 NOR00 SAN00 STL00".split(), C),
        **dict.fromkeys(["DEN00", "DEN99"], M), **dict.fromkeys(["PHO00", "PHO99"], "America/Phoenix"),
        **dict.fromkeys("LAX01 LAX97 LAX99 OAK00 SDG00 SEA00 SEA98 SEA99 SFO00 SFO01 VEG00".split(), P),
        "IND00": "America/Indiana/Indianapolis", "IND99": "America/Indiana/Indianapolis",
        **dict.fromkeys(["FRA00", "GER00", "MUN01"], "Europe/Berlin"), **dict.fromkeys(["LON00", "LON01", "LON02"], "Europe/London"),
        "MAD01": "Europe/Madrid", "PAR00": "Europe/Paris", "MEL00": "Australia/Melbourne", "MEX00": "America/Mexico_City",
        "RIO00": "America/Sao_Paulo", "SAO00": "America/Sao_Paulo"}


def offset(stad, when):
    return when.astimezone(ZoneInfo(ZONE[stad])).utcoffset().total_seconds() / 3600


def shift(frm, to, when):
    """Clock hours gained (+, travelling east) or lost, by the shorter way round."""
    return (offset(to, when) - offset(frm, when) + 12) % 24 - 12
