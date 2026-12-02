"""Instance data for the MLS travel-minimising scheduling problem.

MLS5  : exact distance matrix (miles) from Birge (2004), Appendix Table 1.
MLS6+ : great-circle (haversine) distances in miles between city-centre
        coordinates of MLS cities. MLS5 cities are listed first so that the
        smaller instances are nested in the larger ones.
"""
import math

# Birge (2004), Appendix, Table 1 (miles)
PAPER_TEAMS = ["Dallas", "Denver", "Kansas City", "Los Angeles", "San Jose"]
PAPER_DIST = [
    [0, 662, 453, 1240, 1452],
    [662, 0, 558, 831, 930],
    [453, 558, 0, 1357, 1486],
    [1240, 831, 1357, 0, 306],
    [1452, 930, 1486, 306, 0],
]

# Birge (2004), Appendix, Table 2: sample schedule. Entry = city (1-based,
# alphabetical) where the team is on each of the 10 game days.
PAPER_SAMPLE_LOCATIONS = [
    [1, 1, 5, 1, 3, 2, 1, 1, 4, 1],  # Dallas
    [1, 3, 2, 2, 2, 2, 2, 4, 2, 5],  # Denver
    [4, 3, 3, 5, 3, 3, 2, 3, 3, 1],  # Kansas City
    [4, 4, 2, 1, 4, 3, 5, 4, 4, 4],  # Los Angeles
    [5, 4, 5, 5, 2, 5, 5, 1, 3, 5],  # San Jose
]
PAPER_SAMPLE_TOTAL = 31705

# City-centre coordinates (latitude, longitude) in decimal degrees.
CITY_COORDS = {
    "Dallas": (32.7767, -96.7970),
    "Denver": (39.7392, -104.9903),
    "Kansas City": (39.0997, -94.5786),
    "Los Angeles": (34.0522, -118.2437),
    "San Jose": (37.3382, -121.8863),
    "Houston": (29.7604, -95.3698),
    "Salt Lake City": (40.7608, -111.8910),
    "Seattle": (47.6062, -122.3321),
    "Portland": (45.5152, -122.6784),
    "Vancouver": (49.2827, -123.1207),
}
CITY_ORDER = list(CITY_COORDS)


def haversine_miles(a, b):
    r = 3958.8  # mean Earth radius in miles
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dphi = p2 - p1
    dlmb = math.radians(lo2 - lo1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def instance(name):
    """Return (team names, integer distance matrix in miles)."""
    if name == "MLS5":
        return list(PAPER_TEAMS), [row[:] for row in PAPER_DIST]
    n = int(name.replace("MLS", ""))
    teams = CITY_ORDER[:n]
    dist = [[round(haversine_miles(CITY_COORDS[a], CITY_COORDS[b])) for b in teams] for a in teams]
    return teams, dist


INSTANCES = ["MLS5", "MLS6", "MLS8", "MLS10"]
