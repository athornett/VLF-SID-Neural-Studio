# LRO VLF SID analysis - shared constants and geometry  V1.4_251226
import numpy as np, datetime as dt, os

VERSION = "1.4"
RELEASE_DATE = "251226"
def tag(): return f"V{VERSION}_{RELEASE_DATE}"

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "data")
OUT = os.path.join(ROOT, "..", "out")
os.makedirs(DATA, exist_ok=True); os.makedirs(OUT, exist_ok=True)

RAW = r"D:/VLF_recordings"
UKRAA_DIR = RAW + "/UKRAA"
SSID_DIR = RAW + "/SuperSID"
LOOP_DIR = RAW + "/loop"

# Lichfield Radio Observatory, to the nearest degree: the exact position is not published (V1.4).  The difference moves the Sun's height
# by less than half a degree.  (The SuperSID's file headers have the wrong sign for the longitude: Lichfield lies west of Greenwich.)
RX = (53.0, -2.0)

# transmitters, keyed by our canonical name (lat, lon, kHz, callsign, country)
TX = {
    "HWU18.3":  (46.713,  1.245, 18.30, "HWU", "Rosnay, France"),
    "GQD19.6":  (54.912, -3.280, 19.60, "GQD", "Anthorn, UK"),
    "ICV20.27": (40.923,  9.731, 20.27, "ICV", "Tavolara, Italy"),
    "FTA20.9":  (48.545,  2.579, 20.90, "FTA", "Sainte-Assise, France"),
    "HWU21.75": (46.713,  1.245, 21.75, "HWU", "Rosnay, France"),
    "GQD22.1":  (54.731, -2.883, 22.10, "GQD", "Skelton, UK"),
    "DHO23.4":  (53.079,  7.615, 23.40, "DHO38", "Rhauderfehn/Ramsloh, Germany"),
    "NAA24.0":  (44.646,-67.281, 24.00, "NAA", "Cutler, Maine USA"),
    "TFK37.5":  (63.850,-22.467, 37.50, "NRK/TFK", "Grindavik, Iceland"),
}

# SuperSID station label -> canonical transmitter (by logged frequency)
SSID_MAP = {
    "ANTHORN": "GQD19.6", "GBZ": "GQD19.6", "CUTLER": "NAA24.0", "FFF": "NAA24.0",
    "RAMSLOH": "DHO23.4", "DHO": "DHO23.4", "DH038": "DHO23.4", "ROSNAY1": "HWU18.3",
    "ROSNAY2": "HWU21.75", "CCC": "HWU21.75", "SKELTON": "GQD22.1", "BBB": "FTA20.9",
    "NRK": "TFK37.5",
}
def ssid_canon(station, freq_hz=None):
    s = station.upper().strip()
    if s in SSID_MAP: return SSID_MAP[s]
    if freq_hz:
        f = float(freq_hz) / 1000
        best = min(TX, key=lambda k: abs(TX[k][2] - f))
        if abs(TX[best][2] - f) < 0.15: return best
    return None

def gc_dist_km(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    d = np.arccos(np.clip(np.sin(la1)*np.sin(la2)+np.cos(la1)*np.cos(la2)*np.cos(lo2-lo1), -1, 1))
    return 6371.0 * d

def gc_point(a, b, f):
    """point fraction f along great circle a->b (lat, lon deg)"""
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    d = np.arccos(np.clip(np.sin(la1)*np.sin(la2)+np.cos(la1)*np.cos(la2)*np.cos(lo2-lo1), -1, 1))
    if d < 1e-9: return a
    A = np.sin((1-f)*d)/np.sin(d); B = np.sin(f*d)/np.sin(d)
    x = A*np.cos(la1)*np.cos(lo1)+B*np.cos(la2)*np.cos(lo2)
    y = A*np.cos(la1)*np.sin(lo1)+B*np.cos(la2)*np.sin(lo2)
    z = A*np.sin(la1)+B*np.sin(la2)
    return np.degrees(np.arctan2(z, np.hypot(x, y))), np.degrees(np.arctan2(y, x))

def solar_zenith(t_unix, lat, lon):
    """solar zenith angle (deg) - NOAA low-precision algorithm; t_unix array of seconds"""
    t = np.asarray(t_unix, float)
    jd = t/86400.0 + 2440587.5
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474*n) % 360)
    g = np.radians((357.528 + 0.9856003*n) % 360)
    lam = L + np.radians(1.915)*np.sin(g) + np.radians(0.020)*np.sin(2*g)
    eps = np.radians(23.439 - 4e-7*n)
    dec = np.arcsin(np.sin(eps)*np.sin(lam))
    ra = np.arctan2(np.cos(eps)*np.sin(lam), np.cos(lam))
    gmst = np.radians((280.46061837 + 360.98564736629*n) % 360)
    ha = gmst + np.radians(lon) - ra
    la = np.radians(lat)
    cz = np.sin(la)*np.sin(dec) + np.cos(la)*np.cos(dec)*np.cos(ha)
    return np.degrees(np.arccos(np.clip(cz, -1, 1)))

def path_points(tx, n=9):
    a = RX; b = TX[tx][:2]
    return [gc_point(a, b, f) for f in np.linspace(0, 1, n)]

def path_zenith(t_unix, tx):
    """returns (mean chi over path, max chi over path, chi at midpoint)"""
    pts = path_points(tx)
    Z = np.array([solar_zenith(t_unix, la, lo) for la, lo in pts])
    return Z.mean(0), Z.max(0), Z[len(pts)//2]

CHANNELS = {  # receiver/channel ids used throughout
    "UKRAA": "DHO23.4",
}
def unix(d): return (d - dt.datetime(1970, 1, 1)).total_seconds()
def from_unix(s): return dt.datetime(1970, 1, 1) + dt.timedelta(seconds=float(s))
