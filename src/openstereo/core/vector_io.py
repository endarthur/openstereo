"""Line features (lineaments) from ESRI Shapefiles and OGC GeoPackages, read
without GDAL: the .shp polylines (ESRI Shapefile Technical Description, 1998)
and the GeoPackage geometry blobs (OGC 12-128r18, sec. 2.1.3: "GP" header +
ISO/OGC WKB) are parsed directly; the .prj / gpkg_spatial_ref_sys WKT gives
the coordinate system.

Azimuths and lengths
--------------------
* Geographic CRS (longitude/latitude): geodesic azimuth (from true north) and
  length in metres on the CRS ellipsoid (Vincenty 1975 inverse formula).
* Projected CRS: azimuth from grid north and length in CRS units. For
  Transverse Mercator / UTM projections the azimuths can be referred to true
  north by adding the meridian convergence at the segment midpoint
  (Snyder 1987, eqs. 8-12 to 8-25 for the inverse projection;
  convergence gamma = atan(tan(lon - lon0) sin lat), the spherical value, error
  < 0.01 deg for UTM zones).
"""
from __future__ import annotations

import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["CRSInfo", "parse_wkt", "read_shapefile_lines", "read_geopackage_lines", "geopackage_layers",
           "line_azimuths"]


@dataclass(frozen=True)
class CRSInfo:
    wkt: str
    geographic: bool
    name: str
    a: float  # semi-major axis (m)
    inv_f: float
    tm: dict | None  # transverse Mercator parameters (lon0, k0, false E/N, lat0, unit) or None
    unit: str  # linear unit name (projected) or "degree"


def _param(wkt: str, name: str, default=None):
    m = re.search(r'PARAMETER\["' + name + r'"\s*,\s*([-+0-9.eE]+)', wkt, re.IGNORECASE)
    return float(m.group(1)) if m else default


UNKNOWN_PROJECTED = "UNKNOWN_PROJECTED"


def parse_wkt(wkt: str) -> CRSInfo:
    """Minimal WKT1/WKT2 reading: geographic or projected, ellipsoid, TM parameters.
    UNKNOWN_PROJECTED: the user accepted to treat coordinates as a projected
    plane of unknown units (grid azimuths)."""
    if wkt == UNKNOWN_PROJECTED:
        return CRSInfo("", False, "unknown projected CRS", 6378137.0, 298.257222101, None, "units")
    if not wkt or not wkt.strip() or wkt.strip().lower() in ("undefined", "none"):
        raise ValueError("the file has no coordinate system (.prj / srs definition): azimuths cannot be "
                         "referred to north reliably")
    w = wkt.strip()
    upper = w.upper()
    projected = upper.startswith(("PROJCS", "PROJCRS"))
    name = re.match(r'\w+\["([^"]*)"', w)
    name = name.group(1) if name else "unknown"
    sph = re.search(r'(SPHEROID|ELLIPSOID)\["[^"]*"\s*,\s*([0-9.eE+]+)\s*,\s*([0-9.eE+]+)', w, re.IGNORECASE)
    a, inv_f = (float(sph.group(2)), float(sph.group(3))) if sph else (6378137.0, 298.257222101)
    tm = None
    unit = "degree"
    if projected:
        u = re.findall(r'(?:UNIT|LENGTHUNIT)\["([^"]*)"\s*,\s*([0-9.eE+]+)', w, re.IGNORECASE)
        unit = u[-1][0] if u else "unknown"
        to_m = float(u[-1][1]) if u else 1.0
        if re.search(r"Transverse[_ ]Mercator", w, re.IGNORECASE):
            tm = {"lon0": _param(w, "central_meridian", _param(w, "Longitude of natural origin")),
                  "lat0": _param(w, "latitude_of_origin", _param(w, "Latitude of natural origin", 0.0)),
                  "k0": _param(w, "scale_factor", _param(w, "Scale factor at natural origin", 1.0)),
                  "fe": _param(w, "false_easting", _param(w, "False easting", 0.0)),
                  "fn": _param(w, "false_northing", _param(w, "False northing", 0.0)),
                  "to_m": to_m}
            if tm["lon0"] is None:
                tm = None
    return CRSInfo(w, not projected, name, a, inv_f, tm, unit)


# ---------------------------------------------------------------------- WKB / shapefile readers
def _wkb_lines(buf: bytes, off: int = 0) -> tuple[list[np.ndarray], int]:
    """Parse one WKB geometry; returns the polylines (x, y) and the new offset."""
    order = "<" if buf[off] == 1 else ">"
    (gtype,) = struct.unpack_from(order + "I", buf, off + 1)
    off += 5
    iso = gtype & 0x0FFFFFFF
    has_z = bool(gtype & 0x80000000) or 1000 <= iso < 2000 or iso >= 3000  # EWKB flag or ISO 1xxx / 3xxx
    has_m = bool(gtype & 0x40000000) or 2000 <= iso < 3000 or iso >= 3000
    if gtype & 0x20000000:  # EWKB SRID
        off += 4
    base = (gtype & 0x0FFFFFFF) % 1000
    dim = 2 + has_z + has_m
    if base == 2:  # LineString
        (n,) = struct.unpack_from(order + "I", buf, off)
        off += 4
        xy = np.frombuffer(buf, dtype=np.dtype(order + "f8"), count=n * dim, offset=off).reshape(n, dim)[:, :2]
        return [xy.copy()], off + 8 * n * dim
    if base in (5, 7):  # MultiLineString, GeometryCollection
        (n,) = struct.unpack_from(order + "I", buf, off)
        off += 4
        out = []
        for _ in range(n):
            lines, off = _wkb_lines(buf, off)
            out += lines
        return out, off
    names = {1: "points", 3: "polygons", 4: "multipoints", 6: "multipolygons"}
    raise ValueError(f"the layer has {names.get(base, f'geometry type {base}')}, not lines")


def _gpkg_blob_lines(blob: bytes) -> list[np.ndarray]:
    if blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry blob")
    flags = blob[3]
    env = (flags >> 1) & 0x07
    empty = (flags >> 4) & 0x01
    if empty:
        return []
    off = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env]
    lines, _ = _wkb_lines(blob, off)
    return lines


def _ro_uri(path: str | Path) -> str:
    """Read-only SQLite URI of a file; percent-encoded, so that '#', '?' or
    '%' in the path are not read as URI syntax (S19), and never creating it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")
    return p.resolve().as_uri() + "?mode=ro"


def geopackage_layers(path: str | Path) -> list[tuple[str, str, int]]:
    """(table, geometry column, srs id) of the feature tables of a GeoPackage."""
    with sqlite3.connect(_ro_uri(path), uri=True) as con:
        return [tuple(r) for r in con.execute(
            "SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns ORDER BY table_name")]


def read_geopackage_lines(path: str | Path, table: str | None = None,
                          assume_projected: bool = False) -> tuple[list[list[np.ndarray]], CRSInfo]:
    """Features (each a list of polylines) of a GeoPackage line layer, and its CRS."""
    layers = geopackage_layers(path)
    if not layers:
        raise ValueError("the GeoPackage has no feature layers")
    if table is None:
        if len(layers) > 1:
            raise ValueError("the GeoPackage has several layers - choose one: " + ", ".join(t for t, _, _ in layers))
        table = layers[0][0]
    match = [ly for ly in layers if ly[0] == table]
    if not match:
        raise ValueError(f"no layer {table!r} in the GeoPackage")
    _, col, srs = match[0]
    with sqlite3.connect(_ro_uri(path), uri=True) as con:
        row = con.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs,)).fetchone()
        wkt = row[0] if row else ""
        feats = [_gpkg_blob_lines(bytes(b)) for (b,) in con.execute(f'SELECT "{col}" FROM "{table}"') if b is not None]
    if assume_projected and (not wkt or not wkt.strip() or wkt.strip().lower() == "undefined"):
        wkt = UNKNOWN_PROJECTED
    return [f for f in feats if f], parse_wkt(wkt)


def read_shapefile_lines(path: str | Path, assume_projected: bool = False) -> tuple[list[list[np.ndarray]], CRSInfo]:
    """PolyLine features (types 3, 13, 23) of a .shp file and the CRS of its .prj."""
    path = Path(path)
    buf = path.read_bytes()
    if len(buf) < 100 or struct.unpack_from(">i", buf, 0)[0] != 9994:
        raise ValueError(f"{path.name} is not an ESRI shapefile")
    (stype,) = struct.unpack_from("<i", buf, 32)
    if stype not in (3, 13, 23):
        names = {1: "points", 5: "polygons", 8: "multipoints", 11: "points Z", 15: "polygons Z", 25: "polygons M"}
        raise ValueError(f"{path.name} has {names.get(stype, f'shape type {stype}')}, not polylines")
    feats = []
    off = 100
    while off + 8 <= len(buf):
        _, length = struct.unpack_from(">ii", buf, off)
        rec = off + 8
        (rt,) = struct.unpack_from("<i", buf, rec)
        if rt != 0:
            n_parts, n_pts = struct.unpack_from("<ii", buf, rec + 36)
            parts = list(struct.unpack_from(f"<{n_parts}i", buf, rec + 44))
            pts = np.frombuffer(buf, dtype="<f8", count=2 * n_pts, offset=rec + 44 + 4 * n_parts).reshape(n_pts, 2)
            parts.append(n_pts)
            feats.append([pts[parts[i]:parts[i + 1]].copy() for i in range(n_parts)])
        off = rec + 2 * length
    prj = path.with_suffix(".prj")
    wkt = prj.read_text(encoding="utf-8", errors="replace") if prj.exists() else ""
    if assume_projected and not wkt.strip():
        wkt = UNKNOWN_PROJECTED
    return feats, parse_wkt(wkt)


# ---------------------------------------------------------------------- geodesy
def vincenty_inverse(lat1, lon1, lat2, lon2, a: float, inv_f: float):
    """Geodesic length (m) and forward azimuth (deg) on the ellipsoid (Vincenty 1975)."""
    f = 1.0 / inv_f
    b = a * (1 - f)
    L = np.radians(lon2 - lon1)
    U1 = np.arctan((1 - f) * np.tan(np.radians(lat1)))
    U2 = np.arctan((1 - f) * np.tan(np.radians(lat2)))
    sU1, cU1, sU2, cU2 = np.sin(U1), np.cos(U1), np.sin(U2), np.cos(U2)
    lam = L
    for _ in range(200):
        sl, cl = np.sin(lam), np.cos(lam)
        ss = np.sqrt((cU2 * sl) ** 2 + (cU1 * sU2 - sU1 * cU2 * cl) ** 2)
        if ss == 0:
            return 0.0, 0.0
        cs = sU1 * sU2 + cU1 * cU2 * cl
        sig = np.arctan2(ss, cs)
        sa = cU1 * cU2 * sl / ss
        c2a = 1 - sa * sa
        c2sm = cs - 2 * sU1 * sU2 / c2a if c2a != 0 else 0.0
        C = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        lam_new = L + (1 - C) * f * sa * (sig + C * ss * (c2sm + C * cs * (-1 + 2 * c2sm * c2sm)))
        if abs(lam_new - lam) < 1e-12:
            lam = lam_new
            break
        lam = lam_new
    else:
        raise ValueError("Vincenty's formula did not converge (nearly antipodal points)")
    u2 = c2a * (a * a - b * b) / (b * b)
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    ds = B * ss * (c2sm + B / 4 * (cs * (-1 + 2 * c2sm ** 2) - B / 6 * c2sm * (-3 + 4 * ss ** 2) * (-3 + 4 * c2sm ** 2)))
    s = b * A * (sig - ds)
    az = np.degrees(np.arctan2(cU2 * np.sin(lam), cU1 * sU2 - sU1 * cU2 * np.cos(lam))) % 360.0
    return float(s), float(az)


def tm_inverse(x, y, crs: CRSInfo):
    """Projected Transverse Mercator coordinates -> (lat, lon) in degrees (Snyder 1987)."""
    p = crs.tm
    a = crs.a
    f = 1.0 / crs.inv_f
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    k0 = p["k0"]
    x = (np.asarray(x, float) * p["to_m"] - p["fe"] * p["to_m"])
    y = (np.asarray(y, float) * p["to_m"] - p["fn"] * p["to_m"])

    def M(phi):
        return a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
                    - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
                    + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
                    - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))

    mu = (M(np.radians(p["lat0"])) + y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32)
            * np.sin(4 * mu) + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    C1 = ep2 * np.cos(phi1) ** 2
    T1 = np.tan(phi1) ** 2
    N1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    R1 = a * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    D = x / (N1 * k0)
    lat = phi1 - (N1 * np.tan(phi1) / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
                                             + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2)
                                             * D ** 6 / 720)
    lon = (D - (1 + 2 * T1 + C1) * D ** 3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2)
           * D ** 5 / 120) / np.cos(phi1)
    return np.degrees(lat), p["lon0"] + np.degrees(lon)


def line_azimuths(features: list[list[np.ndarray]], crs: CRSInfo, mode: str, true_north: bool):
    """Azimuths (deg, 0-180 axial) and lengths of line features.

    mode 'feature': one value per feature, azimuth of the chord from the first
    to the last vertex of each polyline part, length = length along the line;
    'segment': one value per segment (vertex pair).
    true_north (projected CRS only): add the meridian convergence (TM / UTM only).
    Returns (azimuth, length, length unit, note)."""
    if mode not in ("feature", "segment"):
        raise ValueError(f"unknown mode {mode!r}")
    segs = []  # (x1, y1, x2, y2, along-line length or None)
    for feat in features:
        for part in feat:
            if len(part) < 2:
                continue
            if mode == "segment":
                for k in range(len(part) - 1):
                    segs.append((*part[k], *part[k + 1], None))
            else:
                segs.append((*part[0], *part[-1], part))
    if not segs:
        raise ValueError("no line segments with two distinct vertices")
    az, ln = [], []
    note = ""
    if crs.geographic:
        for x1, y1, x2, y2, part in segs:
            if part is None:
                s, a_ = vincenty_inverse(y1, x1, y2, x2, crs.a, crs.inv_f)
            else:
                _, a_ = vincenty_inverse(y1, x1, y2, x2, crs.a, crs.inv_f)
                s = sum(vincenty_inverse(part[k, 1], part[k, 0], part[k + 1, 1], part[k + 1, 0], crs.a, crs.inv_f)[0]
                        for k in range(len(part) - 1))
            az.append(a_)
            ln.append(s)
        unit = "m"
        note = f"geodesic azimuths (true north) and lengths on the {crs.name} ellipsoid (Vincenty 1975)"
    else:
        for x1, y1, x2, y2, part in segs:
            a_ = np.degrees(np.arctan2(x2 - x1, y2 - y1)) % 360.0
            if true_north:
                if crs.tm is None:
                    raise ValueError(f"meridian convergence is only computed for Transverse Mercator / UTM; "
                                     f"{crs.name} is not - use grid north")
                lat, lon = tm_inverse((x1 + x2) / 2, (y1 + y2) / 2, crs)
                gamma = np.degrees(np.arctan(np.tan(np.radians(lon - crs.tm["lon0"])) * np.sin(np.radians(lat))))
                a_ = (a_ + gamma) % 360.0
            s = np.hypot(x2 - x1, y2 - y1) if part is None else float(np.sum(np.hypot(*np.diff(part, axis=0).T)))
            az.append(a_)
            ln.append(s)
        unit = crs.unit
        note = (f"azimuths from true north (grid azimuth + meridian convergence, {crs.name})" if true_north
                else f"azimuths from grid north of {crs.name}")
    az = np.asarray(az) % 180.0
    ln = np.asarray(ln)
    keep = ln > 0
    return az[keep], ln[keep], unit, note
