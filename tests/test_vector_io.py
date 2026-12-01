"""Lineaments from shapefiles and GeoPackages (no GDAL)."""
import sqlite3
import struct
import sys

import numpy as np
import pytest

from openstereo.core.vector_io import (line_azimuths, parse_wkt, read_geopackage_lines, read_shapefile_lines,
                                       tm_inverse, vincenty_inverse)

# ESRI WKT of SIRGAS 2000 / UTM zone 23S (EPSG:31983), as written by PROJ 9
UTM23S = ('PROJCS["SIRGAS_2000_UTM_Zone_23S",GEOGCS["GCS_SIRGAS_2000",DATUM["D_SIRGAS_2000",'
          'SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
          'PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",10000000.0],'
          'PARAMETER["Central_Meridian",-45.0],PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],'
          'UNIT["Meter",1.0]]')
WGS84 = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
         'UNIT["degree",0.0174532925199433]]')


def write_shp(path, features, shape_type=3):
    recs = b""
    for i, parts in enumerate(features):
        pts = np.vstack(parts)
        offsets, k = [], 0
        for p in parts:
            offsets.append(k)
            k += len(p)
        content = struct.pack("<i4d2i", shape_type, *pts.min(0), *pts.max(0), len(parts), len(pts))
        content += struct.pack(f"<{len(parts)}i", *offsets) + pts.astype("<f8").tobytes()
        if shape_type == 13:  # z range + z values, m range + m values
            content += struct.pack("<2d", 0, 0) + np.zeros(len(pts)).tobytes() + struct.pack("<2d", 0, 0) + np.zeros(len(pts)).tobytes()
        recs += struct.pack(">2i", i + 1, len(content) // 2) + content
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(recs)) // 2) + struct.pack("<2i", 1000, shape_type)
    header += struct.pack("<8d", 0, 0, 0, 0, 0, 0, 0, 0)
    path.write_bytes(header + recs)


def wkb_linestring(pts, z=False):
    gtype = 1002 if z else 2
    arr = np.column_stack((pts, np.zeros(len(pts)))) if z else np.asarray(pts, float)
    return struct.pack("<BII", 1, gtype, len(pts)) + arr.astype("<f8").tobytes()


def write_gpkg(path, wkt, lines, multi_second=True):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, "
                "organization_coordsys_id INTEGER, definition TEXT, description TEXT)")
    con.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('x', 31983, 'EPSG', 31983, ?, '')", (wkt,))
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT, "
                "srs_id INTEGER, z TINYINT, m TINYINT)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('lineaments', 'geom', 'LINESTRING', 31983, 0, 0)")
    con.execute("CREATE TABLE lineaments (fid INTEGER PRIMARY KEY, geom BLOB)")
    for k, pts in enumerate(lines):
        wkb = wkb_linestring(pts, z=(k == 1))
        if multi_second and k == 1:  # a MultiLineString (Z) with one part
            wkb = struct.pack("<BII", 1, 1005, 1) + wkb
        env = struct.pack("<4d", *np.min(pts, 0)[:1], *np.max(pts, 0)[:1], *np.min(pts, 0)[1:], *np.max(pts, 0)[1:])
        blob = b"GP" + bytes([0, 0b00000011]) + struct.pack("<i", 31983) + env + wkb
        con.execute("INSERT INTO lineaments (geom) VALUES (?)", (blob,))
    con.commit()
    con.close()


LINES = [np.array([[700000.0, 7400000.0], [700500.0, 7401000.0]]),  # grid azimuth 26.565
         np.array([[650000.0, 7350000.0], [651000.0, 7350000.0], [652000.0, 7350100.0]]),
         np.array([[400000.0, 7300000.0], [400000.0, 7302000.0]])]  # grid north, west of the meridian


def test_parse_wkt_utm():
    c = parse_wkt(UTM23S)
    assert not c.geographic and c.tm["lon0"] == -45.0 and c.tm["k0"] == 0.9996 and c.unit == "Meter"
    assert parse_wkt(WGS84).geographic
    with pytest.raises(ValueError):
        parse_wkt("")


def test_tm_inverse_and_convergence_against_proj_values():
    # PROJ 9.x (pyproj 3.8): EPSG:31983 (700000, 7400000) -> lon -43.0346..., lat -23.4930...
    c = parse_wkt(UTM23S)
    lat, lon = tm_inverse(700000.0, 7400000.0, c)
    az, ln, unit, note = line_azimuths([[LINES[0]]], c, "feature", true_north=True)
    # PROJ geodesic azimuth of this segment: 25.784022 deg (pyproj Geod GRS80)
    assert abs(az[0] - 25.784022) < 0.005 and unit == "Meter"
    gaz, _, _, _ = line_azimuths([[LINES[0]]], c, "feature", true_north=False)
    assert abs(gaz[0] - 26.565051) < 1e-6
    assert -45 < lon < -42 and -24 < lat < -23


def test_vincenty_against_proj():
    s, az = vincenty_inverse(-23.4930, -43.0346, -23.4839, -43.0298, 6378137.0, 298.257222101)
    assert 1100 < s < 1130 and 20 < az < 30
    s0, az0 = vincenty_inverse(0, 0, 0, 1, 6378137.0, 298.257223563)
    assert abs(s0 - 111319.4908) < 1e-3 and abs(az0 - 90) < 1e-9  # one degree on the equator


def test_shapefile_and_geopackage(tmp_path):
    shp = tmp_path / "lin.shp"
    write_shp(shp, [[LINES[0]], [LINES[1]], [LINES[2]]])
    (tmp_path / "lin.prj").write_text(UTM23S)
    feats, crs = read_shapefile_lines(shp)
    assert len(feats) == 3 and np.allclose(feats[1][0], LINES[1])
    az, ln, _, _ = line_azimuths(feats, crs, "feature", true_north=False)
    assert np.allclose(ln, [np.hypot(500, 1000), 1000 + np.hypot(1000, 100), 2000])
    az_s, ln_s, _, _ = line_azimuths(feats, crs, "segment", true_north=False)
    assert len(az_s) == 4 and abs(ln_s.sum() - ln.sum()) < 1e-6
    shpz = tmp_path / "linz.shp"
    write_shp(shpz, [[LINES[0]]], shape_type=13)
    (tmp_path / "linz.prj").write_text(UTM23S)
    assert np.allclose(read_shapefile_lines(shpz)[0][0][0], LINES[0])
    gp = tmp_path / "lin.gpkg"
    write_gpkg(gp, UTM23S, LINES)
    g_feats, g_crs = read_geopackage_lines(gp)
    assert len(g_feats) == 3 and np.allclose(g_feats[1][0], LINES[1])
    g_az, g_ln, _, _ = line_azimuths(g_feats, g_crs, "feature", true_north=True)
    assert np.allclose(g_ln, ln)
    # west of the central meridian in the southern hemisphere: PROJ gives a convergence of 0.4075 deg
    # at (400000, 7301000); a grid-north line then has a true azimuth of +0.4075
    assert abs(g_az[2] - 0.40747) < 0.001
    (tmp_path / "noprj.shp").write_bytes(shp.read_bytes())
    with pytest.raises(ValueError):
        read_shapefile_lines(tmp_path / "noprj.shp")
    f2, c2 = read_shapefile_lines(tmp_path / "noprj.shp", assume_projected=True)
    assert not c2.geographic and c2.tm is None


def test_geopackage_path_with_uri_characters(tmp_path):
    # S19 (A. Endlein, a36): '#' in the path broke the URI and created an empty file
    # '?' is not allowed in Windows file names; '#' and '%20' are
    d = tmp_path / ("dir #1 x %20" if sys.platform.startswith("win") else "dir #1 ?x %20")
    d.mkdir()
    gp = d / "lin #2.gpkg"
    write_gpkg(gp, UTM23S, LINES)
    feats, _ = read_geopackage_lines(gp)
    assert len(feats) == 3
    missing = d / "missing #3.gpkg"
    with pytest.raises(FileNotFoundError):
        read_geopackage_lines(missing)
    assert not missing.exists() and sorted(p.name for p in d.iterdir()) == ["lin #2.gpkg"]
