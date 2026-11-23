"""Attitude notation as OpenStereo 2 read it, and its direction-cosine round trip.

``translate_attitude``, ``process_dip`` and ``process_direction`` are ported
from auttitude 0.1.4 (``auttitude/io.py``, Arthur Endlein, MIT licence), the
library OpenStereo 2 used for every data file and single item: quadrant
notation (``N30E``, ``S10W``), dip quadrants (``45SE``) and right-hand-rule
strike. The behaviour, including its quirks, is kept: strike without a dip
quadrant adds 90°, also for lines.

``plane_from``/``line_from`` go through direction cosines the way OpenStereo 2
did (``os_auttitude.dcos``), so values outside 0-90° end up where OpenStereo 2
plotted them (e.g. plunge -30 -> the opposite direction plunging 30).
No numpy needed.
"""
from __future__ import annotations

import math
import re

_DIRECTION_PATTERN = re.compile(r"([NS]?)([0-9.]*)([EW]?).*")
_DIP_PATTERN = re.compile(r"([0-9.]*)([NESW]*).*")
SPLIT = re.compile(r"[^NESW.+\-0-9]+", flags=re.IGNORECASE)  # OS2 io.split_attitude


def process_dip(dip_value):
    try:
        dip = float(dip_value)
        dip_quadrant = ""
    except ValueError:
        dip, dip_quadrant = _DIP_PATTERN.match(str(dip_value).strip().upper()).groups()
        dip = float(dip)
        if dip_quadrant not in ("NE", "SE", "SW", "NW"):
            raise ValueError(f"invalid dip quadrant in: {dip_value}")
    return dip, dip_quadrant


def process_direction(direction_value):
    try:
        return float(direction_value)
    except ValueError:
        leading, value, trailing = _DIRECTION_PATTERN.match(str(direction_value).strip().upper()).groups()
        value = float(value)
        if leading == "N":
            if not trailing or trailing == "E":
                return value
            return 360 - value
        if leading == "S":
            if trailing == "E":
                return 180 - value
            if trailing == "W":
                return 180 + value
        raise ValueError(f"invalid direction: {direction_value}")


def translate_attitude(direction, dip, strike=False):
    """(direction, dip) -> (dip direction or trend, dip or plunge), as auttitude."""
    base = f"{direction}/{dip}"
    dip, quad = process_dip(dip)
    direction = process_direction(direction)
    if quad:
        direction = direction % 180.0
        if 0 < direction < 90.0:
            if strike:
                if quad == "SE":
                    direction += 90.0
                elif quad == "NW":
                    direction += 270.0
                else:
                    raise ValueError(f"invalid attitude: {base}")
            elif quad == "SW":
                direction += 180.0
            elif quad != "NE":
                raise ValueError(f"invalid attitude: {base}")
        elif 90.0 < direction < 180.0:
            if strike:
                if quad == "NE":
                    direction -= 90.0
                elif quad == "SW":
                    direction += 90.0
                else:
                    raise ValueError(f"invalid attitude: {base}")
            elif quad == "NW":
                direction += 180.0
            elif quad != "SE":
                raise ValueError(f"invalid attitude: {base}")
        elif direction == 0.0:
            if strike:
                if "E" in quad:
                    direction = 90.0
                elif "W" in quad:
                    direction = 270.0
                else:
                    raise ValueError(f"invalid attitude: {base}")
            elif "N" in quad:
                direction = 0.0
            elif "S" in quad:
                direction = 180.0
            else:
                raise ValueError(f"invalid attitude: {base}")
        elif direction == 90.0:
            if strike:
                if "N" in quad:
                    direction = 0.0
                elif "S" in quad:
                    direction = 180.0
                else:
                    raise ValueError(f"invalid attitude: {base}")
            elif "E" in quad:
                direction = 90.0
            elif "W" in quad:
                direction = 270.0
            else:
                raise ValueError(f"invalid attitude: {base}")
    elif strike:  # right-hand rule
        direction = (direction + 90.0) % 360.0
    return direction, dip


def split_attitude(text) -> list[str]:
    return [p for p in SPLIT.split(str(text)) if p]


# ---------------------------------------------------------------- vectors (x east, y north, z up)
def _finite(*v):
    if not all(math.isfinite(x) for x in v):
        raise ValueError("not a finite number")


def pole_vector(dd, dip):
    """os_auttitude.dcos: lower pole of plane dd/dip."""
    t, p = math.radians(dd), math.radians(dip)
    return (-math.sin(p) * math.sin(t), -math.sin(p) * math.cos(t), -math.cos(p))


def line_vector(trend, plunge):
    t, p = math.radians(trend), math.radians(plunge)
    return (math.cos(p) * math.sin(t), math.cos(p) * math.cos(t), -math.sin(p))


def plane_from(dd, dip):
    """Dip direction/dip as OpenStereo 2 plotted it (auttitude Plane.attitude)."""
    _finite(dd, dip)
    x, y, z = pole_vector(dd, dip)
    if z > 0:
        x, y = -x, -y
    return math.degrees(math.atan2(-x, -y)) % 360.0, math.degrees(math.acos(min(1.0, abs(z))))


def line_from(trend, plunge):
    """Trend/plunge as OpenStereo 2 plotted it (auttitude Line.attitude, lower hemisphere)."""
    _finite(trend, plunge)
    return line_from_vector(line_vector(trend, plunge))


def line_from_vector(v):
    x, y, z = v
    if z > 0:
        x, y, z = -x, -y, -z
    return math.degrees(math.atan2(x, y)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, -z))))


def rake_vector(dd, dip, rake):
    """auttitude.io.dcos_rake (OS2 line data with a rake column)."""
    _finite(dd, dip, rake)
    dd, d, rk = math.radians(dd), math.radians(dip), math.radians(rake)
    return (math.sin(rk) * math.cos(d) * math.sin(dd) - math.cos(rk) * math.cos(dd),
            math.sin(rk) * math.cos(d) * math.cos(dd) + math.cos(rk) * math.sin(dd),
            -math.sin(rk) * math.sin(d))


def oriented_rake(dd, rake, sense):
    """os_auttitude.universal_translator: rake with an obliquity-sense column."""
    sense = str(sense).lower()
    if 0 < dd <= 90:
        ok = "nw"
    elif 90 < dd <= 180:
        ok = "ne"
    elif 180 < dd <= 270:
        ok = "se"
    else:
        ok = "sw"
    return rake if sense in ok else 180 - rake
