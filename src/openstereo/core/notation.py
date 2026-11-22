"""Attitudes written in quadrant notation.

Accepted (case-insensitive), besides plain azimuths:

* quadrant bearings: ``N30E`` (030), ``N30W`` (330), ``S10E`` (170),
  ``S10W`` (190), ``N`` / ``N0E`` (000);
* a dip (or plunge) with the quadrant it points to: ``45SE``, ``80W``.

With a dip quadrant the direction column may be a strike or a dip direction
given in either sense: the quadrant decides on which side the plane dips
(``N30E 45SE`` -> dip direction 120, ``N30E 45NW`` -> 300). Without it, a
strike column follows the right-hand rule (dip direction = strike + 90).

The rules are those of auttitude's ``translate_attitude`` (Arthur Endlein,
MIT licence), the reader OpenStereo 2 used for every data file, so files
written for OpenStereo 2 read the same way.
"""
from __future__ import annotations

import math
import re

__all__ = ["looks_like_attitude", "parse_direction", "parse_dip", "translate_attitude"]

_DIRECTION = re.compile(r"^([NS])\s*(\d+(?:[.,]\d*)?)?\s*([EW]?)$")
_DIP = re.compile(r"^(\d+(?:[.,]\d*)?)\s*(NE|SE|SW|NW|N|E|S|W)$")


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def looks_like_attitude(text: str) -> bool:
    """True for a quadrant bearing or a dip with quadrant (not a plain number)."""
    t = text.strip().upper()
    return bool(_DIRECTION.match(t) or _DIP.match(t))


def parse_direction(text) -> float:
    """Azimuth (deg) of a plain number or a quadrant bearing."""
    t = str(text).strip().upper()
    try:
        return _number(t)
    except ValueError:
        pass
    m = _DIRECTION.match(t)
    if m is None:
        raise ValueError(f"{text!r} is not an azimuth or a quadrant bearing")
    lead, value, trail = m.groups()
    a = _number(value) if value else 0.0
    if not 0.0 <= a <= 90.0:
        raise ValueError(f"quadrant bearing {text!r}: angle must be 0-90")
    if lead == "N":
        return a if trail in ("", "E") else (360.0 - a) % 360.0
    if trail == "E":
        return 180.0 - a
    if trail == "W":
        return 180.0 + a
    if a == 0.0:
        return 180.0  # "S"
    raise ValueError(f"{text!r}: a south bearing needs E or W")


def parse_dip(text) -> tuple[float, str]:
    """(dip, quadrant) of ``45`` or ``45SE``; quadrant is "" for a plain number."""
    t = str(text).strip().upper()
    try:
        return _number(t), ""
    except ValueError:
        pass
    m = _DIP.match(t)
    if m is None:
        raise ValueError(f"{text!r} is not a dip or a dip with quadrant (e.g. 45SE)")
    return _number(m.group(1)), m.group(2)


def translate_attitude(direction, dip, strike: bool = False) -> tuple[float, float]:
    """(direction, dip) text -> (dip direction or trend, dip or plunge) in degrees.

    ``strike`` says that a direction without a dip quadrant is a strike
    (right-hand rule) rather than a dip direction or trend.
    """
    d, quad = parse_dip(dip)
    a = parse_direction(direction)
    base = f"{direction} {dip}"
    if not quad:
        return ((a + 90.0) % 360.0 if strike else a % 360.0), d
    # The quadrant picks which of the two opposite azimuths along the given
    # direction (dip direction, trend) or perpendicular to it (strike) is
    # meant; that azimuth must point into the quadrant.
    a = a % 180.0
    cands = (a + 90.0, a + 270.0) if strike else (a, a + 180.0)
    vx = (1 if "E" in quad else 0) - (1 if "W" in quad else 0)
    vy = (1 if "N" in quad else 0) - (1 if "S" in quad else 0)
    eps = 1e-9
    for c in cands:
        r = math.radians(c)
        sx, cy = math.sin(r), math.cos(r)
        if sx * vx + cy * vy > eps and sx * vx >= -eps and cy * vy >= -eps:
            return c % 360.0, d
    raise ValueError(f"invalid attitude {base!r}: the dip quadrant does not match the direction")
