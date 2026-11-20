"""Marker helpers shared by the renderers."""
from __future__ import annotations

# matplotlib "line" markers: drawn with the edge colour only, they have no face
UNFILLED_MARKERS = frozenset({"+", "x"})


def edge_for(marker: str, face: str, edge: str) -> str:
    """Edge colour to use with ``marker``: for "+" and "x" the edge is the
    visible symbol, so it takes the chosen (face) colour."""
    return face if marker in UNFILLED_MARKERS else edge
