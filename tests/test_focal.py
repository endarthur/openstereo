"""Focal mechanisms: NDK parsing, nodal planes, axes, classification, Kagan angle."""
from pathlib import Path

import numpy as np
import pytest

from openstereo.core.datasets import FocalMechanismSet, focal_from_ndk
from openstereo.core.focal import (auxiliary_plane, dc_tensor, fclvd, fmc_class, kagan_angle, kaverina_xy,
                                   mechanism_axes, mt_use_to_enu, parse_ndk, pbt_axes, sdr_vectors)
from openstereo.core.orientation import angle_between_axes, line_to_vector

NDK = Path(__file__).resolve().parents[1] / "sample_data" / "gcmt_2026_05.ndk"


@pytest.fixture(scope="module")
def events():
    return parse_ndk(NDK.read_text())


def test_parse(events):
    assert len(events) == 200
    e = events[0]
    assert e.name == "C202605010049A" and e.plane1 == (44.0, 74.0, -171.0) and e.plane2 == (311.0, 81.0, -16.0)
    assert e.exponent == 23 and abs(e.mw - 5.157) < 1e-3


def test_aki_richards_vectors():
    # strike N, dip 30 E, rake 90: reverse; hanging wall (east block) moves up-dip to the west
    n, s = sdr_vectors(0.0, 30.0, 90.0)
    assert np.allclose(n, [np.sin(np.radians(30)), 0, np.cos(np.radians(30))])
    assert np.allclose(s, [-np.cos(np.radians(30)), 0, np.sin(np.radians(30))])


def test_auxiliary_plane_and_axes_against_gcmt(events):
    s1 = np.array([e.plane1 for e in events])
    s2 = np.array([e.plane2 for e in events])
    # same double couple from the computed auxiliary plane and from GCMT's plane 2 (integer rounding)
    a = np.array(auxiliary_plane(*s1.T)).T
    assert all(kagan_angle(np.array(mechanism_axes(*a[i])), np.array(mechanism_axes(*s2[i]))) < 2.0
               for i in range(len(events)))
    P, B, T = mechanism_axes(*s1.T)
    Tg = line_to_vector([e.t_axis[2] for e in events], [e.t_axis[1] for e in events])
    Pg = line_to_vector([e.p_axis[2] for e in events], [e.p_axis[1] for e in events])
    assert angle_between_axes(T, Tg).max() < 2.0 and angle_between_axes(P, Pg).max() < 2.0
    # moment tensors (USE -> ENU) have the GCMT principal axes
    M = np.array([mt_use_to_enu(e.mrr, e.mtt, e.mpp, e.mrt, e.mrp, e.mtp) for e in events])
    Pm, Bm, Tm, _ = pbt_axes(M)
    assert angle_between_axes(Tm, Tg).max() < 1.0 and angle_between_axes(Pm, Pg).max() < 1.0


def test_focal_dataset_is_a_fault_set(events):
    fs = focal_from_ndk(events, 1)
    n, s, known, _ = fs.kinematics
    nn, ss = sdr_vectors(fs.nodal[:, 0, 0], fs.nodal[:, 0, 1], fs.nodal[:, 0, 2])
    assert np.allclose(n, nn) and np.allclose(s, ss) and known.all()
    fs2 = fs.with_fault_plane(2)
    assert fs2.fault_plane == 2 and np.allclose(fs2.dip, fs.nodal[:, 1, 1])
    sub = fs.subset([0, 5])
    assert isinstance(sub, FocalMechanismSet) and sub.meta["name"] == [events[0].name, events[5].name]
    # P/T from the fault tools agree with the moment tensor axes
    P, T, B = fs.pt  # Marrett & Allmendinger (1990) order
    Pm, Bm, Tm = fs.axes_pbt
    assert angle_between_axes(T, Tm).max() < 3.0 and angle_between_axes(P, Pm).max() < 3.0


def test_classification_and_kaverina():
    assert fmc_class(90, 0, 0) == "R" and fmc_class(0, 90, 0) == "SS" and fmc_class(0, 0, 90) == "N"
    assert fmc_class(45, 40, 15) == "R-SS"
    x, y = kaverina_xy([90, 0, 0], [0, 90, 0], [0, 0, 90])
    assert x[0] > 0 and abs(x[1]) < 1e-12 and y[1] > 0 and x[2] < 0


def test_kagan_angle_properties():
    a = np.array(mechanism_axes(30, 60, 90))
    assert kagan_angle(a, a) < 1e-6
    b = np.array(mechanism_axes(*np.array(auxiliary_plane(30, 60, 90))))
    assert kagan_angle(a, b) < 1e-6  # same double couple from the other plane
    c = np.array(mechanism_axes(30, 60, -90))  # normal vs reverse on the same plane: P and T swapped
    assert abs(kagan_angle(a, c) - 90.0) < 1e-6  # a 90 deg rotation about B
    rng = np.random.default_rng(0)
    for _ in range(200):  # the Kagan angle never exceeds 120 deg
        x, y = (np.array(mechanism_axes(*rng.uniform([0, 0, -180], [360, 90, 180]))) for _ in range(2))
        assert kagan_angle(x, y) <= 120.0 + 1e-6


def test_fclvd():
    assert abs(fclvd([1.0, 0.0, -1.0])) < 1e-12
    assert abs(fclvd([1.0, -0.5, -0.5]) - 0.5) < 1e-12
    M = dc_tensor(10, 50, 30)
    assert abs(fclvd(np.linalg.eigvalsh(M))) < 1e-12


ISC = Path(__file__).resolve().parents[1] / "sample_data" / "isc_focal_south_america.csv"


def test_isc_parse_and_consistency():
    from openstereo.core.focal import parse_isc_focal, select_isc
    sols = parse_isc_focal(ISC.read_text())
    assert len(sols) == 119 and len({s.event_id for s in sols}) == 42
    for s in sols:
        if s.tensor is not None:
            P, B, T, _ = pbt_axes(s.tensor)
            # ISC order MRR MTT MPP MRT MTP MPR: the tensor agrees with the nodal planes
            assert kagan_angle(np.array(mechanism_axes(*s.plane1)), np.array([P, B, T])) < 5.0
            if s.t_axis is not None:
                assert angle_between_axes(T, line_to_vector(s.t_axis[1], s.t_axis[0])) < 2.0
    pref = select_isc(sols, "preferred")
    assert len(pref) == 42 and sum(s.author == "GCMT" for s in pref) == 30
    # event 636141766: GCMT preferred over the earlier NEIC/GFZ/IPGP rows
    assert [s.author for s in pref if s.event_id == "636141766"] == ["GCMT"]


def test_isc_dataset_with_missing_tensor_and_plane():
    from openstereo.core.datasets import focal_from_isc
    from openstereo.core.focal import parse_isc_focal, select_isc
    fs = focal_from_isc(select_isc(parse_isc_focal(ISC.read_text()), "all"))
    i = fs.meta["name"].index("636361654 IPGP")  # IPGP: one plane and no tensor in the file
    assert not fs.has_tensor(i)
    a = auxiliary_plane(109.0, 90.0, 156.0)
    assert np.allclose(fs.nodal[i, 1], [float(x) for x in a])
    assert len(fs.classes) == len(fs) and np.all(np.isfinite(fs.axes_pbt[0]))
