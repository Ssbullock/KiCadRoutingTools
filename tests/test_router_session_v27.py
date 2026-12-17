"""End-to-end verification tests for KiCadRoutingTools v0.27.0 upgrades:
1. Smooth blocker-ranking cliff (#1913)
2. Rust PathFinder congestion negotiation (plan_search.rs + sample_plan_grid) in RouterSession.route_nets()
3. Adjacent reference-plane void crossing soft penalty (#595) + auto-enable for sensitive nets & diff pairs
4. Pad-subset from-to routing (#2072)
5. Stepped power width ladder (#1983) with achieved_widths_mm reporting
6. Power-net multi-via companion arrays (#1974)
7. Cached centerline base obstacle map across multi-pair route_diff_pairs() batches
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py_router"))
sys.path.insert(0, str(ROOT / "rust_router"))

import pytest

import router_session as rs_mod
from blocking_analysis import BlockingInfo, rank_blockers
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Zone
from router_session import RouterSession, SoftPenaltyZone


def test_blocker_ranking_cliff_smoothed() -> None:
    """Issue #1913: a 99/100 blocker must outrank a 1/1 solo blocker; validator_named still leads."""
    tiny_solo = BlockingInfo(
        net_id=1, net_name="TINY_SOLO", blocked_count=1, track_cells=1, via_cells=0,
        unique_cells=1, near_target_cells=0, near_source_cells=0, details="",
    )
    massive_99 = BlockingInfo(
        net_id=2, net_name="MASSIVE_99", blocked_count=100, track_cells=100, via_cells=0,
        unique_cells=99, near_target_cells=30, near_source_cells=0, details="",
    )
    val_named = BlockingInfo(
        net_id=3, net_name="VALIDATOR", blocked_count=2, track_cells=2, via_cells=0,
        unique_cells=1, near_target_cells=0, near_source_cells=0, details="", validator_named=True,
    )
    items = [tiny_solo, massive_99, val_named]
    rank_blockers(items, algo="count")
    assert [x.net_name for x in items] == ["VALIDATOR", "MASSIVE_99", "TINY_SOLO"]


def test_pathfinder_negotiation_and_soft_zone_compliance() -> None:
    """PathFinder congestion negotiation runs bounded (<1.5s), routes a 4-net crossing batch, and respects soft zones."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "N1"), 2: Net(2, "N2"), 3: Net(3, "N3"), 4: Net(4, "N4")}
    # 4 nets with crossing endpoints on F.Cu
    pads_by_net = {
        1: [
            Pad("U1", "1", 5.0, 8.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 1, "N1", pad_type="smd"),
            Pad("U2", "1", 35.0, 22.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 1, "N1", pad_type="smd"),
        ],
        2: [
            Pad("U1", "2", 5.0, 22.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "N2", pad_type="smd"),
            Pad("U2", "2", 35.0, 8.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "N2", pad_type="smd"),
        ],
        3: [
            Pad("U3", "1", 10.0, 5.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 3, "N3", pad_type="smd"),
            Pad("U4", "1", 30.0, 25.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 3, "N3", pad_type="smd"),
        ],
        4: [
            Pad("U3", "2", 10.0, 25.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 4, "N4", pad_type="smd"),
            Pad("U4", "2", 30.0, 5.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 4, "N4", pad_type="smd"),
        ],
    }
    pcb = PCBData(board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net, segments=[], vias=[])
    session = RouterSession.from_pcb_data(
        pcb,
        track_width=0.2,
        clearance=0.15,
        via_size=0.6,
        via_drill=0.3,
        grid_step=0.2,
        soft_penalty_zones=[
            SoftPenaltyZone(min_x=17.0, min_y=12.0, max_x=23.0, max_y=18.0, layers=["F.Cu"], track_cost=8000, via_cost=2_147_483_647, owner_refs={"U99"})
        ],
    )
    res = session.route_nets(["N1", "N2", "N3", "N4"], negotiate=True, bundle_buses=False)
    assert res["ok"] is True, res
    assert set(res["routed"]) == {"N1", "N2", "N3", "N4"}
    assert res["negotiation"]["used"] is True
    assert res["negotiation"]["elapsed_ms"] < 1500.0
    # Verify no via was dropped inside the hard via-block soft zone [17..23] x [12..18]
    for v in res["vias"]:
        assert not (17.0 <= v["x_mm"] <= 23.0 and 12.0 <= v["y_mm"] <= 18.0), f"Via inside soft-zone via keepout: {v}"


def test_reference_plane_void_soft_penalty_and_sensitive_auto_enable() -> None:
    """Issue #595: F.Cu tracks detour around an adjacent B.Cu GND plane void when continuous copper exists."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "GND"), 2: Net(2, "SPI_CLK"), 3: Net(3, "CTRL_1")}
    pads_by_net = {
        1: [
            Pad("J1", "1", 2.0, 2.0, 0, 0, 1.0, 1.0, "rect", ["B.Cu"], 1, "GND", pad_type="smd"),
            Pad("J1", "2", 38.0, 28.0, 0, 0, 1.0, 1.0, "rect", ["B.Cu"], 1, "GND", pad_type="smd"),
        ],
        2: [
            Pad("U1", "1", 5.0, 15.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 2, "SPI_CLK", pad_type="smd"),
            Pad("U2", "1", 35.0, 15.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 2, "SPI_CLK", pad_type="smd"),
        ],
        3: [
            Pad("U3", "1", 5.0, 17.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 3, "CTRL_1", pad_type="smd"),
            Pad("U4", "1", 35.0, 17.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 3, "CTRL_1", pad_type="smd"),
        ],
    }
    # B.Cu GND pour covers the board EXCEPT a large cutout void in x=[15..25], y=[10..22]
    # Represented cleanly by 3 overlapping/adjacent GND rectangles leaving [15..25]x[10..22] unpoured.
    zones = [
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(0, 0), (40, 0), (40, 10), (0, 10)], priority=0, clearance=0.2),
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(0, 22), (40, 22), (40, 30), (0, 30)], priority=0, clearance=0.2),
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(0, 9), (15, 9), (15, 23), (0, 23)], priority=0, clearance=0.2),
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(25, 9), (40, 9), (40, 23), (25, 23)], priority=0, clearance=0.2),
    ]
    pcb = PCBData(
        board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net,
        segments=[], vias=[], zones=zones,
    )
    session = RouterSession.from_pcb_data(pcb, track_width=0.2, clearance=0.15, grid_step=0.25)

    void_zones = session._get_reference_void_zones()
    assert void_zones, "Expected reference-plane void soft zones over unpoured cutout [15..25]x[10..22]"
    assert all(z.layers == ["F.Cu"] and z.via_cost == 0 for z in void_zones)

    # SPI_CLK is sensitive -> auto-enabled even when avoid_reference_voids=False!
    res_sens = session.route_nets(["SPI_CLK"], avoid_reference_voids=False, negotiate=False)
    assert res_sens["ok"] is True, res_sens
    for s in res_sens["segments"]:
        mx = 0.5 * (s["start_mm"][0] + s["end_mm"][0])
        my = 0.5 * (s["start_mm"][1] + s["end_mm"][1])
        assert not (16.5 <= mx <= 23.5 and 11.5 <= my <= 20.5 and s["layer"] == "F.Cu"), (
            f"Sensitive net SPI_CLK crossed B.Cu reference void: {s}"
        )

    # CTRL_1 with explicit avoid_reference_voids=True also detours around the void
    res_ctrl = session.route_nets(["CTRL_1"], avoid_reference_voids=True, negotiate=False)
    assert res_ctrl["ok"] is True, res_ctrl
    for s in res_ctrl["segments"]:
        mx = 0.5 * (s["start_mm"][0] + s["end_mm"][0])
        my = 0.5 * (s["start_mm"][1] + s["end_mm"][1])
        assert not (16.5 <= mx <= 23.5 and 11.5 <= my <= 20.5 and s["layer"] == "F.Cu"), (
            f"CTRL_1 with avoid_reference_voids=True crossed B.Cu reference void: {s}"
        )


def test_pad_subsets_from_to_routing() -> None:
    """Issue #2072: pad_subsets routes ONLY between the requested component.pad endpoints."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 50.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "GND")}
    pads_by_net = {
        1: [
            Pad("U1", "1", 5.0, 10.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 1, "GND", pad_type="smd"),
            Pad("C1", "2", 12.0, 10.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 1, "GND", pad_type="smd"),
            Pad("J1", "1", 45.0, 25.0, 0, 0, 1.0, 1.0, "rect", ["F.Cu"], 1, "GND", pad_type="smd"),
            Pad("J2", "1", 45.0, 5.0, 0, 0, 1.0, 1.0, "rect", ["F.Cu"], 1, "GND", pad_type="smd"),
        ],
    }
    pcb = PCBData(board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net, segments=[], vias=[])
    session = RouterSession.from_pcb_data(pcb, track_width=0.25, clearance=0.15, grid_step=0.2)

    res = session.route_nets(["GND"], pad_subsets={"GND": ["U1.1", "C1.2"]}, negotiate=False)
    assert res["ok"] is True, res
    assert res["segments"], "Expected copper connecting U1.1 and C1.2"
    # Every routed segment must stay near x <= 20mm (never reaching J1/J2 at x=45mm!)
    for s in res["segments"]:
        assert max(s["start_mm"][0], s["end_mm"][0]) < 25.0, f"Unexpectedly routed to non-subset pad: {s}"


def test_stepped_power_width_ladder() -> None:
    """Issue #1983: wide power net blocked at full 1.2mm steps down to 0.9mm/0.6mm instead of 0.2mm."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "PWR_12V"), 2: Net(2, "WALL")}
    pads_by_net = {
        1: [
            Pad("J1", "1", 5.0, 15.0, 0, 0, 1.2, 1.2, "rect", ["F.Cu"], 1, "PWR_12V", pad_type="smd"),
            Pad("U1", "1", 35.0, 15.0, 0, 0, 1.2, 1.2, "rect", ["F.Cu"], 1, "PWR_12V", pad_type="smd"),
        ],
        2: [
            Pad("W1", "1", 20.0, 2.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "WALL", pad_type="smd"),
            Pad("W2", "1", 20.0, 28.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "WALL", pad_type="smd"),
        ],
    }
    # Build a full-height wall at x=20 on BOTH layers with a 1.4mm aperture at y in [14.3, 15.7]:
    # Wall width = 0.2mm (half=0.1mm), clearance = 0.15mm -> free copper opening = 1.4 - 2*(0.1+0.15) = 0.9mm max!
    # At 1.2mm track width: needs 1.2 + 0.5 = 1.7mm > 1.4mm -> BLOCKED!
    # At 0.6mm (0.5 * 1.2) or 0.9mm: fits cleanly through the aperture!
    wall_segs = []
    for lyr in ("F.Cu", "B.Cu"):
        wall_segs.append(Segment(20.0, 0.0, 20.0, 14.3, 0.2, lyr, 2))
        wall_segs.append(Segment(20.0, 15.7, 20.0, 30.0, 0.2, lyr, 2))

    pcb = PCBData(
        board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net,
        segments=wall_segs, vias=[],
    )
    session = RouterSession.from_pcb_data(
        pcb, track_width=0.2, clearance=0.15, via_size=0.6, via_drill=0.3, grid_step=0.1,
    )
    res = session.route_nets(["PWR_12V"], net_widths={"PWR_12V": 1.2}, negotiate=False, neckdown=False)
    assert res["ok"] is True, res
    achieved = res["achieved_widths_mm"]["PWR_12V"]
    assert 0.59 <= achieved <= 0.91, f"Expected stepped rung (0.6mm or 0.9mm), got {achieved}mm"
    assert achieved > 0.25, "Must step down cleanly instead of collapsing straight to base 0.2mm"


def test_power_multi_via_companion_array() -> None:
    """Issue #1974: wide power net (>=1.2mm) or explicit min_vias_per_transition=2 places DRC-clear parallel vias."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "PWR_24V"), 2: Net(2, "PWR_5V")}
    # F.Cu pad -> B.Cu pad forces at least one layer-change via per net
    pads_by_net = {
        1: [
            Pad("J1", "1", 5.0, 10.0, 0, 0, 1.4, 1.4, "rect", ["F.Cu"], 1, "PWR_24V", pad_type="smd"),
            Pad("U1", "1", 30.0, 10.0, 0, 0, 1.4, 1.4, "rect", ["B.Cu"], 1, "PWR_24V", pad_type="smd"),
        ],
        2: [
            Pad("J2", "1", 5.0, 22.0, 0, 0, 1.0, 1.0, "rect", ["F.Cu"], 2, "PWR_5V", pad_type="smd"),
            Pad("U2", "1", 30.0, 22.0, 0, 0, 1.0, 1.0, "rect", ["B.Cu"], 2, "PWR_5V", pad_type="smd"),
        ],
    }
    pcb = PCBData(board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net, segments=[], vias=[])
    session = RouterSession.from_pcb_data(
        pcb, track_width=0.2, clearance=0.15, via_size=0.6, via_drill=0.3, grid_step=0.1,
    )

    # 1) Auto-enabled on width >= 1.2mm
    r1 = session.route_nets(["PWR_24V"], net_widths={"PWR_24V": 1.2}, negotiate=False)
    assert r1["ok"] is True, r1
    assert len(r1["vias"]) >= 2, f"Expected >=2 parallel vias for 1.2mm power net, got {r1['vias']}"
    v0, v1 = r1["vias"][0], r1["vias"][1]
    dist = math.hypot(v1["x_mm"] - v0["x_mm"], v1["y_mm"] - v0["y_mm"])
    assert dist >= 0.6 + 0.15 + 0.05 - 1e-3, f"Parallel vias too close: {dist:.4f}mm"

    # 2) Explicit min_vias_per_transition=2 on 0.5mm net
    r2 = session.route_nets(["PWR_5V"], net_widths={"PWR_5V": 0.5}, min_vias_per_transition=2, negotiate=False)
    assert r2["ok"] is True, r2
    assert len(r2["vias"]) >= 2, f"Expected >=2 parallel vias with min_vias_per_transition=2, got {r2['vias']}"


def test_diff_pair_batch_caches_obstacle_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-pair route_diff_pairs() must build centerline base obstacle map ONCE per batch, not 2x per pair."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 50.0, 40.0),
    )
    nets = {
        0: Net(0, ""),
        1: Net(1, "USBD+"),
        2: Net(2, "USBD-"),
        3: Net(3, "CAN_P"),
        4: Net(4, "CAN_N"),
    }
    pads_by_net = {
        1: [
            Pad("U1", "1", 6.0, 10.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 1, "USBD+", pad_type="smd"),
            Pad("J1", "1", 42.0, 10.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 1, "USBD+", pad_type="smd"),
        ],
        2: [
            Pad("U1", "2", 6.0, 11.2, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "USBD-", pad_type="smd"),
            Pad("J1", "2", 42.0, 11.2, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "USBD-", pad_type="smd"),
        ],
        3: [
            Pad("U2", "1", 6.0, 26.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 3, "CAN_P", pad_type="smd"),
            Pad("J2", "1", 42.0, 26.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 3, "CAN_P", pad_type="smd"),
        ],
        4: [
            Pad("U2", "2", 6.0, 27.2, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 4, "CAN_N", pad_type="smd"),
            Pad("J2", "2", 42.0, 27.2, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 4, "CAN_N", pad_type="smd"),
        ],
    }
    pcb = PCBData(board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net, segments=[], vias=[])
    session = RouterSession.from_pcb_data(pcb, track_width=0.2, clearance=0.15, grid_step=0.2)

    orig_build = rs_mod.build_base_obstacle_map
    calls = {"count": 0}

    def _counted_build(*args, **kwargs):
        calls["count"] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(rs_mod, "build_base_obstacle_map", _counted_build)

    res = session.route_diff_pairs(
        [("USBD+", "USBD-"), ("CAN_P", "CAN_N")],
        track_width=0.2,
        diff_pair_gap=0.2,
        clearance=0.15,
    )
    assert res["ok"] is True, res
    assert len(res["routed"]) == 2
    assert calls["count"] == 1, f"Expected exactly 1 cached base obstacle map build for 2 pairs, got {calls['count']}"


def test_sparse_unique_rows_and_lazy_ref_void_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    """v0.27.2 speed upgrades: sparse _unique_rows exactness, lazy ref_void gating, and pcb_data void caching."""
    import numpy as np
    from obstacle_cache import _unique_rows

    # 1) Sparse-extent _unique_rows matches np.unique(axis=0) exactly without giant bitmap scan
    pts = np.array(
        [[10, 20, 0], [10, 20, 0], [3500, 1200, 1], [3500, 1200, 1], [150, 40, 0]],
        dtype=np.int32,
    )
    got = _unique_rows(pts)
    expected = np.unique(pts, axis=0)
    assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, expected.tolist()))

    # 2) Non-sensitive route_nets with avoid_reference_voids=False skips _get_reference_void_zones()
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {0: Net(0, ""), 1: Net(1, "GND"), 2: Net(2, "+5V")}
    pads_by_net = {
        1: [Pad("J1", "1", 2.0, 2.0, 0, 0, 1.0, 1.0, "rect", ["B.Cu"], 1, "GND", pad_type="smd")],
        2: [
            Pad("U1", "1", 5.0, 15.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 2, "+5V", pad_type="smd"),
            Pad("U2", "1", 25.0, 15.0, 0, 0, 0.8, 0.8, "rect", ["F.Cu"], 2, "+5V", pad_type="smd"),
        ],
    }
    zones = [
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(0, 0), (40, 0), (40, 10), (0, 10)], priority=0, clearance=0.2),
        Zone(net_id=1, net_name="GND", layer="B.Cu", polygon=[(0, 22), (40, 22), (40, 30), (0, 30)], priority=0, clearance=0.2),
    ]
    pcb = PCBData(
        board_info=board_info, nets=nets, footprints={}, pads_by_net=pads_by_net,
        segments=[], vias=[], zones=zones,
    )
    s1 = RouterSession.from_pcb_data(pcb, track_width=0.2, clearance=0.15, grid_step=0.25)
    void_calls = {"n": 0}
    orig_voids = s1._get_reference_void_zones

    def _counted_voids(*a, **kw):
        void_calls["n"] += 1
        return orig_voids(*a, **kw)

    monkeypatch.setattr(s1, "_get_reference_void_zones", _counted_voids)
    res_pwr = s1.route_nets(["+5V"], avoid_reference_voids=False, negotiate=False)
    assert res_pwr["ok"] is True
    assert void_calls["n"] == 0, "Non-sensitive batch with avoid_reference_voids=False must not compute ref voids"

    # 3) Explicit ref-void call populates pcb_data cache so a second RouterSession gets an instant cache hit
    v1 = orig_voids()
    assert v1, "Expected cutout voids between y=10 and y=22"
    s2 = RouterSession.from_pcb_data(pcb, track_width=0.2, clearance=0.15, grid_step=0.25)
    v2 = s2._get_reference_void_zones()
    assert len(v2) == len(v1)

