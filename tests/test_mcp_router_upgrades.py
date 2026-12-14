"""End-to-end tests for KiCadRoutingTools MCP / kicad-pilot upgrades (#1-#5):
1. Persistent in-process RouterSession (incremental route + rip without rebuild)
2. Native Rust soft-cost penalty zones (avoid when detour open, traverse when forced)
3. Structured Rust A* frontier diagnostics + blocker net attribution
4. Native --no-via-in-smd-pad guard + per-net widths & fine-pitch pad neck-down
5. Rust post-route path cleanup (staircase shortcut + via-bounce removal) & zombie-via pruning
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py_router"))
sys.path.insert(0, str(ROOT / "rust_router"))

import pytest

from grid_router import (
    GridObstacleMap,
    GridRouter,
    cleanup_grid_path,
    prune_zombie_vias,
)
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via
from router_session import RouterSession, SoftPenaltyZone, _apply_pad_neckdown


def _make_synthetic_board() -> PCBData:
    """Build a small 40x30 mm 2-layer synthetic PCBData for deterministic tests."""
    board_info = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 30.0),
    )
    nets = {
        0: Net(0, ""),
        1: Net(1, "SIG_A"),
        2: Net(2, "PWR_12V"),
        3: Net(3, "BLOCKER"),
        4: Net(4, "BLOCKED_SIG"),
    }
    pads_by_net = {
        1: [
            Pad("U1", "1", 5.0, 15.0, 0.0, 0.0, 0.8, 0.8, "rect", ["F.Cu"], 1, "SIG_A", pad_type="smd"),
            Pad("U2", "1", 25.0, 15.0, 0.0, 0.0, 0.8, 0.8, "rect", ["F.Cu"], 1, "SIG_A", pad_type="smd"),
        ],
        2: [
            Pad("J1", "1", 5.0, 5.0, 0.0, 0.0, 1.5, 1.5, "circle", ["*.Cu"], 2, "PWR_12V", drill=0.8, pad_type="thru_hole"),
            Pad("U3", "1", 25.0, 5.0, 0.0, 0.0, 0.25, 0.6, "rect", ["F.Cu"], 2, "PWR_12V", pad_type="smd"),
        ],
        3: [
            Pad("R1", "1", 30.0, 20.0, 0.0, 0.0, 0.6, 0.6, "rect", ["F.Cu"], 3, "BLOCKER", pad_type="smd"),
            Pad("R2", "1", 38.0, 20.0, 0.0, 0.0, 0.6, 0.6, "rect", ["F.Cu"], 3, "BLOCKER", pad_type="smd"),
        ],
        4: [
            Pad("U4", "1", 5.0, 25.0, 0.0, 0.0, 0.6, 0.6, "rect", ["F.Cu"], 4, "BLOCKED_SIG", pad_type="smd"),
            Pad("U5", "1", 35.0, 25.0, 0.0, 0.0, 0.6, 0.6, "rect", ["F.Cu"], 4, "BLOCKED_SIG", pad_type="smd"),
        ],
    }
    return PCBData(
        board_info=board_info,
        nets=nets,
        footprints={},
        pads_by_net=pads_by_net,
        segments=[],
        vias=[],
    )


def test_soft_penalty_zone_avoids_when_open_and_traverses_when_forced() -> None:
    obs = GridObstacleMap(2)
    router = GridRouter(via_cost=50000, h_weight=1.0, turn_cost=200)

    # Soft penalty box directly on the straight line y=15, x in [10..20] on layer 0
    obs.add_soft_penalty_zone(10, 12, 20, 18, 1 << 0, 8000, 0)
    path_detour, _iters, diag = router.route_with_diagnostics(
        obs, [(5, 15, 0)], [(25, 15, 0)], 50000
    )
    assert path_detour is not None
    assert diag["reason"] == "found"
    # Route should detour outside the soft zone y in [12..18] when x in [10..20]
    inside_detour = [pt for pt in path_detour if 10 <= pt[0] <= 20 and 12 <= pt[1] <= 18 and pt[2] == 0]
    assert len(inside_detour) == 0, f"Expected A* to avoid soft penalty zone, got {inside_detour}"

    # Now seal a 0..30 x 5..25 box on BOTH layers and hard-block x=15 everywhere OUTSIDE y in [14..16]
    # -> router MUST pass through the soft zone at x=15, y in [14..16]!
    for x in range(0, 31):
        for lyr in (0, 1):
            obs.add_blocked_cell(x, 5, lyr)
            obs.add_blocked_cell(x, 25, lyr)
    for y in range(5, 26):
        for lyr in (0, 1):
            obs.add_blocked_cell(0, y, lyr)
            obs.add_blocked_cell(30, y, lyr)
        obs.add_blocked_cell(15, y, 1)
        if y < 14 or y > 16:
            obs.add_blocked_cell(15, y, 0)
    path_forced, _, diag2 = router.route_with_diagnostics(
        obs, [(5, 15, 0)], [(25, 15, 0)], 50000
    )
    assert path_forced is not None, "Soft penalty zone must still be traversable when no detour exists"
    assert diag2["reason"] == "found"
    assert any(10 <= pt[0] <= 20 and 14 <= pt[1] <= 16 for pt in path_forced)


def test_no_via_in_smd_pad_keepout() -> None:
    obs = GridObstacleMap(2)
    # Mark SMD pad interior [4..6] x [4..6] as via keepout
    obs.add_smd_pad_via_keepout_rect(4, 4, 6, 6)
    router = GridRouter(via_cost=1000, h_weight=1.0, turn_cost=200)

    # Source on F.Cu at (5,5) inside SMD pad, target on B.Cu at (15,5)
    path, _, diag = router.route_with_diagnostics(obs, [(5, 5, 0)], [(15, 5, 1)], 20000)
    assert path is not None and diag["reason"] == "found"
    via_pts = [(path[i][0], path[i][1]) for i in range(len(path) - 1) if path[i][2] != path[i + 1][2]]
    assert via_pts, "Expected at least one via to switch from F.Cu to B.Cu"
    for vx, vy in via_pts:
        assert not (4 <= vx <= 6 and 4 <= vy <= 6), f"Via dropped inside SMD pad keepout at {(vx, vy)}"


def test_rust_path_cleanup_and_zombie_via_pruner() -> None:
    obs = GridObstacleMap(2)
    raw = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 2, 0),
        (2, 2, 1), (2, 2, 0),  # zero-travel via bounce
        (3, 2, 0), (4, 2, 0), (5, 2, 0),
    ]
    cleaned = cleanup_grid_path(raw, obs, 0.0)
    assert cleaned == [(0, 0, 0), (2, 2, 0), (5, 2, 0)]

    zombies = prune_zombie_vias(
        segments=[(0.0, 0.0, 5.0, 0.0, 0, 1), (5.0, 0.0, 5.0, 5.0, 1, 1)],
        vias=[(0.0, 0.0, 1), (5.0, 0.0, 1)],
        pads=[],
        tol_mm=0.05,
    )
    assert zombies == [0]


def test_router_session_end_to_end_incremental_neckdown_and_diagnostics() -> None:
    pcb = _make_synthetic_board()
    # Add a BLOCKER box completely enclosing pad U5 at (35, 25) on BOTH layers so BLOCKED_SIG must fail!
    for lyr in ("F.Cu", "B.Cu"):
        pcb.segments.extend([
            Segment(33.5, 23.5, 36.5, 23.5, 0.4, lyr, 3),
            Segment(36.5, 23.5, 36.5, 26.5, 0.4, lyr, 3),
            Segment(36.5, 26.5, 33.5, 26.5, 0.4, lyr, 3),
            Segment(33.5, 26.5, 33.5, 23.5, 0.4, lyr, 3),
        ])

    session = RouterSession.from_pcb_data(
        pcb,
        track_width=0.2,
        clearance=0.15,
        via_size=0.6,
        via_drill=0.3,
        grid_step=0.2,
        no_via_in_smd_pad=True,
        soft_penalty_zones=[
            SoftPenaltyZone(min_x=11.0, min_y=12.0, max_x=19.0, max_y=18.0, layers=["F.Cu"], track_cost=8000, owner_refs={"U99"})
        ],
        net_widths={"PWR_12V": 0.6},
        neckdown_radius_mm=0.8,
    )

    # 1. Route SIG_A and PWR_12V incrementally in one persistent session
    res = session.route_nets(["SIG_A", "PWR_12V"])
    assert res["ok"] is True, res
    assert res["routed"] == ["SIG_A", "PWR_12V"]

    # Verify SIG_A detoured around the soft penalty box [11..19] x [12..18]
    sig_segs = [s for s in res["segments"] if s["net"] == "SIG_A"]
    assert sig_segs
    for s in sig_segs:
        mx = 0.5 * (s["start_mm"][0] + s["end_mm"][0])
        my = 0.5 * (s["start_mm"][1] + s["end_mm"][1])
        assert not (11.5 <= mx <= 18.5 and 12.5 <= my <= 17.5 and s["layer"] == "F.Cu"), (
            f"SIG_A routed through soft penalty zone: {s}"
        )

    # Verify PWR_12V has both 0.6mm trunk AND <= 0.25mm neck-down segment at fine SMD pad U3.1
    pwr_widths = sorted({round(s["width_mm"], 3) for s in res["segments"] if s["net"] == "PWR_12V"})
    assert 0.6 in pwr_widths, f"Expected 0.6mm trunk width in {pwr_widths}"
    assert any(w <= 0.251 for w in pwr_widths), f"Expected fine-pitch pad neck-down width <= 0.25mm in {pwr_widths}"

    # 2. Incremental rip_net + re-route SIG_A without rebuilding the session
    rip_info = session.rip_net("SIG_A")
    assert rip_info["ok"] is True and rip_info["removed_segments"] > 0
    reroute = session.route_net("SIG_A")
    assert reroute["ok"] is True and len(reroute["segments"]) > 0

    # 3. Structured Rust frontier diagnostics on impossible net BLOCKED_SIG
    fail = session.route_net("BLOCKED_SIG", max_iterations=50000)
    assert fail["ok"] is False
    diag = fail["diagnostics"]
    assert diag["reason"] in ("exhausted", "iteration_cap")
    assert len(diag["closest_point_mm"]) == 3
    blocker_names = [b["net"] for b in diag["blocking_nets"]]
    assert "BLOCKER" in blocker_names, f"Expected BLOCKER in frontier attribution, got {diag}"
