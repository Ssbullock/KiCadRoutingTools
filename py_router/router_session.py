"""Persistent in-process Rust/Python PCB routing session API.

Designed for interactive EDA tools and AI/MCP harnesses (such as `kicad-pilot`):
- Keeps parsed `PCBData`, `GridObstacleMap`, and per-net obstacle caches alive
  in memory across incremental `route_net` / `route_nets` / `rip_net` calls
  (no subprocess startup, no temp `.kicad_pcb` round-trips, no full grid rebuild).
- Exposes native Rust soft-cost penalty zones (e.g. avoid routing under LDOs or
  passive bodies unless forced), `--no-via-in-smd-pad` keepouts, per-net track
  widths with automatic fine-pitch pad neck-down, Rust post-route path cleanup +
  zombie-via pruning, and structured frontier failure diagnostics.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Ensure sibling py_router and rust_router modules are importable regardless of CWD
_PY_ROUTER_DIR = os.path.dirname(os.path.abspath(__file__))
_RUST_ROUTER_DIR = os.path.abspath(os.path.join(_PY_ROUTER_DIR, "..", "rust_router"))
if _PY_ROUTER_DIR not in sys.path:
    sys.path.insert(0, _PY_ROUTER_DIR)
if _RUST_ROUTER_DIR not in sys.path:
    sys.path.insert(0, _RUST_ROUTER_DIR)

import rust_alloc  # noqa: E402,F401

from grid_router import (  # noqa: E402
    GridObstacleMap,
    GridRouter,
    cleanup_grid_path,
    identify_blocking_obstacles,
    prune_zombie_vias,
)
import routing_defaults as defaults  # noqa: E402
from connectivity import (  # noqa: E402
    compute_component_mst_edges,
    get_copper_connected_terminal_groups,
)
from kicad_parser import (  # noqa: E402
    PCBData,
    Pad,
    Segment,
    Via,
    pad_is_plated_through,
    parse_kicad_pcb,
)
from net_queries import expand_pad_layers  # noqa: E402
from obstacle_cache import (  # noqa: E402
    NetObstacleData,
    add_net_obstacles_from_cache,
    build_working_obstacle_map,
    precompute_all_net_obstacles,
    precompute_net_obstacles,
    refresh_net_obstacles,
    remove_net_obstacles_from_cache,
)
from obstacle_map import (  # noqa: E402
    build_base_obstacle_map,
    get_same_net_through_hole_positions,
)
from routing_config import GridCoord, GridRouteConfig, _snap_to_lattice_reach  # noqa: E402
from routing_utils import build_layer_map, pad_rect_halfspan  # noqa: E402

_I32_MAX = 2_147_483_647


@dataclass
class SoftPenaltyZone:
    """Axis-aligned soft-cost penalty rectangle in board mm coordinates."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float
    layers: Optional[List[str]] = None  # None -> all routing layers
    track_cost: int = 4000  # ~4x ortho step penalty
    via_cost: int = 0  # _I32_MAX (or "block") hard-blocks vias inside rect
    owner_refs: Set[str] = field(default_factory=set)  # skipped when routing a net touching these refs


def _coerce_soft_zone(z: Any) -> SoftPenaltyZone:
    if isinstance(z, SoftPenaltyZone):
        return z
    if isinstance(z, dict):
        vc_raw = z.get("via_cost", 0)
        vc = _I32_MAX if str(vc_raw).lower() in ("block", "inf", "hard") else int(vc_raw or 0)
        owners = z.get("owner_refs") or z.get("owners") or ()
        if isinstance(owners, str):
            owners = (owners,)
        return SoftPenaltyZone(
            min_x=float(z["min_x"]),
            min_y=float(z["min_y"]),
            max_x=float(z["max_x"]),
            max_y=float(z["max_y"]),
            layers=list(z["layers"]) if z.get("layers") else None,
            track_cost=int(z.get("track_cost", 4000)),
            via_cost=vc,
            owner_refs=set(owners),
        )
    raise TypeError(f"Unsupported soft penalty zone spec: {type(z)!r}")


def _layer_mask_for(layers: Optional[Sequence[str]], layer_map: Dict[str, int]) -> int:
    if not layers:
        return 0xFFFF_FFFF
    mask = 0
    for name in layers:
        idx = layer_map.get(name)
        if idx is not None and 0 <= idx < 32:
            mask |= 1 << idx
    return mask


def _is_smd_pad(pad: Pad) -> bool:
    pt = (getattr(pad, "pad_type", "") or "").lower()
    if pt == "smd":
        return True
    if pt in ("thru_hole", "np_thru_hole"):
        return False
    return (getattr(pad, "drill", 0.0) or 0.0) <= 0.0 and not pad_is_plated_through(pad)


def _apply_pad_neckdown(
    segments: List[Segment],
    net_pads: Sequence[Pad],
    base_width: float,
    neckdown_radius_mm: float = 0.8,
) -> List[Segment]:
    """Split wide terminal segments near fine-pitch SMD pads into DRC-safe neck-down stubs.

    When a power/wide net (e.g. 0.6 mm) terminates on a fine-pitch SMD pad whose minor
    dimension is narrower than the trace width (e.g. 0.25 mm), the last `neckdown_radius_mm`
    of the terminal segment tapers to `max(base_width, min(pad_minor, seg.width))` while
    keeping the trunk at full width.
    """
    if not segments or not net_pads or neckdown_radius_mm <= 0.0:
        return segments

    fine_pads = [p for p in net_pads if _is_smd_pad(p)]
    if not fine_pads:
        return segments

    out: List[Segment] = []
    tol = 0.06  # mm pad-endpoint match tolerance
    for seg in segments:
        seg_len = math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)
        if seg_len < 1e-4:
            out.append(seg)
            continue

        def _neck_for_point(px: float, py: float, layer: str) -> Optional[float]:
            best_w: Optional[float] = None
            for p in fine_pads:
                if layer not in p.layers and "*.Cu" not in p.layers and "F&B.Cu" not in p.layers:
                    continue
                if abs(px - p.global_x) <= p.size_x * 0.5 + tol and abs(py - p.global_y) <= p.size_y * 0.5 + tol:
                    minor = min(p.size_x, p.size_y)
                    if minor < seg.width - 1e-3:
                        nw = max(base_width, min(minor, seg.width))
                        if nw < seg.width - 1e-3:
                            best_w = nw if best_w is None else min(best_w, nw)
            return best_w

        w_start = _neck_for_point(seg.start_x, seg.start_y, seg.layer)
        w_end = _neck_for_point(seg.end_x, seg.end_y, seg.layer)
        if w_start is None and w_end is None:
            out.append(seg)
            continue

        # Whole segment fits inside neck-down radius -> simply narrow it
        if seg_len <= neckdown_radius_mm * (2.0 if (w_start and w_end) else 1.0) + 0.05:
            nw = min(w for w in (w_start, w_end) if w is not None)
            out.append(Segment(seg.start_x, seg.start_y, seg.end_x, seg.end_y, nw, seg.layer, seg.net_id))
            continue

        ux = (seg.end_x - seg.start_x) / seg_len
        uy = (seg.end_y - seg.start_y) / seg_len
        p_cur = (seg.start_x, seg.start_y)
        p_end = (seg.end_x, seg.end_y)

        if w_start is not None:
            mx = seg.start_x + ux * neckdown_radius_mm
            my = seg.start_y + uy * neckdown_radius_mm
            out.append(Segment(p_cur[0], p_cur[1], mx, my, w_start, seg.layer, seg.net_id))
            p_cur = (mx, my)

        if w_end is not None:
            mx = seg.end_x - ux * neckdown_radius_mm
            my = seg.end_y - uy * neckdown_radius_mm
            out.append(Segment(p_cur[0], p_cur[1], mx, my, seg.width, seg.layer, seg.net_id))
            out.append(Segment(mx, my, p_end[0], p_end[1], w_end, seg.layer, seg.net_id))
        else:
            out.append(Segment(p_cur[0], p_cur[1], p_end[0], p_end[1], seg.width, seg.layer, seg.net_id))

    return out


class RouterSession:
    """Stateful, persistent in-process Rust A* PCB router session."""

    def __init__(
        self,
        pcb_data: PCBData,
        *,
        layers: Optional[List[str]] = None,
        track_width: float = 0.2,
        clearance: float = 0.15,
        via_size: float = 0.6,
        via_drill: float = 0.3,
        grid_step: float = 0.1,
        via_cost: int = 80,
        max_iterations: int = 200_000,
        heuristic_weight: float = 1.9,
        turn_cost: int = 1000,
        no_via_in_smd_pad: bool = True,
        soft_penalty_zones: Optional[Sequence[Any]] = None,
        net_widths: Optional[Dict[str, float]] = None,
        neckdown_radius_mm: float = 0.8,
        source_path: Optional[str] = None,
    ) -> None:
        t0 = time.perf_counter()
        self.pcb_data = pcb_data
        self.source_path = source_path or getattr(pcb_data, "source_path", "") or ""
        if layers is None:
            copper = list(getattr(pcb_data.board_info, "copper_layers", None) or [])
            layers = copper if copper else ["F.Cu", "B.Cu"]

        self.config = GridRouteConfig(
            track_width=float(track_width),
            clearance=float(clearance),
            via_size=float(via_size),
            via_drill=float(via_drill),
            grid_step=float(grid_step),
            via_cost=int(via_cost),
            max_iterations=int(max_iterations),
            heuristic_weight=float(heuristic_weight),
            turn_cost=int(turn_cost),
            layers=list(layers),
        )
        self.coord = GridCoord(self.config.grid_step)
        self.layer_map: Dict[str, int] = build_layer_map(self.config.layers)
        self.name_to_net_id: Dict[str, int] = {
            net.name: nid for nid, net in pcb_data.nets.items() if getattr(net, "name", "")
        }
        self.net_id_to_name: Dict[int, str] = {
            nid: net.name for nid, net in pcb_data.nets.items() if getattr(net, "name", "")
        }
        self.net_widths: Dict[str, float] = {str(k): float(v) for k, v in (net_widths or {}).items()}
        self.neckdown_radius_mm = float(neckdown_radius_mm)
        self.no_via_in_smd_pad = bool(no_via_in_smd_pad)
        self.soft_penalty_zones: List[SoftPenaltyZone] = [
            _coerce_soft_zone(z) for z in (soft_penalty_zones or ())
        ]

        # Track every routable net (any net with >= 2 pads) in the incremental cache
        self._tracked_net_ids: List[int] = sorted(
            nid for nid, pads in pcb_data.pads_by_net.items() if nid > 0 and len(pads) >= 2
        )
        self.base_obstacles: GridObstacleMap = build_base_obstacle_map(
            pcb_data, self.config, self._tracked_net_ids, static_base=True
        )
        self.net_obstacles_cache: Dict[int, NetObstacleData] = precompute_all_net_obstacles(
            pcb_data, self._tracked_net_ids, self.config
        )
        self.working_obstacles: GridObstacleMap = build_working_obstacle_map(
            self.base_obstacles, self.net_obstacles_cache
        )
        if self.no_via_in_smd_pad:
            self._stamp_smd_pad_via_keepouts()

        self.init_ms: float = round((time.perf_counter() - t0) * 1000.0, 2)

    @classmethod
    def from_pcb_file(cls, pcb_path: str, **kwargs: Any) -> "RouterSession":
        pcb_data = parse_kicad_pcb(pcb_path)
        return cls(pcb_data, source_path=pcb_path, **kwargs)

    @classmethod
    def from_pcb_data(cls, pcb_data: PCBData, **kwargs: Any) -> "RouterSession":
        return cls(pcb_data, **kwargs)

    # ------------------------------------------------------------------
    # Configuration mutators (instant, in-memory, no full rebuild)
    # ------------------------------------------------------------------
    def _stamp_smd_pad_via_keepouts(self) -> None:
        rects: List[Tuple[int, int, int, int]] = []
        gs = self.config.grid_step
        for pads in self.pcb_data.pads_by_net.values():
            for pad in pads:
                if not _is_smd_pad(pad):
                    continue
                hx, hy = pad_rect_halfspan(pad)
                # Shrink slightly so a via strictly outside the SMD pad boundary isn't over-blocked,
                # while any via center landing inside the SMD pad rectangle is strictly forbidden.
                x0 = self.coord.to_grid(pad.global_x - max(0.0, hx - gs * 0.1), pad.global_y - max(0.0, hy - gs * 0.1))
                x1 = self.coord.to_grid(pad.global_x + max(0.0, hx - gs * 0.1), pad.global_y + max(0.0, hy - gs * 0.1))
                rects.append((min(x0[0], x1[0]), min(x0[1], x1[1]), max(x0[0], x1[0]), max(x0[1], x1[1])))
        self.working_obstacles.clear_smd_pad_via_keepouts()
        if rects:
            self.working_obstacles.add_smd_pad_via_keepouts_batch(rects)

    def enable_no_via_in_smd_pad(self, enabled: bool = True) -> None:
        self.no_via_in_smd_pad = bool(enabled)
        if self.no_via_in_smd_pad:
            self._stamp_smd_pad_via_keepouts()
        else:
            self.working_obstacles.clear_smd_pad_via_keepouts()

    def set_soft_penalty_zones(self, zones: Sequence[Any]) -> None:
        self.soft_penalty_zones = [_coerce_soft_zone(z) for z in zones]

    def set_net_widths(self, width_map: Dict[str, float], neckdown_radius_mm: Optional[float] = None) -> None:
        for k, v in width_map.items():
            self.net_widths[str(k)] = float(v)
        if neckdown_radius_mm is not None:
            self.neckdown_radius_mm = float(neckdown_radius_mm)

    def _apply_soft_zones_for_net(self, net_id: int) -> None:
        self.working_obstacles.clear_soft_penalty_zones()
        if not self.soft_penalty_zones:
            return
        net_owner_refs = {
            p.component_ref for p in self.pcb_data.pads_by_net.get(net_id, []) if p.component_ref
        }
        batch: List[Tuple[int, int, int, int, int, int, int]] = []
        for z in self.soft_penalty_zones:
            if z.owner_refs and (z.owner_refs & net_owner_refs):
                continue
            gx0, gy0 = self.coord.to_grid(z.min_x, z.min_y)
            gx1, gy1 = self.coord.to_grid(z.max_x, z.max_y)
            lmask = _layer_mask_for(z.layers, self.layer_map)
            if lmask == 0:
                continue
            batch.append((min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1), lmask, z.track_cost, z.via_cost))
        if batch:
            self.working_obstacles.add_soft_penalty_zones_batch(batch)

    def _track_margin_for_width(self, width_mm: float) -> float:
        extra_half = max(0.0, (width_mm - self.config.track_width) / 2.0)
        if extra_half <= 1e-6:
            return 0.0
        e = extra_half / self.config.grid_step
        margin = float(math.ceil(e))
        return _snap_to_lattice_reach(margin, e)

    # ------------------------------------------------------------------
    # Incremental rip & external copper sync
    # ------------------------------------------------------------------
    def rip_net(self, net_name: str) -> Dict[str, Any]:
        """Remove all unlocked segments and vias for `net_name` and update the live grid incrementally."""
        net_id = self.name_to_net_id.get(net_name)
        if net_id is None:
            return {"ok": False, "error": f"Unknown net '{net_name}'"}
        removed_segs = [s for s in self.pcb_data.segments if s.net_id == net_id and not s.locked and not s.graphic]
        removed_vias = [v for v in self.pcb_data.vias if v.net_id == net_id and not v.locked]
        self.pcb_data.segments = [s for s in self.pcb_data.segments if s not in removed_segs]
        self.pcb_data.vias = [v for v in self.pcb_data.vias if v not in removed_vias]
        if net_id in self.net_obstacles_cache:
            refresh_net_obstacles(
                self.working_obstacles, self.net_obstacles_cache, self.pcb_data, self.config, [net_id]
            )
        return {
            "ok": True,
            "net": net_name,
            "removed_segments": len(removed_segs),
            "removed_vias": len(removed_vias),
        }

    # ------------------------------------------------------------------
    # Frontier blocker attribution via Rust `identify_blocking_obstacles`
    # ------------------------------------------------------------------
    def _attribute_frontier_blockers(
        self,
        net_id: int,
        blocked_cells: Sequence[Tuple[int, int, int]],
        closest_grid: Tuple[int, int, int],
        max_cells: int = 800,
    ) -> List[Dict[str, Any]]:
        if not blocked_cells:
            return []
        sample = list(blocked_cells[:max_cells])
        blocked_arr = np.asarray(sample, dtype=np.int64).reshape(-1, 3)

        seg_rows = []
        for s in self.pcb_data.segments:
            if s.net_id == net_id or s.net_id <= 0:
                continue
            lidx = self.layer_map.get(s.layer)
            if lidx is None:
                continue
            gx1, gy1 = self.coord.to_grid(s.start_x, s.start_y)
            gx2, gy2 = self.coord.to_grid(s.end_x, s.end_y)
            seg_rows.append((gx1, gy1, gx2, gy2, lidx, s.net_id))
        seg_arr = (
            np.asarray(seg_rows, dtype=np.int64).reshape(-1, 6)
            if seg_rows
            else np.zeros((0, 6), dtype=np.int64)
        )

        via_rows = []
        for v in self.pcb_data.vias:
            if v.net_id == net_id or v.net_id <= 0:
                continue
            gx, gy = self.coord.to_grid(v.x, v.y)
            via_rows.append((gx, gy, v.net_id))
        via_arr = (
            np.asarray(via_rows, dtype=np.int64).reshape(-1, 3)
            if via_rows
            else np.zeros((0, 3), dtype=np.int64)
        )

        pad_rows = []
        exp_pad_extra = int(math.ceil((self.config.track_width / 2.0 + self.config.clearance) / self.config.grid_step))
        for nid, pads in self.pcb_data.pads_by_net.items():
            if nid == net_id or nid <= 0:
                continue
            for p in pads:
                gx, gy = self.coord.to_grid(p.global_x, p.global_y)
                hx, hy = pad_rect_halfspan(p)
                ex = int(math.ceil(hx / self.config.grid_step)) + exp_pad_extra
                ey = int(math.ceil(hy / self.config.grid_step)) + exp_pad_extra
                lmask = _layer_mask_for(expand_pad_layers(p.layers, self.config.layers), self.layer_map)
                pad_rows.append((gx, gy, ex, ey, nid, lmask))
        pad_arr = (
            np.asarray(pad_rows, dtype=np.int64).reshape(-1, 6)
            if pad_rows
            else np.zeros((0, 6), dtype=np.int64)
        )

        seg_exp = max(1, int(math.ceil((self.config.track_width + self.config.clearance) / self.config.grid_step)))
        via_exp = max(
            1, int(math.ceil((self.config.via_size / 2.0 + self.config.track_width / 2.0 + self.config.clearance) / self.config.grid_step))
        )
        counts = identify_blocking_obstacles(
            blocked_arr, seg_arr, via_arr, pad_arr, seg_exp, via_exp, len(self.config.layers)
        )
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:8]
        return [
            {"net_id": int(nid), "net": self.net_id_to_name.get(int(nid), f"net_{nid}"), "hits": int(cnt)}
            for nid, cnt in ranked
        ]

    # ------------------------------------------------------------------
    # Single-net & batch routing on the live persistent obstacle map
    # ------------------------------------------------------------------
    def _path_to_copper(
        self,
        path: Sequence[Tuple[int, int, int]],
        net_id: int,
        width_mm: float,
        existing_th_xy: Set[Tuple[int, int]],
    ) -> Tuple[List[Segment], List[Via]]:
        segs: List[Segment] = []
        vias: List[Via] = []
        if len(path) < 2:
            return segs, vias

        top_layer = self.config.layers[0]
        bot_layer = self.config.layers[-1]
        for i in range(len(path) - 1):
            gx1, gy1, l1 = path[i]
            gx2, gy2, l2 = path[i + 1]
            if l1 != l2:
                if (gx1, gy1) not in existing_th_xy:
                    vx, vy = self.coord.to_float(gx1, gy1)
                    vias.append(Via(vx, vy, self.config.via_size, self.config.via_drill, [top_layer, bot_layer], net_id))
            else:
                if gx1 == gx2 and gy1 == gy2:
                    continue
                x1, y1 = self.coord.to_float(gx1, gy1)
                x2, y2 = self.coord.to_float(gx2, gy2)
                segs.append(Segment(x1, y1, x2, y2, width_mm, self.config.layers[l1], net_id))
        return segs, vias

    def _pad_grid_terminals(self, pad: Pad) -> List[Tuple[int, int, int]]:
        gx, gy = self.coord.to_grid(pad.global_x, pad.global_y)
        pl = expand_pad_layers(pad.layers, self.config.layers)
        out = []
        for lname in pl:
            lidx = self.layer_map.get(lname)
            if lidx is not None:
                out.append((gx, gy, lidx))
        return out

    def route_net(
        self,
        net_name: str,
        *,
        width_mm: Optional[float] = None,
        via_cost: Optional[int] = None,
        max_iterations: Optional[int] = None,
        rip_existing: bool = False,
        cleanup: bool = True,
        neckdown: bool = True,
    ) -> Dict[str, Any]:
        """Route a single net (2-pin or multi-pin MST) on the persistent in-memory obstacle map."""
        t0 = time.perf_counter()
        net_id = self.name_to_net_id.get(net_name)
        if net_id is None:
            return {"ok": False, "net": net_name, "error": f"Unknown net '{net_name}'"}

        pads = self.pcb_data.pads_by_net.get(net_id, [])
        if len(pads) < 2:
            return {"ok": True, "net": net_name, "already_routed": True, "segments": [], "vias": [], "elapsed_ms": 0.0}

        if rip_existing:
            self.rip_net(net_name)

        eff_width = float(width_mm if width_mm is not None else self.net_widths.get(net_name, self.config.track_width))
        track_margin = self._track_margin_for_width(eff_width)
        eff_via_cost = int(via_cost if via_cost is not None else self.config.via_cost)
        eff_max_iter = int(max_iterations if max_iterations is not None else self.config.max_iterations)

        # Ensure this net is in cache, then temporarily unstamp its own obstacles before searching
        if net_id not in self.net_obstacles_cache:
            self.net_obstacles_cache[net_id] = precompute_net_obstacles(self.pcb_data, net_id, self.config)
            add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[net_id])
        remove_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[net_id])

        new_segments: List[Segment] = []
        new_vias: List[Via] = []
        total_iterations = 0
        failure_diag: Optional[Dict[str, Any]] = None

        try:
            self._apply_soft_zones_for_net(net_id)

            # Register same-net through-hole pads as free vias (zero-cost layer transitions)
            self.working_obstacles.clear_free_vias()
            th_positions = get_same_net_through_hole_positions(self.pcb_data, net_id, self.config)
            th_xy_set = set(th_positions)
            if th_positions:
                self.working_obstacles.add_free_vias_batch(list(th_positions))

            # Build terminal list uniformly for both 2-pin and multi-pin nets:
            # [(gx, gy, primary_layer_idx, orig_x, orig_y, pad)] + all copper layer indices per pad.
            pad_info: List[Tuple[int, int, int, float, float, Pad]] = []
            pad_all_grid: List[List[Tuple[int, int, int]]] = []
            for p in pads:
                g_pts = self._pad_grid_terminals(p)
                if not g_pts:
                    continue
                gx, gy, primary_l = g_pts[0]
                pad_info.append((gx, gy, primary_l, p.global_x, p.global_y, p))
                pad_all_grid.append(g_pts)

            if len(pad_info) < 2:
                return {
                    "ok": True,
                    "net": net_name,
                    "already_routed": True,
                    "segments": [],
                    "vias": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            components = get_copper_connected_terminal_groups(self.pcb_data, net_id, pad_info)
            unique_comps = set(components.values()) if components else set(range(len(pad_info)))
            if len(unique_comps) <= 1:
                return {
                    "ok": True,
                    "net": net_name,
                    "already_routed": True,
                    "segments": [],
                    "vias": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            positions = [(row[3], row[4]) for row in pad_info]
            mst_edges = compute_component_mst_edges(positions, components)
            via_cost_scaled = int(eff_via_cost * 1000 * (0.1 / self.config.grid_step))
            router = GridRouter(
                via_cost=via_cost_scaled,
                h_weight=self.config.heuristic_weight,
                turn_cost=self.config.turn_cost,
            )

            # Group grid points by component so multi-pin nets can tap into any already-routed
            # branch of the spanned tree (Steiner-like tapping!).
            comp_of_term: Dict[int, int] = {i: components.get(i, i) for i in range(len(pad_info))}
            comp_grid_pts: Dict[int, List[Tuple[int, int, int]]] = {}
            for i, g_pts in enumerate(pad_all_grid):
                comp_grid_pts.setdefault(comp_of_term[i], []).extend(g_pts)
            # Track exact off-grid pad centers by (gx, gy) for tie-in stubs
            exact_xy_by_grid: Dict[Tuple[int, int], Tuple[float, float]] = {
                (row[0], row[1]): (row[3], row[4]) for row in pad_info
            }

            for idx_a, idx_b, _dist in mst_edges:
                comp_a = comp_of_term[idx_a]
                comp_b = comp_of_term[idx_b]
                if comp_a == comp_b:
                    continue
                sources = list(dict.fromkeys(comp_grid_pts.get(comp_a, pad_all_grid[idx_a])))
                targets = list(dict.fromkeys(comp_grid_pts.get(comp_b, pad_all_grid[idx_b])))
                if not sources or not targets:
                    continue

                # Add pad center + small inner-pad cells to source_target_cells so fine-pitch
                # pads whose center is slightly off-grid can always step cleanly onto the grid.
                self.working_obstacles.clear_source_target_cells()
                exempt_xy: List[Tuple[int, int]] = []
                for gx, gy, lidx in sources + targets:
                    self.working_obstacles.add_source_target_cell(gx, gy, lidx)
                    exempt_xy.append((gx, gy))
                exempt_r = max(2, int(math.ceil(0.5 / self.config.grid_step)))
                self.working_obstacles.set_endpoint_exempt(exempt_xy, exempt_r)

                raw_path, iters, diag = router.route_with_diagnostics(
                    self.working_obstacles,
                    sources,
                    targets,
                    eff_max_iter,
                    track_margin=track_margin,
                    max_iterations_ceiling=max(eff_max_iter * 3, 600_000),
                    grace_tranches=2,
                )
                total_iterations += int(iters)
                if raw_path is None:
                    cx, cy, cl = diag["closest_point"]
                    cx_mm, cy_mm = self.coord.to_float(cx, cy)
                    cl_name = self.config.layers[cl] if 0 <= cl < len(self.config.layers) else str(cl)
                    blockers = self._attribute_frontier_blockers(
                        net_id, diag.get("blocked_cells") or [], (cx, cy, cl)
                    )
                    failure_diag = {
                        "net": net_name,
                        "reason": diag["reason"],
                        "closest_point_mm": [round(cx_mm, 3), round(cy_mm, 3), cl_name],
                        "progress_ratio": round(float(diag["progress_ratio"]), 3),
                        "iterations": int(iters),
                        "cells_expanded": int(diag["cells_expanded"]),
                        "via_blocked_count": len(diag.get("via_blocked_cells") or []),
                        "blocking_nets": blockers,
                    }
                    break

                path = cleanup_grid_path(raw_path, self.working_obstacles, track_margin) if cleanup else raw_path
                segs, vias = self._path_to_copper(path, net_id, eff_width, th_xy_set)
                # Snap exact off-grid pad centers at start/end of the path so KiCad sees 100% contact
                for end_pt in (path[0], path[-1]):
                    exy = exact_xy_by_grid.get((end_pt[0], end_pt[1]))
                    if exy is not None:
                        sx, sy = self.coord.to_float(end_pt[0], end_pt[1])
                        if math.hypot(exy[0] - sx, exy[1] - sy) > 1e-4:
                            segs.append(Segment(exy[0], exy[1], sx, sy, eff_width, self.config.layers[end_pt[2]], net_id))
                new_segments.extend(segs)
                new_vias.extend(vias)
                # Merge comp_b into comp_a AND add newly routed grid path cells for subsequent taps
                merged_pts = comp_grid_pts.setdefault(comp_a, [])
                merged_pts.extend(comp_grid_pts.get(comp_b, []))
                merged_pts.extend(raw_path)
                for k, cval in list(comp_of_term.items()):
                    if cval == comp_b:
                        comp_of_term[k] = comp_a

            if failure_diag is None:
                if neckdown and eff_width > self.config.track_width + 1e-3:
                    new_segments = _apply_pad_neckdown(
                        new_segments, pads, self.config.track_width, self.neckdown_radius_mm
                    )

                # Run Rust zombie-via pruner on this net's combined copper
                if new_vias:
                    seg_tuples = [
                        (s.start_x, s.start_y, s.end_x, s.end_y, self.layer_map[s.layer], s.net_id)
                        for s in ([x for x in self.pcb_data.segments if x.net_id == net_id] + new_segments)
                        if s.layer in self.layer_map
                    ]
                    via_tuples = [(v.x, v.y, v.net_id) for v in new_vias]
                    pad_tuples = [
                        (
                            p.global_x,
                            p.global_y,
                            pad_rect_halfspan(p)[0],
                            pad_rect_halfspan(p)[1],
                            _layer_mask_for(expand_pad_layers(p.layers, self.config.layers), self.layer_map),
                            p.net_id,
                        )
                        for p in pads
                    ]
                    zombies = set(prune_zombie_vias(seg_tuples, via_tuples, pad_tuples, 0.06))
                    if zombies:
                        new_vias = [v for idx, v in enumerate(new_vias) if idx not in zombies]

                # Commit to persistent pcb_data
                self.pcb_data.segments.extend(new_segments)
                self.pcb_data.vias.extend(new_vias)
                # Recompute this net's obstacle cache with the newly added copper
                self.net_obstacles_cache[net_id] = precompute_net_obstacles(self.pcb_data, net_id, self.config)

        finally:
            self.working_obstacles.clear_source_target_cells()
            self.working_obstacles.clear_endpoint_exempt()
            self.working_obstacles.clear_free_vias()
            self.working_obstacles.clear_soft_penalty_zones()
            # Always restore this net's obstacles (either updated or original) to keep refcounts balanced!
            add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[net_id])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if failure_diag is not None:
            return {
                "ok": False,
                "net": net_name,
                "iterations": total_iterations,
                "diagnostics": failure_diag,
                "elapsed_ms": elapsed_ms,
            }

        return {
            "ok": True,
            "net": net_name,
            "iterations": total_iterations,
            "segments": [
                {
                    "net": net_name,
                    "layer": s.layer,
                    "width_mm": round(s.width, 4),
                    "start_mm": [round(s.start_x, 4), round(s.start_y, 4)],
                    "end_mm": [round(s.end_x, 4), round(s.end_y, 4)],
                }
                for s in new_segments
            ],
            "vias": [
                {
                    "net": net_name,
                    "x_mm": round(v.x, 4),
                    "y_mm": round(v.y, 4),
                    "size_mm": round(v.size, 4),
                    "drill_mm": round(v.drill, 4),
                }
                for v in new_vias
            ],
            "elapsed_ms": elapsed_ms,
        }

    def _restore_net_copper(self, net_name: str, segs: List[Segment], vias: List[Via]) -> None:
        """Atomically restore a net's saved copper snapshot and refresh its obstacle cache."""
        net_id = self.name_to_net_id.get(net_name)
        if net_id is None:
            return
        self.pcb_data.segments = [s for s in self.pcb_data.segments if s.net_id != net_id or s.locked or s.graphic]
        self.pcb_data.vias = [v for v in self.pcb_data.vias if v.net_id != net_id or v.locked]
        self.pcb_data.segments.extend(segs)
        self.pcb_data.vias.extend(vias)
        if net_id in self.net_obstacles_cache:
            refresh_net_obstacles(
                self.working_obstacles, self.net_obstacles_cache, self.pcb_data, self.config, [net_id]
            )

    def route_nets(
        self,
        net_names: Sequence[str],
        *,
        rip_existing: bool = False,
        net_widths: Optional[Dict[str, float]] = None,
        soft_penalty_zones: Optional[Sequence[Any]] = None,
        via_cost: Optional[int] = None,
        max_iterations: Optional[int] = None,
        max_ripup: int = 2,
        cleanup: bool = True,
        neckdown: bool = True,
    ) -> Dict[str, Any]:
        """Route a batch of nets sequentially on the persistent in-memory obstacle map.

        When `max_ripup > 0`, any failed net whose Rust frontier diagnostics identify a
        blocking net from THIS batch triggers an atomic in-memory rip-and-reroute swap
        (rip blocker -> route failed net -> re-route blocker; rollback if either fails).
        """
        t0 = time.perf_counter()
        if net_widths:
            self.set_net_widths(net_widths)
        if soft_penalty_zones is not None:
            self.set_soft_penalty_zones(soft_penalty_zones)

        # Route shorter / simpler 2-pin nets and wider trunks cleanly, tracking per-net outputs
        routed_by_net: Dict[str, Dict[str, Any]] = {}
        failed_list: List[str] = []
        diagnostics: Dict[str, Any] = {}

        # Sort by pad-count ascending for 2-pin vs multi-pin? Preserve caller order so power-trunks-first works!
        for name in net_names:
            res = self.route_net(
                name,
                via_cost=via_cost,
                max_iterations=max_iterations,
                rip_existing=rip_existing,
                cleanup=cleanup,
                neckdown=neckdown,
            )
            if res.get("ok"):
                routed_by_net[name] = res
            else:
                failed_list.append(name)
                diagnostics[name] = res.get("diagnostics") or {"error": res.get("error", "failed")}

        # Fast in-memory intra-batch rip-up & reroute for failed nets blocked by an earlier net in this batch
        if failed_list and max_ripup > 0 and routed_by_net:
            still_failed: List[str] = []
            for fname in failed_list:
                diag = diagnostics.get(fname) or {}
                blockers = [
                    b["net"]
                    for b in (diag.get("blocking_nets") or [])
                    if b.get("net") in routed_by_net and b.get("net") != fname
                ][:max_ripup]
                rescued = False
                for bname in blockers:
                    bid = self.name_to_net_id.get(bname)
                    if bid is None:
                        continue
                    saved_segs = [s for s in self.pcb_data.segments if s.net_id == bid and not s.locked and not s.graphic]
                    saved_vias = [v for v in self.pcb_data.vias if v.net_id == bid and not v.locked]
                    self.rip_net(bname)
                    r_f = self.route_net(
                        fname,
                        via_cost=via_cost,
                        max_iterations=max_iterations,
                        rip_existing=False,
                        cleanup=cleanup,
                        neckdown=neckdown,
                    )
                    if r_f.get("ok"):
                        r_b = self.route_net(
                            bname,
                            via_cost=via_cost,
                            max_iterations=max_iterations,
                            rip_existing=False,
                            cleanup=cleanup,
                            neckdown=neckdown,
                        )
                        if r_b.get("ok"):
                            routed_by_net[fname] = r_f
                            routed_by_net[bname] = r_b
                            diagnostics.pop(fname, None)
                            rescued = True
                            break
                        # Re-routing blocker failed -> roll back failed net and restore blocker
                        self.rip_net(fname)
                    self._restore_net_copper(bname, saved_segs, saved_vias)
                if not rescued:
                    still_failed.append(fname)
            failed_list = still_failed

        routed = [n for n in net_names if n in routed_by_net]
        all_segments: List[Dict[str, Any]] = []
        all_vias: List[Dict[str, Any]] = []
        for n in routed:
            all_segments.extend(routed_by_net[n].get("segments") or [])
            all_vias.extend(routed_by_net[n].get("vias") or [])

        return {
            "ok": len(failed_list) == 0,
            "routed": routed,
            "failed": failed_list,
            "segments": all_segments,
            "vias": all_vias,
            "diagnostics": diagnostics,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
