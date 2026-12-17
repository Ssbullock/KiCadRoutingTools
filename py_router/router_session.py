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

import contextlib
import fnmatch
import io
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

# Ensure sibling py_router and rust_router modules are importable regardless of CWD
_PY_ROUTER_DIR = os.path.dirname(os.path.abspath(__file__))
_RUST_ROUTER_DIR = os.path.abspath(os.path.join(_PY_ROUTER_DIR, "..", "rust_router"))
if _PY_ROUTER_DIR not in sys.path:
    sys.path.insert(0, _PY_ROUTER_DIR)
if _RUST_ROUTER_DIR not in sys.path:
    sys.path.insert(0, _RUST_ROUTER_DIR)

import rust_alloc  # noqa: E402,F401

import grid_router as _grid_router_mod  # noqa: E402
from grid_router import (  # noqa: E402
    GridObstacleMap,
    GridRouter,
    cleanup_grid_path,
    identify_blocking_obstacles,
    prune_zombie_vias,
)
_RUST_PLAN_SEARCH = getattr(_grid_router_mod, "plan_search", None)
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
        owners_set: Set[str] = set()
        for k in ("owner_refs", "owners", "exclude_refs"):
            val = z.get(k)
            if isinstance(val, str) and val:
                owners_set.add(val)
            elif val:
                owners_set.update(str(x) for x in val if x)
        if z.get("ref"):
            owners_set.add(str(z["ref"]))
        layers_val = z.get("layers")
        if not layers_val and z.get("layer"):
            layers_val = [str(z["layer"])]
        min_x = float(z["min_x"] if "min_x" in z else z["x_min"])
        min_y = float(z["min_y"] if "min_y" in z else z["y_min"])
        max_x = float(z["max_x"] if "max_x" in z else z["x_max"])
        max_y = float(z["max_y"] if "max_y" in z else z["y_max"])
        tc = int(z["track_cost"] if "track_cost" in z else z.get("penalty", 4000))
        return SoftPenaltyZone(
            min_x=min(min_x, max_x),
            min_y=min(min_y, max_y),
            max_x=max(min_x, max_x),
            max_y=max(min_y, max_y),
            layers=list(layers_val) if layers_val else None,
            track_cost=tc,
            via_cost=vc,
            owner_refs=owners_set,
        )
    raise TypeError(f"Unsupported soft penalty zone spec: {type(z)!r}")


_BUS_INDEXED_RE = re.compile(r"^/?([A-Za-z][A-Za-z0-9_/-]*?)[_-]?(\d+)$")
_BUS_PROTO_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^/?(.+?[_/])?(spi\d*)[_/](?:mosi|miso|sck|sclk|clk|n?cs\d*|n?ss\d*|io\d+)$", re.IGNORECASE), "spi"),
    (re.compile(r"^/?(mosi|miso|sck|sclk|n?cs|n?ss)(\d*)$", re.IGNORECASE), "spi_bare"),
    (re.compile(r"^/?(.+?[_/])?(i2c\d*)[_/](?:sda|scl)$", re.IGNORECASE), "i2c"),
    (re.compile(r"^/?(sda|scl)(\d*)$", re.IGNORECASE), "i2c_bare"),
    (re.compile(r"^/?(.+?[_/])?(u?s?art\d*)[_/](?:txd?|rxd?|cts|rts)$", re.IGNORECASE), "uart"),
    (re.compile(r"^/?(.+?[_/])?(can\d*)[_/](?:tx|rx|h|l)$", re.IGNORECASE), "can"),
)
_DIFF_PAIR_SUFFIX_RE = re.compile(
    r"^(.*?)(?:(_P|_N|\+|-|_DP|_DM|_POS|_NEG|_H|_L))$",
    re.IGNORECASE,
)
_SENSITIVE_NET_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"usb\w*|dp|dm|can[_\-]?[hl]|eth\w*|rmii\w*|rgmii\w*|mdio|mdc|"
    r"clk\w*|sck\w*|sclk\w*|xtal\w*|osc\w*|mclk|bclk|lrclk|"
    r"swdio|swclk|jtag\w*|tck|tms|tdi|tdo|"
    r"spi\w*|mosi\w*|miso\w*|i2c\w*|sda\w*|scl\w*|"
    r"adc\w*|ain\w*|vref\w*|dac\w*|sense\w*|ph[_\-]?sense|ec[_\-]?out|"
    r"analog\w*|mic\w*|audio\w*|rf\w*|ant\w*|diff\w*"
    r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _is_sensitive_net(net_name: str) -> bool:
    """Return True if `net_name` looks like a high-speed, clock, diff-pair, or sensitive analog net."""
    n = str(net_name or "").strip()
    if not n:
        return False
    low = n.lstrip("/").lower()
    if low in ("gnd", "agnd", "dgnd", "pgnd", "vcc", "vdd", "vss") or low.startswith(("+3", "+5", "+12", "+24", "vbus", "vin")):
        return False
    if _split_diff_suffix(n) is not None:
        return True
    return _SENSITIVE_NET_RE.search(low) is not None


def _parse_pad_spec(spec: str) -> Optional[Tuple[str, str]]:
    """Parse `'U1.1'` or `'U1:1'` into normalized `(ref_upper, pad_num_upper)`."""
    s = str(spec or "").strip()
    if not s:
        return None
    for sep in (".", ":"):
        if sep in s:
            ref, num = s.split(sep, 1)
            ref, num = ref.strip(), num.strip()
            if ref and num:
                return (ref.upper(), num.upper())
    return None


def _filter_pads_by_subset(pads: Sequence[Pad], subset: Sequence[str]) -> List[Pad]:
    """Return pads matching any `'REF.PAD'` entry in `subset` (preserving board order)."""
    wanted: Set[Tuple[str, str]] = set()
    for spec in subset:
        parsed = _parse_pad_spec(spec)
        if parsed is not None:
            wanted.add(parsed)
    if not wanted:
        return []
    out: List[Pad] = []
    for p in pads:
        key = (str(getattr(p, "component_ref", "") or "").strip().upper(),
               str(getattr(p, "pad_number", "") or "").strip().upper())
        if key in wanted:
            out.append(p)
    return out


def _mask_to_rects(
    mask: np.ndarray,
    x0: float,
    y0: float,
    step: float,
    max_rects: int = 64,
) -> List[Tuple[float, float, float, float]]:
    """Exact scanline rectangle decomposition of a 2D boolean mask `(ny, nx)`.

    Merges adjacent horizontal runs vertically whenever consecutive rows share the
    exact same `[c0, c1]` span, guaranteeing zero false coverage of `False` cells.
    """
    ny, nx = mask.shape
    active: Dict[Tuple[int, int], List[int]] = {}  # (c0, c1) -> [r0, r1]
    finished: List[Tuple[int, int, int, int]] = []  # (c0, r0, c1, r1) inclusive

    for r in range(ny):
        row = mask[r]
        spans: List[Tuple[int, int]] = []
        if row.any():
            # Find contiguous True runs via diff
            padded = np.empty(nx + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = row
            padded[-1] = 0
            diff = np.diff(padded)
            starts = np.nonzero(diff == 1)[0]
            ends = np.nonzero(diff == -1)[0] - 1
            spans = [(int(s), int(e)) for s, e in zip(starts, ends)]
        span_set = set(spans)
        # Close any active runs not continuing on this row
        for key in list(active.keys()):
            if key not in span_set:
                r0, r1 = active.pop(key)
                finished.append((key[0], r0, key[1], r1))
        for sp in spans:
            if sp in active:
                active[sp][1] = r
            else:
                active[sp] = [r, r]
    for key, (r0, r1) in active.items():
        finished.append((key[0], r0, key[1], r1))

    if len(finished) > max_rects:
        # Keep the largest-area void rectangles first
        finished.sort(key=lambda t: -((t[2] - t[0] + 1) * (t[3] - t[1] + 1)))
        finished = finished[:max_rects]

    rects: List[Tuple[float, float, float, float]] = []
    half = 0.5 * step
    for c0, r0, c1, r1 in finished:
        rects.append((
            x0 + c0 * step - half,
            y0 + r0 * step - half,
            x0 + c1 * step + half,
            y0 + r1 * step + half,
        ))
    return rects


def _natural_sort_key(text: str) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", str(text))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def _bus_prefix_key(net_name: str) -> Optional[str]:
    n = str(net_name or "").strip()
    if not n:
        return None
    low = n.lstrip("/").lower()
    if low.startswith("net-(") or low.startswith("unconnected-"):
        return None
    for pat, kind in _BUS_PROTO_PATTERNS:
        m = pat.match(n)
        if m:
            if kind == "spi_bare":
                return f"proto:spi{m.group(2)}"
            if kind == "i2c_bare":
                return f"proto:i2c{m.group(2)}"
            prefix = ((m.group(1) or "") + (m.group(2) or "")).lower().rstrip("_/")
            return f"proto:{kind}:{prefix}"
    m = _BUS_INDEXED_RE.match(n)
    if m:
        stem = m.group(1).rstrip("_/-").lower()
        if len(stem) >= 2 and stem not in ("v", "gnd", "vcc", "vdd", "net"):
            return f"prefix:{stem}"
    return None


def _split_diff_suffix(net_name: str) -> Optional[Tuple[str, str]]:
    """Return (base_name, polarity 'P'|'N') if `net_name` looks like a diff-pair member."""
    n = str(net_name or "").strip()
    if not n:
        return None
    if n.endswith("+"):
        return (n[:-1], "P")
    if n.endswith("-"):
        return (n[:-1], "N")
    up = n.upper()
    for p_suf, n_suf in (
        ("_P", "_N"), ("_DP", "_DM"), ("_POS", "_NEG"), ("_H", "_L"),
        ("DP", "DM"), ("_TXP", "_TXN"), ("_RXP", "_RXN"),
    ):
        if up.endswith(p_suf) and len(n) > len(p_suf):
            return (n[:-len(p_suf)], "P")
        if up.endswith(n_suf) and len(n) > len(n_suf):
            return (n[:-len(n_suf)], "N")
    # Also handle D+/D- already caught above, or trailing P/N after a digit or D (e.g. USB_D_P already caught)
    return None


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
        self._ref_void_zones_cache: Optional[Tuple[int, int, List[SoftPenaltyZone]]] = None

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

    def _apply_soft_zones_for_net(
        self,
        net_ids: Union[int, Sequence[int]],
        extra_zones: Optional[Sequence[Any]] = None,
        obstacles: Optional[GridObstacleMap] = None,
    ) -> None:
        obs = obstacles if obstacles is not None else self.working_obstacles
        obs.clear_soft_penalty_zones()
        zones: List[SoftPenaltyZone] = list(self.soft_penalty_zones)
        if extra_zones:
            zones.extend(_coerce_soft_zone(z) for z in extra_zones)
        if not zones:
            return
        ids = [net_ids] if isinstance(net_ids, int) else list(net_ids)
        net_owner_refs: Set[str] = set()
        for nid in ids:
            for p in self.pcb_data.pads_by_net.get(nid, []):
                if p.component_ref:
                    net_owner_refs.add(p.component_ref)
        batch: List[Tuple[int, int, int, int, int, int, int]] = []
        for z in zones:
            if z.owner_refs and (z.owner_refs & net_owner_refs):
                continue
            gx0, gy0 = self.coord.to_grid(z.min_x, z.min_y)
            gx1, gy1 = self.coord.to_grid(z.max_x, z.max_y)
            lmask = _layer_mask_for(z.layers, self.layer_map)
            if lmask == 0:
                continue
            batch.append((min(gx0, gx1), min(gy0, gy1), max(gx0, gx1), max(gy0, gy1), lmask, z.track_cost, z.via_cost))
        if batch:
            obs.add_soft_penalty_zones_batch(batch)

    def _group_bus_nets(self, net_names: Sequence[str]) -> List[Tuple[Optional[str], List[str]]]:
        """Group nets sharing a common bus prefix or identical source+destination IC pair.

        Preserves overall first-seen group order while sorting members naturally inside each
        bus group so parallel bus lanes hug cleanly side-by-side.
        """
        names = list(net_names)
        if len(names) < 2:
            return [(None, [n]) for n in names]

        # 1) Bucket by explicit bus prefix / protocol family
        prefix_buckets: Dict[str, List[str]] = {}
        unassigned: List[str] = []
        for n in names:
            pkey = _bus_prefix_key(n)
            if pkey is not None:
                prefix_buckets.setdefault(pkey, []).append(n)
            else:
                unassigned.append(n)

        net_to_group: Dict[str, str] = {}
        for pkey, members in prefix_buckets.items():
            if len(members) >= 2:
                for m in members:
                    net_to_group[m] = pkey
            else:
                unassigned.extend(members)

        # 2) Bucket remaining 2-component nets sharing the exact same {refA, refB} endpoint pair
        icpair_buckets: Dict[str, List[str]] = {}
        for n in unassigned:
            nid = self.name_to_net_id.get(n)
            if nid is None:
                continue
            refs = sorted({
                p.component_ref for p in self.pcb_data.pads_by_net.get(nid, []) if p.component_ref
            })
            if len(refs) == 2:
                ikey = f"icpair:{refs[0]}:{refs[1]}"
                icpair_buckets.setdefault(ikey, []).append(n)
        for ikey, members in icpair_buckets.items():
            if len(members) >= 2:
                for m in members:
                    net_to_group[m] = ikey

        # 3) Assemble ordered list of (group_key_or_None, members) preserving first-seen order
        out: List[Tuple[Optional[str], List[str]]] = []
        emitted_groups: Set[str] = set()
        grouped_members: Dict[str, List[str]] = {}
        for n in names:
            g = net_to_group.get(n)
            if g is not None:
                grouped_members.setdefault(g, []).append(n)

        for n in names:
            g = net_to_group.get(n)
            if g is None:
                out.append((None, [n]))
            elif g not in emitted_groups:
                emitted_groups.add(g)
                members = sorted(grouped_members[g], key=_natural_sort_key)
                out.append((g, members))
        return out

    def _paint_bus_guide_corridors(
        self,
        segments: Sequence[Segment],
        width_mm: float,
        discount: int = 220,
    ) -> None:
        """Paint parallel guide corridors on BOTH sides of `segments` at pitch `w + clr + 0.05mm`."""
        if not segments or not hasattr(self.working_obstacles, "add_guide_corridor_box"):
            return
        pitch_mm = float(width_mm) + float(self.config.clearance) + 0.05
        gs = self.config.grid_step
        half_band = max(1, int(round(0.08 / gs)))  # ±1 grid cell forgiveness around exact lane
        for seg in segments:
            lidx = self.layer_map.get(seg.layer)
            if lidx is None:
                continue
            dx = seg.end_x - seg.start_x
            dy = seg.end_y - seg.start_y
            seg_len = math.hypot(dx, dy)
            if seg_len < 0.25:
                continue
            nx = -dy / seg_len
            ny = dx / seg_len
            is_hv = abs(dx) < 1e-3 or abs(dy) < 1e-3
            for side in (1.0, -1.0):
                ox = nx * pitch_mm * side
                oy = ny * pitch_mm * side
                sx = seg.start_x + ox
                sy = seg.start_y + oy
                ex = seg.end_x + ox
                ey = seg.end_y + oy
                if is_hv:
                    gx0, gy0 = self.coord.to_grid(sx, sy)
                    gx1, gy1 = self.coord.to_grid(ex, ey)
                    self.working_obstacles.add_guide_corridor_box(
                        min(gx0, gx1) - (half_band if abs(dx) < 1e-3 else 0),
                        min(gy0, gy1) - (half_band if abs(dy) < 1e-3 else 0),
                        max(gx0, gx1) + (half_band if abs(dx) < 1e-3 else 0),
                        max(gy0, gy1) + (half_band if abs(dy) < 1e-3 else 0),
                        lidx,
                        discount,
                    )
                else:
                    steps = max(1, int(math.ceil(seg_len / max(gs, 0.05))))
                    for k in range(steps + 1):
                        t = k / steps
                        gx, gy = self.coord.to_grid(sx + (ex - sx) * t, sy + (ey - sy) * t)
                        self.working_obstacles.add_guide_corridor_box(
                            gx - half_band, gy - half_band, gx + half_band, gy + half_band, lidx, discount
                        )

    def _track_margin_for_width(self, width_mm: float) -> float:
        extra_half = max(0.0, (width_mm - self.config.track_width) / 2.0)
        if extra_half <= 1e-6:
            return 0.0
        e = extra_half / self.config.grid_step
        margin = float(math.ceil(e))
        return _snap_to_lattice_reach(margin, e)

    def _width_ladder_for(self, eff_width: float) -> List[float]:
        """Return stepped width ladder `[w, max(base, 0.75*w), max(base, 0.5*w), base]` for wide power nets (#1983)."""
        base = float(self.config.track_width)
        if eff_width <= base * 1.4 + 1e-6:
            return [round(eff_width, 4)]
        candidates = [
            round(eff_width, 4),
            round(max(base, 0.75 * eff_width), 4),
            round(max(base, 0.50 * eff_width), 4),
            round(base, 4),
        ]
        out: List[float] = []
        for w in candidates:
            if not out or abs(out[-1] - w) > 1e-4:
                out.append(w)
        return out

    # ------------------------------------------------------------------
    # Adjacent Reference-Plane Void Soft Penalties (#595) & Pour Guard
    # ------------------------------------------------------------------
    def _get_reference_void_zones(self, penalty: int = 3000) -> List[SoftPenaltyZone]:
        """Identify void/split boxes on adjacent reference pours and return soft-penalty zones (#595).

        Never hard-blocks (via_cost=0, moderate track_cost=3000) so high-speed/sensitive nets
        naturally stay over continuous reference copper without failing when pads lie over a void.
        """
        zones_raw = getattr(self.pcb_data, "zones", None) or []
        if not zones_raw:
            return []
        cache_key = (
            len(zones_raw),
            len(self.pcb_data.segments),
            len(self.pcb_data.vias),
            tuple(self.config.layers),
            int(penalty),
        )
        if self._ref_void_zones_cache is not None and self._ref_void_zones_cache[0] == cache_key:
            return list(self._ref_void_zones_cache[1])
        pcb_cached = getattr(self.pcb_data, "_rs_ref_void_zones_cache", None)
        if pcb_cached is not None and pcb_cached[0] == cache_key:
            self._ref_void_zones_cache = pcb_cached
            return list(pcb_cached[1])

        try:
            from kicad_parser import pour_zones
            from reference_plane import _Knockout, _zone_clearance, reference_layers
            from pour_guard import _label as _label_components
            from check_connected import points_in_polygon_mask
        except Exception:
            return []

        ref_map = reference_layers(self.pcb_data)
        if not any(ref_map.get(lyr) for lyr in self.config.layers):
            entry = (cache_key, [])
            self._ref_void_zones_cache = entry
            try:
                setattr(self.pcb_data, "_rs_ref_void_zones_cache", entry)
            except Exception:
                pass
            return []

        bounds = getattr(self.pcb_data.board_info, "board_bounds", None)
        if bounds is None or len(bounds) != 4:
            # Derive bounds from pour zone polygons
            xs_all = [p[0] for z in zones_raw for p in (getattr(z, "polygon", None) or ())]
            ys_all = [p[1] for z in zones_raw for p in (getattr(z, "polygon", None) or ())]
            if not xs_all or not ys_all:
                entry = (cache_key, [])
                self._ref_void_zones_cache = entry
                return []
            bx0, by0, bx1, by1 = min(xs_all), min(ys_all), max(xs_all), max(ys_all)
        else:
            bx0, by0, bx1, by1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))

        bw = max(0.1, bx1 - bx0)
        bh = max(0.1, by1 - by0)
        # Keep raster <= ~25,000 samples so void extraction stays < 10ms
        step = max(0.5, math.sqrt((bw * bh) / 25_000.0))
        nx = max(2, int(math.floor(bw / step)) + 1)
        ny = max(2, int(math.floor(bh / step)) + 1)
        gx = bx0 + np.arange(nx, dtype=np.float64) * step
        gy = by0 + np.arange(ny, dtype=np.float64) * step
        XX, YY = np.meshgrid(gx, gy)
        flat_x = XX.ravel()
        flat_y = YY.ravel()

        pours_by_layer: Dict[str, list] = {}
        for z in pour_zones(zones_raw):
            pours_by_layer.setdefault(z.layer, []).append(z)
        for zs in pours_by_layer.values():
            zs.sort(key=lambda z: -int(getattr(z, "priority", 0) or 0))

        # Collect keepout rule areas that disallow copper pours
        keepouts_all = list(getattr(self.pcb_data.board_info, "keepouts", None) or [])
        segs_by_layer: Dict[str, list] = {}
        for s in self.pcb_data.segments:
            if not getattr(s, "graphic", False):
                segs_by_layer.setdefault(s.layer, []).append(s)

        ref_layer_fill_cache: Dict[str, np.ndarray] = {}

        def _layer_filled_mask(ref_lyr: str) -> np.ndarray:
            if ref_lyr in ref_layer_fill_cache:
                return ref_layer_fill_cache[ref_lyr]
            zs = pours_by_layer.get(ref_lyr) or []
            filled = np.zeros(len(flat_x), dtype=bool)
            layer_segs = segs_by_layer.get(ref_lyr) or []
            for idx_z, z in enumerate(zs):
                poly = getattr(z, "polygon", None) or ()
                if len(poly) < 3:
                    continue
                z_mask = points_in_polygon_mask(flat_x, flat_y, poly)
                if not z_mask.any():
                    continue
                for h in (getattr(z, "holes", None) or ()):
                    if len(h) >= 3:
                        z_mask &= ~points_in_polygon_mask(flat_x, flat_y, h)
                # Higher-priority zones of another net knock out this zone with zone clearance gap
                z_prio = int(getattr(z, "priority", 0) or 0)
                z_clr = _zone_clearance(z) or float(self.config.clearance)
                for hi in range(idx_z):
                    hz = zs[hi]
                    if hz.net_id != z.net_id and int(getattr(hz, "priority", 0) or 0) > z_prio:
                        ko = _Knockout(hz, max(z_clr, _zone_clearance(hz)))
                        z_mask &= ~ko.covers(flat_x, flat_y)
                # Subtract foreign segments routed directly on the reference plane layer
                if layer_segs and z_mask.any():
                    foreign = [s for s in layer_segs if s.net_id != z.net_id]
                    if foreign:
                        z2d = z_mask.reshape(ny, nx)
                        for s in foreign:
                            r = 0.5 * float(getattr(s, "width", 0.2) or 0.2) + z_clr
                            sx0, sy0, sx1, sy1 = s.start_x, s.start_y, s.end_x, s.end_y
                            ix0 = max(0, int(math.floor((min(sx0, sx1) - r - bx0) / step)))
                            ix1 = min(nx - 1, int(math.ceil((max(sx0, sx1) + r - bx0) / step)))
                            iy0 = max(0, int(math.floor((min(sy0, sy1) - r - by0) / step)))
                            iy1 = min(ny - 1, int(math.ceil((max(sy0, sy1) + r - by0) / step)))
                            if ix0 > ix1 or iy0 > iy1:
                                continue
                            sub_x = XX[iy0:iy1 + 1, ix0:ix1 + 1]
                            sub_y = YY[iy0:iy1 + 1, ix0:ix1 + 1]
                            dx, dy = sx1 - sx0, sy1 - sy0
                            ll = dx * dx + dy * dy
                            if ll < 1e-12:
                                d2 = (sub_x - sx0) ** 2 + (sub_y - sy0) ** 2
                            else:
                                t = np.clip(((sub_x - sx0) * dx + (sub_y - sy0) * dy) / ll, 0.0, 1.0)
                                d2 = (sx0 + t * dx - sub_x) ** 2 + (sy0 + t * dy - sub_y) ** 2
                            z2d[iy0:iy1 + 1, ix0:ix1 + 1] &= (d2 > r * r)
                        z_mask = z2d.ravel()
                filled |= z_mask
            # Subtract copper-pour keepout rule areas on this reference layer
            if filled.any() and keepouts_all:
                for ko in keepouts_all:
                    if ko.get("copper_pour_allowed", True):
                        continue
                    ko_layers = ko.get("layers") or set()
                    if ko_layers and ref_lyr not in ko_layers:
                        continue
                    kpoly = ko.get("polygon") or ()
                    if len(kpoly) >= 3:
                        filled &= ~points_in_polygon_mask(flat_x, flat_y, kpoly)
            mask2d = filled.reshape(ny, nx)
            ref_layer_fill_cache[ref_lyr] = mask2d
            return mask2d

        result_zones: List[SoftPenaltyZone] = []
        for lyr in self.config.layers:
            adj_refs = ref_map.get(lyr) or []
            if not adj_refs:
                continue
            covered = np.zeros((ny, nx), dtype=bool)
            for ref_lyr in adj_refs:
                covered |= _layer_filled_mask(ref_lyr)
            if covered.all() or not covered.any():
                continue

            void_mask = ~covered
            labels, n_comp = _label_components(void_mask)
            if n_comp <= 0:
                continue
            filtered_void = np.zeros_like(void_mask)
            for cid in range(1, int(n_comp) + 1):
                ys_c, xs_c = np.nonzero(labels == cid)
                if len(xs_c) == 0:
                    continue
                span_x = (int(xs_c.max()) - int(xs_c.min()) + 1) * step
                span_y = (int(ys_c.max()) - int(ys_c.min()) + 1) * step
                # Skip tiny isolated single-drill clearance holes (< 1.2mm in both axes)
                if span_x < 1.2 and span_y < 1.2:
                    continue
                filtered_void[ys_c, xs_c] = True

            if not filtered_void.any():
                continue
            rects = _mask_to_rects(filtered_void, bx0, by0, step, max_rects=64)
            for rx0, ry0, rx1, ry1 in rects:
                result_zones.append(
                    SoftPenaltyZone(
                        min_x=rx0,
                        min_y=ry0,
                        max_x=rx1,
                        max_y=ry1,
                        layers=[lyr],
                        track_cost=int(penalty),
                        via_cost=0,
                    )
                )

        entry = (cache_key, list(result_zones))
        self._ref_void_zones_cache = entry
        try:
            setattr(self.pcb_data, "_rs_ref_void_zones_cache", entry)
        except Exception:
            pass
        return result_zones

    def _get_pour_guard_zones(
        self,
        batch_net_ids: Sequence[int],
        batch_net_names: Sequence[str],
        penalty: int = 12000,
    ) -> List[SoftPenaltyZone]:
        """Pure in-memory pour_guard awareness: discourage cutting out-of-scope pour islands (#1260)."""
        if os.environ.get("KICAD_POUR_GUARD", "1") == "0":
            return []
        zones_raw = getattr(self.pcb_data, "zones", None) or []
        if not zones_raw or not batch_net_ids:
            return []
        try:
            from kicad_parser import pour_zones
            from pour_guard import (
                IslandHull,
                _anchor_points,
                _min_island_area,
                _poly_area,
                _terminal_points,
                out_of_scope_zone_nets,
            )
        except Exception:
            return []

        oos = out_of_scope_zone_nets(self.pcb_data, batch_net_names, batch_net_ids, self.config.layers)
        if not oos:
            return []
        terms = _terminal_points(self.pcb_data, batch_net_ids)
        zones_by_key: Dict[Tuple[int, str], list] = {}
        for z in pour_zones(zones_raw):
            if z.net_id in oos and z.layer in self.layer_map and len(getattr(z, "polygon", None) or ()) >= 3:
                zones_by_key.setdefault((z.net_id, z.layer), []).append(z)

        guard_zones: List[SoftPenaltyZone] = []
        for (znid, zlyr), zlist in zones_by_key.items():
            a_pts, a_item = _anchor_points(self.pcb_data, znid, zlyr)
            floor = _min_island_area(zlist)
            for z in zlist:
                poly = list(z.polygon)
                hull = IslandHull(poly, max(self.config.grid_step, 0.25))
                if len(terms) and hull.contains(terms).any():
                    continue  # routed net has a terminal inside -> crossable
                anchors = len(set(a_item[hull.contains(a_pts)].tolist())) if len(a_pts) else 0
                if anchors >= 2 or (anchors == 1 and _poly_area(poly) >= floor):
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    guard_zones.append(
                        SoftPenaltyZone(
                            min_x=min(xs),
                            min_y=min(ys),
                            max_x=max(xs),
                            max_y=max(ys),
                            layers=[zlyr],
                            track_cost=int(penalty),
                            via_cost=0,
                        )
                    )
        return guard_zones

    # ------------------------------------------------------------------
    # Rust PathFinder Congestion Negotiation (plan_search.rs)
    # ------------------------------------------------------------------
    def _paint_negotiated_guide_corridor(
        self,
        guide_pts: Sequence[Tuple[int, int, int]],
        half_width_cells: int = 1,
        discount: int = 180,
    ) -> None:
        """Paint gentle bounded guide discounts along a PathFinder-negotiated corridor."""
        if not guide_pts or not hasattr(self.working_obstacles, "add_guide_corridor_box"):
            return
        r = max(1, int(half_width_cells))
        for i in range(len(guide_pts)):
            gx, gy, lidx = guide_pts[i]
            self.working_obstacles.add_guide_corridor_box(gx - r, gy - r, gx + r, gy + r, lidx, discount)
            if i + 1 < len(guide_pts):
                gx2, gy2, lidx2 = guide_pts[i + 1]
                if lidx == lidx2:
                    steps = max(abs(gx2 - gx), abs(gy2 - gy))
                    if steps > r:
                        for k in range(1, steps):
                            ix = int(round(gx + (gx2 - gx) * k / steps))
                            iy = int(round(gy + (gy2 - gy) * k / steps))
                            self.working_obstacles.add_guide_corridor_box(ix - r, iy - r, ix + r, iy + r, lidx, discount)

    def _run_pathfinder_negotiation(
        self,
        net_names: Sequence[str],
        *,
        pad_subsets_lower: Dict[str, Sequence[str]],
        per_net_lower: Dict[str, Sequence[Any]],
        ref_void_zones: Sequence[SoftPenaltyZone],
        pour_guard_zones: Sequence[SoftPenaltyZone],
        avoid_reference_voids: bool,
        budget_s: float = 1.0,
        max_rounds: int = 12,
    ) -> Optional[Tuple[List[str], Dict[str, List[Tuple[int, int, int]]], int, Dict[str, Any]]]:
        """Run a bounded Rust PathFinder congestion-negotiation pass (`plan_search.rs`).

        Computes congestion-informed net ordering + per-net negotiated guide lanes while
        respecting `soft_penalty_zones`, `per_net_soft_penalty_zones`, `ref_void_zones`,
        `pour_guard_zones`, and `smd_pad_via_keepout`. Bounded strictly by `budget_s`.
        """
        if _RUST_PLAN_SEARCH is None or not hasattr(self.working_obstacles, "sample_plan_grid"):
            return None
        t_start = time.perf_counter()

        # Gather eligible multi-terminal unconnected nets in this batch
        eligible: List[Tuple[str, int, List[Pad]]] = []
        for name in net_names:
            nid = self.name_to_net_id.get(name)
            if nid is None:
                continue
            pads_all = self.pcb_data.pads_by_net.get(nid, [])
            subset = pad_subsets_lower.get(name.lower())
            pads = _filter_pads_by_subset(pads_all, subset) if subset else list(pads_all)
            if len(pads) < 2:
                continue
            pad_info = []
            for p in pads:
                g_pts = self._pad_grid_terminals(p)
                if g_pts:
                    pad_info.append((g_pts[0][0], g_pts[0][1], g_pts[0][2], p.global_x, p.global_y, p))
            if len(pad_info) < 2:
                continue
            comps = get_copper_connected_terminal_groups(self.pcb_data, nid, pad_info)
            if len(set(comps.values()) if comps else set(range(len(pad_info)))) <= 1:
                continue
            eligible.append((name, nid, pads))

        if len(eligible) < 3:
            return None

        # Compute padded planning window in native grid coords
        all_gx: List[int] = []
        all_gy: List[int] = []
        for _name, _nid, pads in eligible:
            for p in pads:
                gx, gy = self.coord.to_grid(p.global_x, p.global_y)
                all_gx.append(gx)
                all_gy.append(gy)
        pad_margin = max(10, int(math.ceil(5.0 / self.config.grid_step)))
        gx0 = min(all_gx) - pad_margin
        gy0 = min(all_gy) - pad_margin
        gx1 = max(all_gx) + pad_margin
        gy1 = max(all_gy) + pad_margin

        bounds = getattr(self.pcb_data.board_info, "board_bounds", None)
        if bounds is not None and len(bounds) == 4:
            bgx0, bgy0 = self.coord.to_grid(float(bounds[0]), float(bounds[1]))
            bgx1, bgy1 = self.coord.to_grid(float(bounds[2]), float(bounds[3]))
            min_bgx, max_bgx = min(bgx0, bgx1), max(bgx0, bgx1)
            min_bgy, max_bgy = min(bgy0, bgy1), max(bgy0, bgy1)
            # Only clamp planning window to board_bounds when all terminals lie inside the board
            # (never clamp off-board ratsnest pads onto the same border pixel W-1).
            if (min(all_gx) >= min_bgx - 2 and max(all_gx) <= max_bgx + 2
                    and min(all_gy) >= min_bgy - 2 and max(all_gy) <= max_bgy + 2):
                gx0 = max(gx0, min_bgx - 2)
                gy0 = max(gy0, min_bgy - 2)
                gx1 = min(gx1, max_bgx + 2)
                gy1 = min(gy1, max_bgy + 2)

        span_x = max(2, gx1 - gx0 + 1)
        span_y = max(2, gy1 - gy0 + 1)
        # Pick integer stride >= 1 so W * H <= 30,000 cells (sub-millisecond plan_search)
        stride = max(1, int(math.ceil(math.sqrt((span_x * span_y) / 30_000.0))))
        W = max(2, (span_x + stride - 1) // stride + 1)
        H = max(2, (span_y + stride - 1) // stride + 1)
        N = W * H
        nL = len(self.config.layers)
        step_mm = self.config.grid_step * stride

        # Sample obstacle map with eligible batch nets temporarily unstamped (refcount-safe!)
        unstamped: List[int] = []
        try:
            for _name, nid, _pads in eligible:
                if nid in self.net_obstacles_cache:
                    remove_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[nid])
                    unstamped.append(nid)
            own_base, vown_base = self.working_obstacles.sample_plan_grid(gx0, gy0, W, H, stride)
        finally:
            for nid in unstamped:
                add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[nid])

        # Build board inside-mask (only mask out cells outside board_bounds if all terminals are on-board)
        inz = np.ones(N, dtype=np.uint8)
        if bounds is not None and len(bounds) == 4:
            bx0, by0, bx1, by1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
            if (min(all_gx) * self.config.grid_step >= bx0 - step_mm
                    and max(all_gx) * self.config.grid_step <= bx1 + step_mm
                    and min(all_gy) * self.config.grid_step >= by0 - step_mm
                    and max(all_gy) * self.config.grid_step <= by1 + step_mm):
                xs_mm = (gx0 + np.arange(W, dtype=np.float64) * stride) * self.config.grid_step
                ys_mm = (gy0 + np.arange(H, dtype=np.float64) * stride) * self.config.grid_step
                valid_x = (xs_mm >= bx0 - step_mm) & (xs_mm <= bx1 + step_mm)
                valid_y = (ys_mm >= by0 - step_mm) & (ys_mm <= by1 + step_mm)
                inz = (valid_y[:, None] & valid_x[None, :]).astype(np.uint8).ravel()

        def _to_plan_ij(gx: int, gy: int) -> Tuple[int, int]:
            pi = max(0, min(W - 1, int(round((gx - gx0) / stride))))
            pj = max(0, min(H - 1, int(round((gy - gy0) / stride))))
            return pi, pj

        # Prepare per-net terminals, pad ownership, and soft-penalty overlays
        net_terminals: Dict[str, List[Tuple[List[int], List[Tuple[int, int]]]]] = {}
        net_soft_hist: Dict[str, Optional[np.ndarray]] = {}
        net_hard_vias: Dict[str, Optional[np.ndarray]] = {}
        net_id_by_name: Dict[str, int] = {}

        for name, nid, pads in eligible:
            net_id_by_name[name] = nid
            term_groups: List[Tuple[List[int], List[Tuple[int, int]]]] = []
            net_owner_refs: Set[str] = {p.component_ref for p in self.pcb_data.pads_by_net.get(nid, []) if p.component_ref}
            for p in pads:
                g_pts = self._pad_grid_terminals(p)
                if not g_pts:
                    continue
                cells_p: List[int] = []
                xy_p: List[Tuple[int, int]] = []
                seen_c: Set[int] = set()
                for gx, gy, li in g_pts:
                    pi, pj = _to_plan_ij(gx, gy)
                    idx = pj * W + pi
                    c = li * N + idx
                    if c not in seen_c:
                        seen_c.add(c)
                        cells_p.append(c)
                        xy_p.append((pi, pj))
                    # Mark own pad cell free to this net
                    if own_base[c] == 0:
                        own_base[c] = nid
                    if pad_is_plated_through(p) and vown_base[idx] == 0:
                        vown_base[idx] = nid
                if cells_p:
                    term_groups.append((cells_p, xy_p))
            if len(term_groups) < 2:
                continue
            net_terminals[name] = term_groups

            # Compose soft zones applicable to this net
            zones_for_net: List[SoftPenaltyZone] = list(self.soft_penalty_zones)
            if name.lower() in per_net_lower:
                zones_for_net.extend(_coerce_soft_zone(z) for z in per_net_lower[name.lower()])
            if pour_guard_zones:
                zones_for_net.extend(pour_guard_zones)
            if ref_void_zones and (avoid_reference_voids or _is_sensitive_net(name)):
                zones_for_net.extend(ref_void_zones)

            sh: Optional[np.ndarray] = None
            hv: Optional[np.ndarray] = None
            for z in zones_for_net:
                if z.owner_refs and (z.owner_refs & net_owner_refs):
                    continue
                lmask = _layer_mask_for(z.layers, self.layer_map)
                if lmask == 0:
                    continue
                zgx0, zgy0 = self.coord.to_grid(z.min_x, z.min_y)
                zgx1, zgy1 = self.coord.to_grid(z.max_x, z.max_y)
                i0 = max(0, min(W - 1, (min(zgx0, zgx1) - gx0) // stride))
                i1 = max(0, min(W - 1, (max(zgx0, zgx1) - gx0) // stride))
                j0 = max(0, min(H - 1, (min(zgy0, zgy1) - gy0) // stride))
                j1 = max(0, min(H - 1, (max(zgy0, zgy1) - gy0) // stride))
                if i0 > i1 or j0 > j1:
                    continue
                if z.track_cost > 0:
                    if sh is None:
                        sh = np.zeros(nL * N, dtype=np.float64)
                    bonus = float(z.track_cost) / 1000.0
                    sh_view = sh.reshape(nL, H, W)
                    for li in range(nL):
                        if lmask & (1 << li):
                            sh_view[li, j0:j1 + 1, i0:i1 + 1] += bonus
                if z.via_cost >= _I32_MAX:
                    if hv is None:
                        hv = np.zeros(N, dtype=bool)
                    hv.reshape(H, W)[j0:j1 + 1, i0:i1 + 1] = True
            net_soft_hist[name] = sh
            net_hard_vias[name] = hv

        plan_names = [name for name, _nid, _pads in eligible if name in net_terminals]
        if len(plan_names) < 3:
            return None

        used = np.zeros(nL * N, dtype=np.int32)
        vused = np.zeros(N, dtype=np.int32)
        hist = np.zeros(nL * N, dtype=np.float64)
        vhist = np.zeros(N, dtype=np.float64)
        lc = [1.0] * nL
        via_cost_mm = max(0.5, (self.config.via_cost / 10.0) * step_mm)
        v_off = [0]

        net_paths: Dict[str, List[int]] = {}
        net_vias_plan: Dict[str, List[int]] = {}
        net_contention: Dict[str, float] = {n: 0.0 for n in plan_names}

        def _stamp_usage(cells: Sequence[int], vias_p: Sequence[int], delta: int) -> None:
            for c in cells:
                used[c] += delta
            for idx in vias_p:
                vused[idx] += delta

        def _route_plan_net(name: str, pf: float) -> Tuple[List[int], List[int]]:
            nid = net_id_by_name[name]
            groups = net_terminals[name]
            h_arr = hist if net_soft_hist[name] is None else (hist + net_soft_hist[name])
            vown_use = vown_base
            if net_hard_vias[name] is not None:
                vown_use = vown_base.copy()
                vown_use[net_hard_vias[name]] = -1

            # Ensure own terminal cells are writable in-place (zero-copy) and restore in finally
            touched_own: List[Tuple[int, int]] = []
            for cells_g, _xy_g in groups:
                for c in cells_g:
                    if own_base[c] != nid:
                        touched_own.append((c, int(own_base[c])))
                        own_base[c] = nid

            try:
                sources = list(groups[0][0])
                all_cells: List[int] = list(sources)
                all_vias: List[int] = []
                seen_cells = set(all_cells)
                for grp_cells, grp_xy in groups[1:]:
                    p = _RUST_PLAN_SEARCH(
                        own_base, vown_use, used, vused, h_arr, vhist, inz,
                        lc, W, nid, step_mm, 1.0, via_cost_mm, pf,
                        sources, grp_cells, grp_xy, v_off, None,
                    )
                    if p is None:
                        continue
                    for k_i, c in enumerate(p):
                        if c not in seen_cells:
                            seen_cells.add(c)
                            all_cells.append(c)
                            sources.append(c)
                        if k_i > 0 and (p[k_i - 1] // N) != (c // N):
                            all_vias.append(c % N)
                return all_cells, all_vias
            finally:
                for c, prev_val in touched_own:
                    own_base[c] = prev_val

        rounds_done = 0
        converged = False
        overused_count = 0
        prev_overused = _I32_MAX
        stagnant_rounds = 0

        for r in range(max_rounds):
            if (time.perf_counter() - t_start) >= budget_s:
                break
            rounds_done = r + 1
            pf = 0.0 if r == 0 else (0.5 * (1.45 ** (r - 1)))

            if r == 0:
                to_route = list(plan_names)
            else:
                # Re-route ONLY nets currently touching an overused cell or via site
                to_route = [
                    n for n in plan_names
                    if any(used[c] > 1 for c in net_paths.get(n, ()))
                    or any(vused[vi] > 1 for vi in net_vias_plan.get(n, ()))
                ]
                if not to_route:
                    converged = True
                    break

            for name in to_route:
                if (time.perf_counter() - t_start) >= budget_s:
                    break
                old_c = net_paths.get(name)
                old_v = net_vias_plan.get(name)
                if old_c:
                    _stamp_usage(old_c, old_v or (), -1)
                new_c, new_v = _route_plan_net(name, pf)
                net_paths[name] = new_c
                net_vias_plan[name] = new_v
                if new_c:
                    _stamp_usage(new_c, new_v, +1)

            over_mask = used > 1
            vover_mask = vused > 1
            overused_count = int(over_mask.sum()) + int(vover_mask.sum())
            if overused_count == 0:
                converged = True
                break
            if overused_count >= prev_overused:
                stagnant_rounds += 1
                if stagnant_rounds >= 2:
                    break
            else:
                stagnant_rounds = 0
            prev_overused = overused_count
            if over_mask.any():
                hist[over_mask] += 0.5 * (used[over_mask] - 1)
            if vover_mask.any():
                vhist[vover_mask] += 0.5 * (vused[vover_mask] - 1)

        # Score each net by accumulated congestion history along its negotiated path
        guide_paths: Dict[str, List[Tuple[int, int, int]]] = {}
        for name in plan_names:
            cells = net_paths.get(name) or []
            if not cells:
                continue
            net_contention[name] = float(sum(hist[c] for c in cells)) + float(len(cells)) * 1e-4
            # Convert plan cells back to native grid coordinates (gx, gy, layer_idx)
            pts: List[Tuple[int, int, int]] = []
            for c in cells:
                li = int(c // N)
                rem = int(c % N)
                pj = rem // W
                pi = rem % W
                pts.append((gx0 + pi * stride, gy0 + pj * stride, li))
            guide_paths[name] = pts

        # Congestion-informed ordering: nets with higher negotiated contention route first
        # (preserving original order for nets with equal/zero contention)
        orig_pos = {n: idx for idx, n in enumerate(net_names)}
        plan_set = set(plan_names)
        ordered_planned = sorted(
            plan_names,
            key=lambda n: (-net_contention.get(n, 0.0), orig_pos.get(n, 0)),
        )
        # Re-insert non-planned nets in their relative positions
        ordered_all: List[str] = []
        plan_iter = iter(ordered_planned)
        for n in net_names:
            if n in plan_set:
                ordered_all.append(next(plan_iter))
            else:
                ordered_all.append(n)

        meta = {
            "used": True,
            "rounds": rounds_done,
            "converged": converged,
            "nets_planned": len(guide_paths),
            "overused_cells": overused_count,
            "stride": stride,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }
        return ordered_all, guide_paths, stride, meta

    # ------------------------------------------------------------------
    # Power-Net Multi-Via Companion Arrays (#1974)
    # ------------------------------------------------------------------
    def _add_parallel_power_vias(
        self,
        path: Sequence[Tuple[int, int, int]],
        segs: List[Segment],
        vias: List[Via],
        net_id: int,
        eff_width: float,
        existing_th_xy: Set[Tuple[int, int]],
        min_vias_per_transition: int,
    ) -> None:
        """Place DRC-clear companion parallel vias next to layer-change vias on wide power nets (#1974)."""
        target_vias = max(int(min_vias_per_transition), 2 if eff_width >= 1.2 - 1e-6 else 1)
        if target_vias <= 1 or len(path) < 2:
            return

        pitch_mm = max(
            float(self.config.via_size) + float(self.config.clearance) + 0.05,
            float(self.config.via_drill) + 0.30,
        )
        top_layer = self.config.layers[0]
        bot_layer = self.config.layers[-1]
        bounds = getattr(self.pcb_data.board_info, "board_bounds", None)
        edge_margin = float(self.config.via_size) * 0.5 + float(self.config.clearance) + 0.05

        existing_via_xy: List[Tuple[float, float]] = [(v.x, v.y) for v in self.pcb_data.vias] + [(v.x, v.y) for v in vias]
        preferred_stub_w = min(float(eff_width), float(self.config.via_size))
        stub_r_pref = int(math.ceil(self._track_margin_for_width(preferred_stub_w)))

        def _stub_clear(vx: float, vy: float, cx: float, cy: float, l1: int, l2: int, margin_r: int) -> bool:
            steps = max(2, int(math.ceil(math.hypot(cx - vx, cy - vy) / max(self.config.grid_step * 0.5, 0.05))))
            for k in range(1, steps + 1):
                t = k / steps
                gx, gy = self.coord.to_grid(vx + (cx - vx) * t, vy + (cy - vy) * t)
                if margin_r <= 0:
                    if self.working_obstacles.is_blocked(gx, gy, l1) or self.working_obstacles.is_blocked(gx, gy, l2):
                        return False
                else:
                    for dx in range(-margin_r, margin_r + 1):
                        for dy in range(-margin_r, margin_r + 1):
                            if dx * dx + dy * dy <= margin_r * margin_r:
                                if (self.working_obstacles.is_blocked(gx + dx, gy + dy, l1)
                                        or self.working_obstacles.is_blocked(gx + dx, gy + dy, l2)):
                                    return False
            return True

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        for i in range(len(path) - 1):
            gx1, gy1, l1 = path[i]
            gx2, gy2, l2 = path[i + 1]
            if l1 == l2 or (gx1, gy1) in existing_th_xy:
                continue
            vx, vy = self.coord.to_float(gx1, gy1)

            # Infer local trace travel direction to prefer perpendicular side-by-side placement
            tdx, tdy = 1.0, 0.0
            if i > 0 and path[i - 1][2] == l1:
                tdx = float(gx1 - path[i - 1][0])
                tdy = float(gy1 - path[i - 1][1])
            elif i + 2 < len(path) and path[i + 2][2] == l2:
                tdx = float(path[i + 2][0] - gx2)
                tdy = float(path[i + 2][1] - gy2)
            tlen = math.hypot(tdx, tdy)
            if tlen > 1e-6:
                ux, uy = tdx / tlen, tdy / tlen
                px, py = -uy, ux
            else:
                ux, uy, px, py = 1.0, 0.0, 0.0, 1.0

            # 8 adjacent candidate directions: perpendicular first, then inline, then 45-deg diagonals
            raw_dirs = [
                (px, py), (-px, -py),
                (ux, uy), (-ux, -uy),
                ((px + ux) * inv_sqrt2, (py + uy) * inv_sqrt2),
                ((px - ux) * inv_sqrt2, (py - uy) * inv_sqrt2),
                ((-px + ux) * inv_sqrt2, (-py + uy) * inv_sqrt2),
                ((-px - ux) * inv_sqrt2, (-py - uy) * inv_sqrt2),
            ]
            placed_extra = 0
            for dx, dy in raw_dirs:
                if placed_extra >= (target_vias - 1):
                    break
                cx = vx + dx * pitch_mm
                cy = vy + dy * pitch_mm
                if bounds is not None and len(bounds) == 4:
                    if not (bounds[0] + edge_margin <= cx <= bounds[2] - edge_margin
                            and bounds[1] + edge_margin <= cy <= bounds[3] - edge_margin):
                        continue
                cgx, cgy = self.coord.to_grid(cx, cy)
                cx_snap, cy_snap = self.coord.to_float(cgx, cgy)
                if math.hypot(cx_snap - vx, cy_snap - vy) < pitch_mm - self.config.grid_step:
                    # Nudge outward one grid cell if rounding pulled it slightly inside pitch
                    cgx += int(round(dx))
                    cgy += int(round(dy))
                    cx_snap, cy_snap = self.coord.to_float(cgx, cgy)
                if math.hypot(cx_snap - vx, cy_snap - vy) < pitch_mm - 1e-4:
                    continue
                if self.working_obstacles.is_via_blocked(cgx, cgy):
                    continue
                if hasattr(self.working_obstacles, "get_soft_via_penalty"):
                    if self.working_obstacles.get_soft_via_penalty(cgx, cgy) is None:
                        continue
                if any(math.hypot(cx_snap - ex, cy_snap - ey) < pitch_mm - 1e-4 for ex, ey in existing_via_xy):
                    continue

                # Check stub clearance on both l1 and l2
                if _stub_clear(vx, vy, cx_snap, cy_snap, l1, l2, stub_r_pref):
                    stub_w = preferred_stub_w
                elif stub_r_pref > 0 and _stub_clear(vx, vy, cx_snap, cy_snap, l1, l2, 0):
                    stub_w = float(self.config.track_width)
                else:
                    continue

                vias.append(Via(cx_snap, cy_snap, self.config.via_size, self.config.via_drill, [top_layer, bot_layer], net_id))
                segs.append(Segment(vx, vy, cx_snap, cy_snap, stub_w, self.config.layers[l1], net_id))
                segs.append(Segment(vx, vy, cx_snap, cy_snap, stub_w, self.config.layers[l2], net_id))
                existing_via_xy.append((cx_snap, cy_snap))
                placed_extra += 1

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
        extra_soft_penalty_zones: Optional[Sequence[Any]] = None,
        pad_subset: Optional[Sequence[str]] = None,
        min_vias_per_transition: int = 1,
        step_down_width: bool = True,
        avoid_reference_voids: bool = False,
    ) -> Dict[str, Any]:
        """Route a single net (2-pin or multi-pin MST) on the persistent in-memory obstacle map."""
        t0 = time.perf_counter()
        net_id = self.name_to_net_id.get(net_name)
        if net_id is None:
            return {"ok": False, "net": net_name, "error": f"Unknown net '{net_name}'"}

        all_net_pads = self.pcb_data.pads_by_net.get(net_id, [])
        if pad_subset is not None:
            pads = _filter_pads_by_subset(all_net_pads, pad_subset)
            if len(pads) < 2:
                avail = [f"{p.component_ref}.{p.pad_number}" for p in all_net_pads]
                return {
                    "ok": False,
                    "net": net_name,
                    "error": f"pad_subset {list(pad_subset)!r} matched {len(pads)} pad(s) on net '{net_name}' (need >= 2; available: {avail[:16]})",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        else:
            pads = all_net_pads
            if len(pads) < 2:
                return {"ok": True, "net": net_name, "already_routed": True, "segments": [], "vias": [], "elapsed_ms": 0.0}

        if rip_existing:
            self.rip_net(net_name)

        req_width = float(width_mm if width_mm is not None else self.net_widths.get(net_name, self.config.track_width))
        width_rungs = self._width_ladder_for(req_width) if step_down_width else [round(req_width, 4)]
        eff_via_cost = int(via_cost if via_cost is not None else self.config.via_cost)
        eff_max_iter = int(max_iterations if max_iterations is not None else self.config.max_iterations)

        # Compose effective extra soft zones (caller extra + reference-plane voids if enabled or sensitive net)
        combined_extra: List[Any] = list(extra_soft_penalty_zones or ())
        if avoid_reference_voids or _is_sensitive_net(net_name):
            ref_voids = self._get_reference_void_zones()
            if ref_voids:
                combined_extra.extend(ref_voids)

        # Ensure this net is in cache, then temporarily unstamp its own obstacles before searching
        if net_id not in self.net_obstacles_cache:
            self.net_obstacles_cache[net_id] = precompute_net_obstacles(self.pcb_data, net_id, self.config)
            add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[net_id])
        remove_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[net_id])

        new_segments: List[Segment] = []
        new_vias: List[Via] = []
        total_iterations = 0
        failure_diag: Optional[Dict[str, Any]] = None
        achieved_width = width_rungs[0]

        try:
            self._apply_soft_zones_for_net(net_id, extra_zones=combined_extra or None)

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
                    "achieved_width_mm": round(req_width, 4),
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
                    "achieved_width_mm": round(req_width, 4),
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
            # Track exact off-grid pad centers by (gx, gy) for tie-in stubs
            exact_xy_by_grid: Dict[Tuple[int, int], Tuple[float, float]] = {
                (row[0], row[1]): (row[3], row[4]) for row in pad_info
            }

            # Try stepped width ladder (single rung for normal signals; [w, 0.75w, 0.5w, base] for wide power nets)
            for rung_width in width_rungs:
                track_margin = self._track_margin_for_width(rung_width)
                rung_segments: List[Segment] = []
                rung_vias: List[Via] = []
                rung_diag: Optional[Dict[str, Any]] = None

                # Fresh component state for each ladder rung
                comp_of_term: Dict[int, int] = {i: components.get(i, i) for i in range(len(pad_info))}
                comp_grid_pts: Dict[int, List[Tuple[int, int, int]]] = {}
                for i, g_pts in enumerate(pad_all_grid):
                    comp_grid_pts.setdefault(comp_of_term[i], []).extend(g_pts)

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
                        rung_diag = {
                            "net": net_name,
                            "reason": diag["reason"],
                            "closest_point_mm": [round(cx_mm, 3), round(cy_mm, 3), cl_name],
                            "progress_ratio": round(float(diag["progress_ratio"]), 3),
                            "iterations": int(iters),
                            "cells_expanded": int(diag["cells_expanded"]),
                            "via_blocked_count": len(diag.get("via_blocked_cells") or []),
                            "blocking_nets": blockers,
                            "attempted_width_mm": round(rung_width, 4),
                        }
                        break

                    path = cleanup_grid_path(raw_path, self.working_obstacles, track_margin) if cleanup else raw_path
                    segs, vias = self._path_to_copper(path, net_id, rung_width, th_xy_set)
                    # Companion parallel via arrays for wide power nets or explicit min_vias_per_transition >= 2 (#1974)
                    if min_vias_per_transition >= 2 or rung_width >= 1.2 - 1e-6:
                        self._add_parallel_power_vias(
                            path, segs, vias, net_id, rung_width, th_xy_set, min_vias_per_transition
                        )
                    # Snap exact off-grid pad centers at start/end of the path so KiCad sees 100% contact
                    for end_pt in (path[0], path[-1]):
                        exy = exact_xy_by_grid.get((end_pt[0], end_pt[1]))
                        if exy is not None:
                            sx, sy = self.coord.to_float(end_pt[0], end_pt[1])
                            if math.hypot(exy[0] - sx, exy[1] - sy) > 1e-4:
                                segs.append(Segment(exy[0], exy[1], sx, sy, rung_width, self.config.layers[end_pt[2]], net_id))
                    rung_segments.extend(segs)
                    rung_vias.extend(vias)
                    # Merge comp_b into comp_a AND add newly routed grid path cells for subsequent taps
                    merged_pts = comp_grid_pts.setdefault(comp_a, [])
                    merged_pts.extend(comp_grid_pts.get(comp_b, []))
                    merged_pts.extend(raw_path)
                    for k, cval in list(comp_of_term.items()):
                        if cval == comp_b:
                            comp_of_term[k] = comp_a

                if rung_diag is None:
                    new_segments = rung_segments
                    new_vias = rung_vias
                    achieved_width = rung_width
                    failure_diag = None
                    break
                failure_diag = rung_diag

            if failure_diag is None:
                if neckdown and achieved_width > self.config.track_width + 1e-3:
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
                        for p in all_net_pads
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
            "achieved_width_mm": round(achieved_width, 4),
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
        per_net_soft_penalty_zones: Optional[Dict[str, Sequence[Any]]] = None,
        bundle_buses: bool = True,
        via_cost: Optional[int] = None,
        max_iterations: Optional[int] = None,
        max_ripup: int = 2,
        cleanup: bool = True,
        neckdown: bool = True,
        negotiate: bool = True,
        negotiate_budget_s: Optional[float] = None,
        avoid_reference_voids: bool = False,
        pad_subsets: Optional[Dict[str, Sequence[str]]] = None,
        min_vias_per_transition: int = 1,
    ) -> Dict[str, Any]:
        """Route a batch of nets on the persistent in-memory obstacle map.

        Features:
        - `negotiate`: when True (default) and `len(net_names) >= 3`, runs a fast bounded Rust
          PathFinder congestion-negotiation pass (`plan_search.rs`) to compute congestion-informed
          net ordering + per-net negotiated guide lanes, falling back seamlessly to sequential+ripup.
        - `avoid_reference_voids`: adds soft penalties over adjacent reference-plane voids/splits
          (#595); automatically active for sensitive/high-speed nets whenever a reference plane exists.
        - `pad_subsets`: optional `{net_name: ["U1.1", "C1.2"]}` to route only between specified pads (#2072).
        - Stepped power width ladder (#1983): wide power nets (`w > 1.4 * base`) step down cleanly
          `[w, 0.75*w, 0.5*w, base]` when full width is blocked and record `achieved_widths_mm`.
        - `min_vias_per_transition`: places DRC-clear parallel companion vias on wide power nets
          (`w >= 1.2mm` or `min_vias_per_transition >= 2`) (#1974).
        - `per_net_soft_penalty_zones`, `bundle_buses`, and `max_ripup` intra-batch rip-up & reroute.
        """
        t0 = time.perf_counter()
        if net_widths:
            self.set_net_widths(net_widths)
        if soft_penalty_zones is not None:
            self.set_soft_penalty_zones(soft_penalty_zones)

        per_net_lower: Dict[str, Sequence[Any]] = {}
        if per_net_soft_penalty_zones:
            for k, v in per_net_soft_penalty_zones.items():
                if v:
                    per_net_lower[str(k).lower()] = v

        pad_subsets_lower: Dict[str, Sequence[str]] = {}
        if pad_subsets:
            for k, v in pad_subsets.items():
                if v:
                    pad_subsets_lower[str(k).lower()] = list(v)

        batch_net_ids = [self.name_to_net_id[n] for n in net_names if n in self.name_to_net_id]
        need_ref_voids = bool(avoid_reference_voids) or any(_is_sensitive_net(n) for n in net_names)
        ref_void_zones = self._get_reference_void_zones() if need_ref_voids else []
        pour_guard_zones = self._get_pour_guard_zones(batch_net_ids, net_names)

        def _extra_zones_for(n: str) -> Optional[List[Any]]:
            z_out: List[Any] = []
            pn = per_net_lower.get(n.lower())
            if pn:
                z_out.extend(pn)
            if pour_guard_zones:
                z_out.extend(pour_guard_zones)
            # Note: route_net() also adds ref_void_zones when avoid_reference_voids or _is_sensitive_net(n),
            # so we avoid duplicating them here.
            return z_out or None

        # Pre-rip if requested so PathFinder sees the clean post-rip board
        if rip_existing:
            for n in net_names:
                if n in self.name_to_net_id:
                    self.rip_net(n)

        # Optional bounded Rust PathFinder congestion-negotiation pass
        ordered_names = list(net_names)
        negotiated_guides: Dict[str, List[Tuple[int, int, int]]] = {}
        neg_stride = 1
        neg_meta: Dict[str, Any] = {"used": False}
        if negotiate and len(net_names) >= 3:
            eff_neg_budget = float(negotiate_budget_s) if negotiate_budget_s is not None else (0.25 if len(net_names) <= 6 else 1.0)
            try:
                neg_out = self._run_pathfinder_negotiation(
                    net_names,
                    pad_subsets_lower=pad_subsets_lower,
                    per_net_lower=per_net_lower,
                    ref_void_zones=ref_void_zones,
                    pour_guard_zones=pour_guard_zones,
                    avoid_reference_voids=avoid_reference_voids,
                    budget_s=eff_neg_budget,
                    max_rounds=12,
                )
                if neg_out is not None:
                    ordered_names, negotiated_guides, neg_stride, neg_meta = neg_out
            except Exception:
                neg_meta = {"used": False}

        routed_by_net: Dict[str, Dict[str, Any]] = {}
        achieved_widths: Dict[str, float] = {}
        failed_list: List[str] = []
        diagnostics: Dict[str, Any] = {}

        groups = self._group_bus_nets(ordered_names) if (bundle_buses and len(ordered_names) >= 2) else [(None, [n]) for n in ordered_names]
        bus_groups_report: Dict[str, List[str]] = {gk: list(gn) for gk, gn in groups if gk is not None}

        try:
            for group_key, group_nets in groups:
                if hasattr(self.working_obstacles, "clear_guide_corridors"):
                    self.working_obstacles.clear_guide_corridors()
                bus_leader_segs: List[Tuple[List[Segment], float]] = []
                for name in group_nets:
                    extra_zones = _extra_zones_for(name)
                    sub = pad_subsets_lower.get(name.lower())
                    guide_pts = negotiated_guides.get(name)

                    # Paint negotiated guide lane (plus any bus leader corridors in this group)
                    if guide_pts and hasattr(self.working_obstacles, "clear_guide_corridors"):
                        self.working_obstacles.clear_guide_corridors()
                        self._paint_negotiated_guide_corridor(guide_pts, half_width_cells=max(1, neg_stride), discount=180)
                        for b_segs, b_w in bus_leader_segs:
                            self._paint_bus_guide_corridors(b_segs, b_w)

                    segs_before = len(self.pcb_data.segments)
                    res = self.route_net(
                        name,
                        via_cost=via_cost,
                        max_iterations=max_iterations,
                        rip_existing=False,
                        cleanup=cleanup,
                        neckdown=neckdown,
                        extra_soft_penalty_zones=extra_zones,
                        pad_subset=sub,
                        min_vias_per_transition=min_vias_per_transition,
                        step_down_width=False,  # Pass 3 handles stepped width ladder after rip-up
                        avoid_reference_voids=avoid_reference_voids,
                    )
                    # Seamless fallback if negotiated guide corridor interfered
                    if not res.get("ok") and guide_pts and hasattr(self.working_obstacles, "clear_guide_corridors"):
                        self.working_obstacles.clear_guide_corridors()
                        res = self.route_net(
                            name,
                            via_cost=via_cost,
                            max_iterations=max_iterations,
                            rip_existing=False,
                            cleanup=cleanup,
                            neckdown=neckdown,
                            extra_soft_penalty_zones=extra_zones,
                            pad_subset=sub,
                            min_vias_per_transition=min_vias_per_transition,
                            step_down_width=False,
                            avoid_reference_voids=avoid_reference_voids,
                        )
                    if res.get("ok"):
                        routed_by_net[name] = res
                        if "achieved_width_mm" in res:
                            achieved_widths[name] = float(res["achieved_width_mm"])
                        if group_key is not None and len(self.pcb_data.segments) > segs_before:
                            eff_w = float(res.get("achieved_width_mm") or self.net_widths.get(name, self.config.track_width))
                            new_seg_slice = list(self.pcb_data.segments[segs_before:])
                            bus_leader_segs.append((new_seg_slice, eff_w))
                            self._paint_bus_guide_corridors(new_seg_slice, eff_w)
                    else:
                        failed_list.append(name)
                        diagnostics[name] = res.get("diagnostics") or {"error": res.get("error", "failed")}

            if hasattr(self.working_obstacles, "clear_guide_corridors"):
                self.working_obstacles.clear_guide_corridors()

            # Pass 2: Fast in-memory intra-batch rip-up & reroute for failed nets blocked by an earlier net in this batch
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
                            extra_soft_penalty_zones=_extra_zones_for(fname),
                            pad_subset=pad_subsets_lower.get(fname.lower()),
                            min_vias_per_transition=min_vias_per_transition,
                            step_down_width=False,
                            avoid_reference_voids=avoid_reference_voids,
                        )
                        if r_f.get("ok"):
                            r_b = self.route_net(
                                bname,
                                via_cost=via_cost,
                                max_iterations=max_iterations,
                                rip_existing=False,
                                cleanup=cleanup,
                                neckdown=neckdown,
                                extra_soft_penalty_zones=_extra_zones_for(bname),
                                pad_subset=pad_subsets_lower.get(bname.lower()),
                                min_vias_per_transition=min_vias_per_transition,
                                step_down_width=False,
                                avoid_reference_voids=avoid_reference_voids,
                            )
                            if r_b.get("ok"):
                                routed_by_net[fname] = r_f
                                routed_by_net[bname] = r_b
                                if "achieved_width_mm" in r_f:
                                    achieved_widths[fname] = float(r_f["achieved_width_mm"])
                                if "achieved_width_mm" in r_b:
                                    achieved_widths[bname] = float(r_b["achieved_width_mm"])
                                diagnostics.pop(fname, None)
                                rescued = True
                                break
                            # Re-routing blocker failed -> roll back failed net and restore blocker
                            self.rip_net(fname)
                        self._restore_net_copper(bname, saved_segs, saved_vias)
                    if not rescued:
                        still_failed.append(fname)
                failed_list = still_failed

            # Pass 3: Stepped power width ladder (#1983) for any still-failed wide power net
            if failed_list:
                remaining_failed: List[str] = []
                for fname in failed_list:
                    req_w = float(self.net_widths.get(fname, self.config.track_width))
                    ladder = self._width_ladder_for(req_w)
                    if len(ladder) <= 1:
                        remaining_failed.append(fname)
                        continue
                    rescued_ladder = False
                    for rung_w in ladder[1:]:
                        r_step = self.route_net(
                            fname,
                            width_mm=rung_w,
                            via_cost=via_cost,
                            max_iterations=max_iterations,
                            rip_existing=False,
                            cleanup=cleanup,
                            neckdown=neckdown,
                            extra_soft_penalty_zones=_extra_zones_for(fname),
                            pad_subset=pad_subsets_lower.get(fname.lower()),
                            min_vias_per_transition=min_vias_per_transition,
                            step_down_width=False,
                            avoid_reference_voids=avoid_reference_voids,
                        )
                        if r_step.get("ok"):
                            routed_by_net[fname] = r_step
                            achieved_widths[fname] = round(rung_w, 4)
                            diagnostics.pop(fname, None)
                            rescued_ladder = True
                            break
                    if not rescued_ladder:
                        remaining_failed.append(fname)
                failed_list = remaining_failed
        finally:
            if hasattr(self.working_obstacles, "clear_guide_corridors"):
                self.working_obstacles.clear_guide_corridors()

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
            "achieved_widths_mm": achieved_widths,
            "bus_groups": bus_groups_report,
            "negotiation": neg_meta,
            "diagnostics": diagnostics,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def route_batch(
        self,
        net_names: Sequence[str],
        *,
        rip_existing: bool = False,
        net_widths: Optional[Dict[str, float]] = None,
        soft_penalty_zones: Optional[Sequence[Any]] = None,
        per_net_soft_penalty_zones: Optional[Dict[str, Sequence[Any]]] = None,
        bundle_buses: bool = True,
        via_cost: Optional[int] = None,
        max_iterations: Optional[int] = None,
        max_ripup: int = 2,
        cleanup: bool = True,
        neckdown: bool = True,
        negotiate: bool = True,
        negotiate_budget_s: Optional[float] = None,
        avoid_reference_voids: bool = False,
        pad_subsets: Optional[Dict[str, Sequence[str]]] = None,
        min_vias_per_transition: int = 1,
    ) -> Dict[str, Any]:
        """Alias for `route_nets` supporting PathFinder negotiation, bus bundling, pad subsets, width ladder, multi-via arrays, and EMI/reference-void soft zones."""
        return self.route_nets(
            net_names,
            rip_existing=rip_existing,
            net_widths=net_widths,
            soft_penalty_zones=soft_penalty_zones,
            per_net_soft_penalty_zones=per_net_soft_penalty_zones,
            bundle_buses=bundle_buses,
            via_cost=via_cost,
            max_iterations=max_iterations,
            max_ripup=max_ripup,
            cleanup=cleanup,
            neckdown=neckdown,
            negotiate=negotiate,
            negotiate_budget_s=negotiate_budget_s,
            avoid_reference_voids=avoid_reference_voids,
            pad_subsets=pad_subsets,
            min_vias_per_transition=min_vias_per_transition,
        )

    # ------------------------------------------------------------------
    # In-process coupled differential-pair routing (Rust PoseRouter/Dubins)
    # ------------------------------------------------------------------
    def _resolve_diff_pair_specs(self, pairs: Sequence[Any]) -> List[Tuple[str, str, str]]:
        """Normalize diff-pair specs into `[(pair_name, p_net_name, n_net_name), ...]`.

        Accepts:
        - `[(p_net, n_net), ...]`
        - `[{"name": ..., "p": ..., "n": ...}, ...]`
        - Flat list of net names or glob patterns (e.g. `["USBD+", "USBD-"]` or `["USBD*"]`)
        """
        resolved: List[Tuple[str, str, str]] = []
        flat_patterns: List[str] = []
        for item in pairs:
            if isinstance(item, dict):
                p_name = str(item.get("p") or item.get("p_net") or item.get("pos") or "")
                n_name = str(item.get("n") or item.get("n_net") or item.get("neg") or "")
                base = str(item.get("name") or item.get("base") or p_name.rstrip("+_Pp"))
                if p_name and n_name:
                    resolved.append((base or f"{p_name}/{n_name}", p_name, n_name))
            elif isinstance(item, (tuple, list)) and len(item) == 2 and all(isinstance(x, str) for x in item):
                p_name, n_name = item[0], item[1]
                sp = _split_diff_suffix(p_name)
                base = sp[0] if sp else f"{p_name}/{n_name}"
                resolved.append((base, p_name, n_name))
            elif isinstance(item, str):
                flat_patterns.append(item)

        if flat_patterns:
            all_names = list(self.name_to_net_id.keys())
            matched: List[str] = []
            seen_m: Set[str] = set()
            for pat in flat_patterns:
                if any(ch in pat for ch in "*?["):
                    for bn in all_names:
                        if fnmatch.fnmatchcase(bn.lower(), pat.lower()) and bn not in seen_m:
                            matched.append(bn)
                            seen_m.add(bn)
                else:
                    for bn in all_names:
                        if (bn.lower() == pat.lower() or bn.lower().startswith(pat.lower())) and bn not in seen_m:
                            if bn.lower() == pat.lower() or _split_diff_suffix(bn) is not None:
                                matched.append(bn)
                                seen_m.add(bn)
            by_base: Dict[str, Dict[str, str]] = {}
            base_order: List[str] = []
            for bn in matched:
                sp = _split_diff_suffix(bn)
                if sp is None:
                    continue
                base, pol = sp
                key = base.lower()
                if key not in by_base:
                    by_base[key] = {"base": base}
                    base_order.append(key)
                by_base[key][pol] = bn
            for key in base_order:
                entry = by_base[key]
                if "P" in entry and "N" in entry:
                    resolved.append((entry["base"], entry["P"], entry["N"]))
        return resolved

    def _stamp_smd_pad_via_keepouts_on(self, obs: GridObstacleMap, coord: GridCoord) -> None:
        rects: List[Tuple[int, int, int, int]] = []
        gs = coord.grid_step
        for pads in self.pcb_data.pads_by_net.values():
            for pad in pads:
                if not _is_smd_pad(pad):
                    continue
                hx, hy = pad_rect_halfspan(pad)
                x0 = coord.to_grid(pad.global_x - max(0.0, hx - gs * 0.1), pad.global_y - max(0.0, hy - gs * 0.1))
                x1 = coord.to_grid(pad.global_x + max(0.0, hx - gs * 0.1), pad.global_y + max(0.0, hy - gs * 0.1))
                rects.append((min(x0[0], x1[0]), min(x0[1], x1[1]), max(x0[0], x1[0]), max(x0[1], x1[1])))
        obs.clear_smd_pad_via_keepouts()
        if rects:
            obs.add_smd_pad_via_keepouts_batch(rects)

    def route_diff_pairs(
        self,
        pairs: Sequence[Any],
        *,
        track_width: Optional[float] = None,
        diff_pair_gap: float = 0.2,
        clearance: Optional[float] = None,
        via_size: Optional[float] = None,
        via_drill: Optional[float] = None,
        via_cost: int = 500,
        turn_cost: int = 2000,
        same_net_pad_clearance: float = 0.25,
        rip_existing: bool = False,
        soft_penalty_zones: Optional[Sequence[Any]] = None,
        per_net_soft_penalty_zones: Optional[Dict[str, Sequence[Any]]] = None,
        max_iterations: Optional[int] = None,
        avoid_reference_voids: bool = True,
    ) -> Dict[str, Any]:
        """Route coupled differential pairs in-process on this persistent `RouterSession`.

        Uses KiCadRoutingTools' Rust `PoseRouter` (Dubins pose-based A*) directly in-process
        with full soft penalty zone + EMI avoidance + reference-plane void avoidance + SMD pad
        via keepout support. Caches the centerline obstacle map across the batch (incrementally
        updating newly routed pairs) instead of rebuilding full-board obstacle maps per pair.
        """
        t0 = time.perf_counter()
        from diff_pair_routing import centreline_extra_clearance, route_diff_pair_with_obstacles
        from layer_swap_fallback import add_own_stubs_as_obstacles_for_diff_pair
        from obstacle_map import (
            add_same_net_pad_drill_via_clearance,
            add_same_net_via_clearance,
        )
        from routing_config import DiffPairNet

        if soft_penalty_zones is not None:
            self.set_soft_penalty_zones(soft_penalty_zones)

        per_net_lower: Dict[str, Sequence[Any]] = {}
        if per_net_soft_penalty_zones:
            for k, v in per_net_soft_penalty_zones.items():
                if v:
                    per_net_lower[str(k).lower()] = v

        pair_specs = self._resolve_diff_pair_specs(pairs)
        if not pair_specs:
            return {
                "ok": False,
                "routed": [],
                "routed_nets": [],
                "failed": [],
                "segments": [],
                "vias": [],
                "skew_mm": {},
                "lengths_mm": {},
                "diagnostics": {"error": "No valid differential pairs resolved from input."},
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        eff_w = float(track_width if track_width is not None else self.config.track_width)
        eff_clr = float(clearance if clearance is not None else self.config.clearance)
        eff_gap = float(diff_pair_gap)
        eff_vs = float(via_size if via_size is not None else self.config.via_size)
        eff_vd = float(via_drill if via_drill is not None else self.config.via_drill)
        eff_max_iter = int(max_iterations if max_iterations is not None else self.config.max_iterations)

        dp_config = replace(
            self.config,
            track_width=eff_w,
            clearance=eff_clr,
            diff_pair_gap=eff_gap,
            via_size=eff_vs,
            via_drill=eff_vd,
            via_cost=int(via_cost),
            turn_cost=int(turn_cost),
            max_iterations=eff_max_iter,
        )
        if hasattr(dp_config, "same_net_pad_clearance"):
            dp_config.same_net_pad_clearance = float(same_net_pad_clearance)
        dp_extra_clr = float(centreline_extra_clearance(dp_config))
        dp_coord = GridCoord(dp_config.grid_step)

        routed_pairs: List[str] = []
        routed_nets: List[str] = []
        failed_pairs: List[str] = []
        all_segments: List[Dict[str, Any]] = []
        all_vias: List[Dict[str, Any]] = []
        skew_mm: Dict[str, float] = {}
        lengths_mm: Dict[str, Dict[str, float]] = {}
        diagnostics: Dict[str, Any] = {}

        # Validate pairs up front and pre-rip if requested so the batch-cached obstacle map is exact
        valid_pairs: List[Tuple[str, str, str, int, int]] = []
        for pair_name, p_name, n_name in pair_specs:
            p_id = self.name_to_net_id.get(p_name)
            n_id = self.name_to_net_id.get(n_name)
            if p_id is None or n_id is None:
                failed_pairs.append(pair_name)
                diagnostics[pair_name] = {"error": f"Unknown net(s): P={p_name!r}, N={n_name!r}"}
                continue
            if rip_existing:
                self.rip_net(p_name)
                self.rip_net(n_name)
            valid_pairs.append((pair_name, p_name, n_name, p_id, n_id))

        if not valid_pairs:
            return {
                "ok": len(failed_pairs) == 0,
                "routed": routed_pairs,
                "routed_nets": routed_nets,
                "failed": failed_pairs,
                "segments": all_segments,
                "vias": all_vias,
                "skew_mm": skew_mm,
                "lengths_mm": lengths_mm,
                "diagnostics": diagnostics,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        batch_nids = sorted({nid for _pn, _p, _n, pid, nid_ in valid_pairs for nid in (pid, nid_)})
        batch_net_names = [nm for _pn, p_n, n_n, _pid, _nid in valid_pairs for nm in (p_n, n_n)]
        ref_void_zones = self._get_reference_void_zones() if avoid_reference_voids else []
        pour_guard_zones = self._get_pour_guard_zones(batch_nids, batch_net_names)

        # Check whether single-track geometry matches self.config so we can reuse self.working_obstacles directly
        same_single_geom = (
            abs(eff_w - self.config.track_width) < 1e-6
            and abs(eff_clr - self.config.clearance) < 1e-6
            and abs(eff_vs - self.config.via_size) < 1e-6
            and abs(eff_vd - self.config.via_drill) < 1e-6
            and abs(dp_config.grid_step - self.config.grid_step) < 1e-6
            and list(dp_config.layers) == list(self.config.layers)
        )

        # Build centerline base obstacle map ONCE for the entire batch (and single-track map only if geometry differs)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            dp_base = build_base_obstacle_map(
                self.pcb_data,
                dp_config,
                batch_nids,
                extra_clearance=dp_extra_clr,
                static_base=True,
            )
            dp_net_cache = precompute_all_net_obstacles(
                self.pcb_data, batch_nids, dp_config, extra_clearance=dp_extra_clr
            )
            dp_working = build_working_obstacle_map(dp_base, dp_net_cache)
            if self.no_via_in_smd_pad:
                self._stamp_smd_pad_via_keepouts_on(dp_working, dp_coord)

            if same_single_geom:
                for nid in batch_nids:
                    if nid not in self.net_obstacles_cache:
                        self.net_obstacles_cache[nid] = precompute_net_obstacles(self.pcb_data, nid, self.config)
                        add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[nid])
                single_working = self.working_obstacles
                single_net_cache = self.net_obstacles_cache
            else:
                single_base = build_base_obstacle_map(
                    self.pcb_data,
                    dp_config,
                    batch_nids,
                    extra_clearance=0.0,
                    static_base=True,
                )
                single_net_cache = precompute_all_net_obstacles(
                    self.pcb_data, batch_nids, dp_config, extra_clearance=0.0
                )
                single_working = build_working_obstacle_map(single_base, single_net_cache)
                if self.no_via_in_smd_pad:
                    self._stamp_smd_pad_via_keepouts_on(single_working, dp_coord)

        for pair_name, p_name, n_name, p_id, n_id in valid_pairs:
            dp_net = DiffPairNet(
                base_name=pair_name,
                p_net_id=p_id,
                n_net_id=n_id,
                p_net_name=p_name,
                n_net_name=n_name,
                polarity_swap_allowed=False,
            )

            # Remove ONLY this pair's nets from the batch-cached maps, clone fresh for pair-specific extras
            remove_net_obstacles_from_cache(dp_working, dp_net_cache[p_id])
            remove_net_obstacles_from_cache(dp_working, dp_net_cache[n_id])
            remove_net_obstacles_from_cache(single_working, single_net_cache[p_id])
            remove_net_obstacles_from_cache(single_working, single_net_cache[n_id])

            result = None
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    dp_obs = dp_working.clone_fresh()
                    single_obs = single_working.clone_fresh()

                    # Ensure same-net via & drill clearance and own stubs are accounted for on this pair's clone
                    add_same_net_via_clearance(dp_obs, self.pcb_data, p_id, dp_config)
                    add_same_net_via_clearance(dp_obs, self.pcb_data, n_id, dp_config)
                    add_same_net_pad_drill_via_clearance(dp_obs, self.pcb_data, p_id, dp_config)
                    add_same_net_pad_drill_via_clearance(dp_obs, self.pcb_data, n_id, dp_config)
                    try:
                        add_own_stubs_as_obstacles_for_diff_pair(
                            dp_obs, self.pcb_data, p_id, n_id, dp_config, extra_clearance=dp_extra_clr
                        )
                    except Exception:
                        pass

                    # Apply board-wide + per-net EMI + reference-void + pour-guard soft penalty zones
                    pair_extra_zones: List[Any] = []
                    if p_name.lower() in per_net_lower:
                        pair_extra_zones.extend(per_net_lower[p_name.lower()])
                    if n_name.lower() in per_net_lower:
                        pair_extra_zones.extend(per_net_lower[n_name.lower()])
                    if ref_void_zones:
                        pair_extra_zones.extend(ref_void_zones)
                    if pour_guard_zones:
                        pair_extra_zones.extend(pour_guard_zones)
                    self._apply_soft_zones_for_net([p_id, n_id], extra_zones=pair_extra_zones or None, obstacles=dp_obs)
                    self._apply_soft_zones_for_net([p_id, n_id], extra_zones=pair_extra_zones or None, obstacles=single_obs)

                    result = route_diff_pair_with_obstacles(
                        self.pcb_data,
                        dp_net,
                        dp_config,
                        dp_obs,
                        base_obstacles=single_obs,
                        unrouted_stubs=[],
                    )

                if result and not result.get("failed") and result.get("new_segments"):
                    new_segs: List[Segment] = list(result.get("new_segments") or [])
                    new_vias: List[Via] = list(result.get("new_vias") or [])

                    # Commit to persistent pcb_data & incrementally update batch + session obstacle caches
                    self.pcb_data.segments.extend(new_segs)
                    self.pcb_data.vias.extend(new_vias)
                    for nid in (p_id, n_id):
                        dp_net_cache[nid] = precompute_net_obstacles(
                            self.pcb_data, nid, dp_config, extra_clearance=dp_extra_clr
                        )
                        if same_single_geom:
                            self.net_obstacles_cache[nid] = precompute_net_obstacles(self.pcb_data, nid, self.config)
                        else:
                            single_net_cache[nid] = precompute_net_obstacles(
                                self.pcb_data, nid, dp_config, extra_clearance=0.0
                            )
                            if nid in self.net_obstacles_cache:
                                refresh_net_obstacles(
                                    self.working_obstacles, self.net_obstacles_cache, self.pcb_data, self.config, [nid]
                                )
                            else:
                                self.net_obstacles_cache[nid] = precompute_net_obstacles(self.pcb_data, nid, self.config)
                                add_net_obstacles_from_cache(self.working_obstacles, self.net_obstacles_cache[nid])
            finally:
                # Always stamp (either updated or original) caches back into batch maps so refcounts stay balanced
                add_net_obstacles_from_cache(dp_working, dp_net_cache[p_id])
                add_net_obstacles_from_cache(dp_working, dp_net_cache[n_id])
                add_net_obstacles_from_cache(single_working, single_net_cache[p_id])
                add_net_obstacles_from_cache(single_working, single_net_cache[n_id])

            if not result or result.get("failed") or not result.get("new_segments"):
                failed_pairs.append(pair_name)
                diagnostics[pair_name] = {
                    "reason": (
                        "connector_graze"
                        if (isinstance(result, dict) and result.get("connector_graze"))
                        else "no_coupled_path"
                    ),
                    "iterations": int(result.get("iterations", 0)) if isinstance(result, dict) else 0,
                }
                continue

            new_segs = list(result.get("new_segments") or [])
            new_vias = list(result.get("new_vias") or [])

            # Measure P and N trace lengths and skew
            p_len = sum(
                math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                for s in self.pcb_data.segments
                if s.net_id == p_id
            )
            n_len = sum(
                math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                for s in self.pcb_data.segments
                if s.net_id == n_id
            )
            pair_skew = round(abs(p_len - n_len), 4)
            skew_mm[pair_name] = pair_skew
            lengths_mm[pair_name] = {
                "p_net": p_name,
                "n_net": n_name,
                "p_mm": round(p_len, 4),
                "n_mm": round(n_len, 4),
                "skew_mm": pair_skew,
            }

            routed_pairs.append(pair_name)
            routed_nets.extend([p_name, n_name])

            for s in new_segs:
                sname = self.net_id_to_name.get(s.net_id, p_name if s.net_id == p_id else n_name)
                all_segments.append(
                    {
                        "net": sname,
                        "layer": s.layer,
                        "width_mm": round(float(s.width), 4),
                        "start_mm": [round(float(s.start_x), 4), round(float(s.start_y), 4)],
                        "end_mm": [round(float(s.end_x), 4), round(float(s.end_y), 4)],
                    }
                )
            for v in new_vias:
                vname = self.net_id_to_name.get(v.net_id, p_name if v.net_id == p_id else n_name)
                all_vias.append(
                    {
                        "net": vname,
                        "x_mm": round(float(v.x), 4),
                        "y_mm": round(float(v.y), 4),
                        "size_mm": round(float(v.size), 4),
                        "drill_mm": round(float(v.drill), 4),
                    }
                )

        return {
            "ok": len(failed_pairs) == 0,
            "routed": routed_pairs,
            "routed_nets": routed_nets,
            "failed": failed_pairs,
            "segments": all_segments,
            "vias": all_vias,
            "skew_mm": skew_mm,
            "lengths_mm": lengths_mm,
            "diagnostics": diagnostics,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
