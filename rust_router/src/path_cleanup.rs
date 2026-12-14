//! Fast Rust post-route path cleanup & zombie-via pruning kernels.
//!
//! 1. `cleanup_grid_path`: obstacle-aware and soft-penalty-aware octilinear
//!    shortcutting, zero-travel via-bounce removal, and collinear vertex merge.
//! 2. `prune_zombie_vias`: detects single-layer orphan vias that connect fewer
//!    than 2 distinct copper layers on their net.

use pyo3::prelude::*;
use std::collections::HashMap;

use crate::obstacle_map::GridObstacleMap;
use crate::router::TrackMarginArg;

/// True if the vector `(dx, dy)` is octilinear (0°, 45°, or 90°).
#[inline]
fn is_octilinear(dx: i32, dy: i32) -> bool {
    dx == 0 || dy == 0 || dx.abs() == dy.abs()
}

/// Check if an octilinear chord from `(x0, y0)` to `(x1, y1)` on `layer` is
/// completely free of hard obstacles (at `margin`) and does not incur higher
/// total soft-penalty cost than `max_soft_cost`.
fn octilinear_chord_ok(
    obstacles: &GridObstacleMap,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    layer: usize,
    margin: f64,
    max_soft_cost: i64,
) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    if !is_octilinear(dx, dy) {
        return false;
    }
    let steps = dx.abs().max(dy.abs());
    if steps == 0 {
        return true;
    }
    let sx = dx.signum();
    let sy = dy.signum();
    let mut cx = x0;
    let mut cy = y0;
    let mut soft_sum: i64 = 0;
    for _ in 0..steps {
        let nx = cx + sx;
        let ny = cy + sy;
        if obstacles.segment_blocked(cx, cy, nx, ny, layer, margin) {
            return false;
        }
        soft_sum += obstacles.get_soft_penalty_cost(nx, ny, layer) as i64;
        if soft_sum > max_soft_cost {
            return false;
        }
        cx = nx;
        cy = ny;
    }
    true
}

/// Remove zero-travel layer bounces `(x, y, L1) -> (x, y, L2) -> (x, y, L1)`
/// and collapse consecutive vias at the same `(x, y)` (`L1 -> L2 -> L3` -> `L1 -> L3`).
fn collapse_redundant_vias(path: &[(i32, i32, u8)]) -> Vec<(i32, i32, u8)> {
    if path.len() <= 2 {
        return path.to_vec();
    }
    let mut cur: Vec<(i32, i32, u8)> = Vec::with_capacity(path.len());
    for &pt in path {
        // Deduplicate exact identical consecutive states
        if cur.last() == Some(&pt) {
            continue;
        }
        cur.push(pt);
        // Collapse stacked/bouncing vias at the same (gx, gy):
        // If cur[-3], cur[-2], cur[-1] all share the same (gx, gy):
        //   - L1 -> L2 -> L1 collapses to just L1
        //   - L1 -> L2 -> L3 collapses to L1 -> L3
        while cur.len() >= 3 {
            let n = cur.len();
            let a = cur[n - 3];
            let b = cur[n - 2];
            let c = cur[n - 1];
            if a.0 == b.0 && a.1 == b.1 && b.0 == c.0 && b.1 == c.1 {
                if a.2 == c.2 {
                    // L1 -> L2 -> L1: drop both L2 and duplicate L1
                    cur.truncate(n - 2);
                } else {
                    // L1 -> L2 -> L3: drop intermediate L2
                    cur.remove(n - 2);
                }
            } else {
                break;
            }
        }
    }
    cur
}

/// Collapse consecutive collinear points on the same layer into segment endpoints.
fn merge_collinear(path: &[(i32, i32, u8)]) -> Vec<(i32, i32, u8)> {
    if path.len() <= 2 {
        return path.to_vec();
    }
    let mut out: Vec<(i32, i32, u8)> = Vec::with_capacity(path.len());
    out.push(path[0]);
    for i in 1..path.len() - 1 {
        let prev = *out.last().unwrap();
        let cur = path[i];
        let next = path[i + 1];
        if prev.2 == cur.2 && cur.2 == next.2 {
            let dx1 = (cur.0 - prev.0).signum();
            let dy1 = (cur.1 - prev.1).signum();
            let dx2 = (next.0 - cur.0).signum();
            let dy2 = (next.1 - cur.1).signum();
            // Same direction AND non-zero step AND collinear (cross product == 0)
            let cross = (cur.0 - prev.0) as i64 * (next.1 - cur.1) as i64
                - (cur.1 - prev.1) as i64 * (next.0 - cur.0) as i64;
            if cross == 0 && dx1 == dx2 && dy1 == dy2 && (dx1 != 0 || dy1 != 0) {
                continue;
            }
        }
        out.push(cur);
    }
    out.push(*path.last().unwrap());
    out
}

/// Obstacle-aware & soft-penalty-aware octilinear shortcutting on a single-layer run.
fn shortcut_layer_run(
    run: &[(i32, i32, u8)],
    obstacles: &GridObstacleMap,
    margin: f64,
) -> Vec<(i32, i32, u8)> {
    if run.len() <= 2 {
        return run.to_vec();
    }
    let layer = run[0].2 as usize;
    // Precompute prefix sum of soft penalties along the original run so any shortcut
    // is guaranteed never to increase soft-penalty exposure.
    let mut soft_prefix: Vec<i64> = Vec::with_capacity(run.len());
    soft_prefix.push(0);
    for i in 1..run.len() {
        let c = obstacles.get_soft_penalty_cost(run[i].0, run[i].1, layer) as i64;
        soft_prefix.push(soft_prefix[i - 1] + c);
    }

    let mut out: Vec<(i32, i32, u8)> = Vec::with_capacity(run.len());
    let mut i = 0usize;
    out.push(run[0]);
    while i < run.len() - 1 {
        let mut best_j = i + 1;
        // Search from furthest vertex backward (capped lookahead of 128 cells for O(N) worst case)
        let max_j = (i + 128).min(run.len() - 1);
        for j in (i + 2..=max_j).rev() {
            let max_soft = soft_prefix[j] - soft_prefix[i];
            if octilinear_chord_ok(
                obstacles,
                run[i].0,
                run[i].1,
                run[j].0,
                run[j].1,
                layer,
                margin,
                max_soft,
            ) {
                best_j = j;
                break;
            }
        }
        out.push(run[best_j]);
        i = best_j;
    }
    out
}

/// Clean a routed grid path in Rust:
/// 1. Prune zero-travel via bounces and collapse stacked vias at the same (x, y).
/// 2. Eliminate stair-stepping and doglegs via obstacle-aware octilinear shortcutting.
/// 3. Merge consecutive collinear vertices into minimal clean segments.
#[pyfunction]
#[pyo3(signature = (path, obstacles, track_margin=TrackMarginArg::Scalar(0.0)))]
pub fn cleanup_grid_path(
    path: Vec<(i32, i32, u8)>,
    obstacles: &GridObstacleMap,
    track_margin: TrackMarginArg,
) -> Vec<(i32, i32, u8)> {
    if path.len() <= 2 {
        return path;
    }
    let cleaned_vias = collapse_redundant_vias(&path);
    if cleaned_vias.len() <= 2 {
        return cleaned_vias;
    }

    // Split into maximal single-layer runs and shortcut each run independently
    let mut out: Vec<(i32, i32, u8)> = Vec::with_capacity(cleaned_vias.len());
    let mut start = 0usize;
    while start < cleaned_vias.len() {
        let layer = cleaned_vias[start].2;
        let mut end = start + 1;
        while end < cleaned_vias.len() && cleaned_vias[end].2 == layer {
            end += 1;
        }
        let margin = track_margin.at(layer as usize);
        let run = shortcut_layer_run(&cleaned_vias[start..end], obstacles, margin);
        for pt in run {
            if out.last() != Some(&pt) {
                out.push(pt);
            }
        }
        start = end;
    }

    let final_path = merge_collinear(&collapse_redundant_vias(&out));
    final_path
}

/// Detect zombie (single-layer) vias that touch fewer than 2 distinct copper layers
/// on their net (considering segments + through-hole/multi-layer pads).
///
/// Inputs:
/// - `segments`: `Vec<(f64, f64, f64, f64, i32, i32)>` = `(x1, y1, x2, y2, layer_idx, net_id)`
/// - `vias`: `Vec<(f64, f64, i32)>` = `(x, y, net_id)`
/// - `pads`: `Vec<(f64, f64, f64, f64, u32, i32)>` = `(x, y, half_w, half_h, layer_mask, net_id)`
/// - `tol_mm`: endpoint-to-via contact tolerance in mm (default 0.05)
///
/// Returns sorted indices into `vias` that are single-layer zombie vias (0 or 1 layer touched).
#[pyfunction]
#[pyo3(signature = (segments, vias, pads=None, tol_mm=0.05))]
pub fn prune_zombie_vias(
    segments: Vec<(f64, f64, f64, f64, i32, i32)>,
    vias: Vec<(f64, f64, i32)>,
    pads: Option<Vec<(f64, f64, f64, f64, u32, i32)>>,
    tol_mm: f64,
) -> Vec<usize> {
    if vias.is_empty() {
        return Vec::new();
    }
    let tol2 = tol_mm.max(1e-6) * tol_mm.max(1e-6);

    // Index segments and pads by net_id for O(1) lookup per via
    let mut segs_by_net: HashMap<i32, Vec<(f64, f64, f64, f64, i32)>> = HashMap::new();
    for (x1, y1, x2, y2, lyr, net) in segments {
        segs_by_net.entry(net).or_default().push((x1, y1, x2, y2, lyr));
    }
    let mut pads_by_net: HashMap<i32, Vec<(f64, f64, f64, f64, u32)>> = HashMap::new();
    if let Some(pad_list) = pads {
        for (px, py, hw, hh, lmask, net) in pad_list {
            pads_by_net.entry(net).or_default().push((px, py, hw, hh, lmask));
        }
    }

    let mut zombies: Vec<usize> = Vec::new();
    for (idx, &(vx, vy, net)) in vias.iter().enumerate() {
        let mut layer_mask: u32 = 0;

        if let Some(net_segs) = segs_by_net.get(&net) {
            for &(x1, y1, x2, y2, lyr) in net_segs {
                if lyr < 0 || lyr >= 32 {
                    continue;
                }
                // Check distance from via (vx, vy) to segment (x1,y1)-(x2,y2)
                let dx = x2 - x1;
                let dy = y2 - y1;
                let len2 = dx * dx + dy * dy;
                let d2 = if len2 <= 1e-12 {
                    (vx - x1) * (vx - x1) + (vy - y1) * (vy - y1)
                } else {
                    let t = (((vx - x1) * dx + (vy - y1) * dy) / len2).clamp(0.0, 1.0);
                    let px = x1 + t * dx;
                    let py = y1 + t * dy;
                    (vx - px) * (vx - px) + (vy - py) * (vy - py)
                };
                if d2 <= tol2 {
                    layer_mask |= 1u32 << (lyr as u32);
                    if layer_mask.count_ones() >= 2 {
                        break;
                    }
                }
            }
        }

        if layer_mask.count_ones() < 2 {
            if let Some(net_pads) = pads_by_net.get(&net) {
                for &(px, py, hw, hh, pmask) in net_pads {
                    if (vx - px).abs() <= hw + tol_mm && (vy - py).abs() <= hh + tol_mm {
                        layer_mask |= pmask;
                        if layer_mask.count_ones() >= 2 {
                            break;
                        }
                    }
                }
            }
        }

        if layer_mask.count_ones() < 2 {
            zombies.push(idx);
        }
    }
    zombies
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_zero_travel_via_bounce_and_shortcuts_staircase() {
        let obs = GridObstacleMap::new(2);
        // Staircase on layer 0 + zero-travel via bounce to layer 1 and back
        let path = vec![
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (2, 1, 0),
            (2, 2, 0),
            (2, 2, 1), // bounce to L1
            (2, 2, 0), // bounce back to L0
            (3, 2, 0),
            (4, 2, 0),
        ];
        let cleaned = cleanup_grid_path(path, &obs, TrackMarginArg::Scalar(0.0));
        // (0,0)->(2,2) diagonal shortcut + (2,2)->(4,2) horizontal, zero vias!
        assert_eq!(cleaned, vec![(0, 0, 0), (2, 2, 0), (4, 2, 0)]);
    }

    #[test]
    fn respects_hard_obstacle_when_shortcutting() {
        let mut obs = GridObstacleMap::new(2);
        obs.add_blocked_cell(1, 1, 0);
        // Detour around (1,1): (0,0)->(1,0)->(2,0)->(2,1)->(2,2)
        let path = vec![(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 2, 0)];
        let cleaned = cleanup_grid_path(path, &obs, TrackMarginArg::Scalar(0.0));
        // Must NOT shortcut through blocked (1,1)
        assert_eq!(cleaned, vec![(0, 0, 0), (2, 0, 0), (2, 2, 0)]);
    }

    #[test]
    fn detects_zombie_single_layer_vias() {
        let segs = vec![
            (0.0, 0.0, 5.0, 0.0, 0, 1), // F.Cu connects via 0 and via 1
            (5.0, 0.0, 5.0, 5.0, 1, 1), // B.Cu connects ONLY via 1
        ];
        let vias = vec![
            (0.0, 0.0, 1), // zombie: only touches F.Cu (layer 0)
            (5.0, 0.0, 1), // valid: touches F.Cu (0) and B.Cu (1)
            (9.0, 9.0, 1), // zombie: touches 0 layers
        ];
        let zombies = prune_zombie_vias(segs, vias, None, 0.05);
        assert_eq!(zombies, vec![0, 2]);
    }
}
