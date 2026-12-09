// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Deterministic 2D/3D geometric operations: circular arc tessellation, trace-to-polygon
//! inflation, polygon-with-holes ROI clipping, and via-array clustering.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use rustems_stack::ConductorRole;

use crate::types::{BBox2Nm, ConductorShape, Point2Nm, Polygon2Nm, Scene, ViaBarrel};

/// Deterministically tessellates a circular arc from `start` through `mid` to `end`
/// (KiCad 3-point arc specification) with maximum chord sagitta error `<= chord_tol_nm`.
#[must_use]
pub fn tessellate_arc_3pt(
    start: Point2Nm,
    mid: Point2Nm,
    end: Point2Nm,
    chord_tol_nm: i64,
) -> Vec<Point2Nm> {
    let ax = start.x as f64;
    let ay = start.y as f64;
    let bx = mid.x as f64;
    let by = mid.y as f64;
    let cx = end.x as f64;
    let cy = end.y as f64;

    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1.0e-3 {
        // Collinear fallback
        return vec![start, end];
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    let r = (ax - ux).hypot(ay - uy);
    if !r.is_finite() || r < 1.0 {
        return vec![start, end];
    }

    let theta_s = (ay - uy).atan2(ax - ux);
    let theta_m = (by - uy).atan2(bx - ux);
    let theta_e = (cy - uy).atan2(cx - ux);

    // Determine CCW or CW sweep passing through `mid`.
    let norm_ccw = |a: f64| {
        let mut v = a % (2.0 * PI);
        if v < 0.0 {
            v += 2.0 * PI;
        }
        v
    };
    let dm_ccw = norm_ccw(theta_m - theta_s);
    let de_ccw = norm_ccw(theta_e - theta_s);
    let sweep = if dm_ccw <= de_ccw {
        de_ccw
    } else {
        de_ccw - 2.0 * PI
    };

    let tol = (chord_tol_nm.max(10) as f64).min(0.25 * r);
    let max_dtheta = if r > tol {
        2.0 * (1.0 - tol / r).clamp(-1.0, 1.0).acos()
    } else {
        PI / 4.0
    };
    let steps = ((sweep.abs() / max_dtheta.max(1.0e-3)).ceil() as usize).clamp(2, 256);

    let mut pts = Vec::with_capacity(steps + 1);
    pts.push(start);
    for k in 1..steps {
        let ang = theta_s + sweep * (k as f64) / (steps as f64);
        pts.push(Point2Nm::new(
            (ux + r * ang.cos()).round() as i64,
            (uy + r * ang.sin()).round() as i64,
        ));
    }
    pts.push(end);
    pts.dedup();
    pts
}

/// Inflates a polyline centerline with constant `width_nm` into a closed CCW `Polygon2Nm`
/// (with bevel/miter joins and optional round or flush end caps).
#[must_use]
pub fn polyline_to_polygon(
    pts: &[Point2Nm],
    width_nm: i64,
    round_caps: bool,
) -> Option<Polygon2Nm> {
    if pts.len() < 2 || width_nm <= 0 {
        return None;
    }
    let half_w = 0.5 * (width_nm as f64);
    let mut left = Vec::with_capacity(pts.len() + 8);
    let mut right = Vec::with_capacity(pts.len() + 8);

    // Compute unit tangents for each segment
    let mut seg_dirs: Vec<(f64, f64)> = Vec::with_capacity(pts.len() - 1);
    for w in pts.windows(2) {
        let dx = (w[1].x - w[0].x) as f64;
        let dy = (w[1].y - w[0].y) as f64;
        let len = dx.hypot(dy);
        if len > 1.0e-3 {
            seg_dirs.push((dx / len, dy / len));
        }
    }
    if seg_dirs.is_empty() {
        return None;
    }

    // Deduplicate consecutive identical points matching seg_dirs
    let mut clean_pts = vec![pts[0]];
    for &p in &pts[1..] {
        if Some(&p) != clean_pts.last() {
            clean_pts.push(p);
        }
    }
    if clean_pts.len() < 2 {
        return None;
    }

    let n_pts = clean_pts.len();
    for i in 0..n_pts {
        let p = clean_pts[i];
        let (nx, ny) = if i == 0 {
            let (tx, ty) = seg_dirs[0];
            (-ty, tx)
        } else if i == n_pts - 1 {
            let (tx, ty) = *seg_dirs.last().expect("non-empty seg_dirs");
            (-ty, tx)
        } else {
            let (tx0, ty0) = seg_dirs[i - 1];
            let (tx1, ty1) = seg_dirs[i];
            let n0x = -ty0;
            let n0y = tx0;
            let n1x = -ty1;
            let n1y = tx1;
            let bx = n0x + n1x;
            let by = n0y + n1y;
            let blen = bx.hypot(by);
            if blen < 1.0e-6 {
                (n0x, n0y)
            } else {
                let ux = bx / blen;
                let uy = by / blen;
                let cos_half = (ux * n0x + uy * n0y).clamp(0.5, 1.0);
                (ux / cos_half, uy / cos_half)
            }
        };
        left.push(Point2Nm::new(
            (p.x as f64 + half_w * nx).round() as i64,
            (p.y as f64 + half_w * ny).round() as i64,
        ));
        right.push(Point2Nm::new(
            (p.x as f64 - half_w * nx).round() as i64,
            (p.y as f64 - half_w * ny).round() as i64,
        ));
    }

    let mut outer = Vec::with_capacity(left.len() + right.len() + 12);
    // Start cap (if rounded): exact right-to-left semicircle centered at p0 facing -t
    if round_caps {
        let (tx, ty) = seg_dirs[0];
        let p0 = clean_pts[0];
        let cap_steps = 4usize;
        let base_x = ty;
        let base_y = -tx;
        for k in 1..cap_steps {
            let phi = PI * (k as f64) / (cap_steps as f64);
            // cos(phi) * right_n + sin(phi) * (-t)
            let dx = phi.cos() * base_x - phi.sin() * tx;
            let dy = phi.cos() * base_y - phi.sin() * ty;
            outer.push(Point2Nm::new(
                (p0.x as f64 + half_w * dx).round() as i64,
                (p0.y as f64 + half_w * dy).round() as i64,
            ));
        }
    }
    outer.extend_from_slice(&left);
    if round_caps {
        let (tx, ty) = *seg_dirs.last().expect("non-empty seg_dirs");
        let pn = clean_pts[n_pts - 1];
        let cap_steps = 4usize;
        // Left-to-right semicircle centered at pn facing +t:
        // cos(phi) * left_n + sin(phi) * (+t), where left_n = (-ty, tx)
        for k in 1..cap_steps {
            let phi = PI * (k as f64) / (cap_steps as f64);
            let dx = phi.cos() * (-ty) + phi.sin() * tx;
            let dy = phi.cos() * tx + phi.sin() * ty;
            outer.push(Point2Nm::new(
                (pn.x as f64 + half_w * dx).round() as i64,
                (pn.y as f64 + half_w * dy).round() as i64,
            ));
        }
    }
    outer.extend(right.into_iter().rev());

    let mut poly = Polygon2Nm {
        outer,
        holes: Vec::new(),
    };
    poly.normalize();
    if poly.outer.len() >= 3 && Polygon2Nm::ring_signed_area2(&poly.outer).abs() > 0 {
        Some(poly)
    } else {
        None
    }
}

/// Generates an N-gon approximating a circle centered at `center` with `radius_nm`.
#[must_use]
pub fn circle_polygon(center: Point2Nm, radius_nm: i64, sides: usize) -> Polygon2Nm {
    let n = sides.max(8);
    let r = radius_nm as f64;
    let mut outer = Vec::with_capacity(n);
    for k in 0..n {
        let ang = 2.0 * PI * (k as f64) / (n as f64);
        outer.push(Point2Nm::new(
            center.x + (r * ang.cos()).round() as i64,
            center.y + (r * ang.sin()).round() as i64,
        ));
    }
    let mut poly = Polygon2Nm {
        outer,
        holes: Vec::new(),
    };
    poly.normalize();
    poly
}

/// Clips a simple polygon ring against an axis-aligned bounding box using Sutherland-Hodgman.
#[must_use]
pub fn clip_ring_to_bbox(ring: &[Point2Nm], bbox: BBox2Nm) -> Vec<Point2Nm> {
    if ring.len() < 3 {
        return Vec::new();
    }
    let mut pts: Vec<(f64, f64)> = ring.iter().map(|p| (p.x as f64, p.y as f64)).collect();
    let min_x = bbox.min_x as f64;
    let max_x = bbox.max_x as f64;
    let min_y = bbox.min_y as f64;
    let max_y = bbox.max_y as f64;

    pts = clip_half_plane(
        &pts,
        |p| p.0 >= min_x,
        |a, b| {
            let t = (min_x - a.0) / (b.0 - a.0);
            (min_x, a.1 + t * (b.1 - a.1))
        },
    );
    pts = clip_half_plane(
        &pts,
        |p| p.0 <= max_x,
        |a, b| {
            let t = (max_x - a.0) / (b.0 - a.0);
            (max_x, a.1 + t * (b.1 - a.1))
        },
    );
    pts = clip_half_plane(
        &pts,
        |p| p.1 >= min_y,
        |a, b| {
            let t = (min_y - a.1) / (b.1 - a.1);
            (a.0 + t * (b.0 - a.0), min_y)
        },
    );
    pts = clip_half_plane(
        &pts,
        |p| p.1 <= max_y,
        |a, b| {
            let t = (max_y - a.1) / (b.1 - a.1);
            (a.0 + t * (b.0 - a.0), max_y)
        },
    );

    let mut out: Vec<Point2Nm> = pts
        .into_iter()
        .map(|(x, y)| Point2Nm::new(x.round() as i64, y.round() as i64))
        .collect();
    out.dedup();
    while out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

fn clip_half_plane(
    pts: &[(f64, f64)],
    inside: impl Fn((f64, f64)) -> bool,
    intersect: impl Fn((f64, f64), (f64, f64)) -> (f64, f64),
) -> Vec<(f64, f64)> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pts.len() + 4);
    let mut prev = *pts.last().expect("non-empty");
    let mut prev_in = inside(prev);
    for &curr in pts {
        let curr_in = inside(curr);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

/// Crops a `Scene` to an automatic Region-of-Interest (ROI) around specified nets (or all port
/// nets if `target_nets` is empty) expanded by `halo_nm`, preserving clipped return/ground planes.
#[must_use]
pub fn crop_scene_to_roi(scene: &Scene, target_nets: &[String], halo_nm: i64) -> Scene {
    let mut focus_nets: BTreeSet<String> = target_nets.iter().cloned().collect();
    if focus_nets.is_empty() {
        for p in &scene.ports {
            if let Some(net) = &p.positive.net {
                focus_nets.insert(net.clone());
            }
        }
    }

    let mut roi: Option<BBox2Nm> = None;
    let mut include_bb = |b: BBox2Nm| {
        roi = Some(match roi {
            Some(cur) => cur.union(b),
            None => b,
        });
    };

    for p in &scene.ports {
        let half = p.positive.width_nm.max(1000) / 2;
        include_bb(BBox2Nm::new(
            p.positive.center_nm.x - half,
            p.positive.center_nm.y - half,
            p.positive.center_nm.x + half,
            p.positive.center_nm.y + half,
        ));
    }
    for c in &scene.conductors {
        let is_plane = c.role_override == Some(ConductorRole::Plane)
            || scene
                .stackup
                .conductor_by_name(&c.layer)
                .is_some_and(|l| l.role == ConductorRole::Plane);
        if !is_plane && (focus_nets.is_empty() || focus_nets.contains(&c.net)) {
            if let Some(b) = c.polygon.bbox() {
                include_bb(b);
            }
        }
    }
    for bw in &scene.bondwires {
        include_bb(BBox2Nm::new(
            bw.start_nm.x.min(bw.end_nm.x),
            bw.start_nm.y.min(bw.end_nm.y),
            bw.start_nm.x.max(bw.end_nm.x),
            bw.start_nm.y.max(bw.end_nm.y),
        ));
    }

    let Some(roi_box) = roi.map(|b| b.expand(halo_nm.max(0))) else {
        return scene.clone();
    };

    let mut conductors = Vec::new();
    for c in &scene.conductors {
        let Some(bb) = c.polygon.bbox() else {
            continue;
        };
        if !bb.intersects(roi_box) {
            continue;
        }
        let clipped_outer = clip_ring_to_bbox(&c.polygon.outer, roi_box);
        if clipped_outer.len() < 3 || Polygon2Nm::ring_signed_area2(&clipped_outer).abs() == 0 {
            continue;
        }
        let mut clipped_holes = Vec::new();
        for h in &c.polygon.holes {
            let ch = clip_ring_to_bbox(h, roi_box);
            if ch.len() >= 3 && Polygon2Nm::ring_signed_area2(&ch).abs() > 0 {
                clipped_holes.push(ch);
            }
        }
        let mut poly = Polygon2Nm {
            outer: clipped_outer,
            holes: clipped_holes,
        };
        poly.normalize();
        conductors.push(ConductorShape {
            id: c.id,
            net: c.net.clone(),
            layer: c.layer.clone(),
            polygon: poly,
            role_override: c.role_override,
            param_tag: c.param_tag.clone(),
        });
    }

    let vias: Vec<ViaBarrel> = scene
        .vias
        .iter()
        .filter(|v| roi_box.contains_point(v.center_nm))
        .cloned()
        .collect();

    Scene {
        schema: scene.schema.clone(),
        name: scene.name.clone(),
        source: scene.source,
        stackup: scene.stackup.clone(),
        conductors,
        vias,
        bondwires: scene.bondwires.clone(),
        ports: scene.ports.clone(),
    }
}

/// Clusters closely spaced identical-layer vias within `cluster_pitch_nm` (e.g. dense IC
/// TopVia arrays) into area-equivalent and parallel-conductance-equivalent effective vias.
#[must_use]
pub fn cluster_via_arrays(vias: &[ViaBarrel], cluster_pitch_nm: i64) -> Vec<ViaBarrel> {
    if cluster_pitch_nm <= 0 || vias.len() <= 1 {
        return vias.to_vec();
    }
    let pitch_sq = (cluster_pitch_nm as f64) * (cluster_pitch_nm as f64);
    let mut visited = vec![false; vias.len()];
    let mut out = Vec::with_capacity(vias.len());
    let mut next_id = 1u32;

    for i in 0..vias.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut group = vec![i];
        let mut head = 0usize;
        while head < group.len() {
            let cur = &vias[group[head]];
            head += 1;
            for j in 0..vias.len() {
                if visited[j] {
                    continue;
                }
                let cand = &vias[j];
                if cand.net == cur.net
                    && cand.lower_layer == cur.lower_layer
                    && cand.upper_layer == cur.upper_layer
                {
                    let dx = (cand.center_nm.x - cur.center_nm.x) as f64;
                    let dy = (cand.center_nm.y - cur.center_nm.y) as f64;
                    if dx * dx + dy * dy <= pitch_sq {
                        visited[j] = true;
                        group.push(j);
                    }
                }
            }
        }
        if group.len() == 1 {
            let mut v = vias[group[0]].clone();
            v.id = next_id;
            next_id += 1;
            out.push(v);
        } else {
            let n = group.len() as f64;
            let cx = (group
                .iter()
                .map(|&idx| vias[idx].center_nm.x as f64)
                .sum::<f64>()
                / n)
                .round() as i64;
            let cy = (group
                .iter()
                .map(|&idx| vias[idx].center_nm.y as f64)
                .sum::<f64>()
                / n)
                .round() as i64;
            let total_r2: f64 = group
                .iter()
                .map(|&idx| (vias[idx].radius_nm as f64).powi(2))
                .sum();
            let eff_r = total_r2.sqrt().round() as i64;
            // Parallel combination of resistance overrides if present
            let g_sum: f64 = group
                .iter()
                .filter_map(|&idx| vias[idx].resistance_override_ohm)
                .filter(|&r| r > 0.0)
                .map(|r| 1.0 / r)
                .sum();
            let resistance_override_ohm = if g_sum > 0.0 { Some(1.0 / g_sum) } else { None };
            let first = &vias[group[0]];
            out.push(ViaBarrel {
                id: next_id,
                net: first.net.clone(),
                center_nm: Point2Nm::new(cx, cy),
                radius_nm: eff_r.max(1),
                lower_layer: first.lower_layer.clone(),
                upper_layer: first.upper_layer.clone(),
                resistance_override_ohm,
            });
            next_id += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_tessellation_bounds_chord_error() {
        // 90-degree arc of radius 1 mm centered at (0, 0)
        let r = 1_000_000_i64;
        let mid_c = ((r as f64) * std::f64::consts::FRAC_1_SQRT_2).round() as i64;
        let pts = tessellate_arc_3pt(
            Point2Nm::new(r, 0),
            Point2Nm::new(mid_c, mid_c),
            Point2Nm::new(0, r),
            5_000, // 5 um chord tolerance
        );
        assert!(pts.len() >= 6);
        assert_eq!(pts[0], Point2Nm::new(r, 0));
        assert_eq!(*pts.last().expect("non-empty"), Point2Nm::new(0, r));
        for p in &pts {
            let rad = (p.x as f64).hypot(p.y as f64);
            assert!((rad - r as f64).abs() <= 10.0, "vertex off circle: {rad}");
        }
    }

    #[test]
    fn via_clustering_preserves_parallel_conductance_and_area() {
        let vias: Vec<ViaBarrel> = (0..4)
            .map(|k| ViaBarrel {
                id: k + 1,
                net: "SIG".into(),
                center_nm: Point2Nm::new((k % 2) as i64 * 1500, (k / 2) as i64 * 1500),
                radius_nm: 450,
                lower_layer: "TopMetal1".into(),
                upper_layer: "TopMetal2".into(),
                resistance_override_ohm: Some(1.1),
            })
            .collect();
        let clustered = cluster_via_arrays(&vias, 2500);
        assert_eq!(clustered.len(), 1);
        assert_eq!(clustered[0].radius_nm, 900); // sqrt(4 * 450^2) = 900
        assert!((clustered[0].resistance_override_ohm.expect("R") - 0.275).abs() < 1.0e-12);
    }
}
