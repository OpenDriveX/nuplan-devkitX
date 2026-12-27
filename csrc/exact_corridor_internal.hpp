// Internal shared types for exact Euclidean corridors, GEOS exact polygon extraction, and ExactCorridorCache.
#pragma once

#include "exact_geom.hpp"
#include "geos_bridge.hpp"

#include <string>
#include <unordered_map>

namespace nuplan_fast {

// Exact local-origin linear path interpolation relative to anchor (ox, oy)
inline void exact_interp_xy_rel(
    const double* prog, const double* xy, Py_ssize_t n, double p, double ox, double oy,
    double& out_x, double& out_y) noexcept {
    const std::span<const double> prog_span{prog, static_cast<size_t>(n)};
    const auto it = std::ranges::lower_bound(prog_span, p);
    Py_ssize_t hi = std::distance(prog_span.begin(), it);
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    if (x_hi == x_lo) [[unlikely]] {
        out_x = xy[2 * lo] - ox;
        out_y = xy[2 * lo + 1] - oy;
        return;
    }
    const double alpha = (p - x_lo) / (x_hi - x_lo);
    out_x = (xy[2 * lo] - ox) + alpha * (xy[2 * hi] - xy[2 * lo]);
    out_y = (xy[2 * lo + 1] - oy) + alpha * (xy[2 * hi + 1] - xy[2 * lo + 1]);
}

inline double utm_aabb_pad(double v0, double v1) noexcept {
    const double m = std::max(std::fabs(v0), std::fabs(v1));
    return std::max(1e-8, 16.0 * std::numeric_limits<double>::epsilon() * m);
}

inline OBB2D shift_obb(const OBB2D& o, double sx, double sy) noexcept {
    // Recompute local AABB from shifted center to eliminate UTM half-ULP rounding loss
    const double cx = o.cx + sx;
    const double cy = o.cy + sy;
    const double ex = std::fabs(o.ux) * o.hx + std::fabs(o.uy) * o.hy;
    const double ey = std::fabs(o.uy) * o.hx + std::fabs(o.ux) * o.hy;
    const double px = 4.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(cx), ex});
    const double py = 4.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(cy), ey});
    return OBB2D{cx, cy, o.hx, o.hy, o.ux, o.uy, cx - ex - px, cy - ey - py, cx + ex + px, cy + ey + py};
}

inline void exact_interp_pose(
    const double* prog, const double* xy, const double* hu, Py_ssize_t n, double p,
    double& ox, double& oy, double& oh) noexcept {
    const std::span<const double> prog_span{prog, static_cast<size_t>(n)};
    const auto it = std::ranges::lower_bound(prog_span, p);
    Py_ssize_t hi = std::distance(prog_span.begin(), it);
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    if (x_hi == x_lo) [[unlikely]] {
        ox = xy[2 * lo];
        oy = xy[2 * lo + 1];
        oh = principal_value_exact_f64(hu[lo]);
        return;
    }
    ox = exact_lerp_dd(x_lo, x_hi, p, xy[2 * lo], xy[2 * hi]).hi;
    oy = exact_lerp_dd(x_lo, x_hi, p, xy[2 * lo + 1], xy[2 * hi + 1]).hi;
    oh = exact_interp_heading_f64(x_lo, x_hi, p, hu[lo], hu[hi]);
}

// Local-origin path slicing helpers: output pts_rel are relative to anchor (ox, oy) = (xy[0], xy[1]).
inline void slice_path_up_to_rel_tl(
    const double* prog, const double* xy, Py_ssize_t n, double progress,
    double ox, double oy, std::vector<double>& buf, Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_idx = std::upper_bound(prog, prog + n, progress) - prog;
    if (trim_idx < n) {
        double sx = 0.0, sy = 0.0;
        exact_interp_xy_rel(prog, xy, n, progress, ox, oy, sx, sy);
        const Py_ssize_t tail_count = n - trim_idx;
        const Py_ssize_t k = tail_count + 1;
        buf.resize(static_cast<size_t>(2 * k));
        buf[0] = sx;
        buf[1] = sy;
        for (Py_ssize_t i = 0; i < tail_count; ++i) {
            buf[static_cast<size_t>(2 * (i + 1))] = xy[2 * (trim_idx + i)] - ox;
            buf[static_cast<size_t>(2 * (i + 1) + 1)] = xy[2 * (trim_idx + i) + 1] - oy;
        }
        out_m = k;
        return;
    }
    buf.resize(4);
    buf[0] = xy[2 * (n - 2)] - ox;
    buf[1] = xy[2 * (n - 2) + 1] - oy;
    buf[2] = xy[2 * (n - 1)] - ox;
    buf[3] = xy[2 * (n - 1) + 1] - oy;
    out_m = 2;
}

inline void slice_path_range_rel_tl(
    const double* prog, const double* xy, Py_ssize_t n, double start, double end,
    double ox, double oy, std::vector<double>& buf, Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_front = std::upper_bound(prog, prog + n, start) - prog;
    if (trim_front >= n) {
        buf.resize(4);
        buf[0] = xy[2 * (n - 2)] - ox;
        buf[1] = xy[2 * (n - 2) + 1] - oy;
        buf[2] = xy[2 * (n - 1)] - ox;
        buf[3] = xy[2 * (n - 1) + 1] - oy;
        out_m = 2;
        return;
    }
    const Py_ssize_t trim_end = (std::lower_bound(prog, prog + n, end) - prog) - 1;
    if (trim_end < 0) {
        buf.resize(4);
        buf[0] = xy[0] - ox;
        buf[1] = xy[1] - oy;
        buf[2] = xy[2] - ox;
        buf[3] = xy[3] - oy;
        out_m = 2;
        return;
    }
    double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
    exact_interp_xy_rel(prog, xy, n, start, ox, oy, sx, sy);
    exact_interp_xy_rel(prog, xy, n, end, ox, oy, ex, ey);
    const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
    const Py_ssize_t k = mid_count + 2;
    buf.resize(static_cast<size_t>(2 * k));
    buf[0] = sx;
    buf[1] = sy;
    for (Py_ssize_t i = 0; i < mid_count; ++i) {
        buf[static_cast<size_t>(2 * (i + 1))] = xy[2 * (trim_front + i)] - ox;
        buf[static_cast<size_t>(2 * (i + 1) + 1)] = xy[2 * (trim_front + i) + 1] - oy;
    }
    buf[static_cast<size_t>(2 * (k - 1))] = ex;
    buf[static_cast<size_t>(2 * (k - 1) + 1)] = ey;
    out_m = k;
}

// ---------------------------------------------------------------------------
// Exact corridor decomposition: union of segment OBBs + exact outer circular join sectors
// ---------------------------------------------------------------------------
struct Sector2D {
    double cx;
    double cy;
    double r;
    double ax;  // unit start ray (CCW sweep a -> b, sweep angle 0 < theta <= pi)
    double ay;
    double bx;  // unit end ray
    double by;
    double minx;
    double miny;
    double maxx;
    double maxy;
};

[[nodiscard]] inline bool sector_in_cone(const Sector2D& s, double vx, double vy) noexcept {
    // a x v >= 0 and v x b >= 0 (exact for convex circular sectors 0 < theta <= pi, incl. semicircle)
    return (s.ax * vy - s.ay * vx >= 0.0) && (vx * s.by - vy * s.bx >= 0.0);
}

// Build exact outer circular join sector between incoming unit tangent (u0x, u0y) and outgoing (u1x, u1y)
// at vertex (vx, vy) with radius r. Returns false if collinear straight continuation (zero gap).
[[nodiscard]] inline bool make_join_sector(
    double vx, double vy, double r,
    double u0x, double u0y,
    double u1x, double u1y,
    Sector2D& out) noexcept {
    if (r <= 0.0) return false;
    const double cross = u0x * u1y - u0y * u1x;
    const double dot = u0x * u1x + u0y * u1y;
    double ax = 0.0, ay = 0.0, bx = 0.0, by = 0.0;
    if (cross > 1e-15) {
        // Left turn: outer wedge is on right side, sweeping CCW from right-normal(u0) to right-normal(u1)
        ax = u0y; ay = -u0x;
        bx = u1y; by = -u1x;
    } else if (cross < -1e-15) {
        // Right turn: outer wedge is on left side, sweeping CCW from left-normal(u1) to left-normal(u0)
        ax = -u1y; ay = u1x;
        bx = -u0y; by = u0x;
    } else if (dot >= 0.0) {
        return false;
    } else {
        // 180-degree hairpin reversal: forward semicircle on side v . u0 >= 0
        ax = u0y; ay = -u0x;
        bx = -u0y; by = u0x;
    }

    out.cx = vx;
    out.cy = vy;
    out.r = r;
    out.ax = ax;
    out.ay = ay;
    out.bx = bx;
    out.by = by;

    double minx = vx, maxx = vx, miny = vy, maxy = vy;
    auto incl = [&](double px, double py) noexcept {
        if (px < minx) minx = px;
        if (px > maxx) maxx = px;
        if (py < miny) miny = py;
        if (py > maxy) maxy = py;
    };
    incl(vx + r * ax, vy + r * ay);
    incl(vx + r * bx, vy + r * by);
    if (sector_in_cone(out, 1.0, 0.0))  incl(vx + r, vy);
    if (sector_in_cone(out, -1.0, 0.0)) incl(vx - r, vy);
    if (sector_in_cone(out, 0.0, 1.0))  incl(vx, vy + r);
    if (sector_in_cone(out, 0.0, -1.0)) incl(vx, vy - r);
    out.minx = minx;
    out.miny = miny;
    out.maxx = maxx;
    out.maxy = maxy;
    return true;
}

// Build conservative enclosing OBB along unit axis (ux, uy) for a range of OBB2Ds or Sector2Ds
inline OBB2D build_enclosing_obb_segs(
    const OBB2D* obbs, const uint8_t* valid, Py_ssize_t s0, Py_ssize_t s1) noexcept {
    Py_ssize_t first_v = -1, last_v = -1;
    for (Py_ssize_t i = s0; i < s1; ++i) {
        if (valid && !valid[i]) continue;
        if (first_v < 0) first_v = i;
        last_v = i;
    }
    if (first_v < 0) return make_obb(0.0, 0.0, -1.0, -1.0, 1.0, 0.0);
    double ux = obbs[first_v].ux, uy = obbs[first_v].uy;
    if (last_v > first_v) {
        const double dx = obbs[last_v].cx - obbs[first_v].cx;
        const double dy = obbs[last_v].cy - obbs[first_v].cy;
        const double L = std::hypot(dx, dy);
        if (L > 1e-9) { ux = dx / L; uy = dy / L; }
    }
    const double vx = -uy, vy = ux;
    double umin = std::numeric_limits<double>::infinity(), umax = -std::numeric_limits<double>::infinity();
    double vmin = std::numeric_limits<double>::infinity(), vmax = -std::numeric_limits<double>::infinity();
    for (Py_ssize_t i = first_v; i <= last_v; ++i) {
        if (valid && !valid[i]) continue;
        const auto& o = obbs[i];
        const double uc = o.cx * ux + o.cy * uy;
        const double vc = o.cx * vx + o.cy * vy;
        const double ru = o.hx * std::fabs(o.ux * ux + o.uy * uy) + o.hy * std::fabs(-o.uy * ux + o.ux * uy);
        const double rv = o.hx * std::fabs(o.ux * vx + o.uy * vy) + o.hy * std::fabs(-o.uy * vx + o.ux * vy);
        if (uc - ru < umin) umin = uc - ru;
        if (uc + ru > umax) umax = uc + ru;
        if (vc - rv < vmin) vmin = vc - rv;
        if (vc + rv > vmax) vmax = vc + rv;
    }
    const double pad = 1e-7;
    const double uc = 0.5 * (umin + umax), vc = 0.5 * (vmin + vmax);
    return make_obb(uc * ux + vc * vx, uc * uy + vc * vy, 0.5 * (umax - umin) + pad, 0.5 * (vmax - vmin) + pad, ux, uy);
}

inline OBB2D build_enclosing_obb_secs(
    const Sector2D* secs, const uint8_t* valid, Py_ssize_t s0, Py_ssize_t s1) noexcept {
    Py_ssize_t first_v = -1, last_v = -1;
    for (Py_ssize_t i = s0; i < s1; ++i) {
        if (valid && !valid[i]) continue;
        if (first_v < 0) first_v = i;
        last_v = i;
    }
    if (first_v < 0) return make_obb(0.0, 0.0, -1.0, -1.0, 1.0, 0.0);
    double ux = 1.0, uy = 0.0;
    if (last_v > first_v) {
        const double dx = secs[last_v].cx - secs[first_v].cx;
        const double dy = secs[last_v].cy - secs[first_v].cy;
        const double L = std::hypot(dx, dy);
        if (L > 1e-9) { ux = dx / L; uy = dy / L; }
    }
    const double vx = -uy, vy = ux;
    double umin = std::numeric_limits<double>::infinity(), umax = -std::numeric_limits<double>::infinity();
    double vmin = std::numeric_limits<double>::infinity(), vmax = -std::numeric_limits<double>::infinity();
    for (Py_ssize_t i = first_v; i <= last_v; ++i) {
        if (valid && !valid[i]) continue;
        const auto& s = secs[i];
        const double uc = s.cx * ux + s.cy * uy;
        const double vc = s.cx * vx + s.cy * vy;
        if (uc - s.r < umin) umin = uc - s.r;
        if (uc + s.r > umax) umax = uc + s.r;
        if (vc - s.r < vmin) vmin = vc - s.r;
        if (vc + s.r > vmax) vmax = vc + s.r;
    }
    const double pad = 1e-7;
    const double uc = 0.5 * (umin + umax), vc = 0.5 * (vmin + vmax);
    return make_obb(uc * ux + vc * vx, uc * uy + vc * vy, 0.5 * (umax - umin) + pad, 0.5 * (vmax - vmin) + pad, ux, uy);
}

struct PrecomputedPathSegments;

struct ExactCorridor {
    double ox{0.0};  // Local origin anchor (eliminates UTM ULP quantization on segment centers & caps)
    double oy{0.0};
    std::vector<OBB2D> seg_obbs;          // local coords relative to (ox, oy)
    std::vector<Sector2D> join_sectors;   // local coords relative to (ox, oy)
    std::vector<BlockAABB> seg_blocks;    // local coords relative to (ox, oy)
    std::vector<BlockAABB> sec_blocks;    // local coords relative to (ox, oy)
    std::vector<OBB2D> seg_block_obbs;    // tight enclosing OBB per seg_block (local coords)
    std::vector<OBB2D> sec_block_obbs;    // tight enclosing OBB per sec_block (local coords)
    OBB2D corr_obb{};                     // tight enclosing OBB of whole corridor (local coords)
    bool has_corr_obb{false};
    double loc_minx{std::numeric_limits<double>::infinity()};
    double loc_miny{std::numeric_limits<double>::infinity()};
    double loc_maxx{-std::numeric_limits<double>::infinity()};
    double loc_maxy{-std::numeric_limits<double>::infinity()};
    double minx{std::numeric_limits<double>::infinity()};   // global broadphase AABB
    double miny{std::numeric_limits<double>::infinity()};
    double maxx{-std::numeric_limits<double>::infinity()};
    double maxy{-std::numeric_limits<double>::infinity()};

    void clear() noexcept {
        ox = oy = 0.0;
        seg_obbs.clear();
        join_sectors.clear();
        seg_blocks.clear();
        sec_blocks.clear();
        seg_block_obbs.clear();
        sec_block_obbs.clear();
        has_corr_obb = false;
        loc_minx = loc_miny = minx = miny = std::numeric_limits<double>::infinity();
        loc_maxx = loc_maxy = maxx = maxy = -std::numeric_limits<double>::infinity();
    }

    inline void expand_aabb(double x0, double y0, double x1, double y1) noexcept {
        if (x0 < loc_minx) loc_minx = x0;
        if (y0 < loc_miny) loc_miny = y0;
        if (x1 > loc_maxx) loc_maxx = x1;
        if (y1 > loc_maxy) loc_maxy = y1;
    }

    inline void finalize_global_aabb() noexcept {
        if (loc_minx <= loc_maxx) {
            const double px = utm_aabb_pad(ox, ox + loc_maxx);
            const double py = utm_aabb_pad(oy, oy + loc_maxy);
            minx = loc_minx + ox - px;
            miny = loc_miny + oy - py;
            maxx = loc_maxx + ox + px;
            maxy = loc_maxy + oy + py;
        }
    }

    void build_blocks() noexcept {
        seg_blocks.clear();
        seg_block_obbs.clear();
        const Py_ssize_t ns = static_cast<Py_ssize_t>(seg_obbs.size());
        for (Py_ssize_t s0 = 0; s0 < ns; s0 += kBlockSegs) {
            const Py_ssize_t s1 = std::min(ns, s0 + kBlockSegs);
            double bx0 = seg_obbs[s0].minx, by0 = seg_obbs[s0].miny;
            double bx1 = seg_obbs[s0].maxx, by1 = seg_obbs[s0].maxy;
            for (Py_ssize_t i = s0 + 1; i < s1; ++i) {
                const auto& o = seg_obbs[i];
                if (o.minx < bx0) bx0 = o.minx;
                if (o.miny < by0) by0 = o.miny;
                if (o.maxx > bx1) bx1 = o.maxx;
                if (o.maxy > by1) by1 = o.maxy;
            }
            seg_blocks.push_back(BlockAABB{bx0, by0, bx1, by1, s0, s1});
            seg_block_obbs.push_back(build_enclosing_obb_segs(seg_obbs.data(), nullptr, s0, s1));
        }
        sec_blocks.clear();
        sec_block_obbs.clear();
        const Py_ssize_t nd = static_cast<Py_ssize_t>(join_sectors.size());
        for (Py_ssize_t d0 = 0; d0 < nd; d0 += kBlockSegs) {
            const Py_ssize_t d1 = std::min(nd, d0 + kBlockSegs);
            double bx0 = join_sectors[d0].minx, by0 = join_sectors[d0].miny;
            double bx1 = join_sectors[d0].maxx, by1 = join_sectors[d0].maxy;
            for (Py_ssize_t i = d0 + 1; i < d1; ++i) {
                const auto& sc = join_sectors[i];
                if (sc.minx < bx0) bx0 = sc.minx;
                if (sc.miny < by0) by0 = sc.miny;
                if (sc.maxx > bx1) bx1 = sc.maxx;
                if (sc.maxy > by1) by1 = sc.maxy;
            }
            sec_blocks.push_back(BlockAABB{bx0, by0, bx1, by1, d0, d1});
            sec_block_obbs.push_back(build_enclosing_obb_secs(join_sectors.data(), nullptr, d0, d1));
        }
        has_corr_obb = false;
        if (ns > 0) {
            double ux = seg_obbs[0].ux, uy = seg_obbs[0].uy;
            if (ns > 1) {
                const double dx = seg_obbs[ns - 1].cx - seg_obbs[0].cx;
                const double dy = seg_obbs[ns - 1].cy - seg_obbs[0].cy;
                const double L = std::hypot(dx, dy);
                if (L > 1e-9) { ux = dx / L; uy = dy / L; }
            }
            const double vx = -uy, vy = ux;
            double umin = std::numeric_limits<double>::infinity(), umax = -std::numeric_limits<double>::infinity();
            double vmin = std::numeric_limits<double>::infinity(), vmax = -std::numeric_limits<double>::infinity();
            for (const auto& o : seg_obbs) {
                const double uc = o.cx * ux + o.cy * uy;
                const double vc = o.cx * vx + o.cy * vy;
                const double ru = o.hx * std::fabs(o.ux * ux + o.uy * uy) + o.hy * std::fabs(-o.uy * ux + o.ux * uy);
                const double rv = o.hx * std::fabs(o.ux * vx + o.uy * vy) + o.hy * std::fabs(-o.uy * vx + o.ux * vy);
                if (uc - ru < umin) umin = uc - ru;
                if (uc + ru > umax) umax = uc + ru;
                if (vc - rv < vmin) vmin = vc - rv;
                if (vc + rv > vmax) vmax = vc + rv;
            }
            for (const auto& s : join_sectors) {
                const double uc = s.cx * ux + s.cy * uy;
                const double vc = s.cx * vx + s.cy * vy;
                if (uc - s.r < umin) umin = uc - s.r;
                if (uc + s.r > umax) umax = uc + s.r;
                if (vc - s.r < vmin) vmin = vc - s.r;
                if (vc + s.r > vmax) vmax = vc + s.r;
            }
            const double pad = 1e-7;
            const double uc = 0.5 * (umin + umax), vc = 0.5 * (vmin + vmax);
            corr_obb = make_obb(uc * ux + vc * vx, uc * uy + vc * vy, 0.5 * (umax - umin) + pad, 0.5 * (vmax - vmin) + pad, ux, uy);
            has_corr_obb = true;
        }
        finalize_global_aabb();
    }

    // Zero-sqrt slice builder from PrecomputedPathSegments (flat caps, same local origin (ox, oy) = (pre.ox, pre.oy)).
    void build_slice_from_precomputed(
        const PrecomputedPathSegments& pre,
        const double* prog, const double* xy, Py_ssize_t pn,
        double start_p, double end_p, double hw) noexcept;

    // Build exact Euclidean corridor from local coordinates pts_rel[0..m-1] anchored at (anchor_x, anchor_y).
    void build_rel(const double* pts_rel, Py_ssize_t m, double anchor_x, double anchor_y, double hw, bool square_caps) noexcept {
        clear();
        if (m < 2 || hw < 0.0) {
            return;
        }
        ox = anchor_x;
        oy = anchor_y;
        Py_ssize_t first_seg = -1;
        Py_ssize_t last_seg = -1;
        Py_ssize_t valid_count = 0;
        for (Py_ssize_t i = 0; i < m - 1; ++i) {
            const double dx = pts_rel[2 * (i + 1)] - pts_rel[2 * i];
            const double dy = pts_rel[2 * (i + 1) + 1] - pts_rel[2 * i + 1];
            if (dx * dx + dy * dy > 0.0) {
                if (first_seg < 0) first_seg = i;
                last_seg = i;
                ++valid_count;
            }
        }
        if (first_seg < 0) {
            if (square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(pts_rel[0], pts_rel[1], hw, hw, 1.0, 0.0);
                seg_obbs.push_back(sq);
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
                build_blocks();
            }
            return;
        }
        const bool is_closed =
            (valid_count >= 3) &&
            (pts_rel[2 * first_seg] == pts_rel[2 * (last_seg + 1)]) &&
            (pts_rel[2 * first_seg + 1] == pts_rel[2 * (last_seg + 1) + 1]);

        seg_obbs.reserve(static_cast<size_t>(valid_count));
        if (valid_count > 1) join_sectors.reserve(static_cast<size_t>(valid_count));

        bool has_prev = false;
        double prev_ux = 0.0, prev_uy = 0.0;
        double first_ux = 0.0, first_uy = 0.0;
        // Track current collinear segment run [run_ax, run_ay] -> [run_bx, run_by] to coalesce
        // zero-bend consecutive segments into one exact OBB (0-drift: checks perpendicular deviation <= 1e-13 m).
        bool has_run = false;
        double run_ax = 0.0, run_ay = 0.0, run_bx = 0.0, run_by = 0.0;
        double run_ux = 0.0, run_uy = 0.0;
        bool run_is_first = false;
        auto flush_run = [&](bool run_is_last) noexcept {
            if (!has_run) return;
            const double dx = run_bx - run_ax;
            const double dy = run_by - run_ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 0.0) { has_run = false; return; }
            const double len = std::sqrt(len2);
            const double inv_len = 1.0 / len;
            const double ux = dx * inv_len;
            const double uy = dy * inv_len;
            double ext_lo = 0.0;
            double ext_hi = 0.0;
            if (square_caps && !is_closed) {
                if (run_is_first) ext_lo = hw;
                if (run_is_last) ext_hi = hw;
            }
            const double cx = run_ax + 0.5 * (dx + (ext_hi - ext_lo) * ux);
            const double cy = run_ay + 0.5 * (dy + (ext_hi - ext_lo) * uy);
            const double hx = 0.5 * (len + ext_lo + ext_hi);
            const OBB2D obb = make_obb(cx, cy, hx, hw, ux, uy);
            seg_obbs.push_back(obb);
            expand_aabb(obb.minx, obb.miny, obb.maxx, obb.maxy);
            if (has_prev) {
                Sector2D sec;
                if (make_join_sector(run_ax, run_ay, hw, prev_ux, prev_uy, ux, uy, sec)) {
                    join_sectors.push_back(sec);
                    expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
                }
            } else {
                first_ux = ux;
                first_uy = uy;
                has_prev = true;
            }
            prev_ux = ux;
            prev_uy = uy;
            has_run = false;
        };

        for (Py_ssize_t i = first_seg; i <= last_seg; ++i) {
            const double ax = pts_rel[2 * i];
            const double ay = pts_rel[2 * i + 1];
            const double bx = pts_rel[2 * (i + 1)];
            const double by = pts_rel[2 * (i + 1) + 1];
            const double dx = bx - ax;
            const double dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 0.0) continue;
            const double len = std::sqrt(len2);
            const double inv_len = 1.0 / len;
            const double ux = dx * inv_len;
            const double uy = dy * inv_len;
            if (has_run) {
                const double dot = run_ux * ux + run_uy * uy;
                const double perp = std::fabs((bx - run_ax) * run_uy - (by - run_ay) * run_ux);
                if (dot > 0.0 && std::fabs(run_ux * uy - run_uy * ux) <= 1e-12 && perp <= 1e-13) {
                    run_bx = bx;
                    run_by = by;
                    continue;
                }
                flush_run(false);
            }
            has_run = true;
            run_ax = ax; run_ay = ay;
            run_bx = bx; run_by = by;
            run_ux = ux; run_uy = uy;
            run_is_first = (i == first_seg);
        }
        flush_run(true);

        if (is_closed && has_prev) {
            Sector2D sec;
            if (make_join_sector(pts_rel[2 * first_seg], pts_rel[2 * first_seg + 1], hw, prev_ux, prev_uy, first_ux, first_uy, sec)) {
                join_sectors.push_back(sec);
                expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
            }
        }
        build_blocks();
    }

    // Build exact Euclidean corridor for global polyline pts[0..m-1] with half-width hw.
    void build(const double* pts, Py_ssize_t m, double hw, bool square_caps) noexcept {
        clear();
        if (m < 2 || hw < 0.0) {
            return;
        }
        ox = pts[0];
        oy = pts[1];
        Py_ssize_t first_seg = -1;
        Py_ssize_t last_seg = -1;
        Py_ssize_t valid_count = 0;
        for (Py_ssize_t i = 0; i < m - 1; ++i) {
            const double dx = pts[2 * (i + 1)] - pts[2 * i];
            const double dy = pts[2 * (i + 1) + 1] - pts[2 * i + 1];
            if (dx * dx + dy * dy > 0.0) {
                if (first_seg < 0) first_seg = i;
                last_seg = i;
                ++valid_count;
            }
        }
        if (first_seg < 0) {
            if (square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(0.0, 0.0, hw, hw, 1.0, 0.0);
                seg_obbs.push_back(sq);
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
                build_blocks();
            }
            return;
        }
        const bool is_closed =
            (valid_count >= 3) &&
            (pts[2 * first_seg] == pts[2 * (last_seg + 1)]) &&
            (pts[2 * first_seg + 1] == pts[2 * (last_seg + 1) + 1]);

        seg_obbs.reserve(static_cast<size_t>(valid_count));
        if (valid_count > 1) join_sectors.reserve(static_cast<size_t>(valid_count));

        bool has_prev = false;
        double prev_ux = 0.0, prev_uy = 0.0;
        double first_ux = 0.0, first_uy = 0.0;
        for (Py_ssize_t i = first_seg; i <= last_seg; ++i) {
            const double ax = pts[2 * i] - ox;
            const double ay = pts[2 * i + 1] - oy;
            const double bx = pts[2 * (i + 1)] - ox;
            const double by = pts[2 * (i + 1) + 1] - oy;
            const double dx = bx - ax;
            const double dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 0.0) continue;
            const double len = std::sqrt(len2);
            const double inv_len = 1.0 / len;
            const double ux = dx * inv_len;
            const double uy = dy * inv_len;
            double ext_lo = 0.0;
            double ext_hi = 0.0;
            if (square_caps && !is_closed) {
                if (i == first_seg) ext_lo = hw;
                if (i == last_seg) ext_hi = hw;
            }
            const double cx = ax + 0.5 * (dx + (ext_hi - ext_lo) * ux);
            const double cy = ay + 0.5 * (dy + (ext_hi - ext_lo) * uy);
            const double hx = 0.5 * (len + ext_lo + ext_hi);
            const OBB2D obb = make_obb(cx, cy, hx, hw, ux, uy);
            seg_obbs.push_back(obb);
            expand_aabb(obb.minx, obb.miny, obb.maxx, obb.maxy);

            if (has_prev) {
                Sector2D sec;
                if (make_join_sector(ax, ay, hw, prev_ux, prev_uy, ux, uy, sec)) {
                    join_sectors.push_back(sec);
                    expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
                }
            } else {
                first_ux = ux;
                first_uy = uy;
                has_prev = true;
            }
            prev_ux = ux;
            prev_uy = uy;
        }

        if (is_closed && has_prev) {
            Sector2D sec;
            if (make_join_sector(pts[2 * first_seg] - ox, pts[2 * first_seg + 1] - oy, hw, prev_ux, prev_uy, first_ux, first_uy, sec)) {
                join_sectors.push_back(sec);
                expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
            }
        }
        build_blocks();
    }
};

struct SuperBlock {
    double minx;
    double miny;
    double maxx;
    double maxy;
    OBB2D obb;
    Py_ssize_t blk_start;
    Py_ssize_t blk_end;
};

static constexpr Py_ssize_t kSuperBlocks = 8;  // 8 blocks * 8 segs = 64 segs (~32m) per superblock

// Precomputed windowed path segment cache with 2-level block/superblock AABB+OBB hierarchy anchored at (ox, oy)
struct PrecomputedPathSegments {
    double ox{0.0};
    double oy{0.0};
    Py_ssize_t win_lo{0};
    Py_ssize_t win_hi{0};  // exclusive upper knot index for segments: segs [win_lo .. win_hi-1], knots [win_lo .. win_hi]
    double hw{0.0};
    std::vector<OBB2D> seg_obbs;          // size win_hi - win_lo (local coords relative to ox, oy)
    std::vector<uint8_t> seg_valid;       // size win_hi - win_lo
    std::vector<Sector2D> join_sectors;   // size win_hi - win_lo (local coords relative to ox, oy)
    std::vector<uint8_t> sector_valid;    // size win_hi - win_lo
    std::vector<BlockAABB> seg_blocks;    // local coords relative to ox, oy
    std::vector<BlockAABB> sec_blocks;    // local coords relative to ox, oy
    std::vector<OBB2D> seg_block_obbs;    // tight enclosing OBB per seg_block
    std::vector<OBB2D> sec_block_obbs;    // tight enclosing OBB per sec_block
    std::vector<SuperBlock> seg_sblocks;  // 2nd-level superblocks (64 segs) for O(N/64) broadphase reject
    std::vector<SuperBlock> sec_sblocks;  // 2nd-level superblocks (64 secs)
    std::vector<BlockAABB> seg_suffix_aabb; // suffix union AABB for blocks [b .. end) -> O(1) build_tail_flat!
    std::vector<BlockAABB> sec_suffix_aabb;
    std::vector<Py_ssize_t> sharp_secs;         // sorted indices k where sector_valid[k] && cos(bend) < 0.9801
    std::vector<Py_ssize_t> geos_simp_segs;     // sorted indices k where seg_valid[k] && len <= 0.011 * hw (GEOS SIMPLIFY_FACTOR=0.01)
    std::vector<Py_ssize_t> chord_overhang_segs; // sorted indices k where seg_valid[k] && len <= hw * (tan_l + tan_r) * 1.05 + 1e-4

    void build_range(const double* xy, Py_ssize_t lo, Py_ssize_t hi, double half_w) noexcept {
        seg_obbs.clear();
        seg_valid.clear();
        join_sectors.clear();
        sector_valid.clear();
        seg_blocks.clear();
        sec_blocks.clear();
        seg_block_obbs.clear();
        sec_block_obbs.clear();
        seg_sblocks.clear();
        sec_sblocks.clear();
        seg_suffix_aabb.clear();
        sec_suffix_aabb.clear();
        sharp_secs.clear();
        geos_simp_segs.clear();
        chord_overhang_segs.clear();
        hw = half_w;
        ox = oy = 0.0;
        if (hi <= lo || half_w < 0.0) {
            win_lo = 0;
            win_hi = 0;
            return;
        }
        win_lo = lo;
        win_hi = hi;
        ox = xy[2 * lo];
        oy = xy[2 * lo + 1];

        const Py_ssize_t ns = hi - lo;
        seg_obbs.resize(static_cast<size_t>(ns));
        seg_valid.resize(static_cast<size_t>(ns));
        join_sectors.resize(static_cast<size_t>(ns));
        sector_valid.assign(static_cast<size_t>(ns), 0);

        const double simp_len_thresh = std::max(1e-9, 0.011 * half_w);
        std::vector<double> seg_tan_sum(static_cast<size_t>(ns), 0.0);
        Py_ssize_t prev_valid = -1;
        for (Py_ssize_t k = 0; k < ns; ++k) {
            const Py_ssize_t i = lo + k;
            const double ax = xy[2 * i] - ox, ay = xy[2 * i + 1] - oy;
            const double bx = xy[2 * (i + 1)] - ox, by = xy[2 * (i + 1) + 1] - oy;
            const double dx = bx - ax, dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (dx == 0.0 && dy == 0.0) {
                seg_valid[k] = 0;
                seg_obbs[k] = OBB2D{};
                continue;
            }
            if (len2 <= 0.0) {
                // Non-zero subnormal/underflowing segment: GEOS still sees distinct vertices!
                seg_valid[k] = 0;
                seg_obbs[k] = OBB2D{};
                geos_simp_segs.push_back(k);
                continue;
            }
            const double len = std::sqrt(len2);
            const double inv_l = 1.0 / len;
            const double ux = dx * inv_l;
            const double uy = dy * inv_l;
            seg_valid[k] = 1;
            seg_obbs[k] = make_obb(ax + 0.5 * dx, ay + 0.5 * dy, 0.5 * len, half_w, ux, uy);
            if (len <= simp_len_thresh) {
                geos_simp_segs.push_back(k);
            }
            if (prev_valid >= 0) {
                const double prev_ux = seg_obbs[prev_valid].ux;
                const double prev_uy = seg_obbs[prev_valid].uy;
                const double c = std::clamp(prev_ux * ux + prev_uy * uy, -1.0, 1.0);
                const double t_half = (c > -1.0 + 1e-12) ? std::sqrt(std::max(0.0, (1.0 - c) / (1.0 + c))) : 1e9;
                seg_tan_sum[static_cast<size_t>(prev_valid)] += t_half;
                seg_tan_sum[static_cast<size_t>(k)] += t_half;
                Sector2D sec;
                if (make_join_sector(ax, ay, half_w, prev_ux, prev_uy, ux, uy, sec)) {
                    join_sectors[k] = sec;
                    sector_valid[k] = 1;
                    if (sec.ax * sec.bx + sec.ay * sec.by < 0.9801) {
                        sharp_secs.push_back(k);
                    }
                }
            }
            prev_valid = k;
        }
        for (Py_ssize_t k = 0; k < ns; ++k) {
            if (!seg_valid[k]) continue;
            const double len = 2.0 * seg_obbs[k].hx;
            if (len <= simp_len_thresh || len <= half_w * seg_tan_sum[static_cast<size_t>(k)] * 1.05 + 1e-4) {
                chord_overhang_segs.push_back(k);
            }
        }

        for (Py_ssize_t s0 = 0; s0 < ns; s0 += kBlockSegs) {
            const Py_ssize_t s1 = std::min(ns, s0 + kBlockSegs);
            double bx0 = std::numeric_limits<double>::infinity();
            double by0 = std::numeric_limits<double>::infinity();
            double bx1 = -std::numeric_limits<double>::infinity();
            double by1 = -std::numeric_limits<double>::infinity();
            for (Py_ssize_t k = s0; k < s1; ++k) {
                if (!seg_valid[k]) continue;
                const auto& o = seg_obbs[k];
                if (o.minx < bx0) bx0 = o.minx;
                if (o.miny < by0) by0 = o.miny;
                if (o.maxx > bx1) bx1 = o.maxx;
                if (o.maxy > by1) by1 = o.maxy;
            }
            seg_blocks.push_back(BlockAABB{bx0, by0, bx1, by1, s0, s1});
            seg_block_obbs.push_back(build_enclosing_obb_segs(seg_obbs.data(), seg_valid.data(), s0, s1));
        }
        for (Py_ssize_t d0 = 0; d0 < ns; d0 += kBlockSegs) {
            const Py_ssize_t d1 = std::min(ns, d0 + kBlockSegs);
            double bx0 = std::numeric_limits<double>::infinity();
            double by0 = std::numeric_limits<double>::infinity();
            double bx1 = -std::numeric_limits<double>::infinity();
            double by1 = -std::numeric_limits<double>::infinity();
            for (Py_ssize_t k = d0; k < d1; ++k) {
                if (!sector_valid[k]) continue;
                const auto& sc = join_sectors[k];
                if (sc.minx < bx0) bx0 = sc.minx;
                if (sc.miny < by0) by0 = sc.miny;
                if (sc.maxx > bx1) bx1 = sc.maxx;
                if (sc.maxy > by1) by1 = sc.maxy;
            }
            sec_blocks.push_back(BlockAABB{bx0, by0, bx1, by1, d0, d1});
            sec_block_obbs.push_back(build_enclosing_obb_secs(join_sectors.data(), sector_valid.data(), d0, d1));
        }
        // Build O(1) suffix union AABBs for build_tail_flat!
        auto build_suffix = [](const std::vector<BlockAABB>& blks, std::vector<BlockAABB>& suf) noexcept {
            const size_t nb = blks.size();
            suf.resize(nb);
            double x0 = std::numeric_limits<double>::infinity();
            double y0 = std::numeric_limits<double>::infinity();
            double x1 = -std::numeric_limits<double>::infinity();
            double y1 = -std::numeric_limits<double>::infinity();
            for (size_t i = nb; i-- > 0;) {
                const auto& bk = blks[i];
                if (bk.minx <= bk.maxx) {
                    if (bk.minx < x0) x0 = bk.minx;
                    if (bk.miny < y0) y0 = bk.miny;
                    if (bk.maxx > x1) x1 = bk.maxx;
                    if (bk.maxy > y1) y1 = bk.maxy;
                }
                suf[i] = BlockAABB{x0, y0, x1, y1, bk.seg_start, nb ? blks.back().seg_end : 0};
            }
        };
        build_suffix(seg_blocks, seg_suffix_aabb);
        build_suffix(sec_blocks, sec_suffix_aabb);
        // Build 2nd-level SuperBlocks (8 blocks = 64 segs) with tight enclosing OBBs
        const Py_ssize_t n_sb = static_cast<Py_ssize_t>(seg_blocks.size());
        for (Py_ssize_t b0 = 0; b0 < n_sb; b0 += kSuperBlocks) {
            const Py_ssize_t b1 = std::min(n_sb, b0 + kSuperBlocks);
            double x0 = std::numeric_limits<double>::infinity(), y0 = x0;
            double x1 = -x0, y1 = -x0;
            for (Py_ssize_t b = b0; b < b1; ++b) {
                const auto& bk = seg_blocks[b];
                if (bk.minx > bk.maxx) continue;
                if (bk.minx < x0) x0 = bk.minx;
                if (bk.miny < y0) y0 = bk.miny;
                if (bk.maxx > x1) x1 = bk.maxx;
                if (bk.maxy > y1) y1 = bk.maxy;
            }
            const OBB2D sobb = build_enclosing_obb_segs(
                seg_obbs.data(), seg_valid.data(), seg_blocks[b0].seg_start, seg_blocks[b1 - 1].seg_end);
            seg_sblocks.push_back(SuperBlock{x0, y0, x1, y1, sobb, b0, b1});
        }
        const Py_ssize_t n_cb = static_cast<Py_ssize_t>(sec_blocks.size());
        for (Py_ssize_t b0 = 0; b0 < n_cb; b0 += kSuperBlocks) {
            const Py_ssize_t b1 = std::min(n_cb, b0 + kSuperBlocks);
            double x0 = std::numeric_limits<double>::infinity(), y0 = x0;
            double x1 = -x0, y1 = -x0;
            for (Py_ssize_t b = b0; b < b1; ++b) {
                const auto& bk = sec_blocks[b];
                if (bk.minx > bk.maxx) continue;
                if (bk.minx < x0) x0 = bk.minx;
                if (bk.miny < y0) y0 = bk.miny;
                if (bk.maxx > x1) x1 = bk.maxx;
                if (bk.maxy > y1) y1 = bk.maxy;
            }
            const OBB2D sobb = build_enclosing_obb_secs(
                join_sectors.data(), sector_valid.data(), sec_blocks[b0].seg_start, sec_blocks[b1 - 1].seg_end);
            sec_sblocks.push_back(SuperBlock{x0, y0, x1, y1, sobb, b0, b1});
        }
    }

    void build_full(const double* xy, Py_ssize_t pn, double half_w) noexcept {
        if (pn < 2 || half_w < 0.0) {
            build_range(xy, 0, 0, half_w);
            return;
        }
        build_range(xy, 0, pn - 1, half_w);
    }

    void build_window(
        const double* prog, const double* xy, Py_ssize_t pn,
        double p_min, double p_max, double half_w) noexcept {
        if (pn < 2 || half_w < 0.0) {
            build_range(xy, 0, 0, half_w);
            return;
        }
        Py_ssize_t lo = (std::lower_bound(prog, prog + pn, p_min) - prog) - 1;
        if (lo < 0) lo = 0;
        Py_ssize_t hi = (std::upper_bound(prog, prog + pn, p_max) - prog) + 1;
        if (hi > pn - 1) hi = pn - 1;
        if (hi <= lo) hi = std::min(pn - 1, lo + 1);
        build_range(xy, lo, hi, half_w);
    }
};

inline void ExactCorridor::build_slice_from_precomputed(
    const PrecomputedPathSegments& pre,
    const double* prog, const double* xy, Py_ssize_t pn,
    double start_p, double end_p, double hw) noexcept {
    clear();
    if (pn < 2 || hw < 0.0 || pre.win_lo != 0 || pre.win_hi != pn - 1) return;
    ox = pre.ox;
    oy = pre.oy;
    auto push_seg = [&](double ax, double ay, double bx, double by) noexcept -> bool {
        const double dx = bx - ax, dy = by - ay;
        const double len2 = dx * dx + dy * dy;
        if (len2 <= 0.0) return false;
        const double len = std::sqrt(len2);
        const double inv_l = 1.0 / len;
        const double ux = dx * inv_l, uy = dy * inv_l;
        const OBB2D o = make_obb(ax + 0.5 * dx, ay + 0.5 * dy, 0.5 * len, hw, ux, uy);
        if (!seg_obbs.empty()) {
            Sector2D sec;
            if (make_join_sector(ax, ay, hw, seg_obbs.back().ux, seg_obbs.back().uy, ux, uy, sec)) {
                join_sectors.push_back(sec);
                expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
            }
        }
        seg_obbs.push_back(o);
        expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
        return true;
    };

    const Py_ssize_t trim_front = std::upper_bound(prog, prog + pn, start_p) - prog;
    if (trim_front >= pn) {
        if (pre.seg_valid[pn - 2]) {
            const auto& o = pre.seg_obbs[pn - 2];
            seg_obbs.push_back(o);
            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
        }
        build_blocks();
        return;
    }
    const Py_ssize_t trim_end = (std::lower_bound(prog, prog + pn, end_p) - prog) - 1;
    if (trim_end < 0) {
        if (pre.seg_valid[0]) {
            const auto& o = pre.seg_obbs[0];
            seg_obbs.push_back(o);
            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
        }
        build_blocks();
        return;
    }
    double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
    exact_interp_xy_rel(prog, xy, pn, start_p, ox, oy, sx, sy);
    exact_interp_xy_rel(prog, xy, pn, end_p, ox, oy, ex, ey);
    const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
    if (mid_count == 0) {
        push_seg(sx, sy, ex, ey);
        build_blocks();
        return;
    }
    const size_t est = static_cast<size_t>(mid_count + 2);
    seg_obbs.reserve(est);
    join_sectors.reserve(est);
    const double fx = xy[2 * trim_front] - ox, fy = xy[2 * trim_front + 1] - oy;
    const double lx = xy[2 * trim_end] - ox, ly = xy[2 * trim_end + 1] - oy;
    push_seg(sx, sy, fx, fy);
    for (Py_ssize_t k = trim_front; k < trim_end; ++k) {
        if (!pre.seg_valid[k]) continue;
        const auto& o = pre.seg_obbs[k];
        if (!seg_obbs.empty()) {
            if (k > trim_front && pre.seg_valid[k - 1]) {
                if (pre.sector_valid[k]) {
                    const auto& sc = pre.join_sectors[k];
                    join_sectors.push_back(sc);
                    expand_aabb(sc.minx, sc.miny, sc.maxx, sc.maxy);
                }
            } else {
                Sector2D sec;
                if (make_join_sector(xy[2 * k] - ox, xy[2 * k + 1] - oy, hw,
                                     seg_obbs.back().ux, seg_obbs.back().uy, o.ux, o.uy, sec)) {
                    join_sectors.push_back(sec);
                    expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
                }
            }
        }
        seg_obbs.push_back(o);
        expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
    }
    push_seg(lx, ly, ex, ey);
    build_blocks();
}

// Zero-copy view of a corridor slice over PrecomputedPathSegments (local coords relative to ox, oy)
struct CorridorSliceView {
    const PrecomputedPathSegments* base{nullptr};
    double ox{0.0};
    double oy{0.0};
    OBB2D extra_segs[2];
    int n_extra{0};
    Sector2D extra_sectors[3];
    int n_extra_sec{0};
    Py_ssize_t seg_lo{0};   // local index into base->seg_obbs
    Py_ssize_t seg_hi{0};   // exclusive
    Py_ssize_t sec_lo{0};   // local index into base->join_sectors
    Py_ssize_t sec_hi{0};   // exclusive
    double loc_minx{std::numeric_limits<double>::infinity()};
    double loc_miny{std::numeric_limits<double>::infinity()};
    double loc_maxx{-std::numeric_limits<double>::infinity()};
    double loc_maxy{-std::numeric_limits<double>::infinity()};
    double minx{std::numeric_limits<double>::infinity()};   // global broadphase AABB
    double miny{std::numeric_limits<double>::infinity()};
    double maxx{-std::numeric_limits<double>::infinity()};
    double maxy{-std::numeric_limits<double>::infinity()};

    inline void expand_aabb(double x0, double y0, double x1, double y1) noexcept {
        if (x0 < loc_minx) loc_minx = x0;
        if (y0 < loc_miny) loc_miny = y0;
        if (x1 > loc_maxx) loc_maxx = x1;
        if (y1 > loc_maxy) loc_maxy = y1;
    }

    inline void finalize_global_aabb() noexcept {
        if (loc_minx <= loc_maxx) {
            const double px = utm_aabb_pad(ox, ox + loc_maxx);
            const double py = utm_aabb_pad(oy, oy + loc_maxy);
            minx = loc_minx + ox - px;
            miny = loc_miny + oy - py;
            maxx = loc_maxx + ox + px;
            maxy = loc_maxy + oy + py;
        }
    }

    inline void push_sector(double vx, double vy, double hw, double u0x, double u0y, double u1x, double u1y) noexcept {
        Sector2D sec;
        if (make_join_sector(vx, vy, hw, u0x, u0y, u1x, u1y, sec)) {
            extra_sectors[n_extra_sec++] = sec;
            expand_aabb(sec.minx, sec.miny, sec.maxx, sec.maxy);
        }
    }

    inline void expand_interior_sectors(const PrecomputedPathSegments& pre) noexcept {
        if (seg_lo + 1 < seg_hi) {
            sec_lo = seg_lo + 1;
            sec_hi = seg_hi;
            const Py_ssize_t b0 = sec_lo / kBlockSegs;
            const Py_ssize_t b1 = (sec_hi - 1) / kBlockSegs;
            const bool is_full_tail = (sec_hi == pre.win_hi - pre.win_lo) && !pre.sec_suffix_aabb.empty();
            if (is_full_tail) {
                const auto& blk = pre.sec_blocks[b0];
                if (blk.seg_start == sec_lo) {
                    const auto& sf = pre.sec_suffix_aabb[b0];
                    if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                } else {
                    const Py_ssize_t k1 = std::min(sec_hi, blk.seg_end);
                    for (Py_ssize_t k = sec_lo; k < k1; ++k) {
                        if (!pre.sector_valid[k]) continue;
                        const auto& sc = pre.join_sectors[k];
                        expand_aabb(sc.minx, sc.miny, sc.maxx, sc.maxy);
                    }
                    if (b0 + 1 <= b1) {
                        const auto& sf = pre.sec_suffix_aabb[b0 + 1];
                        if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                    }
                }
                return;
            }
            for (Py_ssize_t b = b0; b <= b1; ++b) {
                const auto& blk = pre.sec_blocks[b];
                if (blk.minx > blk.maxx) continue;
                if (blk.seg_start >= sec_lo && blk.seg_end <= sec_hi) {
                    expand_aabb(blk.minx, blk.miny, blk.maxx, blk.maxy);
                } else {
                    const Py_ssize_t k0 = std::max(sec_lo, blk.seg_start);
                    const Py_ssize_t k1 = std::min(sec_hi, blk.seg_end);
                    for (Py_ssize_t k = k0; k < k1; ++k) {
                        if (!pre.sector_valid[k]) continue;
                        const auto& sc = pre.join_sectors[k];
                        expand_aabb(sc.minx, sc.miny, sc.maxx, sc.maxy);
                    }
                }
            }
        }
    }

    // Returns false if [start_p, end_p] exceeds precomputed window (caller should rebuild window).
    bool build_from_precomputed(
        const PrecomputedPathSegments& pre,
        const double* prog, const double* xy, Py_ssize_t pn,
        double start_p, double end_p, double hw,
        bool square_caps = true) noexcept {
        base = &pre;
        ox = pre.ox;
        oy = pre.oy;
        n_extra = 0;
        n_extra_sec = 0;
        seg_lo = seg_hi = 0;
        sec_lo = sec_hi = 0;
        loc_minx = loc_miny = minx = miny = std::numeric_limits<double>::infinity();
        loc_maxx = loc_maxy = maxx = maxy = -std::numeric_limits<double>::infinity();
        if (pn < 2 || hw < 0.0) return true;

        auto push_partial = [&](double ax, double ay, double bx, double by, bool ext_lo, bool ext_hi) noexcept -> int {
            const double dx = bx - ax, dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 0.0) return -1;
            const double len = std::sqrt(len2);
            const double inv_l = 1.0 / len;
            const double ux = dx * inv_l, uy = dy * inv_l;
            const double lo = ext_lo ? hw : 0.0;
            const double hi = ext_hi ? hw : 0.0;
            const OBB2D o = make_obb(
                ax + 0.5 * (dx + (hi - lo) * ux),
                ay + 0.5 * (dy + (hi - lo) * uy),
                0.5 * (len + lo + hi), hw, ux, uy);
            const int idx = n_extra++;
            extra_segs[idx] = o;
            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
            return idx;
        };

        const Py_ssize_t trim_front = std::upper_bound(prog, prog + pn, start_p) - prog;
        if (trim_front >= pn) {
            const double ax = xy[2 * (pn - 2)] - ox, ay = xy[2 * (pn - 2) + 1] - oy;
            const double bx = xy[2 * (pn - 1)] - ox, by = xy[2 * (pn - 1) + 1] - oy;
            if (push_partial(ax, ay, bx, by, square_caps, square_caps) < 0 && square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(ax, ay, hw, hw, 1.0, 0.0);
                extra_segs[n_extra++] = sq;
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
            }
            finalize_global_aabb();
            return true;
        }
        const Py_ssize_t trim_end = (std::lower_bound(prog, prog + pn, end_p) - prog) - 1;
        if (trim_end < 0) {
            const double ax = xy[0] - ox, ay = xy[1] - oy;
            const double bx = xy[2] - ox, by = xy[3] - oy;
            if (push_partial(ax, ay, bx, by, square_caps, square_caps) < 0 && square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(ax, ay, hw, hw, 1.0, 0.0);
                extra_segs[n_extra++] = sq;
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
            }
            finalize_global_aabb();
            return true;
        }

        double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
        exact_interp_xy_rel(prog, xy, pn, start_p, ox, oy, sx, sy);
        exact_interp_xy_rel(prog, xy, pn, end_p, ox, oy, ex, ey);
        const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
        if (mid_count == 0) {
            if (push_partial(sx, sy, ex, ey, square_caps, square_caps) < 0 && square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(sx, sy, hw, hw, 1.0, 0.0);
                extra_segs[n_extra++] = sq;
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
            }
            finalize_global_aabb();
            return true;
        }

        if (trim_front < pre.win_lo || trim_end > pre.win_hi) {
            return false;
        }

        const double fx = xy[2 * trim_front] - ox, fy = xy[2 * trim_front + 1] - oy;
        const double lx = xy[2 * trim_end] - ox, ly = xy[2 * trim_end + 1] - oy;
        const bool first_ok = ((fx - sx) * (fx - sx) + (fy - sy) * (fy - sy)) > 0.0;
        const bool last_ok = ((ex - lx) * (ex - lx) + (ey - ly) * (ey - ly)) > 0.0;

        Py_ssize_t mid_lo_global = trim_front;
        Py_ssize_t mid_hi_global = trim_end;  // segments [mid_lo_global .. mid_hi_global)
        while (mid_lo_global < mid_hi_global && !pre.seg_valid[mid_lo_global - pre.win_lo]) {
            ++mid_lo_global;
        }
        while (mid_hi_global > mid_lo_global && !pre.seg_valid[(mid_hi_global - 1) - pre.win_lo]) {
            --mid_hi_global;
        }
        const bool has_mid = (mid_lo_global < mid_hi_global);

        // Closed-loop detection matching ExactCorridor::build_rel: >= 3 valid segments with coinciding endpoints.
        double start_x = sx, start_y = sy;
        if (!first_ok) {
            if (has_mid) {
                start_x = xy[2 * mid_lo_global] - ox;
                start_y = xy[2 * mid_lo_global + 1] - oy;
            } else {
                start_x = lx;
                start_y = ly;
            }
        }
        double end_x = ex, end_y = ey;
        if (!last_ok) {
            if (has_mid) {
                end_x = xy[2 * mid_hi_global] - ox;
                end_y = xy[2 * mid_hi_global + 1] - oy;
            } else {
                end_x = fx;
                end_y = fy;
            }
        }
        bool is_closed = false;
        if (start_x == end_x && start_y == end_y) [[unlikely]] {
            Py_ssize_t n_valid = (first_ok ? 1 : 0) + (last_ok ? 1 : 0);
            for (Py_ssize_t k = mid_lo_global; k < mid_hi_global && n_valid < 3; ++k) {
                if (pre.seg_valid[k - pre.win_lo]) ++n_valid;
            }
            is_closed = (n_valid >= 3);
        }

        const bool ext_cap = square_caps && !is_closed;
        int front_idx = -1;
        double front_end_x = 0.0, front_end_y = 0.0;
        if (first_ok) {
            front_idx = push_partial(sx, sy, fx, fy, ext_cap, ext_cap && !has_mid && !last_ok);
            front_end_x = fx;
            front_end_y = fy;
        } else if (has_mid) {
            const Py_ssize_t i0 = mid_lo_global++;
            const bool only_seg = (mid_lo_global == mid_hi_global) && !last_ok;
            const double p0x = xy[2 * i0] - ox, p0y = xy[2 * i0 + 1] - oy;
            const double p1x = xy[2 * (i0 + 1)] - ox, p1y = xy[2 * (i0 + 1) + 1] - oy;
            front_idx = push_partial(p0x, p0y, p1x, p1y, ext_cap, ext_cap && only_seg);
            front_end_x = p1x;
            front_end_y = p1y;
        }

        int back_idx = -1;
        double back_start_x = 0.0, back_start_y = 0.0;
        if (last_ok) {
            back_idx = push_partial(lx, ly, ex, ey, ext_cap && (n_extra == 0 && mid_lo_global >= mid_hi_global), ext_cap);
            back_start_x = lx;
            back_start_y = ly;
        } else if (mid_lo_global < mid_hi_global) {
            const Py_ssize_t il = --mid_hi_global;
            const double p0x = xy[2 * il] - ox, p0y = xy[2 * il + 1] - oy;
            const double p1x = xy[2 * (il + 1)] - ox, p1y = xy[2 * (il + 1) + 1] - oy;
            back_idx = push_partial(p0x, p0y, p1x, p1y, ext_cap && (n_extra == 0 && mid_lo_global >= mid_hi_global), ext_cap);
            back_start_x = p0x;
            back_start_y = p0y;
        }

        while (mid_lo_global < mid_hi_global && !pre.seg_valid[mid_lo_global - pre.win_lo]) {
            ++mid_lo_global;
        }
        while (mid_hi_global > mid_lo_global && !pre.seg_valid[(mid_hi_global - 1) - pre.win_lo]) {
            --mid_hi_global;
        }

        seg_lo = mid_lo_global - pre.win_lo;
        seg_hi = mid_hi_global - pre.win_lo;
        const bool has_any_seg = (n_extra > 0) || (seg_lo < seg_hi);

        if (!has_any_seg) {
            if (square_caps && hw > 0.0) {
                const OBB2D sq = make_obb(sx, sy, hw, hw, 1.0, 0.0);
                extra_segs[n_extra++] = sq;
                expand_aabb(sq.minx, sq.miny, sq.maxx, sq.maxy);
            }
            finalize_global_aabb();
            return true;
        }

        // Expand AABB from precomputed interior segment blocks (O(blocks), typically 3-6 iterations!)
        if (seg_lo < seg_hi) {
            const Py_ssize_t b0 = seg_lo / kBlockSegs;
            const Py_ssize_t b1 = (seg_hi - 1) / kBlockSegs;
            const bool is_full_tail = (seg_hi == pre.win_hi - pre.win_lo) && !pre.seg_suffix_aabb.empty();
            if (is_full_tail) {
                const auto& blk = pre.seg_blocks[b0];
                if (blk.seg_start == seg_lo) {
                    const auto& sf = pre.seg_suffix_aabb[b0];
                    if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                } else {
                    const Py_ssize_t k1 = std::min(seg_hi, blk.seg_end);
                    for (Py_ssize_t k = seg_lo; k < k1; ++k) {
                        if (!pre.seg_valid[k]) continue;
                        const auto& o = pre.seg_obbs[k];
                        expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
                    }
                    if (b0 + 1 <= b1) {
                        const auto& sf = pre.seg_suffix_aabb[b0 + 1];
                        if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                    }
                }
            } else {
                for (Py_ssize_t b = b0; b <= b1; ++b) {
                    const auto& blk = pre.seg_blocks[b];
                    if (blk.seg_start >= seg_lo && blk.seg_end <= seg_hi) {
                        expand_aabb(blk.minx, blk.miny, blk.maxx, blk.maxy);
                    } else {
                        const Py_ssize_t k0 = std::max(seg_lo, blk.seg_start);
                        const Py_ssize_t k1 = std::min(seg_hi, blk.seg_end);
                        for (Py_ssize_t k = k0; k < k1; ++k) {
                            if (!pre.seg_valid[k]) continue;
                            const auto& o = pre.seg_obbs[k];
                            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
                        }
                    }
                }
            }
        }

        if (hw > 0.0) {
            // Exact boundary join sectors between extra_segs and interior segments
            if (front_idx >= 0) {
                if (seg_lo < seg_hi) {
                    push_sector(front_end_x, front_end_y, hw,
                                extra_segs[front_idx].ux, extra_segs[front_idx].uy,
                                pre.seg_obbs[seg_lo].ux, pre.seg_obbs[seg_lo].uy);
                } else if (back_idx >= 0) {
                    push_sector(front_end_x, front_end_y, hw,
                                extra_segs[front_idx].ux, extra_segs[front_idx].uy,
                                extra_segs[back_idx].ux, extra_segs[back_idx].uy);
                }
            }
            if (back_idx >= 0 && seg_lo < seg_hi) {
                push_sector(back_start_x, back_start_y, hw,
                            pre.seg_obbs[seg_hi - 1].ux, pre.seg_obbs[seg_hi - 1].uy,
                            extra_segs[back_idx].ux, extra_segs[back_idx].uy);
            }
            if (is_closed && front_idx >= 0 && back_idx >= 0) {
                push_sector(start_x, start_y, hw,
                            extra_segs[back_idx].ux, extra_segs[back_idx].uy,
                            extra_segs[front_idx].ux, extra_segs[front_idx].uy);
            }
            expand_interior_sectors(pre);
        }
        finalize_global_aabb();
        return true;
    }

    // Zero-copy flat-cap tail view [progress .. end] for IDM agent path-to-go over full PrecomputedPathSegments.
    bool build_tail_flat(
        const PrecomputedPathSegments& pre,
        const double* prog, const double* xy, Py_ssize_t pn,
        double progress, double hw) noexcept {
        base = &pre;
        ox = pre.ox;
        oy = pre.oy;
        n_extra = 0;
        n_extra_sec = 0;
        seg_lo = seg_hi = 0;
        sec_lo = sec_hi = 0;
        loc_minx = loc_miny = minx = miny = std::numeric_limits<double>::infinity();
        loc_maxx = loc_maxy = maxx = maxy = -std::numeric_limits<double>::infinity();
        if (pn < 2 || hw < 0.0 || pre.win_lo != 0 || pre.win_hi != pn - 1) return false;

        const Py_ssize_t trim_front = std::upper_bound(prog, prog + pn, progress) - prog;
        if (trim_front >= pn) {
            if (pre.seg_valid[pn - 2]) {
                seg_lo = pn - 2;
                seg_hi = pn - 1;
                const auto& o = pre.seg_obbs[pn - 2];
                expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
            }
            finalize_global_aabb();
            return true;
        }

        double sx = 0.0, sy = 0.0;
        exact_interp_xy_rel(prog, xy, pn, progress, ox, oy, sx, sy);
        const double fx = xy[2 * trim_front] - ox, fy = xy[2 * trim_front + 1] - oy;
        const double dx = fx - sx, dy = fy - sy;
        const double len2 = dx * dx + dy * dy;
        bool first_ok = false;
        if (len2 > 0.0) {
            const double len = std::sqrt(len2);
            const double inv_l = 1.0 / len;
            const OBB2D o = make_obb(sx + 0.5 * dx, sy + 0.5 * dy, 0.5 * len, hw, dx * inv_l, dy * inv_l);
            extra_segs[n_extra++] = o;
            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
            first_ok = true;
        }

        // Interior segments [trim_front .. pn - 1)
        Py_ssize_t slo = trim_front;
        Py_ssize_t shi = pn - 1;
        while (slo < shi && !pre.seg_valid[slo]) ++slo;
        while (shi > slo && !pre.seg_valid[shi - 1]) --shi;
        seg_lo = slo;
        seg_hi = shi;
        if (seg_lo < seg_hi) {
            const Py_ssize_t b0 = seg_lo / kBlockSegs;
            const Py_ssize_t b1 = (seg_hi - 1) / kBlockSegs;
            const bool is_full_tail = (seg_hi == pre.win_hi - pre.win_lo) && !pre.seg_suffix_aabb.empty();
            if (is_full_tail) {
                const auto& blk = pre.seg_blocks[b0];
                if (blk.seg_start == seg_lo) {
                    const auto& sf = pre.seg_suffix_aabb[b0];
                    if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                } else {
                    const Py_ssize_t k1 = std::min(seg_hi, blk.seg_end);
                    for (Py_ssize_t k = seg_lo; k < k1; ++k) {
                        if (!pre.seg_valid[k]) continue;
                        const auto& o = pre.seg_obbs[k];
                        expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
                    }
                    if (b0 + 1 <= b1) {
                        const auto& sf = pre.seg_suffix_aabb[b0 + 1];
                        if (sf.minx <= sf.maxx) expand_aabb(sf.minx, sf.miny, sf.maxx, sf.maxy);
                    }
                }
            } else {
                for (Py_ssize_t b = b0; b <= b1; ++b) {
                    const auto& blk = pre.seg_blocks[b];
                    if (blk.seg_start >= seg_lo && blk.seg_end <= seg_hi) {
                        expand_aabb(blk.minx, blk.miny, blk.maxx, blk.maxy);
                    } else {
                        const Py_ssize_t k0 = std::max(seg_lo, blk.seg_start);
                        const Py_ssize_t k1 = std::min(seg_hi, blk.seg_end);
                        for (Py_ssize_t k = k0; k < k1; ++k) {
                            if (!pre.seg_valid[k]) continue;
                            const auto& o = pre.seg_obbs[k];
                            expand_aabb(o.minx, o.miny, o.maxx, o.maxy);
                        }
                    }
                }
            }
        }

        if (hw > 0.0) {
            if (first_ok && seg_lo < seg_hi) {
                push_sector(fx, fy, hw,
                            extra_segs[0].ux, extra_segs[0].uy,
                            pre.seg_obbs[seg_lo].ux, pre.seg_obbs[seg_lo].uy);
            }
            if (seg_lo < seg_hi) {
                const double st_x = first_ok ? sx : (xy[2 * seg_lo] - ox);
                const double st_y = first_ok ? sy : (xy[2 * seg_lo + 1] - oy);
                const double en_x = xy[2 * seg_hi] - ox;
                const double en_y = xy[2 * seg_hi + 1] - oy;
                if (st_x == en_x && st_y == en_y) [[unlikely]] {
                    Py_ssize_t n_valid = first_ok ? 1 : 0;
                    for (Py_ssize_t k = seg_lo; k < seg_hi && n_valid < 3; ++k) {
                        if (pre.seg_valid[k]) ++n_valid;
                    }
                    if (n_valid >= 3) {
                        const double f_ux = first_ok ? extra_segs[0].ux : pre.seg_obbs[seg_lo].ux;
                        const double f_uy = first_ok ? extra_segs[0].uy : pre.seg_obbs[seg_lo].uy;
                        push_sector(st_x, st_y, hw,
                                    pre.seg_obbs[seg_hi - 1].ux, pre.seg_obbs[seg_hi - 1].uy,
                                    f_ux, f_uy);
                    }
                }
            }
            expand_interior_sectors(pre);
        }
        finalize_global_aabb();
        return true;
    }
};

constexpr const char* kPreSegsCapsuleName = "nuplan_fast.PrecomputedPathSegments";

inline void destroy_pre_segs_capsule(PyObject* cap) {
    auto* ptr = static_cast<PrecomputedPathSegments*>(PyCapsule_GetPointer(cap, kPreSegsCapsuleName));
    delete ptr;
}

inline Sector2D shift_sector(const Sector2D& s, double sx, double sy) noexcept {
    Sector2D r = s;
    r.cx += sx;
    r.cy += sy;
    const double px = 4.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(r.cx), r.r});
    const double py = 4.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(r.cy), r.r});
    r.minx = s.minx + sx - px;
    r.miny = s.miny + sy - py;
    r.maxx = s.maxx + sx + px;
    r.maxy = s.maxy + sy + py;
    return r;
}

// Local-origin distance from relative point (dx, dy) = (px - b.cx, py - b.cy) to OBB b
[[nodiscard]] inline double obb_exact_dist_rel_point(const OBB2D& b, double dx, double dy) noexcept {
    const double lx = dx * b.ux + dy * b.uy;
    const double ly = -dx * b.uy + dy * b.ux;
    const double cx = std::max(0.0, std::fabs(lx) - b.hx);
    const double cy = std::max(0.0, std::fabs(ly) - b.hy);
    return std::hypot(cx, cy);
}

// Exact point-to-convex-sector distance (0 iff point lies inside or on boundary of sector)
[[nodiscard]] inline double sector_exact_dist_rel_point(const Sector2D& s, double vx, double vy) noexcept {
    if (sector_in_cone(s, vx, vy)) {
        const double d = std::hypot(vx, vy);
        return (d > s.r) ? (d - s.r) : 0.0;
    }
    const double ta = std::clamp(vx * s.ax + vy * s.ay, 0.0, s.r);
    const double dax = vx - ta * s.ax;
    const double day = vy - ta * s.ay;
    const double da2 = dax * dax + day * day;
    const double tb = std::clamp(vx * s.bx + vy * s.by, 0.0, s.r);
    const double dbx = vx - tb * s.bx;
    const double dby = vy - tb * s.by;
    const double db2 = dbx * dbx + dby * dby;
    return std::sqrt(std::min(da2, db2));
}

[[nodiscard]] inline double sector_exact_dist_point(const Sector2D& s, double px, double py) noexcept {
    return sector_exact_dist_rel_point(s, px - s.cx, py - s.cy);
}

// Clip parametric segment P(t) = A + t*D (t in [0, 1]) against angular cone H_a cap H_b.
// Returns true if non-empty interval [t0, t1] remains inside the cone.
[[nodiscard]] inline bool clip_seg_to_sector_cone(
    const Sector2D& s,
    double arx, double ary,
    double dx, double dy,
    double& t0, double& t1) noexcept {
    t0 = 0.0;
    t1 = 1.0;
    auto clip_hp = [&](double nx, double ny) noexcept -> bool {
        const double f0 = nx * arx + ny * ary;
        const double fd = nx * dx + ny * dy;
        if (fd == 0.0) {
            return f0 >= 0.0;
        }
        const double t = -f0 / fd;
        if (fd > 0.0) {
            if (t > t0) t0 = t;
        } else {
            if (t < t1) t1 = t;
        }
        return t0 <= t1;
    };
    // H_a: (-ay, ax) . (P - C) >= 0;  H_b: (by, -bx) . (P - C) >= 0
    return clip_hp(-s.ay, s.ax) && clip_hp(s.by, -s.bx);
}

// Relative-coordinate sector vs segment intersection: endpoints (arx, ary), (brx, bry) relative to (s.cx, s.cy).
// Upgrades to 106-bit DD near grazing boundaries so near-tangent sectors / 20 km segments never flip sign.
[[nodiscard]] inline bool sector_exact_intersects_rel_segment_dd(
    const Sector2D& s,
    const DD& arx, const DD& ary,
    const DD& brx, const DD& bry) noexcept {
    const DD dx = brx - arx;
    const DD dy = bry - ary;
    DD t0(0.0), t1(1.0);
    auto clip_dd = [&](const DD& nx, const DD& ny) noexcept -> bool {
        const DD f0 = nx * arx + ny * ary;
        const DD fd = nx * dx + ny * dy;
        if (fd.hi == 0.0 && fd.lo == 0.0) {
            return !(f0.hi < 0.0 || (f0.hi == 0.0 && f0.lo < 0.0));
        }
        const DD t = -f0 / fd;
        if (fd.hi > 0.0 || (fd.hi == 0.0 && fd.lo > 0.0)) {
            if (dd_gt(t, t0)) t0 = t;
        } else {
            if (dd_lt(t, t1)) t1 = t;
        }
        return dd_le(t0, t1);
    };
    if (!clip_dd(DD(-s.ay), DD(s.ax)) || !clip_dd(DD(s.by), DD(-s.bx))) {
        return false;
    }
    const DD d2 = dx * dx + dy * dy;
    DD ts = t0;
    if (d2.hi > 0.0 || (d2.hi == 0.0 && d2.lo > 0.0)) {
        ts = -(arx * dx + ary * dy) / d2;
        if (dd_lt(ts, t0)) ts = t0;
        else if (dd_gt(ts, t1)) ts = t1;
    }
    const DD qx = arx + ts * dx;
    const DD qy = ary + ts * dy;
    return dd_le(dd_hypot(qx, qy), DD(s.r));
}

[[nodiscard]] inline bool sector_exact_intersects_rel_segment(
    const Sector2D& s,
    double arx, double ary,
    double brx, double bry) noexcept {
    const double dx = brx - arx;
    const double dy = bry - ary;
    const double scale = std::max({1.0, s.r, std::fabs(arx), std::fabs(ary), std::fabs(brx), std::fabs(bry)});
    const double tol = 1e-9 * scale;
    double t0 = 0.0, t1 = 1.0;
    const bool in_cone = clip_seg_to_sector_cone(s, arx, ary, dx, dy, t0, t1);
    if (in_cone) {
        const double d2 = dx * dx + dy * dy;
        const double ts = (d2 > 0.0) ? std::clamp(-(arx * dx + ary * dy) / d2, t0, t1) : t0;
        const double qx = arx + ts * dx;
        const double qy = ary + ts * dy;
        const double dc = std::hypot(qx, qy);
        if (dc < s.r - tol) return true;
        if (dc <= s.r + tol) {
            return sector_exact_intersects_rel_segment_dd(s, DD(arx), DD(ary), DD(brx), DD(bry));
        }
        return false;
    }
    // Check if near cone grazing boundary (t0 ~ t1 within tolerance)
    if (t0 <= t1 + 1e-9) {
        return sector_exact_intersects_rel_segment_dd(s, DD(arx), DD(ary), DD(brx), DD(bry));
    }
    return false;
}

[[nodiscard]] inline bool sector_exact_intersects_segment(
    const Sector2D& s,
    double p0x, double p0y,
    double p1x, double p1y) noexcept {
    return sector_exact_intersects_rel_segment(s, p0x - s.cx, p0y - s.cy, p1x - s.cx, p1y - s.cy);
}

// Relative-coordinate sector vs segment distance: endpoints relative to (s.cx, s.cy), zero UTM loss!
[[nodiscard]] inline double sector_exact_dist_rel_segment(
    const Sector2D& s,
    double arx, double ary,
    double brx, double bry) noexcept {
    const double dx = brx - arx;
    const double dy = bry - ary;
    const double scale = std::max({1.0, s.r, std::fabs(arx), std::fabs(ary), std::fabs(brx), std::fabs(bry)});
    const double tol = 1e-9 * scale;
    double best = std::numeric_limits<double>::infinity();
    double t0 = 0.0, t1 = 1.0;
    const bool in_cone = clip_seg_to_sector_cone(s, arx, ary, dx, dy, t0, t1);
    if (in_cone || t0 <= t1 + 1e-9) {
        const double d2 = dx * dx + dy * dy;
        const double ts = (d2 > 0.0) ? std::clamp(-(arx * dx + ary * dy) / d2, std::min(t0, t1), std::max(t0, t1)) : t0;
        const double qx = arx + ts * dx;
        const double qy = ary + ts * dy;
        const double dc = std::hypot(qx, qy);
        if (in_cone && dc > s.r + tol && scale < 50.0) {
            best = dc - s.r;
        } else {
            // DD evaluation for grazing / large-scale segments
            const DD arx_d(arx), ary_d(ary), dx_d = dd_two_sum(brx, -arx), dy_d = dd_two_sum(bry, -ary);
            DD t0d(0.0), t1d(1.0);
            auto clip_dd = [&](const DD& nx, const DD& ny) noexcept -> bool {
                const DD f0 = nx * arx_d + ny * ary_d;
                const DD fd = nx * dx_d + ny * dy_d;
                if (fd.hi == 0.0 && fd.lo == 0.0) return !(f0.hi < 0.0 || (f0.hi == 0.0 && f0.lo < 0.0));
                const DD t = -f0 / fd;
                if (fd.hi > 0.0 || (fd.hi == 0.0 && fd.lo > 0.0)) { if (dd_gt(t, t0d)) t0d = t; }
                else { if (dd_lt(t, t1d)) t1d = t; }
                return dd_le(t0d, t1d);
            };
            if (clip_dd(DD(-s.ay), DD(s.ax)) && clip_dd(DD(s.by), DD(-s.bx))) {
                const DD d2d = dx_d * dx_d + dy_d * dy_d;
                DD tsd = t0d;
                if (d2d.hi > 0.0 || (d2d.hi == 0.0 && d2d.lo > 0.0)) {
                    tsd = -(arx_d * dx_d + ary_d * dy_d) / d2d;
                    if (dd_lt(tsd, t0d)) tsd = t0d;
                    else if (dd_gt(tsd, t1d)) tsd = t1d;
                }
                const DD dcd = dd_hypot(arx_d + tsd * dx_d, ary_d + tsd * dy_d);
                if (dd_le(dcd, DD(s.r))) return 0.0;
                best = (dcd - DD(s.r)).hi;
            }
        }
    }
    const double d2a = segment_to_segment_dist_sq(arx, ary, brx, bry, 0.0, 0.0, s.r * s.ax, s.r * s.ay);
    if (d2a == 0.0) return 0.0;
    const double d2b = segment_to_segment_dist_sq(arx, ary, brx, bry, 0.0, 0.0, s.r * s.bx, s.r * s.by);
    if (d2b == 0.0) return 0.0;
    const double dr = std::sqrt(std::min(d2a, d2b));
    return std::min(best, dr);
}

[[nodiscard]] inline double sector_exact_dist_segment(
    const Sector2D& s,
    double p0x, double p0y,
    double p1x, double p1y) noexcept {
    return sector_exact_dist_rel_segment(s, p0x - s.cx, p0y - s.cy, p1x - s.cx, p1y - s.cy);
}

[[nodiscard]] inline bool obb_exact_intersects_sector(const OBB2D& obb, const Sector2D& s) noexcept {
    if (s.maxx < obb.minx || s.minx > obb.maxx || s.maxy < obb.miny || s.miny > obb.maxy) {
        return false;
    }
    const double d_sc = obb_exact_dist_point(obb, s.cx, s.cy);
    if (d_sc > s.r) {
        return false;
    }
    if (d_sc == 0.0) {
        return true;
    }
    const double dx = obb.cx - s.cx;
    const double dy = obb.cy - s.cy;
    const double lx = obb.hx * obb.ux;
    const double ly = obb.hx * obb.uy;
    const double wx = obb.hy * (-obb.uy);
    const double wy = obb.hy * obb.ux;
    const double c[8] = {
        dx + (lx + wx), dy + (ly + wy),
        dx + (-lx + wx), dy + (-ly + wy),
        dx + (-lx - wx), dy + (-ly - wy),
        dx + (lx - wx), dy + (ly - wy),
    };
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        if (sector_exact_intersects_rel_segment(s, c[2 * i], c[2 * i + 1], c[2 * j], c[2 * j + 1])) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline double obb_exact_dist_sector(const OBB2D& obb, const Sector2D& s) noexcept {
    if (obb_exact_dist_point(obb, s.cx, s.cy) == 0.0) {
        return 0.0;
    }
    const double dx = obb.cx - s.cx;
    const double dy = obb.cy - s.cy;
    const double lx = obb.hx * obb.ux;
    const double ly = obb.hx * obb.uy;
    const double wx = obb.hy * (-obb.uy);
    const double wy = obb.hy * obb.ux;
    const double c[8] = {
        dx + (lx + wx), dy + (ly + wy),
        dx + (-lx + wx), dy + (-ly + wy),
        dx + (-lx - wx), dy + (-ly - wy),
        dx + (lx - wx), dy + (ly - wy),
    };
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) & 3;
        const double d = sector_exact_dist_rel_segment(s, c[2 * i], c[2 * i + 1], c[2 * j], c[2 * j + 1]);
        if (d < best) {
            best = d;
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

[[nodiscard]] inline bool sector_exact_intersects_sector(const Sector2D& a, const Sector2D& b) noexcept {
    if (a.maxx < b.minx || a.minx > b.maxx || a.maxy < b.miny || a.miny > b.maxy) {
        return false;
    }
    const double dx = b.cx - a.cx;
    const double dy = b.cy - a.cy;
    const double rr = a.r + b.r;
    const double d = std::hypot(dx, dy);
    const double tol = 1e-9 * std::max(1.0, rr);
    if (d > rr + tol) return false;
    if (d >= rr - tol) {
        const DD dx_dd = dd_two_sum(b.cx, -a.cx);
        const DD dy_dd = dd_two_sum(b.cy, -a.cy);
        const DD d_dd = dd_hypot(dx_dd, dy_dd);
        const DD rr_dd = dd_two_sum(a.r, b.r);
        if (dd_gt(d_dd, rr_dd)) return false;
    }
    if (sector_exact_dist_rel_point(b, -dx, -dy) == 0.0 || sector_exact_dist_rel_point(a, dx, dy) == 0.0) {
        return true;
    }
    if (sector_exact_intersects_rel_segment(b, -dx, -dy, -dx + a.r * a.ax, -dy + a.r * a.ay) ||
        sector_exact_intersects_rel_segment(b, -dx, -dy, -dx + a.r * a.bx, -dy + a.r * a.by) ||
        sector_exact_intersects_rel_segment(a, dx, dy, dx + b.r * b.ax, dy + b.r * b.ay) ||
        sector_exact_intersects_rel_segment(a, dx, dy, dx + b.r * b.bx, dy + b.r * b.by)) {
        return true;
    }
    if (d > 0.0 && d >= std::fabs(a.r - b.r) - tol && d <= rr + tol) {
        // Compute circle-circle arc intersections in 106-bit DD to avoid sqrt(r^2 - alen^2) grazing loss.
        const DD dx_dd = dd_two_sum(b.cx, -a.cx);
        const DD dy_dd = dd_two_sum(b.cy, -a.cy);
        const DD d2_dd = dx_dd * dx_dd + dy_dd * dy_dd;
        const DD d_dd = dd_sqrt(d2_dd);
        const DD ra_dd(a.r), rb_dd(b.r);
        const DD dr_dd = dd_abs(ra_dd - rb_dd);
        const DD rr_dd = ra_dd + rb_dd;
        if (dd_le(dr_dd, d_dd) && dd_le(d_dd, rr_dd)) {
            const DD ux = dx_dd / d_dd;
            const DD uy = dy_dd / d_dd;
            const DD alen = (ra_dd * ra_dd - rb_dd * rb_dd + d2_dd) / (DD(2.0) * d_dd);
            DD h2 = (ra_dd - alen) * (ra_dd + alen);
            if (h2.hi < 0.0 || (h2.hi == 0.0 && h2.lo < 0.0)) h2 = DD(0.0);
            const DD h_dd = dd_sqrt(h2);
            const DD mx = alen * ux;
            const DD my = alen * uy;
            auto in_cone_dd = [](const Sector2D& sc, const DD& vx, const DD& vy) noexcept -> bool {
                const DD c1 = DD(sc.ax) * vy - DD(sc.ay) * vx;
                const DD c2 = vx * DD(sc.by) - vy * DD(sc.bx);
                return !(c1.hi < 0.0 || (c1.hi == 0.0 && c1.lo < 0.0)) &&
                       !(c2.hi < 0.0 || (c2.hi == 0.0 && c2.lo < 0.0));
            };
            const DD p1x = mx - h_dd * uy, p1y = my + h_dd * ux;
            if (in_cone_dd(a, p1x, p1y) && in_cone_dd(b, p1x - dx_dd, p1y - dy_dd)) {
                return true;
            }
            const DD p2x = mx + h_dd * uy, p2y = my - h_dd * ux;
            if (in_cone_dd(a, p2x, p2y) && in_cone_dd(b, p2x - dx_dd, p2y - dy_dd)) {
                return true;
            }
        }
    }
    return false;
}

[[nodiscard]] inline double sector_exact_dist_sector(const Sector2D& a, const Sector2D& b) noexcept {
    if (sector_exact_intersects_sector(a, b)) return 0.0;
    const double dx = b.cx - a.cx;
    const double dy = b.cy - a.cy;
    double best = sector_exact_dist_rel_segment(b, -dx, -dy, -dx + a.r * a.ax, -dy + a.r * a.ay);
    best = std::min(best, sector_exact_dist_rel_segment(b, -dx, -dy, -dx + a.r * a.bx, -dy + a.r * a.by));
    best = std::min(best, sector_exact_dist_rel_segment(a, dx, dy, dx + b.r * b.ax, dy + b.r * b.ay));
    best = std::min(best, sector_exact_dist_rel_segment(a, dx, dy, dx + b.r * b.bx, dy + b.r * b.by));
    if (sector_in_cone(a, dx, dy) && sector_in_cone(b, -dx, -dy)) {
        const double d_arc = std::max(0.0, std::hypot(dx, dy) - (a.r + b.r));
        if (d_arc < best) best = d_arc;
    }
    return best;
}

// Local-frame slice view tests (obb / sc already shifted into v's local frame (ox, oy))
inline int slice_view_intersects_obb_local_kind(const CorridorSliceView& v, const OBB2D& obb) noexcept {
    if (obb.maxx < v.loc_minx || obb.minx > v.loc_maxx || obb.maxy < v.loc_miny || obb.miny > v.loc_maxy) {
        return 0;
    }
    for (int i = 0; i < v.n_extra; ++i) {
        if (obb_exact_intersects_obb(v.extra_segs[i], obb)) return 1;
    }
    const PrecomputedPathSegments& pre = *v.base;
    if (v.seg_lo < v.seg_hi) {
        const Py_ssize_t b0 = v.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.seg_hi - 1) / kBlockSegs;
        const Py_ssize_t sb0 = b0 / kSuperBlocks;
        const Py_ssize_t sb1 = b1 / kSuperBlocks;
        for (Py_ssize_t sb = sb0; sb <= sb1; ++sb) {
            const auto& sblk = pre.seg_sblocks[sb];
            if (obb.maxx < sblk.minx || obb.minx > sblk.maxx || obb.maxy < sblk.miny || obb.miny > sblk.maxy) continue;
            if (sblk.obb.hx >= 0.0 && !obb_exact_intersects_obb(sblk.obb, obb)) continue;
            const Py_ssize_t cb0 = std::max(b0, sblk.blk_start);
            const Py_ssize_t cb1 = std::min(b1, sblk.blk_end - 1);
            for (Py_ssize_t b = cb0; b <= cb1; ++b) {
                const auto& blk = pre.seg_blocks[b];
                if (obb.maxx < blk.minx || obb.minx > blk.maxx || obb.maxy < blk.miny || obb.miny > blk.maxy) continue;
                if (pre.seg_block_obbs[b].hx >= 0.0 && !obb_exact_intersects_obb(pre.seg_block_obbs[b], obb)) continue;
                const Py_ssize_t k0 = std::max(v.seg_lo, blk.seg_start);
                const Py_ssize_t k1 = std::min(v.seg_hi, blk.seg_end);
                for (Py_ssize_t k = k0; k < k1; ++k) {
                    if (pre.seg_valid[k] && obb_exact_intersects_obb(pre.seg_obbs[k], obb)) return 1;
                }
            }
        }
    }
    for (int i = 0; i < v.n_extra_sec; ++i) {
        if (obb_exact_intersects_sector(obb, v.extra_sectors[i])) return 2;
    }
    if (v.sec_lo < v.sec_hi) {
        const Py_ssize_t b0 = v.sec_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.sec_hi - 1) / kBlockSegs;
        const Py_ssize_t sb0 = b0 / kSuperBlocks;
        const Py_ssize_t sb1 = b1 / kSuperBlocks;
        for (Py_ssize_t sb = sb0; sb <= sb1; ++sb) {
            const auto& sblk = pre.sec_sblocks[sb];
            if (sblk.minx > sblk.maxx || obb.maxx < sblk.minx || obb.minx > sblk.maxx ||
                obb.maxy < sblk.miny || obb.miny > sblk.maxy) continue;
            if (sblk.obb.hx >= 0.0 && !obb_exact_intersects_obb(sblk.obb, obb)) continue;
            const Py_ssize_t cb0 = std::max(b0, sblk.blk_start);
            const Py_ssize_t cb1 = std::min(b1, sblk.blk_end - 1);
            for (Py_ssize_t b = cb0; b <= cb1; ++b) {
                const auto& blk = pre.sec_blocks[b];
                if (blk.minx > blk.maxx || obb.maxx < blk.minx || obb.minx > blk.maxx ||
                    obb.maxy < blk.miny || obb.miny > blk.maxy) continue;
                if (pre.sec_block_obbs[b].hx >= 0.0 && !obb_exact_intersects_obb(pre.sec_block_obbs[b], obb)) continue;
                const Py_ssize_t k0 = std::max(v.sec_lo, blk.seg_start);
                const Py_ssize_t k1 = std::min(v.sec_hi, blk.seg_end);
                for (Py_ssize_t k = k0; k < k1; ++k) {
                    if (pre.sector_valid[k] && obb_exact_intersects_sector(obb, pre.join_sectors[k])) return 2;
                }
            }
        }
    }
    return 0;
}

inline bool slice_view_intersects_obb_local(const CorridorSliceView& v, const OBB2D& obb) noexcept {
    return slice_view_intersects_obb_local_kind(v, obb) != 0;
}

inline int slice_view_intersects_obb_kind(const CorridorSliceView& v, const OBB2D& obb_global) noexcept {
    if (obb_global.maxx < v.minx || obb_global.minx > v.maxx || obb_global.maxy < v.miny || obb_global.miny > v.maxy) {
        return 0;
    }
    return slice_view_intersects_obb_local_kind(v, shift_obb(obb_global, -v.ox, -v.oy));
}

inline bool slice_view_intersects_obb(const CorridorSliceView& v, const OBB2D& obb_global) noexcept {
    return slice_view_intersects_obb_kind(v, obb_global) != 0;
}

inline bool slice_view_intersects_sector_local(const CorridorSliceView& v, const Sector2D& sc) noexcept {
    if (sc.maxx < v.loc_minx || sc.minx > v.loc_maxx || sc.maxy < v.loc_miny || sc.miny > v.loc_maxy) {
        return false;
    }
    for (int i = 0; i < v.n_extra; ++i) {
        if (obb_exact_intersects_sector(v.extra_segs[i], sc)) return true;
    }
    for (int i = 0; i < v.n_extra_sec; ++i) {
        if (sector_exact_intersects_sector(v.extra_sectors[i], sc)) return true;
    }
    const PrecomputedPathSegments& pre = *v.base;
    if (v.seg_lo < v.seg_hi) {
        const Py_ssize_t b0 = v.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.seg_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.seg_blocks[b];
            if (sc.maxx < blk.minx || sc.minx > blk.maxx ||
                sc.maxy < blk.miny || sc.miny > blk.maxy) continue;
            const Py_ssize_t k0 = std::max(v.seg_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(v.seg_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (pre.seg_valid[k] && obb_exact_intersects_sector(pre.seg_obbs[k], sc)) return true;
            }
        }
    }
    if (v.sec_lo < v.sec_hi) {
        const Py_ssize_t b0 = v.sec_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.sec_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.sec_blocks[b];
            if (blk.minx > blk.maxx || sc.maxx < blk.minx || sc.minx > blk.maxx ||
                sc.maxy < blk.miny || sc.miny > blk.maxy) continue;
            const Py_ssize_t k0 = std::max(v.sec_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(v.sec_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (pre.sector_valid[k] && sector_exact_intersects_sector(pre.join_sectors[k], sc)) return true;
            }
        }
    }
    return false;
}

inline void shift_block_aabb(
    const BlockAABB& blk, double sx, double sy,
    double& out_minx, double& out_miny, double& out_maxx, double& out_maxy) noexcept {
    const double lx0 = blk.minx + sx;
    const double lx1 = blk.maxx + sx;
    const double ly0 = blk.miny + sy;
    const double ly1 = blk.maxy + sy;
    const double px = 8.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(lx0), std::fabs(lx1)});
    const double py = 8.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(ly0), std::fabs(ly1)});
    out_minx = lx0 - px;
    out_miny = ly0 - py;
    out_maxx = lx1 + px;
    out_maxy = ly1 + py;
}

inline int slice_view_intersects_corridor_kind(const CorridorSliceView& v, const ExactCorridor& b) noexcept {
    if (b.maxx < v.minx || b.minx > v.maxx || b.maxy < v.miny || b.miny > v.maxy) {
        return 0;
    }
    const double dx = b.ox - v.ox;
    const double dy = b.oy - v.oy;
    const double bx0_raw = b.loc_minx + dx;
    const double bx1_raw = b.loc_maxx + dx;
    const double by0_raw = b.loc_miny + dy;
    const double by1_raw = b.loc_maxy + dy;
    const double bpx = 8.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(bx0_raw), std::fabs(bx1_raw)});
    const double bpy = 8.0 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(by0_raw), std::fabs(by1_raw)});
    const double b_lx0 = bx0_raw - bpx;
    const double b_lx1 = bx1_raw + bpx;
    const double b_ly0 = by0_raw - bpy;
    const double b_ly1 = by1_raw + bpy;
    if (b_lx1 < v.loc_minx || b_lx0 > v.loc_maxx || b_ly1 < v.loc_miny || b_ly0 > v.loc_maxy) {
        return 0;
    }

    const bool use_b_cobb = b.has_corr_obb;
    const OBB2D b_cobb = use_b_cobb ? shift_obb(b.corr_obb, dx, dy) : OBB2D{};

    int es_idx[4];
    int n_es = 0;
    for (int i = 0; i < v.n_extra; ++i) {
        const auto& s = v.extra_segs[i];
        if (b_lx1 < s.minx || b_lx0 > s.maxx || b_ly1 < s.miny || b_ly0 > s.maxy) continue;
        if (use_b_cobb && !obb_exact_intersects_obb(s, b_cobb)) continue;
        es_idx[n_es++] = i;
    }
    int ec_idx[4];
    int n_ec = 0;
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        if (b_lx1 < sc.minx || b_lx0 > sc.maxx || b_ly1 < sc.miny || b_ly0 > sc.maxy) continue;
        if (use_b_cobb && !obb_exact_intersects_sector(b_cobb, sc)) continue;
        ec_idx[n_ec++] = i;
    }

    const PrecomputedPathSegments& pre = *v.base;
    thread_local std::vector<Py_ssize_t> tl_v_seg_blks;
    thread_local std::vector<Py_ssize_t> tl_v_sec_blks;
    tl_v_seg_blks.clear();
    tl_v_sec_blks.clear();
    if (v.seg_lo < v.seg_hi) {
        const Py_ssize_t b0 = v.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.seg_hi - 1) / kBlockSegs;
        const Py_ssize_t sb0 = b0 / kSuperBlocks;
        const Py_ssize_t sb1 = b1 / kSuperBlocks;
        for (Py_ssize_t sb = sb0; sb <= sb1; ++sb) {
            const auto& sblk = pre.seg_sblocks[sb];
            if (b_lx1 < sblk.minx || b_lx0 > sblk.maxx || b_ly1 < sblk.miny || b_ly0 > sblk.maxy) continue;
            if (use_b_cobb && sblk.obb.hx >= 0.0 && !obb_exact_intersects_obb(sblk.obb, b_cobb)) continue;
            const Py_ssize_t cb0 = std::max(b0, sblk.blk_start);
            const Py_ssize_t cb1 = std::min(b1, sblk.blk_end - 1);
            for (Py_ssize_t bi = cb0; bi <= cb1; ++bi) {
                const auto& blk = pre.seg_blocks[bi];
                if (b_lx1 < blk.minx || b_lx0 > blk.maxx || b_ly1 < blk.miny || b_ly0 > blk.maxy) continue;
                if (use_b_cobb && pre.seg_block_obbs[bi].hx >= 0.0 && !obb_exact_intersects_obb(pre.seg_block_obbs[bi], b_cobb)) continue;
                tl_v_seg_blks.push_back(bi);
            }
        }
    }
    if (v.sec_lo < v.sec_hi) {
        const Py_ssize_t b0 = v.sec_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.sec_hi - 1) / kBlockSegs;
        const Py_ssize_t sb0 = b0 / kSuperBlocks;
        const Py_ssize_t sb1 = b1 / kSuperBlocks;
        for (Py_ssize_t sb = sb0; sb <= sb1; ++sb) {
            const auto& sblk = pre.sec_sblocks[sb];
            if (sblk.minx > sblk.maxx || b_lx1 < sblk.minx || b_lx0 > sblk.maxx ||
                b_ly1 < sblk.miny || b_ly0 > sblk.maxy) continue;
            if (use_b_cobb && sblk.obb.hx >= 0.0 && !obb_exact_intersects_obb(sblk.obb, b_cobb)) continue;
            const Py_ssize_t cb0 = std::max(b0, sblk.blk_start);
            const Py_ssize_t cb1 = std::min(b1, sblk.blk_end - 1);
            for (Py_ssize_t bi = cb0; bi <= cb1; ++bi) {
                const auto& blk = pre.sec_blocks[bi];
                if (blk.minx > blk.maxx || b_lx1 < blk.minx || b_lx0 > blk.maxx ||
                    b_ly1 < blk.miny || b_ly0 > blk.maxy) continue;
                if (use_b_cobb && pre.sec_block_obbs[bi].hx >= 0.0 && !obb_exact_intersects_obb(pre.sec_block_obbs[bi], b_cobb)) continue;
                tl_v_sec_blks.push_back(bi);
            }
        }
    }
    if (n_es == 0 && n_ec == 0 && tl_v_seg_blks.empty() && tl_v_sec_blks.empty()) {
        return 0;
    }

    bool sec_hit = false;
    for (size_t bbi = 0; bbi < b.seg_blocks.size(); ++bbi) {
        const auto& bb = b.seg_blocks[bbi];
        double bbx0 = 0.0, bby0 = 0.0, bbx1 = 0.0, bby1 = 0.0;
        shift_block_aabb(bb, dx, dy, bbx0, bby0, bbx1, bby1);
        if (bbx1 < v.loc_minx || bbx0 > v.loc_maxx || bby1 < v.loc_miny || bby0 > v.loc_maxy) continue;
        const bool has_bb_obb = (bbi < b.seg_block_obbs.size() && b.seg_block_obbs[bbi].hx >= 0.0);
        const OBB2D bb_obb = has_bb_obb ? shift_obb(b.seg_block_obbs[bbi], dx, dy) : OBB2D{};
        bool any_es = false;
        for (int e = 0; e < n_es; ++e) {
            const auto& s = v.extra_segs[es_idx[e]];
            if (!(bbx1 < s.minx || bbx0 > s.maxx || bby1 < s.miny || bby0 > s.maxy) &&
                (!has_bb_obb || obb_exact_intersects_obb(bb_obb, s))) { any_es = true; break; }
        }
        bool any_ec = false;
        if (!sec_hit) {
            for (int e = 0; e < n_ec; ++e) {
                const auto& sc = v.extra_sectors[ec_idx[e]];
                if (!(bbx1 < sc.minx || bbx0 > sc.maxx || bby1 < sc.miny || bby0 > sc.maxy) &&
                    (!has_bb_obb || obb_exact_intersects_sector(bb_obb, sc))) { any_ec = true; break; }
            }
        }
        bool any_vb = false;
        for (const Py_ssize_t bi : tl_v_seg_blks) {
            const auto& vb = pre.seg_blocks[bi];
            if (!(bbx1 < vb.minx || bbx0 > vb.maxx || bby1 < vb.miny || bby0 > vb.maxy) &&
                (!has_bb_obb || pre.seg_block_obbs[bi].hx < 0.0 || obb_exact_intersects_obb(bb_obb, pre.seg_block_obbs[bi]))) {
                any_vb = true; break;
            }
        }
        bool any_vc = false;
        if (!sec_hit) {
            for (const Py_ssize_t bi : tl_v_sec_blks) {
                const auto& vb = pre.sec_blocks[bi];
                if (!(bbx1 < vb.minx || bbx0 > vb.maxx || bby1 < vb.miny || bby0 > vb.maxy) &&
                    (!has_bb_obb || pre.sec_block_obbs[bi].hx < 0.0 || obb_exact_intersects_obb(bb_obb, pre.sec_block_obbs[bi]))) {
                    any_vc = true; break;
                }
            }
        }
        if (!any_es && !any_ec && !any_vb && !any_vc) continue;

        for (Py_ssize_t i = bb.seg_start; i < bb.seg_end; ++i) {
            const OBB2D sb = shift_obb(b.seg_obbs[i], dx, dy);
            if (any_es) {
                for (int e = 0; e < n_es; ++e) {
                    if (obb_exact_intersects_obb(v.extra_segs[es_idx[e]], sb)) return 1;
                }
            }
            if (any_vb) {
                for (const Py_ssize_t bi : tl_v_seg_blks) {
                    const auto& vb = pre.seg_blocks[bi];
                    if (sb.maxx < vb.minx || sb.minx > vb.maxx || sb.maxy < vb.miny || sb.miny > vb.maxy) continue;
                    const Py_ssize_t k0 = std::max(v.seg_lo, vb.seg_start);
                    const Py_ssize_t k1 = std::min(v.seg_hi, vb.seg_end);
                    for (Py_ssize_t k = k0; k < k1; ++k) {
                        if (pre.seg_valid[k] && obb_exact_intersects_obb(pre.seg_obbs[k], sb)) return 1;
                    }
                }
            }
            if (!sec_hit && any_ec) {
                for (int e = 0; e < n_ec; ++e) {
                    if (obb_exact_intersects_sector(sb, v.extra_sectors[ec_idx[e]])) {
                        sec_hit = true;
                        break;
                    }
                }
            }
            if (!sec_hit && any_vc) {
                for (const Py_ssize_t bi : tl_v_sec_blks) {
                    const auto& vb = pre.sec_blocks[bi];
                    if (sb.maxx < vb.minx || sb.minx > vb.maxx || sb.maxy < vb.miny || sb.miny > vb.maxy) continue;
                    const Py_ssize_t k0 = std::max(v.sec_lo, vb.seg_start);
                    const Py_ssize_t k1 = std::min(v.sec_hi, vb.seg_end);
                    for (Py_ssize_t k = k0; k < k1; ++k) {
                        if (pre.sector_valid[k] && obb_exact_intersects_sector(sb, pre.join_sectors[k])) {
                            sec_hit = true;
                            break;
                        }
                    }
                    if (sec_hit) break;
                }
            }
        }
    }
    if (sec_hit) return 2;

    for (const auto& bb : b.sec_blocks) {
        double bbx0 = 0.0, bby0 = 0.0, bbx1 = 0.0, bby1 = 0.0;
        shift_block_aabb(bb, dx, dy, bbx0, bby0, bbx1, bby1);
        if (bbx1 < v.loc_minx || bbx0 > v.loc_maxx || bby1 < v.loc_miny || bby0 > v.loc_maxy) continue;
        bool any_es = false;
        for (int e = 0; e < n_es; ++e) {
            const auto& s = v.extra_segs[es_idx[e]];
            if (!(bbx1 < s.minx || bbx0 > s.maxx || bby1 < s.miny || bby0 > s.maxy)) { any_es = true; break; }
        }
        bool any_ec = false;
        for (int e = 0; e < n_ec; ++e) {
            const auto& sc = v.extra_sectors[ec_idx[e]];
            if (!(bbx1 < sc.minx || bbx0 > sc.maxx || bby1 < sc.miny || bby0 > sc.maxy)) { any_ec = true; break; }
        }
        bool any_vb = false;
        for (const Py_ssize_t bi : tl_v_seg_blks) {
            const auto& vb = pre.seg_blocks[bi];
            if (!(bbx1 < vb.minx || bbx0 > vb.maxx || bby1 < vb.miny || bby0 > vb.maxy)) { any_vb = true; break; }
        }
        bool any_vc = false;
        for (const Py_ssize_t bi : tl_v_sec_blks) {
            const auto& vb = pre.sec_blocks[bi];
            if (!(bbx1 < vb.minx || bbx0 > vb.maxx || bby1 < vb.miny || bby0 > vb.maxy)) { any_vc = true; break; }
        }
        if (!any_es && !any_ec && !any_vb && !any_vc) continue;

        for (Py_ssize_t i = bb.seg_start; i < bb.seg_end; ++i) {
            const Sector2D sc = shift_sector(b.join_sectors[i], dx, dy);
            if (any_es) {
                for (int e = 0; e < n_es; ++e) {
                    if (obb_exact_intersects_sector(v.extra_segs[es_idx[e]], sc)) return 2;
                }
            }
            if (any_ec) {
                for (int e = 0; e < n_ec; ++e) {
                    if (sector_exact_intersects_sector(v.extra_sectors[ec_idx[e]], sc)) return 2;
                }
            }
            if (any_vb) {
                for (const Py_ssize_t bi : tl_v_seg_blks) {
                    const auto& vb = pre.seg_blocks[bi];
                    if (sc.maxx < vb.minx || sc.minx > vb.maxx || sc.maxy < vb.miny || sc.miny > vb.maxy) continue;
                    const Py_ssize_t k0 = std::max(v.seg_lo, vb.seg_start);
                    const Py_ssize_t k1 = std::min(v.seg_hi, vb.seg_end);
                    for (Py_ssize_t k = k0; k < k1; ++k) {
                        if (pre.seg_valid[k] && obb_exact_intersects_sector(pre.seg_obbs[k], sc)) return 2;
                    }
                }
            }
            if (any_vc) {
                for (const Py_ssize_t bi : tl_v_sec_blks) {
                    const auto& vb = pre.sec_blocks[bi];
                    if (sc.maxx < vb.minx || sc.minx > vb.maxx || sc.maxy < vb.miny || sc.miny > vb.maxy) continue;
                    const Py_ssize_t k0 = std::max(v.sec_lo, vb.seg_start);
                    const Py_ssize_t k1 = std::min(v.sec_hi, vb.seg_end);
                    for (Py_ssize_t k = k0; k < k1; ++k) {
                        if (pre.sector_valid[k] && sector_exact_intersects_sector(pre.join_sectors[k], sc)) return 2;
                    }
                }
            }
        }
    }
    return 0;
}

inline bool slice_view_intersects_corridor(const CorridorSliceView& v, const ExactCorridor& b) noexcept {
    return slice_view_intersects_corridor_kind(v, b) != 0;
}

inline bool corridor_exact_intersects_obb_local(const ExactCorridor& c, const OBB2D& obb) noexcept {
    if (obb.maxx < c.loc_minx || obb.minx > c.loc_maxx || obb.maxy < c.loc_miny || obb.miny > c.loc_maxy) {
        return false;
    }
    for (const auto& blk : c.seg_blocks) {
        if (obb.maxx < blk.minx || obb.minx > blk.maxx || obb.maxy < blk.miny || obb.miny > blk.maxy) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            if (obb_exact_intersects_obb(c.seg_obbs[i], obb)) return true;
        }
    }
    for (const auto& blk : c.sec_blocks) {
        if (obb.maxx < blk.minx || obb.minx > blk.maxx || obb.maxy < blk.miny || obb.miny > blk.maxy) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            if (obb_exact_intersects_sector(obb, c.join_sectors[i])) return true;
        }
    }
    return false;
}

inline bool corridor_exact_intersects_obb(const ExactCorridor& c, const OBB2D& obb_global) noexcept {
    if (obb_global.maxx < c.minx || obb_global.minx > c.maxx || obb_global.maxy < c.miny || obb_global.miny > c.maxy) {
        return false;
    }
    return corridor_exact_intersects_obb_local(c, shift_obb(obb_global, -c.ox, -c.oy));
}

inline double corridor_seg_dist_obb_local(const ExactCorridor& c, const OBB2D& obb, double best_ub) noexcept {
    const double cb[4] = {c.loc_minx, c.loc_miny, c.loc_maxx, c.loc_maxy};
    const double ob[4] = {obb.minx, obb.miny, obb.maxx, obb.maxy};
    if (aabb_dist(cb, ob) >= best_ub) {
        return best_ub;
    }
    if (c.has_corr_obb && obb_exact_dist_obb(c.corr_obb, obb) >= best_ub) {
        return best_ub;
    }
    double best = best_ub;
    for (size_t bi = 0; bi < c.seg_blocks.size(); ++bi) {
        const auto& blk = c.seg_blocks[bi];
        const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
        if (aabb_dist(bb, ob) >= best) continue;
        if (bi < c.seg_block_obbs.size() && c.seg_block_obbs[bi].hx >= 0.0 &&
            obb_exact_dist_obb(c.seg_block_obbs[bi], obb) >= best) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& s = c.seg_obbs[i];
            const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
            if (aabb_dist(sb, ob) >= best) continue;
            const double d = obb_exact_dist_obb(s, obb);
            if (d < best) {
                best = d;
                if (best == 0.0) return 0.0;
            }
        }
    }
    return best;
}

inline double corridor_sec_dist_obb_local(const ExactCorridor& c, const OBB2D& obb, double best_ub) noexcept {
    if (c.sec_blocks.empty()) return best_ub;
    const double cb[4] = {c.loc_minx, c.loc_miny, c.loc_maxx, c.loc_maxy};
    const double ob[4] = {obb.minx, obb.miny, obb.maxx, obb.maxy};
    if (aabb_dist(cb, ob) >= best_ub) {
        return best_ub;
    }
    if (c.has_corr_obb && obb_exact_dist_obb(c.corr_obb, obb) >= best_ub) {
        return best_ub;
    }
    double best = best_ub;
    for (size_t bi = 0; bi < c.sec_blocks.size(); ++bi) {
        const auto& blk = c.sec_blocks[bi];
        const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
        if (aabb_dist(bb, ob) >= best) continue;
        if (bi < c.sec_block_obbs.size() && c.sec_block_obbs[bi].hx >= 0.0 &&
            obb_exact_dist_obb(c.sec_block_obbs[bi], obb) >= best) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& sc = c.join_sectors[i];
            const double db[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
            if (aabb_dist(db, ob) >= best) continue;
            if (obb_exact_dist_point(obb, sc.cx, sc.cy) - sc.r >= best) continue;
            const double d = obb_exact_dist_sector(obb, sc);
            if (d < best) {
                best = d;
                if (best == 0.0) return 0.0;
            }
        }
    }
    return best;
}

inline double corridor_seg_dist_obb(const ExactCorridor& c, const OBB2D& obb_global, double best_ub) noexcept {
    const double cb[4] = {c.minx, c.miny, c.maxx, c.maxy};
    const double ob[4] = {obb_global.minx, obb_global.miny, obb_global.maxx, obb_global.maxy};
    if (aabb_dist(cb, ob) >= best_ub) return best_ub;
    return corridor_seg_dist_obb_local(c, shift_obb(obb_global, -c.ox, -c.oy), best_ub);
}

inline double corridor_sec_dist_obb(const ExactCorridor& c, const OBB2D& obb_global, double best_ub) noexcept {
    if (c.sec_blocks.empty()) return best_ub;
    const double cb[4] = {c.minx, c.miny, c.maxx, c.maxy};
    const double ob[4] = {obb_global.minx, obb_global.miny, obb_global.maxx, obb_global.maxy};
    if (aabb_dist(cb, ob) >= best_ub) return best_ub;
    return corridor_sec_dist_obb_local(c, shift_obb(obb_global, -c.ox, -c.oy), best_ub);
}

inline double corridor_seg_dist_corridor(const ExactCorridor& a, const ExactCorridor& b, double best_ub) noexcept {
    const double ab[4] = {a.minx, a.miny, a.maxx, a.maxy};
    const double bb[4] = {b.minx, b.miny, b.maxx, b.maxy};
    if (aabb_dist(ab, bb) >= best_ub) return best_ub;
    const double dx = a.ox - b.ox;
    const double dy = a.oy - b.oy;
    if (a.has_corr_obb && b.has_corr_obb &&
        obb_exact_dist_obb(shift_obb(a.corr_obb, dx, dy), b.corr_obb) >= best_ub) {
        return best_ub;
    }
    const double b_loc[4] = {b.loc_minx, b.loc_miny, b.loc_maxx, b.loc_maxy};
    double best = best_ub;
    // Endpoint seed: car-following almost always achieves min dist at a.back() vs b.front()!
    if (!a.seg_obbs.empty() && !b.seg_obbs.empty()) {
        const double d_bf = obb_exact_dist_obb(shift_obb(a.seg_obbs.back(), dx, dy), b.seg_obbs.front());
        if (d_bf < best) { best = d_bf; if (best == 0.0) return 0.0; }
        const double d_fb = obb_exact_dist_obb(shift_obb(a.seg_obbs.front(), dx, dy), b.seg_obbs.back());
        if (d_fb < best) { best = d_fb; if (best == 0.0) return 0.0; }
    }
    for (size_t bi = 0; bi < a.seg_blocks.size(); ++bi) {
        const auto& ba = a.seg_blocks[bi];
        double ba_b[4];
        shift_block_aabb(ba, dx, dy, ba_b[0], ba_b[1], ba_b[2], ba_b[3]);
        if (aabb_dist(ba_b, b_loc) >= best) continue;
        if (bi < a.seg_block_obbs.size() && a.seg_block_obbs[bi].hx >= 0.0 && b.has_corr_obb &&
            obb_exact_dist_obb(shift_obb(a.seg_block_obbs[bi], dx, dy), b.corr_obb) >= best) continue;
        for (Py_ssize_t i = ba.seg_start; i < ba.seg_end; ++i) {
            const OBB2D sa = shift_obb(a.seg_obbs[i], dx, dy);
            const double sab[4] = {sa.minx, sa.miny, sa.maxx, sa.maxy};
            if (aabb_dist(sab, b_loc) >= best) continue;
            best = corridor_seg_dist_obb_local(b, sa, best);
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

inline double corridor_sec_dist_corridor(const ExactCorridor& a, const ExactCorridor& b, double best_ub) noexcept {
    if (a.sec_blocks.empty() && b.sec_blocks.empty()) return best_ub;
    const double ab[4] = {a.minx, a.miny, a.maxx, a.maxy};
    const double bb[4] = {b.minx, b.miny, b.maxx, b.maxy};
    if (aabb_dist(ab, bb) >= best_ub) return best_ub;
    const double dx = a.ox - b.ox;
    const double dy = a.oy - b.oy;
    if (a.has_corr_obb && b.has_corr_obb &&
        obb_exact_dist_obb(shift_obb(a.corr_obb, dx, dy), b.corr_obb) >= best_ub) {
        return best_ub;
    }
    const double b_loc[4] = {b.loc_minx, b.loc_miny, b.loc_maxx, b.loc_maxy};
    double best = best_ub;
    // a.segs vs b.secs
    if (!b.sec_blocks.empty()) {
        for (size_t bi = 0; bi < a.seg_blocks.size(); ++bi) {
            const auto& ba = a.seg_blocks[bi];
            double ba_b[4];
            shift_block_aabb(ba, dx, dy, ba_b[0], ba_b[1], ba_b[2], ba_b[3]);
            if (aabb_dist(ba_b, b_loc) >= best) continue;
            if (bi < a.seg_block_obbs.size() && a.seg_block_obbs[bi].hx >= 0.0 && b.has_corr_obb &&
                obb_exact_dist_obb(shift_obb(a.seg_block_obbs[bi], dx, dy), b.corr_obb) >= best) continue;
            for (Py_ssize_t i = ba.seg_start; i < ba.seg_end; ++i) {
                const OBB2D sa = shift_obb(a.seg_obbs[i], dx, dy);
                const double sab[4] = {sa.minx, sa.miny, sa.maxx, sa.maxy};
                if (aabb_dist(sab, b_loc) >= best) continue;
                best = corridor_sec_dist_obb_local(b, sa, best);
                if (best == 0.0) return 0.0;
            }
        }
    }
    // a.secs vs b.segs & b.secs
    for (size_t bi = 0; bi < a.sec_blocks.size(); ++bi) {
        const auto& ba = a.sec_blocks[bi];
        double ba_b[4];
        shift_block_aabb(ba, dx, dy, ba_b[0], ba_b[1], ba_b[2], ba_b[3]);
        if (aabb_dist(ba_b, b_loc) >= best) continue;
        const bool has_ba_obb = (bi < a.sec_block_obbs.size() && a.sec_block_obbs[bi].hx >= 0.0);
        const OBB2D ba_obb = has_ba_obb ? shift_obb(a.sec_block_obbs[bi], dx, dy) : OBB2D{};
        if (has_ba_obb && b.has_corr_obb && obb_exact_dist_obb(ba_obb, b.corr_obb) >= best) continue;
        for (Py_ssize_t i = ba.seg_start; i < ba.seg_end; ++i) {
            const Sector2D da = shift_sector(a.join_sectors[i], dx, dy);
            const double dab[4] = {da.minx, da.miny, da.maxx, da.maxy};
            if (aabb_dist(dab, b_loc) >= best) continue;
            if (b.has_corr_obb && obb_exact_dist_point(b.corr_obb, da.cx, da.cy) - da.r >= best) continue;
            for (size_t bj = 0; bj < b.seg_blocks.size(); ++bj) {
                const auto& bblk = b.seg_blocks[bj];
                const double bbb[4] = {bblk.minx, bblk.miny, bblk.maxx, bblk.maxy};
                if (aabb_dist(bbb, dab) >= best) continue;
                if (bj < b.seg_block_obbs.size() && b.seg_block_obbs[bj].hx >= 0.0 &&
                    obb_exact_dist_point(b.seg_block_obbs[bj], da.cx, da.cy) - da.r >= best) continue;
                for (Py_ssize_t j = bblk.seg_start; j < bblk.seg_end; ++j) {
                    const auto& sb = b.seg_obbs[j];
                    const double sbb[4] = {sb.minx, sb.miny, sb.maxx, sb.maxy};
                    if (aabb_dist(sbb, dab) >= best) continue;
                    if (obb_exact_dist_point(sb, da.cx, da.cy) - da.r >= best) continue;
                    const double d = obb_exact_dist_sector(sb, da);
                    if (d < best) {
                        best = d;
                        if (best == 0.0) return 0.0;
                    }
                }
            }
            for (size_t bj = 0; bj < b.sec_blocks.size(); ++bj) {
                const auto& bblk = b.sec_blocks[bj];
                const double bbb[4] = {bblk.minx, bblk.miny, bblk.maxx, bblk.maxy};
                if (aabb_dist(bbb, dab) >= best) continue;
                if (bj < b.sec_block_obbs.size() && b.sec_block_obbs[bj].hx >= 0.0 &&
                    obb_exact_dist_point(b.sec_block_obbs[bj], da.cx, da.cy) - da.r >= best) continue;
                for (Py_ssize_t j = bblk.seg_start; j < bblk.seg_end; ++j) {
                    const auto& db = b.join_sectors[j];
                    const double dbb[4] = {db.minx, db.miny, db.maxx, db.maxy};
                    if (aabb_dist(dbb, dab) >= best) continue;
                    const double sdx = db.cx - da.cx, sdy = db.cy - da.cy;
                    const double rr = best + da.r + db.r;
                    if (sdx * sdx + sdy * sdy >= rr * rr) continue;
                    const double d = sector_exact_dist_sector(da, db);
                    if (d < best) {
                        best = d;
                        if (best == 0.0) return 0.0;
                    }
                }
            }
        }
    }
    return best;
}

inline double corridor_exact_dist_obb_local(const ExactCorridor& c, const OBB2D& obb, double best_ub) noexcept {
    double best = corridor_seg_dist_obb_local(c, obb, best_ub);
    if (best > 0.0) {
        best = corridor_sec_dist_obb_local(c, obb, best);
    }
    return best;
}

inline double corridor_exact_dist_obb(const ExactCorridor& c, const OBB2D& obb_global, double best_ub) noexcept {
    const double cb[4] = {c.minx, c.miny, c.maxx, c.maxy};
    const double ob[4] = {obb_global.minx, obb_global.miny, obb_global.maxx, obb_global.maxy};
    if (aabb_dist(cb, ob) >= best_ub) {
        return best_ub;
    }
    return corridor_exact_dist_obb_local(c, shift_obb(obb_global, -c.ox, -c.oy), best_ub);
}

inline bool corridor_exact_intersects_corridor(const ExactCorridor& a, const ExactCorridor& b) noexcept {
    if (a.maxx < b.minx || a.minx > b.maxx || a.maxy < b.miny || a.miny > b.maxy) {
        return false;
    }
    const double dx = a.ox - b.ox;
    const double dy = a.oy - b.oy;
    const double pad_x = 4.0 * std::numeric_limits<double>::epsilon() *
                         std::max({1.0, std::fabs(dx), std::fabs(b.loc_minx), std::fabs(b.loc_maxx)});
    const double pad_y = 4.0 * std::numeric_limits<double>::epsilon() *
                         std::max({1.0, std::fabs(dy), std::fabs(b.loc_miny), std::fabs(b.loc_maxy)});
    for (const auto& ba : a.seg_blocks) {
        if (ba.maxx + dx + pad_x < b.loc_minx || ba.minx + dx - pad_x > b.loc_maxx ||
            ba.maxy + dy + pad_y < b.loc_miny || ba.miny + dy - pad_y > b.loc_maxy) continue;
        for (Py_ssize_t i = ba.seg_start; i < ba.seg_end; ++i) {
            if (corridor_exact_intersects_obb_local(b, shift_obb(a.seg_obbs[i], dx, dy))) return true;
        }
    }
    for (const auto& ba : a.sec_blocks) {
        if (ba.maxx + dx + pad_x < b.loc_minx || ba.minx + dx - pad_x > b.loc_maxx ||
            ba.maxy + dy + pad_y < b.loc_miny || ba.miny + dy - pad_y > b.loc_maxy) continue;
        for (Py_ssize_t i = ba.seg_start; i < ba.seg_end; ++i) {
            const Sector2D sa = shift_sector(a.join_sectors[i], dx, dy);
            if (sa.maxx < b.loc_minx || sa.minx > b.loc_maxx || sa.maxy < b.loc_miny || sa.miny > b.loc_maxy) continue;
            for (const auto& bb : b.seg_blocks) {
                if (sa.maxx < bb.minx || sa.minx > bb.maxx || sa.maxy < bb.miny || sa.miny > bb.maxy) continue;
                for (Py_ssize_t j = bb.seg_start; j < bb.seg_end; ++j) {
                    if (obb_exact_intersects_sector(b.seg_obbs[j], sa)) return true;
                }
            }
            for (const auto& bb : b.sec_blocks) {
                if (sa.maxx < bb.minx || sa.minx > bb.maxx || sa.maxy < bb.miny || sa.miny > bb.maxy) continue;
                for (Py_ssize_t j = bb.seg_start; j < bb.seg_end; ++j) {
                    if (sector_exact_intersects_sector(sa, b.join_sectors[j])) return true;
                }
            }
        }
    }
    return false;
}

inline double corridor_exact_dist_corridor(const ExactCorridor& a, const ExactCorridor& b, double best_ub) noexcept {
    double best = corridor_seg_dist_corridor(a, b, best_ub);
    if (best > 0.0) {
        best = corridor_sec_dist_corridor(a, b, best);
    }
    return best;
}


// ---------------------------------------------------------------------------
// Exact general geometry representation (extracted from Shapely/GEOS once per query)
// Supports Point, LineString, LinearRing, Polygon (with holes), Multi*, GeometryCollection
// ---------------------------------------------------------------------------
struct RingBlock {
    double minx;
    double miny;
    double maxx;
    double maxy;
    size_t start;
    size_t end;
};

struct RingXY {
    std::vector<double> xy;  // flat [x0, y0, x1, y1, ...]
    double minx{std::numeric_limits<double>::infinity()};
    double miny{std::numeric_limits<double>::infinity()};
    double maxx{-std::numeric_limits<double>::infinity()};
    double maxy{-std::numeric_limits<double>::infinity()};
    std::vector<RingBlock> blocks;  // built for >= 24 segments (16 segments/block)
    bool has_bounds{false};

    void build_index(bool closed) noexcept {
        blocks.clear();
        const size_t n = xy.size() / 2;
        if (n == 0) {
            minx = miny = std::numeric_limits<double>::infinity();
            maxx = maxy = -std::numeric_limits<double>::infinity();
            has_bounds = false;
            return;
        }
        double bx0 = xy[0], by0 = xy[1], bx1 = xy[0], by1 = xy[1];
        for (size_t i = 1; i < n; ++i) {
            const double x = xy[2 * i], y = xy[2 * i + 1];
            if (x < bx0) bx0 = x;
            if (x > bx1) bx1 = x;
            if (y < by0) by0 = y;
            if (y > by1) by1 = y;
        }
        minx = bx0;
        miny = by0;
        maxx = bx1;
        maxy = by1;
        has_bounds = true;
        const size_t n_seg = closed ? n : (n > 1 ? n - 1 : 0);
        if (n_seg < 24) return;
        constexpr size_t kBlock = 16;
        blocks.reserve((n_seg + kBlock - 1) / kBlock);
        for (size_t s = 0; s < n_seg; s += kBlock) {
            const size_t e = std::min(n_seg, s + kBlock);
            double lx0 = std::numeric_limits<double>::infinity();
            double ly0 = std::numeric_limits<double>::infinity();
            double lx1 = -std::numeric_limits<double>::infinity();
            double ly1 = -std::numeric_limits<double>::infinity();
            for (size_t i = s; i < e; ++i) {
                const size_t j = (i + 1) % n;
                const double x0 = xy[2 * i], y0 = xy[2 * i + 1];
                const double x1 = xy[2 * j], y1 = xy[2 * j + 1];
                if (x0 < lx0) lx0 = x0;
                if (x0 > lx1) lx1 = x0;
                if (x1 < lx0) lx0 = x1;
                if (x1 > lx1) lx1 = x1;
                if (y0 < ly0) ly0 = y0;
                if (y0 > ly1) ly1 = y0;
                if (y1 < ly0) ly0 = y1;
                if (y1 > ly1) ly1 = y1;
            }
            blocks.push_back(RingBlock{lx0, ly0, lx1, ly1, s, e});
        }
    }
};

struct ExactPolygon {
    RingXY exterior;
    std::vector<RingXY> holes;
};

struct ExactGeomSet {
    std::vector<ExactPolygon> polygons;
    std::vector<RingXY> linestrings;
    std::vector<std::pair<double, double>> points;
    double minx{std::numeric_limits<double>::infinity()};
    double miny{std::numeric_limits<double>::infinity()};
    double maxx{-std::numeric_limits<double>::infinity()};
    double maxy{-std::numeric_limits<double>::infinity()};

    void clear() noexcept {
        polygons.clear();
        linestrings.clear();
        points.clear();
        minx = miny = std::numeric_limits<double>::infinity();
        maxx = maxy = -std::numeric_limits<double>::infinity();
    }

    inline void expand_xy(double x, double y) noexcept {
        if (x < minx) minx = x;
        if (y < miny) miny = y;
        if (x > maxx) maxx = x;
        if (y > maxy) maxy = y;
    }

    inline void expand_ring(const std::vector<double>& xy) noexcept {
        const size_t n = xy.size() / 2;
        for (size_t i = 0; i < n; ++i) {
            expand_xy(xy[2 * i], xy[2 * i + 1]);
        }
    }
};

inline bool extract_coordseq_xy(void* ctx, const void* cs, std::vector<double>& out_xy) noexcept {
    unsigned int sz = 0;
    if (!cs || !g_geos.cs_get_size(ctx, cs, &sz) || sz == 0) {
        return false;
    }
    out_xy.resize(static_cast<size_t>(2 * sz));
    if (g_geos.cs_copy_to_buf) {
        if (g_geos.cs_copy_to_buf(ctx, cs, out_xy.data(), 0, 0)) {
            return true;
        }
    }
    for (unsigned int i = 0; i < sz; ++i) {
        if (!g_geos.cs_get_x(ctx, cs, i, &out_xy[2 * i]) ||
            !g_geos.cs_get_y(ctx, cs, i, &out_xy[2 * i + 1])) {
            return false;
        }
    }
    return true;
}

// GEOSGeomTypes: 0=POINT, 1=LINESTRING, 2=LINEARRING, 3=POLYGON, 4..7=MULTI*/COLLECTION
inline bool extract_geos_exact(void* ctx, const void* g, ExactGeomSet& out) noexcept {
    if (!g || !g_geos.geom_type_id) return false;
    const int tid = g_geos.geom_type_id(ctx, g);
    if (tid == 0) {  // POINT
        const void* cs = g_geos.get_coord_seq(ctx, g);
        std::vector<double> xy;
        if (extract_coordseq_xy(ctx, cs, xy) && xy.size() >= 2) {
            out.points.emplace_back(xy[0], xy[1]);
            out.expand_xy(xy[0], xy[1]);
        }
        return true;
    }
    if (tid == 1 || tid == 2) {  // LINESTRING / LINEARRING
        const void* cs = g_geos.get_coord_seq(ctx, g);
        RingXY ls;
        if (extract_coordseq_xy(ctx, cs, ls.xy) && ls.xy.size() >= 2) {
            ls.build_index(false);
            out.expand_xy(ls.minx, ls.miny);
            out.expand_xy(ls.maxx, ls.maxy);
            out.linestrings.push_back(std::move(ls));
        }
        return true;
    }
    if (tid == 3) {  // POLYGON
        const void* ext = g_geos.get_exterior_ring(ctx, g);
        if (!ext) return true;
        ExactPolygon poly;
        if (!extract_coordseq_xy(ctx, g_geos.get_coord_seq(ctx, ext), poly.exterior.xy) ||
            poly.exterior.xy.size() < 6) {
            return true;
        }
        poly.exterior.build_index(true);
        out.expand_xy(poly.exterior.minx, poly.exterior.miny);
        out.expand_xy(poly.exterior.maxx, poly.exterior.maxy);
        const int nh = g_geos.get_num_interior_rings(ctx, g);
        for (int i = 0; i < nh; ++i) {
            const void* hr = g_geos.get_interior_ring_n(ctx, g, i);
            RingXY hole;
            if (hr && extract_coordseq_xy(ctx, g_geos.get_coord_seq(ctx, hr), hole.xy) && hole.xy.size() >= 6) {
                hole.build_index(true);
                poly.holes.push_back(std::move(hole));
            }
        }
        out.polygons.push_back(std::move(poly));
        return true;
    }
    if (tid >= 4 && tid <= 7 && g_geos.get_num_geometries && g_geos.get_geometry_n) {
        const int ng = g_geos.get_num_geometries(ctx, g);
        for (int i = 0; i < ng; ++i) {
            if (!extract_geos_exact(ctx, g_geos.get_geometry_n(ctx, g, i), out)) return false;
        }
        return true;
    }
    return false;
}

[[nodiscard]] inline double next_ub(double best_d) noexcept {
    return std::isfinite(best_d) ? std::nextafter(best_d, std::numeric_limits<double>::infinity()) : best_d;
}

// Exact sign of orient2d((xi, yi), (xj, yj), (px, py)) = (xj - xi)*(py - yi) - (yj - yi)*(px - xi).
// Uses fast float64 filter and falls back to 106-bit DoubleDouble only near collinearity.
[[nodiscard]] inline int orient2d_sign_exact(
    double xi, double yi, double xj, double yj, double px, double py) noexcept {
    const double dx = xj - xi;
    const double dy = yj - yi;
    const double apx = px - xi;
    const double apy = py - yi;
    const double a = dx * apy;
    const double b = dy * apx;
    const double diff = a - b;
    const double err_bound = 1e-12 * (std::fabs(a) + std::fabs(b));
    if (diff > err_bound) [[likely]] return 1;
    if (diff < -err_bound) [[likely]] return -1;
    const DD ddx = dd_two_sum(xj, -xi);
    const DD ddy = dd_two_sum(yj, -yi);
    const DD dapx = dd_two_sum(px, -xi);
    const DD dapy = dd_two_sum(py, -yi);
    const DD res = ddx * dapy - ddy * dapx;
    if (res.hi > 0.0) return 1;
    if (res.hi < 0.0) return -1;
    if (res.lo > 0.0) return 1;
    if (res.lo < 0.0) return -1;
    return 0;
}

[[nodiscard]] inline bool point_on_segment_exact(
    double px, double py, double xj, double yj, double xi, double yi) noexcept {
    if (px < std::min(xi, xj) || px > std::max(xi, xj) ||
        py < std::min(yi, yj) || py > std::max(yi, yj)) [[likely]] {
        return false;
    }
    return orient2d_sign_exact(xi, yi, xj, yj, px, py) == 0;
}

inline bool point_in_ring_or_boundary(double px, double py, const RingXY& ring) noexcept {
    const size_t n = ring.xy.size() / 2;
    if (n < 3) return false;
    if (ring.has_bounds && (px < ring.minx || px > ring.maxx || py < ring.miny || py > ring.maxy)) {
        return false;
    }
    bool inside = false;
    if (!ring.blocks.empty()) {
        for (const auto& blk : ring.blocks) {
            if (py < blk.miny || py > blk.maxy || blk.maxx < px) [[likely]] continue;
            for (size_t i = blk.start; i < blk.end; ++i) {
                const size_t j = (i + 1) % n;
                const double xi = ring.xy[2 * i];
                const double yi = ring.xy[2 * i + 1];
                const double xj = ring.xy[2 * j];
                const double yj = ring.xy[2 * j + 1];
                if (point_on_segment_exact(px, py, xj, yj, xi, yi)) return true;
                if ((yi > py) != (yj > py)) {
                    const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px, py);
                    if ((yj > yi) ? (sgn > 0) : (sgn < 0)) inside = !inside;
                }
            }
        }
        return inside;
    }
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xj = ring.xy[2 * j];
        const double yj = ring.xy[2 * j + 1];
        const double xi = ring.xy[2 * i];
        const double yi = ring.xy[2 * i + 1];
        if (point_on_segment_exact(px, py, xj, yj, xi, yi)) {
            return true;
        }
        if ((yi > py) != (yj > py)) {
            const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px, py);
            if ((yj > yi) ? (sgn > 0) : (sgn < 0)) {
                inside = !inside;
            }
        }
    }
    return inside;
}

inline bool point_strictly_inside_ring(double px, double py, const RingXY& ring) noexcept {
    const size_t n = ring.xy.size() / 2;
    if (n < 3) return false;
    if (ring.has_bounds && (px < ring.minx || px > ring.maxx || py < ring.miny || py > ring.maxy)) {
        return false;
    }
    bool inside = false;
    if (!ring.blocks.empty()) {
        for (const auto& blk : ring.blocks) {
            if (py < blk.miny || py > blk.maxy || blk.maxx < px) [[likely]] continue;
            for (size_t i = blk.start; i < blk.end; ++i) {
                const size_t j = (i + 1) % n;
                const double xi = ring.xy[2 * i];
                const double yi = ring.xy[2 * i + 1];
                const double xj = ring.xy[2 * j];
                const double yj = ring.xy[2 * j + 1];
                if (point_on_segment_exact(px, py, xj, yj, xi, yi)) return false;
                if ((yi > py) != (yj > py)) {
                    const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px, py);
                    if ((yj > yi) ? (sgn > 0) : (sgn < 0)) inside = !inside;
                }
            }
        }
        return inside;
    }
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xj = ring.xy[2 * j];
        const double yj = ring.xy[2 * j + 1];
        const double xi = ring.xy[2 * i];
        const double yi = ring.xy[2 * i + 1];
        if (point_on_segment_exact(px, py, xj, yj, xi, yi)) {
            return false;  // boundary of hole belongs to polygon
        }
        if ((yi > py) != (yj > py)) {
            const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px, py);
            if ((yj > yi) ? (sgn > 0) : (sgn < 0)) {
                inside = !inside;
            }
        }
    }
    return inside;
}

inline bool point_in_ring_or_boundary_shifted(double px_loc, double py_loc, const RingXY& ring, double ox, double oy) noexcept {
    const size_t n = ring.xy.size() / 2;
    if (n < 3) return false;
    if (ring.has_bounds &&
        (px_loc < ring.minx - ox || px_loc > ring.maxx - ox ||
         py_loc < ring.miny - oy || py_loc > ring.maxy - oy)) {
        return false;
    }
    bool inside = false;
    if (!ring.blocks.empty()) {
        for (const auto& blk : ring.blocks) {
            if (py_loc < blk.miny - oy || py_loc > blk.maxy - oy || blk.maxx - ox < px_loc) [[likely]] continue;
            for (size_t i = blk.start; i < blk.end; ++i) {
                const size_t j = (i + 1) % n;
                const double xi = ring.xy[2 * i] - ox;
                const double yi = ring.xy[2 * i + 1] - oy;
                const double xj = ring.xy[2 * j] - ox;
                const double yj = ring.xy[2 * j + 1] - oy;
                if (point_on_segment_exact(px_loc, py_loc, xj, yj, xi, yi)) return true;
                if ((yi > py_loc) != (yj > py_loc)) {
                    const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px_loc, py_loc);
                    if ((yj > yi) ? (sgn > 0) : (sgn < 0)) inside = !inside;
                }
            }
        }
        return inside;
    }
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xj = ring.xy[2 * j] - ox;
        const double yj = ring.xy[2 * j + 1] - oy;
        const double xi = ring.xy[2 * i] - ox;
        const double yi = ring.xy[2 * i + 1] - oy;
        if (point_on_segment_exact(px_loc, py_loc, xj, yj, xi, yi)) {
            return true;
        }
        if ((yi > py_loc) != (yj > py_loc)) {
            const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px_loc, py_loc);
            if ((yj > yi) ? (sgn > 0) : (sgn < 0)) {
                inside = !inside;
            }
        }
    }
    return inside;
}

inline bool point_strictly_inside_ring_shifted(double px_loc, double py_loc, const RingXY& ring, double ox, double oy) noexcept {
    const size_t n = ring.xy.size() / 2;
    if (n < 3) return false;
    if (ring.has_bounds &&
        (px_loc < ring.minx - ox || px_loc > ring.maxx - ox ||
         py_loc < ring.miny - oy || py_loc > ring.maxy - oy)) {
        return false;
    }
    bool inside = false;
    if (!ring.blocks.empty()) {
        for (const auto& blk : ring.blocks) {
            if (py_loc < blk.miny - oy || py_loc > blk.maxy - oy || blk.maxx - ox < px_loc) [[likely]] continue;
            for (size_t i = blk.start; i < blk.end; ++i) {
                const size_t j = (i + 1) % n;
                const double xi = ring.xy[2 * i] - ox;
                const double yi = ring.xy[2 * i + 1] - oy;
                const double xj = ring.xy[2 * j] - ox;
                const double yj = ring.xy[2 * j + 1] - oy;
                if (point_on_segment_exact(px_loc, py_loc, xj, yj, xi, yi)) return false;
                if ((yi > py_loc) != (yj > py_loc)) {
                    const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px_loc, py_loc);
                    if ((yj > yi) ? (sgn > 0) : (sgn < 0)) inside = !inside;
                }
            }
        }
        return inside;
    }
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xj = ring.xy[2 * j] - ox;
        const double yj = ring.xy[2 * j + 1] - oy;
        const double xi = ring.xy[2 * i] - ox;
        const double yi = ring.xy[2 * i + 1] - oy;
        if (point_on_segment_exact(px_loc, py_loc, xj, yj, xi, yi)) {
            return false;
        }
        if ((yi > py_loc) != (yj > py_loc)) {
            const int sgn = orient2d_sign_exact(xi, yi, xj, yj, px_loc, py_loc);
            if ((yj > yi) ? (sgn > 0) : (sgn < 0)) {
                inside = !inside;
            }
        }
    }
    return inside;
}

inline bool point_in_polygon_exact_shifted(double px_loc, double py_loc, const ExactPolygon& poly, double ox, double oy) noexcept {
    if (!point_in_ring_or_boundary_shifted(px_loc, py_loc, poly.exterior, ox, oy)) {
        return false;
    }
    for (const auto& h : poly.holes) {
        if (point_strictly_inside_ring_shifted(px_loc, py_loc, h, ox, oy)) {
            return false;
        }
    }
    return true;
}

inline bool point_in_polygon_exact(double px, double py, const ExactPolygon& poly) noexcept {
    if (!point_in_ring_or_boundary(px, py, poly.exterior)) {
        return false;
    }
    for (const auto& h : poly.holes) {
        if (point_strictly_inside_ring(px, py, h)) {
            return false;
        }
    }
    return true;
}

inline double point_dist_ring_edges(double px, double py, const RingXY& ring, bool closed) noexcept {
    const size_t n = ring.xy.size() / 2;
    if (n == 0) return std::numeric_limits<double>::infinity();
    if (n == 1) return std::hypot(px - ring.xy[0], py - ring.xy[1]);
    double best_sq = std::numeric_limits<double>::infinity();
    const size_t n_seg = closed ? n : (n - 1);
    for (size_t i = 0; i < n_seg; ++i) {
        const size_t j = (i + 1) % n;
        const double d2 = point_to_segment_dist_sq(
            px, py, ring.xy[2 * i], ring.xy[2 * i + 1], ring.xy[2 * j], ring.xy[2 * j + 1]);
        if (d2 < best_sq) {
            best_sq = d2;
            if (best_sq == 0.0) return 0.0;
        }
    }
    return std::sqrt(best_sq);
}

inline double geomset_dist_point(const ExactGeomSet& gs, double px, double py) noexcept {
    double best = std::numeric_limits<double>::infinity();
    for (const auto& pt : gs.points) {
        const double d = std::hypot(px - pt.first, py - pt.second);
        if (d < best) best = d;
    }
    for (const auto& ls : gs.linestrings) {
        const double d = point_dist_ring_edges(px, py, ls, false);
        if (d < best) best = d;
        if (best == 0.0) return 0.0;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact(px, py, poly)) return 0.0;
        double d = point_dist_ring_edges(px, py, poly.exterior, true);
        if (d < best) best = d;
        for (const auto& h : poly.holes) {
            const double dh = point_dist_ring_edges(px, py, h, true);
            if (dh < best) best = dh;
        }
        if (best == 0.0) return 0.0;
    }
    return best;
}

inline double geomset_dist_obb(const ExactGeomSet& gs, const OBB2D& obb, double best_ub) noexcept {
    const double ob[4] = {obb.minx, obb.miny, obb.maxx, obb.maxy};
    const double pad = 1e-9 + utm_aabb_pad(obb.minx, obb.maxx) + utm_aabb_pad(obb.miny, obb.maxy);
    double best = best_ub;
    for (const auto& pt : gs.points) {
        const double d = obb_exact_dist_point(obb, pt.first, pt.second);
        if (d < best) {
            best = d;
            if (best == 0.0) return 0.0;
        }
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return;
        if (n == 1) {
            const double d = obb_exact_dist_point(obb, ring.xy[0], ring.xy[1]);
            if (d < best) best = d;
            return;
        }
        if (ring.has_bounds && std::isfinite(best)) {
            const double rb[4] = {ring.minx, ring.miny, ring.maxx, ring.maxy};
            if (aabb_dist(rb, ob) > best + pad) return;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (std::isfinite(best)) {
                    const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
                    if (aabb_dist(bb, ob) > best + pad) [[likely]] continue;
                }
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i], y0 = ring.xy[2 * i + 1];
                    const double x1 = ring.xy[2 * j], y1 = ring.xy[2 * j + 1];
                    if (std::isfinite(best)) {
                        const double eb[4] = {std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
                        if (aabb_dist(eb, ob) > best + pad) [[likely]] continue;
                    }
                    const double d = obb_exact_dist_segment(obb, x0, y0, x1, y1);
                    if (d < best) {
                        best = d;
                        if (best == 0.0) return;
                    }
                }
            }
            return;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double d = obb_exact_dist_segment(
                obb, ring.xy[2 * i], ring.xy[2 * i + 1], ring.xy[2 * j], ring.xy[2 * j + 1]);
            if (d < best) {
                best = d;
                if (best == 0.0) return;
            }
        }
    };
    for (const auto& ls : gs.linestrings) {
        check_edges(ls, false);
        if (best == 0.0) return 0.0;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact(obb.cx, obb.cy, poly)) return 0.0;
        check_edges(poly.exterior, true);
        if (best == 0.0) return 0.0;
        for (const auto& h : poly.holes) {
            check_edges(h, true);
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

inline bool geomset_intersects_obb(const ExactGeomSet& gs, const OBB2D& obb) noexcept {
    const double pad = 1e-9 + utm_aabb_pad(obb.minx, obb.maxx) + utm_aabb_pad(obb.miny, obb.maxy);
    const double ominx = obb.minx - pad, ominy = obb.miny - pad;
    const double omaxx = obb.maxx + pad, omaxy = obb.maxy + pad;
    if (gs.maxx < ominx || gs.minx > omaxx || gs.maxy < ominy || gs.miny > omaxy) return false;
    for (const auto& pt : gs.points) {
        if (pt.first < ominx || pt.first > omaxx || pt.second < ominy || pt.second > omaxy) continue;
        if (obb_exact_dist_point(obb, pt.first, pt.second) == 0.0) return true;
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept -> bool {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return false;
        if (n == 1) return obb_exact_dist_point(obb, ring.xy[0], ring.xy[1]) == 0.0;
        if (ring.has_bounds && (ring.maxx < ominx || ring.minx > omaxx || ring.maxy < ominy || ring.miny > omaxy)) {
            return false;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (blk.maxx < ominx || blk.minx > omaxx || blk.maxy < ominy || blk.miny > omaxy) [[likely]] continue;
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i], y0 = ring.xy[2 * i + 1];
                    const double x1 = ring.xy[2 * j], y1 = ring.xy[2 * j + 1];
                    if (std::max(x0, x1) < ominx || std::min(x0, x1) > omaxx ||
                        std::max(y0, y1) < ominy || std::min(y0, y1) > omaxy) [[likely]] continue;
                    if (obb_exact_dist_segment(obb, x0, y0, x1, y1) == 0.0) return true;
                }
            }
            return false;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double x0 = ring.xy[2 * i], y0 = ring.xy[2 * i + 1];
            const double x1 = ring.xy[2 * j], y1 = ring.xy[2 * j + 1];
            if (std::max(x0, x1) < ominx || std::min(x0, x1) > omaxx ||
                std::max(y0, y1) < ominy || std::min(y0, y1) > omaxy) continue;
            if (obb_exact_dist_segment(obb, x0, y0, x1, y1) == 0.0) return true;
        }
        return false;
    };
    for (const auto& ls : gs.linestrings) {
        if (check_edges(ls, false)) return true;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact(obb.cx, obb.cy, poly)) return true;
        if (check_edges(poly.exterior, true)) return true;
        for (const auto& h : poly.holes) {
            if (check_edges(h, true)) return true;
        }
    }
    return false;
}

inline double geomset_dist_obb_shifted(const ExactGeomSet& gs, const OBB2D& obb_loc, double ox, double oy, double best_ub) noexcept {
    const double ob[4] = {obb_loc.minx, obb_loc.miny, obb_loc.maxx, obb_loc.maxy};
    constexpr double pad = 1e-9;
    double best = best_ub;
    for (const auto& pt : gs.points) {
        const double d = obb_exact_dist_point(obb_loc, pt.first - ox, pt.second - oy);
        if (d < best) {
            best = d;
            if (best == 0.0) return 0.0;
        }
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return;
        if (n == 1) {
            const double d = obb_exact_dist_point(obb_loc, ring.xy[0] - ox, ring.xy[1] - oy);
            if (d < best) best = d;
            return;
        }
        if (ring.has_bounds && std::isfinite(best)) {
            const double rb[4] = {ring.minx - ox, ring.miny - oy, ring.maxx - ox, ring.maxy - oy};
            if (aabb_dist(rb, ob) > best + pad) return;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (std::isfinite(best)) {
                    const double bb[4] = {blk.minx - ox, blk.miny - oy, blk.maxx - ox, blk.maxy - oy};
                    if (aabb_dist(bb, ob) > best + pad) [[likely]] continue;
                }
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
                    const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
                    if (std::isfinite(best)) {
                        const double eb[4] = {std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
                        if (aabb_dist(eb, ob) > best + pad) [[likely]] continue;
                    }
                    const double d = obb_exact_dist_segment(obb_loc, x0, y0, x1, y1);
                    if (d < best) {
                        best = d;
                        if (best == 0.0) return;
                    }
                }
            }
            return;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double d = obb_exact_dist_segment(
                obb_loc, ring.xy[2 * i] - ox, ring.xy[2 * i + 1] - oy, ring.xy[2 * j] - ox, ring.xy[2 * j + 1] - oy);
            if (d < best) {
                best = d;
                if (best == 0.0) return;
            }
        }
    };
    for (const auto& ls : gs.linestrings) {
        check_edges(ls, false);
        if (best == 0.0) return 0.0;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact_shifted(obb_loc.cx, obb_loc.cy, poly, ox, oy)) return 0.0;
        check_edges(poly.exterior, true);
        if (best == 0.0) return 0.0;
        for (const auto& h : poly.holes) {
            check_edges(h, true);
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

inline bool geomset_intersects_obb_shifted(const ExactGeomSet& gs, const OBB2D& obb_loc, double ox, double oy) noexcept {
    constexpr double pad = 1e-9;
    const double ominx = obb_loc.minx - pad, ominy = obb_loc.miny - pad;
    const double omaxx = obb_loc.maxx + pad, omaxy = obb_loc.maxy + pad;
    if (gs.maxx - ox < ominx || gs.minx - ox > omaxx || gs.maxy - oy < ominy || gs.miny - oy > omaxy) return false;
    for (const auto& pt : gs.points) {
        const double px = pt.first - ox, py = pt.second - oy;
        if (px < ominx || px > omaxx || py < ominy || py > omaxy) continue;
        if (obb_exact_dist_point(obb_loc, px, py) == 0.0) return true;
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept -> bool {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return false;
        if (n == 1) return obb_exact_dist_point(obb_loc, ring.xy[0] - ox, ring.xy[1] - oy) == 0.0;
        if (ring.has_bounds &&
            (ring.maxx - ox < ominx || ring.minx - ox > omaxx || ring.maxy - oy < ominy || ring.miny - oy > omaxy)) {
            return false;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (blk.maxx - ox < ominx || blk.minx - ox > omaxx ||
                    blk.maxy - oy < ominy || blk.miny - oy > omaxy) [[likely]] continue;
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
                    const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
                    if (std::max(x0, x1) < ominx || std::min(x0, x1) > omaxx ||
                        std::max(y0, y1) < ominy || std::min(y0, y1) > omaxy) [[likely]] continue;
                    if (obb_exact_dist_segment(obb_loc, x0, y0, x1, y1) == 0.0) return true;
                }
            }
            return false;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
            const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
            if (std::max(x0, x1) < ominx || std::min(x0, x1) > omaxx ||
                std::max(y0, y1) < ominy || std::min(y0, y1) > omaxy) continue;
            if (obb_exact_dist_segment(obb_loc, x0, y0, x1, y1) == 0.0) return true;
        }
        return false;
    };
    for (const auto& ls : gs.linestrings) {
        if (check_edges(ls, false)) return true;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact_shifted(obb_loc.cx, obb_loc.cy, poly, ox, oy)) return true;
        if (check_edges(poly.exterior, true)) return true;
        for (const auto& h : poly.holes) {
            if (check_edges(h, true)) return true;
        }
    }
    return false;
}

inline double geomset_dist_sector_shifted(const ExactGeomSet& gs, const Sector2D& sc_loc, double ox, double oy, double best_ub) noexcept {
    const double gb[4] = {gs.minx - ox, gs.miny - oy, gs.maxx - ox, gs.maxy - oy};
    const double sb[4] = {sc_loc.minx, sc_loc.miny, sc_loc.maxx, sc_loc.maxy};
    constexpr double pad = 1e-9;
    if (std::isfinite(best_ub) && aabb_dist(gb, sb) > best_ub + pad) return best_ub;
    double best = best_ub;
    for (const auto& pt : gs.points) {
        const double d = sector_exact_dist_point(sc_loc, pt.first - ox, pt.second - oy);
        if (d < best) {
            best = d;
            if (best == 0.0) return 0.0;
        }
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return;
        if (n == 1) {
            const double d = sector_exact_dist_point(sc_loc, ring.xy[0] - ox, ring.xy[1] - oy);
            if (d < best) best = d;
            return;
        }
        if (ring.has_bounds && std::isfinite(best)) {
            const double rb[4] = {ring.minx - ox, ring.miny - oy, ring.maxx - ox, ring.maxy - oy};
            if (aabb_dist(rb, sb) > best + pad) return;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (std::isfinite(best)) {
                    const double bb[4] = {blk.minx - ox, blk.miny - oy, blk.maxx - ox, blk.maxy - oy};
                    if (aabb_dist(bb, sb) > best + pad) [[likely]] continue;
                }
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
                    const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
                    if (std::isfinite(best)) {
                        const double eb[4] = {std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
                        if (aabb_dist(eb, sb) > best + pad) [[likely]] continue;
                    }
                    const double d = sector_exact_dist_segment(sc_loc, x0, y0, x1, y1);
                    if (d < best) {
                        best = d;
                        if (best == 0.0) return;
                    }
                }
            }
            return;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double d = sector_exact_dist_segment(
                sc_loc, ring.xy[2 * i] - ox, ring.xy[2 * i + 1] - oy, ring.xy[2 * j] - ox, ring.xy[2 * j + 1] - oy);
            if (d < best) {
                best = d;
                if (best == 0.0) return;
            }
        }
    };
    for (const auto& ls : gs.linestrings) {
        check_edges(ls, false);
        if (best == 0.0) return 0.0;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact_shifted(sc_loc.cx, sc_loc.cy, poly, ox, oy)) return 0.0;
        check_edges(poly.exterior, true);
        if (best == 0.0) return 0.0;
        for (const auto& h : poly.holes) {
            check_edges(h, true);
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

inline bool geomset_intersects_sector_shifted(const ExactGeomSet& gs, const Sector2D& sc_loc, double ox, double oy) noexcept {
    constexpr double pad = 1e-9;
    const double sminx = sc_loc.minx - pad, sminy = sc_loc.miny - pad;
    const double smaxx = sc_loc.maxx + pad, smaxy = sc_loc.maxy + pad;
    if (gs.maxx - ox < sminx || gs.minx - ox > smaxx || gs.maxy - oy < sminy || gs.miny - oy > smaxy) return false;
    for (const auto& pt : gs.points) {
        const double px = pt.first - ox, py = pt.second - oy;
        if (px < sminx || px > smaxx || py < sminy || py > smaxy) continue;
        if (sector_exact_dist_point(sc_loc, px, py) == 0.0) return true;
    }
    auto check_edges = [&](const RingXY& ring, bool closed) noexcept -> bool {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return false;
        if (n == 1) return sector_exact_dist_point(sc_loc, ring.xy[0] - ox, ring.xy[1] - oy) == 0.0;
        if (ring.has_bounds &&
            (ring.maxx - ox < sminx || ring.minx - ox > smaxx || ring.maxy - oy < sminy || ring.miny - oy > smaxy)) {
            return false;
        }
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (blk.maxx - ox < sminx || blk.minx - ox > smaxx ||
                    blk.maxy - oy < sminy || blk.miny - oy > smaxy) [[likely]] continue;
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
                    const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
                    if (std::max(x0, x1) < sminx || std::min(x0, x1) > smaxx ||
                        std::max(y0, y1) < sminy || std::min(y0, y1) > smaxy) [[likely]] continue;
                    if (sector_exact_dist_segment(sc_loc, x0, y0, x1, y1) == 0.0) return true;
                }
            }
            return false;
        }
        const size_t n_seg = closed ? n : (n - 1);
        for (size_t i = 0; i < n_seg; ++i) {
            const size_t j = (i + 1) % n;
            const double x0 = ring.xy[2 * i] - ox, y0 = ring.xy[2 * i + 1] - oy;
            const double x1 = ring.xy[2 * j] - ox, y1 = ring.xy[2 * j + 1] - oy;
            if (std::max(x0, x1) < sminx || std::min(x0, x1) > smaxx ||
                std::max(y0, y1) < sminy || std::min(y0, y1) > smaxy) continue;
            if (sector_exact_dist_segment(sc_loc, x0, y0, x1, y1) == 0.0) return true;
        }
        return false;
    };
    for (const auto& ls : gs.linestrings) {
        if (check_edges(ls, false)) return true;
    }
    for (const auto& poly : gs.polygons) {
        if (point_in_polygon_exact_shifted(sc_loc.cx, sc_loc.cy, poly, ox, oy)) return true;
        if (check_edges(poly.exterior, true)) return true;
        for (const auto& h : poly.holes) {
            if (check_edges(h, true)) return true;
        }
    }
    return false;
}

inline bool geomset_intersects_corridor(const ExactGeomSet& gs, const ExactCorridor& c) noexcept {
    if (gs.maxx < c.minx || gs.minx > c.maxx || gs.maxy < c.miny || gs.miny > c.maxy) {
        return false;
    }
    const double ox = c.ox, oy = c.oy;
    const double gminx = gs.minx - ox, gminy = gs.miny - oy;
    const double gmaxx = gs.maxx - ox, gmaxy = gs.maxy - oy;
    for (const auto& blk : c.seg_blocks) {
        if (gmaxx < blk.minx || gminx > blk.maxx || gmaxy < blk.miny || gminy > blk.maxy) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& s = c.seg_obbs[i];
            if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) continue;
            if (geomset_intersects_obb_shifted(gs, s, ox, oy)) return true;
        }
    }
    for (const auto& blk : c.sec_blocks) {
        if (gmaxx < blk.minx || gminx > blk.maxx || gmaxy < blk.miny || gminy > blk.maxy) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& sc = c.join_sectors[i];
            if (gmaxx < sc.minx || gminx > sc.maxx || gmaxy < sc.miny || gminy > sc.maxy) continue;
            if (geomset_intersects_sector_shifted(gs, sc, ox, oy)) return true;
        }
    }
    return false;
}

inline bool geomset_intersects_slice_view(const ExactGeomSet& gs, const CorridorSliceView& v) noexcept {
    if (gs.maxx < v.minx || gs.minx > v.maxx || gs.maxy < v.miny || gs.miny > v.maxy) {
        return false;
    }
    const double ox = v.ox, oy = v.oy;
    const double gminx = gs.minx - ox, gminy = gs.miny - oy;
    const double gmaxx = gs.maxx - ox, gmaxy = gs.maxy - oy;
    for (int i = 0; i < v.n_extra; ++i) {
        const auto& s = v.extra_segs[i];
        if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) continue;
        if (geomset_intersects_obb_shifted(gs, s, ox, oy)) return true;
    }
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        if (gmaxx < sc.minx || gminx > sc.maxx || gmaxy < sc.miny || gminy > sc.maxy) continue;
        if (geomset_intersects_sector_shifted(gs, sc, ox, oy)) return true;
    }
    const PrecomputedPathSegments& pre = *v.base;
    if (v.seg_lo < v.seg_hi) {
        const Py_ssize_t b0 = v.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.seg_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.seg_blocks[b];
            if (gmaxx < blk.minx || gminx > blk.maxx || gmaxy < blk.miny || gminy > blk.maxy) continue;
            const Py_ssize_t k0 = std::max(v.seg_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(v.seg_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (!pre.seg_valid[k]) continue;
                const auto& s = pre.seg_obbs[k];
                if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) continue;
                if (geomset_intersects_obb_shifted(gs, s, ox, oy)) return true;
            }
        }
    }
    if (v.sec_lo < v.sec_hi) {
        const Py_ssize_t b0 = v.sec_lo / kBlockSegs;
        const Py_ssize_t b1 = (v.sec_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.sec_blocks[b];
            if (blk.minx > blk.maxx || gmaxx < blk.minx || gminx > blk.maxx ||
                gmaxy < blk.miny || gminy > blk.maxy) continue;
            const Py_ssize_t k0 = std::max(v.sec_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(v.sec_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (!pre.sector_valid[k]) continue;
                const auto& sc = pre.join_sectors[k];
                if (gmaxx < sc.minx || gminx > sc.maxx || gmaxy < sc.miny || gminy > sc.maxy) continue;
                if (geomset_intersects_sector_shifted(gs, sc, ox, oy)) return true;
            }
        }
    }
    return false;
}

// Exact Euclidean distance between ExactGeomSet and CorridorSliceView bounded by best_ub.
inline double geomset_dist_slice_view(const ExactGeomSet& gs, const CorridorSliceView& v, double best_ub) noexcept {
    const double gb_g[4] = {gs.minx, gs.miny, gs.maxx, gs.maxy};
    const double vb_g[4] = {v.minx, v.miny, v.maxx, v.maxy};
    if (aabb_dist(gb_g, vb_g) >= best_ub) return best_ub;
    const double ox = v.ox, oy = v.oy;
    const double gb[4] = {gs.minx - ox, gs.miny - oy, gs.maxx - ox, gs.maxy - oy};
    double best = best_ub;
    for (int i = 0; i < v.n_extra; ++i) {
        const auto& s = v.extra_segs[i];
        const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
        if (aabb_dist(gb, sb) >= best) continue;
        best = geomset_dist_obb_shifted(gs, s, ox, oy, best);
        if (best == 0.0) return 0.0;
    }
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        const double db[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
        if (aabb_dist(gb, db) >= best) continue;
        best = geomset_dist_sector_shifted(gs, sc, ox, oy, best);
        if (best == 0.0) return 0.0;
    }
    if (v.base != nullptr) {
        const PrecomputedPathSegments& pre = *v.base;
        if (v.seg_lo < v.seg_hi) {
            const Py_ssize_t b0 = v.seg_lo / kBlockSegs;
            const Py_ssize_t b1 = (v.seg_hi - 1) / kBlockSegs;
            for (Py_ssize_t b = b0; b <= b1; ++b) {
                const auto& blk = pre.seg_blocks[b];
                const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
                if (aabb_dist(gb, bb) >= best) continue;
                const Py_ssize_t k0 = std::max(v.seg_lo, blk.seg_start);
                const Py_ssize_t k1 = std::min(v.seg_hi, blk.seg_end);
                for (Py_ssize_t k = k0; k < k1; ++k) {
                    if (!pre.seg_valid[k]) continue;
                    const auto& s = pre.seg_obbs[k];
                    const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
                    if (aabb_dist(gb, sb) >= best) continue;
                    best = geomset_dist_obb_shifted(gs, s, ox, oy, best);
                    if (best == 0.0) return 0.0;
                }
            }
        }
        if (v.sec_lo < v.sec_hi) {
            const Py_ssize_t b0 = v.sec_lo / kBlockSegs;
            const Py_ssize_t b1 = (v.sec_hi - 1) / kBlockSegs;
            for (Py_ssize_t b = b0; b <= b1; ++b) {
                const auto& blk = pre.sec_blocks[b];
                if (blk.minx > blk.maxx) continue;
                const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
                if (aabb_dist(gb, bb) >= best) continue;
                const Py_ssize_t k0 = std::max(v.sec_lo, blk.seg_start);
                const Py_ssize_t k1 = std::min(v.sec_hi, blk.seg_end);
                for (Py_ssize_t k = k0; k < k1; ++k) {
                    if (!pre.sector_valid[k]) continue;
                    const auto& sc = pre.join_sectors[k];
                    const double db[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
                    if (aabb_dist(gb, db) >= best) continue;
                    best = geomset_dist_sector_shifted(gs, sc, ox, oy, best);
                    if (best == 0.0) return 0.0;
                }
            }
        }
    }
    return best;
}

// Check whether an ExactCorridor has NO short segment susceptible to GEOS OffsetCurveBuilder
// SIMPLIFY_FACTOR = 0.01 (len <= 0.01 * hw), ensuring GEOS G <= U holds without vertex dropping.
inline bool corridor_geos_unsimplified(const ExactCorridor& c) noexcept {
    if (c.seg_obbs.size() < 2) return true;
    for (const auto& s : c.seg_obbs) {
        if (2.0 * s.hx <= std::max(1e-9, 0.011 * s.hy)) {
            return false;
        }
    }
    return true;
}

// Check if an ExactCorridor has only near-straight joins (GEOS quad_segs=16 round-join chord sagitta < 1e-7 m)
// and no GEOS SIMPLIFY_FACTOR=0.01 short segments.
inline bool corridor_is_straight(const ExactCorridor& c, double min_cos = 0.9999) noexcept {
    if (!corridor_geos_unsimplified(c)) return false;
    for (const auto& sc : c.join_sectors) {
        if (sc.ax * sc.bx + sc.ay * sc.by < min_cos) {
            return false;
        }
    }
    return true;
}

// Check if all join sectors in an ExactCorridor are gentle (cos >= 0.9801).
inline bool corridor_is_gentle(const ExactCorridor& c, double min_cos = 0.9801) noexcept {
    for (const auto& sc : c.join_sectors) {
        if (sc.ax * sc.bx + sc.ay * sc.by < min_cos) {
            return false;
        }
    }
    return true;
}

// Verify S <= G <= U for an ExactCorridor (no GEOS SIMPLIFY_FACTOR=0.01 vertex dropping, no
// quad_segs=16 concave-chord overhang, and no flat-endcap overhang).
inline bool corridor_endcap_safe(const ExactCorridor& c) noexcept {
    if (!corridor_is_gentle(c)) return false;
    const size_t nseg = c.seg_obbs.size();
    if (nseg < 2) return true;
    // Check GEOS SIMPLIFY_FACTOR=0.01 short segments and concave-chord overhang on every segment.
    double prev_tan = 0.0;
    for (size_t k = 0; k < nseg; ++k) {
        const auto& sk = c.seg_obbs[k];
        const double len = 2.0 * sk.hx;
        if (len <= std::max(1e-9, 0.011 * sk.hy)) return false;
        double next_tan = 0.0;
        if (k + 1 < nseg) {
            const auto& sn = c.seg_obbs[k + 1];
            const double dot_u = std::clamp(sk.ux * sn.ux + sk.uy * sn.uy, -1.0, 1.0);
            if (dot_u < 0.9801) return false;
            next_tan = std::sqrt(std::max(0.0, (1.0 - dot_u) / (1.0 + dot_u)));
        }
        if (len <= sk.hy * (prev_tan + next_tan) * 1.05 + 1e-4) return false;
        prev_tan = next_tan;
    }
    const auto& s0 = c.seg_obbs[0];
    const auto& sl = c.seg_obbs[nseg - 1];
    if (s0.hx <= 5e-10 || sl.hx <= 5e-10) return false;
    const double hw0 = s0.hy;
    const double p0x = s0.cx - s0.hx * s0.ux;
    const double p0y = s0.cy - s0.hx * s0.uy;
    double cum_s = 2.0 * s0.hx;
    for (size_t k = 1; k < nseg; ++k) {
        const auto& sk = c.seg_obbs[k];
        const double dot_u = s0.ux * sk.ux + s0.uy * sk.uy;
        if (dot_u <= 0.0) return false;
        const double sin_a = std::fabs(s0.ux * sk.uy - s0.uy * sk.ux);
        const double dmin = (sk.cx - p0x) * s0.ux + (sk.cy - p0y) * s0.uy - sk.hx * dot_u - sk.hy * sin_a;
        if (dmin <= (sin_a > 1e-12 ? 1e-4 : -1e-9)) return false;
        if (cum_s > 4.0 * hw0) break;
        cum_s += 2.0 * sk.hx;
    }
    const double hwl = sl.hy;
    const double pmx = sl.cx + sl.hx * sl.ux;
    const double pmy = sl.cy + sl.hx * sl.uy;
    double cum_e = 2.0 * sl.hx;
    for (size_t step = 1; step < nseg; ++step) {
        const auto& sk = c.seg_obbs[nseg - 1 - step];
        const double dot_u = sl.ux * sk.ux + sl.uy * sk.uy;
        if (dot_u <= 0.0) return false;
        const double sin_a = std::fabs(sl.ux * sk.uy - sl.uy * sk.ux);
        const double dmax = (sk.cx - pmx) * sl.ux + (sk.cy - pmy) * sl.uy + sk.hx * dot_u + sk.hy * sin_a;
        if (dmax >= (sin_a > 1e-12 ? -1e-4 : 1e-9)) return false;
        if (cum_e > 4.0 * hwl) break;
        cum_e += 2.0 * sk.hx;
    }
    return true;
}

// O(log S) check whether all join sectors in CorridorSliceView are gentle (cos >= 0.9801).
inline bool slice_view_is_gentle(const CorridorSliceView& v) noexcept {
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        if (sc.ax * sc.bx + sc.ay * sc.by < 0.9801) return false;
    }
    if (v.base != nullptr && v.sec_lo < v.sec_hi && !v.base->sharp_secs.empty()) {
        const auto& ss = v.base->sharp_secs;
        auto it = std::lower_bound(ss.begin(), ss.end(), v.sec_lo);
        if (it != ss.end() && *it < v.sec_hi) return false;
    }
    return true;
}

// O(log S) check that no segment in CorridorSliceView triggers GEOS SIMPLIFY_FACTOR=0.01 (len <= 0.011 * hw).
inline bool slice_view_geos_unsimplified(const CorridorSliceView& v) noexcept {
    const bool has_mid = (v.base != nullptr && v.seg_lo < v.seg_hi);
    if (!has_mid) {
        if (v.n_extra < 2) return true;
    } else if (v.n_extra == 0 && v.seg_lo + 1 == v.seg_hi) {
        return true;
    }
    for (int i = 0; i < v.n_extra; ++i) {
        const auto& s = v.extra_segs[i];
        if (2.0 * s.hx <= std::max(1e-9, 0.011 * s.hy)) return false;
    }
    if (has_mid && !v.base->geos_simp_segs.empty()) {
        const auto& gs = v.base->geos_simp_segs;
        auto it = std::lower_bound(gs.begin(), gs.end(), v.seg_lo);
        if (it != gs.end() && *it < v.seg_hi) return false;
    }
    return true;
}

// Verify S <= G <= U for a build_tail_flat CorridorSliceView (no GEOS SIMPLIFY_FACTOR=0.01 vertex
// dropping, no quad_segs=16 concave-chord overhang, and no flat-endcap overhang).
inline bool slice_view_endcap_safe(const CorridorSliceView& v) noexcept {
    if (v.n_extra > 1) return false;
    if (!slice_view_is_gentle(v)) return false;
    const bool has_mid = (v.base != nullptr && v.seg_lo < v.seg_hi);
    if (!has_mid) return true;  // 0 or 1 segment
    if (v.n_extra == 0 && v.seg_lo + 1 == v.seg_hi) return true;  // 1 segment
    if (!slice_view_geos_unsimplified(v)) return false;
    const auto& pre = *v.base;
    if (!pre.chord_overhang_segs.empty()) {
        const auto& co = pre.chord_overhang_segs;
        auto it = std::lower_bound(co.begin(), co.end(), v.seg_lo);
        if (it != co.end() && *it < v.seg_hi) return false;
    }
    if (v.n_extra == 1) {
        // Also check the dynamic leading stub extra_segs[0] against its join with pre.seg_obbs[seg_lo].
        Py_ssize_t first_k = v.seg_lo;
        while (first_k < v.seg_hi && !pre.seg_valid[static_cast<size_t>(first_k)]) ++first_k;
        if (first_k < v.seg_hi) {
            const auto& e0 = v.extra_segs[0];
            const auto& s1 = pre.seg_obbs[static_cast<size_t>(first_k)];
            const double dot_u = std::clamp(e0.ux * s1.ux + e0.uy * s1.uy, -1.0, 1.0);
            if (dot_u < 0.9801) return false;
            const double t_half = std::sqrt(std::max(0.0, (1.0 - dot_u) / (1.0 + dot_u)));
            if (2.0 * e0.hx <= e0.hy * t_half * 1.05 + 1e-4) return false;
        }
    }
    const OBB2D& s0 = (v.n_extra == 1) ? v.extra_segs[0] : pre.seg_obbs[v.seg_lo];
    const OBB2D& sl = pre.seg_obbs[v.seg_hi - 1];
    if (s0.hx <= 5e-10 || sl.hx <= 5e-10) return false;

    const double hw0 = s0.hy;
    const double p0x = s0.cx - s0.hx * s0.ux;
    const double p0y = s0.cy - s0.hx * s0.uy;
    double cum_s = 2.0 * s0.hx;
    const Py_ssize_t k_start = (v.n_extra == 1) ? v.seg_lo : (v.seg_lo + 1);
    for (Py_ssize_t k = k_start; k < v.seg_hi; ++k) {
        if (!pre.seg_valid[static_cast<size_t>(k)]) continue;
        const auto& sk = pre.seg_obbs[static_cast<size_t>(k)];
        const double dot_u = s0.ux * sk.ux + s0.uy * sk.uy;
        if (dot_u <= 0.0) return false;
        const double sin_a = std::fabs(s0.ux * sk.uy - s0.uy * sk.ux);
        const double dmin = (sk.cx - p0x) * s0.ux + (sk.cy - p0y) * s0.uy - sk.hx * dot_u - sk.hy * sin_a;
        if (dmin <= (sin_a > 1e-12 ? 1e-4 : -1e-9)) return false;
        if (cum_s > 4.0 * hw0) break;
        cum_s += 2.0 * sk.hx;
    }

    const double hwl = sl.hy;
    const double pmx = sl.cx + sl.hx * sl.ux;
    const double pmy = sl.cy + sl.hx * sl.uy;
    double cum_e = 2.0 * sl.hx;
    auto check_end_seg = [&](const OBB2D& sk) noexcept -> bool {
        const double dot_u = sl.ux * sk.ux + sl.uy * sk.uy;
        if (dot_u <= 0.0) return false;
        const double sin_a = std::fabs(sl.ux * sk.uy - sl.uy * sk.ux);
        const double dmax = (sk.cx - pmx) * sl.ux + (sk.cy - pmy) * sl.uy + sk.hx * dot_u + sk.hy * sin_a;
        return dmax < (sin_a > 1e-12 ? -1e-4 : 1e-9);
    };
    for (Py_ssize_t k = v.seg_hi - 2; k >= v.seg_lo; --k) {
        if (!pre.seg_valid[static_cast<size_t>(k)]) continue;
        const auto& sk = pre.seg_obbs[static_cast<size_t>(k)];
        if (!check_end_seg(sk)) return false;
        if (cum_e > 4.0 * hwl) break;
        cum_e += 2.0 * sk.hx;
    }
    if (cum_e <= 4.0 * hwl && v.n_extra == 1) {
        if (!check_end_seg(v.extra_segs[0])) return false;
    }
    return true;
}

// Verify S <= G <= U at all joins and both flat endcaps of a raw polyline pts[0..m-1] buffered with half-width hw.
inline bool polyline_endcap_safe(const double* pts, Py_ssize_t m, double hw) noexcept {
    if (m < 2 || hw <= 0.0) return true;
    const double simp_len_thresh = std::max(1e-9, 0.011 * hw);
    bool has_s0 = false;
    double p0x = 0.0, p0y = 0.0, u0x = 0.0, u0y = 0.0;
    double prev_ux = 0.0, prev_uy = 0.0;
    double prev_len = 0.0, prev_tan_in = 0.0;
    double cum_s = 0.0;
    bool checking_s = true;
    Py_ssize_t valid_cnt = 0;
    Py_ssize_t last_j = -1;
    double pmx = 0.0, pmy = 0.0, ulx = 0.0, uly = 0.0, last_len = 0.0;

    for (Py_ssize_t j = 0; j < m - 1; ++j) {
        const double ax = pts[2 * j], ay = pts[2 * j + 1];
        const double bx = pts[2 * j + 2], by = pts[2 * j + 3];
        const double dx = bx - ax, dy = by - ay;
        const double len2 = dx * dx + dy * dy;
        if (dx == 0.0 && dy == 0.0) continue;
        if (len2 <= 1e-18) return false;
        const double len = std::sqrt(len2);
        const double ux = dx / len, uy = dy / len;
        if (has_s0) {
            // Multi-segment polyline: guard against GEOS SIMPLIFY_FACTOR=0.01 on both previous and current segments.
            if (prev_len <= simp_len_thresh || len <= simp_len_thresh) return false;
            const double c_join = std::clamp(prev_ux * ux + prev_uy * uy, -1.0, 1.0);
            if (c_join < 0.9801) return false;
            const double t_half = std::sqrt(std::max(0.0, (1.0 - c_join) / (1.0 + c_join)));
            if (prev_len <= hw * (prev_tan_in + t_half) * 1.05 + 1e-4) return false;
            prev_tan_in = t_half;
            if (checking_s) {
                const double dot_u = u0x * ux + u0y * uy;
                if (dot_u <= 0.0) return false;
                const double sin_a = std::fabs(u0x * uy - u0y * ux);
                const double cx = 0.5 * (ax + bx), cy = 0.5 * (ay + by);
                const double dmin = (cx - p0x) * u0x + (cy - p0y) * u0y - 0.5 * len * dot_u - hw * sin_a;
                if (dmin <= (sin_a > 1e-12 ? 1e-4 : -1e-9)) return false;
                if (cum_s > 4.0 * hw) {
                    checking_s = false;
                } else {
                    cum_s += len;
                }
            }
        } else {
            has_s0 = true;
            p0x = ax; p0y = ay;
            u0x = ux; u0y = uy;
            cum_s = len;
            prev_tan_in = 0.0;
        }
        prev_ux = ux; prev_uy = uy;
        prev_len = len;
        last_j = j;
        pmx = bx; pmy = by;
        ulx = ux; uly = uy;
        last_len = len;
        ++valid_cnt;
    }
    if (valid_cnt < 2) return true;
    if (last_len <= hw * prev_tan_in * 1.05 + 1e-4) return false;

    double cum_e = last_len;
    for (Py_ssize_t j = last_j - 1; j >= 0; --j) {
        const double ax = pts[2 * j], ay = pts[2 * j + 1];
        const double bx = pts[2 * j + 2], by = pts[2 * j + 3];
        const double dx = bx - ax, dy = by - ay;
        const double len2 = dx * dx + dy * dy;
        if (len2 <= 0.0) continue;
        const double len = std::sqrt(len2);
        const double ux = dx / len, uy = dy / len;
        const double dot_u = ulx * ux + uly * uy;
        if (dot_u <= 0.0) return false;
        const double sin_a = std::fabs(ulx * uy - uly * ux);
        const double cx = 0.5 * (ax + bx), cy = 0.5 * (ay + by);
        const double dmax = (cx - pmx) * ulx + (cy - pmy) * uly + 0.5 * len * dot_u + hw * sin_a;
        if (dmax >= (sin_a > 1e-12 ? -1e-4 : 1e-9)) return false;
        if (cum_e > 4.0 * hw) break;
        cum_e += len;
    }
    return true;
}

// Check if all corridor join sectors overlapping candidate AABB [cminx..cmaxy] (padded) are gentle (cos >= 0.9801).
inline bool slice_view_local_gentle(
    const CorridorSliceView& v,
    double cminx, double cminy, double cmaxx, double cmaxy,
    double pad = 1e-3) noexcept {
    const double ox = v.ox, oy = v.oy;
    const double lx0 = cminx - ox - pad;
    const double ly0 = cminy - oy - pad;
    const double lx1 = cmaxx - ox + pad;
    const double ly1 = cmaxy - oy + pad;
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        if (sc.maxx < lx0 || sc.minx > lx1 || sc.maxy < ly0 || sc.miny > ly1) continue;
        if (sc.ax * sc.bx + sc.ay * sc.by < 0.9801) return false;
    }
    if (v.base != nullptr && v.sec_lo < v.sec_hi && !v.base->sharp_secs.empty()) {
        const auto& pre = *v.base;
        const auto& ss = pre.sharp_secs;
        auto it = std::lower_bound(ss.begin(), ss.end(), v.sec_lo);
        for (; it != ss.end() && *it < v.sec_hi; ++it) {
            const auto& sc = pre.join_sectors[*it];
            if (sc.maxx < lx0 || sc.minx > lx1 || sc.maxy < ly0 || sc.miny > ly1) continue;
            return false;
        }
    }
    return true;
}

static constexpr const char* kExactGeomPathHitsName = "nuplan_fast.ExactGeomPathHits";

// Precomputed ExactGeomSet + sorted segment/sector hit indices against a fixed PrecomputedPathSegments.
// Turns repeated IDMPlanner red-light corridor checks (149 steps * 16 rollout steps * K red lights)
// from O(S * E) into O(log H) binary search (~5 ns) while preserving 100% bit-exact results.
struct ExactGeomPathHits {
    ExactGeomSet gs;
    const PrecomputedPathSegments* pre_ptr{nullptr};
    PyObject* pre_cap_keepalive{nullptr};
    std::vector<Py_ssize_t> hit_segs;
    std::vector<Py_ssize_t> hit_secs;
};

inline void destroy_exact_geom_path_hits_capsule(PyObject* cap) {
    auto* ptr = static_cast<ExactGeomPathHits*>(PyCapsule_GetPointer(cap, kExactGeomPathHitsName));
    if (ptr) {
        if (ptr->pre_cap_keepalive != nullptr && Py_IsInitialized()
#if PY_VERSION_HEX >= 0x030D0000
            && !Py_IsFinalizing()
#else
            && !_Py_IsFinalizing()
#endif
        ) {
            Py_DECREF(ptr->pre_cap_keepalive);
        }
        ptr->pre_cap_keepalive = nullptr;
        delete ptr;
    }
}

inline bool geom_path_hits_intersects_slice_view(
    const ExactGeomPathHits& h, const CorridorSliceView& v) noexcept {
    const ExactGeomSet& gs = h.gs;
    if (gs.maxx < v.minx || gs.minx > v.maxx || gs.maxy < v.miny || gs.miny > v.maxy) {
        return false;
    }
    const double ox = v.ox, oy = v.oy;
    const double gminx = gs.minx - ox, gminy = gs.miny - oy;
    const double gmaxx = gs.maxx - ox, gmaxy = gs.maxy - oy;
    for (int i = 0; i < v.n_extra; ++i) {
        const auto& s = v.extra_segs[i];
        if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) continue;
        if (geomset_intersects_obb_shifted(gs, s, ox, oy)) return true;
    }
    for (int i = 0; i < v.n_extra_sec; ++i) {
        const auto& sc = v.extra_sectors[i];
        if (gmaxx < sc.minx || gminx > sc.maxx || gmaxy < sc.miny || gminy > sc.maxy) continue;
        if (geomset_intersects_sector_shifted(gs, sc, ox, oy)) return true;
    }
    if (v.seg_lo < v.seg_hi && !h.hit_segs.empty()) {
        auto it = std::lower_bound(h.hit_segs.begin(), h.hit_segs.end(), v.seg_lo);
        if (it != h.hit_segs.end() && *it < v.seg_hi) {
            return true;
        }
    }
    if (v.sec_lo < v.sec_hi && !h.hit_secs.empty()) {
        auto it = std::lower_bound(h.hit_secs.begin(), h.hit_secs.end(), v.sec_lo);
        if (it != h.hit_secs.end() && *it < v.sec_hi) {
            return true;
        }
    }
    return false;
}

inline double geomset_dist_corridor(const ExactGeomSet& gs, const ExactCorridor& c, double best_ub) noexcept {
    const double gb_g[4] = {gs.minx, gs.miny, gs.maxx, gs.maxy};
    const double cb_g[4] = {c.minx, c.miny, c.maxx, c.maxy};
    if (aabb_dist(gb_g, cb_g) >= best_ub) return best_ub;
    const double ox = c.ox, oy = c.oy;
    const double gb[4] = {gs.minx - ox, gs.miny - oy, gs.maxx - ox, gs.maxy - oy};
    double best = best_ub;
    for (const auto& blk : c.seg_blocks) {
        const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
        if (aabb_dist(gb, bb) >= best) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& s = c.seg_obbs[i];
            const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
            if (aabb_dist(gb, sb) >= best) continue;
            best = geomset_dist_obb_shifted(gs, s, ox, oy, best);
            if (best == 0.0) return 0.0;
        }
    }
    for (const auto& blk : c.sec_blocks) {
        const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
        if (aabb_dist(gb, bb) >= best) continue;
        for (Py_ssize_t i = blk.seg_start; i < blk.seg_end; ++i) {
            const auto& sc = c.join_sectors[i];
            const double db[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
            if (aabb_dist(gb, db) >= best) continue;
            best = geomset_dist_sector_shifted(gs, sc, ox, oy, best);
            if (best == 0.0) return 0.0;
        }
    }
    return best;
}

// Pure C++20 local-origin exact Euclidean distance between two ExactGeomSets (no GEOS required).
inline double geomset_dist_geomset(const ExactGeomSet& a, const ExactGeomSet& b, double best_ub) noexcept {
    if (a.maxx < a.minx || b.maxx < b.minx) return std::numeric_limits<double>::infinity();
    const double ab[4] = {a.minx, a.miny, a.maxx, a.maxy};
    const double bb[4] = {b.minx, b.miny, b.maxx, b.maxy};
    if (aabb_dist(ab, bb) >= best_ub) return best_ub;

    const double ox = a.minx, oy = a.miny;
    struct Seg4 { double x0, y0, x1, y1; };
    thread_local std::vector<std::pair<double, double>> a_pts, b_pts;
    thread_local std::vector<Seg4> a_segs, b_segs;
    a_pts.clear(); b_pts.clear();
    a_segs.clear(); b_segs.clear();

    auto collect = [&](const ExactGeomSet& g, std::vector<std::pair<double, double>>& pts, std::vector<Seg4>& segs) {
        for (const auto& p : g.points) pts.emplace_back(p.first - ox, p.second - oy);
        for (const auto& ls : g.linestrings) {
            const size_t n = ls.xy.size() / 2;
            if (n == 1) {
                pts.emplace_back(ls.xy[0] - ox, ls.xy[1] - oy);
            } else {
                for (size_t i = 0; i + 1 < n; ++i) {
                    segs.push_back({ls.xy[2 * i] - ox, ls.xy[2 * i + 1] - oy,
                                    ls.xy[2 * (i + 1)] - ox, ls.xy[2 * (i + 1) + 1] - oy});
                }
            }
        }
        for (const auto& poly : g.polygons) {
            auto add_ring = [&](const RingXY& ring) {
                const size_t n = ring.xy.size() / 2;
                for (size_t i = 0; i < n; ++i) {
                    const size_t j = (i + 1) % n;
                    segs.push_back({ring.xy[2 * i] - ox, ring.xy[2 * i + 1] - oy,
                                    ring.xy[2 * j] - ox, ring.xy[2 * j + 1] - oy});
                }
            };
            add_ring(poly.exterior);
            for (const auto& h : poly.holes) add_ring(h);
        }
    };
    collect(a, a_pts, a_segs);
    collect(b, b_pts, b_segs);

    for (const auto& poly : b.polygons) {
        for (const auto& p : a_pts) {
            if (point_in_polygon_exact_shifted(p.first, p.second, poly, ox, oy)) return 0.0;
        }
        for (const auto& s : a_segs) {
            if (point_in_polygon_exact_shifted(s.x0, s.y0, poly, ox, oy)) return 0.0;
        }
    }
    for (const auto& poly : a.polygons) {
        for (const auto& p : b_pts) {
            if (point_in_polygon_exact_shifted(p.first, p.second, poly, ox, oy)) return 0.0;
        }
        for (const auto& s : b_segs) {
            if (point_in_polygon_exact_shifted(s.x0, s.y0, poly, ox, oy)) return 0.0;
        }
    }

    double best2 = std::isfinite(best_ub) ? (best_ub * best_ub) : std::numeric_limits<double>::infinity();
    for (const auto& pa : a_pts) {
        for (const auto& pb : b_pts) {
            const double dx = pa.first - pb.first, dy = pa.second - pb.second;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best2) best2 = d2;
        }
        for (const auto& sb : b_segs) {
            const double d2 = point_to_segment_dist_sq(pa.first, pa.second, sb.x0, sb.y0, sb.x1, sb.y1);
            if (d2 < best2) best2 = d2;
        }
    }
    for (const auto& pb : b_pts) {
        for (const auto& sa : a_segs) {
            const double d2 = point_to_segment_dist_sq(pb.first, pb.second, sa.x0, sa.y0, sa.x1, sa.y1);
            if (d2 < best2) best2 = d2;
        }
    }
    for (const auto& sa : a_segs) {
        for (const auto& sb : b_segs) {
            const double d2 = segment_to_segment_dist_sq(sa.x0, sa.y0, sa.x1, sa.y1, sb.x0, sb.y0, sb.x1, sb.y1);
            if (d2 < best2) {
                best2 = d2;
                if (best2 == 0.0) return 0.0;
            }
        }
    }
    const double d = std::sqrt(best2);
    return d < best_ub ? d : best_ub;
}

// Helper: extract ExactGeomSet for a kind==2 Shapely PyObject using GEOS bridge (or fallback)
inline bool extract_py_geom_exact(PyObject* geom_py, ExactGeomSet& out) noexcept {
    out.clear();
    if (!geom_py || geom_py == Py_None) return false;
    if (ensure_geos_bridge() && g_geos.geom_type_id) {
        void* ctx = g_geos.py_init_ctx();
        void* raw_g = nullptr;
        if (ctx && g_geos.py_get_geom(geom_py, &raw_g) && raw_g) {
            return extract_geos_exact(ctx, raw_g, out);
        }
    }
    return false;
}



static constexpr const char* kExactCorrCacheName = "nuplan._fast.exact_corr_cache";

struct CachedSlotCorridor {
    std::array<uint64_t, 9> stamp{};
    uint64_t poly_h1{0};
    uint64_t poly_h2{0};
    Py_ssize_t poly_n{0};
    uint64_t poly_ehw_bits{0};
    ExactCorridor corr;
    ExactGeomSet gs;
    void* gs_geos_ptr{nullptr};
    // Lazy pure-C++ GEOS projected footprint cache for algo_exact IDM agents (zero Python allocs).
    std::vector<double> fp_abs_pts;
    double fp_px{0.0};
    double fp_py{0.0};
    double fp_ph{0.0};
    double fp_w{0.0};
    double fp_l{0.0};
    double fp_env[4]{0.0, 0.0, 0.0, 0.0};
    void* geos_fp{nullptr};
    bool has_fp_spec{false};
    bool has_fp_env{false};
    bool valid{false};
    bool has_corr{false};
    bool has_gs{false};
    bool from_poly{false};

    void clear_geos() noexcept {
        if (geos_fp != nullptr) {
            if (g_geos.state == 1 && g_geos.geom_destroy != nullptr && g_geos.py_init_ctx != nullptr) {
                void* ctx = g_geos.py_init_ctx();
                if (ctx != nullptr) {
                    g_geos.geom_destroy(ctx, geos_fp);
                }
            }
            geos_fp = nullptr;
        }
    }

    CachedSlotCorridor() = default;
    CachedSlotCorridor(const CachedSlotCorridor&) = delete;
    CachedSlotCorridor& operator=(const CachedSlotCorridor&) = delete;
    CachedSlotCorridor(CachedSlotCorridor&& o) noexcept
        : stamp(o.stamp),
          poly_h1(o.poly_h1),
          poly_h2(o.poly_h2),
          poly_n(o.poly_n),
          poly_ehw_bits(o.poly_ehw_bits),
          corr(std::move(o.corr)),
          gs(std::move(o.gs)),
          gs_geos_ptr(o.gs_geos_ptr),
          fp_abs_pts(std::move(o.fp_abs_pts)),
          fp_px(o.fp_px),
          fp_py(o.fp_py),
          fp_ph(o.fp_ph),
          fp_w(o.fp_w),
          fp_l(o.fp_l),
          fp_env{o.fp_env[0], o.fp_env[1], o.fp_env[2], o.fp_env[3]},
          geos_fp(o.geos_fp),
          has_fp_spec(o.has_fp_spec),
          has_fp_env(o.has_fp_env),
          valid(o.valid),
          has_corr(o.has_corr),
          has_gs(o.has_gs),
          from_poly(o.from_poly) {
        o.geos_fp = nullptr;
        o.gs_geos_ptr = nullptr;
        o.has_gs = false;
    }
    CachedSlotCorridor& operator=(CachedSlotCorridor&& o) noexcept {
        if (this != &o) {
            clear_geos();
            stamp = o.stamp;
            poly_h1 = o.poly_h1;
            poly_h2 = o.poly_h2;
            poly_n = o.poly_n;
            poly_ehw_bits = o.poly_ehw_bits;
            corr = std::move(o.corr);
            gs = std::move(o.gs);
            gs_geos_ptr = o.gs_geos_ptr;
            fp_abs_pts = std::move(o.fp_abs_pts);
            fp_px = o.fp_px;
            fp_py = o.fp_py;
            fp_ph = o.fp_ph;
            fp_w = o.fp_w;
            fp_l = o.fp_l;
            for (int k = 0; k < 4; ++k) fp_env[k] = o.fp_env[k];
            geos_fp = o.geos_fp;
            has_fp_spec = o.has_fp_spec;
            has_fp_env = o.has_fp_env;
            valid = o.valid;
            has_corr = o.has_corr;
            has_gs = o.has_gs;
            from_poly = o.from_poly;
            o.geos_fp = nullptr;
            o.gs_geos_ptr = nullptr;
            o.has_gs = false;
        }
        return *this;
    }
    ~CachedSlotCorridor() noexcept {
        clear_geos();
    }
};

struct ExactCorridorCache {
    std::vector<CachedSlotCorridor> slots;
};

inline void destroy_exact_corr_cache_capsule(PyObject* cap) {
    auto* c = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(cap, kExactCorrCacheName));
    delete c;
}

inline void hash_polyline_128(
    const double* pts, Py_ssize_t n_pts, double ehw, uint64_t& h1, uint64_t& h2) noexcept {
    // Dual independent 64-bit mixing hashes over all vertex coordinates + half-width (zero AABB collision).
    uint64_t a = 14695981039346656037ULL ^ static_cast<uint64_t>(n_pts);
    uint64_t b = 0x9e3779b97f4a7c15ULL ^ std::bit_cast<uint64_t>(ehw);
    const Py_ssize_t total = 2 * n_pts;
    for (Py_ssize_t i = 0; i < total; ++i) {
        const uint64_t w = std::bit_cast<uint64_t>(pts[i]);
        a = std::rotl(a ^ w, 17) * 1099511628211ULL;
        b = std::rotl(b ^ (w + 0x9e3779b97f4a7c15ULL), 23) * 0xbf58476d1ce4e5b9ULL;
    }
    h1 = a ^ (a >> 33);
    h2 = b ^ (b >> 31);
}

[[nodiscard]] inline std::array<uint64_t, 9> make_slot_stamp(
    Py_ssize_t idx,
    const double* aabbs,
    const double* cx_arr,
    const double* cy_arr,
    const double* ux_arr,
    const double* uy_arr,
    const double* ehw_arr) noexcept {
    const double* b = aabbs + 4 * idx;
    return {
        std::bit_cast<uint64_t>(cx_arr[idx]),
        std::bit_cast<uint64_t>(cy_arr[idx]),
        std::bit_cast<uint64_t>(ux_arr[idx]),
        std::bit_cast<uint64_t>(uy_arr[idx]),
        std::bit_cast<uint64_t>(ehw_arr[idx]),
        std::bit_cast<uint64_t>(b[0]),
        std::bit_cast<uint64_t>(b[1]),
        std::bit_cast<uint64_t>(b[2]),
        std::bit_cast<uint64_t>(b[3]),
    };
}

// Resolve kind==1 slot's ExactCorridor via O(1) self-validating C++20 ExactCorridorCache
// (uses full 128-bit polyline coordinate content hash whenever polylines_list[idx] is present).
inline const ExactCorridor* resolve_slot_corridor(
    Py_ssize_t idx,
    const double* aabbs,
    const double* cx_arr,
    const double* cy_arr,
    const double* ux_arr,
    const double* uy_arr,
    const double* ehw_arr,
    PyObject* polylines_list,
    ExactCorridorCache* corr_cache,
    ExactCorridor& scratch_corr,
    PyObject* lazy_spec_list = nullptr) noexcept {
    PyObject* p_obj = PyList_GET_ITEM(polylines_list, idx);
    if (corr_cache != nullptr) [[likely]] {
        if (p_obj && p_obj != Py_None) {
            ScopedBuffer pb;
            if (!pb.acquire(p_obj) || pb.view.shape[0] < 2) {
                return nullptr;
            }
            const auto* pts = static_cast<const double*>(pb.view.buf);
            const Py_ssize_t n_pts = pb.view.shape[0];
            const double ehw = ehw_arr[idx];
            const uint64_t ehw_bits = std::bit_cast<uint64_t>(ehw);
            uint64_t h1 = 0, h2 = 0;
            hash_polyline_128(pts, n_pts, ehw, h1, h2);
            if (static_cast<size_t>(idx) < corr_cache->slots.size()) {
                const auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
                if (entry.valid && entry.from_poly &&
                    entry.poly_n == n_pts && entry.poly_ehw_bits == ehw_bits &&
                    entry.poly_h1 == h1 && entry.poly_h2 == h2) [[likely]] {
                    return entry.has_corr ? &entry.corr : nullptr;
                }
            }
            if (static_cast<size_t>(idx) >= corr_cache->slots.size()) {
                corr_cache->slots.resize(static_cast<size_t>(idx) + 16);
            }
            auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
            entry.corr.build(pts, n_pts, ehw, false);
            entry.has_corr = !entry.corr.seg_obbs.empty();
            entry.has_gs = false;
            entry.gs_geos_ptr = nullptr;
            entry.poly_h1 = h1;
            entry.poly_h2 = h2;
            entry.poly_n = n_pts;
            entry.poly_ehw_bits = ehw_bits;
            entry.from_poly = true;
            entry.valid = true;
            return entry.has_corr ? &entry.corr : nullptr;
        }
        // polylines_list[idx] is None: batch exact propagator stores prebuilt corridor directly in corr_cache.
        if (static_cast<size_t>(idx) < corr_cache->slots.size()) {
            const auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
            if (entry.valid && !entry.from_poly) {
                const auto st = make_slot_stamp(idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
                if (entry.stamp == st) [[likely]] {
                    return entry.has_corr ? &entry.corr : nullptr;
                }
            }
        }
    }
    if (p_obj && p_obj != Py_None) {
        ScopedBuffer pb;
        if (pb.acquire(p_obj) && pb.view.shape[0] >= 2) {
            scratch_corr.build(static_cast<const double*>(pb.view.buf), pb.view.shape[0], ehw_arr[idx], false);
            return !scratch_corr.seg_obbs.empty() ? &scratch_corr : nullptr;
        }
    }
    // Fallback if polylines_list[idx] was cleared by batch/exact upsert and corr_cache was not supplied / missed.
    if (lazy_spec_list != nullptr && PyList_Check(lazy_spec_list) && idx < PyList_GET_SIZE(lazy_spec_list)) {
        PyObject* spec = PyList_GET_ITEM(lazy_spec_list, idx);
        if (spec != nullptr && PyTuple_Check(spec) && PyTuple_GET_SIZE(spec) >= 2) {
            PyObject* tag = PyTuple_GET_ITEM(spec, 0);
            if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_path_range") == 0 &&
                PyTuple_GET_SIZE(spec) >= 6) {
                ScopedBuffer prog_b, xy_b;
                if (prog_b.acquire(PyTuple_GET_ITEM(spec, 1)) && xy_b.acquire(PyTuple_GET_ITEM(spec, 2)) &&
                    prog_b.view.shape[0] >= 2) {
                    const double sp = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 3));
                    const double ep = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 4));
                    const double hw_s = std::fabs(PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 5)));
                    if (!PyErr_Occurred()) {
                        const auto* prog = static_cast<const double*>(prog_b.view.buf);
                        const auto* xy = static_cast<const double*>(xy_b.view.buf);
                        const Py_ssize_t pn = prog_b.view.shape[0];
                        const double ox = xy[0], oy = xy[1];
                        thread_local std::vector<double> tl_pts;
                        Py_ssize_t pm = 0;
                        slice_path_range_rel_tl(prog, xy, pn, sp, ep, ox, oy, tl_pts, pm);
                        if (corr_cache != nullptr) {
                            if (static_cast<size_t>(idx) >= corr_cache->slots.size()) {
                                corr_cache->slots.resize(static_cast<size_t>(idx) + 16);
                            }
                            auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
                            entry.corr.build_rel(tl_pts.data(), pm, ox, oy, hw_s, false);
                            entry.has_corr = !entry.corr.seg_obbs.empty();
                            entry.stamp = make_slot_stamp(idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
                            entry.from_poly = false;
                            entry.valid = true;
                            return entry.has_corr ? &entry.corr : nullptr;
                        }
                        scratch_corr.build_rel(tl_pts.data(), pm, ox, oy, hw_s, false);
                        return !scratch_corr.seg_obbs.empty() ? &scratch_corr : nullptr;
                    }
                    PyErr_Clear();
                } else {
                    PyErr_Clear();
                }
            } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_corridor_rel") == 0 &&
                       PyTuple_GET_SIZE(spec) >= 6) {
                const double ox = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 1));
                const double oy = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 2));
                const double hw_s = std::fabs(PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 4)));
                const int sq = PyObject_IsTrue(PyTuple_GET_ITEM(spec, 5));
                ScopedBuffer pr_b;
                if (!PyErr_Occurred() && sq >= 0 && pr_b.acquire(PyTuple_GET_ITEM(spec, 3)) &&
                    pr_b.view.ndim == 2 && pr_b.view.shape[0] >= 2 && pr_b.view.shape[1] == 2) {
                    const auto* pr = static_cast<const double*>(pr_b.view.buf);
                    const Py_ssize_t pm = pr_b.view.shape[0];
                    if (corr_cache != nullptr) {
                        if (static_cast<size_t>(idx) >= corr_cache->slots.size()) {
                            corr_cache->slots.resize(static_cast<size_t>(idx) + 16);
                        }
                        auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
                        entry.corr.build_rel(pr, pm, ox, oy, hw_s, sq != 0);
                        entry.has_corr = !entry.corr.seg_obbs.empty();
                        entry.stamp = make_slot_stamp(idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
                        entry.from_poly = false;
                        entry.valid = true;
                        return entry.has_corr ? &entry.corr : nullptr;
                    }
                    scratch_corr.build_rel(pr, pm, ox, oy, hw_s, sq != 0);
                    return !scratch_corr.seg_obbs.empty() ? &scratch_corr : nullptr;
                }
                PyErr_Clear();
            } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "idm_agent") == 0) {
                PyObject* agent_obj = PyTuple_GET_ITEM(spec, 1);
                PyObject* spec_res = PyObject_CallMethod(agent_obj, "_fast_get_projected_footprint_spec", nullptr);
                if (spec_res != nullptr) {
                    const ExactCorridor* ret = nullptr;
                    if (PyTuple_Check(spec_res) && PyTuple_GET_SIZE(spec_res) >= 1) {
                        PyObject* pts_obj = PyTuple_GET_ITEM(spec_res, 0);
                        ScopedBuffer pb;
                        if (pb.acquire(pts_obj) && pb.view.shape[0] >= 2) {
                            scratch_corr.build(
                                static_cast<const double*>(pb.view.buf), pb.view.shape[0], ehw_arr[idx], false);
                            if (!scratch_corr.seg_obbs.empty()) {
                                ret = &scratch_corr;
                            }
                        }
                    }
                    Py_DECREF(spec_res);
                    return ret;
                }
                PyErr_Clear();
            }
        }
    }
    return nullptr;
}

struct ExactCorridorHit {
    bool hit{false};
    Py_ssize_t best_idx{-1};
    PyObject* best_gid{nullptr};
    double dist{0.0};
};

// Extract ExactGeomSet for a kind>=2 slot, falling back to lazy_spec when geoms_list[idx] is None.
inline bool extract_slot_geom_exact(
    Py_ssize_t idx, PyObject* geoms_list, PyObject* lazy_spec_list, ExactGeomSet& out) noexcept {
    PyObject* cg = PyList_GET_ITEM(geoms_list, idx);
    if (cg != Py_None) {
        return extract_py_geom_exact(cg, out);
    }
    if (lazy_spec_list != nullptr) {
        PyObject* spec = PyList_GET_ITEM(lazy_spec_list, idx);
        if (PyTuple_Check(spec) && PyTuple_GET_SIZE(spec) >= 2) {
            ensure_interned_strings();
            PyObject* tag = PyTuple_GET_ITEM(spec, 0);
            PyObject* attr = nullptr;
            if (PyUnicode_Compare(tag, g_geos.str_box_tag) == 0) {
                attr = PyObject_GetAttr(PyTuple_GET_ITEM(spec, 1), g_geos.str_geometry);
            } else if (PyUnicode_Compare(tag, g_geos.str_idm_agent_tag) == 0) {
                attr = PyObject_GetAttr(PyTuple_GET_ITEM(spec, 1), g_geos.str_projected_footprint);
            } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_corridor_rel") == 0 &&
                       PyTuple_GET_SIZE(spec) >= 8) {
                PyObject* mat_fn = PyTuple_GET_ITEM(spec, 7);
                if (PyCallable_Check(mat_fn)) {
                    attr = PyObject_CallNoArgs(mat_fn);
                }
            } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_path_range") == 0 &&
                       PyTuple_GET_SIZE(spec) >= 8) {
                PyObject* inner = PyTuple_GET_ITEM(spec, 7);
                if (PyTuple_Check(inner) && PyTuple_GET_SIZE(inner) >= 2 &&
                    PyUnicode_Compare(PyTuple_GET_ITEM(inner, 0), g_geos.str_idm_agent_tag) == 0) {
                    attr = PyObject_GetAttr(PyTuple_GET_ITEM(inner, 1), g_geos.str_projected_footprint);
                } else if (PyCallable_Check(inner)) {
                    attr = PyObject_CallNoArgs(inner);
                }
            }
            if (attr != nullptr) {
                const bool ok = extract_py_geom_exact(attr, out);
                Py_DECREF(attr);
                return ok;
            }
            PyErr_Clear();
        }
    }
    return false;
}

// O(1) cached ExactGeomSet resolver for kind>=2 slots (stop-line / arbitrary polygons).
inline const ExactGeomSet* resolve_slot_geomset(
    Py_ssize_t idx,
    const double* aabbs,
    const double* cx_arr,
    const double* cy_arr,
    const double* ux_arr,
    const double* uy_arr,
    const double* ehw_arr,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    ExactCorridorCache* corr_cache,
    ExactGeomSet& scratch_gs) noexcept {
    PyObject* cg = PyList_GET_ITEM(geoms_list, idx);
    void* raw_g = nullptr;
    if (cg != Py_None && g_geos.state == 1 && g_geos.py_get_geom != nullptr) {
        g_geos.py_get_geom(cg, &raw_g);
    }
    if (corr_cache != nullptr && raw_g != nullptr) [[likely]] {
        const auto st = make_slot_stamp(idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
        if (static_cast<size_t>(idx) < corr_cache->slots.size()) {
            const auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
            if (entry.valid && entry.has_gs && entry.gs_geos_ptr == raw_g && entry.stamp == st) [[likely]] {
                return &entry.gs;
            }
        }
        if (static_cast<size_t>(idx) >= corr_cache->slots.size()) {
            corr_cache->slots.resize(static_cast<size_t>(idx) + 16);
        }
        auto& entry = corr_cache->slots[static_cast<size_t>(idx)];
        entry.gs.clear();
        if (extract_slot_geom_exact(idx, geoms_list, lazy_spec_list, entry.gs)) {
            entry.clear_geos();
            entry.has_corr = false;
            entry.has_fp_spec = false;
            entry.has_fp_env = false;
            entry.from_poly = false;
            entry.stamp = st;
            entry.gs_geos_ptr = raw_g;
            entry.has_gs = true;
            entry.valid = true;
            return &entry.gs;
        }
        entry.has_gs = false;
        entry.gs_geos_ptr = nullptr;
        return nullptr;
    }
    scratch_gs.clear();
    if (extract_slot_geom_exact(idx, geoms_list, lazy_spec_list, scratch_gs)) {
        return &scratch_gs;
    }
    return nullptr;
}

// Shared raw exact flat-cap corridor nearest query (zero-copy CorridorSliceView + O(1) ExactCorridorCache!).
inline ExactCorridorHit corridor_query_nearest_path_exact_raw(
    const double* prog,
    const double* xy,
    Py_ssize_t pn,
    double progress,
    double q_half_w,
    Py_ssize_t n,
    Py_ssize_t self_idx,
    const double* aabbs,
    const uint8_t* kinds,
    const double* cx_arr,
    const double* cy_arr,
    const double* hx_arr,
    const double* hy_arr,
    const double* ux_arr,
    const double* uy_arr,
    const double* ehw_arr,
    PyObject* polylines_list,
    PyObject* ids_list,
    PyObject* geoms_list,
    const PrecomputedPathSegments* pre_segs = nullptr,
    ExactCorridorCache* corr_cache = nullptr,
    PyObject* lazy_spec_list = nullptr) noexcept {
    ExactCorridorHit out{};
    if (pn < 2 || n <= 1 || self_idx < 0 || self_idx >= n) {
        return out;
    }

    CorridorSliceView q_view;
    bool use_view = false;
    thread_local std::vector<double> tl_q_pts;
    Py_ssize_t qm = 0;
    const double* q_pts = nullptr;
    double qa_minx = 0.0, qa_miny = 0.0, qa_maxx = 0.0, qa_maxy = 0.0;

    if (pre_segs != nullptr && pre_segs->hw == q_half_w &&
        q_view.build_tail_flat(*pre_segs, prog, xy, pn, progress, q_half_w)) {
        if (q_view.n_extra == 0 && q_view.seg_lo >= q_view.seg_hi) {
            return out;
        }
        use_view = true;
        qa_minx = q_view.minx;
        qa_miny = q_view.miny;
        qa_maxx = q_view.maxx;
        qa_maxy = q_view.maxy;
    } else {
        // Fallback: slice query path from progress to end in local coords relative to (xy[0], xy[1])
        const double ox = xy[0], oy = xy[1];
        slice_path_up_to_rel_tl(prog, xy, pn, progress, ox, oy, tl_q_pts, qm);
        if (qm < 2) {
            return out;
        }
        q_pts = tl_q_pts.data();
        double p_minx = q_pts[0], p_maxx = q_pts[0];
        double p_miny = q_pts[1], p_maxy = q_pts[1];
        for (Py_ssize_t i = 1; i < qm; ++i) {
            const double px = q_pts[2 * i];
            const double py = q_pts[2 * i + 1];
            if (px < p_minx) p_minx = px;
            if (px > p_maxx) p_maxx = px;
            if (py < p_miny) p_miny = py;
            if (py > p_maxy) p_maxy = py;
        }
        const double q_px = utm_aabb_pad(ox, ox + p_maxx);
        const double q_py = utm_aabb_pad(oy, oy + p_maxy);
        qa_minx = p_minx + ox - q_half_w - q_px;
        qa_miny = p_miny + oy - q_half_w - q_py;
        qa_maxx = p_maxx + ox + q_half_w + q_px;
        qa_maxy = p_maxy + oy + q_half_w + q_py;
    }

    const double* self_aabb = aabbs + 4 * self_idx;
    const double s_px = utm_aabb_pad(self_aabb[0], self_aabb[2]);
    const double s_py = utm_aabb_pad(self_aabb[1], self_aabb[3]);
    const double self_pad[4] = {
        self_aabb[0] - s_px, self_aabb[1] - s_py, self_aabb[2] + s_px, self_aabb[3] + s_py
    };
    struct CandEntry {
        double d_lb;
        Py_ssize_t idx;
    };
    thread_local std::vector<CandEntry> cands;
    cands.clear();
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i == self_idx) continue;
        const double* eb = aabbs + 4 * i;
        if (eb[2] < qa_minx || eb[0] > qa_maxx || eb[3] < qa_miny || eb[1] > qa_maxy) {
            continue;
        }
        cands.push_back(CandEntry{aabb_dist(self_pad, eb), i});
    }
    if (cands.empty()) {
        return out;
    }

    thread_local ExactCorridor q_corr, self_corr, cand_corr;
    thread_local ExactGeomSet self_gs, cand_gs;
    if (!use_view) {
        q_corr.build_rel(q_pts, qm, xy[0], xy[1], q_half_w, false);
        if (q_corr.seg_obbs.empty()) {
            return out;
        }
    }

    // Build/resolve self representation only when at least one broadphase candidate exists
    const uint8_t self_kind = kinds[self_idx];
    OBB2D self_obb{};
    const ExactCorridor* self_corr_ptr = nullptr;
    bool self_has_gs = false;
    if (self_kind == 0 || self_kind == 1) {
        self_obb = make_obb(
            cx_arr[self_idx], cy_arr[self_idx], hx_arr[self_idx], hy_arr[self_idx],
            ux_arr[self_idx], uy_arr[self_idx]);
        if (self_kind == 1) {
            self_corr_ptr = resolve_slot_corridor(
                self_idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                polylines_list, corr_cache, self_corr, lazy_spec_list);
        }
    } else {
        self_has_gs = extract_slot_geom_exact(self_idx, geoms_list, lazy_spec_list, self_gs);
    }
    const bool self_has_corr = (self_corr_ptr != nullptr);

    std::ranges::sort(cands, [](const CandEntry& a, const CandEntry& b) noexcept {
        return a.d_lb < b.d_lb;
    });

    double best_d = std::numeric_limits<double>::infinity();
    Py_ssize_t best_idx = -1;
    PyObject* best_gid = nullptr;

    for (const auto& c : cands) {
        if (c.d_lb > best_d) {
            break;
        }
        const Py_ssize_t idx = c.idx;
        const uint8_t kind = kinds[idx];
        bool hits = false;
        double d = std::numeric_limits<double>::infinity();

        if (kind == 0) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            if (self_kind == 0 && !self_has_corr) {
                d = obb_exact_dist_obb(self_obb, cobb);
                if (d > best_d) continue;
                hits = use_view ? slice_view_intersects_obb(q_view, cobb) : corridor_exact_intersects_obb(q_corr, cobb);
                if (!hits) continue;
            } else {
                hits = use_view ? slice_view_intersects_obb(q_view, cobb) : corridor_exact_intersects_obb(q_corr, cobb);
                if (!hits) continue;
                if (self_kind == 0 || self_kind == 1) {
                    const double ub = next_ub(best_d);
                    d = obb_exact_dist_obb(self_obb, cobb);
                    const double cur_ub = (d < ub) ? d : ub;
                    if (cur_ub > 0.0 && self_has_corr) {
                        const double ds = corridor_exact_dist_obb(*self_corr_ptr, cobb, cur_ub);
                        if (ds < d) d = ds;
                    }
                } else if (self_has_gs) {
                    d = geomset_dist_obb(self_gs, cobb, next_ub(best_d));
                }
            }
        } else if (kind == 1) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            const ExactCorridor* cand_corr_ptr = resolve_slot_corridor(
                idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                polylines_list, corr_cache, cand_corr, lazy_spec_list);
            const bool cand_has_corr = (cand_corr_ptr != nullptr);
            if (use_view) {
                hits = slice_view_intersects_obb(q_view, cobb) ||
                       (cand_has_corr && slice_view_intersects_corridor(q_view, *cand_corr_ptr));
            } else {
                hits = corridor_exact_intersects_obb(q_corr, cobb) ||
                       (cand_has_corr && corridor_exact_intersects_corridor(q_corr, *cand_corr_ptr));
            }
            if (!hits) continue;
            if (self_kind == 0 || self_kind == 1) {
                const double ub = next_ub(best_d);
                d = obb_exact_dist_obb(self_obb, cobb);
                double cur_ub = (d < ub) ? d : ub;
                if (cur_ub > 0.0 && cand_has_corr) {
                    const double dc = corridor_exact_dist_obb(*cand_corr_ptr, self_obb, cur_ub);
                    if (dc < d) {
                        d = dc;
                        if (d < cur_ub) cur_ub = d;
                    }
                }
                if (cur_ub > 0.0 && self_has_corr) {
                    const double ds = corridor_exact_dist_obb(*self_corr_ptr, cobb, cur_ub);
                    if (ds < d) {
                        d = ds;
                        if (d < cur_ub) cur_ub = d;
                    }
                    if (cur_ub > 0.0 && cand_has_corr) {
                        const double dcc = corridor_exact_dist_corridor(*self_corr_ptr, *cand_corr_ptr, cur_ub);
                        if (dcc < d) d = dcc;
                    }
                }
            } else if (self_has_gs) {
                const double ub = next_ub(best_d);
                d = geomset_dist_obb(self_gs, cobb, ub);
                const double cur_ub = (d < ub) ? d : ub;
                if (cur_ub > 0.0 && cand_has_corr) {
                    const double dc = geomset_dist_corridor(self_gs, *cand_corr_ptr, cur_ub);
                    if (dc < d) d = dc;
                }
            }
        } else {
            if (!extract_slot_geom_exact(idx, geoms_list, lazy_spec_list, cand_gs)) {
                continue;
            }
            hits = use_view ? geomset_intersects_slice_view(cand_gs, q_view) : geomset_intersects_corridor(cand_gs, q_corr);
            if (!hits) continue;
            if (self_kind == 0 || self_kind == 1) {
                const double ub = next_ub(best_d);
                d = geomset_dist_obb(cand_gs, self_obb, ub);
                const double cur_ub = (d < ub) ? d : ub;
                if (cur_ub > 0.0 && self_has_corr) {
                    const double ds = geomset_dist_corridor(cand_gs, *self_corr_ptr, cur_ub);
                    if (ds < d) d = ds;
                }
            } else if (self_has_gs) {
                d = geomset_dist_geomset(self_gs, cand_gs, next_ub(best_d));
            }
        }

        PyObject* gid = PyList_GET_ITEM(ids_list, idx);
        if (d < best_d || (d == best_d && best_gid != nullptr && PyUnicode_Compare(gid, best_gid) < 0)) {
            best_d = d;
            best_idx = idx;
            best_gid = gid;
        }
    }

    if (best_idx >= 0 && best_gid) {
        out.hit = true;
        out.best_idx = best_idx;
        out.best_gid = best_gid;
        out.dist = best_d;
    }
    return out;
}


// Query nearest entry in FastOccupancyIndex intersecting exact flat-cap corridor C_flat(Q, q_half_w).
// State 14-tuple: (bounds, kinds, cx, cy, hx, hy, ux, uy, polylines, entry_hw, ids, geoms, lazy_spec, geom_map)

struct ExactPlannerHit {
    bool hit{false};
    Py_ssize_t best_idx{-1};
    PyObject* best_gid{nullptr};
    double dist{0.0};
};

inline ExactPlannerHit planner_corridor_query_exact_corr(
    const ExactCorridor& q_corr,
    const OBB2D& ego_obb,
    Py_ssize_t n,
    const double* aabbs,
    const uint8_t* kinds,
    const double* cx_arr,
    const double* cy_arr,
    const double* hx_arr,
    const double* hy_arr,
    const double* ux_arr,
    const double* uy_arr,
    PyObject* polylines_list,
    const double* ehw_arr,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* ego_token_obj = nullptr,
    PyObject* lazy_spec_list = nullptr,
    ExactCorridorCache* corr_cache = nullptr) noexcept {
    ExactPlannerHit out{};
    if (n <= 0) return out;

    thread_local ExactGeomSet cand_gs;
    thread_local ExactCorridor cand_corr;
    const double e_px = utm_aabb_pad(ego_obb.minx, ego_obb.maxx);
    const double e_py = utm_aabb_pad(ego_obb.miny, ego_obb.maxy);
    const double q_minx = std::min(q_corr.minx, ego_obb.minx - e_px);
    const double q_miny = std::min(q_corr.miny, ego_obb.miny - e_py);
    const double q_maxx = std::max(q_corr.maxx, ego_obb.maxx + e_px);
    const double q_maxy = std::max(q_corr.maxy, ego_obb.maxy + e_py);
    const double ego_b[4] = {
        ego_obb.minx - e_px, ego_obb.miny - e_py, ego_obb.maxx + e_px, ego_obb.maxy + e_py
    };

    struct CandEntry {
        double d_lb;
        Py_ssize_t idx;
    };
    thread_local std::vector<CandEntry> cands;
    cands.clear();
    const bool check_ego = (ego_token_obj != nullptr && ego_token_obj != Py_None && PyUnicode_Check(ego_token_obj));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (check_ego) {
            PyObject* gid = PyList_GET_ITEM(ids_list, i);
            if (gid == ego_token_obj || (PyUnicode_Check(gid) && PyUnicode_Compare(gid, ego_token_obj) == 0)) {
                continue;
            }
        }
        const double* eb = aabbs + 4 * i;
        if (eb[2] < q_minx || eb[0] > q_maxx || eb[3] < q_miny || eb[1] > q_maxy) {
            continue;
        }
        cands.push_back(CandEntry{aabb_dist(ego_b, eb), i});
    }
    if (cands.empty()) return out;

    std::sort(cands.begin(), cands.end(), [](const CandEntry& a, const CandEntry& b) noexcept {
        return !std::isnan(a.d_lb) && (std::isnan(b.d_lb) || a.d_lb < b.d_lb);
    });

    double best_d = std::numeric_limits<double>::infinity();
    Py_ssize_t best_idx = -1;
    PyObject* best_gid = nullptr;

    for (const auto& c : cands) {
        if (c.d_lb > best_d) break;
        const Py_ssize_t idx = c.idx;
        const uint8_t kind = kinds[idx];
        double d = std::numeric_limits<double>::infinity();

        if (kind == 0) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            // Distance-first pruning: exact distance to ego_obb first; skip corridor test if strictly farther!
            d = obb_exact_dist_obb(ego_obb, cobb);
            if (d > best_d) continue;
            if (d > 0.0 && !corridor_exact_intersects_obb(q_corr, cobb)) continue;
        } else if (kind == 1) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            const ExactCorridor* cand_corr_ptr = resolve_slot_corridor(
                idx, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                polylines_list, corr_cache, cand_corr, lazy_spec_list);
            const bool cand_has_corr = (cand_corr_ptr != nullptr);
            d = obb_exact_dist_obb(ego_obb, cobb);
            if (d > 0.0 && cand_has_corr) {
                d = corridor_exact_dist_obb(*cand_corr_ptr, ego_obb, d);
            }
            if (d > best_d) continue;
            if (d > 0.0 &&
                !(corridor_exact_intersects_obb(q_corr, cobb) ||
                  (cand_has_corr && corridor_exact_intersects_corridor(q_corr, *cand_corr_ptr)))) {
                continue;
            }
        } else {
            if (!extract_slot_geom_exact(idx, geoms_list, lazy_spec_list, cand_gs)) continue;
            d = geomset_dist_obb(cand_gs, ego_obb, next_ub(best_d));
            if (d > best_d) continue;
            if (d > 0.0 && !geomset_intersects_corridor(cand_gs, q_corr)) continue;
        }

        PyObject* gid = PyList_GET_ITEM(ids_list, idx);
        if (d < best_d || (d == best_d && best_gid != nullptr && PyUnicode_Compare(gid, best_gid) < 0)) {
            best_d = d;
            best_idx = idx;
            best_gid = gid;
        }
    }

    if (best_idx >= 0 && best_gid) {
        out.hit = true;
        out.best_idx = best_idx;
        out.best_gid = best_gid;
        out.dist = best_d;
    }
    return out;
}

// Zero-copy slice-view planner corridor query with distance-first pruning & pre-extracted non-OBB geoms!
inline ExactPlannerHit planner_corridor_query_slice_view(
    const CorridorSliceView& q_view,
    const OBB2D& ego_obb,
    Py_ssize_t n,
    const double* aabbs,
    const uint8_t* kinds,
    const double* cx_arr,
    const double* cy_arr,
    const double* hx_arr,
    const double* hy_arr,
    const double* ux_arr,
    const double* uy_arr,
    PyObject* ids_list,
    const std::vector<std::pair<Py_ssize_t, ExactGeomSet>>& cached_geoms,
    const std::vector<std::pair<Py_ssize_t, ExactCorridor>>& cached_corrs,
    PyObject* ego_token_obj = nullptr) noexcept {
    ExactPlannerHit out{};
    if (n <= 0) return out;

    const double e_px = utm_aabb_pad(ego_obb.minx, ego_obb.maxx);
    const double e_py = utm_aabb_pad(ego_obb.miny, ego_obb.maxy);
    const double q_minx = std::min(q_view.minx, ego_obb.minx - e_px);
    const double q_miny = std::min(q_view.miny, ego_obb.miny - e_py);
    const double q_maxx = std::max(q_view.maxx, ego_obb.maxx + e_px);
    const double q_maxy = std::max(q_view.maxy, ego_obb.maxy + e_py);
    const double ego_b[4] = {
        ego_obb.minx - e_px, ego_obb.miny - e_py, ego_obb.maxx + e_px, ego_obb.maxy + e_py
    };

    struct CandEntry {
        double d_lb;
        Py_ssize_t idx;
    };
    thread_local std::vector<CandEntry> cands;
    cands.clear();
    const bool check_ego = (ego_token_obj != nullptr && ego_token_obj != Py_None && PyUnicode_Check(ego_token_obj));
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (check_ego) {
            PyObject* gid = PyList_GET_ITEM(ids_list, i);
            if (gid == ego_token_obj || (PyUnicode_Check(gid) && PyUnicode_Compare(gid, ego_token_obj) == 0)) {
                continue;
            }
        }
        const double* eb = aabbs + 4 * i;
        if (eb[2] < q_minx || eb[0] > q_maxx || eb[3] < q_miny || eb[1] > q_maxy) {
            continue;
        }
        cands.push_back(CandEntry{aabb_dist(ego_b, eb), i});
    }
    if (cands.empty()) return out;

    std::sort(cands.begin(), cands.end(), [](const CandEntry& a, const CandEntry& b) noexcept {
        return !std::isnan(a.d_lb) && (std::isnan(b.d_lb) || a.d_lb < b.d_lb);
    });

    double best_d = std::numeric_limits<double>::infinity();
    Py_ssize_t best_idx = -1;
    PyObject* best_gid = nullptr;

    for (const auto& c : cands) {
        if (c.d_lb > best_d) break;
        const Py_ssize_t idx = c.idx;
        const uint8_t kind = kinds[idx];
        double d = std::numeric_limits<double>::infinity();

        if (kind == 0) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            d = obb_exact_dist_obb(ego_obb, cobb);
            if (d > best_d) continue;
            if (d > 0.0 && !slice_view_intersects_obb(q_view, cobb)) continue;
        } else if (kind == 1) {
            const OBB2D cobb = make_obb(cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
            const ExactCorridor* cand_corr_ptr = nullptr;
            for (const auto& kv : cached_corrs) {
                if (kv.first == idx) {
                    cand_corr_ptr = &kv.second;
                    break;
                }
            }
            d = obb_exact_dist_obb(ego_obb, cobb);
            if (d > 0.0 && cand_corr_ptr != nullptr) {
                d = corridor_exact_dist_obb(*cand_corr_ptr, ego_obb, d);
            }
            if (d > best_d) continue;
            if (d > 0.0 &&
                !(slice_view_intersects_obb(q_view, cobb) ||
                  (cand_corr_ptr != nullptr && slice_view_intersects_corridor(q_view, *cand_corr_ptr)))) {
                continue;
            }
        } else {
            const ExactGeomSet* gs = nullptr;
            for (const auto& kv : cached_geoms) {
                if (kv.first == idx) {
                    gs = &kv.second;
                    break;
                }
            }
            if (!gs) continue;
            d = geomset_dist_obb(*gs, ego_obb, next_ub(best_d));
            if (d > best_d) continue;
            if (d > 0.0 && !geomset_intersects_slice_view(*gs, q_view)) continue;
        }

        PyObject* gid = PyList_GET_ITEM(ids_list, idx);
        if (d < best_d || (d == best_d && best_gid != nullptr && PyUnicode_Compare(gid, best_gid) < 0)) {
            best_d = d;
            best_idx = idx;
            best_gid = gid;
        }
    }

    if (best_idx >= 0 && best_gid) {
        out.hit = true;
        out.best_idx = best_idx;
        out.best_gid = best_gid;
        out.dist = best_d;
    }
    return out;
}




}  // namespace nuplan_fast
