// GIL-free C++20 closed-loop simulation engine (NR TracksObservation & R IDMAgents + IDMPlanner + LQR + Bicycle).
#include "native_eval.hpp"
#include "exact_corridor_internal.hpp"
#include "exact_geom.hpp"
#include "exact_lqr.hpp"
#include "exact_ode.hpp"
#include "geos_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nuplan_fast {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;

// Exact Python `(angle - (-pi)) % (2*pi) + (-pi)` semantics matching nuPlan principal_value!
[[nodiscard]] inline double principal_value_py(double angle) noexcept {
    constexpr double kNegPi = -3.14159265358979323846;
    constexpr double kTwoPiPy = 6.28318530717958647692;
    const double diff = angle - kNegPi;
    double mod_val = std::fmod(diff, kTwoPiPy);
    if (mod_val != 0.0) {
        if ((mod_val < 0.0) != (kTwoPiPy < 0.0)) mod_val += kTwoPiPy;
    } else {
        mod_val = std::copysign(0.0, kTwoPiPy);
    }
    return mod_val + kNegPi;
}

[[nodiscard]] inline double interp_1d_sorted_f64(const double* xs, const double* ys, size_t n, double q) noexcept {
    if (n <= 1 || q <= xs[0]) return ys[0];
    if (q >= xs[n - 1]) return ys[n - 1];
    const double* it = std::upper_bound(xs, xs + n, q);
    const size_t hi = static_cast<size_t>(it - xs);
    const size_t lo = hi - 1;
    const double x0 = xs[lo], x1 = xs[hi];
    const double y0 = ys[lo], y1 = ys[hi];
    const double dx = x1 - x0;
    if (dx == 0.0) return y0;
    const double t = (q - x0) / dx;
    return (t <= 0.5) ? (y0 + t * (y1 - y0)) : (y1 - (1.0 - t) * (y1 - y0));
}

// ---------------------------------------------------------------------------
// Exact 0-ULP OBB-to-OBB & GEOS box-to-box distance helpers (zero GEOS calls!)
// ---------------------------------------------------------------------------
inline double box_box_dist_exact_raw(const OBB2D& a, const OBB2D& b) noexcept {
    if (obb_exact_intersects_obb(a, b)) return 0.0;
    return obb_exact_dist_obb(a, b);
}

inline void fill_box_corners_native(
    double cx, double cy, double heading, double width, double length, double out[8]) noexcept {
    const double hl = 0.5 * length;
    const double hw = 0.5 * width;
    const double ch = std::cos(heading);
    const double sh = std::sin(heading);
    const double vx = hl * ch, vy = hl * sh;
    const double wx = -hw * sh, wy = hw * ch;
    out[0] = cx + vx + wx; out[1] = cy + vy + wy;
    out[2] = cx - vx + wx; out[3] = cy - vy + wy;
    out[4] = cx - vx - wx; out[5] = cy - vy - wy;
    out[6] = cx + vx - wx; out[7] = cy + vy - wy;
}

inline double geos_pt_seg_dist_native(
    double px, double py, double ax, double ay, double bx, double by, double& out_r) noexcept {
    if (ax == bx && ay == by) {
        out_r = 0.0;
        const double dx = px - ax, dy = py - ay;
        return std::sqrt(dx * dx + dy * dy);
    }
    const double abx = bx - ax, aby = by - ay;
    const double len2 = abx * abx + aby * aby;
    const double r = ((px - ax) * abx + (py - ay) * aby) / len2;
    out_r = r;
    if (r <= 0.0) {
        const double dx = px - ax, dy = py - ay;
        return std::sqrt(dx * dx + dy * dy);
    }
    if (r >= 1.0) {
        const double dx = px - bx, dy = py - by;
        return std::sqrt(dx * dx + dy * dy);
    }
    const double qx = ax + r * abx;
    const double qy = ay + r * aby;
    const double dx = px - qx, dy = py - qy;
    return std::sqrt(dx * dx + dy * dy);
}

inline double geos_box_box_dist_native(const double a[8], const double b[8]) noexcept {
    double best = std::numeric_limits<double>::infinity();
    double r = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double px = a[2 * i], py = a[2 * i + 1];
        for (int j = 0; j < 4; ++j) {
            const int jn = (j + 1) & 3;
            const double d = geos_pt_seg_dist_native(px, py, b[2 * j], b[2 * j + 1], b[2 * jn], b[2 * jn + 1], r);
            if (d < best) best = d;
        }
    }
    for (int j = 0; j < 4; ++j) {
        const double px = b[2 * j], py = b[2 * j + 1];
        for (int i = 0; i < 4; ++i) {
            const int in = (i + 1) & 3;
            const double d = geos_pt_seg_dist_native(px, py, a[2 * i], a[2 * i + 1], a[2 * in], a[2 * in + 1], r);
            if (d < best) best = d;
        }
    }
    return best;
}

inline double compute_polyline_miter_mult_native(const double* pts, size_t n) noexcept {
    if (n < 3) return 1.0;
    double max_m = 1.0;
    bool has_prev = false;
    double pux = 0.0, puy = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        const double dx = pts[2 * (i + 1)] - pts[2 * i];
        const double dy = pts[2 * (i + 1) + 1] - pts[2 * i + 1];
        const double l = std::sqrt(dx * dx + dy * dy);
        if (l <= 1e-12) continue;
        const double ux = dx / l, uy = dy / l;
        if (has_prev) {
            const double cos_a = std::clamp(pux * ux + puy * uy, -1.0, 1.0);
            if (cos_a < 0.999999) {
                const double half_cos = std::sqrt(std::max(0.5 * (1.0 + cos_a), 1e-6));
                const double m = std::min(5.0, 1.0 / half_cos);
                if (m > max_m) max_m = m;
            }
        }
        pux = ux;
        puy = uy;
        has_prev = true;
    }
    return max_m;
}

inline bool q_view_definite_in_flat(const CorridorSliceView& q_view, const OBB2D& inner_abs) noexcept {
    OBB2D inner = inner_abs;
    inner.cx -= q_view.ox;
    inner.cy -= q_view.oy;
    inner.minx -= q_view.ox;
    inner.maxx -= q_view.ox;
    inner.miny -= q_view.oy;
    inner.maxy -= q_view.oy;
    if (inner.maxx < q_view.loc_minx || inner.minx > q_view.loc_maxx ||
        inner.maxy < q_view.loc_miny || inner.miny > q_view.loc_maxy) {
        return false;
    }
    for (int ei = 0; ei < q_view.n_extra; ++ei) {
        const auto& s = q_view.extra_segs[ei];
        if (s.hx <= 2e-4 || s.hy <= 2e-4) continue;
        if (inner.maxx < s.minx || inner.minx > s.maxx || inner.maxy < s.miny || inner.miny > s.maxy) continue;
        const OBB2D seg_in = make_obb(s.cx, s.cy, s.hx - 1e-4, s.hy - 1e-4, s.ux, s.uy);
        if (obb_intersects_obb_slack(seg_in, inner, -1e-6)) return true;
    }
    if (q_view.seg_lo < q_view.seg_hi && q_view.base) {
        const auto& pre = *q_view.base;
        const Py_ssize_t b0 = q_view.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (q_view.seg_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.seg_blocks[static_cast<size_t>(b)];
            if (inner.maxx < blk.minx || inner.minx > blk.maxx || inner.maxy < blk.miny || inner.miny > blk.maxy) {
                continue;
            }
            if (pre.seg_block_obbs[static_cast<size_t>(b)].hx >= 0.0 &&
                !obb_exact_intersects_obb(pre.seg_block_obbs[static_cast<size_t>(b)], inner)) {
                continue;
            }
            const Py_ssize_t k0 = std::max(q_view.seg_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(q_view.seg_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (!pre.seg_valid[static_cast<size_t>(k)]) continue;
                const auto& s = pre.seg_obbs[static_cast<size_t>(k)];
                if (s.hx <= 2e-4 || s.hy <= 2e-4) continue;
                if (inner.maxx < s.minx || inner.minx > s.maxx || inner.maxy < s.miny || inner.miny > s.maxy) {
                    continue;
                }
                const OBB2D seg_in = make_obb(s.cx, s.cy, s.hx - 1e-4, s.hy - 1e-4, s.ux, s.uy);
                if (obb_intersects_obb_slack(seg_in, inner, -1e-6)) return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Thread-local reentrant GEOS helpers (ONLY used in algo_exact for curved corridors!)
// ---------------------------------------------------------------------------
void* make_native_poly_geos(void* ctx, const NativeCityMap& cmap, const NativePolygonRef& pref) noexcept {
    if (!ctx || pref.part_count == 0) return nullptr;
    auto build_part = [&](const NativePolyPart& part) -> void* {
        if (part.ring_count == 0) return nullptr;
        const auto& ext = cmap.rings[part.ring_start];
        void* ext_cs = make_coordseq_xy(
            ctx, cmap.poly_xy.data() + static_cast<size_t>(ext.pt_start) * 2U, ext.pt_count);
        if (!ext_cs) return nullptr;
        void* shell = g_geos.create_linearring(ctx, ext_cs);
        if (!shell) {
            g_geos.cs_destroy(ctx, ext_cs);
            return nullptr;
        }
        std::vector<void*> holes;
        if (part.ring_count > 1) {
            holes.reserve(part.ring_count - 1);
            for (uint32_t ri = 1; ri < part.ring_count; ++ri) {
                const auto& hr = cmap.rings[part.ring_start + ri];
                void* hcs = make_coordseq_xy(
                    ctx, cmap.poly_xy.data() + static_cast<size_t>(hr.pt_start) * 2U, hr.pt_count);
                if (!hcs) continue;
                void* hring = g_geos.create_linearring(ctx, hcs);
                if (hring) holes.push_back(hring);
                else g_geos.cs_destroy(ctx, hcs);
            }
        }
        return g_geos.create_polygon(
            ctx, shell, holes.empty() ? nullptr : holes.data(), static_cast<unsigned int>(holes.size()));
    };
    if (pref.part_count == 1) {
        return build_part(cmap.parts[pref.part_start]);
    }
    std::vector<void*> gparts;
    gparts.reserve(pref.part_count);
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        void* gp = build_part(cmap.parts[pref.part_start + pi]);
        if (gp) gparts.push_back(gp);
    }
    if (gparts.empty()) return nullptr;
    // GEOS_MULTIPOLYGON = 6
    return g_geos.create_collection(ctx, 6, gparts.data(), static_cast<unsigned int>(gparts.size()));
}

// ---------------------------------------------------------------------------
// NativeInterpPath: matches nuplan InterpolatedPath + PrecomputedPathSegments
// ---------------------------------------------------------------------------
struct NativeInterpPath {
    std::vector<double> prog;
    std::vector<double> xy;       // interleaved [2 * n]
    std::vector<double> h_raw;    // [n]
    std::vector<double> h_unw;    // unwrapped headings [n]
    double start_p{0.0};
    double end_p{0.0};
    double pre_hw{-1.0};
    PrecomputedPathSegments pre_segs{};

    void build_from_states(
        const std::vector<double>& in_xy,
        const std::vector<double>& in_h,
        double half_w,
        bool math_exact) {
        prog.clear();
        xy.clear();
        h_raw.clear();
        h_unw.clear();
        const size_t n_in = in_h.size();
        if (n_in == 0) {
            start_p = end_p = 0.0;
            return;
        }
        // Compute cumulative progress matching calculate_progress
        std::vector<double> raw_prog(n_in, 0.0);
        if (math_exact) {
            DD acc(0.0);
            for (size_t i = 1; i < n_in; ++i) {
                const DD dx = dd_two_sum(in_xy[2 * i], -in_xy[2 * (i - 1)]);
                const DD dy = dd_two_sum(in_xy[2 * i + 1], -in_xy[2 * (i - 1) + 1]);
                const DD seg = dd_sqrt(dx * dx + dy * dy);
                acc = acc + seg;
                raw_prog[i] = acc.hi;
            }
        } else {
            double acc = 0.0;
            for (size_t i = 1; i < n_in; ++i) {
                const double dx = in_xy[2 * i] - in_xy[2 * (i - 1)];
                const double dy = in_xy[2 * i + 1] - in_xy[2 * (i - 1) + 1];
                acc += std::hypot(dx, dy);
                raw_prog[i] = acc;
            }
        }
        // Filter repeated states matching `create_path_from_se2`:
        // zip(states, progress_list, np.isclose(np.diff(progress_list), 0.0)) -> drops last point implicitly!
        // WAIT: verify! np.diff has length n_in - 1, so zip stops at n_in - 1!
        // Let's match exact create_path_from_se2_c in algo_exact_sim.cpp!
        prog.reserve(n_in);
        xy.reserve(2 * n_in);
        h_raw.reserve(n_in);
        for (size_t i = 0; i + 1 < n_in; ++i) {
            const double diff = raw_prog[i + 1] - raw_prog[i];
            if (std::fabs(diff) <= 1e-8) continue;  // np.isclose(diff, 0.0, atol=1e-8)
            prog.push_back(raw_prog[i]);
            xy.push_back(in_xy[2 * i]);
            xy.push_back(in_xy[2 * i + 1]);
            h_raw.push_back(in_h[i]);
        }
        if (prog.size() < 2 && n_in >= 2) {
            prog.clear();
            xy.clear();
            h_raw.clear();
            for (size_t i = 0; i < n_in; ++i) {
                prog.push_back(raw_prog[i]);
                xy.push_back(in_xy[2 * i]);
                xy.push_back(in_xy[2 * i + 1]);
                h_raw.push_back(in_h[i]);
            }
        }
        // Unwrap headings matching np.unwrap
        const size_t n = prog.size();
        h_unw.resize(n);
        if (n > 0) {
            h_unw[0] = h_raw[0];
            double offset = 0.0;
            for (size_t i = 1; i < n; ++i) {
                const double dd = h_raw[i] - h_raw[i - 1];
                const double ddmod = std::fmod(dd + kPi, kTwoPi);
                double adj = (ddmod < 0.0) ? (ddmod + kTwoPi) - kPi : (ddmod - kPi);
                if (adj == -kPi && dd > 0.0) adj = kPi;
                const double ph_corr = adj - dd;
                if (std::fabs(dd) >= kPi) offset += ph_corr;
                h_unw[i] = h_raw[i] + offset;
            }
            start_p = prog.front();
            end_p = prog.back();
        }
        pre_hw = half_w;
        if (n >= 2 && half_w >= 0.0) {
            pre_segs.build_range(xy.data(), 0, static_cast<Py_ssize_t>(n - 1), half_w);
        }
    }

    [[nodiscard]] inline double clamp(double p) const noexcept {
        if (!(p > start_p)) return start_p;
        if (p > end_p) return end_p;
        return p;
    }

    inline void interp_pose(double p, bool math_exact, double& ox, double& oy, double& oh) const noexcept {
        const Py_ssize_t n = static_cast<Py_ssize_t>(prog.size());
        if (n == 0) {
            ox = oy = oh = 0.0;
            return;
        }
        if (n == 1) {
            ox = xy[0];
            oy = xy[1];
            oh = principal_value_py(h_raw[0]);
            return;
        }
        if (math_exact) {
            exact_interp_pose(prog.data(), xy.data(), h_raw.data(), n, p, ox, oy, oh);
            return;
        }
        // Match SciPy interp1d linear interpolation
        const double* it = std::lower_bound(prog.data(), prog.data() + n, p);
        Py_ssize_t hi = static_cast<Py_ssize_t>(it - prog.data());
        if (hi < 1) hi = 1;
        else if (hi >= n) hi = n - 1;
        const Py_ssize_t lo = hi - 1;
        const double x_lo = prog[static_cast<size_t>(lo)];
        const double x_hi = prog[static_cast<size_t>(hi)];
        if (x_hi == x_lo) {
            ox = xy[static_cast<size_t>(2 * lo)];
            oy = xy[static_cast<size_t>(2 * lo + 1)];
            oh = principal_value_py(h_unw[static_cast<size_t>(lo)]);
            return;
        }
        const double slope = (p - x_lo) / (x_hi - x_lo);
        if (g_scipy_linear_slope) {
            ox = slope * (xy[static_cast<size_t>(2 * hi)] - xy[static_cast<size_t>(2 * lo)]) + xy[static_cast<size_t>(2 * lo)];
            oy = slope * (xy[static_cast<size_t>(2 * hi + 1)] - xy[static_cast<size_t>(2 * lo + 1)]) + xy[static_cast<size_t>(2 * lo + 1)];
            const double hu = slope * (h_unw[static_cast<size_t>(hi)] - h_unw[static_cast<size_t>(lo)]) + h_unw[static_cast<size_t>(lo)];
            oh = principal_value_py(hu);
        } else {
            const double w_lo = (x_hi - p) / (x_hi - x_lo);
            const double w_hi = (p - x_lo) / (x_hi - x_lo);
            ox = w_lo * xy[static_cast<size_t>(2 * lo)] + w_hi * xy[static_cast<size_t>(2 * hi)];
            oy = w_lo * xy[static_cast<size_t>(2 * lo + 1)] + w_hi * xy[static_cast<size_t>(2 * hi + 1)];
            const double hu = w_lo * h_unw[static_cast<size_t>(lo)] + w_hi * h_unw[static_cast<size_t>(hi)];
            oh = principal_value_py(hu);
        }
    }

    inline void trim_range_global_xy(double s, double e, std::vector<double>& out_xy) const {
        const Py_ssize_t n = static_cast<Py_ssize_t>(prog.size());
        if (n < 2) {
            out_xy.clear();
            return;
        }
        Py_ssize_t m = 0;
        slice_path_range_rel_tl(prog.data(), xy.data(), n, s, e, 0.0, 0.0, out_xy, m);
    }

    inline void trim_up_to_global_xy(double p, std::vector<double>& out_xy) const {
        const Py_ssize_t n = static_cast<Py_ssize_t>(prog.size());
        if (n < 2) {
            out_xy.clear();
            return;
        }
        Py_ssize_t m = 0;
        slice_path_up_to_rel_tl(prog.data(), xy.data(), n, p, 0.0, 0.0, out_xy, m);
    }

    inline void trim_up_to_states(double p, bool math_exact, std::vector<double>& out_xy, std::vector<double>& out_h) const {
        out_xy.clear();
        out_h.clear();
        const size_t n = prog.size();
        if (n < 2) return;
        const size_t trim_idx = static_cast<size_t>(std::upper_bound(prog.data(), prog.data() + n, p) - prog.data());
        if (trim_idx < n) {
            double sx = 0.0, sy = 0.0, sh = 0.0;
            interp_pose(p, math_exact, sx, sy, sh);
            const size_t k = (n - trim_idx) + 1;
            out_xy.reserve(2 * k);
            out_h.reserve(k);
            out_xy.push_back(sx);
            out_xy.push_back(sy);
            out_h.push_back(sh);
            for (size_t i = trim_idx; i < n; ++i) {
                out_xy.push_back(xy[2 * i]);
                out_xy.push_back(xy[2 * i + 1]);
                out_h.push_back(h_raw[i]);
            }
        } else {
            out_xy.push_back(xy[2 * (n - 2)]);
            out_xy.push_back(xy[2 * (n - 2) + 1]);
            out_xy.push_back(xy[2 * (n - 1)]);
            out_xy.push_back(xy[2 * (n - 1) + 1]);
            out_h.push_back(h_raw[n - 2]);
            out_h.push_back(h_raw[n - 1]);
        }
    }
};

inline void append_edge_baseline(
    const NativeCityMap& cmap, uint32_t eid, std::vector<double>& dst_xy, std::vector<double>& dst_h) {
    const int32_t bi = cmap.edge_baseline_idx(eid);
    if (bi < 0) return;
    const auto& bl = cmap.baselines[static_cast<size_t>(bi)];
    const double* lxy = cmap.line_xy.data() + static_cast<size_t>(bl.pt_start) * 2U;
    const double* lh = cmap.line_headings.data() + bl.pt_start;
    dst_xy.insert(dst_xy.end(), lxy, lxy + static_cast<size_t>(bl.pt_count) * 2U);
    dst_h.insert(dst_h.end(), lh, lh + bl.pt_count);
}

// ---------------------------------------------------------------------------
// IDM Policy Step (exact Forward Euler in algo_exact, exact ODE in math_exact)
// ---------------------------------------------------------------------------
inline void step_idm_policy(
    double v0,
    double x_lead,
    double v_lead,
    double l_r_lead,
    double tv,
    double s0,
    double ht,
    double amax,
    double dmax,
    double dt,
    bool math_exact,
    double& out_dp,
    double& out_nv) noexcept {
    if (math_exact) {
        double nx = 0.0, nv = 0.0;
        idm_solve_exact_raw(0.0, v0, x_lead, v_lead, l_r_lead, tv, s0, ht, amax, dmax, dt, nx, nv);
        out_dp = nx;
        out_nv = nv;
        return;
    }
    const double s_star = s0 + v0 * ht + (v0 * (v0 - v_lead)) / (2.0 * std::sqrt(amax * dmax));
    const double s_alpha = std::max(x_lead - 0.0 - l_r_lead, s0);
    const double r_v = v0 / tv;
    const double r_s = s_star / s_alpha;
    const double r_v2 = r_v * r_v;
    const double x_dot = v0;
    double v_dot = amax * (1.0 - (r_v2 * r_v2) - r_s * r_s);
    if (v_dot < -dmax) v_dot = -dmax;
    if (v_dot > amax) v_dot = amax;
    out_dp = dt * x_dot;
    out_nv = std::max(v0 + dt * v_dot, 0.0);
}

// ---------------------------------------------------------------------------
// Pure-C++ LQR Tracker + KinematicBicycleModel (0-ULP match to lqr.py + kinematic_bicycle.py!)
// ---------------------------------------------------------------------------
struct PlannedTrajBuf {
    std::vector<int64_t> times_us;
    std::vector<double> ra_x;
    std::vector<double> ra_y;
    std::vector<double> h_raw;
    std::vector<double> h_unw;
};

bool run_lqr_track_step(
    const NativeControllerConfig& cfg,
    const NativeVehicleParams& vp,
    const NativeEgoState& ego,
    const PlannedTrajBuf& traj,
    bool math_exact,
    double& out_accel_cmd,
    double& out_steer_rate_cmd) noexcept {
    const Py_ssize_t k_len = static_cast<Py_ssize_t>(traj.times_us.size());
    if (k_len < 2) return false;
    const int64_t* t_us = traj.times_us.data();
    const double* rx = traj.ra_x.data();
    const double* ry = traj.ra_y.data();
    const double* hu = traj.h_unw.data();
    const double* hr = traj.h_raw.data();

    const int64_t cur_t_us = ego.time_us;
    const double dt = cfg.discretization_time;
    const Py_ssize_t horizon = static_cast<Py_ssize_t>(cfg.tracking_horizon);

    // 1. Initial lateral & heading error at cur_t_us
    double lat_err = 0.0, hdg_err = 0.0;
    {
        const int64_t* it = std::lower_bound(t_us, t_us + k_len, cur_t_us);
        Py_ssize_t hi = static_cast<Py_ssize_t>(it - t_us);
        if (hi < 1) hi = 1;
        else if (hi >= k_len) hi = k_len - 1;
        const Py_ssize_t lo = hi - 1;
        if (math_exact) {
            const DD t_lo = dd_from_i64(t_us[lo] - t_us[0]);
            const DD t_hi = dd_from_i64(t_us[hi] - t_us[0]);
            const DD q_rel = dd_from_i64(cur_t_us - t_us[0]);
            const DD ref_x = exact_lerp_dd_x(t_lo, t_hi, q_rel, rx[lo], rx[hi]);
            const DD ref_y = exact_lerp_dd_x(t_lo, t_hi, q_rel, ry[lo], ry[hi]);
            const double ref_h = exact_interp_heading_f64(t_lo.hi, t_hi.hi, q_rel.hi, hr[lo], hr[hi]);
            const DD ex = DD(ego.ra_x) - ref_x;
            const DD ey = DD(ego.ra_y) - ref_y;
            DD sh, ch;
            dd_sincos(ref_h, sh, ch);
            lat_err = (ey * ch - ex * sh).hi;
            hdg_err = angle_diff_exact(ego.ra_h, ref_h);
        } else {
            const double dt_seg = static_cast<double>(t_us[hi] - t_us[lo]);
            const double alpha = (dt_seg != 0.0) ? (static_cast<double>(cur_t_us - t_us[lo]) / dt_seg) : 0.0;
            const double x_err = (ego.ra_x - rx[lo]) - alpha * (rx[hi] - rx[lo]);
            const double y_err = (ego.ra_y - ry[lo]) - alpha * (ry[hi] - ry[lo]);
            const double ref_h0 = principal_value_py(hu[lo] + alpha * (hu[hi] - hu[lo]));
            lat_err = y_err * std::cos(ref_h0) - x_err * std::sin(ref_h0);
            hdg_err = principal_value_py(ego.ra_h - ref_h0);
        }
    }

    // 2. Resample reference trajectory at discretization_time grid
    const int64_t start_us = t_us[0];
    const int64_t end_us = t_us[k_len - 1];
    const int64_t span_us = end_us - start_us;
    if (!(dt > 0.0) || span_us <= 0) return false;

    const int64_t step_us = static_cast<int64_t>(dt * 1e6);
    if (step_us <= 0) return false;

    Py_ssize_t n_samp = 0;
    if (math_exact) {
        const DD step_us_dd = dd_two_prod(dt, 1e6);
        const DD span_us_dd = dd_from_i64(span_us);
        n_samp = static_cast<Py_ssize_t>(std::floor(static_cast<double>(span_us) / step_us_dd.hi + 1e-12)) + 1;
        while (n_samp > 1) {
            const DD last_q = DD(static_cast<double>(n_samp - 1)) * step_us_dd;
            if (last_q.hi > span_us_dd.hi + 1e-9) --n_samp;
            else break;
        }
    } else {
        n_samp = static_cast<Py_ssize_t>(span_us / step_us) + 1;
    }
    if (n_samp < 2) return false;
    const Py_ssize_t m = n_samp - 1;

    thread_local std::vector<double> ts_s, px, py, ph, dxy, dhdg, vel_fit, curv_fit, vel_h, curv_h;
    ts_s.resize(static_cast<size_t>(n_samp));
    px.resize(static_cast<size_t>(n_samp));
    py.resize(static_cast<size_t>(n_samp));
    ph.resize(static_cast<size_t>(n_samp));
    dxy.resize(static_cast<size_t>(2 * m));
    dhdg.resize(static_cast<size_t>(m));
    vel_fit.resize(static_cast<size_t>(m));
    curv_fit.resize(static_cast<size_t>(m));
    vel_h.resize(static_cast<size_t>(horizon));
    curv_h.resize(static_cast<size_t>(horizon));

    if (math_exact) {
        const DD step_us_dd = dd_two_prod(dt, 1e6);
        const DD span_us_dd = dd_from_i64(span_us);
        Py_ssize_t cur_lo = 0;
        const double x0 = rx[0], y0 = ry[0];
        for (Py_ssize_t i = 0; i < n_samp; ++i) {
            ts_s[static_cast<size_t>(i)] = static_cast<double>(i) * dt;
            DD q_rel = DD(static_cast<double>(i)) * step_us_dd;
            if (q_rel.hi > span_us_dd.hi) q_rel = span_us_dd;
            while (cur_lo + 2 < k_len && static_cast<double>(t_us[cur_lo + 1] - start_us) < q_rel.hi) {
                ++cur_lo;
            }
            const Py_ssize_t hi = cur_lo + 1;
            const DD t_lo = dd_from_i64(t_us[cur_lo] - start_us);
            const DD t_hi = dd_from_i64(t_us[hi] - start_us);
            const DD px_dd = exact_lerp_dd_x(t_lo, t_hi, q_rel, rx[cur_lo], rx[hi]) - DD(x0);
            const DD py_dd = exact_lerp_dd_x(t_lo, t_hi, q_rel, ry[cur_lo], ry[hi]) - DD(y0);
            px[static_cast<size_t>(i)] = px_dd.hi;
            py[static_cast<size_t>(i)] = py_dd.hi;
            ph[static_cast<size_t>(i)] = exact_interp_heading_f64(t_lo.hi, t_hi.hi, q_rel.hi, hr[cur_lo], hr[hi]);
        }
        for (Py_ssize_t i = 0; i < m; ++i) {
            dxy[static_cast<size_t>(2 * i)] = px[static_cast<size_t>(i + 1)] - px[static_cast<size_t>(i)];
            dxy[static_cast<size_t>(2 * i + 1)] = py[static_cast<size_t>(i + 1)] - py[static_cast<size_t>(i)];
            dhdg[static_cast<size_t>(i)] = angle_diff_exact(ph[static_cast<size_t>(i + 1)], ph[static_cast<size_t>(i)]);
        }
        solve_vel_accel_exact_dd(dxy.data(), ph.data(), m, dt, cfg.jerk_penalty, vel_fit.data(), nullptr);
        bool cz = false;
        solve_curv_rate_exact_dd(
            dhdg.data(), vel_fit.data(), m, dt, cfg.curvature_rate_penalty, cfg.initial_curvature_penalty,
            curv_fit.data(), nullptr, &cz);
        if (cz) return false;
    } else {
        Py_ssize_t cur_lo = 0;
        for (Py_ssize_t i = 0; i < n_samp; ++i) {
            const int64_t q_us = start_us + static_cast<int64_t>(i) * step_us;
            ts_s[static_cast<size_t>(i)] = static_cast<double>(q_us) / 1e6;  // exact np.arange / 1e6!
            while (cur_lo + 2 < k_len && t_us[cur_lo + 1] < q_us) {
                ++cur_lo;
            }
            const Py_ssize_t hi = cur_lo + 1;
            const double dt_seg = static_cast<double>(t_us[hi] - t_us[cur_lo]);
            const double alpha = (dt_seg != 0.0) ? (static_cast<double>(q_us - t_us[cur_lo]) / dt_seg) : 0.0;
            px[static_cast<size_t>(i)] = rx[cur_lo] + alpha * (rx[hi] - rx[cur_lo]);
            py[static_cast<size_t>(i)] = ry[cur_lo] + alpha * (ry[hi] - ry[cur_lo]);
            ph[static_cast<size_t>(i)] = principal_value_py(hu[cur_lo] + alpha * (hu[hi] - hu[cur_lo]));
        }
        for (Py_ssize_t i = 0; i < m; ++i) {
            dxy[static_cast<size_t>(2 * i)] = px[static_cast<size_t>(i + 1)] - px[static_cast<size_t>(i)];
            dxy[static_cast<size_t>(2 * i + 1)] = py[static_cast<size_t>(i + 1)] - py[static_cast<size_t>(i)];
            dhdg[static_cast<size_t>(i)] = principal_value_py(ph[static_cast<size_t>(i + 1)] - ph[static_cast<size_t>(i)]);
        }
        if (!solve_vel_accel_f64_fast(dxy.data(), ph.data(), m, dt, cfg.jerk_penalty, vel_fit.data())) {
            solve_vel_accel_exact_dd(dxy.data(), ph.data(), m, dt, cfg.jerk_penalty, vel_fit.data(), nullptr);
        }
        if (!solve_curv_rate_f64_fast(
                dhdg.data(), vel_fit.data(), m, dt, cfg.curvature_rate_penalty, cfg.initial_curvature_penalty,
                curv_fit.data())) {
            bool cz = false;
            solve_curv_rate_exact_dd(
                dhdg.data(), vel_fit.data(), m, dt, cfg.curvature_rate_penalty, cfg.initial_curvature_penalty,
                curv_fit.data(), nullptr, &cz);
            if (cz) return false;
        }
    }

    const double cur_t_s = math_exact ? (static_cast<double>(cur_t_us - start_us) * 1e-6)
                                      : (static_cast<double>(cur_t_us) * 1e-6);
    const double ref_t = cur_t_s + static_cast<double>(horizon) * dt;
    const double ref_vel = interp_1d_sorted_f64(ts_s.data(), vel_fit.data(), static_cast<size_t>(m), ref_t);
    const double ego_v = ego.vx_ra;

    if (ref_vel <= cfg.stopping_velocity && ego_v <= cfg.stopping_velocity) {
        out_accel_cmd = -cfg.stopping_proportional_gain * (ego_v - ref_vel);
        out_steer_rate_cmd = 0.0;
        return true;
    }

    const double b_lon = static_cast<double>(horizon) * dt;
    const double denom_lon = b_lon * b_lon * cfg.q_lon + cfg.r_lon;
    if (denom_lon == 0.0) return false;
    out_accel_cmd = -(b_lon * cfg.q_lon * (ego_v - ref_vel)) / denom_lon;

    for (Py_ssize_t k = 0; k < horizon; ++k) {
        vel_h[static_cast<size_t>(k)] = ego_v + static_cast<double>(k) * (out_accel_cmd * dt);
        curv_h[static_cast<size_t>(k)] = interp_1d_sorted_f64(
            ts_s.data(), curv_fit.data(), static_cast<size_t>(m), cur_t_s + static_cast<double>(k) * dt);
    }

    bool zd = false;
    if (math_exact) {
        out_steer_rate_cmd = solve_lateral_lqr_exact_raw(
            lat_err, hdg_err, ego.tire_sa, vel_h.data(), curv_h.data(), horizon, dt, vp.wheel_base,
            cfg.q_lat[0], cfg.q_lat[1], cfg.q_lat[2], cfg.r_lat, &zd);
    } else {
        out_steer_rate_cmd = solve_lateral_lqr_algo_raw(
            lat_err, hdg_err, ego.tire_sa, vel_h.data(), curv_h.data(), horizon, dt, vp.wheel_base,
            cfg.q_lat[0], cfg.q_lat[1], cfg.q_lat[2], cfg.r_lat, &zd);
    }
    return !zd;
}

inline NativeEgoState propagate_kinematic_bicycle(
    const NativeControllerConfig& cfg,
    const NativeVehicleParams& vp,
    const NativeEgoState& s,
    double ideal_ax,
    double ideal_sr,
    int64_t next_t_us,
    bool math_exact) noexcept {
    const double dt = static_cast<double>(next_t_us - s.time_us) * 1e-6;
    const double r = vp.rear_axle_to_center;
    NativeEgoState ns{};
    ns.time_us = next_t_us;
    if (math_exact) {
        const BicycleExactResult res = kinematic_bicycle_step_exact_raw(
            s.ra_h, s.vx_ra, s.ax_ra, s.tire_sa, ideal_ax, ideal_sr, dt,
            vp.wheel_base, cfg.max_steering_angle, cfg.accel_time_constant, cfg.steering_angle_time_constant);
        ns.ra_x = s.ra_x + res.dx;
        ns.ra_y = s.ra_y + res.dy;
        ns.ra_h = res.next_h;
        const double ch = std::cos(ns.ra_h);
        const double sh = std::sin(ns.ra_h);
        ns.cx = ns.ra_x + r * ch;
        ns.cy = ns.ra_y + r * sh;
        ns.vx_ra = res.next_v;
        ns.vy_ra = 0.0;
        ns.ax_ra = res.next_a;
        ns.ay_ra = 0.0;
        ns.tire_sa = res.next_sa;
        ns.tire_sr = res.next_sr;
        ns.ang_vel = res.next_ang_v;
        ns.ang_acc = res.next_ang_a;
        return ns;
    }

    // 0-ULP match to py_kinematic_bicycle_propagate_algo_c
    const double ideal_sa = dt * ideal_sr + s.tire_sa;
    const double upd_ax = dt / (dt + cfg.accel_time_constant) * (ideal_ax - s.ax_ra) + s.ax_ra;
    const double upd_sa = dt / (dt + cfg.steering_angle_time_constant) * (ideal_sa - s.tire_sa) + s.tire_sa;
    const double upd_sr = (upd_sa - s.tire_sa) / dt;

    const double ch_cur = std::cos(s.ra_h);
    const double sh_cur = std::sin(s.ra_h);
    double x_dot = s.vx_ra * ch_cur;
    double y_dot = s.vx_ra * sh_cur;
    const double tan_sa = (s.tire_sa == 0.0 && vp.wheel_base != 0.0) ? s.tire_sa : std::tan(s.tire_sa);
    const double yaw_dot = s.vx_ra * tan_sa / vp.wheel_base;

    if (yaw_dot == 0.0) {
        x_dot = (x_dot + r) + (-r);
        y_dot = (y_dot + 0.0) + (-0.0);
    } else {
        const double yd_c = std::cos(yaw_dot);
        const double yd_s = std::sin(yaw_dot);
        x_dot = (x_dot + r * yd_c) + (-r) * yd_c;
        y_dot = (y_dot + r * yd_s) + (-r) * yd_s;
    }

    const double next_x = s.ra_x + x_dot * dt;
    const double next_y = s.ra_y + y_dot * dt;
    const double next_h = principal_value_py(s.ra_h + yaw_dot * dt);
    const double next_vx = s.vx_ra + upd_ax * dt;
    double nsa = s.tire_sa + upd_sr * dt;
    if (nsa < -cfg.max_steering_angle) nsa = -cfg.max_steering_angle;
    if (nsa > cfg.max_steering_angle) nsa = cfg.max_steering_angle;
    const double tan_nsa = (nsa == 0.0 && vp.wheel_base != 0.0) ? nsa : std::tan(nsa);
    const double next_ang_v = next_vx * tan_nsa / vp.wheel_base;
    const double ang_a = (next_ang_v - s.ang_vel) / dt;

    const double ch = std::cos(next_h);
    const double sh = std::sin(next_h);
    ns.cx = next_x + r * ch;
    ns.cy = next_y + r * sh;
    ns.ra_x = ns.cx + (-r) * ch;
    ns.ra_y = ns.cy + (-r) * sh;
    ns.ra_h = next_h;
    ns.vx_ra = next_vx;
    ns.vy_ra = 0.0;
    ns.ax_ra = upd_ax;
    ns.ay_ra = 0.0;
    ns.tire_sa = nsa;
    ns.tire_sr = upd_sr;
    ns.ang_vel = next_ang_v;
    ns.ang_acc = ang_a;
    return ns;
}

// Exact polygon vs circular join sector intersection (uses double-double grazing check from exact_corridor_internal.hpp)
[[nodiscard]] inline bool native_poly_intersects_sector(
    const NativeCityMap& cmap,
    const NativePolygonRef& pref,
    const Sector2D& sc,
    double ox,
    double oy) noexcept {
    if (pref.part_count == 0) return false;
    const double sminx = sc.minx + ox, sminy = sc.miny + oy;
    const double smaxx = sc.maxx + ox, smaxy = sc.maxy + oy;
    if (pref.bbox.maxx < sminx || pref.bbox.minx > smaxx ||
        pref.bbox.maxy < sminy || pref.bbox.miny > smaxy) {
        return false;
    }
    if (cmap.poly_contains_point(pref, sc.cx + ox, sc.cy + oy)) return true;
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = cmap.parts[pref.part_start + pi];
        if (part.bbox.maxx < sminx || part.bbox.minx > smaxx ||
            part.bbox.maxy < sminy || part.bbox.miny > smaxy) {
            continue;
        }
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = cmap.rings[part.ring_start + ri];
            if (ring.bbox.maxx < sminx || ring.bbox.minx > smaxx ||
                ring.bbox.maxy < sminy || ring.bbox.miny > smaxy) {
                continue;
            }
            const double* rxy = cmap.poly_xy.data() + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t rsegs = ring.pt_count - 1U;
            for (uint32_t s = 0; s < rsegs; ++s) {
                if (sector_exact_intersects_segment(
                        sc,
                        rxy[2 * s] - ox, rxy[2 * s + 1] - oy,
                        rxy[2 * s + 2] - ox, rxy[2 * s + 3] - oy)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Exact polygon vs circular join sector Euclidean distance (matches ExactCorridor::geomset_dist_corridor)
[[nodiscard]] inline double native_poly_distance_to_sector(
    const NativeCityMap& cmap,
    const NativePolygonRef& pref,
    const Sector2D& sc,
    double ox,
    double oy,
    double ub) noexcept {
    if (pref.part_count == 0) return ub;
    double best = ub;
    const double sminx = sc.minx + ox, sminy = sc.miny + oy;
    const double smaxx = sc.maxx + ox, smaxy = sc.maxy + oy;
    const double sb[4] = {sminx, sminy, smaxx, smaxy};
    const double pb[4] = {pref.bbox.minx, pref.bbox.miny, pref.bbox.maxx, pref.bbox.maxy};
    if (aabb_dist(pb, sb) >= best) return best;
    const double sc_gx = sc.cx + ox, sc_gy = sc.cy + oy;
    if (sc_gx >= pref.bbox.minx && sc_gx <= pref.bbox.maxx &&
        sc_gy >= pref.bbox.miny && sc_gy <= pref.bbox.maxy &&
        cmap.poly_contains_point(pref, sc_gx, sc_gy)) {
        return 0.0;
    }
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = cmap.parts[pref.part_start + pi];
        const double ptb[4] = {part.bbox.minx, part.bbox.miny, part.bbox.maxx, part.bbox.maxy};
        if (aabb_dist(ptb, sb) >= best) continue;
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = cmap.rings[part.ring_start + ri];
            const double rb[4] = {ring.bbox.minx, ring.bbox.miny, ring.bbox.maxx, ring.bbox.maxy};
            if (aabb_dist(rb, sb) >= best) continue;
            const double* rxy = cmap.poly_xy.data() + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t rsegs = ring.pt_count - 1U;
            for (uint32_t s = 0; s < rsegs; ++s) {
                const double x0 = rxy[2 * s], y0 = rxy[2 * s + 1];
                const double x1 = rxy[2 * s + 2], y1 = rxy[2 * s + 3];
                const double eb[4] = {std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)};
                if (aabb_dist(eb, sb) >= best) continue;
                const double d = sector_exact_dist_segment(sc, x0 - ox, y0 - oy, x1 - ox, y1 - oy);
                if (d < best) {
                    best = d;
                    if (best == 0.0) return 0.0;
                }
            }
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Native IDMPlanner (exact BreadthFirstSearch + 16-step rollout)
// ---------------------------------------------------------------------------
class NativeIdmPlanner {
public:
    NativePlannerConfig cfg{};
    NativeVehicleParams vp{};
    double target_velocity{10.0};
    double planned_horizon{8.0};

    std::vector<uint32_t> route_rbs;            // indices into cmap.roadblocks
    std::unordered_set<uint32_t> cand_edge_set; // unified edge_ids
    std::unordered_set<int64_t> cand_lc_fids;   // lane_connector fids in route
    NativeInterpPath ego_path{};
    std::vector<double> ego_ls_xy;              // raw discrete_path xy for project()
    AlgoPolylineIndex* algo_ls_idx{nullptr};
    ExactPolylineIndex* exact_ls_idx{nullptr};
    bool math_exact{false};

    struct PreRedLcHits {
        std::vector<Py_ssize_t> hit_segs;
        std::vector<Py_ssize_t> hit_secs;
    };
    mutable std::unordered_map<uint32_t, PreRedLcHits> red_lc_cache;

    // Within-scenario per-track hit-segment index on immutable ego_path.pre_segs!
    // Exact bitwise pose check ensures zero stale reuse for moving objects while making
    // static cones/barriers/parked cars O(1) across all 150 frames x 16 rollout steps!
    struct ObsTrackKey {
        uint64_t lo{0}, hi{0};
        bool operator==(const ObsTrackKey& o) const noexcept { return lo == o.lo && hi == o.hi; }
    };
    struct ObsTrackKeyHash {
        size_t operator()(const ObsTrackKey& k) const noexcept {
            return static_cast<size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL));
        }
    };
    struct PreObsHits {
        double cx{0.0}, cy{0.0}, heading{0.0}, w{0.0}, l{0.0};
        std::vector<Py_ssize_t> hit_segs;
        std::vector<Py_ssize_t> hit_secs;
    };
    mutable std::unordered_map<ObsTrackKey, PreObsHits, ObsTrackKeyHash> obs_hit_cache;

    const PreObsHits& get_obs_hits(
        uint64_t tlo, uint64_t thi,
        double cx, double cy, double heading, double w, double l,
        const OBB2D& obb_global) const {
        const ObsTrackKey key{tlo, thi};
        auto it = obs_hit_cache.find(key);
        if (it != obs_hit_cache.end()) {
            const auto& c = it->second;
            if (c.cx == cx && c.cy == cy && c.heading == heading && c.w == w && c.l == l) {
                return c;
            }
        }
        auto& dst = obs_hit_cache[key];
        dst.cx = cx; dst.cy = cy; dst.heading = heading; dst.w = w; dst.l = l;
        dst.hit_segs.clear();
        dst.hit_secs.clear();
        const auto& pre = ego_path.pre_segs;
        const OBB2D obb_loc = shift_obb(obb_global, -pre.ox, -pre.oy);
        for (const auto& blk : pre.seg_blocks) {
            if (obb_loc.maxx < blk.minx || obb_loc.minx > blk.maxx ||
                obb_loc.maxy < blk.miny || obb_loc.miny > blk.maxy) {
                continue;
            }
            for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                if (pre.seg_valid[static_cast<size_t>(k)] &&
                    obb_exact_intersects_obb(pre.seg_obbs[static_cast<size_t>(k)], obb_loc)) {
                    dst.hit_segs.push_back(k);
                }
            }
        }
        for (const auto& blk : pre.sec_blocks) {
            if (blk.minx > blk.maxx ||
                obb_loc.maxx < blk.minx || obb_loc.minx > blk.maxx ||
                obb_loc.maxy < blk.miny || obb_loc.miny > blk.maxy) {
                continue;
            }
            for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                if (pre.sector_valid[static_cast<size_t>(k)] &&
                    obb_exact_intersects_sector(obb_loc, pre.join_sectors[static_cast<size_t>(k)])) {
                    dst.hit_secs.push_back(k);
                }
            }
        }
        return dst;
    }

    const PreRedLcHits& get_red_lc_hits(uint32_t lci, const NativeCityMap& cmap) const {
        auto it = red_lc_cache.find(lci);
        if (it != red_lc_cache.end()) return it->second;
        PreRedLcHits res{};
        const auto& rpoly = cmap.lane_connectors[lci].poly;
        const auto& pre = ego_path.pre_segs;
        const double ox = pre.ox, oy = pre.oy;
        for (const auto& blk : pre.seg_blocks) {
            if (rpoly.bbox.maxx < blk.minx + ox || rpoly.bbox.minx > blk.maxx + ox ||
                rpoly.bbox.maxy < blk.miny + oy || rpoly.bbox.miny > blk.maxy + oy) {
                continue;
            }
            for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                if (!pre.seg_valid[static_cast<size_t>(k)]) continue;
                const auto& seg = pre.seg_obbs[static_cast<size_t>(k)];
                if (rpoly.bbox.maxx < seg.minx + ox || rpoly.bbox.minx > seg.maxx + ox ||
                    rpoly.bbox.maxy < seg.miny + oy || rpoly.bbox.miny > seg.maxy + oy) {
                    continue;
                }
                if (cmap.poly_intersects_obb(
                        rpoly, seg.cx + ox, seg.cy + oy, seg.hx, seg.hy, seg.ux, seg.uy)) {
                    res.hit_segs.push_back(k);
                }
            }
        }
        for (const auto& blk : pre.sec_blocks) {
            if (rpoly.bbox.maxx < blk.minx + ox || rpoly.bbox.minx > blk.maxx + ox ||
                rpoly.bbox.maxy < blk.miny + oy || rpoly.bbox.miny > blk.maxy + oy) {
                continue;
            }
            for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                if (!pre.sector_valid[static_cast<size_t>(k)]) continue;
                const auto& sc = pre.join_sectors[static_cast<size_t>(k)];
                if (rpoly.bbox.maxx < sc.minx + ox || rpoly.bbox.minx > sc.maxx + ox ||
                    rpoly.bbox.maxy < sc.miny + oy || rpoly.bbox.miny > sc.maxy + oy) {
                    continue;
                }
                if (native_poly_intersects_sector(cmap, rpoly, sc, ox, oy)) {
                    res.hit_secs.push_back(k);
                }
            }
        }
        return red_lc_cache.emplace(lci, std::move(res)).first->second;
    }

    ~NativeIdmPlanner() {
        if (algo_ls_idx) destroy_algo_polyline_index_raw(algo_ls_idx);
        if (exact_ls_idx) destroy_exact_polyline_index_raw(exact_ls_idx);
    }

    bool initialize(
        const NativePlannerConfig& pcfg,
        const NativeVehicleParams& vparams,
        const std::vector<int64_t>& route_rb_fids,
        const NativeEgoState& ego0,
        const NativeCityMap& cmap,
        bool is_math_exact) {
        cfg = pcfg;
        vp = vparams;
        math_exact = is_math_exact;
        target_velocity = cfg.target_velocity;
        planned_horizon = static_cast<double>(cfg.planned_trajectory_samples) * cfg.planned_trajectory_sample_interval;

        // 1. _initialize_route_plan
        route_rbs.clear();
        cand_edge_set.clear();
        cand_lc_fids.clear();
        for (int64_t rbfid : route_rb_fids) {
            auto it = cmap.rb_fid_to_idx.find(rbfid);
            if (it != cmap.rb_fid_to_idx.end()) {
                route_rbs.push_back(it->second);
            } else {
                auto it2 = cmap.rbc_fid_to_idx.find(rbfid);
                if (it2 != cmap.rbc_fid_to_idx.end()) {
                    route_rbs.push_back(it2->second);
                } else {
                    route_rbs.push_back(UINT32_MAX);
                }
            }
        }
        if (route_rbs.size() < 2) return false;
        const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
        for (uint32_t rbi : route_rbs) {
            if (rbi == UINT32_MAX) continue;
            const auto& rb = cmap.roadblocks[rbi];
            for (uint32_t k = 0; k < rb.edge_count; ++k) {
                const uint32_t eid = cmap.rb_interior_edges[rb.edge_start + k];
                cand_edge_set.insert(eid);
                if (eid >= n_lanes) {
                    cand_lc_fids.insert(cmap.lane_connectors[eid - n_lanes].fid);
                }
            }
        }

        // 2. _get_starting_edge
        uint32_t start_eid = UINT32_MAX;
        double closest_d = std::numeric_limits<double>::infinity();
        const double ch0 = std::cos(ego0.ra_h), sh0 = std::sin(ego0.ra_h);
        const double hl = 0.5 * vp.length, hw = 0.5 * vp.width;
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t rbi = route_rbs[static_cast<size_t>(bi)];
            if (rbi == UINT32_MAX) continue;
            const auto& rb = cmap.roadblocks[rbi];
            bool found_inside = false;
            for (uint32_t k = 0; k < rb.edge_count; ++k) {
                const uint32_t eid = cmap.rb_interior_edges[rb.edge_start + k];
                if (cmap.edge_contains_point(eid, ego0.cx, ego0.cy)) {
                    start_eid = eid;
                    found_inside = true;
                    break;
                }
                const double d = cmap.poly_distance_to_obb(cmap.edge_poly(eid), ego0.cx, ego0.cy, hl, hw, ch0, sh0);
                if (d < closest_d) {
                    closest_d = d;
                    start_eid = eid;
                }
            }
            if (found_inside) break;
        }
        if (start_eid == UINT32_MAX) return false;

        // 3. BreadthFirstSearch (exact match to breadth_first_search.py!)
        const uint32_t rb1_idx = route_rbs[1];
        const int64_t rb1_fid = (rb1_idx != UINT32_MAX) ? cmap.roadblocks[rb1_idx].fid : INT64_MIN;
        const size_t offset = (cmap.edge_rb_fid(start_eid) == rb1_fid) ? 1 : 0;
        const uint32_t target_rb_idx = route_rbs.back();
        if (target_rb_idx == UINT32_MAX) return false;
        const int64_t target_rb_fid = cmap.roadblocks[target_rb_idx].fid;
        const int target_depth = static_cast<int>(route_rbs.size() - offset);

        std::deque<uint32_t> q;
        q.push_back(start_eid);
        q.push_back(UINT32_MAX);  // depth sentinel

        auto pkey = [](uint32_t eid, int depth) noexcept -> uint64_t {
            return (static_cast<uint64_t>(eid) << 32) | static_cast<uint32_t>(depth);
        };
        std::unordered_map<uint64_t, uint32_t> parent;
        parent.reserve(256);
        parent[pkey(start_eid, 1)] = UINT32_MAX;

        uint32_t end_edge = start_eid;
        int end_depth = 1;
        int depth = 1;
        while (!q.empty()) {
            const uint32_t cur = q.front();
            q.pop_front();
            if (depth > target_depth) break;
            if (cur == UINT32_MAX) {
                ++depth;
                q.push_back(UINT32_MAX);
                if (q.front() == UINT32_MAX) break;
                continue;
            }
            if (cmap.edge_rb_fid(cur) == target_rb_fid && depth == target_depth) {
                end_edge = cur;
                end_depth = depth;
                break;
            }
            if (cur < n_lanes) {
                const auto& ln = cmap.lanes[cur];
                for (uint32_t oi = 0; oi < ln.out_lc_count; ++oi) {
                    const uint32_t next_eid = n_lanes + cmap.lane_out_lcs[ln.out_lc_start + oi];
                    if (cand_edge_set.count(next_eid)) {
                        q.push_back(next_eid);
                        parent[pkey(next_eid, depth + 1)] = cur;
                        end_edge = next_eid;
                        end_depth = depth + 1;
                    }
                }
            } else {
                const auto& lc = cmap.lane_connectors[cur - n_lanes];
                if (lc.out_lane_idx >= 0) {
                    const uint32_t next_eid = static_cast<uint32_t>(lc.out_lane_idx);
                    if (cand_edge_set.count(next_eid)) {
                        q.push_back(next_eid);
                        parent[pkey(next_eid, depth + 1)] = cur;
                        end_edge = next_eid;
                        end_depth = depth + 1;
                    }
                }
            }
        }

        // Reconstruct route_plan
        std::vector<uint32_t> route_plan;
        route_plan.push_back(end_edge);
        uint32_t walk = end_edge;
        int wd = end_depth;
        while (true) {
            auto pit = parent.find(pkey(walk, wd));
            if (pit == parent.end() || pit->second == UINT32_MAX) break;
            walk = pit->second;
            --wd;
            route_plan.push_back(walk);
        }
        std::reverse(route_plan.begin(), route_plan.end());

        // 4. Target velocity init (exact idm_planner.py:257-259)
        const double ego_spd = ego0.speed();
        const uint32_t first_eid = route_plan[0];
        double sp_lim = 0.0;
        bool has_sp = false;
        if (first_eid < n_lanes) {
            has_sp = cmap.lanes[first_eid].has_speed_limit && cmap.lanes[first_eid].speed_limit_mps != 0.0;
            sp_lim = cmap.lanes[first_eid].speed_limit_mps;
        } else {
            const auto& lc = cmap.lane_connectors[first_eid - n_lanes];
            has_sp = lc.has_speed_limit && lc.speed_limit_mps != 0.0;
            sp_lim = lc.speed_limit_mps;
        }
        const double sl_use = has_sp ? sp_lim : cfg.target_velocity;
        target_velocity = (sl_use > ego_spd) ? sl_use : ego_spd;

        // 5. Build ego_path & ego_ls_xy
        std::vector<double> disc_h;
        ego_ls_xy.clear();
        for (uint32_t eid : route_plan) {
            append_edge_baseline(cmap, eid, ego_ls_xy, disc_h);
        }
        if (disc_h.size() < 2) return false;
        ego_path.build_from_states(ego_ls_xy, disc_h, 0.5 * vp.width, math_exact);
        const Py_ssize_t n_ls = static_cast<Py_ssize_t>(ego_ls_xy.size() / 2);
        if (math_exact) {
            exact_ls_idx = build_exact_polyline_index_raw(ego_ls_xy.data(), n_ls, 2);
        } else {
            algo_ls_idx = build_algo_polyline_index_raw(ego_ls_xy.data(), n_ls, 2);
        }
        return ego_path.prog.size() >= 2;
    }

    mutable double prof_obs_ms{0.0};
    mutable double prof_qview_ms{0.0};
    mutable double prof_roll_obs_ms{0.0};
    mutable double prof_roll_red_ms{0.0};
    mutable uint64_t prof_obs_misses{0};
    mutable uint64_t prof_red_evals{0};

    void compute_trajectory(
        const NativeEgoState& ego_state,
        const NativeBoxObj* obs_ptr,
        size_t n_obs,
        const NativeTlEntry* tl_ptr,
        size_t n_tl,
        const NativeCityMap& cmap,
        PlannedTrajBuf& out_traj,
        bool prof2 = false) const {
        auto now_ms = []() noexcept -> double {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const double ego_hw = 0.5 * vp.width;
        const double ego_hl = 0.5 * vp.length;
        const double r_to_c = vp.rear_axle_to_center;

        // 1. Project ego center onto ego_path_linestring
        double ego_prog = 0.0;
        if (math_exact && exact_ls_idx) {
            ego_prog = exact_polyline_index_project_raw(exact_ls_idx, ego_state.cx, ego_state.cy);
        } else if (algo_ls_idx) {
            ego_prog = algo_polyline_index_project_raw(algo_ls_idx, ego_state.cx, ego_state.cy);
        }
        double idm_p = ego_prog;
        double idm_v = ego_state.vx_ra;  // center_velocity_2d.x == vx_ra!

        // 2. Collect unique observations within occupancy_map_radius (keeping LAST for duplicate track_token!)
        struct ActiveObs {
            OBB2D obb;
            double speed;
            double heading;
            bool is_agent;
            double cx, cy, w, l;
            uint64_t track_lo, track_hi;
            const PreObsHits* hits;
        };
        thread_local std::vector<ActiveObs> act_obs;
        thread_local std::unordered_map<ObsTrackKey, size_t, ObsTrackKeyHash> tok_slot;
        act_obs.clear();
        tok_slot.clear();
        const double r2 = cfg.occupancy_map_radius * cfg.occupancy_map_radius;
        for (size_t i = 0; i < n_obs; ++i) {
            const auto& o = obs_ptr[i];
            const double dx = ego_state.cx - o.cx;
            const double dy = ego_state.cy - o.cy;
            if (dx * dx + dy * dy < r2) {
                ActiveObs ao{};
                const double co = std::cos(o.yaw), so = std::sin(o.yaw);
                ao.obb = make_obb(o.cx, o.cy, 0.5 * o.length, 0.5 * o.width, co, so);
                ao.speed = o.speed();
                ao.heading = o.yaw;
                ao.is_agent = o.is_agent;
                ao.cx = o.cx; ao.cy = o.cy; ao.w = o.width; ao.l = o.length;
                ao.track_lo = o.track_lo; ao.track_hi = o.track_hi;
                ao.hits = nullptr;
                const ObsTrackKey tk{o.track_lo, o.track_hi};
                auto it = tok_slot.find(tk);
                if (it != tok_slot.end()) {
                    act_obs[it->second] = ao;
                } else {
                    tok_slot[tk] = act_obs.size();
                    act_obs.push_back(ao);
                }
            }
        }
        // Precompute/fetch exact per-object corridor hit indices ONCE per frame (O(1) cached for static objects!)
        const double t_oh0 = prof2 ? now_ms() : 0.0;
        for (auto& ao : act_obs) {
            ao.hits = &get_obs_hits(ao.track_lo, ao.track_hi, ao.cx, ao.cy, ao.heading, ao.w, ao.l, ao.obb);
        }
        if (prof2) prof_obs_ms += (now_ms() - t_oh0);

        // 3. Collect unique RED lane connectors in candidate_lane_edge_ids + pre-resolve cached corridor hits!
        struct ActiveRed {
            uint32_t lci;
            const PreRedLcHits* hits;
        };
        thread_local std::vector<ActiveRed> red_lcs;
        red_lcs.clear();
        if (n_tl > 0 && !cand_lc_fids.empty()) {
            for (size_t i = 0; i < n_tl; ++i) {
                if (tl_ptr[i].status != NativeTlStatus::RED) continue;
                const int64_t lcfid = tl_ptr[i].lc_fid;
                if (!cand_lc_fids.count(lcfid)) continue;
                auto it = cmap.lc_fid_to_idx.find(lcfid);
                if (it == cmap.lc_fid_to_idx.end()) continue;
                const uint32_t lci = it->second;
                bool dup = false;
                for (const auto& ar : red_lcs) {
                    if (ar.lci == lci) { dup = true; break; }
                }
                if (!dup) {
                    red_lcs.push_back(ActiveRed{lci, &get_red_lc_hits(lci, cmap)});
                }
            }
        }

        // 4. 16-step rollout (exact match to abstract_idm_planner.py:361-385)
        const int n_samp = cfg.planned_trajectory_samples;
        const size_t n_tot = static_cast<size_t>(n_samp + 1);
        out_traj.times_us.resize(n_tot);
        out_traj.ra_x.resize(n_tot);
        out_traj.ra_y.resize(n_tot);
        out_traj.h_raw.resize(n_tot);
        out_traj.h_unw.resize(n_tot);

        const int64_t t0_us = ego_state.time_us;
        const int64_t dt_us = static_cast<int64_t>(cfg.planned_trajectory_sample_interval * 1e6);

        auto write_sample = [&](size_t idx, int64_t t_us, double p, double& out_cx, double& out_cy, double& out_h) {
            const double cp = ego_path.clamp(p);
            ego_path.interp_pose(cp, math_exact, out_cx, out_cy, out_h);
            const double ch = std::cos(out_h), sh = std::sin(out_h);
            out_traj.times_us[idx] = t_us;
            out_traj.ra_x[idx] = out_cx + (-r_to_c) * ch;
            out_traj.ra_y[idx] = out_cy + (-r_to_c) * sh;
            out_traj.h_raw[idx] = out_h;
        };

        double cur_cx = 0.0, cur_cy = 0.0, cur_h = 0.0;
        write_sample(0, t0_us, idm_p, cur_cx, cur_cy, cur_h);
        // Note: on step 0 of rollout, upstream `_get_leading_object` uses the INITIAL `ego_state` (NOT projected!),
        // then subsequent steps use projected `ego_state = _idm_state_to_ego_state(...)`!
        double step_ego_cx = ego_state.cx;
        double step_ego_cy = ego_state.cy;
        double step_ego_h = ego_state.ra_h;

        int64_t cur_t_us = t0_us;
        const double lookahead = std::fabs(target_velocity) * planned_horizon;
        const Py_ssize_t pn = static_cast<Py_ssize_t>(ego_path.prog.size());

        CorridorSliceView q_view{};
        struct PlannerCand {
            double d_lb;
            uint32_t idx;
            bool is_red;
            bool known_hit;
        };
        thread_local std::vector<PlannerCand> p_cands;
        bool has_prev_roll = false;
        double prev_roll_p = 0.0, prev_roll_cx = 0.0, prev_roll_cy = 0.0, prev_roll_h = 0.0;
        double prev_lead_prog = 0.0, prev_lead_vel = 0.0, prev_lead_lr = 0.0;

        for (int step = 0; step < n_samp; ++step) {
            int64_t next_t_us = 0;
            double step_dt = 0.0;
            if (math_exact) {
                next_t_us = t0_us + static_cast<int64_t>(std::llround(
                    static_cast<double>(step + 1) * cfg.planned_trajectory_sample_interval * 1e6));
                step_dt = static_cast<double>(next_t_us - cur_t_us) * 1e-6;
            } else {
                next_t_us = cur_t_us + dt_us;
                step_dt = cfg.planned_trajectory_sample_interval;
            }

            double lead_prog = 0.0, lead_vel = 0.0, lead_lr = 0.0;
            if (has_prev_roll && idm_p == prev_roll_p &&
                step_ego_cx == prev_roll_cx && step_ego_cy == prev_roll_cy && step_ego_h == prev_roll_h) {
                lead_prog = prev_lead_prog;
                lead_vel = prev_lead_vel;
                lead_lr = prev_lead_lr;
            } else {
            const double t_qv0 = prof2 ? now_ms() : 0.0;
            const double s_p = ego_path.clamp(idm_p);
            const double e_p = ego_path.clamp(idm_p + lookahead);
            q_view.build_from_precomputed(
                ego_path.pre_segs, ego_path.prog.data(), ego_path.xy.data(), pn, s_p, e_p, ego_hw, /*square_caps=*/true);
            if (prof2) prof_qview_ms += (now_ms() - t_qv0);
            const double ech = std::cos(step_ego_h), esh = std::sin(step_ego_h);
            const OBB2D ego_obb = make_obb(step_ego_cx, step_ego_cy, ego_hl, ego_hw, ech, esh);
            const double ego_b[4] = {ego_obb.minx, ego_obb.miny, ego_obb.maxx, ego_obb.maxy};
            const double u_minx = std::min(q_view.minx, ego_obb.minx);
            const double u_miny = std::min(q_view.miny, ego_obb.miny);
            const double u_maxx = std::max(q_view.maxx, ego_obb.maxx);
            const double u_maxy = std::max(q_view.maxy, ego_obb.maxy);

            // Compute tiny union AABB of ego_obb + extra_segs + extra_sectors (only caps/ego can hit non-interior objs!)
            double cap_minx = ego_obb.minx, cap_miny = ego_obb.miny;
            double cap_maxx = ego_obb.maxx, cap_maxy = ego_obb.maxy;
            for (int ei = 0; ei < q_view.n_extra; ++ei) {
                const auto& s = q_view.extra_segs[ei];
                if (s.minx + q_view.ox < cap_minx) cap_minx = s.minx + q_view.ox;
                if (s.miny + q_view.oy < cap_miny) cap_miny = s.miny + q_view.oy;
                if (s.maxx + q_view.ox > cap_maxx) cap_maxx = s.maxx + q_view.ox;
                if (s.maxy + q_view.oy > cap_maxy) cap_maxy = s.maxy + q_view.oy;
            }
            for (int ei = 0; ei < q_view.n_extra_sec; ++ei) {
                const auto& s = q_view.extra_sectors[ei];
                if (s.minx + q_view.ox < cap_minx) cap_minx = s.minx + q_view.ox;
                if (s.miny + q_view.oy < cap_miny) cap_miny = s.miny + q_view.oy;
                if (s.maxx + q_view.ox > cap_maxx) cap_maxx = s.maxx + q_view.ox;
                if (s.maxy + q_view.oy > cap_maxy) cap_maxy = s.maxy + q_view.oy;
            }

            // Exact hit-indexed broadphase filter + AABB lower-bound sort!
            // Objects & red LCs with empty hit_segs/hit_secs that don't overlap cap_aabb are skipped in O(1)!
            p_cands.clear();
            for (size_t oi = 0; oi < act_obs.size(); ++oi) {
                const auto& ao = act_obs[oi];
                const auto& ob = ao.obb;
                if (ob.maxx < u_minx || ob.minx > u_maxx || ob.maxy < u_miny || ob.miny > u_maxy) {
                    continue;
                }
                const auto& oh = *ao.hits;
                bool int_hit = false;
                if (q_view.seg_lo < q_view.seg_hi && !oh.hit_segs.empty()) {
                    auto it = std::lower_bound(oh.hit_segs.begin(), oh.hit_segs.end(), q_view.seg_lo);
                    if (it != oh.hit_segs.end() && *it < q_view.seg_hi) int_hit = true;
                }
                if (!int_hit && q_view.sec_lo < q_view.sec_hi && !oh.hit_secs.empty()) {
                    auto it = std::lower_bound(oh.hit_secs.begin(), oh.hit_secs.end(), q_view.sec_lo);
                    if (it != oh.hit_secs.end() && *it < q_view.sec_hi) int_hit = true;
                }
                if (!int_hit) {
                    if (ob.maxx < cap_minx || ob.minx > cap_maxx || ob.maxy < cap_miny || ob.miny > cap_maxy) {
                        continue;
                    }
                }
                const double cb[4] = {ob.minx, ob.miny, ob.maxx, ob.maxy};
                p_cands.push_back(PlannerCand{aabb_dist(ego_b, cb), static_cast<uint32_t>(oi), false, int_hit});
            }
            for (size_t ri = 0; ri < red_lcs.size(); ++ri) {
                const uint32_t lci = red_lcs[ri].lci;
                const auto& rpoly = cmap.lane_connectors[lci].poly;
                if (rpoly.bbox.maxx < u_minx || rpoly.bbox.minx > u_maxx ||
                    rpoly.bbox.maxy < u_miny || rpoly.bbox.miny > u_maxy) {
                    continue;
                }
                const auto& rh = *red_lcs[ri].hits;
                bool int_hit = false;
                if (q_view.seg_lo < q_view.seg_hi && !rh.hit_segs.empty()) {
                    auto it = std::lower_bound(rh.hit_segs.begin(), rh.hit_segs.end(), q_view.seg_lo);
                    if (it != rh.hit_segs.end() && *it < q_view.seg_hi) int_hit = true;
                }
                if (!int_hit && q_view.sec_lo < q_view.sec_hi && !rh.hit_secs.empty()) {
                    auto it = std::lower_bound(rh.hit_secs.begin(), rh.hit_secs.end(), q_view.sec_lo);
                    if (it != rh.hit_secs.end() && *it < q_view.sec_hi) int_hit = true;
                }
                if (!int_hit) {
                    if (rpoly.bbox.maxx < cap_minx || rpoly.bbox.minx > cap_maxx ||
                        rpoly.bbox.maxy < cap_miny || rpoly.bbox.miny > cap_maxy) {
                        continue;
                    }
                }
                const double rb[4] = {rpoly.bbox.minx, rpoly.bbox.miny, rpoly.bbox.maxx, rpoly.bbox.maxy};
                p_cands.push_back(PlannerCand{aabb_dist(ego_b, rb), lci, true, int_hit});
            }
            if (p_cands.size() > 1) {
                std::sort(p_cands.begin(), p_cands.end(), [](const PlannerCand& a, const PlannerCand& b) noexcept {
                    return !std::isnan(a.d_lb) && (std::isnan(b.d_lb) || a.d_lb < b.d_lb);
                });
            }

            bool any_hit = false;
            bool best_is_red = false;
            size_t best_obs_idx = 0;
            double best_dist = std::numeric_limits<double>::infinity();
            double best_zero_yc = std::numeric_limits<double>::infinity();
            double ego_corners[8];
            bool has_ego_corners = false;

            for (const auto& c : p_cands) {
                if (any_hit && c.d_lb > best_dist) break;
                const double t_c0 = prof2 ? now_ms() : 0.0;
                if (!c.is_red) {
                    const auto& ao = act_obs[c.idx];
                    double d = obb_exact_dist_obb(ego_obb, ao.obb);
                    if (any_hit && d > best_dist + 1e-6) {
                        if (prof2) prof_roll_obs_ms += (now_ms() - t_c0);
                        continue;
                    }
                    bool hit = c.known_hit || (d == 0.0);
                    if (!hit) {
                        const OBB2D ob_loc = shift_obb(ao.obb, -q_view.ox, -q_view.oy);
                        for (int ei = 0; ei < q_view.n_extra && !hit; ++ei) {
                            if (obb_exact_intersects_obb(q_view.extra_segs[ei], ob_loc)) hit = true;
                        }
                        for (int ei = 0; ei < q_view.n_extra_sec && !hit; ++ei) {
                            if (obb_exact_intersects_sector(ob_loc, q_view.extra_sectors[ei])) hit = true;
                        }
                    }
                    if (!hit) {
                        if (prof2) prof_roll_obs_ms += (now_ms() - t_c0);
                        continue;
                    }
                    if (!math_exact && d > 0.0) {
                        if (!has_ego_corners) {
                            fill_box_corners_native(step_ego_cx, step_ego_cy, step_ego_h, vp.width, vp.length, ego_corners);
                            has_ego_corners = true;
                        }
                        double obs_c[8];
                        fill_box_corners_native(ao.cx, ao.cy, ao.heading, ao.w, ao.l, obs_c);
                        d = geos_box_box_dist_native(ego_corners, obs_c);
                    }
                    const double yc = 0.5 * (ao.obb.miny + ao.obb.maxy);
                    if (!any_hit || d < best_dist || (d == 0.0 && best_dist == 0.0 && yc < best_zero_yc)) {
                        any_hit = true;
                        best_is_red = false;
                        best_obs_idx = c.idx;
                        best_dist = d;
                        if (d == 0.0) best_zero_yc = yc;
                    }
                    if (prof2) prof_roll_obs_ms += (now_ms() - t_c0);
                } else {
                    if (prof2) ++prof_red_evals;
                    const uint32_t lci = c.idx;
                    const auto& rpoly = cmap.lane_connectors[lci].poly;
                    bool hit = c.known_hit;
                    double d_ego = -1.0;
                    if (!hit && c.d_lb == 0.0) {
                        if (cmap.poly_intersects_obb(rpoly, step_ego_cx, step_ego_cy, ego_hl, ego_hw, ech, esh)) {
                            hit = true;
                            d_ego = 0.0;
                        }
                    }
                    if (!hit) {
                        for (int ei = 0; ei < q_view.n_extra && !hit; ++ei) {
                            const auto& seg = q_view.extra_segs[ei];
                            if (rpoly.bbox.maxx < seg.minx + q_view.ox || rpoly.bbox.minx > seg.maxx + q_view.ox ||
                                rpoly.bbox.maxy < seg.miny + q_view.oy || rpoly.bbox.miny > seg.maxy + q_view.oy) {
                                continue;
                            }
                            if (cmap.poly_intersects_obb(
                                    rpoly, seg.cx + q_view.ox, seg.cy + q_view.oy, seg.hx, seg.hy, seg.ux, seg.uy)) {
                                hit = true;
                            }
                        }
                        for (int ei = 0; ei < q_view.n_extra_sec && !hit; ++ei) {
                            if (native_poly_intersects_sector(cmap, rpoly, q_view.extra_sectors[ei], q_view.ox, q_view.oy)) {
                                hit = true;
                            }
                        }
                    }
                    if (!hit) {
                        if (prof2) prof_roll_red_ms += (now_ms() - t_c0);
                        continue;
                    }
                    if (d_ego < 0.0) {
                        d_ego = cmap.poly_distance_to_obb(
                            rpoly, step_ego_cx, step_ego_cy, ego_hl, ego_hw, ech, esh,
                            any_hit ? (best_dist + 1e-5) : 1e300);
                    }
                    const double yc = 0.5 * (rpoly.bbox.miny + rpoly.bbox.maxy);
                    if (!any_hit || d_ego < best_dist || (d_ego == 0.0 && best_dist == 0.0 && yc < best_zero_yc)) {
                        any_hit = true;
                        best_is_red = true;
                        best_dist = d_ego;
                        if (d_ego == 0.0) best_zero_yc = yc;
                    }
                    if (prof2) prof_roll_red_ms += (now_ms() - t_c0);
                }
            }

            if (any_hit) {
                lead_prog = best_dist;
                lead_lr = 0.0;
                if (best_is_red) {
                    lead_vel = 0.0;
                } else {
                    const auto& bo = act_obs[best_obs_idx];
                    if (bo.is_agent) {
                        const double rel_h = math_exact ? angle_diff_exact(bo.heading, step_ego_h)
                                                        : principal_value_py(bo.heading - step_ego_h);
                        lead_vel = std::cos(rel_h) * bo.speed;
                    } else {
                        lead_vel = 0.0;
                    }
                }
            } else {
                lead_prog = ego_path.end_p - idm_p;
                lead_vel = 0.0;
                lead_lr = ego_hl;
            }
            has_prev_roll = true;
            prev_roll_p = idm_p;
            prev_roll_cx = step_ego_cx;
            prev_roll_cy = step_ego_cy;
            prev_roll_h = step_ego_h;
            prev_lead_prog = lead_prog;
            prev_lead_vel = lead_vel;
            prev_lead_lr = lead_lr;
            }

            double dp = 0.0, nv = 0.0;
            step_idm_policy(
                idm_v, lead_prog, lead_vel, lead_lr,
                target_velocity, cfg.min_gap_to_lead_agent, cfg.headway_time,
                cfg.accel_max, cfg.decel_max, step_dt, math_exact, dp, nv);
            idm_p += dp;
            idm_v = nv;
            cur_t_us = next_t_us;

            write_sample(static_cast<size_t>(step + 1), cur_t_us, idm_p, step_ego_cx, step_ego_cy, step_ego_h);
        }

        // Unwrap planned trajectory headings for LQR resampling
        out_traj.h_unw[0] = out_traj.h_raw[0];
        double off = 0.0;
        for (size_t i = 1; i < n_tot; ++i) {
            const double dd = out_traj.h_raw[i] - out_traj.h_raw[i - 1];
            const double ddmod = std::fmod(dd + kPi, kTwoPi);
            double adj = (ddmod < 0.0) ? (ddmod + kTwoPi) - kPi : (ddmod - kPi);
            if (adj == -kPi && dd > 0.0) adj = kPi;
            if (std::fabs(dd) >= kPi) off += (adj - dd);
            out_traj.h_unw[i] = out_traj.h_raw[i] + off;
        }
    }
};

// ---------------------------------------------------------------------------
// Native IDMAgents + IDMAgentManager (R mode: reactive agents!)
// ---------------------------------------------------------------------------
struct NativeIdmAgent {
    uint64_t track_lo{0};
    uint64_t track_hi{0};
    uint64_t box_lo{0};
    uint64_t box_hi{0};
    int64_t initial_ts_us{0};
    uint8_t track_nbytes{8};
    uint8_t box_nbytes{0};
    double width{0.0};
    double length{0.0};
    double height{0.0};
    double half_w{0.0};
    double half_l{0.0};
    double progress{0.0};
    double velocity{0.0};
    double target_velocity{10.0};
    double min_gap{1.0};
    double headway_time{1.5};
    double accel_max{1.0};
    double decel_max{2.0};
    double min_path_len{20.0};

    // Current pose (path.interp_pose for observation/heading) & occupancy box pose (Step 0 uses snapped baseline pose!)
    double cx{0.0}, cy{0.0}, h{0.0};
    double occ_cx{0.0}, occ_cy{0.0}, occ_h{0.0};
    OBB2D obb{};

    // Route deque (max_route_len = 5, unified edge_ids)
    std::deque<uint32_t> route;
    NativeInterpPath path{};

    // Projected footprint cache (ExactCorridor + lazy union-free GEOS geoms for rare curved arc cases!)
    ExactCorridor proj_corr{};
    std::vector<double> proj_abs_pts;
    double env[4]{0.0, 0.0, 0.0, 0.0};
    bool proj_corr_straight{true};
    bool proj_corr_gentle{true};
    bool proj_corr_geos_unsimplified{true};
    bool proj_corr_endcap_safe{true};
    bool has_proj_corr{false};
    bool proj_abs_valid{false};
    double proj_s{0.0}, proj_e{0.0};
    double cached_bp{std::numeric_limits<double>::quiet_NaN()};
    double cached_proj_s{std::numeric_limits<double>::quiet_NaN()};
    double cached_proj_e{std::numeric_limits<double>::quiet_NaN()};
    bool alive{true};
    void* cached_geos_buf{nullptr};
    void* cached_geos_box{nullptr};

    void clear_cached_geos(void* gctx) noexcept {
        if (cached_geos_buf && gctx) {
            g_geos.geom_destroy(gctx, cached_geos_buf);
        }
        if (cached_geos_box && gctx) {
            g_geos.geom_destroy(gctx, cached_geos_box);
        }
        cached_geos_buf = nullptr;
        cached_geos_box = nullptr;
    }

    void refresh_env() noexcept {
        if (has_proj_corr && proj_corr.minx <= proj_corr.maxx) {
            env[0] = std::min(obb.minx, proj_corr.minx);
            env[1] = std::min(obb.miny, proj_corr.miny);
            env[2] = std::max(obb.maxx, proj_corr.maxx);
            env[3] = std::max(obb.maxy, proj_corr.maxy);
        } else {
            env[0] = obb.minx;
            env[1] = obb.miny;
            env[2] = obb.maxx;
            env[3] = obb.maxy;
        }
    }

    void ensure_proj_abs_pts() {
        if (proj_abs_valid || !has_proj_corr) return;
        thread_local std::vector<double> rel_xy;
        Py_ssize_t m = 0;
        const double ox = path.xy[0], oy = path.xy[1];
        slice_path_range_rel_tl(
            path.prog.data(), path.xy.data(), static_cast<Py_ssize_t>(path.prog.size()),
            proj_s, proj_e, ox, oy, rel_xy, m);
        proj_abs_pts.resize(static_cast<size_t>(2 * m));
        for (Py_ssize_t i = 0; i < m; ++i) {
            proj_abs_pts[static_cast<size_t>(2 * i)] = rel_xy[static_cast<size_t>(2 * i)] + ox;
            proj_abs_pts[static_cast<size_t>(2 * i + 1)] = rel_xy[static_cast<size_t>(2 * i + 1)] + oy;
        }
        proj_abs_valid = true;
    }

    void* get_or_build_geos_buf(void* gctx) {
        if (cached_geos_buf) return cached_geos_buf;
        if (!gctx || !has_proj_corr) return nullptr;
        ensure_proj_abs_pts();
        if (proj_abs_pts.size() >= 4) {
            cached_geos_buf = make_buffer_geos(
                gctx, proj_abs_pts.data(), static_cast<Py_ssize_t>(proj_abs_pts.size() / 2), half_w, 2);
        }
        return cached_geos_buf;
    }

    void* get_or_build_geos_box(void* gctx) noexcept {
        if (cached_geos_box) return cached_geos_box;
        if (!gctx) return nullptr;
        cached_geos_box = make_box_geos(gctx, occ_cx, occ_cy, occ_h, width, length, false);
        return cached_geos_box;
    }

    void update_pose_and_corr(bool math_exact, bool build_corr, void* gctx = nullptr, bool force_rebuild = false) {
        const double bp = path.clamp(progress);
        const double new_ps = build_corr ? path.clamp(progress - half_l) : 0.0;
        const double new_pe = build_corr ? path.clamp(progress + half_l + velocity * headway_time) : 0.0;
        if (!force_rebuild && bp == cached_bp &&
            (!build_corr || (has_proj_corr && new_ps == cached_proj_s && new_pe == cached_proj_e))) {
            return;
        }
        if (cached_geos_buf || cached_geos_box) {
            clear_cached_geos(gctx ? gctx : get_thread_local_geos_ctx());
        }
        path.interp_pose(bp, math_exact, cx, cy, h);
        occ_cx = cx;
        occ_cy = cy;
        occ_h = h;
        const double ch = std::cos(h), sh = std::sin(h);
        obb = make_obb(cx, cy, half_l, half_w, ch, sh);
        cached_bp = bp;
        if (build_corr) {
            proj_s = new_ps;
            proj_e = new_pe;
            cached_proj_s = new_ps;
            cached_proj_e = new_pe;
            proj_corr.build_slice_from_precomputed(
                path.pre_segs, path.prog.data(), path.xy.data(), static_cast<Py_ssize_t>(path.prog.size()),
                proj_s, proj_e, half_w);
            proj_corr_straight = corridor_is_straight(proj_corr);
            proj_corr_gentle = corridor_is_gentle(proj_corr);
            proj_corr_geos_unsimplified = corridor_geos_unsimplified(proj_corr);
            proj_corr_endcap_safe = corridor_endcap_safe(proj_corr);
            proj_abs_valid = false;
            has_proj_corr = true;
        }
        refresh_env();
    }

    [[nodiscard]] NativeBoxObj to_box_obj() const noexcept {
        NativeBoxObj b{};
        b.track_lo = track_lo;
        b.track_hi = track_hi;
        b.box_lo = box_lo;
        b.box_hi = box_hi;
        b.ts_us = initial_ts_us;
        b.track_nbytes = track_nbytes;
        b.box_nbytes = box_nbytes;
        b.cx = cx;
        b.cy = cy;
        b.yaw = h;
        b.width = width;
        b.length = length;
        b.height = height;
        b.vx = velocity * std::cos(h);
        b.vy = velocity * std::sin(h);
        b.type = NativeObjType::VEHICLE;
        b.is_agent = true;
        return b;
    }
};

class NativeIdmAgentManager {
public:
    NativeIdmAgentsConfig cfg{};
    bool math_exact{false};
    std::vector<NativeIdmAgent> agents;

    ~NativeIdmAgentManager() {
        void* gctx = nullptr;
        for (auto& ag : agents) {
            if (ag.cached_geos_buf || ag.cached_geos_box) {
                if (!gctx) gctx = get_thread_local_geos_ctx();
                ag.clear_cached_geos(gctx);
            }
        }
    }

    static void extract_open_loop(
        const NativeIdmAgentsConfig& icfg,
        const NativeBoxObj* objs,
        size_t n_objs,
        std::vector<NativeBoxObj>& out) {
        out.clear();
        if (icfg.open_loop_types_order.empty()) return;
        // Preserve exact type-grouped order of TrackedObjects.get_tracked_objects_of_types!
        for (NativeObjType want : icfg.open_loop_types_order) {
            for (size_t i = 0; i < n_objs; ++i) {
                if (objs[i].type == want) out.push_back(objs[i]);
            }
        }
    }

    void initialize(
        const NativeIdmAgentsConfig& icfg,
        const NativeVehicleParams& vp,
        const NativeEgoState& ego0,
        const NativeBoxObj* objs0,
        size_t n_objs0,
        const NativeCityMap& cmap,
        bool is_math_exact) {
        cfg = icfg;
        math_exact = is_math_exact;
        agents.clear();

        // Build initial collision occupancy (open-loop objects + ego0)
        std::vector<NativeBoxObj> ol0;
        extract_open_loop(cfg, objs0, n_objs0, ol0);
        std::vector<OBB2D> init_occ;
        init_occ.reserve(ol0.size() + 64);
        for (const auto& o : ol0) {
            init_occ.push_back(make_obb(o.cx, o.cy, 0.5 * o.length, 0.5 * o.width, std::cos(o.yaw), std::sin(o.yaw)));
        }
        init_occ.push_back(make_obb(
            ego0.cx, ego0.cy, 0.5 * vp.length, 0.5 * vp.width, std::cos(ego0.ra_h), std::sin(ego0.ra_h)));

        const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
        std::vector<uint32_t> cand_lanes, cand_lcs;
        std::vector<std::pair<uint64_t, uint64_t>> seen_tokens;
        seen_tokens.reserve(64);

        // Exact upstream loop-variable mutation: `target_velocity = route.speed_limit_mps or target_velocity`!
        double running_tv = cfg.target_velocity;
        std::vector<double> tmp_xy, tmp_h;

        for (size_t i = 0; i < n_objs0; ++i) {
            const auto& ob = objs0[i];
            if (ob.type != NativeObjType::VEHICLE) continue;
            bool dup = false;
            for (const auto& st : seen_tokens) {
                if (st.first == ob.track_lo && st.second == ob.track_hi) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            // get_starting_segment
            uint32_t best_eid = UINT32_MAX;
            double best_px = 0.0, best_py = 0.0, best_ph = 0.0, best_ps = 0.0;
            if (cmap.is_in_lanes(ob.cx, ob.cy)) {
                cmap.get_all_lanes_at(ob.cx, ob.cy, cand_lanes);
                if (!cand_lanes.empty()) {
                    double min_hd = std::numeric_limits<double>::infinity();
                    for (uint32_t li : cand_lanes) {
                        const int32_t bi = cmap.lanes[li].baseline_idx;
                        if (bi < 0) continue;
                        double px = 0.0, py = 0.0, ph = 0.0, ps = 0.0;
                        cmap.baseline_nearest_pose(bi, ob.cx, ob.cy, px, py, ph, ps);
                        const double hd = std::fabs(ph - ob.yaw);
                        if (hd < min_hd) {
                            min_hd = hd;
                            best_eid = li;
                            best_px = px; best_py = py; best_ph = ph; best_ps = ps;
                        }
                    }
                }
            } else if (cmap.is_in_intersection(ob.cx, ob.cy)) {
                cmap.get_all_lcs_at(ob.cx, ob.cy, cand_lcs);
                if (!cand_lcs.empty()) {
                    double min_hd = std::numeric_limits<double>::infinity();
                    for (uint32_t lci : cand_lcs) {
                        const int32_t bi = cmap.lane_connectors[lci].baseline_idx;
                        if (bi < 0) continue;
                        double px = 0.0, py = 0.0, ph = 0.0, ps = 0.0;
                        cmap.baseline_nearest_pose(bi, ob.cx, ob.cy, px, py, ph, ps);
                        const double hd = std::fabs(ph - ob.yaw);
                        if (hd < min_hd) {
                            min_hd = hd;
                            best_eid = n_lanes + lci;
                            best_px = px; best_py = py; best_ph = ph; best_ps = ps;
                        }
                    }
                }
            }
            if (best_eid == UINT32_MAX) continue;

            const OBB2D snapped = make_obb(
                best_px, best_py, 0.5 * ob.length, 0.5 * ob.width, std::cos(best_ph), std::sin(best_ph));
            bool collides = false;
            for (const auto& eo : init_occ) {
                if (obb_exact_intersects_obb(snapped, eo)) {
                    collides = true;
                    break;
                }
            }
            if (collides) continue;

            seen_tokens.emplace_back(ob.track_lo, ob.track_hi);
            init_occ.push_back(snapped);

            // Speed limit update (exact loop-var mutation!)
            if (best_eid < n_lanes) {
                if (cmap.lanes[best_eid].has_speed_limit && cmap.lanes[best_eid].speed_limit_mps != 0.0) {
                    running_tv = cmap.lanes[best_eid].speed_limit_mps;
                }
            } else {
                const auto& lc = cmap.lane_connectors[best_eid - n_lanes];
                if (lc.has_speed_limit && lc.speed_limit_mps != 0.0) {
                    running_tv = lc.speed_limit_mps;
                }
            }

            NativeIdmAgent ag{};
            ag.track_lo = ob.track_lo;
            ag.track_hi = ob.track_hi;
            ag.box_lo = ob.box_lo;
            ag.box_hi = ob.box_hi;
            ag.initial_ts_us = (ob.ts_us != 0) ? ob.ts_us : ego0.time_us;
            ag.track_nbytes = ob.track_nbytes;
            ag.box_nbytes = ob.box_nbytes;
            ag.width = ob.width;
            ag.length = ob.length;
            ag.height = ob.height;
            ag.half_w = 0.5 * ob.width;
            ag.half_l = 0.5 * ob.length;
            ag.progress = best_ps;
            ag.velocity = (std::isnan(ob.vx) || std::isnan(ob.vy)) ? ego0.speed() : std::hypot(ob.vx, ob.vy);
            ag.target_velocity = running_tv;
            ag.min_gap = cfg.min_gap_to_lead_agent;
            ag.headway_time = cfg.headway_time;
            ag.accel_max = cfg.accel_max;
            ag.decel_max = cfg.decel_max;
            ag.min_path_len = cfg.minimum_path_length;
            ag.route.push_back(best_eid);
            tmp_xy.clear();
            tmp_h.clear();
            append_edge_baseline(cmap, best_eid, tmp_xy, tmp_h);
            ag.path.build_from_states(tmp_xy, tmp_h, ag.half_w, math_exact);
            // Match upstream IDMAgent.__init__ + get_observation() on Frame 0:
            //  - occupancy_map starts with `box_on_baseline` (`snapped`) until Step 0 propagates,
            //  - agent.to_se2() / snapshot_active_obs evaluates `ag.path.interp_pose(clamp(progress))`!
            double px0 = best_px, py0 = best_py, ph0 = best_ph;
            if (ag.path.prog.size() >= 2) {
                ag.path.interp_pose(ag.path.clamp(ag.progress), math_exact, px0, py0, ph0);
            }
            ag.cx = px0;
            ag.cy = py0;
            ag.h = ph0;
            ag.occ_cx = best_px;
            ag.occ_cy = best_py;
            ag.occ_h = best_ph;
            ag.obb = snapped;
            ag.has_proj_corr = false;
            ag.proj_corr_straight = true;
            ag.alive = true;
            ag.refresh_env();
            agents.push_back(std::move(ag));
        }
    }

    void snapshot_active_obs(
        const NativeBoxObj* db_objs, size_t n_db_objs, std::vector<NativeBoxObj>& out) const {
        out.clear();
        out.reserve(agents.size() + 32);
        for (const auto& ag : agents) {
            if (ag.alive) out.push_back(ag.to_box_obj());
        }
        if (!cfg.open_loop_types_order.empty()) {
            for (NativeObjType want : cfg.open_loop_types_order) {
                for (size_t i = 0; i < n_db_objs; ++i) {
                    if (db_objs[i].type == want) out.push_back(db_objs[i]);
                }
            }
        }
    }

    mutable double prof_route_ms{0.0};
    mutable double prof_qv_ms{0.0};
    mutable double prof_ol_ms{0.0};
    mutable double prof_ag_ms{0.0};
    mutable double prof_ag_str_ms{0.0};
    mutable double prof_ag_else_ms{0.0};
    mutable double prof_ag_inter_ms{0.0};
    mutable double prof_ag_def_ms{0.0};
    mutable double prof_ag_fast_ms{0.0};
    mutable double prof_ag_sqz_ms{0.0};
    mutable double prof_ag_geo_ms{0.0};
    mutable double prof_sl_ms{0.0};
    mutable double prof_upd_ms{0.0};
    mutable uint64_t prof_geos_q{0};
    mutable uint64_t prof_geos_d{0};
    mutable uint64_t prof_sl_cnt{0};

    void propagate_step(
        const NativeEgoState& ego_state,
        const NativeVehicleParams& vp,
        double tspan,
        const NativeTlEntry* tl_ptr,
        size_t n_tl,
        const NativeBoxObj* db_objs,
        size_t n_db_objs,
        const NativeCityMap& cmap,
        bool prof2 = false) {
        auto now_ms = []() noexcept -> double {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
        const double ego_spd = ego_state.speed();
        const double ego_ra_h = ego_state.ra_h;
        const OBB2D ego_obb = make_obb(
            ego_state.cx, ego_state.cy, 0.5 * vp.length, 0.5 * vp.width,
            std::cos(ego_state.ra_h), std::sin(ego_state.ra_h));

        // 1. Extract open-loop detections + OBBs + build exact single-assignment 16x16 spatial buckets!
        thread_local std::vector<NativeBoxObj> ol_objs;
        thread_local std::vector<OBB2D> ol_obbs;
        extract_open_loop(cfg, db_objs, n_db_objs, ol_objs);
        const size_t n_ol = ol_objs.size();
        ol_obbs.resize(n_ol);
        double ol_gx0 = std::numeric_limits<double>::infinity(), ol_gy0 = std::numeric_limits<double>::infinity();
        double ol_gx1 = -std::numeric_limits<double>::infinity(), ol_gy1 = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n_ol; ++i) {
            const auto& o = ol_objs[i];
            ol_obbs[i] = make_obb(o.cx, o.cy, 0.5 * o.length, 0.5 * o.width, std::cos(o.yaw), std::sin(o.yaw));
            if (o.cx < ol_gx0) ol_gx0 = o.cx;
            if (o.cx > ol_gx1) ol_gx1 = o.cx;
            if (o.cy < ol_gy0) ol_gy0 = o.cy;
            if (o.cy > ol_gy1) ol_gy1 = o.cy;
        }
        struct OlBucket {
            double minx, miny, maxx, maxy;
            uint32_t start, count;
        };
        constexpr int kOlGrid = 16;
        constexpr int kOlCells = kOlGrid * kOlGrid;
        thread_local std::vector<uint32_t> ol_sorted_idx;
        thread_local std::vector<OlBucket> ol_active_buckets;
        const bool use_ol_grid = (n_ol >= 48U);
        if (use_ol_grid) {
            uint32_t counts[kOlCells]{};
            double bminx[kOlCells], bminy[kOlCells], bmaxx[kOlCells], bmaxy[kOlCells];
            for (int b = 0; b < kOlCells; ++b) {
                bminx[b] = bminy[b] = std::numeric_limits<double>::infinity();
                bmaxx[b] = bmaxy[b] = -std::numeric_limits<double>::infinity();
            }
            const double span_x = std::max(1.0, ol_gx1 - ol_gx0);
            const double span_y = std::max(1.0, ol_gy1 - ol_gy0);
            const double inv_sx = static_cast<double>(kOlGrid) / (span_x + 1e-6);
            const double inv_sy = static_cast<double>(kOlGrid) / (span_y + 1e-6);
            thread_local std::vector<uint8_t> ol_cell_of;
            ol_cell_of.resize(n_ol);
            for (size_t i = 0; i < n_ol; ++i) {
                int gx = static_cast<int>((ol_objs[i].cx - ol_gx0) * inv_sx);
                int gy = static_cast<int>((ol_objs[i].cy - ol_gy0) * inv_sy);
                if (gx < 0) gx = 0; else if (gx >= kOlGrid) gx = kOlGrid - 1;
                if (gy < 0) gy = 0; else if (gy >= kOlGrid) gy = kOlGrid - 1;
                const int c = gy * kOlGrid + gx;
                ol_cell_of[i] = static_cast<uint8_t>(c);
                ++counts[c];
                const auto& ob = ol_obbs[i];
                if (ob.minx < bminx[c]) bminx[c] = ob.minx;
                if (ob.miny < bminy[c]) bminy[c] = ob.miny;
                if (ob.maxx > bmaxx[c]) bmaxx[c] = ob.maxx;
                if (ob.maxy > bmaxy[c]) bmaxy[c] = ob.maxy;
            }
            uint32_t offs[kOlCells];
            uint32_t cur_off = 0;
            ol_active_buckets.clear();
            for (int c = 0; c < kOlCells; ++c) {
                offs[c] = cur_off;
                if (counts[c] > 0) {
                    ol_active_buckets.push_back(OlBucket{bminx[c], bminy[c], bmaxx[c], bmaxy[c], cur_off, counts[c]});
                    cur_off += counts[c];
                }
            }
            ol_sorted_idx.resize(n_ol);
            for (size_t i = 0; i < n_ol; ++i) {
                ol_sorted_idx[offs[ol_cell_of[i]]++] = static_cast<uint32_t>(i);
            }
        }

        // 2. Filter out-of-range agents (using current to_se2() pose!)
        const double r2 = cfg.radius * cfg.radius;
        for (auto& ag : agents) {
            if (!ag.alive) continue;
            // Ensure current pose reflects latest progress
            double px = ag.cx, py = ag.cy, ph = ag.h;
            if (!ag.has_proj_corr) {
                // Step 0 -> 1: upstream calls agent.to_se2() which evaluates path at bounded progress!
                ag.path.interp_pose(ag.path.clamp(ag.progress), math_exact, px, py, ph);
                ag.cx = px;
                ag.cy = py;
                ag.h = ph;
            }
            const double dx = ego_state.cx - px;
            const double dy = ego_state.cy - py;
            if (dx * dx + dy * dy > r2) {
                ag.alive = false;
            }
        }

        // 3. Build sorted red & green LC fid sets
        thread_local std::vector<int64_t> red_fids, green_fids;
        red_fids.clear();
        green_fids.clear();
        for (size_t i = 0; i < n_tl; ++i) {
            if (tl_ptr[i].status == NativeTlStatus::RED) red_fids.push_back(tl_ptr[i].lc_fid);
            else if (tl_ptr[i].status == NativeTlStatus::GREEN) green_fids.push_back(tl_ptr[i].lc_fid);
        }
        std::sort(red_fids.begin(), red_fids.end());
        red_fids.erase(std::unique(red_fids.begin(), red_fids.end()), red_fids.end());
        std::sort(green_fids.begin(), green_fids.end());
        green_fids.erase(std::unique(green_fids.begin(), green_fids.end()), green_fids.end());

        auto in_sorted = [](const std::vector<int64_t>& v, int64_t k) noexcept -> bool {
            return std::binary_search(v.begin(), v.end(), k);
        };

        thread_local std::vector<uint32_t> sel_out;
        thread_local std::vector<uint32_t> rel_sls;
        thread_local std::vector<double> ext_xy, ext_h, q_pts_xy;
        CorridorSliceView q_view{};

        // 4. Sequentially propagate each alive agent (exact in-place order matching IDMAgentManager!)
        for (size_t ai = 0; ai < agents.size(); ++ai) {
            auto& ag = agents[ai];
            if (!ag.alive || ag.path.prog.size() < 2) continue;

            // 4a. plan_route
            const double ta_r0 = prof2 ? now_ms() : 0.0;
            bool route_extended = false;
            while ((ag.path.end_p - ag.progress) < (ag.min_path_len + ag.target_velocity * ag.headway_time)) {
                const uint32_t end_eid = ag.route.back();
                sel_out.clear();
                if (end_eid < n_lanes) {
                    const auto& ln = cmap.lanes[end_eid];
                    for (uint32_t oi = 0; oi < ln.out_lc_count; ++oi) {
                        const uint32_t lci = cmap.lane_out_lcs[ln.out_lc_start + oi];
                        const auto& lc = cmap.lane_connectors[lci];
                        if (lc.has_traffic_lights) {
                            if (in_sorted(green_fids, lc.fid)) sel_out.push_back(n_lanes + lci);
                        } else {
                            if (!in_sorted(red_fids, lc.fid)) sel_out.push_back(n_lanes + lci);
                        }
                    }
                } else {
                    const auto& lc = cmap.lane_connectors[end_eid - n_lanes];
                    if (lc.out_lane_idx >= 0) {
                        const uint32_t lni = static_cast<uint32_t>(lc.out_lane_idx);
                        // Lanes never have traffic lights
                        if (!in_sorted(red_fids, cmap.lanes[lni].fid)) {
                            sel_out.push_back(lni);
                        }
                    }
                }
                if (sel_out.empty()) break;
                uint32_t best_next = sel_out[0];
                double min_curv = std::numeric_limits<double>::infinity();
                for (uint32_t cand_eid : sel_out) {
                    const int32_t bi = cmap.edge_baseline_idx(cand_eid);
                    const double cv = (bi >= 0) ? std::fabs(cmap.baseline_curvature_at(bi, 0.0)) : 0.0;
                    if (cv < min_curv) {
                        min_curv = cv;
                        best_next = cand_eid;
                    }
                }
                if (!route_extended && ag.has_proj_corr) {
                    // Snapshot proj_abs_pts from the OLD path BEFORE trim_up_to_states resets progress to 0.0!
                    ag.ensure_proj_abs_pts();
                }
                if (ag.route.size() >= 5) ag.route.pop_front();
                ag.route.push_back(best_next);
                ag.path.trim_up_to_states(ag.path.clamp(ag.progress), math_exact, ext_xy, ext_h);
                append_edge_baseline(cmap, best_next, ext_xy, ext_h);
                ag.path.build_from_states(ext_xy, ext_h, ag.half_w, math_exact);
                ag.progress = 0.0;
                route_extended = true;
            }
            if (route_extended) {
                ag.cached_bp = std::numeric_limits<double>::quiet_NaN();
            }

            // 4b. Relevant stop lines for RED LCs in ag.route
            rel_sls.clear();
            if (!red_fids.empty()) {
                for (uint32_t eid : ag.route) {
                    if (eid < n_lanes) continue;
                    const auto& lc = cmap.lane_connectors[eid - n_lanes];
                    if (!in_sorted(red_fids, lc.fid)) continue;
                    for (uint32_t si = 0; si < lc.sl_count; ++si) {
                        const uint32_t sl_idx = cmap.lc_stop_lines[lc.sl_start + si];
                        if (std::find(rel_sls.begin(), rel_sls.end(), sl_idx) == rel_sls.end()) {
                            rel_sls.push_back(sl_idx);
                        }
                    }
                }
            }

            // 4c. Update policy target_velocity from end_segment speed limit
            {
                const uint32_t end_eid = ag.route.back();
                double sl = 0.0;
                bool has_sl = false;
                if (end_eid < n_lanes) {
                    has_sl = cmap.lanes[end_eid].has_speed_limit;
                    sl = cmap.lanes[end_eid].speed_limit_mps;
                } else {
                    has_sl = cmap.lane_connectors[end_eid - n_lanes].has_speed_limit;
                    sl = cmap.lane_connectors[end_eid - n_lanes].speed_limit_mps;
                }
                if (has_sl && sl > 0.0) ag.target_velocity = sl;
            }

            // 4d. Build path-to-go corridor view & unified AABB-sorted candidate list!
            const double ta_qv0 = prof2 ? now_ms() : 0.0;
            if (prof2) prof_route_ms += (ta_qv0 - ta_r0);
            const double bp = ag.path.clamp(ag.progress);
            const Py_ssize_t pn = static_cast<Py_ssize_t>(ag.path.prog.size());
            q_view.build_tail_flat(ag.path.pre_segs, ag.path.prog.data(), ag.path.xy.data(), pn, bp, ag.half_w);

            const bool q_gentle_curve = slice_view_is_gentle(q_view);
            const bool q_geos_unsimplified = slice_view_geos_unsimplified(q_view);
            const bool q_endcap_safe = slice_view_endcap_safe(q_view);
            const bool self_local_gentle =
                math_exact || q_gentle_curve ||
                slice_view_local_gentle(q_view, ag.env[0], ag.env[1], ag.env[2], ag.env[3], 1e-3);
            const bool self_is_curved = (!math_exact) && ag.has_proj_corr && (!ag.proj_corr_straight);
            const double q_pad = (math_exact || (q_gentle_curve && q_geos_unsimplified)) ? 0.0 : (ag.half_w * 1.5 + 0.05);
            const double q_minx = q_view.minx - q_pad, q_miny = q_view.miny - q_pad;
            const double q_maxx = q_view.maxx + q_pad, q_maxy = q_view.maxy + q_pad;

            enum class CandKind : uint8_t { EGO = 0, OPEN_LOOP = 1, AGENT = 2, STOP_LINE = 3 };
            struct AgentCand {
                double d_lb;
                uint32_t idx;
                CandKind kind;
            };
            thread_local std::vector<AgentCand> a_cands;
            a_cands.clear();
            const double ego_b[4] = {ego_obb.minx, ego_obb.miny, ego_obb.maxx, ego_obb.maxy};
            if (!(ego_b[2] < q_minx || ego_b[0] > q_maxx || ego_b[3] < q_miny || ego_b[1] > q_maxy)) {
                a_cands.push_back(AgentCand{aabb_dist(ag.env, ego_b), 0U, CandKind::EGO});
            }
            if (use_ol_grid) {
                for (const auto& bk : ol_active_buckets) {
                    if (bk.maxx < q_minx || bk.minx > q_maxx || bk.maxy < q_miny || bk.miny > q_maxy) continue;
                    const uint32_t end_i = bk.start + bk.count;
                    for (uint32_t idx = bk.start; idx < end_i; ++idx) {
                        const uint32_t oi = ol_sorted_idx[idx];
                        const auto& ob = ol_obbs[oi];
                        if (ob.maxx < q_minx || ob.minx > q_maxx || ob.maxy < q_miny || ob.miny > q_maxy) continue;
                        const double cb[4] = {ob.minx, ob.miny, ob.maxx, ob.maxy};
                        a_cands.push_back(AgentCand{aabb_dist(ag.env, cb), oi, CandKind::OPEN_LOOP});
                    }
                }
            } else {
                for (size_t oi = 0; oi < ol_obbs.size(); ++oi) {
                    const auto& ob = ol_obbs[oi];
                    if (ob.maxx < q_minx || ob.minx > q_maxx || ob.maxy < q_miny || ob.miny > q_maxy) continue;
                    const double cb[4] = {ob.minx, ob.miny, ob.maxx, ob.maxy};
                    a_cands.push_back(AgentCand{aabb_dist(ag.env, cb), static_cast<uint32_t>(oi), CandKind::OPEN_LOOP});
                }
            }
            for (size_t oj = 0; oj < agents.size(); ++oj) {
                if (oj == ai || !agents[oj].alive) continue;
                const double* cb = agents[oj].env;
                if (cb[2] < q_minx || cb[0] > q_maxx || cb[3] < q_miny || cb[1] > q_maxy) continue;
                a_cands.push_back(AgentCand{aabb_dist(ag.env, cb), static_cast<uint32_t>(oj), CandKind::AGENT});
            }
            for (uint32_t sl_idx : rel_sls) {
                const auto& bb = cmap.stop_lines[sl_idx].poly.bbox;
                if (bb.maxx < q_minx || bb.minx > q_maxx || bb.maxy < q_miny || bb.miny > q_maxy) continue;
                const double sb[4] = {bb.minx, bb.miny, bb.maxx, bb.maxy};
                a_cands.push_back(AgentCand{aabb_dist(ag.env, sb), sl_idx, CandKind::STOP_LINE});
            }
            if (a_cands.size() > 1) {
                std::sort(a_cands.begin(), a_cands.end(), [](const AgentCand& a, const AgentCand& b) noexcept {
                    return !std::isnan(a.d_lb) && (std::isnan(b.d_lb) || a.d_lb < b.d_lb);
                });
            }
            if (prof2) prof_qv_ms += (now_ms() - ta_qv0);

            // Lazy GEOS geometries & shrunk self OBBs (only used on rare ambiguous curved hits!)
            void* gctx = nullptr;
            void* q_geos = nullptr;
            bool has_q_pts = false;
            double miter_mult = 1.0;
            auto get_gctx = [&]() -> void* {
                if (!gctx) gctx = get_thread_local_geos_ctx();
                return gctx;
            };
            auto get_self_geos_buf = [&]() -> void* {
                return ag.get_or_build_geos_buf(get_gctx());
            };
            auto get_self_geos_box = [&]() -> void* {
                return ag.get_or_build_geos_box(get_gctx());
            };
            auto ensure_q_pts = [&]() {
                if (!has_q_pts) {
                    ag.path.trim_up_to_global_xy(bp, q_pts_xy);
                    miter_mult = compute_polyline_miter_mult_native(q_pts_xy.data(), q_pts_xy.size() / 2);
                    has_q_pts = true;
                }
            };
            auto ensure_q_geos = [&]() -> bool {
                if (q_geos) return true;
                if (!get_gctx()) return false;
                ensure_q_pts();
                if (prof2) ++prof_geos_q;
                q_geos = make_buffer_geos(
                    gctx, q_pts_xy.data(), static_cast<Py_ssize_t>(q_pts_xy.size() / 2), ag.half_w, 2);
                return q_geos != nullptr;
            };

            const bool self_has_in = (ag.half_l > 2e-4 && ag.half_w > 2e-4);
            const OBB2D self_box_in = self_has_in
                ? make_obb(ag.occ_cx, ag.occ_cy, ag.half_l - 1e-4, ag.half_w - 1e-4, ag.obb.ux, ag.obb.uy)
                : OBB2D{};
            auto prove_strict_zero_box = [&](const OBB2D& cand_in) noexcept -> bool {
                if (cand_in.maxx < ag.env[0] || cand_in.minx > ag.env[2] ||
                    cand_in.maxy < ag.env[1] || cand_in.miny > ag.env[3]) {
                    return false;
                }
                if (self_has_in && obb_intersects_obb_slack(self_box_in, cand_in, -1e-6)) return true;
                if (ag.has_proj_corr && ag.proj_corr_endcap_safe) {
                    const double sox = ag.proj_corr.ox, soy = ag.proj_corr.oy;
                    for (const auto& blk : ag.proj_corr.seg_blocks) {
                        if (blk.maxx + sox < cand_in.minx || blk.minx + sox > cand_in.maxx ||
                            blk.maxy + soy < cand_in.miny || blk.miny + soy > cand_in.maxy) continue;
                        for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                            const auto& so = ag.proj_corr.seg_obbs[static_cast<size_t>(k)];
                            if (so.hx <= 2e-4 || so.hy <= 2e-4) continue;
                            if (so.maxx + sox < cand_in.minx || so.minx + sox > cand_in.maxx ||
                                so.maxy + soy < cand_in.miny || so.miny + soy > cand_in.maxy) continue;
                            const OBB2D so_in = make_obb(so.cx + sox, so.cy + soy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                            if (obb_intersects_obb_slack(so_in, cand_in, -1e-6)) return true;
                        }
                    }
                }
                return false;
            };
            auto prove_strict_zero_agent = [&](const NativeIdmAgent& cand, const OBB2D& cand_in, bool cand_has_in) noexcept -> bool {
                if (cand.env[2] < ag.env[0] || cand.env[0] > ag.env[2] ||
                    cand.env[3] < ag.env[1] || cand.env[1] > ag.env[3]) {
                    return false;
                }
                if (cand_has_in && prove_strict_zero_box(cand_in)) return true;
                if (cand.has_proj_corr && cand.proj_corr_endcap_safe) {
                    const double cox = cand.proj_corr.ox, coy = cand.proj_corr.oy;
                    for (const auto& blk : cand.proj_corr.seg_blocks) {
                        if (blk.maxx + cox < ag.env[0] || blk.minx + cox > ag.env[2] ||
                            blk.maxy + coy < ag.env[1] || blk.miny + coy > ag.env[3]) continue;
                        for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                            const auto& sb = cand.proj_corr.seg_obbs[static_cast<size_t>(k)];
                            if (sb.hx <= 2e-4 || sb.hy <= 2e-4) continue;
                            const OBB2D sb_in = make_obb(sb.cx + cox, sb.cy + coy, sb.hx - 1e-4, sb.hy - 1e-4, sb.ux, sb.uy);
                            if (prove_strict_zero_box(sb_in)) return true;
                        }
                    }
                }
                return false;
            };
            // Pure-C++ 0-ULP exact GEOS distance for disjoint car-following curved corridors!
            auto try_fast_corridor_dist = [&](NativeIdmAgent& cand, double& out_d) -> bool {
                if (!ag.has_proj_corr || !cand.has_proj_corr) return false;
                ag.ensure_proj_abs_pts();
                cand.ensure_proj_abs_pts();
                const size_t sn = ag.proj_abs_pts.size() / 2;
                const size_t cn = cand.proj_abs_pts.size() / 2;
                if (sn < 2 || cn < 2 || !(ag.half_w > 0.0) || !(cand.half_w > 0.0)) return false;
                const double* spts = ag.proj_abs_pts.data();
                size_t s_seg = sn - 2;
                double sax = 0.0, say = 0.0, sbx = 0.0, sby = 0.0, sL = 0.0;
                while (true) {
                    sax = spts[2 * s_seg]; say = spts[2 * s_seg + 1];
                    sbx = spts[2 * s_seg + 2]; sby = spts[2 * s_seg + 3];
                    const double dx = sbx - sax, dy = sby - say;
                    sL = std::sqrt(dx * dx + dy * dy);
                    if (sL > 1e-9) break;
                    if (s_seg == 0) return false;
                    --s_seg;
                }
                const double sux = ag.half_w * (sbx - sax) / sL;
                const double suy = ag.half_w * (sby - say) / sL;
                const double e0ax = sbx - suy, e0ay = sby + sux;
                const double e0bx = sbx + suy, e0by = sby - sux;
                const double s0ax = sax - suy, s0ay = say + sux;
                const double s0bx = sax + suy, s0by = say - sux;
                const double e0_aabb[4] = {
                    std::min(e0ax, e0bx), std::min(e0ay, e0by), std::max(e0ax, e0bx), std::max(e0ay, e0by)};

                const double* cpts = cand.proj_abs_pts.data();
                size_t c_seg = 0;
                double cax = 0.0, cay = 0.0, cbx = 0.0, cby = 0.0, cL = 0.0;
                while (true) {
                    cax = cpts[2 * c_seg]; cay = cpts[2 * c_seg + 1];
                    cbx = cpts[2 * c_seg + 2]; cby = cpts[2 * c_seg + 3];
                    const double dx = cbx - cax, dy = cby - cay;
                    cL = std::sqrt(dx * dx + dy * dy);
                    if (cL > 1e-9) break;
                    if (c_seg + 2 >= cn) return false;
                    ++c_seg;
                }
                const double cux = cand.half_w * (cbx - cax) / cL;
                const double cuy = cand.half_w * (cby - cay) / cL;
                const double e1ax = cax - cuy, e1ay = cay + cux;
                const double e1bx = cax + cuy, e1by = cay - cux;
                const double c1ax = cbx - cuy, c1ay = cby + cux;
                const double c1bx = cbx + cuy, c1by = cby - cux;
                double bc[8];
                fill_box_corners_native(cand.occ_cx, cand.occ_cy, cand.occ_h, cand.width, cand.length, bc);

                double best_fd = std::numeric_limits<double>::infinity();
                bool best_on_cand_int = false;
                const double cand_edges[5][4] = {
                    {e1ax, e1ay, e1bx, e1by},
                    {bc[0], bc[1], bc[2], bc[3]},
                    {bc[2], bc[3], bc[4], bc[5]},
                    {bc[4], bc[5], bc[6], bc[7]},
                    {bc[6], bc[7], bc[0], bc[1]},
                };
                double r = 0.0;
                for (int e = 0; e < 5; ++e) {
                    const double ax = cand_edges[e][0], ay = cand_edges[e][1];
                    const double bx = cand_edges[e][2], by = cand_edges[e][3];
                    double d = geos_pt_seg_dist_native(e0ax, e0ay, ax, ay, bx, by, r);
                    if (d < best_fd) { best_fd = d; best_on_cand_int = (r > 0.0 && r < 1.0); }
                    d = geos_pt_seg_dist_native(e0bx, e0by, ax, ay, bx, by, r);
                    if (d < best_fd) { best_fd = d; best_on_cand_int = (r > 0.0 && r < 1.0); }
                    d = geos_pt_seg_dist_native(ax, ay, e0ax, e0ay, e0bx, e0by, r);
                    if (d < best_fd) { best_fd = d; best_on_cand_int = false; }
                    d = geos_pt_seg_dist_native(bx, by, e0ax, e0ay, e0bx, e0by, r);
                    if (d < best_fd) { best_fd = d; best_on_cand_int = false; }
                }
                if (!(best_fd > 1e-3) || !std::isfinite(best_fd) || best_on_cand_int) return false;

                const double guard = best_fd + 1e-3;
                const double sbox_aabb[4] = {ag.obb.minx, ag.obb.miny, ag.obb.maxx, ag.obb.maxy};
                if (aabb_dist(sbox_aabb, cand.env) <= guard) return false;
                const OBB2D cand_env_obb = make_obb(
                    0.5 * (cand.env[0] + cand.env[2]), 0.5 * (cand.env[1] + cand.env[3]),
                    0.5 * (cand.env[2] - cand.env[0]), 0.5 * (cand.env[3] - cand.env[1]), 1.0, 0.0);
                const double s_ux_u = (sbx - sax) / sL, s_uy_u = (sby - say) / sL;
                if (s_seg > 0) {
                    double prev_ux = s_ux_u, prev_uy = s_uy_u;
                    for (size_t k = s_seg; k > 0; --k) {
                        const double pdx = spts[2 * k] - spts[2 * (k - 1)];
                        const double pdy = spts[2 * k + 1] - spts[2 * (k - 1) + 1];
                        const double pL = std::sqrt(pdx * pdx + pdy * pdy);
                        if (pL > 1e-9) { prev_ux = pdx / pL; prev_uy = pdy / pL; break; }
                    }
                    const double cos_a = std::clamp(prev_ux * s_ux_u + prev_uy * s_uy_u, -1.0, 1.0);
                    if (cos_a <= 0.1) return false;
                    const double tan_half = std::sqrt((1.0 - cos_a) / (1.0 + cos_a));
                    const double miter_j = 1.0 / std::sqrt(0.5 * (1.0 + cos_a));
                    const OBB2D pa_obb = make_obb(sax, say, ag.half_w * tan_half + 1e-3, ag.half_w * miter_j + 1e-3, s_ux_u, s_uy_u);
                    if (obb_exact_dist_obb(pa_obb, cand_env_obb) <= guard) return false;
                }
                if (ag.proj_corr.seg_obbs.size() > 1) {
                    const double ms = compute_polyline_miter_mult_native(spts, sn);
                    const double pad_s = ag.half_w * (ms - 1.0) + 1e-3;
                    const double sox = ag.proj_corr.ox, soy = ag.proj_corr.oy;
                    for (size_t j = 0; j + 1 < ag.proj_corr.seg_obbs.size(); ++j) {
                        const auto& so = ag.proj_corr.seg_obbs[j];
                        const double sa[4] = {so.minx + sox - pad_s, so.miny + soy - pad_s, so.maxx + sox + pad_s, so.maxy + soy + pad_s};
                        if (aabb_dist(sa, cand.env) <= guard) {
                            const OBB2D so_abs = make_obb(so.cx + sox, so.cy + soy, so.hx + pad_s, so.hy + pad_s, so.ux, so.uy);
                            if (obb_exact_dist_obb(so_abs, cand_env_obb) <= guard) return false;
                        }
                    }
                }
                const double s_sides[2][4] = {{s0ax, s0ay, e0ax, e0ay}, {s0bx, s0by, e0bx, e0by}};
                for (int s = 0; s < 2; ++s) {
                    for (int e = 0; e < 5; ++e) {
                        double d = geos_pt_seg_dist_native(cand_edges[e][0], cand_edges[e][1], s_sides[s][0], s_sides[s][1], s_sides[s][2], s_sides[s][3], r);
                        if (d <= best_fd + 1e-6 && r < 1.0 - 1e-9) return false;
                        d = geos_pt_seg_dist_native(cand_edges[e][2], cand_edges[e][3], s_sides[s][0], s_sides[s][1], s_sides[s][2], s_sides[s][3], r);
                        if (d <= best_fd + 1e-6 && r < 1.0 - 1e-9) return false;
                    }
                }
                const OBB2D e0_obb = make_obb(sbx, sby, 1e-6, ag.half_w, s_ux_u, s_uy_u);
                const double c_ux_u = (cbx - cax) / cL, c_uy_u = (cby - cay) / cL;
                if (c_seg + 2 < cn) {
                    double next_ux = c_ux_u, next_uy = c_uy_u;
                    for (size_t k = c_seg + 1; k + 1 < cn; ++k) {
                        const double ndx = cpts[2 * (k + 1)] - cpts[2 * k];
                        const double ndy = cpts[2 * (k + 1) + 1] - cpts[2 * k + 1];
                        const double nL = std::sqrt(ndx * ndx + ndy * ndy);
                        if (nL > 1e-9) { next_ux = ndx / nL; next_uy = ndy / nL; break; }
                    }
                    const double cos_a = std::clamp(c_ux_u * next_ux + c_uy_u * next_uy, -1.0, 1.0);
                    if (cos_a <= 0.1) return false;
                    const double tan_half = std::sqrt((1.0 - cos_a) / (1.0 + cos_a));
                    const double miter_j = 1.0 / std::sqrt(0.5 * (1.0 + cos_a));
                    const OBB2D qb_obb = make_obb(cbx, cby, cand.half_w * tan_half + 1e-3, cand.half_w * miter_j + 1e-3, c_ux_u, c_uy_u);
                    if (obb_exact_dist_obb(qb_obb, e0_obb) <= guard) return false;
                }
                if (cand.proj_corr.seg_obbs.size() > 1) {
                    const double mc = compute_polyline_miter_mult_native(cpts, cn);
                    const double pad_c = cand.half_w * (mc - 1.0) + 1e-3;
                    const double cox = cand.proj_corr.ox, coy = cand.proj_corr.oy;
                    for (size_t j = 1; j < cand.proj_corr.seg_obbs.size(); ++j) {
                        const auto& so = cand.proj_corr.seg_obbs[j];
                        const double ca[4] = {so.minx + cox - pad_c, so.miny + coy - pad_c, so.maxx + cox + pad_c, so.maxy + coy + pad_c};
                        if (aabb_dist(ca, e0_aabb) <= guard) {
                            const OBB2D so_abs = make_obb(so.cx + cox, so.cy + coy, so.hx + pad_c, so.hy + pad_c, so.ux, so.uy);
                            if (obb_exact_dist_obb(so_abs, e0_obb) <= guard) return false;
                        }
                    }
                }
                const double c_sides[2][4] = {{e1ax, e1ay, c1ax, c1ay}, {e1bx, e1by, c1bx, c1by}};
                for (int s = 0; s < 2; ++s) {
                    double d = geos_pt_seg_dist_native(e0ax, e0ay, c_sides[s][0], c_sides[s][1], c_sides[s][2], c_sides[s][3], r);
                    if (d <= best_fd + 1e-6 && r > 1e-9) return false;
                    d = geos_pt_seg_dist_native(e0bx, e0by, c_sides[s][0], c_sides[s][1], c_sides[s][2], c_sides[s][3], r);
                    if (d <= best_fd + 1e-6 && r > 1e-9) return false;
                }
                out_d = best_fd;
                return true;
            };

            enum class LeadKind : uint8_t { NONE = 0, EGO = 1, AGENT = 2, STATIC_OR_SL = 3 };
            LeadKind best_kind = LeadKind::NONE;
            size_t best_agent_idx = 0;
            double best_dist = std::numeric_limits<double>::infinity();
            double best_zero_yc = std::numeric_limits<double>::infinity();
            double self_corners[8];
            bool has_self_corners = false;

            auto record_hit = [&](double d, LeadKind lk, size_t aidx, double yc) noexcept {
                if (best_kind == LeadKind::NONE || d < best_dist || (d == 0.0 && best_dist == 0.0 && yc < best_zero_yc)) {
                    best_dist = d;
                    best_kind = lk;
                    best_agent_idx = aidx;
                    if (d == 0.0) best_zero_yc = yc;
                }
            };

            struct ScopeAddMs {
                bool on;
                double t0;
                double* acc;
                ~ScopeAddMs() {
                    if (on) {
                        const double t1 = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now().time_since_epoch())
                                              .count();
                        *acc += (t1 - t0);
                    }
                }
            };

            for (const auto& c : a_cands) {
                // Early termination once remaining AABB lower bounds strictly exceed best_dist!
                if (best_kind != LeadKind::NONE && c.d_lb > best_dist) break;
                double* prof_slot = (c.kind == CandKind::EGO || c.kind == CandKind::OPEN_LOOP)
                                        ? &prof_ol_ms
                                        : ((c.kind == CandKind::AGENT) ? &prof_ag_ms : &prof_sl_ms);
                ScopeAddMs sc_tm{prof2, prof2 ? now_ms() : 0.0, prof_slot};

                if (c.kind == CandKind::EGO || c.kind == CandKind::OPEN_LOOP) {
                    const bool is_ego = (c.kind == CandKind::EGO);
                    const OBB2D& cobb = is_ego ? ego_obb : ol_obbs[c.idx];
                    const double cx = is_ego ? ego_state.cx : ol_objs[c.idx].cx;
                    const double cy = is_ego ? ego_state.cy : ol_objs[c.idx].cy;
                    const double ch = is_ego ? ego_state.ra_h : ol_objs[c.idx].yaw;
                    const double cw = is_ego ? vp.width : ol_objs[c.idx].width;
                    const double cl = is_ego ? vp.length : ol_objs[c.idx].length;
                    const LeadKind lk = is_ego ? LeadKind::EGO : LeadKind::STATIC_OR_SL;
                    const double yc = 0.5 * (cobb.miny + cobb.maxy);

                    const bool local_gentle =
                        math_exact || q_gentle_curve ||
                        slice_view_local_gentle(q_view, cobb.minx, cobb.miny, cobb.maxx, cobb.maxy, 1e-3);
                    if (local_gentle && self_local_gentle && !self_is_curved && (math_exact || q_endcap_safe)) {
                        const int hit_k = slice_view_intersects_obb_kind(q_view, cobb);
                        if (hit_k == 0) continue;
                        void* bg = nullptr;
                        if (!math_exact && hit_k == 2) {
                            if (ensure_q_geos()) {
                                bg = make_box_geos(gctx, cx, cy, ch, cw, cl, false);
                                if (bg && g_geos.intersects(gctx, q_geos, bg) != 1) {
                                    g_geos.geom_destroy(gctx, bg);
                                    continue;
                                }
                            }
                        }
                        const double ub_ol =
                            (best_kind != LeadKind::NONE) ? (best_dist + 1e-5) : std::numeric_limits<double>::infinity();
                        const double box_d_ol = box_box_dist_exact_raw(ag.obb, cobb);
                        double d_s = box_d_ol;
                        if (d_s > 0.0 && ag.has_proj_corr) {
                            const double ds = corridor_seg_dist_obb(ag.proj_corr, cobb, std::min(d_s, ub_ol));
                            if (ds < d_s) d_s = ds;
                        }
                        double d_ex = d_s;
                        if (d_ex > 0.0 && ag.has_proj_corr) {
                            const double dsec = corridor_sec_dist_obb(ag.proj_corr, cobb, std::min(d_ex, ub_ol));
                            if (dsec < d_ex) d_ex = dsec;
                        }
                        if (best_kind != LeadKind::NONE && d_ex > best_dist + 1e-6) {
                            if (bg) g_geos.geom_destroy(gctx, bg);
                            continue;
                        }
                        double d = d_ex;
                        if (math_exact || (d_ex == d_s && (!ag.has_proj_corr || ag.proj_corr_endcap_safe || box_d_ol == 0.0))) {
                            if (!math_exact && d > 0.0 && (!ag.has_proj_corr || d == box_d_ol)) {
                                if (!has_self_corners) {
                                    fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                                    has_self_corners = true;
                                }
                                double cc[8];
                                fill_box_corners_native(cx, cy, ch, cw, cl, cc);
                                d = geos_box_box_dist_native(self_corners, cc);
                            }
                        } else if (void* sbuf = get_self_geos_buf()) {
                            if (!bg) bg = make_box_geos(gctx, cx, cy, ch, cw, cl, false);
                            if (bg) {
                                if (prof2) ++prof_geos_d;
                                double gd = d_s;
                                if (geos_nearest_dist_raw(gctx, sbuf, bg, gd)) {
                                    d = std::min(box_d_ol, gd);
                                }
                            }
                        }
                        if (bg) g_geos.geom_destroy(gctx, bg);
                        record_hit(d, lk, 0, yc);
                        continue;
                    }
                    // Curved algo_exact path with Zero-GEOS fast paths!
                    int fast_inter = -1;
                    const bool has_in = (0.5 * cl > 2e-4 && 0.5 * cw > 2e-4);
                    const OBB2D box_in = has_in ? make_obb(cx, cy, 0.5 * cl - 1e-4, 0.5 * cw - 1e-4, cobb.ux, cobb.uy) : OBB2D{};
                    if (q_endcap_safe && has_in && q_view_definite_in_flat(q_view, box_in)) {
                        fast_inter = 1;
                    }
                    if (fast_inter < 0 && q_geos_unsimplified) {
                        ensure_q_pts();
                        const double pad_extra = ag.half_w * (miter_mult - 1.0) + 1e-4;
                        const OBB2D box_out = make_obb(cx, cy, 0.5 * cl + pad_extra, 0.5 * cw + pad_extra, cobb.ux, cobb.uy);
                        if (!slice_view_intersects_obb(q_view, box_out)) fast_inter = 0;
                    }
                    if (fast_inter == 0) continue;
                    if (fast_inter == 1 && has_in && prove_strict_zero_box(box_in)) {
                        record_hit(0.0, lk, 0, yc);
                        continue;
                    }
                    // Exact Squeeze Theorem (S <= G <= E): d_E <= d_G <= d_S!
                    // Compute pure-OBB upper bound d_S first, then circular-sector lower bound d_E.
                    const double ub_ol =
                        (best_kind != LeadKind::NONE) ? (best_dist + 1e-5) : std::numeric_limits<double>::infinity();
                    const double box_d_ol = box_box_dist_exact_raw(ag.obb, cobb);
                    double d_s = box_d_ol;
                    if (d_s > 0.0 && ag.has_proj_corr) {
                        const double ds = corridor_seg_dist_obb(ag.proj_corr, cobb, std::min(d_s, ub_ol));
                        if (ds < d_s) d_s = ds;
                    }
                    double d_ex = d_s;
                    if (d_ex > 0.0 && ag.has_proj_corr) {
                        const double dsec = corridor_sec_dist_obb(ag.proj_corr, cobb, std::min(d_ex, ub_ol));
                        if (dsec < d_ex) d_ex = dsec;
                    }
                    if (best_kind != LeadKind::NONE &&
                        (!ag.has_proj_corr || ag.proj_corr_geos_unsimplified) &&
                        d_ex > best_dist + 1e-6) {
                        continue;
                    }

                    void* bg = nullptr;
                    if (fast_inter < 0) {
                        if (ensure_q_geos()) {
                            bg = make_box_geos(gctx, cx, cy, ch, cw, cl, false);
                            if (bg && g_geos.intersects(gctx, q_geos, bg) != 1) {
                                g_geos.geom_destroy(gctx, bg);
                                continue;
                            }
                        }
                    }
                    double d = d_ex;
                    if (!math_exact && d > 0.0 && (!ag.has_proj_corr || d == box_d_ol)) {
                        if (!has_self_corners) {
                            fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                            has_self_corners = true;
                        }
                        double cc[8];
                        fill_box_corners_native(cx, cy, ch, cw, cl, cc);
                        const double d_gbox = geos_box_box_dist_native(self_corners, cc);
                        if (!ag.has_proj_corr || d_ex == d_s) d = d_gbox;
                    }
                    // Only invoke GEOS if a join sector beat d_s OR endcap overhang may make S slightly larger than G!
                    if (!math_exact && ag.has_proj_corr &&
                        (d_ex < d_s || (!ag.proj_corr_endcap_safe && box_d_ol > 0.0))) {
                        if (void* sbuf = get_self_geos_buf()) {
                            if (!bg) bg = make_box_geos(gctx, cx, cy, ch, cw, cl, false);
                            if (bg) {
                                if (prof2) ++prof_geos_d;
                                double gd = d_s;
                                if (geos_nearest_dist_raw(gctx, sbuf, bg, gd)) {
                                    d = std::min(box_d_ol, gd);
                                }
                            }
                        }
                    }
                    if (bg) g_geos.geom_destroy(gctx, bg);
                    record_hit(d, lk, 0, yc);
                } else if (c.kind == CandKind::AGENT) {
                    const size_t oj = c.idx;
                    auto& cand = agents[oj];
                    const double yc = 0.5 * (cand.env[1] + cand.env[3]);
                    const bool cand_curved = (!math_exact) && cand.has_proj_corr && (!cand.proj_corr_straight);
                    const bool local_gentle =
                        math_exact || q_gentle_curve ||
                        slice_view_local_gentle(q_view, cand.env[0], cand.env[1], cand.env[2], cand.env[3], 1e-3);

                    if (local_gentle && self_local_gentle && !self_is_curved && !cand_curved &&
                        (math_exact || (q_endcap_safe && (!cand.has_proj_corr || cand.proj_corr_endcap_safe)))) {
                        const double tstr0 = prof2 ? now_ms() : 0.0;
                        int hit_k = slice_view_intersects_obb_kind(q_view, cand.obb);
                        if (hit_k != 1 && cand.has_proj_corr) {
                            const int ck = slice_view_intersects_corridor_kind(q_view, cand.proj_corr);
                            if (ck == 1) hit_k = 1;
                            else if (ck == 2 && hit_k == 0) hit_k = 2;
                        }
                        if (hit_k == 0) {
                            if (prof2) prof_ag_str_ms += (now_ms() - tstr0);
                            continue;
                        }
                        if (!math_exact && hit_k == 2) {
                            if (ensure_q_geos()) {
                                void* cb_g = cand.get_or_build_geos_box(get_gctx());
                                void* cf_g = cand.get_or_build_geos_buf(get_gctx());
                                const bool hit_g = (cb_g && g_geos.intersects(gctx, q_geos, cb_g) == 1) ||
                                                   (cf_g && g_geos.intersects(gctx, q_geos, cf_g) == 1);
                                if (!hit_g) {
                                    if (prof2) prof_ag_str_ms += (now_ms() - tstr0);
                                    continue;
                                }
                            }
                        }
                        const double ub =
                            (best_kind != LeadKind::NONE) ? (best_dist + 1e-5) : std::numeric_limits<double>::infinity();
                        const double box_d = box_box_dist_exact_raw(ag.obb, cand.obb);
                        double d_s = box_d;
                        if (d_s > 0.0) {
                            if (cand.has_proj_corr) {
                                const double dc = corridor_seg_dist_obb(cand.proj_corr, ag.obb, std::min(d_s, ub));
                                if (dc < d_s) d_s = dc;
                            }
                            if (d_s > 0.0 && ag.has_proj_corr) {
                                const double ds = corridor_seg_dist_obb(ag.proj_corr, cand.obb, std::min(d_s, ub));
                                if (ds < d_s) d_s = ds;
                                if (d_s > 0.0 && cand.has_proj_corr) {
                                    const double dcc = corridor_seg_dist_corridor(
                                        ag.proj_corr, cand.proj_corr, std::min(d_s, ub));
                                    if (dcc < d_s) d_s = dcc;
                                }
                            }
                        }
                        double d_ex = d_s;
                        if (d_ex > 0.0) {
                            if (cand.has_proj_corr) {
                                const double dc = corridor_sec_dist_obb(cand.proj_corr, ag.obb, std::min(d_ex, ub));
                                if (dc < d_ex) d_ex = dc;
                            }
                            if (d_ex > 0.0 && ag.has_proj_corr) {
                                const double ds = corridor_sec_dist_obb(ag.proj_corr, cand.obb, std::min(d_ex, ub));
                                if (ds < d_ex) d_ex = ds;
                                if (d_ex > 0.0 && cand.has_proj_corr) {
                                    const double dcc = corridor_sec_dist_corridor(
                                        ag.proj_corr, cand.proj_corr, std::min(d_ex, ub));
                                    if (dcc < d_ex) d_ex = dcc;
                                }
                            }
                        }
                        if (best_kind != LeadKind::NONE && d_ex > best_dist + 1e-6) {
                            if (prof2) prof_ag_str_ms += (now_ms() - tstr0);
                            continue;
                        }
                        const bool squeeze_safe =
                            (!ag.has_proj_corr || ag.proj_corr_endcap_safe) &&
                            (!cand.has_proj_corr || cand.proj_corr_endcap_safe);
                        if (math_exact || (d_ex == d_s && squeeze_safe)) {
                            double d_out = d_ex;
                            if (!math_exact && d_out > 0.0 && d_out == box_d) {
                                if (!has_self_corners) {
                                    fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                                    has_self_corners = true;
                                }
                                double cc[8];
                                fill_box_corners_native(cand.occ_cx, cand.occ_cy, cand.occ_h, cand.width, cand.length, cc);
                                d_out = geos_box_box_dist_native(self_corners, cc);
                            }
                            if (prof2) prof_ag_str_ms += (now_ms() - tstr0);
                            record_hit(d_out, LeadKind::AGENT, oj, yc);
                            continue;
                        }
                        // Rare near-straight join-sector hit: exact union-free GEOS (eliminates 0.8deg sagitta error!)
                        double d_res = box_d;
                        if (box_d > 0.0) {
                            if (prof2) ++prof_geos_d;
                            if (!has_self_corners) {
                                fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                                has_self_corners = true;
                            }
                            double cc[8];
                            fill_box_corners_native(cand.occ_cx, cand.occ_cy, cand.occ_h, cand.width, cand.length, cc);
                            double best_g = geos_box_box_dist_native(self_corners, cc);
                            const double ag_box_b[4] = {ag.obb.minx, ag.obb.miny, ag.obb.maxx, ag.obb.maxy};
                            const double cd_box_b[4] = {cand.obb.minx, cand.obb.miny, cand.obb.maxx, cand.obb.maxy};
                            const double ag_buf_b[4] = {ag.proj_corr.minx, ag.proj_corr.miny, ag.proj_corr.maxx, ag.proj_corr.maxy};
                            const double cd_buf_b[4] = {cand.proj_corr.minx, cand.proj_corr.miny, cand.proj_corr.maxx, cand.proj_corr.maxy};
                            if (best_g > 0.0 && cand.has_proj_corr && aabb_dist(ag_box_b, cd_buf_b) < best_g) {
                                void* sb = get_self_geos_box();
                                void* cf = cand.get_or_build_geos_buf(get_gctx());
                                double gd = best_g;
                                if (sb && cf && geos_nearest_dist_raw(gctx, sb, cf, gd) && gd < best_g) best_g = gd;
                            }
                            if (best_g > 0.0 && ag.has_proj_corr && aabb_dist(ag_buf_b, cd_box_b) < best_g) {
                                void* sf = get_self_geos_buf();
                                void* cb = cand.get_or_build_geos_box(get_gctx());
                                double gd = best_g;
                                if (sf && cb && geos_nearest_dist_raw(gctx, sf, cb, gd) && gd < best_g) best_g = gd;
                            }
                            if (best_g > 0.0 && ag.has_proj_corr && cand.has_proj_corr && aabb_dist(ag_buf_b, cd_buf_b) < best_g) {
                                void* sf = get_self_geos_buf();
                                void* cf = cand.get_or_build_geos_buf(get_gctx());
                                double gd = best_g;
                                if (sf && cf && geos_nearest_dist_raw(gctx, sf, cf, gd) && gd < best_g) best_g = gd;
                            }
                            d_res = best_g;
                        }
                        if (prof2) prof_ag_str_ms += (now_ms() - tstr0);
                        record_hit(d_res, LeadKind::AGENT, oj, yc);
                        continue;
                    }

                    // Fast curved intersection filter:
                    // When q_view is gentle near cand AND cand.proj_corr is gentle (99% of curved pairs!),
                    // ZERO miter spikes exist -> ONE exact slice_view_intersects call replaces all 50x scans!
                    int fast_inter = -1;
                    const bool cand_has_in = (cand.half_l > 2e-4 && cand.half_w > 2e-4);
                    const OBB2D cand_in = cand_has_in
                        ? make_obb(cand.occ_cx, cand.occ_cy, cand.half_l - 1e-4, cand.half_w - 1e-4, cand.obb.ux, cand.obb.uy)
                        : OBB2D{};
                    const double tag0 = prof2 ? now_ms() : 0.0;
                    const bool cand_gentle = (!cand.has_proj_corr) || cand.proj_corr_gentle;
                    const bool cand_unsimplified = (!cand.has_proj_corr) || cand.proj_corr_geos_unsimplified;
                    if (local_gentle && cand_gentle && q_geos_unsimplified && cand_unsimplified) {
                        // Since G <= E (zero miter spikes!), !hit_g is 100% exact rejection!
                        const bool hit_g = slice_view_intersects_obb(q_view, cand.obb) ||
                                           (cand.has_proj_corr && slice_view_intersects_corridor(q_view, cand.proj_corr));
                        if (prof2) prof_ag_inter_ms += (now_ms() - tag0);
                        if (!hit_g) continue;
                        // Confirm strict interior for curved corridors so grazing arcs and endcap overhangs defer cleanly to GEOS!
                        const double tag_d0 = prof2 ? now_ms() : 0.0;
                        if (q_endcap_safe) {
                            if (cand_has_in && q_view_definite_in_flat(q_view, cand_in)) {
                                fast_inter = 1;
                            }
                            if (fast_inter < 0 && cand.has_proj_corr && cand.proj_corr_endcap_safe) {
                                const double cox = cand.proj_corr.ox, coy = cand.proj_corr.oy;
                                for (const auto& blk : cand.proj_corr.seg_blocks) {
                                    if (blk.maxx + cox < q_view.minx || blk.minx + cox > q_view.maxx ||
                                        blk.maxy + coy < q_view.miny || blk.miny + coy > q_view.maxy) {
                                        continue;
                                    }
                                    for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                                        const auto& so = cand.proj_corr.seg_obbs[static_cast<size_t>(k)];
                                        if (so.hx <= 2e-4 || so.hy <= 2e-4) continue;
                                        const OBB2D so_in = make_obb(so.cx + cox, so.cy + coy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                                        if (q_view_definite_in_flat(q_view, so_in)) {
                                            fast_inter = 1;
                                            break;
                                        }
                                    }
                                    if (fast_inter == 1) break;
                                }
                            }
                        }
                        if (prof2) prof_ag_def_ms += (now_ms() - tag_d0);
                    } else {
                        // Rare sharp corner: check cheap block-pruned outer reject FIRST!
                        const double tels0 = prof2 ? now_ms() : 0.0;
                        ensure_q_pts();
                        const double pad_extra = ag.half_w * (miter_mult - 1.0) + 1e-4;
                        const OBB2D cand_out = make_obb(
                            cand.occ_cx, cand.occ_cy, cand.half_l + pad_extra, cand.half_w + pad_extra, cand.obb.ux, cand.obb.uy);
                        bool near_hit = slice_view_intersects_obb(q_view, cand_out);
                        if (!near_hit && cand.has_proj_corr) {
                            near_hit = slice_view_intersects_corridor(q_view, cand.proj_corr);
                            if (!near_hit) {
                                const double tol_cc = pad_extra + 0.02;
                                const double cox = cand.proj_corr.ox, coy = cand.proj_corr.oy;
                                for (const auto& blk : cand.proj_corr.seg_blocks) {
                                    if (blk.maxx + cox + tol_cc < q_view.minx || blk.minx + cox - tol_cc > q_view.maxx ||
                                        blk.maxy + coy + tol_cc < q_view.miny || blk.miny + coy - tol_cc > q_view.maxy) {
                                        continue;
                                    }
                                    for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                                        const auto& so = cand.proj_corr.seg_obbs[static_cast<size_t>(k)];
                                        const OBB2D so_inf = make_obb(so.cx + cox, so.cy + coy, so.hx + tol_cc, so.hy + tol_cc, so.ux, so.uy);
                                        if (slice_view_intersects_obb(q_view, so_inf)) {
                                            near_hit = true;
                                            break;
                                        }
                                    }
                                    if (near_hit) break;
                                }
                            }
                        }
                        if (!near_hit && q_geos_unsimplified && cand_unsimplified) {
                            if (prof2) prof_ag_else_ms += (now_ms() - tels0);
                            continue;
                        }
                        if (q_endcap_safe) {
                            if (cand_has_in && q_view_definite_in_flat(q_view, cand_in)) {
                                fast_inter = 1;
                            }
                            if (fast_inter < 0 && cand.has_proj_corr && cand.proj_corr_endcap_safe) {
                                const double cox = cand.proj_corr.ox, coy = cand.proj_corr.oy;
                                for (const auto& blk : cand.proj_corr.seg_blocks) {
                                    if (blk.maxx + cox < q_view.minx || blk.minx + cox > q_view.maxx ||
                                        blk.maxy + coy < q_view.miny || blk.miny + coy > q_view.maxy) {
                                        continue;
                                    }
                                    for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
                                        const auto& so = cand.proj_corr.seg_obbs[static_cast<size_t>(k)];
                                        if (so.hx <= 2e-4 || so.hy <= 2e-4) continue;
                                        const OBB2D so_in = make_obb(so.cx + cox, so.cy + coy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                                        if (q_view_definite_in_flat(q_view, so_in)) {
                                            fast_inter = 1;
                                            break;
                                        }
                                    }
                                    if (fast_inter == 1) break;
                                }
                            }
                        }
                        if (prof2) prof_ag_else_ms += (now_ms() - tels0);
                    }

                    // Fast path C: strict overlap d == 0.0 (ZERO GEOS!)
                    const double tag_f0 = prof2 ? now_ms() : 0.0;
                    if (fast_inter == 1 && prove_strict_zero_agent(cand, cand_in, cand_has_in)) {
                        if (prof2) prof_ag_fast_ms += (now_ms() - tag_f0);
                        record_hit(0.0, LeadKind::AGENT, oj, yc);
                        continue;
                    }

                    // Fast path D: 0-ULP disjoint car-following corridor distance (ZERO GEOS!)
                    if (fast_inter == 1) {
                        double d_fast = 0.0;
                        if (try_fast_corridor_dist(cand, d_fast)) {
                            if (prof2) prof_ag_fast_ms += (now_ms() - tag_f0);
                            record_hit(d_fast, LeadKind::AGENT, oj, yc);
                            continue;
                        }
                    }
                    if (prof2) prof_ag_fast_ms += (now_ms() - tag_f0);

                    // Exact Squeeze Theorem (S <= G <= E): d_E <= d_G <= d_S (verified safe when both endcaps don't overhang!)
                    // 1) Pure OBB/segment upper bound d_S (ZERO GEOS!)
                    const double tag_s0 = prof2 ? now_ms() : 0.0;
                    const double ub =
                        (best_kind != LeadKind::NONE) ? (best_dist + 1e-5) : std::numeric_limits<double>::infinity();
                    const double box_d = box_box_dist_exact_raw(ag.obb, cand.obb);
                    double d_s = box_d;
                    if (d_s > 0.0) {
                        if (cand.has_proj_corr) {
                            const double dc = corridor_seg_dist_obb(cand.proj_corr, ag.obb, std::min(d_s, ub));
                            if (dc < d_s) d_s = dc;
                        }
                        if (d_s > 0.0 && ag.has_proj_corr) {
                            const double ds = corridor_seg_dist_obb(ag.proj_corr, cand.obb, std::min(d_s, ub));
                            if (ds < d_s) d_s = ds;
                            if (d_s > 0.0 && cand.has_proj_corr) {
                                const double dcc = corridor_seg_dist_corridor(
                                    ag.proj_corr, cand.proj_corr, std::min(d_s, ub));
                                if (dcc < d_s) d_s = dcc;
                            }
                        }
                    }
                    // 2) Circular join-sector lower bound d_E (ZERO GEOS!)
                    double d_ex = d_s;
                    if (d_ex > 0.0) {
                        if (cand.has_proj_corr) {
                            const double dc = corridor_sec_dist_obb(cand.proj_corr, ag.obb, std::min(d_ex, ub));
                            if (dc < d_ex) d_ex = dc;
                        }
                        if (d_ex > 0.0 && ag.has_proj_corr) {
                            const double ds = corridor_sec_dist_obb(ag.proj_corr, cand.obb, std::min(d_ex, ub));
                            if (ds < d_ex) d_ex = ds;
                            if (d_ex > 0.0 && cand.has_proj_corr) {
                                const double dcc = corridor_sec_dist_corridor(
                                    ag.proj_corr, cand.proj_corr, std::min(d_ex, ub));
                                if (dcc < d_ex) d_ex = dcc;
                            }
                        }
                    }
                    if (best_kind != LeadKind::NONE &&
                        (!ag.has_proj_corr || ag.proj_corr_geos_unsimplified) &&
                        cand_unsimplified &&
                        d_ex > best_dist + 1e-6) {
                        if (prof2) prof_ag_sqz_ms += (now_ms() - tag_s0);
                        continue;
                    }

                    const bool squeeze_safe =
                        (!ag.has_proj_corr || ag.proj_corr_endcap_safe) &&
                        (!cand.has_proj_corr || cand.proj_corr_endcap_safe);
                    if (fast_inter == 1 && squeeze_safe && d_ex == d_s) {
                        double d_out = d_ex;
                        if (d_out > 0.0 && d_out == box_d) {
                            if (!has_self_corners) {
                                fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                                has_self_corners = true;
                            }
                            double cc[8];
                            fill_box_corners_native(cand.occ_cx, cand.occ_cy, cand.occ_h, cand.width, cand.length, cc);
                            d_out = geos_box_box_dist_native(self_corners, cc);
                        }
                        if (prof2) prof_ag_sqz_ms += (now_ms() - tag_s0);
                        record_hit(d_out, LeadKind::AGENT, oj, yc);
                        continue;
                    }
                    if (prof2) prof_ag_sqz_ms += (now_ms() - tag_s0);

                    // Rare ambiguous curved / overhang fallback: union-free GEOS (ZERO GEOSUnaryUnion_r!)
                    const double tag_g0 = prof2 ? now_ms() : 0.0;
                    if (fast_inter < 0) {
                        if (ensure_q_geos()) {
                            void* cb_g = cand.get_or_build_geos_box(get_gctx());
                            void* cf_g = cand.get_or_build_geos_buf(get_gctx());
                            const bool hit_g = (cb_g && g_geos.intersects(gctx, q_geos, cb_g) == 1) ||
                                               (cf_g && g_geos.intersects(gctx, q_geos, cf_g) == 1);
                            if (!hit_g) {
                                if (prof2) prof_ag_geo_ms += (now_ms() - tag_g0);
                                continue;
                            }
                        }
                    }
                    double d_res = box_d;
                    if (box_d > 0.0) {
                        if (prof2) ++prof_geos_d;
                        if (!has_self_corners) {
                            fill_box_corners_native(ag.occ_cx, ag.occ_cy, ag.occ_h, ag.width, ag.length, self_corners);
                            has_self_corners = true;
                        }
                        double cc[8];
                        fill_box_corners_native(cand.occ_cx, cand.occ_cy, cand.occ_h, cand.width, cand.length, cc);
                        double best_g = geos_box_box_dist_native(self_corners, cc);
                        const double ag_box_b[4] = {ag.obb.minx, ag.obb.miny, ag.obb.maxx, ag.obb.maxy};
                        const double cd_box_b[4] = {cand.obb.minx, cand.obb.miny, cand.obb.maxx, cand.obb.maxy};
                        const double ag_buf_b[4] = {ag.proj_corr.minx, ag.proj_corr.miny, ag.proj_corr.maxx, ag.proj_corr.maxy};
                        const double cd_buf_b[4] = {cand.proj_corr.minx, cand.proj_corr.miny, cand.proj_corr.maxx, cand.proj_corr.maxy};
                        if (best_g > 0.0 && cand.has_proj_corr && aabb_dist(ag_box_b, cd_buf_b) < best_g) {
                            void* sb = get_self_geos_box();
                            void* cf = cand.get_or_build_geos_buf(get_gctx());
                            double gd = best_g;
                            if (sb && cf && geos_nearest_dist_raw(gctx, sb, cf, gd) && gd < best_g) best_g = gd;
                        }
                        if (best_g > 0.0 && ag.has_proj_corr && aabb_dist(ag_buf_b, cd_box_b) < best_g) {
                            void* sf = get_self_geos_buf();
                            void* cb = cand.get_or_build_geos_box(get_gctx());
                            double gd = best_g;
                            if (sf && cb && geos_nearest_dist_raw(gctx, sf, cb, gd) && gd < best_g) best_g = gd;
                        }
                        if (best_g > 0.0 && ag.has_proj_corr && cand.has_proj_corr && aabb_dist(ag_buf_b, cd_buf_b) < best_g) {
                            void* sf = get_self_geos_buf();
                            void* cf = cand.get_or_build_geos_buf(get_gctx());
                            double gd = best_g;
                            if (sf && cf && geos_nearest_dist_raw(gctx, sf, cf, gd) && gd < best_g) best_g = gd;
                        }
                        d_res = best_g;
                    }
                    if (prof2) prof_ag_geo_ms += (now_ms() - tag_g0);
                    record_hit(d_res, LeadKind::AGENT, oj, yc);
                } else {
                    // CandKind::STOP_LINE
                    if (prof2) ++prof_sl_cnt;
                    const uint32_t sl_idx = c.idx;
                    const auto& spoly = cmap.stop_lines[sl_idx].poly;
                    const double yc = 0.5 * (spoly.bbox.miny + spoly.bbox.maxy);
                    bool hit = false;
                    bool seg_hit = false;
                    for (int ei = 0; ei < q_view.n_extra && !hit; ++ei) {
                        const auto& seg = q_view.extra_segs[ei];
                        if (spoly.bbox.maxx < seg.minx + q_view.ox || spoly.bbox.minx > seg.maxx + q_view.ox ||
                            spoly.bbox.maxy < seg.miny + q_view.oy || spoly.bbox.miny > seg.maxy + q_view.oy) {
                            continue;
                        }
                        if (cmap.poly_intersects_obb(
                                spoly, seg.cx + q_view.ox, seg.cy + q_view.oy, seg.hx, seg.hy, seg.ux, seg.uy)) {
                            hit = true;
                            seg_hit = true;
                        }
                    }
                    if (!hit && q_view.seg_lo < q_view.seg_hi) {
                        const auto& pre = *q_view.base;
                        const Py_ssize_t b0 = q_view.seg_lo / kBlockSegs;
                        const Py_ssize_t b1 = (q_view.seg_hi - 1) / kBlockSegs;
                        for (Py_ssize_t b = b0; b <= b1 && !hit; ++b) {
                            const auto& blk = pre.seg_blocks[static_cast<size_t>(b)];
                            if (spoly.bbox.maxx < blk.minx + q_view.ox || spoly.bbox.minx > blk.maxx + q_view.ox ||
                                spoly.bbox.maxy < blk.miny + q_view.oy || spoly.bbox.miny > blk.maxy + q_view.oy) {
                                continue;
                            }
                            const Py_ssize_t k0 = std::max(q_view.seg_lo, blk.seg_start);
                            const Py_ssize_t k1 = std::min(q_view.seg_hi, blk.seg_end);
                            for (Py_ssize_t k = k0; k < k1; ++k) {
                                if (!pre.seg_valid[static_cast<size_t>(k)]) continue;
                                const auto& seg = pre.seg_obbs[static_cast<size_t>(k)];
                                if (spoly.bbox.maxx < seg.minx + q_view.ox || spoly.bbox.minx > seg.maxx + q_view.ox ||
                                    spoly.bbox.maxy < seg.miny + q_view.oy || spoly.bbox.miny > seg.maxy + q_view.oy) {
                                    continue;
                                }
                                if (cmap.poly_intersects_obb(
                                        spoly, seg.cx + q_view.ox, seg.cy + q_view.oy, seg.hx, seg.hy, seg.ux, seg.uy)) {
                                    hit = true;
                                    seg_hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!hit && q_view.sec_lo < q_view.sec_hi) {
                        const auto& pre = *q_view.base;
                        for (Py_ssize_t k = q_view.sec_lo; k < q_view.sec_hi; ++k) {
                            if (!pre.sector_valid[static_cast<size_t>(k)]) continue;
                            if (native_poly_intersects_sector(
                                    cmap, spoly, pre.join_sectors[static_cast<size_t>(k)], q_view.ox, q_view.oy)) {
                                hit = true;
                                break;
                            }
                        }
                    }
                    for (int ei = 0; ei < q_view.n_extra_sec && !hit; ++ei) {
                        if (native_poly_intersects_sector(cmap, spoly, q_view.extra_sectors[ei], q_view.ox, q_view.oy)) {
                            hit = true;
                        }
                    }
                    if (!hit) {
                        if (math_exact || (q_gentle_curve && q_geos_unsimplified)) {
                            continue;
                        }
                    }
                    void* sl_g = nullptr;
                    if (!math_exact && (!hit || !q_endcap_safe || !q_gentle_curve || !seg_hit)) {
                        if (ensure_q_geos()) {
                            sl_g = make_native_poly_geos(gctx, cmap, spoly);
                            if (sl_g && g_geos.intersects(gctx, q_geos, sl_g) != 1) {
                                g_geos.geom_destroy(gctx, sl_g);
                                continue;
                            }
                        } else if (!hit) {
                            continue;
                        }
                    }

                    const double sl_ub = (best_kind != LeadKind::NONE) ? (best_dist + 1e-5) : 1e300;
                    const double box_d_sl = cmap.poly_distance_to_obb(
                        spoly, ag.occ_cx, ag.occ_cy, ag.half_l, ag.half_w, ag.obb.ux, ag.obb.uy, sl_ub);
                    double d_s = box_d_sl;
                    if (d_s > 0.0 && ag.has_proj_corr) {
                        for (const auto& s_obb : ag.proj_corr.seg_obbs) {
                            const double sd = cmap.poly_distance_to_obb(
                                spoly, s_obb.cx + ag.proj_corr.ox, s_obb.cy + ag.proj_corr.oy,
                                s_obb.hx, s_obb.hy, s_obb.ux, s_obb.uy, std::min(d_s, sl_ub));
                            if (sd < d_s) {
                                d_s = sd;
                                if (d_s == 0.0) break;
                            }
                        }
                    }
                    double d_ex = d_s;
                    if (d_ex > 0.0 && ag.has_proj_corr) {
                        for (const auto& sc : ag.proj_corr.join_sectors) {
                            const double sd = native_poly_distance_to_sector(
                                cmap, spoly, sc, ag.proj_corr.ox, ag.proj_corr.oy, std::min(d_ex, sl_ub));
                            if (sd < d_ex) {
                                d_ex = sd;
                                if (d_ex == 0.0) break;
                            }
                        }
                    }
                    if (best_kind != LeadKind::NONE && d_ex > best_dist + 1e-6) {
                        if (sl_g) g_geos.geom_destroy(gctx, sl_g);
                        continue;
                    }
                    double d = d_ex;
                    if (!math_exact && ag.has_proj_corr &&
                        (d_ex < d_s || (!ag.proj_corr_endcap_safe && box_d_sl > 0.0))) {
                        if (void* sf = get_self_geos_buf()) {
                            if (!sl_g) sl_g = make_native_poly_geos(gctx, cmap, spoly);
                            if (sl_g) {
                                if (prof2) ++prof_geos_d;
                                double gd = box_d_sl;
                                if (geos_nearest_dist_raw(gctx, sf, sl_g, gd)) {
                                    d = std::min(box_d_sl, gd);
                                }
                            }
                        }
                    }
                    if (sl_g) g_geos.geom_destroy(gctx, sl_g);
                    record_hit(d, LeadKind::STATIC_OR_SL, 0, yc);
                }
            }

            if (q_geos) g_geos.geom_destroy(gctx, q_geos);

            // 4e. Compute lead state & propagate agent in-place!
            double lead_prog = 0.0, lead_vel = 0.0, lead_lr = 0.0;
            if (best_kind != LeadKind::NONE) {
                lead_prog = best_dist;
                lead_lr = 0.0;
                const double ag_h = ag.h;
                if (best_kind == LeadKind::EGO) {
                    const double rel_h = math_exact ? angle_diff_exact(ego_ra_h, ag_h)
                                                    : principal_value_py(ego_ra_h - ag_h);
                    lead_vel = ego_spd * std::cos(rel_h);
                } else if (best_kind == LeadKind::AGENT) {
                    const auto& lead_ag = agents[best_agent_idx];
                    const double rel_h = math_exact ? angle_diff_exact(lead_ag.h, ag_h)
                                                    : principal_value_py(lead_ag.h - ag_h);
                    lead_vel = lead_ag.velocity * std::cos(rel_h);
                } else {
                    lead_vel = 0.0;
                }
            } else {
                lead_prog = ag.path.end_p - ag.progress;
                lead_vel = 0.0;
                lead_lr = ag.half_l;
            }

            double dp = 0.0, nv = 0.0;
            step_idm_policy(
                ag.velocity, lead_prog, lead_vel, lead_lr,
                ag.target_velocity, ag.min_gap, ag.headway_time,
                ag.accel_max, ag.decel_max, tspan, math_exact, dp, nv);
            ag.progress += dp;
            ag.velocity = nv;
            const double tu0 = prof2 ? now_ms() : 0.0;
            ag.update_pose_and_corr(math_exact, /*build_corr=*/true, gctx, /*force_rebuild=*/route_extended);
            if (prof2) prof_upd_ms += (now_ms() - tu0);
        }
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Public Entrypoint: Run 1 complete closed-loop scenario simulation (NR or R)
// ---------------------------------------------------------------------------
bool run_native_simulation_single(
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeCityMap& cmap,
    bool math_exact,
    NativeSimHistory& out_hist,
    std::string& err_out) {
    const size_t n_frames = db.timestamps.size();
    if (n_frames == 0 || db.expert.size() != n_frames) {
        err_out = "Empty scenario timeline";
        return false;
    }

    const char* penv = std::getenv("NUPLAN_FAST_PROFILE");
    const bool prof2 = (penv != nullptr && penv[0] == '2');
    auto now_ms = []() noexcept -> double {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const double ts0 = prof2 ? now_ms() : 0.0;

    NativeEgoState cur_ego = db.expert[0];

    // Initialize IDMPlanner
    NativeIdmPlanner planner{};
    if (!planner.initialize(spec.planner, spec.vehicle, db.route_rb_fids, cur_ego, cmap, math_exact)) {
        err_out = "NativeIdmPlanner::initialize failed";
        return false;
    }
    const double ts_pinit = prof2 ? now_ms() : 0.0;

    // Initialize IDMAgents (if R mode)
    const bool reactive = spec.idm_agents.enabled;
    NativeIdmAgentManager idm_mgr{};
    std::vector<NativeBoxObj> cur_sim_obs;

    out_hist.ego_states.clear();
    out_hist.ego_states.reserve(n_frames);
    out_hist.obs_from_db = !reactive;
    out_hist.sim_obj_offsets.clear();
    out_hist.sim_objs.clear();

    if (reactive) {
        const uint32_t o0 = db.obj_offsets[0], o1 = db.obj_offsets[1];
        idm_mgr.initialize(
            spec.idm_agents, spec.vehicle, cur_ego,
            db.objs.data() + o0, static_cast<size_t>(o1 - o0), cmap, math_exact);
        out_hist.sim_obj_offsets.reserve(n_frames + 1);
        out_hist.sim_objs.reserve(n_frames * 48);
    }
    const double ts_ainit = prof2 ? now_ms() : 0.0;
    double plan_ms = 0.0, lqr_ms = 0.0, idm_ms = 0.0;

    const size_t n_sim = (n_frames > 1) ? (n_frames - 1) : n_frames;
    PlannedTrajBuf traj{};
    for (size_t step = 0; step < n_sim; ++step) {
        // 1. Current observation for planner & history recording
        const NativeBoxObj* obs_ptr = nullptr;
        size_t n_obs = 0;
        if (reactive) {
            const uint32_t o0 = db.obj_offsets[step], o1 = db.obj_offsets[step + 1];
            idm_mgr.snapshot_active_obs(db.objs.data() + o0, static_cast<size_t>(o1 - o0), cur_sim_obs);
            out_hist.sim_obj_offsets.push_back(static_cast<uint32_t>(out_hist.sim_objs.size()));
            out_hist.sim_objs.insert(out_hist.sim_objs.end(), cur_sim_obs.begin(), cur_sim_obs.end());
            obs_ptr = cur_sim_obs.data();
            n_obs = cur_sim_obs.size();
        } else {
            const uint32_t o0 = db.obj_offsets[step], o1 = db.obj_offsets[step + 1];
            obs_ptr = db.objs.data() + o0;
            n_obs = static_cast<size_t>(o1 - o0);
        }

        const uint32_t tl0 = db.tl_offsets[step], tl1 = db.tl_offsets[step + 1];
        const NativeTlEntry* tl_ptr = db.tl_entries.data() + tl0;
        const size_t n_tl = static_cast<size_t>(tl1 - tl0);

        // Record current ego state to history
        out_hist.ego_states.push_back(cur_ego);

        // 2. Plan trajectory & propagate up to step == n_sim - 2 (step == n_sim - 1 is final history sample)
        if (step + 1 >= n_sim) {
            break;
        }
        const double tp0 = prof2 ? now_ms() : 0.0;
        planner.compute_trajectory(cur_ego, obs_ptr, n_obs, tl_ptr, n_tl, cmap, traj, prof2);
        const double tp1 = prof2 ? now_ms() : 0.0;

        // 3. Track trajectory with LQRTracker
        double accel_cmd = 0.0, steer_rate_cmd = 0.0;
        if (!run_lqr_track_step(
                spec.controller, spec.vehicle, cur_ego, traj, math_exact, accel_cmd, steer_rate_cmd)) {
            err_out = "LQR tracking step failed";
            return false;
        }

        // 4. Propagate ego with KinematicBicycleModel
        const int64_t next_t_us = db.timestamps[step + 1];
        const NativeEgoState next_ego = propagate_kinematic_bicycle(
            spec.controller, spec.vehicle, cur_ego, accel_cmd, steer_rate_cmd, next_t_us, math_exact);
        const double tp2 = prof2 ? now_ms() : 0.0;

        // 5. Propagate IDMAgents (if R mode) using cur_ego (before history_buffer.append(next_ego)!)
        if (reactive) {
            const double tspan = static_cast<double>(next_t_us) * 1e-6 - static_cast<double>(cur_ego.time_us) * 1e-6;
            const uint32_t ntl0 = db.tl_offsets[step + 1], ntl1 = db.tl_offsets[step + 2];
            const uint32_t no0 = db.obj_offsets[step + 1], no1 = db.obj_offsets[step + 2];
            idm_mgr.propagate_step(
                cur_ego, spec.vehicle, tspan,
                db.tl_entries.data() + ntl0, static_cast<size_t>(ntl1 - ntl0),
                db.objs.data() + no0, static_cast<size_t>(no1 - no0),
                cmap, prof2);
        }
        if (prof2) {
            const double tp3 = now_ms();
            plan_ms += (tp1 - tp0);
            lqr_ms += (tp2 - tp1);
            idm_ms += (tp3 - tp2);
        }

        cur_ego = next_ego;
    }

    if (reactive) {
        out_hist.sim_obj_offsets.push_back(static_cast<uint32_t>(out_hist.sim_objs.size()));
    }
    if (prof2) {
        std::fprintf(
            stderr,
            "[sim_prof] tok=%s react=%d path_pts=%zu n_ag=%zu pinit=%.2fms ainit=%.2fms "
            "plan=%.2fms (obs=%.2f qv=%.2f robs=%.2f rred=%.2f/%llu) lqr=%.2fms "
            "idm=%.2fms (rt=%.2f qv=%.2f ol=%.2f ag=%.2f[str=%.2f els=%.2f i=%.2f d=%.2f f=%.2f s=%.2f g=%.2f] sl=%.2f/%llu upd=%.2f gq=%llu gd=%llu)\n",
            spec.scenario_token.c_str(),
            reactive ? 1 : 0,
            planner.ego_path.prog.size(),
            idm_mgr.agents.size(),
            ts_pinit - ts0,
            ts_ainit - ts_pinit,
            plan_ms,
            planner.prof_obs_ms,
            planner.prof_qview_ms,
            planner.prof_roll_obs_ms,
            planner.prof_roll_red_ms,
            static_cast<unsigned long long>(planner.prof_red_evals),
            lqr_ms,
            idm_ms,
            idm_mgr.prof_route_ms,
            idm_mgr.prof_qv_ms,
            idm_mgr.prof_ol_ms,
            idm_mgr.prof_ag_ms,
            idm_mgr.prof_ag_str_ms,
            idm_mgr.prof_ag_else_ms,
            idm_mgr.prof_ag_inter_ms,
            idm_mgr.prof_ag_def_ms,
            idm_mgr.prof_ag_fast_ms,
            idm_mgr.prof_ag_sqz_ms,
            idm_mgr.prof_ag_geo_ms,
            idm_mgr.prof_sl_ms,
            static_cast<unsigned long long>(idm_mgr.prof_sl_cnt),
            idm_mgr.prof_upd_ms,
            static_cast<unsigned long long>(idm_mgr.prof_geos_q),
            static_cast<unsigned long long>(idm_mgr.prof_geos_d));
    }
    return true;
}

// ---------------------------------------------------------------------------
// Stateful Step-by-Step C++20 Simulator Slot for External / Custom Planners
// ---------------------------------------------------------------------------
struct NativeExternalSimSlotImpl {
    bool reactive{false};
    bool done{false};
    size_t step{0};
    size_t n_sim{0};
    NativeEgoState cur_ego{};
    NativeIdmAgentManager idm_mgr{};
    std::vector<NativeBoxObj> cur_sim_obs;
    NativeSimHistory hist{};
    PlannedTrajBuf traj_buf{};
};

NativeExternalSimSlot::NativeExternalSimSlot() = default;
NativeExternalSimSlot::~NativeExternalSimSlot() = default;
NativeExternalSimSlot::NativeExternalSimSlot(NativeExternalSimSlot&&) noexcept = default;
NativeExternalSimSlot& NativeExternalSimSlot::operator=(NativeExternalSimSlot&&) noexcept = default;
void NativeExternalSimSlot::reset() noexcept { impl.reset(); }

bool init_native_external_slot(
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeCityMap& cmap,
    bool math_exact,
    NativeExternalSimSlot& slot,
    std::string& err_out) {
    const size_t n_frames = db.timestamps.size();
    if (n_frames == 0 || db.expert.size() != n_frames) {
        err_out = "Empty scenario timeline";
        return false;
    }
    if (!slot.impl) {
        slot.impl = std::make_unique<NativeExternalSimSlotImpl>();
    }
    auto& st = *slot.impl;
    st.reactive = spec.idm_agents.enabled;
    // Match StepSimulationTimeController: reached_end() is index >= n_frames - 1,
    // so an n_frames scenario executes exactly max(0, n_frames - 1) planner steps.
    st.n_sim = (n_frames > 0) ? (n_frames - 1) : 0;
    st.done = (st.n_sim == 0);
    st.step = 0;
    st.cur_ego = db.expert[0];

    st.hist.ego_states.clear();
    st.hist.ego_states.reserve(n_frames);
    st.hist.obs_from_db = !st.reactive;
    st.hist.sim_obj_offsets.clear();
    st.hist.sim_objs.clear();
    st.cur_sim_obs.clear();

    if (st.reactive) {
        const uint32_t o0 = db.obj_offsets[0], o1 = db.obj_offsets[1];
        st.idm_mgr.initialize(
            spec.idm_agents, spec.vehicle, st.cur_ego,
            db.objs.data() + o0, static_cast<size_t>(o1 - o0), cmap, math_exact);
        st.hist.sim_obj_offsets.reserve(n_frames + 1);
        st.hist.sim_objs.reserve(n_frames * 48);
        st.idm_mgr.snapshot_active_obs(
            db.objs.data() + o0, static_cast<size_t>(o1 - o0), st.cur_sim_obs);
    }
    return true;
}

bool get_native_external_slot_view(
    const NativeExternalSimSlot& slot,
    const NativeDbScenarioData& db,
    size_t& out_step,
    size_t& out_n_sim,
    bool& out_done,
    NativeEgoState& out_ego,
    const NativeBoxObj*& out_obs_ptr,
    size_t& out_n_obs,
    const NativeTlEntry*& out_tl_ptr,
    size_t& out_n_tl) noexcept {
    if (!slot.impl) return false;
    const auto& st = *slot.impl;
    out_step = st.step;
    out_n_sim = st.n_sim;
    out_done = st.done;
    out_ego = st.cur_ego;
    if (st.done || st.step >= st.n_sim) {
        out_obs_ptr = nullptr;
        out_n_obs = 0;
        out_tl_ptr = nullptr;
        out_n_tl = 0;
        return true;
    }
    if (st.reactive) {
        out_obs_ptr = st.cur_sim_obs.data();
        out_n_obs = st.cur_sim_obs.size();
    } else {
        const uint32_t o0 = db.obj_offsets[st.step], o1 = db.obj_offsets[st.step + 1];
        out_obs_ptr = db.objs.data() + o0;
        out_n_obs = static_cast<size_t>(o1 - o0);
    }
    const uint32_t tl0 = db.tl_offsets[st.step], tl1 = db.tl_offsets[st.step + 1];
    out_tl_ptr = db.tl_entries.data() + tl0;
    out_n_tl = static_cast<size_t>(tl1 - tl0);
    return true;
}

bool get_native_external_slot_frame_obs(
    const NativeExternalSimSlot& slot,
    const NativeDbScenarioData& db,
    size_t frame_idx,
    const NativeBoxObj*& out_obs_ptr,
    size_t& out_n_obs,
    int64_t& out_ts_us) noexcept {
    if (!slot.impl) return false;
    const auto& st = *slot.impl;
    if (frame_idx >= db.timestamps.size()) return false;
    out_ts_us = db.timestamps[frame_idx];
    if (!st.reactive) {
        if (frame_idx + 1 >= db.obj_offsets.size()) return false;
        const uint32_t o0 = db.obj_offsets[frame_idx], o1 = db.obj_offsets[frame_idx + 1];
        out_obs_ptr = db.objs.data() + o0;
        out_n_obs = static_cast<size_t>(o1 - o0);
        return true;
    }
    // Reactive mode: frames 0 .. (recorded-1) live in st.hist.sim_objs; current active frame `st.step` lives in st.cur_sim_obs.
    const size_t n_rec = st.hist.ego_states.size();
    if (frame_idx < n_rec) {
        if (frame_idx + 1 < st.hist.sim_obj_offsets.size()) {
            const uint32_t o0 = st.hist.sim_obj_offsets[frame_idx];
            const uint32_t o1 = st.hist.sim_obj_offsets[frame_idx + 1];
            out_obs_ptr = st.hist.sim_objs.data() + o0;
            out_n_obs = static_cast<size_t>(o1 - o0);
            return true;
        }
        // Last recorded frame before final sentinel offset was pushed: spans [offsets[frame_idx], sim_objs.size())
        if (frame_idx < st.hist.sim_obj_offsets.size()) {
            const uint32_t o0 = st.hist.sim_obj_offsets[frame_idx];
            out_obs_ptr = st.hist.sim_objs.data() + o0;
            out_n_obs = st.hist.sim_objs.size() - static_cast<size_t>(o0);
            return true;
        }
        return false;
    }
    if (!st.done && frame_idx == st.step) {
        out_obs_ptr = st.cur_sim_obs.data();
        out_n_obs = st.cur_sim_obs.size();
        return true;
    }
    return false;
}

bool step_native_external_slot(
    NativeExternalSimSlot& slot,
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeCityMap& cmap,
    bool math_exact,
    const int64_t* t_us,
    const double* rx,
    const double* ry,
    const double* rh,
    size_t k_len,
    std::string& err_out,
    size_t rx_stride,
    size_t ry_stride,
    const double* h_unw_opt) {
    if (!slot.impl) {
        err_out = "Uninitialized NativeExternalSimSlot";
        return false;
    }
    auto& st = *slot.impl;
    if (st.done || st.step >= st.n_sim) {
        return true;
    }

    // 1. Record current ego state & observation into history
    st.hist.ego_states.push_back(st.cur_ego);
    if (st.reactive) {
        st.hist.sim_obj_offsets.push_back(static_cast<uint32_t>(st.hist.sim_objs.size()));
        st.hist.sim_objs.insert(st.hist.sim_objs.end(), st.cur_sim_obs.begin(), st.cur_sim_obs.end());
    }

    // 2. Final step: record sample and finish without running controller/observations
    if (st.step + 1 >= st.n_sim) {
        if (st.reactive) {
            st.hist.sim_obj_offsets.push_back(static_cast<uint32_t>(st.hist.sim_objs.size()));
        }
        st.step = st.n_sim;
        st.done = true;
        return true;
    }

    // 3. Validate & unpack planned trajectory into PlannedTrajBuf (np.unwrap-exact heading)
    if (k_len < 2 || !t_us || !rx || !ry || !rh) {
        err_out = "External planner returned trajectory with < 2 states";
        return false;
    }
    auto& tb = st.traj_buf;
    tb.times_us.resize(k_len);
    tb.ra_x.resize(k_len);
    tb.ra_y.resize(k_len);
    tb.h_raw.resize(k_len);
    tb.h_unw.resize(k_len);

    constexpr double kExtPi = 3.14159265358979323846;
    const size_t srx = (rx_stride == 0) ? 1 : rx_stride;
    const size_t sry = (ry_stride == 0) ? 1 : ry_stride;
    for (size_t i = 0; i < k_len; ++i) {
        const double x_i = rx[i * srx];
        const double y_i = ry[i * sry];
        const double h_i = rh[i];
        if (i > 0 && t_us[i] <= t_us[i - 1]) {
            err_out = "External planner trajectory timestamps are not strictly increasing";
            return false;
        }
        if (!std::isfinite(x_i) || !std::isfinite(y_i) || !std::isfinite(h_i)) {
            err_out = "External planner trajectory contains non-finite coordinates";
            return false;
        }
        tb.times_us[i] = t_us[i];
        tb.ra_x[i] = x_i;
        tb.ra_y[i] = y_i;
        tb.h_raw[i] = h_i;
        if (h_unw_opt != nullptr) {
            tb.h_unw[i] = h_unw_opt[i];
        } else if (i == 0) {
            tb.h_unw[0] = h_i;
        } else {
            const double dd = h_i - rh[i - 1];
            double ddmod = std::fmod(dd + kExtPi, 2.0 * kExtPi);
            if (ddmod < 0.0) ddmod += 2.0 * kExtPi;
            ddmod -= kExtPi;
            if (ddmod == -kExtPi && dd > 0.0) ddmod = kExtPi;
            tb.h_unw[i] = tb.h_unw[i - 1] + ddmod;
        }
    }
    if (st.cur_ego.time_us < tb.times_us.front() || st.cur_ego.time_us > tb.times_us.back()) {
        err_out = "Current simulation timestamp outside external planner trajectory time range";
        return false;
    }

    // 4. Track trajectory with LQRTracker
    double accel_cmd = 0.0, steer_rate_cmd = 0.0;
    if (!run_lqr_track_step(
            spec.controller, spec.vehicle, st.cur_ego, tb, math_exact, accel_cmd, steer_rate_cmd)) {
        err_out = "LQR tracking step failed";
        return false;
    }

    // 5. Propagate ego with KinematicBicycleModel
    const int64_t next_t_us = db.timestamps[st.step + 1];
    const NativeEgoState next_ego = propagate_kinematic_bicycle(
        spec.controller, spec.vehicle, st.cur_ego, accel_cmd, steer_rate_cmd, next_t_us, math_exact);

    // 6. Propagate IDMAgents (if R mode) using cur_ego, then snapshot obs for step + 1
    if (st.reactive) {
        const double tspan = static_cast<double>(next_t_us) * 1e-6 - static_cast<double>(st.cur_ego.time_us) * 1e-6;
        const uint32_t ntl0 = db.tl_offsets[st.step + 1], ntl1 = db.tl_offsets[st.step + 2];
        const uint32_t no0 = db.obj_offsets[st.step + 1], no1 = db.obj_offsets[st.step + 2];
        st.idm_mgr.propagate_step(
            st.cur_ego, spec.vehicle, tspan,
            db.tl_entries.data() + ntl0, static_cast<size_t>(ntl1 - ntl0),
            db.objs.data() + no0, static_cast<size_t>(no1 - no0),
            cmap, false);
        st.idm_mgr.snapshot_active_obs(
            db.objs.data() + no0, static_cast<size_t>(no1 - no0), st.cur_sim_obs);
    }

    st.cur_ego = next_ego;
    st.step += 1;
    return true;
}

NativeSimHistory take_native_external_slot_history(NativeExternalSimSlot& slot) noexcept {
    if (!slot.impl) return NativeSimHistory{};
    return std::move(slot.impl->hist);
}

}  // namespace nuplan_fast
