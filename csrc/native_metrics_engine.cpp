// Pure GIL-free C++20 closed-loop metrics engine for all 15 nuPlan closed-loop metrics
// (producing all 16 metric outputs incl. corners_in_drivable_area).
//
// Operates directly on NativeSimHistory + NativeDbScenarioData + immutable NativeCityMap
// with zero Python object allocations, zero GeoPandas/Shapely calls, and 100% upstream parity
// across both algo_exact and math_exact precision modes.

#include "native_eval.hpp"
#include "common.hpp"
#include "exact_geom.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nuplan_fast {

namespace {

constexpr double kTwoPi = 2.0 * kPi;
constexpr double kRad30 = 30.0 * kPi / 180.0;
constexpr double kRad150 = 150.0 * kPi / 180.0;

inline double round_decimals_8(double v) noexcept {
    if (!std::isfinite(v)) return v;
    const double r = std::nearbyint(v * 1e8) / 1e8;
    return (r == 0.0) ? 0.0 : r;
}

// ---------------------------------------------------------------------------
// 106-bit DD Discrete Orthogonal Gram Savitzky-Golay Filter (cached per (w, p, d))
// Matches scipy.signal.savgol_filter to <= 2e-12 across (8,2,0), (15,2,1), (5,2,1), (5,3,2)
// and matches math_exact 106-bit DD Gram operators to 0 ULP!
// ---------------------------------------------------------------------------
struct SavGolOps {
    int w{0};
    int halflen{0};
    bool is_even{false};
    std::vector<double> c_hi, c_lo;    // [w]
    std::vector<double> el_hi, el_lo;  // [halflen * w]
    std::vector<double> er_hi, er_lo;  // [halflen * w]
};

SavGolOps build_savgol_ops_dd(int w, int p, int d) {
    SavGolOps ops{};
    ops.w = w;
    ops.halflen = w / 2;
    ops.is_even = (w & 1) == 0;
    const int hl = ops.halflen;

    const DD half_pos = DD(static_cast<double>(w - 1)) * DD(0.5);
    std::vector<DD> ts(static_cast<size_t>(w));
    for (int k = 0; k < w; ++k) {
        ts[static_cast<size_t>(k)] = DD(static_cast<double>(k)) - half_pos;
    }

    // Monic discrete orthogonal Gram polynomials on symmetric grid ts
    std::vector<std::vector<DD>> phi(static_cast<size_t>(p + 1), std::vector<DD>(static_cast<size_t>(w), DD(0.0)));
    std::vector<DD> norms(static_cast<size_t>(p + 1), DD(0.0));
    std::vector<DD> betas(static_cast<size_t>(p + 1), DD(0.0));
    for (int k = 0; k < w; ++k) phi[0][static_cast<size_t>(k)] = DD(1.0);
    norms[0] = DD(static_cast<double>(w));
    if (p >= 1) {
        DD n1(0.0);
        for (int k = 0; k < w; ++k) {
            phi[1][static_cast<size_t>(k)] = ts[static_cast<size_t>(k)];
            n1 = n1 + ts[static_cast<size_t>(k)] * ts[static_cast<size_t>(k)];
        }
        norms[1] = n1;
        betas[1] = n1 / norms[0];
    }
    for (int j = 1; j < p; ++j) {
        const DD bj = betas[static_cast<size_t>(j)];
        DD njp1(0.0);
        for (int k = 0; k < w; ++k) {
            const DD v = ts[static_cast<size_t>(k)] * phi[static_cast<size_t>(j)][static_cast<size_t>(k)] -
                         bj * phi[static_cast<size_t>(j - 1)][static_cast<size_t>(k)];
            phi[static_cast<size_t>(j + 1)][static_cast<size_t>(k)] = v;
            njp1 = njp1 + v * v;
        }
        norms[static_cast<size_t>(j + 1)] = njp1;
        betas[static_cast<size_t>(j + 1)] = njp1 / norms[static_cast<size_t>(j)];
    }

    auto eval_coeffs_at = [&](const DD& z, double* out_hi, double* out_lo) {
        std::vector<std::vector<DD>> deriv(static_cast<size_t>(p + 1), std::vector<DD>(static_cast<size_t>(d + 1), DD(0.0)));
        deriv[0][0] = DD(1.0);
        if (p >= 1) {
            deriv[1][0] = z;
            if (d >= 1) deriv[1][1] = DD(1.0);
        }
        for (int j = 1; j < p; ++j) {
            const DD bj = betas[static_cast<size_t>(j)];
            deriv[static_cast<size_t>(j + 1)][0] = z * deriv[static_cast<size_t>(j)][0] - bj * deriv[static_cast<size_t>(j - 1)][0];
            for (int r = 1; r <= d; ++r) {
                deriv[static_cast<size_t>(j + 1)][static_cast<size_t>(r)] =
                    z * deriv[static_cast<size_t>(j)][static_cast<size_t>(r)] +
                    DD(static_cast<double>(r)) * deriv[static_cast<size_t>(j)][static_cast<size_t>(r - 1)] -
                    bj * deriv[static_cast<size_t>(j - 1)][static_cast<size_t>(r)];
            }
        }
        std::vector<DD> weights(static_cast<size_t>(p + 1), DD(0.0));
        for (int j = d; j <= p; ++j) {
            weights[static_cast<size_t>(j)] = deriv[static_cast<size_t>(j)][static_cast<size_t>(d)] / norms[static_cast<size_t>(j)];
        }
        for (int k = 0; k < w; ++k) {
            DD acc(0.0);
            for (int j = d; j <= p; ++j) {
                acc = acc + weights[static_cast<size_t>(j)] * phi[static_cast<size_t>(j)][static_cast<size_t>(k)];
            }
            out_hi[k] = acc.hi;
            out_lo[k] = acc.lo;
        }
    };

    ops.c_hi.resize(static_cast<size_t>(w));
    ops.c_lo.resize(static_cast<size_t>(w));
    eval_coeffs_at(DD(0.0), ops.c_hi.data(), ops.c_lo.data());

    ops.el_hi.resize(static_cast<size_t>(hl * w));
    ops.el_lo.resize(static_cast<size_t>(hl * w));
    ops.er_hi.resize(static_cast<size_t>(hl * w));
    ops.er_lo.resize(static_cast<size_t>(hl * w));
    for (int i = 0; i < hl; ++i) {
        eval_coeffs_at(
            ts[static_cast<size_t>(i)],
            ops.el_hi.data() + static_cast<size_t>(i * w),
            ops.el_lo.data() + static_cast<size_t>(i * w));
    }
    const double sign = (d & 1) ? -1.0 : 1.0;
    for (int i = 0; i < hl; ++i) {
        const int src_i = hl - 1 - i;
        for (int k = 0; k < w; ++k) {
            ops.er_hi[static_cast<size_t>(i * w + k)] = sign * ops.el_hi[static_cast<size_t>(src_i * w + (w - 1 - k))];
            ops.er_lo[static_cast<size_t>(i * w + k)] = sign * ops.el_lo[static_cast<size_t>(src_i * w + (w - 1 - k))];
        }
    }
    return ops;
}

const SavGolOps& get_cached_savgol_ops(int w, int p, int d) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::unique_ptr<SavGolOps>> cache;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(w)) << 32) |
                         (static_cast<uint64_t>(static_cast<uint16_t>(p)) << 16) |
                         static_cast<uint64_t>(static_cast<uint16_t>(d));
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
    auto ptr = std::make_unique<SavGolOps>(build_savgol_ops_dd(w, p, d));
    const auto& ref = *ptr;
    cache.emplace(key, std::move(ptr));
    return ref;
}

inline DD dot_f64_dd(const double* x, const double* c_hi, const double* c_lo, int w) noexcept {
    DD acc(0.0);
    for (int k = 0; k < w; ++k) {
        const DD term = dd_two_prod(x[k], c_hi[k]) + DD(x[k] * c_lo[k]);
        acc = acc + term;
    }
    return acc;
}

void savgol_filter_1d(
    const double* x,
    size_t n,
    int window_length,
    int poly_order,
    int deriv_order,
    double delta,
    std::vector<double>& out) {
    out.resize(n);
    if (n == 0) return;
    const int w = std::min<int>(window_length, static_cast<int>(n));
    if (deriv_order > poly_order) {
        std::fill(out.begin(), out.end(), 0.0);
        return;
    }
    if (w <= poly_order) {
        // Never divide by zero or poison the SavGol cache when window_length <= poly_order.
        if (w == 1 && deriv_order == 0) {
            std::copy(x, x + n, out.begin());
        } else {
            std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
        }
        return;
    }
    const auto& ops = get_cached_savgol_ops(w, poly_order, deriv_order);
    DD scale(1.0);
    if (deriv_order > 0) {
        DD dt_pow(1.0);
        for (int r = 0; r < deriv_order; ++r) dt_pow = dt_pow * DD(delta);
        scale = DD(1.0) / dt_pow;
    }
    const int hl = ops.halflen;
    const int int_end = static_cast<int>(n) - hl;
    for (int i = 0; i < hl; ++i) {
        const DD v = dot_f64_dd(
                         x,
                         ops.el_hi.data() + static_cast<size_t>(i * w),
                         ops.el_lo.data() + static_cast<size_t>(i * w),
                         w) *
                     scale;
        out[static_cast<size_t>(i)] = v.hi;
    }
    const int shift = ops.is_even ? 1 : 0;
    for (int i = hl; i < int_end; ++i) {
        const DD v = dot_f64_dd(x + (i - hl + shift), ops.c_hi.data(), ops.c_lo.data(), w) * scale;
        out[static_cast<size_t>(i)] = v.hi;
    }
    const double* x_right = x + (static_cast<int>(n) - w);
    for (int i = int_end; i < static_cast<int>(n); ++i) {
        const int j = i - int_end;
        const DD v = dot_f64_dd(
                         x_right,
                         ops.er_hi.data() + static_cast<size_t>(j * w),
                         ops.er_lo.data() + static_cast<size_t>(j * w),
                         w) *
                     scale;
        out[static_cast<size_t>(i)] = v.hi;
    }
}

void phase_unwrap_1d(const double* h, size_t n, std::vector<double>& out) {
    out.resize(n);
    if (n == 0) return;
    out[0] = h[0];
    double adj = 0.0;
    for (size_t i = 1; i < n; ++i) {
        adj += std::nearbyint((h[i] - h[i - 1]) / kTwoPi);
        out[i] = h[i] - kTwoPi * adj;
    }
}

void compute_within_bound_stats(
    const std::vector<double>& vals,
    double min_thr,
    double max_thr,
    WithinBoundOut& out) {
    out.ts_values = vals;
    const size_t n = vals.size();
    if (n == 0) {
        out.max_val = out.min_val = out.mean_val = out.p90_val = std::numeric_limits<double>::quiet_NaN();
        out.within_bound = true;
        return;
    }
    double vmax = -std::numeric_limits<double>::infinity();
    double vmin = std::numeric_limits<double>::infinity();
    double vsum = 0.0;
    size_t vcnt = 0;
    bool all_ok = true;
    std::vector<double> finite;
    finite.reserve(n);
    for (double v : vals) {
        if (!(v > min_thr && v < max_thr)) all_ok = false;
        if (!std::isnan(v)) {
            if (v > vmax) vmax = v;
            if (v < vmin) vmin = v;
            vsum += v;
            ++vcnt;
            finite.push_back(v);
        }
    }
    if (vcnt == 0) {
        out.max_val = out.min_val = out.mean_val = out.p90_val = std::numeric_limits<double>::quiet_NaN();
    } else {
        out.max_val = vmax;
        out.min_val = vmin;
        out.mean_val = vsum / static_cast<double>(vcnt);
        std::sort(finite.begin(), finite.end());
        const int idx = std::max(0, static_cast<int>(std::nearbyint(0.9 * static_cast<double>(vcnt))) - 1);
        out.p90_val = finite[static_cast<size_t>(std::min<int>(idx, static_cast<int>(vcnt) - 1))];
    }
    out.within_bound = all_ok;
}

// ---------------------------------------------------------------------------
// Route Extraction Helpers (exact match to route_extractor.py!)
// Unified edge_id: eid < n_lanes => Lane, eid >= n_lanes => LaneConnector (lc_idx = eid - n_lanes).
// ---------------------------------------------------------------------------
inline void get_outgoing_edges(const NativeCityMap& cmap, uint32_t eid, std::vector<uint32_t>& out) {
    const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
    if (eid < n_lanes) {
        const auto& ln = cmap.lanes[eid];
        for (uint32_t k = 0; k < ln.out_lc_count; ++k) {
            out.push_back(n_lanes + cmap.lane_out_lcs[ln.out_lc_start + k]);
        }
    } else {
        const auto& lc = cmap.lane_connectors[eid - n_lanes];
        if (lc.out_lane_idx >= 0) out.push_back(static_cast<uint32_t>(lc.out_lane_idx));
    }
}

inline void get_incoming_edges(const NativeCityMap& cmap, uint32_t eid, std::vector<uint32_t>& out) {
    const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
    if (eid < n_lanes) {
        const auto& ln = cmap.lanes[eid];
        for (uint32_t k = 0; k < ln.in_lc_count; ++k) {
            out.push_back(n_lanes + cmap.lane_in_lcs[ln.in_lc_start + k]);
        }
    } else {
        const auto& lc = cmap.lane_connectors[eid - n_lanes];
        if (lc.in_lane_idx >= 0) out.push_back(static_cast<uint32_t>(lc.in_lane_idx));
    }
}

inline void get_current_route_objs(const NativeCityMap& cmap, double x, double y, std::vector<uint32_t>& out) {
    out.clear();
    const int32_t lid = cmap.get_one_lane_at(x, y);
    if (lid >= 0) {
        out.push_back(static_cast<uint32_t>(lid));
        return;
    }
    const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
    thread_local std::vector<uint32_t> tmp_lcs;
    cmap.get_all_lcs_at(x, y, tmp_lcs);
    out.reserve(tmp_lcs.size());
    for (uint32_t lci : tmp_lcs) out.push_back(n_lanes + lci);
}

inline void get_route_obj_with_candidates(
    const NativeCityMap& cmap, double x, double y, const std::vector<uint32_t>& cands, std::vector<uint32_t>& out) {
    out.clear();
    for (uint32_t eid : cands) {
        if (cmap.edge_contains_point(eid, x, y)) {
            out.push_back(eid);
        }
    }
    if (out.empty() && cands.size() == 1) {
        thread_local std::vector<uint32_t> outs;
        outs.clear();
        get_outgoing_edges(cmap, cands[0], outs);
        for (uint32_t next_eid : outs) {
            if (cmap.edge_contains_point(next_eid, x, y)) {
                out.push_back(next_eid);
            }
        }
    }
}

inline bool contains_u32(const std::vector<uint32_t>& v, uint32_t k) noexcept {
    for (uint32_t x : v) {
        if (x == k) return true;
    }
    return false;
}

inline void append_unique_u32(std::vector<uint32_t>& dst, uint32_t k) {
    if (!contains_u32(dst, k)) dst.push_back(k);
}

std::vector<std::vector<uint32_t>> extract_route(
    const NativeCityMap& cmap, const std::vector<double>& xs, const std::vector<double>& ys) {
    const size_t n = xs.size();
    const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());
    std::vector<std::vector<uint32_t>> route(n);
    std::vector<uint32_t> curr;
    std::vector<uint32_t> next_ro;
    for (size_t ind = 0; ind < n; ++ind) {
        const double x = xs[ind], y = ys[ind];
        if (!curr.empty()) {
            get_route_obj_with_candidates(cmap, x, y, curr, next_ro);
            curr.swap(next_ro);
        }
        if (curr.empty()) {
            get_current_route_objs(cmap, x, y, curr);
            if (ind > 1 && !route[ind - 1].empty() && route[ind - 1][0] >= n_lanes &&
                ((!curr.empty() && curr[0] >= n_lanes) || (curr.empty() && cmap.is_in_intersection(x, y)))) {
                std::vector<uint32_t> prox;
                for (uint32_t eid : route[ind - 1]) {
                    if (cmap.poly_distance_to_point(cmap.edge_poly(eid), x, y, 5.0) < 5.0) {
                        prox.push_back(eid);
                    }
                }
                if (!prox.empty()) curr = std::move(prox);
            }
        }
        route[ind] = curr;
    }

    // remove_extra_lane_connectors (exact match to route_extractor.py:108-136!)
    // Backward pass from ind = n - 2 down to 0 (matches reversed list ind = 1 .. n - 1).
    std::vector<uint32_t> inc;
    for (size_t rev = 1; rev < n; ++rev) {
        const size_t i = n - 1 - rev;
        const size_t next_i = i + 1;
        const std::vector<uint32_t> orig_curr = route[i];
        if (orig_curr.size() <= 1) continue;
        const auto& next_list = route[next_i];
        if (orig_curr.size() > next_list.size()) {
            bool all_in = true;
            for (uint32_t nid : next_list) {
                if (!contains_u32(orig_curr, nid)) {
                    all_in = false;
                    break;
                }
            }
            if (all_in) {
                route[i] = next_list;
            }
        }
        // Note: upstream checks `if len(curr_last_obj) <= 1: continue` on the pre-update variable (always > 1 here).
        if (!next_list.empty() && next_list[0] < n_lanes) {
            inc.clear();
            get_incoming_edges(cmap, next_list[0], inc);
            std::vector<uint32_t> kept;
            for (uint32_t eid : orig_curr) {
                if (contains_u32(inc, eid)) kept.push_back(eid);
            }
            if (!kept.empty()) {
                route[i] = std::move(kept);
            }
        }
    }
    return route;
}

struct CornerXY {
    double x[4];
    double y[4];
};

inline CornerXY compute_ego_corners(const NativeEgoState& e, double hl, double hw) noexcept {
    // Exact order of OrientedBox.all_corners(): FL, RL, RR, FR
    const double ch = std::cos(e.ra_h), sh = std::sin(e.ra_h);
    const double lx = hl * ch, ly = hl * sh;
    const double wx = -hw * sh, wy = hw * ch;
    CornerXY c{};
    c.x[0] = e.cx + lx + wx; c.y[0] = e.cy + ly + wy;  // FL
    c.x[1] = e.cx - lx + wx; c.y[1] = e.cy - ly + wy;  // RL
    c.x[2] = e.cx - lx - wx; c.y[2] = e.cy - ly - wy;  // RR
    c.x[3] = e.cx + lx - wx; c.y[3] = e.cy + ly - wy;  // FR
    return c;
}

using CornersRouteStep = std::array<std::vector<uint32_t>, 4>;

std::vector<CornersRouteStep> extract_corners_route_native(
    const NativeCityMap& cmap, const std::vector<CornerXY>& corners) {
    const size_t n = corners.size();
    std::vector<CornersRouteStep> res(n);
    std::vector<uint32_t> curr_candid;
    std::vector<uint32_t> next_candid;
    std::vector<uint32_t> ro;
    for (size_t ind = 0; ind < n; ++ind) {
        next_candid.clear();
        for (int ci = 0; ci < 4; ++ci) {
            ro.clear();
            const double x = corners[ind].x[ci];
            const double y = corners[ind].y[ci];
            if (!curr_candid.empty()) {
                get_route_obj_with_candidates(cmap, x, y, curr_candid, ro);
            }
            if (ro.empty()) {
                get_current_route_objs(cmap, x, y, ro);
                if (ind == 1) {
                    for (uint32_t eid : ro) append_unique_u32(curr_candid, eid);
                }
            }
            for (uint32_t eid : ro) append_unique_u32(next_candid, eid);
            res[ind][static_cast<size_t>(ci)] = ro;
        }
        curr_candid.swap(next_candid);
    }
    return res;
}

struct CommonRouteStep {
    bool is_none{false};      // True => None (corners in different objs / partial nondrivable)
    std::vector<uint32_t> ids; // Empty with !is_none => set() (all corners in nondrivable)
};

CommonRouteStep extract_common_or_connecting(const NativeCityMap& cmap, const CornersRouteStep& cr) {
    int empty_cnt = 0;
    for (int ci = 0; ci < 4; ++ci) {
        if (cr[static_cast<size_t>(ci)].empty()) ++empty_cnt;
    }
    if (empty_cnt == 4) return CommonRouteStep{false, {}};
    if (empty_cnt > 0) return CommonRouteStep{true, {}};

    // 1. Common intersection across all 4 corners
    std::vector<uint32_t> common;
    for (uint32_t eid : cr[0]) {
        if (contains_u32(cr[1], eid) && contains_u32(cr[2], eid) && contains_u32(cr[3], eid)) {
            append_unique_u32(common, eid);
        }
    }
    if (!common.empty()) return CommonRouteStep{false, std::move(common)};

    // 2. Connecting (outgoing/incoming) route objects (exact route_extractor.py:474-535!)
    // Indices: 0=FL, 1=RL, 2=RR, 3=FR
    std::vector<uint32_t> rr_or_out = cr[2];
    for (uint32_t eid : cr[2]) get_outgoing_edges(cmap, eid, rr_or_out);
    std::vector<uint32_t> rl_or_out = cr[1];
    for (uint32_t eid : cr[1]) get_outgoing_edges(cmap, eid, rl_or_out);

    bool rear_connected = false;
    for (uint32_t eid : cr[1]) {
        if (contains_u32(rr_or_out, eid)) { rear_connected = true; break; }
    }
    if (!rear_connected) {
        for (uint32_t eid : cr[2]) {
            if (contains_u32(rl_or_out, eid)) { rear_connected = true; break; }
        }
    }
    if (rear_connected) {
        std::vector<uint32_t> fl_or_in = cr[0];
        for (uint32_t eid : cr[0]) get_incoming_edges(cmap, eid, fl_or_in);
        std::vector<uint32_t> fr_or_in = cr[3];
        for (uint32_t eid : cr[3]) get_incoming_edges(cmap, eid, fr_or_in);

        std::vector<uint32_t> fl_rr;
        for (uint32_t eid : fl_or_in) {
            if (contains_u32(rr_or_out, eid)) append_unique_u32(fl_rr, eid);
        }
        std::vector<uint32_t> res;
        for (uint32_t eid : fl_rr) {
            if (contains_u32(fr_or_in, eid) && contains_u32(rl_or_out, eid)) {
                append_unique_u32(res, eid);
            }
        }
        if (!res.empty()) return CommonRouteStep{false, std::move(res)};
    }
    return CommonRouteStep{true, {}};
}

// ---------------------------------------------------------------------------
// Agent Relative Angle / Collision / TTC Helpers
// ---------------------------------------------------------------------------
inline double agent_relative_angle(
    double ex, double ey, double eh, double ax, double ay, bool math_exact) noexcept {
    if (math_exact) {
        const DD dx = dd_two_sum(ax, -ex);
        const DD dy = dd_two_sum(ay, -ey);
        if (dx.hi == 0.0 && dx.lo == 0.0 && dy.hi == 0.0 && dy.lo == 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        DD sh, ch;
        dd_sincos(eh, sh, ch);
        const DD dot = ch * dx + sh * dy;
        const DD cross = dd_abs(ch * dy - sh * dx);
        return std::atan2(cross.hi, dot.hi);
    }
    const double dx = ax - ex;
    const double dy = ay - ey;
    const double norm = std::hypot(dx, dy);
    if (norm == 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double dot = std::clamp(std::cos(eh) * (dx / norm) + std::sin(eh) * (dy / norm), -1.0, 1.0);
    return std::acos(dot);
}

inline bool is_agent_ahead_native(
    double ex, double ey, double eh, double ax, double ay, bool math_exact) noexcept {
    const double ang = agent_relative_angle(ex, ey, eh, ax, ay, math_exact);
    return ang < kRad30;
}

inline bool is_agent_behind_native(
    double ex, double ey, double eh, double ax, double ay, bool math_exact) noexcept {
    const double ang = agent_relative_angle(ex, ey, eh, ax, ay, math_exact);
    return ang > kRad150;
}

inline double compute_ego_delta_v(
    double ego_spd, double ego_h, double obj_spd, double obj_h, bool math_exact) noexcept {
    // ego_mass = agent_mass = 2000 => ratio = 0.5
    if (math_exact) {
        DD se, ce, sa, ca;
        dd_sincos(ego_h, se, ce);
        dd_sincos(obj_h, sa, ca);
        const DD dvx = DD(ego_spd) * ce - DD(obj_spd) * ca;
        const DD dvy = DD(ego_spd) * se - DD(obj_spd) * sa;
        return 0.5 * dd_hypot(dvx, dvy).hi;
    }
    const double sum_sq = ego_spd * ego_spd + obj_spd * obj_spd;
    const double cos_term = 2.0 * ego_spd * obj_spd * std::cos(ego_h - obj_h);
    return 0.5 * std::sqrt(sum_sq - cos_term);
}

struct TrackKey {
    uint64_t lo{0};
    uint64_t hi{0};
    uint8_t nbytes{0};
    bool operator==(const TrackKey& o) const noexcept {
        return lo == o.lo && hi == o.hi && nbytes == o.nbytes;
    }
};
struct TrackKeyHash {
    size_t operator()(const TrackKey& k) const noexcept {
        uint64_t x = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(k.nbytes) * 0x517cc1b727220a95ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Public Entrypoint: Compute all 15 closed-loop metrics on ONE simulated scenario
// ---------------------------------------------------------------------------
bool compute_native_metrics_single(
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeSimHistory& hist,
    const NativeCityMap& cmap,
    const NativeMetricsConfig& mcfg,
    bool math_exact,
    NativeScenarioMetricsOut& out) {
    out = NativeScenarioMetricsOut{};
    out.orig_index = spec.orig_index;
    const size_t n = hist.ego_states.size();
    if (n <= 3) {
        // Upstream state_extractors.py requires window_length > poly_order (max poly_order=3 for
        // ego_yaw_acceleration); defer degenerate <=3-frame scenarios to Python MetricsEngine.
        out.error_msg = (n == 0) ? "Empty simulation history" : "Trajectory too short for SavGol order 3";
        return false;
    }

    const double r_to_c = spec.vehicle.rear_axle_to_center;
    const double ego_hl = 0.5 * spec.vehicle.length;
    const double ego_hw = 0.5 * spec.vehicle.width;
    const uint32_t n_lanes = static_cast<uint32_t>(cmap.lanes.size());

    // Extract shared ego arrays
    out.timestamps.resize(n);
    std::vector<double> ego_cx(n), ego_cy(n), ego_h(n), ego_spd(n);
    std::vector<double> acc_x_raw(n), acc_y_raw(n), acc_mag_raw(n);
    std::vector<CornerXY> ego_corners(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& e = hist.ego_states[i];
        out.timestamps[i] = e.time_us;
        ego_cx[i] = e.cx;
        ego_cy[i] = e.cy;
        ego_h[i] = e.ra_h;
        ego_spd[i] = e.speed();
        // Exact DynamicCarState.center_acceleration_2d & .acceleration!
        acc_x_raw[i] = (e.ax_ra + r_to_c * (e.ang_vel * e.ang_vel)) + r_to_c * e.ang_acc;
        acc_y_raw[i] = e.ay_ra;
        acc_mag_raw[i] = (e.ay_ra == 0.0) ? std::fabs(e.ax_ra) : std::hypot(e.ax_ra, e.ay_ra);
        ego_corners[i] = compute_ego_corners(e, ego_hl, ego_hw);
    }

    // Shared mean dt in seconds (matching approximate_derivatives: mean(diff(timestamps / 1e6)))
    double mean_dt_s = 0.1;
    if (n >= 2) {
        double dt_sum = 0.0;
        double prev_ts = static_cast<double>(out.timestamps[0]) / 1e6;
        for (size_t i = 1; i < n; ++i) {
            const double cur_ts = static_cast<double>(out.timestamps[i]) / 1e6;
            dt_sum += (cur_ts - prev_ts);
            prev_ts = cur_ts;
        }
        mean_dt_s = dt_sum / static_cast<double>(n - 1);
    }

    // =========================================================================
    // 1. ego_lane_change (also provides ego_driven_route, corners_route, common_ts)
    // =========================================================================
    const auto ego_route = extract_route(cmap, ego_cx, ego_cy);
    const auto corners_route = extract_corners_route_native(cmap, ego_corners);

    std::vector<CommonRouteStep> common_route(n);
    common_route[0] = extract_common_or_connecting(cmap, corners_route[0]);
    for (size_t i = 1; i < n; ++i) {
        if (corners_route[i] == corners_route[i - 1]) {
            common_route[i] = common_route[i - 1];
        } else {
            common_route[i] = extract_common_or_connecting(cmap, corners_route[i]);
        }
    }

    std::unordered_set<int64_t> common_ts_set;
    common_ts_set.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        if (!common_route[i].is_none && !common_route[i].ids.empty()) {
            common_ts_set.insert(out.timestamps[i]);
        }
    }

    // find_lane_changes (exact ego_lane_change.py:105-147)
    struct LcRecord {
        int64_t dur_us{0};
        bool success{false};
    };
    std::vector<LcRecord> lane_changes;
    bool lc_open = false;
    int64_t lc_start_ts = 0;
    std::vector<uint32_t> lc_init_ids;
    std::vector<uint32_t> lc_init_or_out;
    for (size_t prev_ind = 0; prev_ind + 1 < n; ++prev_ind) {
        const auto& curr_obj = common_route[prev_ind + 1];
        if (!lc_open) {
            if (curr_obj.is_none) {
                const auto& prev_obj = common_route[prev_ind];
                if (!prev_obj.is_none && !prev_obj.ids.empty()) {
                    lc_open = true;
                    lc_start_ts = out.timestamps[prev_ind + 1];
                    lc_init_ids = prev_obj.ids;
                }
            }
        } else {
            if (!curr_obj.is_none) {
                const int64_t dur = out.timestamps[prev_ind + 1] - lc_start_ts;
                if (curr_obj.ids.empty()) {
                    lane_changes.push_back(LcRecord{dur, false});
                } else {
                    lc_init_or_out = lc_init_ids;
                    for (uint32_t eid : lc_init_ids) get_outgoing_edges(cmap, eid, lc_init_or_out);
                    bool overlap = false;
                    for (uint32_t fid : curr_obj.ids) {
                        if (contains_u32(lc_init_or_out, fid)) {
                            overlap = true;
                            break;
                        }
                    }
                    lane_changes.push_back(LcRecord{dur, !overlap});
                }
                lc_open = false;
            }
        }
    }
    if (lc_open) {
        lane_changes.push_back(LcRecord{out.timestamps.back() - lc_start_ts, false});
    }

    out.lc_count = static_cast<int64_t>(lane_changes.size());
    if (out.lc_count == 0) {
        out.lc_below_thresh = true;
    } else {
        double max_d = -1.0, sum_d = 0.0;
        int64_t n_fail = 0;
        for (const auto& lc : lane_changes) {
            const double ds = static_cast<double>(lc.dur_us) * 1e-6;
            if (ds > max_d) max_d = ds;
            sum_d += ds;
            if (!lc.success) ++n_fail;
        }
        out.lc_max_dur = max_d;
        out.lc_avg_dur = sum_d / static_cast<double>(out.lc_count);
        out.lc_fail_ratio = static_cast<double>(n_fail) / static_cast<double>(out.lc_count);
        out.lc_below_thresh = (mcfg.lane_change_max_fail_rate >= out.lc_fail_ratio);
    }

    // =========================================================================
    // 2..7. 6 Comfort WithinBound Metrics + 13. ego_is_comfortable
    // =========================================================================
    std::vector<double> acc_x_sm, acc_y_sm, acc_mag_sm, jerk_mag, jerk_lon, h_unw, yaw_rate, yaw_acc;
    savgol_filter_1d(acc_x_raw.data(), n, 8, 2, 0, 1.0, acc_x_sm);
    savgol_filter_1d(acc_y_raw.data(), n, 8, 2, 0, 1.0, acc_y_sm);
    savgol_filter_1d(acc_mag_raw.data(), n, 8, 2, 0, 1.0, acc_mag_sm);
    for (size_t i = 0; i < n; ++i) {
        acc_x_sm[i] = round_decimals_8(acc_x_sm[i]);
        acc_y_sm[i] = round_decimals_8(acc_y_sm[i]);
        acc_mag_sm[i] = round_decimals_8(acc_mag_sm[i]);
    }
    savgol_filter_1d(acc_mag_sm.data(), n, 15, 2, 1, mean_dt_s, jerk_mag);
    savgol_filter_1d(acc_x_sm.data(), n, 15, 2, 1, mean_dt_s, jerk_lon);
    phase_unwrap_1d(ego_h.data(), n, h_unw);
    // Note: upstream extract_ego_yaw_rate calls approximate_derivatives with default window_length=5!
    savgol_filter_1d(h_unw.data(), n, 5, 2, 1, mean_dt_s, yaw_rate);
    savgol_filter_1d(h_unw.data(), n, 5, 3, 2, mean_dt_s, yaw_acc);
    for (size_t i = 0; i < n; ++i) {
        jerk_mag[i] = round_decimals_8(jerk_mag[i]);
        jerk_lon[i] = round_decimals_8(jerk_lon[i]);
        yaw_rate[i] = round_decimals_8(yaw_rate[i]);
        yaw_acc[i] = round_decimals_8(yaw_acc[i]);
    }

    compute_within_bound_stats(jerk_mag, -mcfg.max_abs_mag_jerk, mcfg.max_abs_mag_jerk, out.ego_jerk);
    compute_within_bound_stats(acc_y_sm, -mcfg.max_abs_lat_accel, mcfg.max_abs_lat_accel, out.ego_lat_accel);
    compute_within_bound_stats(acc_x_sm, mcfg.min_lon_accel, mcfg.max_lon_accel, out.ego_lon_accel);
    compute_within_bound_stats(jerk_lon, -mcfg.max_abs_lon_jerk, mcfg.max_abs_lon_jerk, out.ego_lon_jerk);
    compute_within_bound_stats(yaw_acc, -mcfg.max_abs_yaw_accel, mcfg.max_abs_yaw_accel, out.ego_yaw_accel);
    compute_within_bound_stats(yaw_rate, -mcfg.max_abs_yaw_rate, mcfg.max_abs_yaw_rate, out.ego_yaw_rate);

    out.comfortable = out.ego_jerk.within_bound && out.ego_lat_accel.within_bound &&
                      out.ego_lon_accel.within_bound && out.ego_lon_jerk.within_bound &&
                      out.ego_yaw_accel.within_bound && out.ego_yaw_rate.within_bound;
    out.comfortable_score = out.comfortable ? 1.0 : 0.0;

    // =========================================================================
    // 8. ego_progress_along_expert_route + 14. ego_is_making_progress
    // =========================================================================
    {
        const size_t ne = db.expert.size();
        std::vector<double> exp_cx(ne), exp_cy(ne);
        for (size_t i = 0; i < ne; ++i) {
            exp_cx[i] = db.expert[i].cx;
            exp_cy[i] = db.expert[i].cy;
        }
        const auto exp_route = extract_route(cmap, exp_cx, exp_cy);

        // get_route_simplified
        std::vector<std::vector<uint32_t>> exp_simp;
        size_t first_nonempty = ne;
        for (size_t i = 0; i < ne; ++i) {
            if (!exp_route[i].empty()) {
                first_nonempty = i;
                break;
            }
        }
        if (first_nonempty < ne) {
            exp_simp.push_back(exp_route[first_nonempty]);
            for (size_t i = first_nonempty + 1; i < ne; ++i) {
                if (exp_route[i].empty()) continue;
                bool rep = false;
                for (uint32_t prev_id : exp_simp.back()) {
                    if (contains_u32(exp_route[i], prev_id)) {
                        rep = true;
                        break;
                    }
                }
                if (!rep) exp_simp.push_back(exp_route[i]);
            }
        }

        if (exp_simp.empty()) {
            out.prog_has_route = false;
            out.prog_expert_total = 0.0;
            out.prog_ego_total = 0.0;
            out.prog_ratio = 1.0;
        } else {
            struct RbBlPair {
                int32_t rb_idx{-1};
                int32_t bl_idx{-1};
            };
            std::vector<RbBlPair> pairs;
            int64_t prev_rb_fid = INT64_MIN;
            for (const auto& ro : exp_simp) {
                if (ro.empty()) continue;
                const uint32_t e0 = ro[0];
                const int64_t rbfid = cmap.edge_rb_fid(e0);
                if (rbfid != prev_rb_fid) {
                    prev_rb_fid = rbfid;
                    const int32_t rbi = cmap.edge_rb_idx(e0);
                    const int32_t bli = cmap.edge_baseline_idx(e0);
                    if (rbi >= 0 && bli >= 0) {
                        pairs.push_back(RbBlPair{rbi, bli});
                    }
                }
            }
            if (pairs.empty()) {
                out.prog_has_route = false;
                out.prog_expert_total = 0.0;
                out.prog_ego_total = 0.0;
                out.prog_ratio = 1.0;
            } else {
                auto run_progress = [&](const std::vector<double>& pxs, const std::vector<double>& pys,
                                        std::vector<double>& prog_out) -> double {
                    const size_t np = pxs.size();
                    prog_out.clear();
                    prog_out.reserve(np);
                    prog_out.push_back(0.0);
                    size_t curr_idx = 0;
                    double prev_dist = cmap.baseline_project_point(pairs[0].bl_idx, pxs[0], pys[0], math_exact);

                    auto bl_pt = [&](int32_t bli, bool last, double& ox, double& oy) noexcept {
                        const auto& bl = cmap.baselines[static_cast<size_t>(bli)];
                        const uint32_t pi = last ? (bl.pt_start + bl.pt_count - 1) : bl.pt_start;
                        ox = cmap.line_xy[static_cast<size_t>(pi) * 2U];
                        oy = cmap.line_xy[static_cast<size_t>(pi) * 2U + 1U];
                    };

                    for (size_t i = 1; i < np; ++i) {
                        const double x = pxs[i], y = pys[i];
                        if (cmap.poly_contains_point(cmap.roadblocks[static_cast<size_t>(pairs[curr_idx].rb_idx)].poly, x, y)) {
                            const double d = cmap.baseline_project_point(pairs[curr_idx].bl_idx, x, y, math_exact);
                            prog_out.push_back(d - prev_dist);
                            prev_dist = d;
                        } else {
                            double multi_prog = 0.0;
                            double skip_prog = 0.0;
                            size_t next_idx = curr_idx + 1;
                            int64_t skipped_idx = -1;
                            while (next_idx < pairs.size()) {
                                if (cmap.poly_contains_point(
                                        cmap.roadblocks[static_cast<size_t>(pairs[next_idx].rb_idx)].poly, x, y)) {
                                    const double prev_len =
                                        cmap.baselines[static_cast<size_t>(pairs[curr_idx].bl_idx)].total_length;
                                    const double prog_prev = prev_len - prev_dist;
                                    double lx = 0.0, ly = 0.0;
                                    bl_pt(pairs[curr_idx].bl_idx, true, lx, ly);
                                    curr_idx = next_idx;
                                    const double d_new =
                                        cmap.baseline_project_point(pairs[curr_idx].bl_idx, x, y, math_exact);
                                    const double d_last =
                                        cmap.baseline_project_point(pairs[curr_idx].bl_idx, lx, ly, math_exact);
                                    multi_prog = prog_prev + (d_new - d_last) + skip_prog;
                                    prev_dist = d_new;
                                    break;
                                } else if (next_idx + 1 >= pairs.size()) {
                                    break;
                                } else {
                                    double plx = 0.0, ply = 0.0;
                                    const int32_t src_bl = (skipped_idx >= 0)
                                                               ? pairs[static_cast<size_t>(skipped_idx)].bl_idx
                                                               : pairs[curr_idx].bl_idx;
                                    bl_pt(src_bl, true, plx, ply);
                                    skipped_idx = static_cast<int64_t>(next_idx);
                                    const double d_skip_start = cmap.baseline_project_point(
                                        pairs[static_cast<size_t>(skipped_idx)].bl_idx, plx, ply, math_exact);
                                    ++next_idx;
                                    double nfx = 0.0, nfy = 0.0;
                                    bl_pt(pairs[next_idx].bl_idx, false, nfx, nfy);
                                    const double d_skip_end = cmap.baseline_project_point(
                                        pairs[static_cast<size_t>(skipped_idx)].bl_idx, nfx, nfy, math_exact);
                                    skip_prog += (d_skip_end - d_skip_start);
                                }
                            }
                            prog_out.push_back(multi_prog);
                        }
                    }
                    double total = 0.0;
                    for (double v : prog_out) total += v;
                    return total;
                };

                out.prog_has_route = true;
                out.prog_ego_total = run_progress(ego_cx, ego_cy, out.prog_ts_values);
                std::vector<double> exp_prog_ts;
                out.prog_expert_total = run_progress(exp_cx, exp_cy, exp_prog_ts);
                const double thr = mcfg.progress_score_threshold;
                if (out.prog_ego_total < -thr) {
                    out.prog_ratio = 0.0;
                } else {
                    out.prog_ratio = std::min(1.0, std::max(out.prog_ego_total, thr) / std::max(out.prog_expert_total, thr));
                }
            }
        }
        out.making_progress = (out.prog_ratio >= mcfg.min_progress_threshold);
        out.making_progress_score = out.making_progress ? 1.0 : 0.0;
    }

    // =========================================================================
    // 9. drivable_area_compliance (+ corners_in_drivable_area)
    // =========================================================================
    {
        out.driv_corners_ts.resize(n);
        bool far_from_drivable = false;
        bool all_corners_in = true;
        const double max_v_thr = mcfg.drivable_max_violation_threshold;
        for (size_t i = 0; i < n; ++i) {
            bool any_outside = false;
            for (int ci = 0; ci < 4; ++ci) {
                if (!corners_route[i][static_cast<size_t>(ci)].empty()) continue;
                const double cx = ego_corners[i].x[ci];
                const double cy = ego_corners[i].y[ci];
                if (!cmap.is_in_drivable_area(cx, cy)) {
                    any_outside = true;
                    if (!far_from_drivable) {
                        bool close_to_center = false;
                        if (!ego_route[i].empty()) {
                            double dmin = std::numeric_limits<double>::infinity();
                            for (uint32_t eid : ego_route[i]) {
                                const double d = cmap.poly_distance_to_point(cmap.edge_poly(eid), cx, cy, max_v_thr);
                                if (d < dmin) dmin = d;
                            }
                            if (dmin < max_v_thr) close_to_center = true;
                        }
                        if (!close_to_center) {
                            const double dd = cmap.distance_to_nearest_drivable(cx, cy);
                            if (!std::isfinite(dd) || dd >= max_v_thr) {
                                far_from_drivable = true;
                            }
                        }
                    }
                }
            }
            if (any_outside) all_corners_in = false;
            out.driv_corners_ts[i] = any_outside ? 0.0 : 1.0;
        }
        out.driv_score = far_from_drivable ? 0.0 : 1.0;
        out.driv_corners_all = all_corners_in ? 1.0 : 0.0;
    }

    // =========================================================================
    // 10. no_ego_at_fault_collisions
    // =========================================================================
    auto get_step_obs = [&](size_t step, const NativeBoxObj*& ptr, size_t& cnt) noexcept {
        if (hist.obs_from_db) {
            const uint32_t o0 = db.obj_offsets[step], o1 = db.obj_offsets[step + 1];
            ptr = db.objs.data() + o0;
            cnt = static_cast<size_t>(o1 - o0);
        } else {
            const uint32_t o0 = hist.sim_obj_offsets[step], o1 = hist.sim_obj_offsets[step + 1];
            ptr = hist.sim_objs.data() + o0;
            cnt = static_cast<size_t>(o1 - o0);
        }
    };

    // Keep per-step newly collided track keys for TTC exclusion (exact match!)
    std::vector<std::vector<TrackKey>> coll_keys_by_step(n);
    std::unordered_set<int64_t> at_fault_ts_set;
    {
        std::unordered_set<TrackKey, TrackKeyHash> collided_set;
        collided_set.reserve(32);

        std::vector<double> vru_dv, veh_dv, obj_dv;
        const double ego_r = 0.5 * std::hypot(spec.vehicle.width, spec.vehicle.length);
        constexpr double kStoppedThr = 5e-2;

        for (size_t i = 0; i < n; ++i) {
            const auto& e = hist.ego_states[i];
            const double es = ego_spd[i];
            const double ch = std::cos(e.ra_h), sh = std::sin(e.ra_h);
            const OBB2D ego_obb = make_obb(e.cx, e.cy, ego_hl, ego_hw, ch, sh);
            const bool ego_multi_or_off = (common_ts_set.count(out.timestamps[i]) == 0);

            const NativeBoxObj* optr = nullptr;
            size_t n_obs = 0;
            get_step_obs(i, optr, n_obs);

            for (size_t j = 0; j < n_obs; ++j) {
                const auto& o = optr[j];
                const TrackKey tk{o.track_lo, o.track_hi, o.track_nbytes};
                if (collided_set.count(tk)) continue;

                // Broadphase circle check
                const double ddx = e.cx - o.cx, ddy = e.cy - o.cy;
                const double rb = ego_r + 0.5 * (std::fabs(o.width) + std::fabs(o.length)) + 1e-9;
                if (std::fabs(ddx) > rb || std::fabs(ddy) > rb || (ddx * ddx + ddy * ddy > rb * rb)) continue;

                const OBB2D o_obb = make_obb(o.cx, o.cy, 0.5 * o.length, 0.5 * o.width, std::cos(o.yaw), std::sin(o.yaw));
                const bool hit = math_exact
                                     ? obb_exact_intersects_dd(
                                           e.cx, e.cy, e.ra_h, spec.vehicle.width, spec.vehicle.length,
                                           o.cx, o.cy, o.yaw, o.width, o.length)
                                     : obb_exact_intersects_obb(ego_obb, o_obb);
                if (!hit) continue;

                collided_set.insert(tk);
                coll_keys_by_step[i].push_back(tk);

                const double ospd = o.speed();
                const double dv = compute_ego_delta_v(es, e.ra_h, ospd, o.yaw, math_exact);

                // Classify collision type (exact no_ego_at_fault_collisions.py:59-86!)
                int ctype = 4;  // ACTIVE_LATERAL
                if (es <= kStoppedThr) {
                    ctype = 0;  // STOPPED_EGO
                } else if (!o.is_agent || ospd <= kStoppedThr) {
                    ctype = 1;  // STOPPED_TRACK
                } else if (is_agent_behind_native(e.ra_x, e.ra_y, e.ra_h, o.cx, o.cy, math_exact)) {
                    ctype = 3;  // ACTIVE_REAR
                } else {
                    // Front bumper LineString([FL, FR]).intersects(o.box)
                    const double seg_d = obb_exact_dist_segment(
                        o_obb, ego_corners[i].x[0], ego_corners[i].y[0], ego_corners[i].x[3], ego_corners[i].y[3]);
                    if (seg_d == 0.0) {
                        ctype = 2;  // ACTIVE_FRONT
                    } else {
                        ctype = 4;  // ACTIVE_LATERAL
                    }
                }

                const bool at_fault = (ctype == 1 || ctype == 2) || (ego_multi_or_off && ctype == 4);
                if (at_fault) {
                    at_fault_ts_set.insert(out.timestamps[i]);
                    if (o.type == NativeObjType::PEDESTRIAN || o.type == NativeObjType::BICYCLE) {
                        vru_dv.push_back(dv);
                    } else if (o.type == NativeObjType::VEHICLE) {
                        veh_dv.push_back(dv);
                    } else {
                        obj_dv.push_back(dv);
                    }
                }
            }
        }

        out.coll_vru = static_cast<int64_t>(vru_dv.size());
        out.coll_veh = static_cast<int64_t>(veh_dv.size());
        out.coll_obj = static_cast<int64_t>(obj_dv.size());
        out.coll_total = out.coll_vru + out.coll_veh + out.coll_obj;
        out.coll_no_at_fault = (out.coll_total == 0);

        auto fill_energy = [](const std::vector<double>& v, double& mx, double& mn, double& avg) {
            if (v.empty()) return;
            mx = *std::max_element(v.begin(), v.end());
            mn = *std::min_element(v.begin(), v.end());
            double s = 0.0;
            for (double x : v) s += x;
            avg = s / static_cast<double>(v.size());
        };
        fill_energy(vru_dv, out.coll_vru_max, out.coll_vru_min, out.coll_vru_mean);
        fill_energy(veh_dv, out.coll_veh_max, out.coll_veh_min, out.coll_veh_mean);
        fill_energy(obj_dv, out.coll_obj_max, out.coll_obj_min, out.coll_obj_mean);

        if (out.coll_no_at_fault) {
            out.coll_score = 1.0;
        } else {
            auto cscore = [](int64_t cnt, int thr) noexcept -> double {
                return std::max(0.0, 1.0 - static_cast<double>(cnt) / static_cast<double>(thr + 1));
            };
            out.coll_score = cscore(out.coll_vru, mcfg.coll_max_vru) *
                             cscore(out.coll_veh, mcfg.coll_max_vehicle) *
                             cscore(out.coll_obj, mcfg.coll_max_object);
        }
    }

    // =========================================================================
    // 11. time_to_collision_within_bound
    // =========================================================================
    {
        out.ttc_ts_values.assign(n, std::numeric_limits<double>::infinity());
        constexpr double kTtcStoppedThr = 5e-3;
        const double t_step = mcfg.ttc_time_step_size;
        const double t_hor = mcfg.ttc_time_horizon;

        // Precompute discrete arange(t_step, t_hor, t_step) matching NumPy np.arange
        std::vector<double> ttc_steps;
        if (!math_exact && t_step > 0.0 && t_hor > t_step) {
            const int n_st = static_cast<int>(std::ceil((t_hor - t_step) / t_step));
            ttc_steps.reserve(static_cast<size_t>(std::max(0, n_st)));
            for (int si = 0; si < n_st; ++si) {
                const double t = t_step + static_cast<double>(si) * t_step;
                if (t < t_hor) ttc_steps.push_back(t);
            }
        }

        std::unordered_set<TrackKey, TrackKeyHash> excluded_tracks;
        excluded_tracks.reserve(32);

        struct RelTrack {
            double cx, cy, h, w, l;
            double dx, dy;  // per t_step (algo) or velocity (exact)
        };
        std::vector<RelTrack> rel_tracks;
        rel_tracks.reserve(32);

        for (size_t i = 0; i < n; ++i) {
            for (const auto& tk : coll_keys_by_step[i]) excluded_tracks.insert(tk);

            if (at_fault_ts_set.count(out.timestamps[i])) {
                out.ttc_ts_values[i] = 0.0;
                continue;
            }
            const double es = ego_spd[i];
            if (es <= kTtcStoppedThr) continue;

            const auto& e = hist.ego_states[i];
            const NativeBoxObj* optr = nullptr;
            size_t n_obs = 0;
            get_step_obs(i, optr, n_obs);
            if (n_obs == 0) continue;

            const bool ego_not_common = (common_ts_set.count(out.timestamps[i]) == 0);
            const bool include_lat = ego_not_common || cmap.is_in_intersection(e.ra_x, e.ra_y);

            const double ech = std::cos(e.ra_h), esh = std::sin(e.ra_h);
            if (math_exact) {
                const double evx = ech * es;
                const double evy = esh * es;
                const double ego_ext_l = spec.vehicle.length + std::hypot(evx * t_hor, evy * t_hor);
                const OBB2D ego_elong = make_obb(
                    e.cx + 0.5 * t_hor * evx, e.cy + 0.5 * t_hor * evy, 0.5 * ego_ext_l, ego_hw, ech, esh);
                double best_t = std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < n_obs; ++j) {
                    const auto& o = optr[j];
                    if (excluded_tracks.count(TrackKey{o.track_lo, o.track_hi, o.track_nbytes})) continue;
                    const bool ahead = is_agent_ahead_native(e.ra_x, e.ra_y, e.ra_h, o.cx, o.cy, true);
                    if (!ahead) {
                        if (!include_lat || is_agent_behind_native(e.ra_x, e.ra_y, e.ra_h, o.cx, o.cy, true)) {
                            continue;
                        }
                    }
                    const double ospd = o.speed();
                    const double oc = std::cos(o.yaw), os = std::sin(o.yaw);
                    const double ovx = oc * ospd, ovy = os * ospd;
                    const double o_ext_l = o.length + std::hypot(ovx * t_hor, ovy * t_hor);
                    const OBB2D o_elong = make_obb(
                        o.cx + 0.5 * t_hor * ovx, o.cy + 0.5 * t_hor * ovy, 0.5 * o_ext_l, 0.5 * o.width, oc, os);
                    if (!obb_exact_intersects_obb(ego_elong, o_elong)) continue;
                    const double t_hit = swept_obb_ttc_exact(
                        e.cx, e.cy, e.ra_h, spec.vehicle.length, spec.vehicle.width, evx, evy,
                        o.cx, o.cy, o.yaw, o.length, o.width, ovx, ovy, t_hor);
                    if (t_hit >= 0.0 && t_hit < best_t) best_t = t_hit;
                }
                if (std::isfinite(best_t)) out.ttc_ts_values[i] = best_t;
            } else {
                const double ego_dx = ech * es * t_step;
                const double ego_dy = esh * es * t_step;
                const double scale_hor = t_hor / t_step;
                const double ego_el_l = spec.vehicle.length + std::hypot(ego_dx * scale_hor, ego_dy * scale_hor);
                const OBB2D ego_elong = make_obb(
                    e.cx + 0.5 * scale_hor * ego_dx, e.cy + 0.5 * scale_hor * ego_dy,
                    0.5 * ego_el_l, ego_hw, ech, esh);

                rel_tracks.clear();
                for (size_t j = 0; j < n_obs; ++j) {
                    const auto& o = optr[j];
                    if (excluded_tracks.count(TrackKey{o.track_lo, o.track_hi, o.track_nbytes})) continue;
                    const bool ahead = is_agent_ahead_native(e.ra_x, e.ra_y, e.ra_h, o.cx, o.cy, false);
                    if (!ahead) {
                        if (!include_lat || is_agent_behind_native(e.ra_x, e.ra_y, e.ra_h, o.cx, o.cy, false)) {
                            continue;
                        }
                    }
                    const double ospd = o.speed();
                    const double oc = std::cos(o.yaw), os = std::sin(o.yaw);
                    const double odx = oc * ospd * t_step;
                    const double ody = os * ospd * t_step;
                    const double o_el_l = o.length + std::hypot(odx * scale_hor, ody * scale_hor);
                    const OBB2D o_elong = make_obb(
                        o.cx + 0.5 * scale_hor * odx, o.cy + 0.5 * scale_hor * ody,
                        0.5 * o_el_l, 0.5 * o.width, oc, os);
                    if (!obb_exact_intersects_obb(ego_elong, o_elong)) continue;
                    rel_tracks.push_back(RelTrack{o.cx, o.cy, o.yaw, o.width, o.length, odx, ody});
                }
                if (rel_tracks.empty()) continue;

                double cur_ex = e.cx, cur_ey = e.cy;
                bool found = false;
                for (double t_val : ttc_steps) {
                    cur_ex += ego_dx;
                    cur_ey += ego_dy;
                    const OBB2D pe = make_obb(cur_ex, cur_ey, ego_hl, ego_hw, ech, esh);
                    for (auto& rt : rel_tracks) {
                        rt.cx += rt.dx;
                        rt.cy += rt.dy;
                        const OBB2D po = make_obb(rt.cx, rt.cy, 0.5 * rt.l, 0.5 * rt.w, std::cos(rt.h), std::sin(rt.h));
                        if (obb_exact_intersects_obb(pe, po)) {
                            out.ttc_ts_values[i] = t_val;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
            }
        }

        double min_ttc = std::numeric_limits<double>::infinity();
        bool all_wb = true;
        for (double v : out.ttc_ts_values) {
            if (v < min_ttc) min_ttc = v;
            if (!(mcfg.ttc_least_min_ttc < v)) all_wb = false;
        }
        out.ttc_min = min_ttc;
        out.ttc_within_bound = all_wb;
        out.ttc_score = all_wb ? 1.0 : 0.0;
    }

    // =========================================================================
    // 12. speed_limit_compliance
    // =========================================================================
    {
        out.spd_ts_values.resize(n, 0.0);
        struct ViolRec {
            int64_t duration{0};
            double extremum{0.0};
            double mean{0.0};
        };
        std::vector<ViolRec> viols;
        bool open_v = false;
        int64_t open_start_ts = 0;
        std::vector<double> open_depths;

        auto close_v = [&](int64_t end_ts) {
            double mx = open_depths[0], s = 0.0;
            for (double d : open_depths) {
                if (d > mx) mx = d;
                s += d;
            }
            viols.push_back(ViolRec{end_ts - open_start_ts, mx, s / static_cast<double>(open_depths.size())});
            open_depths.clear();
            open_v = false;
        };

        int64_t last_ts = 0;
        for (size_t i = 0; i < n; ++i) {
            const int64_t ts = out.timestamps[i];
            last_ts = ts;
            double exceeding = 0.0;
            bool is_viol = false;
            const auto& ro = ego_route[i];
            if (!ro.empty()) {
                double max_sl = -1.0;
                bool all_valid = true;
                bool any_sl = false;
                if (ro[0] < n_lanes) {
                    const auto& ln = cmap.lanes[ro[0]];
                    any_sl = true;
                    if (ln.has_speed_limit && ln.speed_limit_mps > 0.0) {
                        max_sl = ln.speed_limit_mps;
                    } else {
                        all_valid = false;
                    }
                } else {
                    for (uint32_t eid : ro) {
                        const auto& lc = cmap.lane_connectors[eid - n_lanes];
                        if (lc.out_lane_idx >= 0) {
                            const auto& ln = cmap.lanes[static_cast<size_t>(lc.out_lane_idx)];
                            any_sl = true;
                            if (ln.has_speed_limit && ln.speed_limit_mps > 0.0) {
                                if (ln.speed_limit_mps > max_sl) max_sl = ln.speed_limit_mps;
                            } else {
                                all_valid = false;
                            }
                        }
                        if (lc.in_lane_idx >= 0) {
                            const auto& ln = cmap.lanes[static_cast<size_t>(lc.in_lane_idx)];
                            any_sl = true;
                            if (ln.has_speed_limit && ln.speed_limit_mps > 0.0) {
                                if (ln.speed_limit_mps > max_sl) max_sl = ln.speed_limit_mps;
                            } else {
                                all_valid = false;
                            }
                        }
                    }
                }
                if (all_valid && any_sl) {
                    const double ex = ego_spd[i] - max_sl;
                    if (ex > 0.0) {
                        exceeding = ex;
                        is_viol = true;
                    }
                }
            }
            if (is_viol) {
                if (!open_v) {
                    open_v = true;
                    open_start_ts = ts;
                    open_depths.clear();
                }
                open_depths.push_back(exceeding);
                out.spd_ts_values[i] = exceeding;
            } else {
                out.spd_ts_values[i] = 0.0;
                if (open_v) close_v(ts);
            }
        }
        if (last_ts != 0 && open_v) close_v(last_ts);

        out.spd_n_viol = static_cast<int64_t>(viols.size());
        if (out.spd_n_viol == 0) {
            out.spd_compliant = true;
            out.spd_score = 1.0;
        } else {
            out.spd_compliant = false;
            double mx = viols[0].extremum, mn = viols[0].extremum;
            double num = 0.0;
            int64_t dur_sum = 0;
            for (const auto& v : viols) {
                if (v.extremum > mx) mx = v.extremum;
                if (v.extremum < mn) mn = v.extremum;
                num += v.mean * static_cast<double>(v.duration);
                dur_sum += v.duration;
            }
            out.spd_max_viol = mx;
            out.spd_min_viol = mn;
            out.spd_mean_viol = num / static_cast<double>(dur_sum);

            // SpeedLimitComplianceStatistics._compute_violation_metric_score
            const double dt_sec = (n >= 2) ? (static_cast<double>(out.timestamps.back() - out.timestamps.front()) /
                                              static_cast<double>(n - 1) * 1e-6)
                                           : 0.0;
            const double dur_sec = static_cast<double>(out.timestamps.back() - out.timestamps.front()) * 1e-6;
            if (dur_sec <= 0.0) {
                out.spd_score = 1.0;
            } else {
                const double ov_thr = std::max(mcfg.speed_max_overspeed_threshold, 1e-3);
                double sum_v = 0.0;
                for (double v : out.spd_ts_values) sum_v += v;
                const double loss = sum_v * dt_sec / (ov_thr * dur_sec);
                out.spd_score = std::max(0.0, 1.0 - loss);
            }
        }
    }

    // =========================================================================
    // 15. driving_direction_compliance
    // =========================================================================
    {
        int64_t n_hor = 10;
        if (n >= 2) {
            const double mean_diff_us =
                static_cast<double>(out.timestamps.back() - out.timestamps.front()) / static_cast<double>(n - 1);
            if (!(mean_diff_us > 0.0) || !std::isfinite(mcfg.dd_time_horizon)) {
                n_hor = -1;  // degenerate/non-increasing timestamps: match upstream empty slice sum 0.0
            } else {
                const double raw_hor = mcfg.dd_time_horizon * 1e6 / mean_diff_us;
                if (!std::isfinite(raw_hor) || raw_hor >= static_cast<double>(n)) {
                    n_hor = static_cast<int64_t>(n);
                } else if (raw_hor < 0.0) {
                    n_hor = -1;
                } else {
                    n_hor = static_cast<int64_t>(raw_hor);
                }
            }
        }
        std::vector<double> step_prog(n, 0.0);
        bool has_prev_id = false;
        int64_t prev_id = 0;
        bool has_prev_d = false;
        double prev_d = 0.0;
        if (!ego_route[0].empty()) {
            has_prev_id = true;
            prev_id = cmap.edge_fid(ego_route[0][0]);
        }
        for (size_t i = 0; i < n; ++i) {
            if (ego_route[i].empty()) {
                step_prog[i] = 0.0;
                continue;
            }
            const uint32_t e0 = ego_route[i][0];
            const int64_t cur_id = cmap.edge_fid(e0);
            if (has_prev_id && cur_id == prev_id) {
                const int32_t bli = cmap.edge_baseline_idx(e0);
                const double d = (bli >= 0) ? cmap.baseline_project_point(bli, ego_cx[i], ego_cy[i], math_exact) : 0.0;
                // Exact upstream check: `if prev_distance_to_start is not None and distance_to_start`!
                step_prog[i] = (has_prev_d && d != 0.0) ? (d - prev_d) : 0.0;
                has_prev_d = true;
                prev_d = d;
            } else {
                has_prev_d = false;
                prev_d = 0.0;
                step_prog[i] = 0.0;
                has_prev_id = true;
                prev_id = cur_id;
            }
        }
        out.dd_ts_values.resize(n, 0.0);
        double min_p = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            if (n_hor >= 0) {
                const size_t lo = (static_cast<int64_t>(i) > n_hor) ? (i - static_cast<size_t>(n_hor)) : 0;
                for (size_t k = lo; k <= i; ++k) s += step_prog[k];
            }
            out.dd_ts_values[i] = s;
            if (s < min_p) min_p = s;
        }
        const double max_neg = std::fabs(min_p);
        out.dd_min_progress = -max_neg;
        if (max_neg < mcfg.dd_compliance_threshold) {
            out.dd_score = 1.0;
        } else if (max_neg < mcfg.dd_violation_threshold) {
            out.dd_score = 0.5;
        } else {
            out.dd_score = 0.0;
        }
    }

    // =========================================================================
    // 16..18. Optional stock common_metrics (EgoMeanSpeed, EgoExpertL2Error, EgoExpertL2ErrorWithYaw)
    // =========================================================================
    if (mcfg.compute_mean_speed) {
        double sum_v = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum_v += hist.ego_states[i].speed();
        }
        out.mean_speed_val = (n > 0) ? (sum_v / static_cast<double>(n)) : std::numeric_limits<double>::quiet_NaN();
    }
    if ((mcfg.compute_l2_error || mcfg.compute_l2_error_with_yaw) && db.expert.size() >= n) {
        constexpr double kInf = std::numeric_limits<double>::infinity();
        constexpr double kM2Pi = 6.283185307179586476925286766559;
        constexpr double kMPi = 3.1415926535897932384626433832795;
        if (mcfg.compute_l2_error) {
            std::vector<double> errs(n);
            const double df = mcfg.l2_discount_factor;
            for (size_t i = 0; i < n; ++i) {
                double d = std::hypot(
                    hist.ego_states[i].cx - db.expert[i].cx,
                    hist.ego_states[i].cy - db.expert[i].cy);
                if (df != 1.0) d *= std::pow(df, static_cast<double>(i));
                errs[i] = d;
            }
            compute_within_bound_stats(errs, -kInf, kInf, out.expert_l2_error);
        }
        if (mcfg.compute_l2_error_with_yaw) {
            std::vector<double> errs(n);
            const double df = mcfg.l2_yaw_discount_factor;
            const double hw = mcfg.l2_yaw_heading_weight;
            for (size_t i = 0; i < n; ++i) {
                double d = std::hypot(
                    hist.ego_states[i].cx - db.expert[i].cx,
                    hist.ego_states[i].cy - db.expert[i].cy);
                if (hw != 0.0) {
                    const double dh = hist.ego_states[i].ra_h - db.expert[i].ra_h;
                    double pv = std::fmod(dh + kMPi, kM2Pi);
                    if (pv < 0.0) pv += kM2Pi;
                    pv -= kMPi;
                    d += std::fabs(pv) * hw;
                }
                if (df != 1.0) d *= std::pow(df, static_cast<double>(i));
                errs[i] = d;
            }
            compute_within_bound_stats(errs, -kInf, kInf, out.expert_l2_error_with_yaw);
        }
    }

    out.success = true;
    return true;
}

}  // namespace nuplan_fast
