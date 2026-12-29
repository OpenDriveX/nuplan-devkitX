// C++20 2D Euclidean OBB primitives, continuous & discrete TTC, batch collisions, and polyline projection.
#include <atomic>
#include "exact_geom.hpp"
#include "geos_bridge.hpp"

namespace nuplan_fast {

// ---------------------------------------------------------------------------
// Exported exact 2D Euclidean primitives
// ---------------------------------------------------------------------------

namespace {

inline double safe_mul_nonneg(double a, double b) noexcept {
    return (a == 0.0 || b == 0.0) ? 0.0 : (a * b);
}

inline bool obb_sat_intersects_dd_core(
    const DD& tx, const DD& ty,
    const DD& u1x, const DD& u1y, const DD& hx1, const DD& hy1,
    const DD& u2x, const DD& u2y, const DD& hx2, const DD& hy2) noexcept {
    const DD r00 = dd_abs(u1x * u2x + u1y * u2y);
    const DD r01 = dd_abs(u1y * u2x - u1x * u2y);
    if (!dd_le(dd_abs(tx * u1x + ty * u1y), hx1 + hx2 * r00 + hy2 * r01)) return false;
    if (!dd_le(dd_abs(ty * u1x - tx * u1y), hy1 + hx2 * r01 + hy2 * r00)) return false;
    if (!dd_le(dd_abs(tx * u2x + ty * u2y), hx2 + hx1 * r00 + hy1 * r01)) return false;
    if (!dd_le(dd_abs(ty * u2x - tx * u2y), hy2 + hx1 * r01 + hy1 * r00)) return false;
    return true;
}

inline DD obb_dist_rel_point_dd(
    const DD& dx, const DD& dy, const DD& ux, const DD& uy, const DD& hx, const DD& hy) noexcept {
    const DD lx = dx * ux + dy * uy;
    const DD ly = dy * ux - dx * uy;
    DD rx = dd_abs(lx) - hx;
    if (rx.hi < 0.0 || (rx.hi == 0.0 && rx.lo < 0.0)) rx = DD(0.0);
    DD ry = dd_abs(ly) - hy;
    if (ry.hi < 0.0 || (ry.hi == 0.0 && ry.lo < 0.0)) ry = DD(0.0);
    return dd_hypot(rx, ry);
}

}  // namespace

bool obb_exact_intersects_obb(const OBB2D& a, const OBB2D& b) noexcept {
    // Evaluate 4-axis SAT directly on exact local relative offset (tx, ty) without global UTM AABB pre-cull
    const double tx = b.cx - a.cx;
    const double ty = b.cy - a.cy;

    // 4 SAT axes: a.u, a.v, b.u, b.v.
    // Use safe_mul_nonneg for 0*inf = 0 on infinite-extent boxes, and negated `<=` so NaN returns false.
    const double ax = a.ux, ay = a.uy;
    const double bx = b.ux, by = b.uy;
    const double r00 = std::fabs(ax * bx + ay * by);
    const double r01 = std::fabs(ax * (-by) + ay * bx);

    const double lhs0 = std::fabs((tx == 0.0 || ax == 0.0 ? 0.0 : tx * ax) + (ty == 0.0 || ay == 0.0 ? 0.0 : ty * ay));
    const double rhs0 = a.hx + safe_mul_nonneg(b.hx, r00) + safe_mul_nonneg(b.hy, r01);
    const double lhs1 = std::fabs((tx == 0.0 || ay == 0.0 ? 0.0 : tx * (-ay)) + (ty == 0.0 || ax == 0.0 ? 0.0 : ty * ax));
    const double rhs1 = a.hy + safe_mul_nonneg(b.hx, r01) + safe_mul_nonneg(b.hy, r00);
    const double lhs2 = std::fabs((tx == 0.0 || bx == 0.0 ? 0.0 : tx * bx) + (ty == 0.0 || by == 0.0 ? 0.0 : ty * by));
    const double rhs2 = b.hx + safe_mul_nonneg(a.hx, r00) + safe_mul_nonneg(a.hy, r01);
    const double lhs3 = std::fabs((tx == 0.0 || by == 0.0 ? 0.0 : tx * (-by)) + (ty == 0.0 || bx == 0.0 ? 0.0 : ty * bx));
    const double rhs3 = b.hy + safe_mul_nonneg(a.hx, r01) + safe_mul_nonneg(a.hy, r00);

    const bool all_fin = std::isfinite(tx) && std::isfinite(ty) &&
                         std::isfinite(a.hx) && std::isfinite(a.hy) &&
                         std::isfinite(b.hx) && std::isfinite(b.hy) &&
                         std::isfinite(ax) && std::isfinite(ay) &&
                         std::isfinite(bx) && std::isfinite(by);
    const double tol = all_fin ? (1e-9 * std::max({1.0, std::fabs(tx), std::fabs(ty), a.hx, a.hy, b.hx, b.hy})) : 0.0;

    if (!(lhs0 <= rhs0 + tol) || !(lhs1 <= rhs1 + tol) || !(lhs2 <= rhs2 + tol) || !(lhs3 <= rhs3 + tol)) {
        return false;
    }
    if (all_fin && (lhs0 >= rhs0 - tol || lhs1 >= rhs1 - tol || lhs2 >= rhs2 - tol || lhs3 >= rhs3 - tol)) [[unlikely]] {
        return obb_sat_intersects_dd_core(
            dd_two_sum(b.cx, -a.cx), dd_two_sum(b.cy, -a.cy),
            DD(ax), DD(ay), DD(a.hx), DD(a.hy),
            DD(bx), DD(by), DD(b.hx), DD(b.hy));
    }
    return (lhs0 <= rhs0) && (lhs1 <= rhs1) && (lhs2 <= rhs2) && (lhs3 <= rhs3);
}

bool obb_exact_intersects_dd(
    double x1, double y1, double h1, double w1, double l1,
    double x2, double y2, double h2, double w2, double l2) noexcept {
    if (std::isnan(x1 + y1 + h1 + w1 + l1 + x2 + y2 + h2 + w2 + l2) ||
        !std::isfinite(h1) || !std::isfinite(h2)) [[unlikely]] {
        return false;
    }
    if (std::isfinite(x1) && std::isfinite(y1) && std::isfinite(w1) && std::isfinite(l1) &&
        std::isfinite(x2) && std::isfinite(y2) && std::isfinite(w2) && std::isfinite(l2)) [[likely]] {
        const double max_mag = std::max({
            std::fabs(x1), std::fabs(y1), std::fabs(w1), std::fabs(l1),
            std::fabs(x2), std::fabs(y2), std::fabs(w2), std::fabs(l2)});
        if (max_mag >= 1e300) [[unlikely]] {
            // Exact power-of-2 downscale prevents float64/DD projection overflow (0 rounding error).
            const double sc = std::ldexp(1.0, -32);
            x1 *= sc; y1 *= sc; w1 *= sc; l1 *= sc;
            x2 *= sc; y2 *= sc; w2 *= sc; l2 *= sc;
        }
    }
    const double tx = x2 - x1;
    const double ty = y2 - y1;
    if (std::isfinite(tx) && std::isfinite(ty) &&
        std::isfinite(w1) && std::isfinite(l1) && std::isfinite(w2) && std::isfinite(l2) &&
        std::fabs(h1) < 1e4 && std::fabs(h2) < 1e4) [[likely]] {
        const double ax = std::cos(h1), ay = std::sin(h1);
        const double bx = std::cos(h2), by = std::sin(h2);
        const double hx1 = 0.5 * l1, hy1 = 0.5 * w1;
        const double hx2 = 0.5 * l2, hy2 = 0.5 * w2;
        const double r00 = std::fabs(ax * bx + ay * by);
        const double r01 = std::fabs(ay * bx - ax * by);
        const double lhs0 = std::fabs(tx * ax + ty * ay);
        const double rhs0 = hx1 + hx2 * r00 + hy2 * r01;
        const double lhs1 = std::fabs(-tx * ay + ty * ax);
        const double rhs1 = hy1 + hx2 * r01 + hy2 * r00;
        const double lhs2 = std::fabs(tx * bx + ty * by);
        const double rhs2 = hx2 + hx1 * r00 + hy1 * r01;
        const double lhs3 = std::fabs(-tx * by + ty * bx);
        const double rhs3 = hy2 + hx1 * r01 + hy1 * r00;
        const double tol = 1e-9 * std::max({1.0, std::fabs(tx), std::fabs(ty), hx1, hy1, hx2, hy2});
        if (lhs0 > rhs0 + tol || lhs1 > rhs1 + tol || lhs2 > rhs2 + tol || lhs3 > rhs3 + tol) {
            return false;
        }
        if (lhs0 < rhs0 - tol && lhs1 < rhs1 - tol && lhs2 < rhs2 - tol && lhs3 < rhs3 - tol) {
            return true;
        }
    }
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(w1) || !std::isfinite(l1) ||
        !std::isfinite(x2) || !std::isfinite(y2) || !std::isfinite(w2) || !std::isfinite(l2) ||
        !std::isfinite(tx) || !std::isfinite(ty)) [[unlikely]] {
        const OBB2D a = make_obb(x1, y1, 0.5 * l1, 0.5 * w1, std::cos(h1), std::sin(h1));
        const OBB2D b = make_obb(x2, y2, 0.5 * l2, 0.5 * w2, std::cos(h2), std::sin(h2));
        return obb_exact_intersects_obb(a, b);
    }
    DD u1y{}, u1x{}, u2y{}, u2x{};
    dd_sincos(h1, u1y, u1x);
    dd_sincos(h2, u2y, u2x);
    const DD txd = dd_two_sum(x2, -x1);
    const DD tyd = dd_two_sum(y2, -y1);
    const DD hx1 = DD(0.5) * DD(l1);
    const DD hy1 = DD(0.5) * DD(w1);
    const DD hx2 = DD(0.5) * DD(l2);
    const DD hy2 = DD(0.5) * DD(w2);
    return obb_sat_intersects_dd_core(txd, tyd, u1x, u1y, hx1, hy1, u2x, u2y, hx2, hy2);
}

double obb_exact_dist_dd(
    double x1, double y1, double h1, double w1, double l1,
    double x2, double y2, double h2, double w2, double l2) noexcept {
    if (std::isnan(x1 + y1 + h1 + w1 + l1 + x2 + y2 + h2 + w2 + l2) ||
        std::isnan(x1 - x2) || std::isnan(y1 - y2) ||
        !std::isfinite(h1) || !std::isfinite(h2)) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double dab_x = x1 - x2;
    const double dab_y = y1 - y2;
    if (std::isfinite(dab_x) && std::isfinite(dab_y) &&
        std::isfinite(w1) && std::isfinite(l1) && std::isfinite(w2) && std::isfinite(l2) &&
        std::fabs(h1) < 1e4 && std::fabs(h2) < 1e4) [[likely]] {
        const double hx1 = 0.5 * l1, hy1 = 0.5 * w1;
        const double hx2 = 0.5 * l2, hy2 = 0.5 * w2;
        const double max_sc = std::max({std::fabs(dab_x), std::fabs(dab_y), hx1, hy1, hx2, hy2});
        if (max_sc <= 50.0) [[likely]] {
            const double u1x = std::cos(h1), u1y = std::sin(h1);
            const double u2x = std::cos(h2), u2y = std::sin(h2);
            const double r00 = std::fabs(u1x * u2x + u1y * u2y);
            const double r01 = std::fabs(u1y * u2x - u1x * u2y);
            const double lhs0 = std::fabs((-dab_x) * u1x + (-dab_y) * u1y);
            const double rhs0 = hx1 + hx2 * r00 + hy2 * r01;
            const double lhs1 = std::fabs(dab_x * u1y + (-dab_y) * u1x);
            const double rhs1 = hy1 + hx2 * r01 + hy2 * r00;
            const double lhs2 = std::fabs((-dab_x) * u2x + (-dab_y) * u2y);
            const double rhs2 = hx2 + hx1 * r00 + hy1 * r01;
            const double lhs3 = std::fabs(dab_x * u2y + (-dab_y) * u2x);
            const double rhs3 = hy2 + hx1 * r01 + hy1 * r00;
            const double tol = 1e-9 * std::max(1.0, max_sc);
            if (lhs0 < rhs0 - tol && lhs1 < rhs1 - tol && lhs2 < rhs2 - tol && lhs3 < rhs3 - tol) {
                return 0.0;
            }
            if (lhs0 > rhs0 + tol || lhs1 > rhs1 + tol || lhs2 > rhs2 + tol || lhs3 > rhs3 + tol) {
                const double lxa = hx1 * u1x, lya = hx1 * u1y;
                const double wxa = -hy1 * u1y, wya = hy1 * u1x;
                const double lxb = hx2 * u2x, lyb = hx2 * u2y;
                const double wxb = -hy2 * u2y, wyb = hy2 * u2x;
                const double off_a[8] = {lxa+wxa, lya+wya, -lxa+wxa, -lya+wya, -lxa-wxa, -lya-wya, lxa-wxa, lya-wya};
                const double off_b[8] = {lxb+wxb, lyb+wyb, -lxb+wxb, -lyb+wyb, -lxb-wxb, -lyb-wyb, lxb-wxb, lyb-wyb};
                auto rel_pt = [](double dx, double dy, double ux, double uy, double hx, double hy) noexcept -> double {
                    const double lx = dx * ux + dy * uy;
                    const double ly = -dx * uy + dy * ux;
                    const double cx = std::max(0.0, std::fabs(lx) - hx);
                    const double cy = std::max(0.0, std::fabs(ly) - hy);
                    return std::hypot(cx, cy);
                };
                double best = std::numeric_limits<double>::infinity();
                for (int i = 0; i < 4; ++i) {
                    const double d1 = rel_pt(dab_x + off_a[2 * i], dab_y + off_a[2 * i + 1], u2x, u2y, hx2, hy2);
                    if (d1 < best) best = d1;
                    const double d2 = rel_pt(-dab_x + off_b[2 * i], -dab_y + off_b[2 * i + 1], u1x, u1y, hx1, hy1);
                    if (d2 < best) best = d2;
                }
                return best;
            }
        }
    }
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(w1) || !std::isfinite(l1) ||
        !std::isfinite(x2) || !std::isfinite(y2) || !std::isfinite(w2) || !std::isfinite(l2) ||
        !std::isfinite(dab_x) || !std::isfinite(dab_y)) [[unlikely]] {
        const OBB2D a = make_obb(x1, y1, 0.5 * l1, 0.5 * w1, std::cos(h1), std::sin(h1));
        const OBB2D b = make_obb(x2, y2, 0.5 * l2, 0.5 * w2, std::cos(h2), std::sin(h2));
        return obb_exact_dist_obb(a, b);
    }
    DD u1y{}, u1x{}, u2y{}, u2x{};
    dd_sincos(h1, u1y, u1x);
    dd_sincos(h2, u2y, u2x);
    const DD dab_xd = dd_two_sum(x1, -x2);
    const DD dab_yd = dd_two_sum(y1, -y2);
    const DD hx1 = DD(0.5) * DD(l1);
    const DD hy1 = DD(0.5) * DD(w1);
    const DD hx2 = DD(0.5) * DD(l2);
    const DD hy2 = DD(0.5) * DD(w2);
    if (obb_sat_intersects_dd_core(-dab_xd, -dab_yd, u1x, u1y, hx1, hy1, u2x, u2y, hx2, hy2)) {
        return 0.0;
    }
    const DD lxa = hx1 * u1x, lya = hx1 * u1y;
    const DD wxa = -hy1 * u1y, wya = hy1 * u1x;
    const DD lxb = hx2 * u2x, lyb = hx2 * u2y;
    const DD wxb = -hy2 * u2y, wyb = hy2 * u2x;

    const DD off_ax[4] = {lxa + wxa, -lxa + wxa, -lxa - wxa, lxa - wxa};
    const DD off_ay[4] = {lya + wya, -lya + wya, -lya - wya, lya - wya};
    const DD off_bx[4] = {lxb + wxb, -lxb + wxb, -lxb - wxb, lxb - wxb};
    const DD off_by[4] = {lyb + wyb, -lyb + wyb, -lyb - wyb, lyb - wyb};

    DD best(std::numeric_limits<double>::infinity());
    for (int i = 0; i < 4; ++i) {
        const DD d1 = obb_dist_rel_point_dd(dab_xd + off_ax[i], dab_yd + off_ay[i], u2x, u2y, hx2, hy2);
        if (dd_lt(d1, best)) best = d1;
        const DD d2 = obb_dist_rel_point_dd(-dab_xd + off_bx[i], -dab_yd + off_by[i], u1x, u1y, hx1, hy1);
        if (dd_lt(d2, best)) best = d2;
    }
    return best.hi;
}

double obb_exact_dist_point(const OBB2D& b, double px, double py) noexcept {
    const double dx = px - b.cx;
    const double dy = py - b.cy;
    const double lx = dx * b.ux + dy * b.uy;
    const double ly = -dx * b.uy + dy * b.ux;
    const double cx = std::max(0.0, std::fabs(lx) - b.hx);
    const double cy = std::max(0.0, std::fabs(ly) - b.hy);
    return std::hypot(cx, cy);
}

double obb_exact_dist_obb(const OBB2D& a, const OBB2D& b) noexcept {
    if (std::isnan(a.cx + a.cy + a.hx + a.hy + a.ux + a.uy +
                   b.cx + b.cy + b.hx + b.hy + b.ux + b.uy +
                   (a.cx - b.cx) + (a.cy - b.cy))) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (obb_exact_intersects_obb(a, b)) {
        return 0.0;
    }
    const double dab_x = a.cx - b.cx;
    const double dab_y = a.cy - b.cy;
    const bool all_fin = std::isfinite(dab_x) && std::isfinite(dab_y) &&
                         std::isfinite(a.hx) && std::isfinite(a.hy) &&
                         std::isfinite(b.hx) && std::isfinite(b.hy);
    if (!all_fin) [[unlikely]] {
        // Infinite box dimension / coordinate: evaluate finite corners of each box against the other.
        auto rel_pt_inf = [](const OBB2D& box, double dx, double dy) noexcept -> double {
            if (!std::isfinite(dx) || !std::isfinite(dy)) return std::numeric_limits<double>::infinity();
            const double lx = (dx == 0.0 || box.ux == 0.0 ? 0.0 : dx * box.ux) +
                              (dy == 0.0 || box.uy == 0.0 ? 0.0 : dy * box.uy);
            const double ly = (dx == 0.0 || box.uy == 0.0 ? 0.0 : -dx * box.uy) +
                              (dy == 0.0 || box.ux == 0.0 ? 0.0 : dy * box.ux);
            const double cx = std::isinf(box.hx) ? 0.0 : std::max(0.0, std::fabs(lx) - box.hx);
            const double cy = std::isinf(box.hy) ? 0.0 : std::max(0.0, std::fabs(ly) - box.hy);
            return std::hypot(cx, cy);
        };
        double best = std::numeric_limits<double>::infinity();
        if (std::isfinite(a.hx) && std::isfinite(a.hy) && std::isfinite(dab_x) && std::isfinite(dab_y)) {
            const double lxa = a.hx * a.ux, lya = a.hx * a.uy;
            const double wxa = a.hy * (-a.uy), wya = a.hy * a.ux;
            const double off_a[8] = {lxa+wxa, lya+wya, -lxa+wxa, -lya+wya, -lxa-wxa, -lya-wya, lxa-wxa, lya-wya};
            for (int i = 0; i < 4; ++i) {
                const double d1 = rel_pt_inf(b, dab_x + off_a[2 * i], dab_y + off_a[2 * i + 1]);
                if (d1 < best) best = d1;
            }
        }
        if (std::isfinite(b.hx) && std::isfinite(b.hy) && std::isfinite(dab_x) && std::isfinite(dab_y)) {
            const double lxb = b.hx * b.ux, lyb = b.hx * b.uy;
            const double wxb = b.hy * (-b.uy), wyb = b.hy * b.ux;
            const double off_b[8] = {lxb+wxb, lyb+wyb, -lxb+wxb, -lyb+wyb, -lxb-wxb, -lyb-wyb, lxb-wxb, lyb-wyb};
            for (int i = 0; i < 4; ++i) {
                const double d2 = rel_pt_inf(a, -dab_x + off_b[2 * i], -dab_y + off_b[2 * i + 1]);
                if (d2 < best) best = d2;
            }
        }
        return best;
    }

    const double max_scale = std::max({std::fabs(dab_x), std::fabs(dab_y), a.hx, a.hy, b.hx, b.hy});
    if (max_scale > 50.0) [[unlikely]] {
        // 106-bit DD relative corner-to-OBB distance eliminates long-segment (e.g. 20 km) cancellation.
        const DD dab_xd = dd_two_sum(a.cx, -b.cx);
        const DD dab_yd = dd_two_sum(a.cy, -b.cy);
        const DD uax(a.ux), uay(a.uy), hxa(a.hx), hya(a.hy);
        const DD ubx(b.ux), uby(b.uy), hxb(b.hx), hyb(b.hy);
        const DD lxa = hxa * uax, lya = hxa * uay;
        const DD wxa = -hya * uay, wya = hya * uax;
        const DD lxb = hxb * ubx, lyb = hxb * uby;
        const DD wxb = -hyb * uby, wyb = hyb * ubx;
        const DD off_ax[4] = {lxa + wxa, -lxa + wxa, -lxa - wxa, lxa - wxa};
        const DD off_ay[4] = {lya + wya, -lya + wya, -lya - wya, lya - wya};
        const DD off_bx[4] = {lxb + wxb, -lxb + wxb, -lxb - wxb, lxb - wxb};
        const DD off_by[4] = {lyb + wyb, -lyb + wyb, -lyb - wyb, lyb - wyb};
        DD best(std::numeric_limits<double>::infinity());
        for (int i = 0; i < 4; ++i) {
            const DD d1 = obb_dist_rel_point_dd(dab_xd + off_ax[i], dab_yd + off_ay[i], ubx, uby, hxb, hyb);
            if (dd_lt(d1, best)) best = d1;
            const DD d2 = obb_dist_rel_point_dd(-dab_xd + off_bx[i], -dab_yd + off_by[i], uax, uay, hxa, hya);
            if (dd_lt(d2, best)) best = d2;
        }
        return best.hi;
    }

    const double lxa = a.hx * a.ux, lya = a.hx * a.uy;
    const double wxa = a.hy * (-a.uy), wya = a.hy * a.ux;
    const double lxb = b.hx * b.ux, lyb = b.hx * b.uy;
    const double wxb = b.hy * (-b.uy), wyb = b.hy * b.ux;

    const double off_a[8] = {
        lxa + wxa, lya + wya,
        -lxa + wxa, -lya + wya,
        -lxa - wxa, -lya - wya,
        lxa - wxa, lya - wya,
    };
    const double off_b[8] = {
        lxb + wxb, lyb + wyb,
        -lxb + wxb, -lyb + wyb,
        -lxb - wxb, -lyb - wyb,
        lxb - wxb, lyb - wyb,
    };
    auto obb_rel_pt = [](const OBB2D& ob, double dx, double dy) noexcept -> double {
        const double lx = std::fabs(dx * ob.ux + dy * ob.uy) - ob.hx;
        const double ly = std::fabs(-dx * ob.uy + dy * ob.ux) - ob.hy;
        const double ex = lx > 0.0 ? lx : 0.0;
        const double ey = ly > 0.0 ? ly : 0.0;
        return std::hypot(ex, ey);
    };
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        const double d1 = obb_rel_pt(b, dab_x + off_a[2 * i], dab_y + off_a[2 * i + 1]);
        if (d1 < best) best = d1;
        const double d2 = obb_rel_pt(a, -dab_x + off_b[2 * i], -dab_y + off_b[2 * i + 1]);
        if (d2 < best) best = d2;
    }
    return best;
}

double obb_exact_dist_segment(const OBB2D& b, double ax, double ay, double bx, double by) noexcept {
    // Transform segment into OBB local frame where OBB is [-hx, hx] x [-hy, hy]
    const double dax = ax - b.cx, day = ay - b.cy;
    const double dbx = bx - b.cx, dby = by - b.cy;
    const double x0 = dax * b.ux + day * b.uy;
    const double y0 = -dax * b.uy + day * b.ux;
    const double x1 = dbx * b.ux + dby * b.uy;
    const double y1 = -dbx * b.uy + dby * b.ux;

    // Liang-Barsky clip to [-hx, hx] x [-hy, hy]
    const double sdx = x1 - x0;
    const double sdy = y1 - y0;
    double tmin = 0.0;
    double tmax = 1.0;
    auto clip = [&](double p, double q) noexcept -> bool {
        if (p == 0.0) {
            return q >= 0.0;
        }
        const double r = q / p;
        if (p < 0.0) {
            if (r > tmax) return false;
            if (r > tmin) tmin = r;
        } else {
            if (r < tmin) return false;
            if (r < tmax) tmax = r;
        }
        return true;
    };
    if (clip(-sdx, x0 + b.hx) && clip(sdx, b.hx - x0) &&
        clip(-sdy, y0 + b.hy) && clip(sdy, b.hy - y0)) {
        return 0.0;
    }

    // Disjoint: minimum distance between convex box and segment is achieved at a vertex of one to the other
    auto pt_box_sq = [&](double px, double py) noexcept -> double {
        const double cx = std::max(0.0, std::fabs(px) - b.hx);
        const double cy = std::max(0.0, std::fabs(py) - b.hy);
        return cx * cx + cy * cy;
    };
    double best_sq = std::min(pt_box_sq(x0, y0), pt_box_sq(x1, y1));
    const double cxs[4] = {-b.hx, b.hx, b.hx, -b.hx};
    const double cys[4] = {-b.hy, -b.hy, b.hy, b.hy};
    for (int i = 0; i < 4; ++i) {
        const double d2 = point_to_segment_dist_sq(cxs[i], cys[i], x0, y0, x1, y1);
        if (d2 < best_sq) best_sq = d2;
    }
    return std::sqrt(best_sq);
}

// ---------------------------------------------------------------------------
// Exact continuous-time analytical swept-OBB SAT TTC (<= 1e-14 s accuracy)
// ---------------------------------------------------------------------------
namespace {

inline double swept_obb_ttc_exact_core_dd(
    double ax, double ay, const DD& uax, const DD& uay, double al, double aw, const DD& avx, const DD& avy,
    double bx, double by, const DD& ubx, const DD& uby, double bl, double bw, const DD& bvx, const DD& bvy,
    double time_horizon) noexcept {
    const DD p0x = dd_two_sum(bx, -ax);
    const DD p0y = dd_two_sum(by, -ay);
    const DD vrx = bvx - avx;
    const DD vry = bvy - avy;
    if (std::isnan(p0x.hi + p0y.hi + vrx.hi + vry.hi + uax.hi + uay.hi + ubx.hi + uby.hi)) [[unlikely]] {
        return -1.0;
    }

    const DD hla(0.5 * al), hwa(0.5 * aw);
    const DD hlb(0.5 * bl), hwb(0.5 * bw);

    auto dd_safe_div = [](const DD& num, const DD& den) noexcept -> DD {
        const double q1 = num.hi / den.hi;
        if (!std::isfinite(q1)) [[unlikely]] {
            return DD(q1);
        }
        return num / den;
    };

    // |u_a . u_b| and |u_a . v_b| in 106-bit DD
    const DD c = dd_abs(uax * ubx + uay * uby);
    const DD s = dd_abs(uay * ubx - uax * uby);

    DD t_enter(0.0);
    DD t_exit(std::numeric_limits<double>::infinity());

    auto clip_axis = [&](const DD& nx, const DD& ny, const DD& R) noexcept -> bool {
        const DD a0 = nx * p0x + ny * p0y;
        const DD b0 = nx * vrx + ny * vry;
        if (std::isnan(a0.hi) || std::isnan(b0.hi) || std::isnan(R.hi)) return false;
        if (b0.hi == 0.0 && b0.lo == 0.0) {
            return dd_le(dd_abs(a0), R);
        }
        DD lo = dd_safe_div(-R - a0, b0);
        DD hi = dd_safe_div(R - a0, b0);
        if (std::isnan(lo.hi) || std::isnan(hi.hi)) return false;
        if (dd_gt(lo, hi)) std::swap(lo, hi);
        if (dd_gt(lo, t_enter)) t_enter = lo;
        if (dd_lt(hi, t_exit)) t_exit = hi;
        return dd_le(t_enter, t_exit);
    };

    if (!clip_axis(uax, uay, hla + hlb * c + hwb * s)) return -1.0;
    if (!clip_axis(-uay, uax, hwa + hlb * s + hwb * c)) return -1.0;
    if (!clip_axis(ubx, uby, hlb + hla * c + hwa * s)) return -1.0;
    if (!clip_axis(-uby, ubx, hwb + hla * s + hwa * c)) return -1.0;

    // Grazing touch at t == 0 while strictly separating has zero overlap for all t > 0
    if (t_enter.hi == 0.0 && t_enter.lo == 0.0 && t_exit.hi == 0.0 && t_exit.lo == 0.0) {
        return -1.0;
    }
    if (dd_gt(t_enter, DD(time_horizon))) {
        return -1.0;
    }
    return t_enter.hi;
}

}  // namespace

double swept_obb_ttc_exact(
    double ax, double ay, double ah, double al, double aw, double avx, double avy,
    double bx, double by, double bh, double bl, double bw, double bvx, double bvy,
    double time_horizon) noexcept {
    if (!(time_horizon >= 0.0) ||
        std::isnan(ax + ay + ah + al + aw + avx + avy + bx + by + bh + bl + bw + bvx + bvy)) [[unlikely]] {
        return -1.0;
    }
    // Fast local-origin float64 swept-OBB SAT (24x faster than DD, <= 1e-14s on non-grazing hits);
    // falls back to 106-bit DD only on near-grazing intervals or extreme scales/angles.
    const double p0x = bx - ax;
    const double p0y = by - ay;
    const double vrx = bvx - avx;
    const double vry = bvy - avy;
    const double v_scale = std::max({1.0, std::fabs(avx), std::fabs(avy), std::fabs(bvx), std::fabs(bvy)});
    if (std::isfinite(p0x) && std::isfinite(p0y) && std::isfinite(vrx) && std::isfinite(vry) &&
        std::fabs(ah) < 1e3 && std::fabs(bh) < 1e3 && std::fabs(p0x) < 1e4 && std::fabs(p0y) < 1e4) [[likely]] {
        const double uax = std::cos(ah), uay = std::sin(ah);
        const double ubx = std::cos(bh), uby = std::sin(bh);
        const double hla = 0.5 * al, hwa = 0.5 * aw;
        const double hlb = 0.5 * bl, hwb = 0.5 * bw;
        const double c = std::fabs(uax * ubx + uay * uby);
        const double s = std::fabs(uay * ubx - uax * uby);
        double t_enter = 0.0;
        double t_exit = std::numeric_limits<double>::infinity();
        bool ambiguous = false;
        bool separated = false;
        auto clip_f64 = [&](double nx, double ny, double R) noexcept {
            const double a0 = nx * p0x + ny * p0y;
            const double b0 = nx * vrx + ny * vry;
            const double scale = std::max({1.0, std::fabs(a0), R});
            if (std::fabs(b0) <= 1e-3 * std::max(scale, v_scale)) {
                if (b0 == 0.0 && std::fabs(a0) > R + 1e-6 * scale) {
                    separated = true;
                } else {
                    ambiguous = true;
                }
                return;
            }
            double lo = (-R - a0) / b0;
            double hi = (R - a0) / b0;
            if (lo > hi) std::swap(lo, hi);
            if (lo > t_enter) t_enter = lo;
            if (hi < t_exit) t_exit = hi;
            if (t_enter > t_exit + 1e-8) {
                separated = true;
            }
        };
        clip_f64(uax, uay, hla + hlb * c + hwb * s);
        if (!separated) clip_f64(-uay, uax, hwa + hlb * s + hwb * c);
        if (!separated) clip_f64(ubx, uby, hlb + hla * c + hwa * s);
        if (!separated) clip_f64(-uby, ubx, hwb + hla * s + hwa * c);
        if (separated && !ambiguous) {
            return -1.0;
        }
        if (!ambiguous && !separated && (t_exit - t_enter) > 1e-7) {
            if (t_enter > time_horizon + 1e-7) return -1.0;
            if (t_enter < time_horizon - 1e-7 && (t_enter == 0.0 || t_enter > 1e-7)) {
                return t_enter;
            }
        }
    }
    DD uay{}, uax{}, uby{}, ubx{};
    dd_sincos(ah, uay, uax);
    dd_sincos(bh, uby, ubx);
    return swept_obb_ttc_exact_core_dd(
        ax, ay, uax, uay, al, aw, DD(avx), DD(avy),
        bx, by, ubx, uby, bl, bw, DD(bvx), DD(bvy), time_horizon);
}


//   ego_ra_x, ego_ra_y, ego_ra_h, ego_cx, ego_cy, ego_ch, ego_l, ego_w, ego_speed,
//   include_lateral (bool), time_horizon, collided_set, tracked_objects_seq, agent_cls
PyObject* py_compute_ttc_frame_exact_c(PyObject* /*self*/, PyObject* args) {
    double ra_x, ra_y, ra_h, ec_x, ec_y, ec_h, ego_l, ego_w, ego_spd;
    int include_lateral = 0;
    double time_horizon = 0.0;
    PyObject* collided_set = nullptr;
    PyObject* objs_seq = nullptr;
    PyObject* agent_cls = nullptr;

    if (!PyArg_ParseTuple(
            args, "dddddddddidOOO",
            &ra_x, &ra_y, &ra_h, &ec_x, &ec_y, &ec_h, &ego_l, &ego_w, &ego_spd,
            &include_lateral, &time_horizon, &collided_set, &objs_seq, &agent_cls)) {
        return nullptr;
    }
    ensure_interned_strings();

    DD ego_sin_ra_dd{}, ego_cos_ra_dd{};
    dd_sincos(ra_h, ego_sin_ra_dd, ego_cos_ra_dd);
    DD ego_uy_dd{}, ego_ux_dd{};
    dd_sincos(ec_h, ego_uy_dd, ego_ux_dd);
    const DD ego_vx_dd = ego_ux_dd * DD(ego_spd);
    const DD ego_vy_dd = ego_uy_dd * DD(ego_spd);
    const double ego_cos_ra = ego_cos_ra_dd.hi;
    const double ego_sin_ra = ego_sin_ra_dd.hi;
    constexpr double kCos30Hi = 0.8660264037844386;   // cos(30 deg) + 1e-6 margin
    constexpr double kCos30Lo = 0.8660244037844386;   // cos(30 deg) - 1e-6 margin
    constexpr double kCos150Hi = -0.8660244037844386; // cos(150 deg) + 1e-6 margin
    constexpr double kCos150Lo = -0.8660264037844386; // cos(150 deg) - 1e-6 margin
    const double ego_vx = ego_vx_dd.hi;
    const double ego_vy = ego_vy_dd.hi;
    const double ego_r_max = 0.5 * std::hypot(ego_l, ego_w);
    constexpr double kRad30 = 30.0 * kPi / 180.0;
    constexpr double kRad150 = 150.0 * kPi / 180.0;

    PyObject* fast_seq = PySequence_Fast(objs_seq, "tracked_objects must be a sequence");
    if (!fast_seq) return nullptr;
    const Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);

    double best_ttc = std::numeric_limits<double>::infinity();

    for (Py_ssize_t i = 0; i < n_objs; ++i) {
        PyObject* obj = items[i];
        PyObject* meta = PyObject_GetAttr(obj, g_geos.str_metadata);
        if (!meta) { Py_DECREF(fast_seq); return nullptr; }
        PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
        Py_DECREF(meta);
        if (!tok) { Py_DECREF(fast_seq); return nullptr; }
        const int is_collided = PySet_Contains(collided_set, tok);
        Py_DECREF(tok);
        if (is_collided < 0) { Py_DECREF(fast_seq); return nullptr; }
        if (is_collided > 0) continue;

        PyObject* box = PyObject_GetAttr(obj, g_geos.str_box);
        if (!box) { Py_DECREF(fast_seq); return nullptr; }
        double tx = 0.0, ty = 0.0, th = 0.0, tw = 0.0, tl = 0.0;
        const bool ok_box = read_oriented_box(box, tx, ty, th, tw, tl);
        Py_DECREF(box);
        if (!ok_box) { Py_DECREF(fast_seq); return nullptr; }

        // Fast float64 relative-angle check away from 30/150-deg boundaries, with 106-bit DD fallback near boundaries.
        bool keep = false;
        bool decided = false;
        const double rdx_f = tx - ra_x;
        const double rdy_f = ty - ra_y;
        const double rn2_f = rdx_f * rdx_f + rdy_f * rdy_f;
        if (rn2_f > 1e-20 && rn2_f < 1e200 && std::isfinite(rn2_f)) [[likely]] {
            const double cos_ang = (ego_cos_ra * rdx_f + ego_sin_ra * rdy_f) / std::sqrt(rn2_f);
            if (cos_ang > kCos30Hi) {
                keep = true;
                decided = true;
            } else if (cos_ang < kCos150Lo) {
                keep = false;
                decided = true;
            } else if (cos_ang < kCos30Lo && cos_ang > kCos150Hi) {
                keep = (include_lateral != 0);
                decided = true;
            }
        }
        if (!decided) [[unlikely]] {
            double rx0 = ra_x, ry0 = ra_y, tx0 = tx, ty0 = ty;
            if (std::isfinite(rx0) && std::isfinite(ry0) && std::isfinite(tx0) && std::isfinite(ty0) &&
                (!std::isfinite(tx0 - rx0) || !std::isfinite(ty0 - ry0))) [[unlikely]] {
                rx0 = std::ldexp(rx0, -2);
                ry0 = std::ldexp(ry0, -2);
                tx0 = std::ldexp(tx0, -2);
                ty0 = std::ldexp(ty0, -2);
            }
            if (tx0 == rx0 && ty0 == ry0) {
                keep = (include_lateral != 0);
            } else {
                DD rdx_dd = dd_two_sum(tx0, -rx0);
                DD rdy_dd = dd_two_sum(ty0, -ry0);
                const double rmax = std::max(std::fabs(rdx_dd.hi), std::fabs(rdy_dd.hi));
                if (std::isfinite(rmax) && (rmax > 1e150 || (rmax > 0.0 && rmax < 1e-150))) [[unlikely]] {
                    int rexp = 0;
                    (void)std::frexp(rmax, &rexp);
                    rdx_dd = dd_ldexp(rdx_dd, -rexp);
                    rdy_dd = dd_ldexp(rdy_dd, -rexp);
                }
                const DD dot_dd = ego_cos_ra_dd * rdx_dd + ego_sin_ra_dd * rdy_dd;
                const DD cross_dd = dd_abs(ego_cos_ra_dd * rdy_dd - ego_sin_ra_dd * rdx_dd);
                const double ang = std::atan2(cross_dd.hi, dot_dd.hi);
                if (ang < kRad30) {
                    keep = true;
                } else if (include_lateral && !(ang > kRad150)) {
                    keep = true;
                }
            }
        }
        if (!keep) continue;

        // Track speed (if Agent)
        double tspd = 0.0;
        if (PyObject_IsInstance(obj, agent_cls) == 1) {
            PyObject* vel = PyObject_GetAttr(obj, g_geos.str_velocity);
            if (!vel) { Py_DECREF(fast_seq); return nullptr; }
            PyObject* ovx = PyObject_GetAttr(vel, g_geos.str_ux);
            PyObject* ovy = PyObject_GetAttr(vel, g_geos.str_uy);
            Py_DECREF(vel);
            if (!ovx || !ovy) { Py_XDECREF(ovx); Py_XDECREF(ovy); Py_DECREF(fast_seq); return nullptr; }
            const double vx = PyFloat_AsDouble(ovx);
            const double vy = PyFloat_AsDouble(ovy);
            Py_DECREF(ovx); Py_DECREF(ovy);
            tspd = std::hypot(vx, vy);
        }
        const double tvx = std::cos(th) * tspd;
        const double tvy = std::sin(th) * tspd;

        // Fast conservative broadphase bounding-sphere distance check across [0, min(time_horizon, best_ttc)]
        const double h_lim = std::min(time_horizon, best_ttc);
        const double t_r_max = 0.5 * std::hypot(tl, tw);
        const double r_sum = ego_r_max + t_r_max;
        const double r_broad = r_sum + h_lim * 8.0 * std::numeric_limits<double>::epsilon() *
                                           (std::fabs(ego_spd) + std::fabs(tspd)) + 1e-9;
        const double p0x = tx - ec_x;
        const double p0y = ty - ec_y;
        const double vrx = tvx - ego_vx;
        const double vry = tvy - ego_vy;
        const double vr2 = vrx * vrx + vry * vry;
        const bool vr_safe = (vr2 > 1e-290 && std::isfinite(vr2)) || (vrx == 0.0 && vry == 0.0);
        if (vr_safe) {
            const double t_closest = (vr2 > 0.0) ? std::max(0.0, std::min(h_lim, -(p0x * vrx + p0y * vry) / vr2)) : 0.0;
            const double cx = p0x + t_closest * vrx;
            const double cy = p0y + t_closest * vry;
            if (std::fabs(cx) < 1e150 && std::fabs(cy) < 1e150 && r_broad < 1e150 &&
                cx * cx + cy * cy > r_broad * r_broad) {
                continue;
            }
        }

        double ttc = -1.0;
        if (h_lim >= 0.0 &&
            !std::isnan(ec_x + ec_y + ec_h + ego_l + ego_w + ego_spd + tx + ty + th + tl + tw + tspd)) [[likely]] {
            const double v_rel = std::hypot(tvx - ego_vx, tvy - ego_vy);
            if (std::fabs(ec_h) < 1e3 && std::fabs(th) < 1e3 &&
                v_rel > 1e-2 * (std::fabs(ego_spd) + std::fabs(tspd) + 1.0)) [[likely]] {
                ttc = swept_obb_ttc_exact(
                    ec_x, ec_y, ec_h, ego_l, ego_w, ego_vx, ego_vy,
                    tx, ty, th, tl, tw, tvx, tvy, h_lim);
            } else {
                DD t_uy_dd{}, t_ux_dd{};
                dd_sincos(th, t_uy_dd, t_ux_dd);
                ttc = swept_obb_ttc_exact_core_dd(
                    ec_x, ec_y, ego_ux_dd, ego_uy_dd, ego_l, ego_w, ego_vx_dd, ego_vy_dd,
                    tx, ty, t_ux_dd, t_uy_dd, tl, tw, t_ux_dd * DD(tspd), t_uy_dd * DD(tspd), h_lim);
            }
        }
        if (ttc >= 0.0 && ttc < best_ttc) {
            best_ttc = ttc;
            if (best_ttc == 0.0) break;
        }
    }

    Py_DECREF(fast_seq);
    if (!std::isfinite(best_ttc)) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(best_ttc);
}

double polyline_project_point_exact_strided_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride, double px, double py) noexcept {
    if (std::isnan(px) || std::isnan(py)) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 2 || stride < 2) [[unlikely]] {
        return 0.0;
    }
    // 106-bit DoubleDouble + power-of-2 scale-invariant projection:
    // eliminates large-offset dot-product cancellation (H/L >= 1e8), extreme-scale overflow/underflow
    // (1e-300 .. 1e+300), and cumulative drift on long polylines.
    DD cum_s(0.0);
    DD best_d(std::numeric_limits<double>::infinity());
    DD best_s(0.0);

    for (Py_ssize_t i = 0; i < k - 1; ++i) {
        double ax = pts[stride * i];
        double ay = pts[stride * i + 1];
        double bx = pts[stride * (i + 1)];
        double by = pts[stride * (i + 1) + 1];
        double qx = px;
        double qy = py;

        if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(bx) ||
            !std::isfinite(by) || !std::isfinite(qx) || !std::isfinite(qy)) [[unlikely]] {
            const double abx = bx - ax;
            const double aby = by - ay;
            const double len = std::hypot(abx, aby);
            cum_s = cum_s + DD(len);
            continue;
        }

        int extra_exp = 0;
        if (!std::isfinite(bx - ax) || !std::isfinite(by - ay) ||
            !std::isfinite(qx - ax) || !std::isfinite(qy - ay) ||
            !std::isfinite(qx - bx) || !std::isfinite(qy - by)) [[unlikely]] {
            ax = std::ldexp(ax, -2);
            ay = std::ldexp(ay, -2);
            bx = std::ldexp(bx, -2);
            by = std::ldexp(by, -2);
            qx = std::ldexp(qx, -2);
            qy = std::ldexp(qy, -2);
            extra_exp = 2;
        }

        const DD abx = dd_two_sum(bx, -ax);
        const DD aby = dd_two_sum(by, -ay);
        const double seg_max = std::max(std::fabs(abx.hi), std::fabs(aby.hi));

        // Provably-exact AABB lower-bound skip: when segment AABB distance strictly exceeds
        // best_d (with generous coordinate-scale rounding margin), we only accumulate segment
        // arc-length in 106-bit DD and skip the per-segment projection entirely.
        if (extra_exp == 0 && best_d.hi < 1e150) [[likely]] {
            const double min_x = (ax < bx) ? ax : bx;
            const double max_x = (ax < bx) ? bx : ax;
            const double min_y = (ay < by) ? ay : by;
            const double max_y = (ay < by) ? by : ay;
            const double dx_lb = (qx < min_x) ? (min_x - qx) : ((qx > max_x) ? (qx - max_x) : 0.0);
            const double dy_lb = (qy < min_y) ? (min_y - qy) : ((qy > max_y) ? (qy - max_y) : 0.0);
            const double coord_scale = std::max({
                std::fabs(ax), std::fabs(bx), std::fabs(ay), std::fabs(by),
                std::fabs(qx), std::fabs(qy), 1.0});
            const double thresh = best_d.hi * (1.0 + 1e-11) + 8.0 * 2.220446049250313e-16 * coord_scale;
            if (dx_lb > thresh || dy_lb > thresh) [[likely]] {
                if (seg_max > 0.0) {
                    if (seg_max > 1e-100 && seg_max < 1e100) [[likely]] {
                        cum_s = cum_s + dd_sqrt(abx * abx + aby * aby);
                    } else {
                        int e_ab = 0;
                        (void)std::frexp(seg_max, &e_ab);
                        const DD sabx = dd_ldexp(abx, -e_ab);
                        const DD saby = dd_ldexp(aby, -e_ab);
                        cum_s = cum_s + dd_ldexp(dd_sqrt(sabx * sabx + saby * saby), e_ab);
                    }
                }
                continue;
            }
        }

        const DD apx = dd_two_sum(qx, -ax);
        const DD apy = dd_two_sum(qy, -ay);

        const double ap_max = std::max(std::fabs(apx.hi), std::fabs(apy.hi));

        DD len_dd(0.0);
        DD off_dd(0.0);
        DD d_dd(0.0);

        if (seg_max == 0.0) [[unlikely]] {
            d_dd = dd_ldexp(dd_hypot(apx, apy), extra_exp);
        } else if (extra_exp == 0 && seg_max > 1e-100 && seg_max < 1e100 &&
                   (ap_max == 0.0 || (ap_max > 1e-100 && ap_max < 1e100))) [[likely]] {
            // Normal-range exact 106-bit DD path (avoids frexp/ldexp overhead with identical precision)
            const DD den_dd = abx * abx + aby * aby;
            len_dd = dd_sqrt(den_dd);
            if (ap_max == 0.0) {
                d_dd = DD(0.0);
                off_dd = DD(0.0);
            } else {
                const DD dot_dd = apx * abx + apy * aby;
                if (dot_dd.hi < 0.0 || (dot_dd.hi == 0.0 && dot_dd.lo <= 0.0)) {
                    d_dd = dd_hypot(apx, apy);
                    off_dd = DD(0.0);
                } else if (!dd_lt(dot_dd, den_dd)) {
                    const DD bpx = dd_two_sum(qx, -bx);
                    const DD bpy = dd_two_sum(qy, -by);
                    d_dd = dd_hypot(bpx, bpy);
                    off_dd = len_dd;
                } else {
                    const DD t_dd = dot_dd / den_dd;
                    const DD dx_dd = apx - t_dd * abx;
                    const DD dy_dd = apy - t_dd * aby;
                    d_dd = dd_hypot(dx_dd, dy_dd);
                    off_dd = dot_dd / len_dd;
                }
            }
        } else {
            int e_ab = 0;
            (void)std::frexp(seg_max, &e_ab);
            const DD sabx = dd_ldexp(abx, -e_ab);
            const DD saby = dd_ldexp(aby, -e_ab);
            const DD den_dd = sabx * sabx + saby * saby;
            const DD slen_dd = dd_sqrt(den_dd);
            len_dd = dd_ldexp(slen_dd, e_ab + extra_exp);

            if (ap_max == 0.0) {
                d_dd = DD(0.0);
                off_dd = DD(0.0);
            } else {
                int e_ap = 0;
                (void)std::frexp(ap_max, &e_ap);
                const DD sapx = dd_ldexp(apx, -e_ap);
                const DD sapy = dd_ldexp(apy, -e_ap);
                const DD dot_dd = sapx * sabx + sapy * saby;
                if (dot_dd.hi < 0.0 || (dot_dd.hi == 0.0 && dot_dd.lo <= 0.0)) {
                    // Clamped at segment start A (t = 0)
                    d_dd = dd_ldexp(dd_hypot(sapx, sapy), e_ap + extra_exp);
                    off_dd = DD(0.0);
                } else {
                    const DD q_dd = dot_dd / den_dd;
                    int q_exp = 0;
                    (void)std::frexp(q_dd.hi, &q_exp);
                    const int e_diff = e_ap - e_ab;
                    const int t_exp = q_exp + e_diff;
                    bool clamp_one = false;
                    if (t_exp > 2) {
                        clamp_one = true;
                    } else if (t_exp >= 0) {
                        const DD t_dd = dd_ldexp(q_dd, e_diff);
                        if (!dd_lt(t_dd, DD(1.0))) {
                            clamp_one = true;
                        }
                    }
                    if (clamp_one) {
                        // Clamped at segment end B (t = 1)
                        const DD bpx = dd_two_sum(qx, -bx);
                        const DD bpy = dd_two_sum(qy, -by);
                        d_dd = dd_ldexp(dd_hypot(bpx, bpy), extra_exp);
                        off_dd = len_dd;
                    } else {
                        // Interior projection: (ap - t*ab)*2^(-e_ap) = sap - q*sab (all O(1)!),
                        // and off = t * len = (dot / slen) * 2^(e_ap + extra_exp) (never underflows t!)
                        const DD dx_s = sapx - q_dd * sabx;
                        const DD dy_s = sapy - q_dd * saby;
                        d_dd = dd_ldexp(dd_hypot(dx_s, dy_s), e_ap + extra_exp);
                        off_dd = dd_ldexp(dot_dd / slen_dd, e_ap + extra_exp);
                    }
                }
            }
        }

        if (dd_lt(d_dd, best_d)) {
            best_d = d_dd;
            best_s = cum_s + off_dd;
        }
        cum_s = cum_s + len_dd;
    }
    return best_s.hi;
}

double polyline_project_point_exact_raw(std::span<const double> pts_xy, double px, double py) noexcept {
    return polyline_project_point_exact_strided_raw(
        pts_xy.data(), static_cast<Py_ssize_t>(pts_xy.size() / 2), 2, px, py);
}

// Batch exact local-origin SAT collision check over observation.tracked_objects.
// Returns list of (track_token, tracked_object) for newly collided objects (mutating nothing in C++).
PyObject* py_find_new_collisions_exact_c(PyObject* /*self*/, PyObject* args) {
    double ex, ey, eh, ew, el;
    PyObject* collided_set = nullptr;
    PyObject* objs_seq = nullptr;
    if (!PyArg_ParseTuple(args, "dddddOO", &ex, &ey, &eh, &ew, &el, &collided_set, &objs_seq)) {
        return nullptr;
    }
    ensure_interned_strings();
    const double ego_r = 0.5 * std::hypot(ew, el);

    PyObject* fast_seq = PySequence_Fast(objs_seq, "tracked_objects must be a sequence");
    if (!fast_seq) return nullptr;
    const Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);

    PyObject* hits = PyList_New(0);
    if (!hits) {
        Py_DECREF(fast_seq);
        return nullptr;
    }

    for (Py_ssize_t i = 0; i < n_objs; ++i) {
        PyObject* obj = items[i];
        PyObject* meta = PyObject_GetAttr(obj, g_geos.str_metadata);
        if (!meta) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
        Py_DECREF(meta);
        if (!tok) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        const int is_col = PySet_Contains(collided_set, tok);
        if (is_col < 0) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        if (is_col > 0) { Py_DECREF(tok); continue; }

        PyObject* box = PyObject_GetAttr(obj, g_geos.str_box);
        if (!box) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        double tx = 0.0, ty = 0.0, th = 0.0, tw = 0.0, tl = 0.0;
        const bool ok_box = read_oriented_box(box, tx, ty, th, tw, tl);
        Py_DECREF(box);
        if (!ok_box) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }

        const double ddx = ex - tx;
        const double ddy = ey - ty;
        const double r_bound = ego_r + 0.5 * (tw + tl) + 1e-9;
        if (std::fabs(ddx) > r_bound || std::fabs(ddy) > r_bound ||
            (r_bound < 1e150 && ddx * ddx + ddy * ddy > r_bound * r_bound)) {
            Py_DECREF(tok);
            continue;
        }
        if (obb_exact_intersects_dd(ex, ey, eh, ew, el, tx, ty, th, tw, tl)) {
            PyObject* pair = PyTuple_New(2);
            if (!pair) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
            PyTuple_SET_ITEM(pair, 0, tok);  // steals ref
            Py_INCREF(obj);
            PyTuple_SET_ITEM(pair, 1, obj);  // steals ref
            if (PyList_Append(hits, pair) != 0) {
                Py_DECREF(pair); Py_DECREF(hits); Py_DECREF(fast_seq);
                return nullptr;
            }
            Py_DECREF(pair);
        } else {
            Py_DECREF(tok);
        }
    }
    Py_DECREF(fast_seq);
    return hits;
}

// Fast pure-float64 shifted local-origin 4-axis SAT OBB intersection (algo_exact)
static inline bool obb_fast_intersects(
    double ax, double ay, double uax, double uay, double hxa, double hya,
    double bx, double by, double ubx, double uby, double hxb, double hyb) noexcept {
    const double tx = bx - ax;
    const double ty = by - ay;
    const double r00 = std::fabs(uax * ubx + uay * uby);
    const double r01 = std::fabs(uay * ubx - uax * uby);
    // Use negated `<=` comparisons so any NaN operand evaluates false and rejects intersection.
    if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(r00) || !std::isfinite(r01)) [[unlikely]] {
        return false;
    }
    if (!(std::fabs(tx * uax + ty * uay) <= hxa + hxb * r00 + hyb * r01)) return false;
    if (!(std::fabs(-tx * uay + ty * uax) <= hya + hxb * r01 + hyb * r00)) return false;
    if (!(std::fabs(tx * ubx + ty * uby) <= hxb + hxa * r00 + hya * r01)) return false;
    if (!(std::fabs(-tx * uby + ty * ubx) <= hyb + hxa * r01 + hya * r00)) return false;
    return true;
}

// Batch algo_exact collision check over observation.tracked_objects (zero DD, zero Shapely).
PyObject* py_find_new_collisions_algo_c(PyObject* /*self*/, PyObject* args) {
    double ex, ey, eh, ew, el;
    PyObject* collided_set = nullptr;
    PyObject* objs_seq = nullptr;
    if (!PyArg_ParseTuple(args, "dddddOO", &ex, &ey, &eh, &ew, &el, &collided_set, &objs_seq)) {
        return nullptr;
    }
    ensure_interned_strings();
    if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(eh) ||
        !std::isfinite(ew) || !std::isfinite(el)) [[unlikely]] {
        return PyList_New(0);
    }
    const double ego_r = 0.5 * std::hypot(ew, el);
    const double uex = std::cos(eh), uey = std::sin(eh);
    const double hxe = 0.5 * std::fabs(el), hye = 0.5 * std::fabs(ew);

    PyObject* fast_seq = PySequence_Fast(objs_seq, "tracked_objects must be a sequence");
    if (!fast_seq) return nullptr;
    const Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);

    PyObject* hits = PyList_New(0);
    if (!hits) {
        Py_DECREF(fast_seq);
        return nullptr;
    }

    for (Py_ssize_t i = 0; i < n_objs; ++i) {
        PyObject* obj = items[i];
        PyObject* box = PyObject_GetAttr(obj, g_geos.str_box);
        if (!box) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        double tx = 0.0, ty = 0.0, th = 0.0, tw = 0.0, tl = 0.0;
        const bool ok_box = read_oriented_box(box, tx, ty, th, tw, tl);
        Py_DECREF(box);
        if (!ok_box) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(th) ||
            !std::isfinite(tw) || !std::isfinite(tl)) [[unlikely]] {
            continue;
        }

        const double ddx = ex - tx;
        const double ddy = ey - ty;
        const double atw = std::fabs(tw), atl = std::fabs(tl);
        const double r_bound = ego_r + 0.5 * (atw + atl) + 1e-9;
        const double r_bound_sq = r_bound * r_bound;
        const double d_sq = ddx * ddx + ddy * ddy;
        if (!(std::fabs(ddx) <= r_bound && std::fabs(ddy) <= r_bound) ||
            (std::isfinite(r_bound_sq) && std::isfinite(d_sq) ? !(d_sq <= r_bound_sq) : !(std::hypot(ddx, ddy) <= r_bound))) [[likely]] {
            continue;
        }
        if (!obb_fast_intersects(ex, ey, uex, uey, hxe, hye, tx, ty, std::cos(th), std::sin(th), 0.5 * atl, 0.5 * atw)) {
            continue;
        }

        // Only read metadata/track_token and probe collided_set for actual OBB collisions (~0.01% of boxes!)
        PyObject* meta = PyObject_GetAttr(obj, g_geos.str_metadata);
        if (!meta) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
        Py_DECREF(meta);
        if (!tok) { Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        if (PySet_GET_SIZE(collided_set) > 0) {
            const int is_col = PySet_Contains(collided_set, tok);
            if (is_col < 0) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
            if (is_col > 0) { Py_DECREF(tok); continue; }
        }
        PyObject* pair = PyTuple_New(2);
        if (!pair) { Py_DECREF(tok); Py_DECREF(hits); Py_DECREF(fast_seq); return nullptr; }
        PyTuple_SET_ITEM(pair, 0, tok);
        Py_INCREF(obj);
        PyTuple_SET_ITEM(pair, 1, obj);
        if (PyList_Append(hits, pair) != 0) {
            Py_DECREF(pair); Py_DECREF(hits); Py_DECREF(fast_seq);
            return nullptr;
        }
        Py_DECREF(pair);
    }
    Py_DECREF(fast_seq);
    return hits;
}

// Single-call algo_exact discrete-step TTC across all frame TrackedObjects (matches upstream
// np.arange(time_step_size, time_horizon, time_step_size) + 30/150-deg filter + elongated-box SAT
// with zero OrientedBox allocations and zero Shapely calls).
PyObject* py_compute_ttc_frame_algo_c(PyObject* /*self*/, PyObject* args) {
    double ra_x, ra_y, ra_h, ec_x, ec_y, ec_h, ego_l, ego_w, ego_spd;
    int include_lateral = 0;
    double time_step_size = 0.0, time_horizon = 0.0;
    PyObject* steps_obj = nullptr;
    PyObject* collided_set = nullptr;
    PyObject* objs_seq = nullptr;
    PyObject* agent_cls = nullptr;

    if (!PyArg_ParseTuple(
            args, "dddddddddiddOOOO",
            &ra_x, &ra_y, &ra_h, &ec_x, &ec_y, &ec_h, &ego_l, &ego_w, &ego_spd,
            &include_lateral, &time_step_size, &time_horizon,
            &steps_obj, &collided_set, &objs_seq, &agent_cls)) {
        return nullptr;
    }
    ensure_interned_strings();
    ScopedBuffer steps_buf;
    if (!steps_buf.acquire(steps_obj)) {
        return nullptr;
    }
    const auto* steps = static_cast<const double*>(steps_buf.view.buf);
    const Py_ssize_t n_steps = steps_buf.view.shape[0];
    if (n_steps <= 0) {
        Py_RETURN_NONE;
    }
    if (!std::isfinite(ra_x) || !std::isfinite(ra_y) || !std::isfinite(ra_h) ||
        !std::isfinite(ec_x) || !std::isfinite(ec_y) || !std::isfinite(ec_h) ||
        !std::isfinite(ego_l) || !std::isfinite(ego_w) || !std::isfinite(ego_spd)) [[unlikely]] {
        Py_RETURN_NONE;
    }

    const double ego_cos_ra = std::cos(ra_h), ego_sin_ra = std::sin(ra_h);
    const double uex = std::cos(ec_h), uey = std::sin(ec_h);
    const double ego_dx = ego_spd * uex * time_step_size;
    const double ego_dy = ego_spd * uey * time_step_size;
    const double n_hor = time_horizon / time_step_size;
    const double half_hor = 0.5 * n_hor;
    const double ego_el_cx = ec_x + half_hor * ego_dx;
    const double ego_el_cy = ec_y + half_hor * ego_dy;
    const double ego_el_hl = 0.5 * std::fabs(ego_l + std::hypot(ego_dx * n_hor, ego_dy * n_hor));
    const double hxe = 0.5 * std::fabs(ego_l), hye = 0.5 * std::fabs(ego_w);
    const double ego_el_r = std::hypot(ego_el_hl, hye);
    const double ego_r0 = std::hypot(hxe, hye);
    constexpr double kCos30 = 0.86602540378443864676;   // cos(30 deg)
    constexpr double kCos150 = -0.86602540378443864676; // cos(150 deg)

    PyObject* fast_seq = PySequence_Fast(objs_seq, "tracked_objects must be a sequence");
    if (!fast_seq) return nullptr;
    const Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);

    Py_ssize_t best_step_idx = n_steps;
    const bool has_collided = (PySet_GET_SIZE(collided_set) > 0);
    auto* agent_tp = PyType_Check(agent_cls) ? reinterpret_cast<PyTypeObject*>(agent_cls) : nullptr;
    static PyTypeObject* s_vec_tp = nullptr;
    static Py_ssize_t s_vec_ox = -1, s_vec_oy = -1;

    for (Py_ssize_t i = 0; i < n_objs; ++i) {
        PyObject* obj = items[i];
        PyObject* box = PyObject_GetAttr(obj, g_geos.str_box);
        if (!box) { Py_DECREF(fast_seq); return nullptr; }
        double tx = 0.0, ty = 0.0, th = 0.0, tw = 0.0, tl = 0.0;
        const bool ok_box = read_oriented_box(box, tx, ty, th, tw, tl);
        Py_DECREF(box);
        if (!ok_box) { Py_DECREF(fast_seq); return nullptr; }
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(th) ||
            !std::isfinite(tw) || !std::isfinite(tl)) [[unlikely]] {
            continue;
        }

        // Angle filter: ahead (< 30 deg) always kept; otherwise kept iff include_lateral && !(> 150 deg)
        const double rdx = tx - ra_x;
        const double rdy = ty - ra_y;
        const double rn2 = rdx * rdx + rdy * rdy;
        bool keep = false;
        if (rdx == 0.0 && rdy == 0.0) {
            keep = (include_lateral != 0);
        } else {
            double dot = 0.0;
            if (rn2 > 0.0 && std::isfinite(rn2)) [[likely]] {
                const double inv_rn = 1.0 / std::sqrt(rn2);
                dot = (ego_cos_ra * rdx + ego_sin_ra * rdy) * inv_rn;
            } else {
                // Safe scaled norm for subnormal (<1e-154) or huge (>1e154) displacements
                const double rn = std::hypot(rdx, rdy);
                if (rn > 0.0 && std::isfinite(rn)) {
                    dot = ego_cos_ra * (rdx / rn) + ego_sin_ra * (rdy / rn);
                } else {
                    const double m = std::fmax(std::fabs(rdx), std::fabs(rdy));
                    int e = 0;
                    std::frexp(m, &e);
                    const double sx = std::ldexp(rdx, -e);
                    const double sy = std::ldexp(rdy, -e);
                    const double sr = std::hypot(sx, sy);
                    dot = (sr > 0.0) ? (ego_cos_ra * (sx / sr) + ego_sin_ra * (sy / sr)) : 0.0;
                }
            }
            if (dot > kCos30) {
                keep = true;
            } else if (include_lateral && dot >= kCos150) {
                keep = true;
            }
        }
        if (!keep) continue;

        // Check collided_set only for angle-passing tracks when collided_set is non-empty!
        if (has_collided) {
            PyObject* meta = PyObject_GetAttr(obj, g_geos.str_metadata);
            if (!meta) { Py_DECREF(fast_seq); return nullptr; }
            PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
            Py_DECREF(meta);
            if (!tok) { Py_DECREF(fast_seq); return nullptr; }
            const int is_collided = PySet_Contains(collided_set, tok);
            Py_DECREF(tok);
            if (is_collided < 0) { Py_DECREF(fast_seq); return nullptr; }
            if (is_collided > 0) continue;
        }

        double tspd = 0.0;
        const bool is_ag = (agent_tp != nullptr && Py_TYPE(obj) == agent_tp) || (PyObject_IsInstance(obj, agent_cls) == 1);
        if (is_ag) {
            PyObject* vel = PyObject_GetAttr(obj, g_geos.str_velocity);
            if (!vel) { Py_DECREF(fast_seq); return nullptr; }
            double vx = 0.0, vy = 0.0;
            bool got_v = false;
#if defined(Py_T_OBJECT_EX)
            PyTypeObject* vtp = Py_TYPE(vel);
            if (s_vec_tp == nullptr) {
                auto probe_v = [&](PyObject* attr) noexcept -> Py_ssize_t {
                    PyObject* d = PyObject_GetAttr(reinterpret_cast<PyObject*>(vtp), attr);
                    if (!d) { PyErr_Clear(); return -1; }
                    Py_ssize_t off = -1;
                    if (Py_TYPE(d) == &PyMemberDescr_Type) {
                        const auto* md = reinterpret_cast<const PyMemberDescrObject*>(d);
                        if (md->d_member && md->d_member->type == Py_T_OBJECT_EX && md->d_member->flags == 0 && md->d_member->offset > 0) {
                            off = md->d_member->offset;
                        }
                    }
                    Py_DECREF(d);
                    return off;
                };
                const Py_ssize_t ox = probe_v(g_geos.str_ux);
                const Py_ssize_t oy = probe_v(g_geos.str_uy);
                if (ox > 0 && oy > 0) { s_vec_tp = vtp; s_vec_ox = ox; s_vec_oy = oy; }
            }
            if (vtp == s_vec_tp && s_vec_tp != nullptr) [[likely]] {
                PyObject* ovx = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(vel) + s_vec_ox);
                PyObject* ovy = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(vel) + s_vec_oy);
                if (ovx && ovy) [[likely]] {
                    vx = PyFloat_CheckExact(ovx) ? PyFloat_AS_DOUBLE(ovx) : PyFloat_AsDouble(ovx);
                    vy = PyFloat_CheckExact(ovy) ? PyFloat_AS_DOUBLE(ovy) : PyFloat_AsDouble(ovy);
                    Py_DECREF(vel);
                    if (PyErr_Occurred()) { Py_DECREF(fast_seq); return nullptr; }
                    got_v = true;
                }
            }
#endif
            if (!got_v) {
                PyObject* ovx = PyObject_GetAttr(vel, g_geos.str_ux);
                PyObject* ovy = PyObject_GetAttr(vel, g_geos.str_uy);
                Py_DECREF(vel);
                if (!ovx || !ovy) { Py_XDECREF(ovx); Py_XDECREF(ovy); Py_DECREF(fast_seq); return nullptr; }
                vx = PyFloat_AsDouble(ovx);
                vy = PyFloat_AsDouble(ovy);
                Py_DECREF(ovx); Py_DECREF(ovy);
                if (PyErr_Occurred()) { Py_DECREF(fast_seq); return nullptr; }
            }
            if (!std::isfinite(vx) || !std::isfinite(vy)) [[unlikely]] {
                continue;
            }
            tspd = std::hypot(vx, vy);
        }
        const double utx = std::cos(th), uty = std::sin(th);
        const double tdx = tspd * utx * time_step_size;
        const double tdy = tspd * uty * time_step_size;

        // Broadphase bounding-circle check on elongated horizon boxes
        const double t_el_cx = tx + half_hor * tdx;
        const double t_el_cy = ty + half_hor * tdy;
        const double t_el_hl = 0.5 * std::fabs(tl + std::hypot(tdx * n_hor, tdy * n_hor));
        const double hxt = 0.5 * std::fabs(tl), hyt = 0.5 * std::fabs(tw);
        const double r_el_sum = ego_el_r + std::hypot(t_el_hl, hyt) + 1e-6;
        const double d_el_x = ego_el_cx - t_el_cx;
        const double d_el_y = ego_el_cy - t_el_cy;
        const double r_el_sq = r_el_sum * r_el_sum;
        const double d_el_sq = d_el_x * d_el_x + d_el_y * d_el_y;
        if (std::isfinite(r_el_sq) && std::isfinite(d_el_sq)
                ? !(d_el_sq <= r_el_sq)
                : !(std::hypot(d_el_x, d_el_y) <= r_el_sum)) {
            continue;
        }
        // Elongated-box SAT prefilter (matches upstream _get_relevant_tracks)
        if (!obb_fast_intersects(ego_el_cx, ego_el_cy, uex, uey, ego_el_hl, hye, t_el_cx, t_el_cy, utx, uty, t_el_hl, hyt)) {
            continue;
        }

        // Discrete forward projection matching np.arange(time_step_size, time_horizon, time_step_size)
        const double r_step_sum = ego_r0 + std::hypot(hxt, hyt) + 1e-9;
        const double r_step_sq = r_step_sum * r_step_sum;
        for (Py_ssize_t k = 0; k < best_step_idx; ++k) {
            const double mul = static_cast<double>(k + 1);
            const double pex = ec_x + mul * ego_dx;
            const double pey = ec_y + mul * ego_dy;
            const double ptx = tx + mul * tdx;
            const double pty = ty + mul * tdy;
            const double dx = pex - ptx;
            const double dy = pey - pty;
            const double d_step_sq = dx * dx + dy * dy;
            if (std::isfinite(r_step_sq) && std::isfinite(d_step_sq)
                    ? !(d_step_sq <= r_step_sq)
                    : !(std::hypot(dx, dy) <= r_step_sum)) {
                continue;
            }
            if (obb_fast_intersects(pex, pey, uex, uey, hxe, hye, ptx, pty, utx, uty, hxt, hyt)) {
                best_step_idx = k;
                break;
            }
        }
        if (best_step_idx == 0) {
            break;
        }
    }

    Py_DECREF(fast_seq);
    if (best_step_idx >= n_steps) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(steps[best_step_idx]);
}


// ===========================================================================
// Precomputed 106-bit DD ExactPolylineIndex & float64 AlgoPolylineIndex
// ===========================================================================

struct ExactPolylineIndex {
    Py_ssize_t n{0};
    Py_ssize_t n_seg{0};
    double ox{0.0};
    double oy{0.0};
    bool all_finite{true};
    std::atomic<Py_ssize_t> last_hit_seg{0};

    std::vector<double> pts_xy;  // 2 * n interleaved (for non-finite fallback)
    std::vector<double> ax, ay, bx, by;
    std::vector<double> min_x, max_x, min_y, max_y;
    std::vector<double> seg_coord_max, seg_max;
    std::vector<uint8_t> normal_seg;

    std::vector<DD> rx, ry;
    std::vector<DD> dx, dy;
    std::vector<DD> seg_den, seg_len;
    std::vector<DD> cum_s;       // size n (n_seg + 1)
    std::vector<double> cum_hi;  // size n (for fast std::upper_bound)
};

ExactPolylineIndex* build_exact_polyline_index_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride) {
    auto* idx = new ExactPolylineIndex();
    if (k <= 0 || stride < 2) {
        return idx;
    }
    idx->n = k;
    idx->n_seg = (k >= 2) ? (k - 1) : 0;
    idx->pts_xy.resize(static_cast<size_t>(2 * k));
    idx->rx.resize(static_cast<size_t>(k), DD(0.0));
    idx->ry.resize(static_cast<size_t>(k), DD(0.0));
    idx->ox = pts[0];
    idx->oy = pts[1];
    idx->all_finite = std::isfinite(idx->ox) && std::isfinite(idx->oy);
    idx->pts_xy[0] = idx->ox;
    idx->pts_xy[1] = idx->oy;
    for (Py_ssize_t i = 1; i < k; ++i) {
        const double x = pts[stride * i];
        const double y = pts[stride * i + 1];
        idx->pts_xy[static_cast<size_t>(2 * i)] = x;
        idx->pts_xy[static_cast<size_t>(2 * i + 1)] = y;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            idx->all_finite = false;
        }
        idx->rx[static_cast<size_t>(i)] = dd_two_sum(x, -idx->ox);
        idx->ry[static_cast<size_t>(i)] = dd_two_sum(y, -idx->oy);
    }

    const size_t ns = static_cast<size_t>(idx->n_seg);
    idx->ax.resize(ns);
    idx->ay.resize(ns);
    idx->bx.resize(ns);
    idx->by.resize(ns);
    idx->min_x.resize(ns);
    idx->max_x.resize(ns);
    idx->min_y.resize(ns);
    idx->max_y.resize(ns);
    idx->seg_coord_max.resize(ns);
    idx->seg_max.resize(ns);
    idx->normal_seg.resize(ns, 0);
    idx->dx.resize(ns, DD(0.0));
    idx->dy.resize(ns, DD(0.0));
    idx->seg_den.resize(ns, DD(0.0));
    idx->seg_len.resize(ns, DD(0.0));
    idx->cum_s.resize(ns + 1, DD(0.0));
    idx->cum_hi.resize(ns + 1, 0.0);

    DD cum(0.0);
    for (size_t i = 0; i < ns; ++i) {
        const double x0 = idx->pts_xy[2 * i];
        const double y0 = idx->pts_xy[2 * i + 1];
        const double x1 = idx->pts_xy[2 * (i + 1)];
        const double y1 = idx->pts_xy[2 * (i + 1) + 1];
        idx->ax[i] = x0;
        idx->ay[i] = y0;
        idx->bx[i] = x1;
        idx->by[i] = y1;
        idx->min_x[i] = (x0 < x1) ? x0 : x1;
        idx->max_x[i] = (x0 < x1) ? x1 : x0;
        idx->min_y[i] = (y0 < y1) ? y0 : y1;
        idx->max_y[i] = (y0 < y1) ? y1 : y0;
        idx->seg_coord_max[i] = std::max({std::fabs(x0), std::fabs(x1), std::fabs(y0), std::fabs(y1), 1.0});
        idx->cum_s[i] = cum;
        idx->cum_hi[i] = cum.hi;

        if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1)) [[unlikely]] {
            const double len = std::hypot(x1 - x0, y1 - y0);
            idx->seg_len[i] = DD(len);
            cum = cum + DD(len);
            continue;
        }
        int extra_exp = 0;
        double sx0 = x0, sy0 = y0, sx1 = x1, sy1 = y1;
        if (!std::isfinite(x1 - x0) || !std::isfinite(y1 - y0)) [[unlikely]] {
            sx0 = std::ldexp(x0, -2);
            sy0 = std::ldexp(y0, -2);
            sx1 = std::ldexp(x1, -2);
            sy1 = std::ldexp(y1, -2);
            extra_exp = 2;
        }
        const DD abx = dd_two_sum(sx1, -sx0);
        const DD aby = dd_two_sum(sy1, -sy0);
        const double sm = std::max(std::fabs(abx.hi), std::fabs(aby.hi));
        idx->seg_max[i] = sm;
        if (extra_exp == 0) {
            idx->dx[i] = abx;
            idx->dy[i] = aby;
        } else {
            idx->dx[i] = dd_ldexp(abx, extra_exp);
            idx->dy[i] = dd_ldexp(aby, extra_exp);
        }
        DD len_dd(0.0);
        if (sm == 0.0) [[unlikely]] {
            len_dd = DD(0.0);
        } else if (extra_exp == 0 && sm > 1e-100 && sm < 1e100) [[likely]] {
            const DD den = abx * abx + aby * aby;
            idx->seg_den[i] = den;
            len_dd = dd_sqrt(den);
            idx->normal_seg[i] = 1;
        } else {
            int e_ab = 0;
            (void)std::frexp(sm, &e_ab);
            const DD sabx = dd_ldexp(abx, -e_ab);
            const DD saby = dd_ldexp(aby, -e_ab);
            len_dd = dd_ldexp(dd_sqrt(sabx * sabx + saby * saby), e_ab + extra_exp);
        }
        idx->seg_len[i] = len_dd;
        cum = cum + len_dd;
    }
    idx->cum_s[ns] = cum;
    idx->cum_hi[ns] = cum.hi;
    return idx;
}

void destroy_exact_polyline_index_raw(ExactPolylineIndex* idx) noexcept {
    delete idx;
}

static inline void eval_exact_polyline_segment(
    const ExactPolylineIndex& idx,
    size_t i,
    double qx,
    double qy,
    DD& d_dd,
    DD& off_dd) noexcept {
    const double ax = idx.ax[i];
    const double ay = idx.ay[i];
    const double bx = idx.bx[i];
    const double by = idx.by[i];
    const double qx_ax = qx - ax;
    const double qy_ay = qy - ay;
    const double qx_bx = qx - bx;
    const double qy_by = qy - by;

    if (idx.normal_seg[i] && std::isfinite(qx_ax) && std::isfinite(qy_ay) &&
        std::isfinite(qx_bx) && std::isfinite(qy_by)) [[likely]] {
        const DD apx = dd_two_sum(qx, -ax);
        const DD apy = dd_two_sum(qy, -ay);
        const double ap_max = std::max(std::fabs(apx.hi), std::fabs(apy.hi));
        if (ap_max == 0.0) {
            d_dd = DD(0.0);
            off_dd = DD(0.0);
            return;
        }
        if (ap_max > 1e-100 && ap_max < 1e100) [[likely]] {
            const DD abx = idx.dx[i];
            const DD aby = idx.dy[i];
            const DD den_dd = idx.seg_den[i];
            const DD len_dd = idx.seg_len[i];
            const DD dot_dd = apx * abx + apy * aby;
            if (dot_dd.hi < 0.0 || (dot_dd.hi == 0.0 && dot_dd.lo <= 0.0)) {
                d_dd = dd_hypot(apx, apy);
                off_dd = DD(0.0);
            } else if (!dd_lt(dot_dd, den_dd)) {
                const DD bpx = dd_two_sum(qx, -bx);
                const DD bpy = dd_two_sum(qy, -by);
                d_dd = dd_hypot(bpx, bpy);
                off_dd = len_dd;
            } else {
                const DD t_dd = dot_dd / den_dd;
                const DD dx_dd = apx - t_dd * abx;
                const DD dy_dd = apy - t_dd * aby;
                d_dd = dd_hypot(dx_dd, dy_dd);
                off_dd = dot_dd / len_dd;
            }
            return;
        }
    }

    // Extreme-scale / subnormal / overflow / zero-length segment exact path
    double sax = ax, say = ay, sbx = bx, sby = by, sqx = qx, sqy = qy;
    int extra_exp = 0;
    if (!std::isfinite(bx - ax) || !std::isfinite(by - ay) ||
        !std::isfinite(qx_ax) || !std::isfinite(qy_ay) ||
        !std::isfinite(qx_bx) || !std::isfinite(qy_by)) [[unlikely]] {
        sax = std::ldexp(ax, -2);
        say = std::ldexp(ay, -2);
        sbx = std::ldexp(bx, -2);
        sby = std::ldexp(by, -2);
        sqx = std::ldexp(qx, -2);
        sqy = std::ldexp(qy, -2);
        extra_exp = 2;
    }
    const DD abx = dd_two_sum(sbx, -sax);
    const DD aby = dd_two_sum(sby, -say);
    const DD apx = dd_two_sum(sqx, -sax);
    const DD apy = dd_two_sum(sqy, -say);
    const double seg_max = std::max(std::fabs(abx.hi), std::fabs(aby.hi));
    const double ap_max = std::max(std::fabs(apx.hi), std::fabs(apy.hi));
    if (seg_max == 0.0) [[unlikely]] {
        d_dd = dd_ldexp(dd_hypot(apx, apy), extra_exp);
        off_dd = DD(0.0);
        return;
    }
    int e_ab = 0;
    (void)std::frexp(seg_max, &e_ab);
    const DD sabx = dd_ldexp(abx, -e_ab);
    const DD saby = dd_ldexp(aby, -e_ab);
    const DD den_dd = sabx * sabx + saby * saby;
    const DD slen_dd = dd_sqrt(den_dd);
    const DD len_dd = dd_ldexp(slen_dd, e_ab + extra_exp);
    if (ap_max == 0.0) {
        d_dd = DD(0.0);
        off_dd = DD(0.0);
        return;
    }
    int e_ap = 0;
    (void)std::frexp(ap_max, &e_ap);
    const DD sapx = dd_ldexp(apx, -e_ap);
    const DD sapy = dd_ldexp(apy, -e_ap);
    const DD dot_dd = sapx * sabx + sapy * saby;
    if (dot_dd.hi < 0.0 || (dot_dd.hi == 0.0 && dot_dd.lo <= 0.0)) {
        d_dd = dd_ldexp(dd_hypot(sapx, sapy), e_ap + extra_exp);
        off_dd = DD(0.0);
    } else {
        const DD q_dd = dot_dd / den_dd;
        int q_exp = 0;
        (void)std::frexp(q_dd.hi, &q_exp);
        const int e_diff = e_ap - e_ab;
        const int t_exp = q_exp + e_diff;
        bool clamp_one = false;
        if (t_exp > 2) {
            clamp_one = true;
        } else if (t_exp >= 0) {
            const DD t_dd = dd_ldexp(q_dd, e_diff);
            if (!dd_lt(t_dd, DD(1.0))) {
                clamp_one = true;
            }
        }
        if (clamp_one) {
            const DD bpx = dd_two_sum(sqx, -sbx);
            const DD bpy = dd_two_sum(sqy, -sby);
            d_dd = dd_ldexp(dd_hypot(bpx, bpy), extra_exp);
            off_dd = len_dd;
        } else {
            const DD dx_s = sapx - q_dd * sabx;
            const DD dy_s = sapy - q_dd * saby;
            d_dd = dd_ldexp(dd_hypot(dx_s, dy_s), e_ap + extra_exp);
            off_dd = dd_ldexp(dot_dd / slen_dd, e_ap + extra_exp);
        }
    }
}

double exact_polyline_index_project_raw(ExactPolylineIndex* idx, double px, double py) noexcept {
    if (std::isnan(px) || std::isnan(py)) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!idx || idx->n < 2) [[unlikely]] {
        return 0.0;
    }
    if (!idx->all_finite || !std::isfinite(px) || !std::isfinite(py)) [[unlikely]] {
        return polyline_project_point_exact_strided_raw(idx->pts_xy.data(), idx->n, 2, px, py);
    }

    const size_t ns = static_cast<size_t>(idx->n_seg);
    const double q_abs_max = std::max({std::fabs(px), std::fabs(py), 1.0});
    const double* min_x = idx->min_x.data();
    const double* max_x = idx->max_x.data();
    const double* min_y = idx->min_y.data();
    const double* max_y = idx->max_y.data();
    const double* seg_cmax = idx->seg_coord_max.data();
    const uint8_t* norm_seg = idx->normal_seg.data();

    // Warm-start best_d from last_hit_seg so AABB pruning rejects ~99% of segments in O(1) float compares.
    // Exact tie-breaking (earlier index wins) guarantees 0-bit identical results to linear scan.
    const Py_ssize_t hint = idx->last_hit_seg.load(std::memory_order_relaxed);
    size_t seed = (hint >= 0 && static_cast<size_t>(hint) < ns)
        ? static_cast<size_t>(hint)
        : 0;
    DD best_d(0.0);
    DD seed_off(0.0);
    eval_exact_polyline_segment(*idx, seed, px, py, best_d, seed_off);
    DD best_s = idx->cum_s[seed] + seed_off;
    size_t best_idx = seed;

    for (size_t i = 0; i < ns; ++i) {
        if (i == seed) continue;
        if (norm_seg[i] && best_d.hi < 1e150) [[likely]] {
            const double dx_lb = (px < min_x[i]) ? (min_x[i] - px) : ((px > max_x[i]) ? (px - max_x[i]) : 0.0);
            const double dy_lb = (py < min_y[i]) ? (min_y[i] - py) : ((py > max_y[i]) ? (py - max_y[i]) : 0.0);
            const double coord_scale = (seg_cmax[i] > q_abs_max) ? seg_cmax[i] : q_abs_max;
            const double thresh = best_d.hi * (1.0 + 1e-11) + 8.0 * 2.220446049250313e-16 * coord_scale;
            if (dx_lb > thresh || dy_lb > thresh) [[likely]] {
                continue;
            }
        }
        DD d_dd(0.0);
        DD off_dd(0.0);
        eval_exact_polyline_segment(*idx, i, px, py, d_dd, off_dd);
        if (dd_lt(d_dd, best_d) || (d_dd.hi == best_d.hi && d_dd.lo == best_d.lo && i < best_idx)) {
            best_d = d_dd;
            best_s = idx->cum_s[i] + off_dd;
            best_idx = i;
        }
    }
    idx->last_hit_seg.store(static_cast<Py_ssize_t>(best_idx), std::memory_order_relaxed);
    return best_s.hi;
}

double exact_polyline_index_length_raw(const ExactPolylineIndex* idx) noexcept {
    if (!idx || idx->cum_s.empty()) return 0.0;
    return idx->cum_s.back().hi;
}

static inline void interp_local_dd_raw(
    const ExactPolylineIndex& idx, const DD& s, DD& out_lx, DD& out_ly) noexcept {
    if (idx.n <= 0 || s.hi < 0.0 || (s.hi == 0.0 && s.lo <= 0.0)) {
        out_lx = DD(0.0);
        out_ly = DD(0.0);
        return;
    }
    const DD& total = idx.cum_s.back();
    if (!dd_lt(s, total)) {
        out_lx = idx.rx.back();
        out_ly = idx.ry.back();
        return;
    }
    const size_t ns = static_cast<size_t>(idx.n_seg);
    const auto it = std::upper_bound(idx.cum_hi.begin(), idx.cum_hi.end(), s.hi);
    size_t i = (it == idx.cum_hi.begin()) ? 0 : static_cast<size_t>((it - idx.cum_hi.begin()) - 1);
    if (i >= ns) i = ns - 1;
    while (i > 0 && dd_lt(s, idx.cum_s[i])) {
        --i;
    }
    while (i + 1 < ns && !dd_lt(s, idx.cum_s[i + 1])) {
        ++i;
    }
    const DD& slen = idx.seg_len[i];
    if (slen.hi <= 0.0) {
        out_lx = idx.rx[i];
        out_ly = idx.ry[i];
        return;
    }
    const DD rem = s - idx.cum_s[i];
    DD t = rem / slen;
    if (t.hi < 0.0 || (t.hi == 0.0 && t.lo < 0.0)) {
        t = DD(0.0);
    } else if (t.hi > 1.0 || (t.hi == 1.0 && t.lo > 0.0)) {
        t = DD(1.0);
    }
    out_lx = idx.rx[i] + t * idx.dx[i];
    out_ly = idx.ry[i] + t * idx.dy[i];
}

void exact_polyline_index_nearest_pose_raw(
    ExactPolylineIndex* idx, double px, double py, double dh,
    double& out_x, double& out_y, double& out_heading) noexcept {
    if (!idx || idx->n < 2) {
        out_x = std::numeric_limits<double>::quiet_NaN();
        out_y = std::numeric_limits<double>::quiet_NaN();
        out_heading = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const double arc_length = exact_polyline_index_project_raw(idx, px, py);
    if (!std::isfinite(arc_length)) {
        out_x = std::numeric_limits<double>::quiet_NaN();
        out_y = std::numeric_limits<double>::quiet_NaN();
        out_heading = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const DD& total = idx->cum_s.back();
    DD s1(0.0), p1x(0.0), p1y(0.0);
    if (arc_length >= total.hi) {
        s1 = total;
        p1x = idx->rx.back();
        p1y = idx->ry.back();
    } else if (arc_length <= 0.0) {
        s1 = DD(0.0);
        p1x = DD(0.0);
        p1y = DD(0.0);
    } else {
        s1 = DD(arc_length);
        interp_local_dd_raw(*idx, s1, p1x, p1y);
    }
    out_x = (DD(idx->ox) + p1x).hi;
    out_y = (DD(idx->oy) + p1y).hi;

    DD p2x(0.0), p2y(0.0);
    interp_local_dd_raw(*idx, s1 + DD(dh), p2x, p2y);
    DD vx = p2x - p1x;
    DD vy = p2y - p1y;
    if (vx.hi == 0.0 && vy.hi == 0.0) {
        interp_local_dd_raw(*idx, s1 - DD(dh), p2x, p2y);
        vx = p1x - p2x;
        vy = p1y - p2y;
    }
    out_heading = std::atan2(vy.hi, vx.hi);
}

double exact_polyline_index_curvature_raw(
    const ExactPolylineIndex* idx, double arc_length, double d) noexcept {
    if (!idx || idx->n < 2) return 0.0;
    const DD& total = idx->cum_s.back();
    const double two_d = 2.0 * d;
    DD s1(0.0), s2(0.0), s3(0.0);
    if (total.hi < two_d || (total.hi == two_d && total.lo < 0.0)) {
        s1 = DD(0.0);
        s2 = DD(0.5 * total.hi, 0.5 * total.lo);
        s3 = total;
    } else if (arc_length - d < 0.0) {
        s1 = DD(0.0);
        s2 = DD(d);
        s3 = DD(two_d);
    } else if (dd_lt(total, DD(arc_length) + DD(d))) {
        s1 = total - DD(two_d);
        s2 = total - DD(d);
        s3 = total;
    } else {
        s1 = DD(arc_length) - DD(d);
        s2 = DD(arc_length);
        s3 = DD(arc_length) + DD(d);
    }
    DD p1x(0.0), p1y(0.0), p2x(0.0), p2y(0.0), p3x(0.0), p3y(0.0);
    interp_local_dd_raw(*idx, s1, p1x, p1y);
    interp_local_dd_raw(*idx, s2, p2x, p2y);
    interp_local_dd_raw(*idx, s3, p3x, p3y);
    const DD v12x = p2x - p1x;
    const DD v12y = p2y - p1y;
    const DD v23x = p3x - p2x;
    const DD v23y = p3y - p2y;
    const DD v13x = p3x - p1x;
    const DD v13y = p3y - p1y;
    const DD cross = v12x * v13y - v12y * v13x;
    const DD cross2 = cross * cross;
    if (4.0 * cross2.hi < 1e-6) {
        return 0.0;
    }
    const DD a = dd_hypot(v12x, v12y);
    const DD b = dd_hypot(v23x, v23y);
    const DD c = dd_hypot(v13x, v13y);
    const DD den = (a * b) * c;
    if (std::fabs(den.hi) <= 1e-8) {
        return 0.0;
    }
    const DD num(2.0 * cross.hi, 2.0 * cross.lo);
    return (num / den).hi;
}

// Fast float64 precomputed polyline index for algo_exact
// (public _fast primitive shared with downstream benchmarks such as interPlanX goal_reached).
struct AlgoPolylineIndex {
    Py_ssize_t n{0};
    Py_ssize_t n_seg{0};
    bool all_finite{true};
    bool all_normal{true};
    std::atomic<Py_ssize_t> last_hit_seg{0};
    std::vector<double> ax, ay, bx, by, dx, dy, len2, seg_len, cum_s;
    std::vector<double> min_x, max_x, min_y, max_y, seg_coord_max;
    std::vector<uint8_t> seg_finite;
};

AlgoPolylineIndex* build_algo_polyline_index_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride) {
    auto* idx = new AlgoPolylineIndex();
    if (k < 2 || stride < 2) {
        idx->n = k;
        return idx;
    }
    idx->n = k;
    idx->n_seg = k - 1;
    const size_t ns = static_cast<size_t>(k - 1);
    idx->ax.resize(ns);
    idx->ay.resize(ns);
    idx->bx.resize(ns);
    idx->by.resize(ns);
    idx->dx.resize(ns);
    idx->dy.resize(ns);
    idx->len2.resize(ns);
    idx->seg_len.resize(ns);
    idx->cum_s.resize(ns + 1);
    idx->min_x.resize(ns);
    idx->max_x.resize(ns);
    idx->min_y.resize(ns);
    idx->max_y.resize(ns);
    idx->seg_coord_max.resize(ns);
    idx->seg_finite.resize(ns, 0);
    double cum = 0.0;
    const double inf = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < ns; ++i) {
        const double x0 = pts[stride * static_cast<Py_ssize_t>(i)];
        const double y0 = pts[stride * static_cast<Py_ssize_t>(i) + 1];
        const double x1 = pts[stride * static_cast<Py_ssize_t>(i + 1)];
        const double y1 = pts[stride * static_cast<Py_ssize_t>(i + 1) + 1];
        const bool fin = std::isfinite(x0) && std::isfinite(y0) && std::isfinite(x1) && std::isfinite(y1);
        const double dxi = x1 - x0;
        const double dyi = y1 - y0;
        const double l2 = dxi * dxi + dyi * dyi;
        const double sl = std::hypot(dxi, dyi);
        const double cmax = fin
            ? std::max({std::fabs(x0), std::fabs(x1), std::fabs(y0), std::fabs(y1), 1.0})
            : inf;
        // Require l2 >= 1e-280 (symmetric with cmax < 1e140, 28 orders above DBL_MIN)
        // so subnormal-square segments (e.g. scale ~ 1e-160, l2 ~ 1e-318) route to the
        // scale-safe frexp/ldexp path instead of losing mantissa bits in dot / l2.
        const bool norm = fin && cmax < 1e140 && std::isfinite(dxi) && std::isfinite(dyi) &&
                          std::isfinite(l2) && (sl == 0.0 || l2 >= 1e-280);
        if (!fin) {
            idx->all_finite = false;
            idx->all_normal = false;
        } else if (!norm) {
            idx->all_normal = false;
        }
        idx->ax[i] = x0;
        idx->ay[i] = y0;
        idx->bx[i] = x1;
        idx->by[i] = y1;
        idx->dx[i] = dxi;
        idx->dy[i] = dyi;
        idx->len2[i] = l2;
        idx->seg_len[i] = sl;
        idx->cum_s[i] = cum;
        idx->seg_coord_max[i] = cmax;
        idx->seg_finite[i] = fin ? 1 : 0;
        if (fin) {
            idx->min_x[i] = (x0 < x1) ? x0 : x1;
            idx->max_x[i] = (x0 < x1) ? x1 : x0;
            idx->min_y[i] = (y0 < y1) ? y0 : y1;
            idx->max_y[i] = (y0 < y1) ? y1 : y0;
        } else {
            idx->min_x[i] = -inf;
            idx->max_x[i] = inf;
            idx->min_y[i] = -inf;
            idx->max_y[i] = inf;
        }
        cum += sl;
        if (!std::isfinite(cum)) {
            idx->all_finite = false;
            idx->all_normal = false;
        }
    }
    idx->cum_s[ns] = cum;
    return idx;
}

void destroy_algo_polyline_index_raw(AlgoPolylineIndex* idx) noexcept {
    delete idx;
}

static inline void eval_algo_polyline_segment(
    const AlgoPolylineIndex& idx, size_t i, double px, double py,
    double& out_d2, double& out_off) noexcept {
    const double apx = px - idx.ax[i];
    const double apy = py - idx.ay[i];
    const double l2 = idx.len2[i];
    if (l2 <= 0.0 || !std::isfinite(l2)) [[unlikely]] {
        out_d2 = apx * apx + apy * apy;
        out_off = 0.0;
        return;
    }
    const double dxi = idx.dx[i];
    const double dyi = idx.dy[i];
    const double dot = apx * dxi + apy * dyi;
    if (dot <= 0.0) {
        out_d2 = apx * apx + apy * apy;
        out_off = 0.0;
    } else if (dot >= l2) {
        const double bpx = apx - dxi;
        const double bpy = apy - dyi;
        out_d2 = bpx * bpx + bpy * bpy;
        out_off = idx.seg_len[i];
    } else {
        const double t = dot / l2;
        const double rx = apx - t * dxi;
        const double ry = apy - t * dyi;
        out_d2 = rx * rx + ry * ry;
        out_off = t * idx.seg_len[i];
    }
}

static inline void eval_algo_polyline_segment_safe(
    const AlgoPolylineIndex& idx, size_t i, double px, double py,
    double& out_d, double& out_off) noexcept {
    double x0 = idx.ax[i], y0 = idx.ay[i];
    double x1 = idx.bx[i], y1 = idx.by[i];
    double qx = px, qy = py;
    int extra_exp = 0;
    if (!std::isfinite(x1 - x0) || !std::isfinite(y1 - y0) ||
        !std::isfinite(qx - x0) || !std::isfinite(qy - y0) ||
        !std::isfinite(qx - x1) || !std::isfinite(qy - y1)) {
        x0 = std::ldexp(x0, -2);
        y0 = std::ldexp(y0, -2);
        x1 = std::ldexp(x1, -2);
        y1 = std::ldexp(y1, -2);
        qx = std::ldexp(qx, -2);
        qy = std::ldexp(qy, -2);
        extra_exp = 2;
    }
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    const double apx = qx - x0;
    const double apy = qy - y0;
    const double seg_max = std::max(std::fabs(dx), std::fabs(dy));
    if (seg_max == 0.0) {
        out_d = std::ldexp(std::hypot(apx, apy), extra_exp);
        out_off = 0.0;
        return;
    }
    int e_ab = 0;
    (void)std::frexp(seg_max, &e_ab);
    const double sdx = std::ldexp(dx, -e_ab);
    const double sdy = std::ldexp(dy, -e_ab);
    const double sl2 = sdx * sdx + sdy * sdy;
    const double sl = std::sqrt(sl2);

    const double ap_max = std::max(std::fabs(apx), std::fabs(apy));
    if (ap_max == 0.0) {
        out_d = 0.0;
        out_off = 0.0;
        return;
    }
    int e_ap = 0;
    (void)std::frexp(ap_max, &e_ap);
    const double sapx = std::ldexp(apx, -e_ap);
    const double sapy = std::ldexp(apy, -e_ap);
    const double sdot = sapx * sdx + sapy * sdy;
    if (sdot <= 0.0) {
        out_d = std::ldexp(std::hypot(apx, apy), extra_exp);
        out_off = 0.0;
        return;
    }
    const double q = sdot / sl2;
    const double t = std::ldexp(q, e_ap - e_ab);
    if (t >= 1.0) {
        out_d = std::ldexp(std::hypot(qx - x1, qy - y1), extra_exp);
        out_off = std::ldexp(sl, e_ab + extra_exp);
        return;
    }
    const double rx = sapx - q * sdx;
    const double ry = sapy - q * sdy;
    out_d = std::ldexp(std::hypot(rx, ry), e_ap + extra_exp);
    out_off = std::ldexp(sdot / sl, e_ap + extra_exp);
}

double algo_polyline_index_project_raw(AlgoPolylineIndex* idx, double px, double py) noexcept {
    if (std::isnan(px) || std::isnan(py)) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!idx || idx->n_seg <= 0) [[unlikely]] {
        return 0.0;
    }
    const size_t ns = static_cast<size_t>(idx->n_seg);
    const double q_abs_max = std::max({std::fabs(px), std::fabs(py), 1.0});

    // Unpruned scale-safe linear fallback for non-finite vertices/queries or extreme scales (>= 1e140 / subnormal).
    if (!idx->all_finite || !idx->all_normal || !std::isfinite(px) || !std::isfinite(py) ||
        q_abs_max >= 1e140) [[unlikely]] {
        if (!std::isfinite(px) || !std::isfinite(py)) {
            return 0.0;
        }
        double best_d = std::numeric_limits<double>::infinity();
        double best_s = 0.0;
        size_t best_idx = 0;
        bool found = false;
        for (size_t i = 0; i < ns; ++i) {
            if (!idx->seg_finite[i]) continue;
            double d = 0.0;
            double off = 0.0;
            eval_algo_polyline_segment_safe(*idx, i, px, py, d, off);
            if (!found || d < best_d || (d == best_d && i < best_idx)) {
                best_d = d;
                best_s = idx->cum_s[i] + off;
                best_idx = i;
                found = true;
            }
        }
        if (found) {
            idx->last_hit_seg.store(static_cast<Py_ssize_t>(best_idx), std::memory_order_relaxed);
        }
        return best_s;
    }

    const double* min_x = idx->min_x.data();
    const double* max_x = idx->max_x.data();
    const double* min_y = idx->min_y.data();
    const double* max_y = idx->max_y.data();
    const double* seg_cmax = idx->seg_coord_max.data();

    const Py_ssize_t hint = idx->last_hit_seg.load(std::memory_order_relaxed);
    size_t seed = (hint >= 0 && static_cast<size_t>(hint) < ns)
        ? static_cast<size_t>(hint)
        : 0;
    double best_d2 = 0.0;
    double seed_off = 0.0;
    eval_algo_polyline_segment(*idx, seed, px, py, best_d2, seed_off);
    double best_d = std::sqrt(best_d2);
    double best_s = idx->cum_s[seed] + seed_off;
    size_t best_idx = seed;

    for (size_t i = 0; i < ns; ++i) {
        if (i == seed) continue;
        const double dx_lb = (px < min_x[i]) ? (min_x[i] - px) : ((px > max_x[i]) ? (px - max_x[i]) : 0.0);
        const double dy_lb = (py < min_y[i]) ? (min_y[i] - py) : ((py > max_y[i]) ? (py - max_y[i]) : 0.0);
        const double coord_scale = (seg_cmax[i] > q_abs_max) ? seg_cmax[i] : q_abs_max;
        const double thresh = best_d * (1.0 + 1e-11) + 8.0 * 2.220446049250313e-16 * coord_scale;
        if (dx_lb > thresh || dy_lb > thresh) [[likely]] {
            continue;
        }
        double d2 = 0.0;
        double off = 0.0;
        eval_algo_polyline_segment(*idx, i, px, py, d2, off);
        if (d2 < best_d2 || (d2 == best_d2 && i < best_idx)) {
            best_d2 = d2;
            best_d = std::sqrt(best_d2);
            best_s = idx->cum_s[i] + off;
            best_idx = i;
        }
    }
    idx->last_hit_seg.store(static_cast<Py_ssize_t>(best_idx), std::memory_order_relaxed);
    return best_s;
}

void algo_polyline_index_interpolate_xy_raw(
    const AlgoPolylineIndex* idx, double arc_length, double& out_x, double& out_y) noexcept {
    if (!idx || idx->n_seg <= 0) [[unlikely]] {
        out_x = std::numeric_limits<double>::quiet_NaN();
        out_y = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    const size_t ns = static_cast<size_t>(idx->n_seg);
    const double total_len = idx->cum_s[ns];
    if (std::isnan(arc_length)) [[unlikely]] {
        out_x = std::numeric_limits<double>::quiet_NaN();
        out_y = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    if (arc_length < 0.0) {
        arc_length = total_len + arc_length;
    }
    if (arc_length <= 0.0) {
        out_x = idx->ax[0];
        out_y = idx->ay[0];
        return;
    }
    if (arc_length >= total_len) {
        out_x = idx->bx[ns - 1];
        out_y = idx->by[ns - 1];
        return;
    }
    auto it = std::upper_bound(idx->cum_s.begin(), idx->cum_s.end(), arc_length);
    size_t seg = (it == idx->cum_s.begin()) ? 0 : static_cast<size_t>((it - idx->cum_s.begin()) - 1);
    if (seg >= ns) seg = ns - 1;
    const double sl = idx->seg_len[seg];
    if (sl <= 0.0) {
        out_x = idx->ax[seg];
        out_y = idx->ay[seg];
        return;
    }
    double t = (arc_length - idx->cum_s[seg]) / sl;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    out_x = idx->ax[seg] + t * idx->dx[seg];
    out_y = idx->ay[seg] + t * idx->dy[seg];
}

void algo_polyline_index_nearest_pose_raw(
    AlgoPolylineIndex* idx, double px, double py, double dh,
    double& out_x, double& out_y, double& out_heading) noexcept {
    const double s = algo_polyline_index_project_raw(idx, px, py);
    if (!std::isfinite(s) || !idx || idx->n_seg <= 0) [[unlikely]] {
        out_x = out_y = out_heading = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0;
    algo_polyline_index_interpolate_xy_raw(idx, s, x1, y1);
    algo_polyline_index_interpolate_xy_raw(idx, s + dh, x2, y2);
    if (x1 == x2 && y1 == y2) {
        algo_polyline_index_interpolate_xy_raw(idx, s - dh, x2, y2);
        out_heading = std::atan2(y1 - y2, x1 - x2);
    } else {
        out_heading = std::atan2(y2 - y1, x2 - x1);
    }
    out_x = x1;
    out_y = y1;
}


}  // namespace nuplan_fast
