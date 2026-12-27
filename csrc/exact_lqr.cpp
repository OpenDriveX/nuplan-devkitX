// Exact 106-bit DoubleDouble O(M) banded LQR profile solvers & exact ZOH lateral LQR (C++20).
#include "exact_lqr.hpp"

namespace nuplan_fast {

namespace {

[[nodiscard]] inline double interp_1d_sorted(
    std::span<const double> xs, std::span<const double> ys, double q) noexcept {
    const size_t n = xs.size();
    if (n <= 1 || q <= xs.front()) [[unlikely]] {
        return ys.front();
    }
    if (q >= xs.back()) [[unlikely]] {
        return ys.back();
    }
    const auto it = std::ranges::upper_bound(xs, q);
    const size_t hi = static_cast<size_t>(std::distance(xs.begin(), it));
    const size_t lo = hi - 1;
    const double x0 = xs[lo], x1 = xs[hi];
    const double y0 = ys[lo], y1 = ys[hi];
    const double dx = x1 - x0;
    if (dx == 0.0) [[unlikely]] {
        return y0;
    }
    const double t = (q - x0) / dx;
    return (t <= 0.5) ? (y0 + t * (y1 - y0)) : (y1 - (1.0 - t) * (y1 - y0));
}

inline void dd_givens(const DD& a, const DD& b, DD& c, DD& s, DD& r) noexcept {
    if (b.hi == 0.0 && b.lo == 0.0) {
        c = DD(1.0);
        s = DD(0.0);
        r = a;
        return;
    }
    if (a.hi == 0.0 && a.lo == 0.0) {
        const bool neg = (b.hi < 0.0) || (b.hi == 0.0 && b.lo < 0.0);
        c = DD(0.0);
        s = DD(neg ? -1.0 : 1.0);
        r = neg ? -b : b;
        return;
    }
    const double sc = std::max(std::fabs(a.hi), std::fabs(b.hi));
    int exp = 0;
    if (sc > 1e140 || (sc > 0.0 && sc < 1e-140)) [[unlikely]] {
        (void)std::frexp(sc, &exp);
    }
    const DD as = exp ? dd_ldexp(a, -exp) : a;
    const DD bs = exp ? dd_ldexp(b, -exp) : b;
    const DD rs = dd_sqrt(as * as + bs * bs);
    c = as / rs;
    s = bs / rs;
    r = exp ? dd_ldexp(rs, exp) : rs;
}

// 106-bit DD orthogonal Givens QR for stacked banded velocity least-squares (never squares kappa(A)!).
void solve_vel_accel_qr_dd(
    const DD* d_vals,
    Py_ssize_t m,
    double dt,
    double jerk_penalty,
    std::vector<DD>& v_sol) noexcept {
    const size_t n = static_cast<size_t>(m);
    const DD ddt(dt);
    const DD alpha = dd_sqrt(DD(jerk_penalty)) / ddt;
    const DD neg2a = alpha * DD(-2.0);
    thread_local std::vector<DD> r0, r1, r2, rhs;
    r0.assign(n, DD(0.0));
    r1.assign(n, DD(0.0));
    r2.assign(n, DD(0.0));
    rhs.assign(n, DD(0.0));
    for (Py_ssize_t k = 0; k < m - 2; ++k) {
        r0[k] = alpha;
        r1[k] = neg2a;
        r2[k] = alpha;
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        DD w0 = ddt;
        DD w1(0.0), w2(0.0);
        DD wy = d_vals[i];
        for (Py_ssize_t j = i; j < m; ++j) {
            if (w0.hi == 0.0 && w0.lo == 0.0) {
                w0 = w1;
                w1 = w2;
                w2 = DD(0.0);
                continue;
            }
            DD c{}, s{}, rn{};
            dd_givens(r0[j], w0, c, s, rn);
            r0[j] = rn;
            DD nw1(0.0), nw2(0.0);
            if (j + 1 < m) {
                const DD nr1 = c * r1[j] + s * w1;
                nw1 = c * w1 - s * r1[j];
                r1[j] = nr1;
            }
            if (j + 2 < m) {
                const DD nr2 = c * r2[j] + s * w2;
                nw2 = c * w2 - s * r2[j];
                r2[j] = nr2;
            }
            const DD ny = c * rhs[j] + s * wy;
            wy = c * wy - s * rhs[j];
            rhs[j] = ny;
            w0 = nw1;
            w1 = nw2;
            w2 = DD(0.0);
        }
    }
    v_sol.resize(n);
    for (Py_ssize_t i = m - 1; i >= 0; --i) {
        DD acc = rhs[i];
        if (i + 1 < m) acc = acc - r1[i] * v_sol[i + 1];
        if (i + 2 < m) acc = acc - r2[i] * v_sol[i + 2];
        v_sol[i] = acc / r0[i];
    }
}

// 106-bit DD orthogonal Givens QR for stacked tridiagonal curvature least-squares (never squares kappa(A)!).
bool solve_curv_rate_qr_dd(
    const double* dhdg,
    const double* vel,
    Py_ssize_t m,
    double dt,
    double crp,
    double icp,
    std::vector<DD>& k_sol) noexcept {
    const size_t n = static_cast<size_t>(m);
    const DD ddt(dt);
    const DD alpha1 = dd_sqrt(DD(crp)) / ddt;
    const DD neg_a1 = -alpha1;
    thread_local std::vector<DD> r0, r1, rhs;
    r0.assign(n, DD(0.0));
    r1.assign(n, DD(0.0));
    rhs.assign(n, DD(0.0));
    for (Py_ssize_t k = 0; k < m - 1; ++k) {
        r0[k] = alpha1;
        r1[k] = neg_a1;
    }
    auto stream_entry = [&](Py_ssize_t col, const DD& val, const DD& yval) noexcept {
        DD w0 = val;
        DD w1(0.0);
        DD wy = yval;
        for (Py_ssize_t j = col; j < m; ++j) {
            if (w0.hi == 0.0 && w0.lo == 0.0) {
                w0 = w1;
                w1 = DD(0.0);
                continue;
            }
            DD c{}, s{}, rn{};
            dd_givens(r0[j], w0, c, s, rn);
            r0[j] = rn;
            DD nw1(0.0);
            if (j + 1 < m) {
                const DD nr1 = c * r1[j] + s * w1;
                nw1 = c * w1 - s * r1[j];
                r1[j] = nr1;
            }
            const DD ny = c * rhs[j] + s * wy;
            wy = c * wy - s * rhs[j];
            rhs[j] = ny;
            w0 = nw1;
            w1 = DD(0.0);
        }
    };
    if (icp > 0.0) {
        stream_entry(0, dd_sqrt(DD(icp)), DD(0.0));
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        const DD vdt = DD(vel[i]) * ddt;
        stream_entry(i, vdt, DD(dhdg[i]));
    }
    k_sol.resize(n);
    for (Py_ssize_t i = m - 1; i >= 0; --i) {
        if (r0[i].hi == 0.0 && r0[i].lo == 0.0) {
            return false;
        }
        DD acc = rhs[i];
        if (i + 1 < m) acc = acc - r1[i] * k_sol[i + 1];
        k_sol[i] = acc / r0[i];
    }
    return true;
}

}  // namespace

void solve_vel_accel_exact_dd(
    const double* dxy,
    const double* hdg,
    Py_ssize_t m,
    double dt,
    double jerk_penalty,
    double* out_vel,
    double* out_accel) noexcept {
    if (m <= 0) {
        return;
    }
    const DD ddt(dt);
    if (m == 1) {
        DD s, c;
        dd_sincos(hdg[0], s, c);
        const DD d0 = DD(dxy[0]) * c + DD(dxy[1]) * s;
        out_vel[0] = (d0 / ddt).hi;
        return;
    }
    if (m == 2) {
        DD v[2];
        for (Py_ssize_t k = 0; k < 2; ++k) {
            DD s, c;
            dd_sincos(hdg[k], s, c);
            const DD dk = DD(dxy[2 * k]) * c + DD(dxy[2 * k + 1]) * s;
            v[k] = dk / ddt;
            out_vel[k] = v[k].hi;
        }
        if (out_accel) {
            out_accel[0] = ((v[1] - v[0]) / ddt).hi;
        }
        return;
    }

    // Overflow/underflow-proof scaled L2 norm helper for certified a posteriori residual bounds.
    auto scaled_l2_norm = [](const double* r, Py_ssize_t count) noexcept -> double {
        double r_max = 0.0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            const double ar = std::fabs(r[i]);
            if (!std::isfinite(ar)) [[unlikely]] {
                return std::numeric_limits<double>::infinity();
            }
            if (ar > r_max) r_max = ar;
        }
        if (r_max == 0.0) {
            return 0.0;
        }
        const double inv_rmax = 1.0 / r_max;
        double sum_sq = 0.0;
        for (Py_ssize_t i = 0; i < count; ++i) {
            const double s = r[i] * inv_rmax;
            sum_sq += s * s;
        }
        return r_max * std::sqrt(sum_sq);
    };

    // Fast float64 O(M) pentadiagonal LDLT with exact 106-bit DD RHS (eliminating trig error for
    // arbitrary non-zero headings) + 1-step mixed-precision iterative refinement + unconditional
    // O(M) scaled DD residual certificate: ||v1 - v||_2 <= ||b - A v1||_2 / dt^2.
    thread_local std::vector<DD> d_vals;
    const size_t n = static_cast<size_t>(m);
    d_vals.resize(n);
    bool have_d_vals = false;

    const double dt2_f = dt * dt;
    const double w_f = jerk_penalty / dt2_f;
    if (dt >= 1e-2 && dt <= 1e50 && jerk_penalty >= 0.0 && std::isfinite(w_f) && std::isfinite(dt2_f) &&
        dt2_f > 0.0 && w_f <= 4.0 * dt2_f) [[likely]] {
        thread_local std::vector<double> fp_diag, fl1, fl2, fy_fwd, fv_sol, fr, fcorr;
        thread_local std::vector<DD> b_dd, fv_dd;
        fp_diag.resize(n);
        fl1.resize(n);
        fl2.resize(n);
        fy_fwd.resize(n);
        fv_sol.resize(n);
        fr.resize(n);
        fcorr.resize(n);
        b_dd.resize(n);
        fv_dd.resize(n);
        const double w_neg2 = -2.0 * w_f;
        const double w_neg4 = -4.0 * w_f;
        const double w4 = 4.0 * w_f;
        const double w5 = 5.0 * w_f;
        const double w6 = 6.0 * w_f;
        double min_p = std::numeric_limits<double>::infinity();
        double max_p = 0.0;
        bool ok_f64 = true;
        Py_ssize_t computed_d = 0;
        double prev_hi = std::numeric_limits<double>::quiet_NaN();
        DD prev_s(0.0), prev_c(1.0);
        for (Py_ssize_t i = 0; i < m; ++i) {
            const double hi = hdg[i];
            if (!std::isfinite(hi)) [[unlikely]] {
                ok_f64 = false;
                break;
            }
            double diag = dt2_f;
            if (m == 3) {
                diag += (i == 1 ? w4 : w_f);
            } else if (m == 4) {
                diag += ((i == 0 || i == 3) ? w_f : w5);
            } else {
                if (i == 0 || i == m - 1) diag += w_f;
                else if (i == 1 || i == m - 2) diag += w5;
                else diag += w6;
            }
            double pi = diag;
            if (i >= 1) pi -= fl1[i - 1] * fl1[i - 1] * fp_diag[i - 1];
            if (i >= 2) pi -= fl2[i - 2] * fl2[i - 2] * fp_diag[i - 2];
            if (!(pi > 0.0) || !std::isfinite(pi)) [[unlikely]] {
                ok_f64 = false;
                break;
            }
            fp_diag[i] = pi;
            if (pi < min_p) min_p = pi;
            if (pi > max_p) max_p = pi;
            const double inv_pi = 1.0 / pi;
            if (i + 1 < m) {
                double t1 = (i == 0 || i == m - 2) ? w_neg2 : w_neg4;
                if (i >= 1) t1 -= fl1[i - 1] * fl2[i - 1] * fp_diag[i - 1];
                fl1[i] = t1 * inv_pi;
            }
            if (i + 2 < m) {
                fl2[i] = w_f * inv_pi;
            }
            const double dx_i = dxy[2 * i];
            const double dy_i = dxy[2 * i + 1];
            DD di_dd;
            if (hi == 0.0) {
                di_dd = DD(dx_i);
            } else {
                if (hi != prev_hi) {
                    dd_sincos(hi, prev_s, prev_c);
                    prev_hi = hi;
                }
                di_dd = DD(dx_i) * prev_c + DD(dy_i) * prev_s;
            }
            d_vals[i] = di_dd;
            computed_d = i + 1;
            const DD bi_dd = ddt * di_dd;
            b_dd[i] = bi_dd;
            if (!std::isfinite(bi_dd.hi) || !std::isfinite(bi_dd.lo)) [[unlikely]] {
                ok_f64 = false;
                break;
            }
            double yi = bi_dd.hi;
            if (i >= 1) yi -= fl1[i - 1] * fy_fwd[i - 1];
            if (i >= 2) yi -= fl2[i - 2] * fy_fwd[i - 2];
            fy_fwd[i] = yi;
        }
        have_d_vals = (computed_d == m);
        if (ok_f64 && max_p <= 10.0 * min_p) [[likely]] {
            const double inv_dt = 1.0 / dt;
            for (Py_ssize_t i = m - 1; i >= 0; --i) {
                double vi = fy_fwd[i] / fp_diag[i];
                if (i + 1 < m) vi -= fl1[i] * fv_sol[i + 1];
                if (i + 2 < m) vi -= fl2[i] * fv_sol[i + 2];
                if (!std::isfinite(vi)) [[unlikely]] {
                    ok_f64 = false;
                    break;
                }
                fv_sol[i] = vi;
            }
            if (ok_f64) [[likely]] {
                // Step 1: exact O(M) 106-bit DD residual r0 = b_dd - A*v0, then 1-step mixed-precision
                // iterative refinement reusing float64 LDLT factors -> ~28-30 digits of precision.
                const DD dd_dt2 = dd_two_prod(dt, dt);
                const DD dd_w = DD(jerk_penalty) / dd_dt2;
                DD q_im2(0.0), q_im1(0.0);
                for (Py_ssize_t i = 0; i < m; ++i) {
                    DD q_i(0.0);
                    if (i + 2 < m) {
                        const DD d2 = (DD(fv_sol[i]) - DD(2.0 * fv_sol[i + 1])) + DD(fv_sol[i + 2]);
                        q_i = dd_w * d2;
                    }
                    const DD pen = (q_i - (q_im1 + q_im1)) + q_im2;
                    const DD av_i = dd_dt2 * DD(fv_sol[i]) + pen;
                    const DD r_i = b_dd[i] - av_i;
                    fr[i] = r_i.hi;
                    q_im2 = q_im1;
                    q_im1 = q_i;
                }
                for (Py_ssize_t i = 0; i < m; ++i) {
                    double yi = fr[i];
                    if (i >= 1) yi -= fl1[i - 1] * fr[i - 1];
                    if (i >= 2) yi -= fl2[i - 2] * fr[i - 2];
                    fr[i] = yi;
                }
                for (Py_ssize_t i = m - 1; i >= 0; --i) {
                    double ci = fr[i] / fp_diag[i];
                    if (i + 1 < m) ci -= fl1[i] * fcorr[i + 1];
                    if (i + 2 < m) ci -= fl2[i] * fcorr[i + 2];
                    if (!std::isfinite(ci)) [[unlikely]] {
                        ok_f64 = false;
                        break;
                    }
                    fcorr[i] = ci;
                    fv_dd[i] = dd_two_sum(fv_sol[i], ci);
                }
                // Step 2: certify refined 106-bit solution v1 = v0 + corr via scaled DD residual norm.
                double r1_norm = std::numeric_limits<double>::infinity();
                if (ok_f64) {
                    q_im2 = DD(0.0);
                    q_im1 = DD(0.0);
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        DD q_i(0.0);
                        if (i + 2 < m) {
                            const DD d2 = (fv_dd[i] - (fv_dd[i + 1] + fv_dd[i + 1])) + fv_dd[i + 2];
                            q_i = dd_w * d2;
                        }
                        const DD pen = (q_i - (q_im1 + q_im1)) + q_im2;
                        const DD av_i = dd_dt2 * fv_dd[i] + pen;
                        const DD r_i = b_dd[i] - av_i;
                        fr[i] = r_i.hi;
                        q_im2 = q_im1;
                        q_im1 = q_i;
                    }
                    r1_norm = scaled_l2_norm(fr.data(), m);
                }
                const double err_v = 1.5 * r1_norm / dt2_f;
                if (!std::isfinite(err_v)) [[unlikely]] {
                    ok_f64 = false;
                }
                if (ok_f64) {
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        const double av = std::fabs(fv_dd[i].hi);
                        const double v_tol = std::max(5e-13 * av, 1e-24);
                        if (err_v > v_tol) [[unlikely]] {
                            ok_f64 = false;
                            break;
                        }
                    }
                }
                if (ok_f64 && out_accel) {
                    const double err_a = 2.0 * err_v * inv_dt;
                    for (Py_ssize_t i = 0; i < m - 1; ++i) {
                        const double ai = ((fv_dd[i + 1] - fv_dd[i]) / ddt).hi;
                        const double aa = std::fabs(ai);
                        const double a_tol = std::max(5e-13 * aa, 1e-22);
                        if (!std::isfinite(ai) || !std::isfinite(err_a) || err_a > a_tol) [[unlikely]] {
                            ok_f64 = false;
                            break;
                        }
                        out_accel[i] = ai;
                    }
                }
                if (ok_f64) [[likely]] {
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        out_vel[i] = fv_dd[i].hi;
                    }
                    return;
                }
            }
        }
    }

    // Fallback: 106-bit DoubleDouble solver for ill-conditioned / extreme-penalty cases.
    // Pentadiagonal SPD system in v = (v_0, ..., v_{m-1}):
    //   (dt^2 I + (jerk_penalty / dt^2) D2^T D2) v = dt * d
    // where (D2 v)_k = v_{k+2} - 2 v_{k+1} + v_k for k = 0..m-3.
    thread_local std::vector<DD> p_diag, l1, l2, y_fwd, v_sol;
    p_diag.resize(n);
    l1.resize(n);
    l2.resize(n);
    y_fwd.resize(n);
    v_sol.resize(n);

    const DD dt2 = ddt * ddt;
    const DD w = DD(jerk_penalty) / dt2;
    const bool likely_ill_cond = (jerk_penalty > 0.0) && (w.hi > 1e10 * dt2.hi);
    if (likely_ill_cond) [[unlikely]] {
        if (!have_d_vals) {
            for (Py_ssize_t i = 0; i < m; ++i) {
                DD s, c;
                dd_sincos(hdg[i], s, c);
                d_vals[i] = DD(dxy[2 * i]) * c + DD(dxy[2 * i + 1]) * s;
            }
        }
        solve_vel_accel_qr_dd(d_vals.data(), m, dt, jerk_penalty, v_sol);
        for (Py_ssize_t i = 0; i < m; ++i) {
            out_vel[i] = v_sol[i].hi;
        }
        if (out_accel) {
            for (Py_ssize_t i = 0; i < m - 1; ++i) {
                out_accel[i] = ((v_sol[i + 1] - v_sol[i]) / ddt).hi;
            }
        }
        return;
    }

    const DD w_neg2 = w * DD(-2.0);
    const DD w_neg4 = w * DD(-4.0);
    const DD w5 = w * DD(5.0);
    const DD w6 = w * DD(6.0);
    const DD w4 = w * DD(4.0);

    // LDL^T factorization (bandwidth 2) + forward solve L y = b in a single pass.
    double min_p = std::numeric_limits<double>::infinity();
    double max_p = 0.0;
    for (Py_ssize_t i = 0; i < m; ++i) {
        DD diag = dt2;
        if (m == 3) {
            diag = diag + (i == 1 ? w4 : w);
        } else if (m == 4) {
            diag = diag + ((i == 0 || i == 3) ? w : w5);
        } else {
            if (i == 0 || i == m - 1) {
                diag = diag + w;
            } else if (i == 1 || i == m - 2) {
                diag = diag + w5;
            } else {
                diag = diag + w6;
            }
        }
        DD pi = diag;
        if (i >= 1) {
            pi = pi - (l1[i - 1] * l1[i - 1]) * p_diag[i - 1];
        }
        if (i >= 2) {
            pi = pi - (l2[i - 2] * l2[i - 2]) * p_diag[i - 2];
        }
        p_diag[i] = pi;
        if (pi.hi < min_p) min_p = pi.hi;
        if (pi.hi > max_p) max_p = pi.hi;

        if (i + 1 < m) {
            const DD ei = (i == 0 || i == m - 2) ? w_neg2 : w_neg4;
            DD t1 = ei;
            if (i >= 1) {
                t1 = t1 - (l1[i - 1] * l2[i - 1]) * p_diag[i - 1];
            }
            l1[i] = t1 / pi;
        }
        if (i + 2 < m) {
            l2[i] = w / pi;
        }

        if (!have_d_vals) {
            DD s, c;
            dd_sincos(hdg[i], s, c);
            d_vals[i] = DD(dxy[2 * i]) * c + DD(dxy[2 * i + 1]) * s;
        }
        const DD bi = ddt * d_vals[i];
        DD yi = bi;
        if (i >= 1) {
            yi = yi - l1[i - 1] * y_fwd[i - 1];
        }
        if (i >= 2) {
            yi = yi - l2[i - 2] * y_fwd[i - 2];
        }
        y_fwd[i] = yi;
    }

    if (jerk_penalty > 0.0 && (!(min_p > 0.0) || max_p > 1e10 * min_p)) [[unlikely]] {
        solve_vel_accel_qr_dd(d_vals.data(), m, dt, jerk_penalty, v_sol);
    } else {
        // Backward solve L^T v = D^{-1} y.
        for (Py_ssize_t i = m - 1; i >= 0; --i) {
            DD vi = y_fwd[i] / p_diag[i];
            if (i + 1 < m) {
                vi = vi - l1[i] * v_sol[i + 1];
            }
            if (i + 2 < m) {
                vi = vi - l2[i] * v_sol[i + 2];
            }
            v_sol[i] = vi;
        }
    }

    for (Py_ssize_t i = 0; i < m; ++i) {
        out_vel[i] = v_sol[i].hi;
    }
    if (out_accel) {
        for (Py_ssize_t i = 0; i < m - 1; ++i) {
            out_accel[i] = ((v_sol[i + 1] - v_sol[i]) / ddt).hi;
        }
    }
}

void solve_curv_rate_exact_dd(
    const double* dhdg,
    const double* vel,
    Py_ssize_t m,
    double dt,
    double curv_rate_penalty,
    double init_curv_penalty,
    double* out_curv,
    double* out_curv_rate,
    bool* out_zero_denom) noexcept {
    if (out_zero_denom) *out_zero_denom = false;
    if (m <= 0) {
        return;
    }
    const DD ddt(dt);
    if (m == 1) {
        const DD vdt = DD(vel[0]) * ddt;
        const DD denom = vdt * vdt + DD(init_curv_penalty);
        if (denom.hi == 0.0 && denom.lo == 0.0) {
            if (out_zero_denom) *out_zero_denom = true;
            out_curv[0] = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        const DD k0 = (vdt * DD(dhdg[0])) / denom;
        out_curv[0] = k0.hi;
        return;
    }

    // Fast float64 O(M) tridiagonal LDLT + 1-step mixed-precision iterative refinement certified by
    // an overflow/underflow-proof scaled O(M) 106-bit DD residual bound:
    //   ||k1 - k||_2 <= ||b - A k1||_2 / min_i((v_i dt)^2).
    const double dt2_f = dt * dt;
    const double w_f = curv_rate_penalty / dt2_f;
    if (dt >= 1e-50 && dt <= 1e50 && curv_rate_penalty >= 0.0 && init_curv_penalty >= 0.0 &&
        std::isfinite(w_f) && std::isfinite(dt2_f) && dt2_f > 0.0) [[likely]] {
        thread_local std::vector<double> fp_diag, fl1, fy_fwd, fk_sol, fr, fcorr;
        thread_local std::vector<DD> vdt_dd_arr, b_dd_arr, fk_dd;
        const size_t n = static_cast<size_t>(m);
        fp_diag.resize(n);
        fl1.resize(n);
        fy_fwd.resize(n);
        fk_sol.resize(n);
        fr.resize(n);
        fcorr.resize(n);
        vdt_dd_arr.resize(n);
        b_dd_arr.resize(n);
        fk_dd.resize(n);
        const double w2 = 2.0 * w_f;
        const double neg_w = -w_f;
        double min_p = std::numeric_limits<double>::infinity();
        double max_p = 0.0;
        double s_min = std::numeric_limits<double>::infinity();
        double s_max = 0.0;
        bool ok_f64 = true;
        for (Py_ssize_t i = 0; i < m; ++i) {
            const double vdt = vel[i] * dt;
            const double vdt2 = vdt * vdt;
            if (!(vdt2 > 0.0) || !std::isfinite(vdt2)) [[unlikely]] {
                ok_f64 = false;
                break;
            }
            if (vdt2 < s_min) s_min = vdt2;
            if (vdt2 > s_max) s_max = vdt2;
            double diag = vdt2 + ((i == 0 || i == m - 1) ? w_f : w2);
            if (i == 0) diag += init_curv_penalty;
            double pi = diag;
            if (i >= 1) pi -= fl1[i - 1] * neg_w;
            if (!(pi > 0.0) || !std::isfinite(pi)) [[unlikely]] {
                ok_f64 = false;
                break;
            }
            fp_diag[i] = pi;
            if (pi < min_p) min_p = pi;
            if (pi > max_p) max_p = pi;
            if (i + 1 < m) fl1[i] = neg_w / pi;
            double yi = vdt * dhdg[i];
            if (i >= 1) yi -= fl1[i - 1] * fy_fwd[i - 1];
            fy_fwd[i] = yi;
        }
        if (ok_f64 && max_p <= 10.0 * min_p && s_min >= 1e-100 && s_max <= 1e100 && w_f <= 4.0 * s_min) [[likely]] {
            const double inv_dt = 1.0 / dt;
            const double k_last = fy_fwd[m - 1] / fp_diag[m - 1];
            if (!std::isfinite(k_last)) [[unlikely]] {
                ok_f64 = false;
            }
            fk_sol[m - 1] = k_last;
            if (ok_f64) {
                for (Py_ssize_t i = m - 2; i >= 0; --i) {
                    const double ki = (fy_fwd[i] / fp_diag[i]) - fl1[i] * fk_sol[i + 1];
                    if (!std::isfinite(ki)) [[unlikely]] {
                        ok_f64 = false;
                        break;
                    }
                    fk_sol[i] = ki;
                }
            }
            if (ok_f64) [[likely]] {
                // Step 1: exact O(M) 106-bit DD residual r0 = b - A*k0, then 1-step mixed-precision
                // iterative refinement reusing float64 tridiagonal LDLT factors -> ~28-30 digits.
                const DD dd_dt2 = dd_two_prod(dt, dt);
                const DD dd_w = DD(curv_rate_penalty) / dd_dt2;
                DD q_prev(0.0);
                for (Py_ssize_t i = 0; i < m; ++i) {
                    DD q_cur(0.0);
                    if (i + 1 < m) {
                        q_cur = dd_w * (DD(fk_sol[i + 1]) - DD(fk_sol[i]));
                    }
                    const DD vdt_dd = dd_two_prod(vel[i], dt);
                    const DD vdt2_dd = vdt_dd * vdt_dd;
                    const DD b_i = vdt_dd * DD(dhdg[i]);
                    vdt_dd_arr[i] = vdt2_dd;
                    b_dd_arr[i] = b_i;
                    DD ak_i = vdt2_dd * DD(fk_sol[i]) + (q_prev - q_cur);
                    if (i == 0 && init_curv_penalty != 0.0) {
                        ak_i = ak_i + dd_two_prod(init_curv_penalty, fk_sol[0]);
                    }
                    const DD r_i = b_i - ak_i;
                    fr[i] = r_i.hi;
                    q_prev = q_cur;
                }
                for (Py_ssize_t i = 1; i < m; ++i) {
                    fr[i] -= fl1[i - 1] * fr[i - 1];
                }
                const double c_last = fr[m - 1] / fp_diag[m - 1];
                if (!std::isfinite(c_last)) [[unlikely]] {
                    ok_f64 = false;
                } else {
                    fcorr[m - 1] = c_last;
                    fk_dd[m - 1] = dd_two_sum(fk_sol[m - 1], c_last);
                    for (Py_ssize_t i = m - 2; i >= 0; --i) {
                        const double ci = (fr[i] / fp_diag[i]) - fl1[i] * fcorr[i + 1];
                        if (!std::isfinite(ci)) [[unlikely]] {
                            ok_f64 = false;
                            break;
                        }
                        fcorr[i] = ci;
                        fk_dd[i] = dd_two_sum(fk_sol[i], ci);
                    }
                }
                // Step 2: certify refined 106-bit solution k1 = k0 + corr via scaled DD residual norm.
                double r1_norm = std::numeric_limits<double>::infinity();
                if (ok_f64) {
                    q_prev = DD(0.0);
                    double r_max = 0.0;
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        DD q_cur(0.0);
                        if (i + 1 < m) {
                            q_cur = dd_w * (fk_dd[i + 1] - fk_dd[i]);
                        }
                        DD ak_i = vdt_dd_arr[i] * fk_dd[i] + (q_prev - q_cur);
                        if (i == 0 && init_curv_penalty != 0.0) {
                            ak_i = ak_i + DD(init_curv_penalty) * fk_dd[0];
                        }
                        const DD r_i = b_dd_arr[i] - ak_i;
                        const double ar = std::fabs(r_i.hi);
                        if (!std::isfinite(ar)) [[unlikely]] {
                            r_max = std::numeric_limits<double>::infinity();
                            break;
                        }
                        fr[i] = r_i.hi;
                        if (ar > r_max) r_max = ar;
                        q_prev = q_cur;
                    }
                    if (r_max == 0.0) {
                        r1_norm = 0.0;
                    } else if (std::isfinite(r_max)) {
                        const double inv_rmax = 1.0 / r_max;
                        double sum_sq = 0.0;
                        for (Py_ssize_t i = 0; i < m; ++i) {
                            const double s = fr[i] * inv_rmax;
                            sum_sq += s * s;
                        }
                        r1_norm = r_max * std::sqrt(sum_sq);
                    }
                }
                const double err_k = 1.5 * r1_norm / s_min;
                if (!std::isfinite(err_k)) [[unlikely]] {
                    ok_f64 = false;
                }
                if (ok_f64) {
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        const double ak = std::fabs(fk_dd[i].hi);
                        const double k_tol = std::max(5e-13 * ak, 1e-24);
                        if (err_k > k_tol) [[unlikely]] {
                            ok_f64 = false;
                            break;
                        }
                    }
                }
                if (ok_f64 && out_curv_rate) {
                    const double err_cr = 2.0 * err_k * inv_dt;
                    for (Py_ssize_t i = 0; i < m - 1; ++i) {
                        const double cr = ((fk_dd[i + 1] - fk_dd[i]) / ddt).hi;
                        const double acr = std::fabs(cr);
                        const double cr_tol = std::max(5e-13 * acr, 1e-22);
                        if (!std::isfinite(cr) || !std::isfinite(err_cr) || err_cr > cr_tol) [[unlikely]] {
                            ok_f64 = false;
                            break;
                        }
                        out_curv_rate[i] = cr;
                    }
                }
                if (ok_f64) [[likely]] {
                    for (Py_ssize_t i = 0; i < m; ++i) {
                        out_curv[i] = fk_dd[i].hi;
                    }
                    return;
                }
            }
        }
    }

    thread_local std::vector<DD> p_diag, l1, y_fwd, k_sol;
    const size_t n = static_cast<size_t>(m);
    p_diag.resize(n);
    l1.resize(n);
    y_fwd.resize(n);
    k_sol.resize(n);

    const DD dt2 = ddt * ddt;
    const DD w = DD(curv_rate_penalty) / dt2;
    const DD w2 = w + w;
    const DD neg_w = -w;
    const DD d_icp(init_curv_penalty);

    double min_p = std::numeric_limits<double>::infinity();
    double max_p = 0.0;
    bool singular = false;
    for (Py_ssize_t i = 0; i < m; ++i) {
        const DD vdt = DD(vel[i]) * ddt;
        DD diag = vdt * vdt + ((i == 0 || i == m - 1) ? w : w2);
        if (i == 0) {
            diag = diag + d_icp;
        }
        DD pi = diag;
        if (i >= 1) {
            pi = pi - l1[i - 1] * neg_w;
        }
        p_diag[i] = pi;
        if (pi.hi == 0.0 && pi.lo == 0.0) {
            singular = true;
            break;
        }
        if (pi.hi < min_p) min_p = pi.hi;
        if (pi.hi > max_p) max_p = pi.hi;
        if (i + 1 < m) {
            l1[i] = neg_w / pi;
        }
        DD yi = vdt * DD(dhdg[i]);
        if (i >= 1) {
            yi = yi - l1[i - 1] * y_fwd[i - 1];
        }
        y_fwd[i] = yi;
    }

    if (singular || !(min_p > 0.0) || (curv_rate_penalty >= 0.0 && init_curv_penalty >= 0.0 && max_p > 1e10 * min_p)) [[unlikely]] {
        if (curv_rate_penalty >= 0.0 && init_curv_penalty >= 0.0) {
            if (!solve_curv_rate_qr_dd(dhdg, vel, m, dt, curv_rate_penalty, init_curv_penalty, k_sol)) {
                if (out_zero_denom) *out_zero_denom = true;
                for (Py_ssize_t i = 0; i < m; ++i) out_curv[i] = std::numeric_limits<double>::quiet_NaN();
                if (out_curv_rate) {
                    for (Py_ssize_t i = 0; i < m - 1; ++i) out_curv_rate[i] = std::numeric_limits<double>::quiet_NaN();
                }
                return;
            }
        } else if (singular) {
            if (out_zero_denom) *out_zero_denom = true;
            for (Py_ssize_t i = 0; i < m; ++i) out_curv[i] = std::numeric_limits<double>::quiet_NaN();
            if (out_curv_rate) {
                for (Py_ssize_t i = 0; i < m - 1; ++i) out_curv_rate[i] = std::numeric_limits<double>::quiet_NaN();
            }
            return;
        } else {
            k_sol[m - 1] = y_fwd[m - 1] / p_diag[m - 1];
            for (Py_ssize_t i = m - 2; i >= 0; --i) {
                k_sol[i] = (y_fwd[i] / p_diag[i]) - l1[i] * k_sol[i + 1];
            }
        }
    } else {
        k_sol[m - 1] = y_fwd[m - 1] / p_diag[m - 1];
        for (Py_ssize_t i = m - 2; i >= 0; --i) {
            k_sol[i] = (y_fwd[i] / p_diag[i]) - l1[i] * k_sol[i + 1];
        }
    }

    for (Py_ssize_t i = 0; i < m; ++i) {
        out_curv[i] = k_sol[i].hi;
    }
    if (out_curv_rate) {
        for (Py_ssize_t i = 0; i < m - 1; ++i) {
            out_curv_rate[i] = ((k_sol[i + 1] - k_sol[i]) / ddt).hi;
        }
    }
}

namespace {

inline void propagate_lateral_zoh_dd(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    DD& b0,
    DD& b1,
    DD& b2,
    DD& e0,
    DD& e1,
    DD& e2) noexcept {
    // Exact 106-bit DoubleDouble ZOH propagation of nilpotent 3-state LTV lateral dynamics.
    // Eliminates steady-turn a02*steer_angle + g0 catastrophic cancellation and large-angle wrap drift.
    DD a01(0.0), a02(0.0), a12(0.0);
    b0 = DD(0.0); b1 = DD(0.0); b2 = DD(0.0);
    DD g0(0.0), g1(0.0);
    const DD ddt(dt);
    const DD inv_wb = DD(1.0) / DD(wheel_base);
    const DD half(0.5);
    const DD half_dt = ddt * half;
    const DD sixth_dt = ddt / DD(6.0);

    for (Py_ssize_t k = 0; k < horizon; ++k) {
        const DD v(vel_profile[k]);
        const DD kap(curv_profile[k]);
        const DD vdt = v * ddt;
        const DD vdt_l = vdt * inv_wb;
        const DD p02 = half * vdt * vdt_l;

        a02 = a02 + vdt * a12 + p02;
        a01 = a01 + vdt;
        a12 = a12 + vdt_l;

        b0 = b0 + vdt * b1 + p02 * b2 + (vdt * vdt_l) * sixth_dt;
        b1 = b1 + vdt_l * b2 + vdt_l * half_dt;
        b2 = b2 + ddt;

        const DD dg1 = -(vdt * kap);
        g0 = g0 + vdt * g1 + half * vdt * dg1;
        g1 = g1 + dg1;
    }

    const DD d_lat(lat_err);
    const DD d_hdg(hdg_err);
    const DD d_sa(steer_angle);
    e0 = d_lat + a01 * d_hdg + (a02 * d_sa + g0);
    e1 = principal_value_exact_dd(d_hdg + (a12 * d_sa + g1));
    e2 = principal_value_exact_dd(d_sa);
}

}  // namespace

double solve_lateral_lqr_exact_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    double q0,
    double q1,
    double q2,
    double r_lat,
    bool* out_zero_denom) noexcept {
    // Fast float64 ZOH path certified by end-to-end forward error propagation through all 3 stages
    // (recurrence -> e0/e1 -> numer/denom -> -(numer/denom)), preventing multiplicative guard bypasses.
    if (horizon > 0 && horizon <= 64 && dt >= 1e-100 && dt <= 1e100 && wheel_base >= 1e-100 && wheel_base <= 1e100 &&
        std::fabs(hdg_err) < 10.0 && std::fabs(steer_angle) < 2.0 &&
        std::isfinite(lat_err) && std::isfinite(hdg_err) && std::isfinite(steer_angle) &&
        q0 >= 0.0 && q1 >= 0.0 && q2 >= 0.0 && r_lat >= 0.0) [[likely]] {
        constexpr double kU = 1.1102230246251565e-16;  // 2^-53
        double a01 = 0.0, a02 = 0.0, a12 = 0.0;
        double a01_abs = 0.0, a02_abs = 0.0, a12_abs = 0.0;
        double b0 = 0.0, b1 = 0.0, b2 = 0.0;
        double b0_abs = 0.0, b1_abs = 0.0;
        double g0 = 0.0, g1 = 0.0;
        double g0_abs = 0.0, g1_abs = 0.0;
        const double inv_wb = 1.0 / wheel_base;
        const double half_dt = 0.5 * dt;
        const double sixth_dt = dt * (1.0 / 6.0);
        for (Py_ssize_t k = 0; k < horizon; ++k) {
            const double vdt = vel_profile[k] * dt;
            const double kap = curv_profile[k];
            const double vdt_l = vdt * inv_wb;
            const double p02 = 0.5 * vdt * vdt_l;
            const double avdt = std::fabs(vdt);
            const double avdt_l = std::fabs(vdt_l);
            const double ap02 = std::fabs(p02);
            a02 += vdt * a12 + p02;
            a02_abs += avdt * a12_abs + ap02;
            a01 += vdt;
            a01_abs += avdt;
            a12 += vdt_l;
            a12_abs += avdt_l;
            b0 += vdt * b1 + p02 * b2 + (vdt * vdt_l) * sixth_dt;
            b0_abs += avdt * b1_abs + ap02 * b2 + (avdt * avdt_l) * sixth_dt;
            b1 += vdt_l * b2 + vdt_l * half_dt;
            b1_abs += avdt_l * b2 + avdt_l * half_dt;
            b2 += dt;
            const double dg1 = -vdt * kap;
            const double dg0_1 = vdt * g1;
            const double dg0_2 = 0.5 * vdt * dg1;
            g0 += dg0_1 + dg0_2;
            g0_abs += avdt * g1_abs + std::fabs(dg0_2);
            g1 += dg1;
            g1_abs += std::fabs(dg1);
        }
        const double h_fac = static_cast<double>(horizon + 2);
        const double err_a01 = 2.0 * h_fac * kU * a01_abs;
        const double err_a12 = 2.0 * h_fac * kU * a12_abs;
        const double err_a02 = 3.0 * h_fac * kU * a02_abs;
        const double err_b2 = 2.0 * h_fac * kU * b2;
        const double err_b1 = 3.0 * h_fac * kU * b1_abs;
        const double err_b0 = 4.0 * h_fac * kU * b0_abs;
        const double err_g1 = 2.0 * h_fac * kU * g1_abs;
        const double err_g0 = 4.0 * h_fac * kU * g0_abs;

        const double c0_a = a02 * steer_angle;
        const double c1_a = a12 * steer_angle;
        const double s0 = c0_a + g0;
        const double s1 = c1_a + g1;
        const double e0 = lat_err + a01 * hdg_err + s0;
        const double e1_raw = hdg_err + s1;
        const double err_e0 =
            err_a01 * std::fabs(hdg_err) + err_a02 * std::fabs(steer_angle) + err_g0 +
            4.0 * kU * (std::fabs(lat_err) + std::fabs(a01 * hdg_err) + std::fabs(c0_a) + std::fabs(g0));
        const double err_e1 =
            err_a12 * std::fabs(steer_angle) + err_g1 +
            4.0 * kU * (std::fabs(hdg_err) + std::fabs(c1_a) + std::fabs(g1));

        if (std::isfinite(err_e0) && std::isfinite(err_e1) && std::isfinite(err_b0) && std::isfinite(err_b1) &&
            std::fabs(e1_raw) + err_e1 < kPi - 1e-6) [[likely]] {
            // Both |e1_raw| < pi and |steer_angle| < 2 < pi are strictly inside (-pi, pi);
            // avoid calling principal_value_t whose fmod(x + pi, 2*pi) - pi quantizes tiny angles to ulp(pi).
            const double e1 = e1_raw;
            const double e2 = steer_angle;
            const double denom = b0 * b0 * q0 + b1 * b1 * q1 + b2 * b2 * q2 + r_lat;
            if (denom == 0.0) [[unlikely]] {
                if (out_zero_denom) *out_zero_denom = true;
                return std::numeric_limits<double>::quiet_NaN();
            }
            const double t0 = b0 * q0 * e0;
            const double t1 = b1 * q1 * e1;
            const double t2 = b2 * q2 * e2;
            const double numer = t0 + t1 + t2;
            const double err_numer =
                q0 * (err_b0 * std::fabs(e0) + std::fabs(b0) * err_e0 + err_b0 * err_e0) +
                q1 * (err_b1 * std::fabs(e1) + std::fabs(b1) * err_e1 + err_b1 * err_e1) +
                q2 * (err_b2 * std::fabs(e2)) +
                4.0 * kU * (std::fabs(t0) + std::fabs(t1) + std::fabs(t2));
            const double err_denom =
                q0 * (2.0 * std::fabs(b0) * err_b0 + err_b0 * err_b0) +
                q1 * (2.0 * std::fabs(b1) * err_b1 + err_b1 * err_b1) +
                q2 * (2.0 * std::fabs(b2) * err_b2 + err_b2 * err_b2) +
                4.0 * kU * denom;
            if (std::isfinite(numer) && std::isfinite(denom) && std::isfinite(err_numer) &&
                std::isfinite(err_denom) && err_denom < 0.01 * denom) [[likely]] {
                const double out = -(numer / denom);
                const double err_out =
                    (err_numer + std::fabs(out) * err_denom) / (denom - err_denom) + 2.0 * kU * std::fabs(out);
                const double aout = std::fabs(out);
                if (std::isfinite(out) && std::isfinite(err_out) && err_out <= 5e-13 * aout) [[likely]] {
                    return out;
                }
            }
        }
    }

    DD b0, b1, b2, e0, e1, e2;
    propagate_lateral_zoh_dd(
        lat_err, hdg_err, steer_angle, vel_profile, curv_profile,
        horizon, dt, wheel_base, b0, b1, b2, e0, e1, e2);

    const DD dq0(q0), dq1(q1), dq2(q2), dr(r_lat);
    const DD denom = b0 * b0 * dq0 + b1 * b1 * dq1 + b2 * b2 * dq2 + dr;
    const DD numer = b0 * dq0 * e0 + b1 * dq1 * e1 + b2 * dq2 * e2;
    if (denom.hi == 0.0 && denom.lo == 0.0) [[unlikely]] {
        if (out_zero_denom) *out_zero_denom = true;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (-(numer / denom)).hi;
}

double solve_lateral_lqr_algo_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    double q0,
    double q1,
    double q2,
    double r_lat,
    bool* out_zero_denom) noexcept {
    // Exact upstream discrete-time LTV lateral LQR:
    //   Phi_k = [[1, v*dt, 0], [0, 1, v*dt/wb], [0, 0, 1]], Gamma = [0, 0, dt]^T, d_k = [0, -v*k*dt, 0]^T.
    double a01 = 0.0, a02 = 0.0, a12 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    double g0 = 0.0, g1 = 0.0;
    const double inv_wb = 1.0 / wheel_base;
    for (Py_ssize_t k = 0; k < horizon; ++k) {
        const double vdt = vel_profile[k] * dt;
        const double vdt_l = vdt * inv_wb;
        a02 += vdt * a12;
        a01 += vdt;
        a12 += vdt_l;
        b0 += vdt * b1;
        b1 += vdt_l * b2;
        b2 += dt;
        g0 += vdt * g1;
        g1 -= vdt * curv_profile[k];
    }
    const double e0 = lat_err + a01 * hdg_err + a02 * steer_angle + g0;
    const double e1 = principal_value_t(hdg_err + a12 * steer_angle + g1);
    const double e2 = principal_value_t(steer_angle);
    const double denom = b0 * b0 * q0 + b1 * b1 * q1 + b2 * b2 * q2 + r_lat;
    if (denom == 0.0) [[unlikely]] {
        if (out_zero_denom) *out_zero_denom = true;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return -((b0 * q0 * e0 + b1 * q1 * e1 + b2 * q2 * e2) / denom);
}

double solve_lateral_lqr_algo_mat_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    const double* q,
    double r_lat,
    bool* out_zero_denom) noexcept {
    double a01 = 0.0, a02 = 0.0, a12 = 0.0;
    double b0 = 0.0, b1 = 0.0, b2 = 0.0;
    double g0 = 0.0, g1 = 0.0;
    const double inv_wb = 1.0 / wheel_base;
    for (Py_ssize_t k = 0; k < horizon; ++k) {
        const double vdt = vel_profile[k] * dt;
        const double vdt_l = vdt * inv_wb;
        a02 += vdt * a12;
        a01 += vdt;
        a12 += vdt_l;
        b0 += vdt * b1;
        b1 += vdt_l * b2;
        b2 += dt;
        g0 += vdt * g1;
        g1 -= vdt * curv_profile[k];
    }
    const double e0 = lat_err + a01 * hdg_err + a02 * steer_angle + g0;
    const double e1 = principal_value_t(hdg_err + a12 * steer_angle + g1);
    const double e2 = principal_value_t(steer_angle);
    const double qe0 = q[0] * e0 + q[1] * e1 + q[2] * e2;
    const double qe1 = q[3] * e0 + q[4] * e1 + q[5] * e2;
    const double qe2 = q[6] * e0 + q[7] * e1 + q[8] * e2;
    const double qb0 = q[0] * b0 + q[1] * b1 + q[2] * b2;
    const double qb1 = q[3] * b0 + q[4] * b1 + q[5] * b2;
    const double qb2 = q[6] * b0 + q[7] * b1 + q[8] * b2;
    const double denom = b0 * qb0 + b1 * qb1 + b2 * qb2 + r_lat;
    if (denom == 0.0) [[unlikely]] {
        if (out_zero_denom) *out_zero_denom = true;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return -((b0 * qe0 + b1 * qe1 + b2 * qe2) / denom);
}

double solve_lateral_lqr_exact_mat_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    const double* q,
    double r_lat,
    bool* out_zero_denom) noexcept {
    DD b0, b1, b2, e0, e1, e2;
    propagate_lateral_zoh_dd(
        lat_err, hdg_err, steer_angle, vel_profile, curv_profile,
        horizon, dt, wheel_base, b0, b1, b2, e0, e1, e2);

    const DD qe0 = DD(q[0]) * e0 + DD(q[1]) * e1 + DD(q[2]) * e2;
    const DD qe1 = DD(q[3]) * e0 + DD(q[4]) * e1 + DD(q[5]) * e2;
    const DD qe2 = DD(q[6]) * e0 + DD(q[7]) * e1 + DD(q[8]) * e2;
    const DD qb0 = DD(q[0]) * b0 + DD(q[1]) * b1 + DD(q[2]) * b2;
    const DD qb1 = DD(q[3]) * b0 + DD(q[4]) * b1 + DD(q[5]) * b2;
    const DD qb2 = DD(q[6]) * b0 + DD(q[7]) * b1 + DD(q[8]) * b2;
    const DD numer = b0 * qe0 + b1 * qe1 + b2 * qe2;
    const DD denom = b0 * qb0 + b1 * qb1 + b2 * qb2 + DD(r_lat);
    if (denom.hi == 0.0 && denom.lo == 0.0) [[unlikely]] {
        if (out_zero_denom) *out_zero_denom = true;
        return std::numeric_limits<double>::quiet_NaN();
    }
    return (-(numer / denom)).hi;
}

// fit_vel_accel_exact_c(xy_disp: f64[M,2], hdg: f64[M], dt: f64, jerk_penalty: f64, alloc_1d)
// -> (v0: float, accel: f64[M-1], vel: f64[M])
PyObject* py_fit_vel_accel_exact_c(PyObject* /*self*/, PyObject* args) {
    PyObject* dxy_obj = nullptr;
    PyObject* hdg_obj = nullptr;
    double dt = 0.0, jp = 0.0;
    PyObject* alloc_1d = nullptr;
    if (!PyArg_ParseTuple(args, "OOddO", &dxy_obj, &hdg_obj, &dt, &jp, &alloc_1d)) {
        return nullptr;
    }
    ScopedBuffer dxy_buf, hdg_buf;
    if (!dxy_buf.acquire(dxy_obj) || !hdg_buf.acquire(hdg_obj)) {
        return nullptr;
    }
    const Py_ssize_t m = hdg_buf.view.shape[0];
    if (dxy_buf.view.ndim != 2 || dxy_buf.view.shape[0] != m || dxy_buf.view.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "xy_displacements must have shape (M, 2)");
        return nullptr;
    }
    PyObject* vel_obj = PyObject_CallFunction(alloc_1d, "n", m);
    if (!vel_obj) return nullptr;
    PyObject* acc_obj = PyObject_CallFunction(alloc_1d, "n", m > 0 ? m - 1 : 0);
    if (!acc_obj) {
        Py_DECREF(vel_obj);
        return nullptr;
    }
    ScopedBuffer vel_buf, acc_buf;
    if (!vel_buf.acquire(vel_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !acc_buf.acquire(acc_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        Py_DECREF(vel_obj);
        Py_DECREF(acc_obj);
        return nullptr;
    }
    double* vel_ptr = static_cast<double*>(vel_buf.view.buf);
    double* acc_ptr = (m > 1) ? static_cast<double*>(acc_buf.view.buf) : nullptr;
    solve_vel_accel_exact_dd(
        static_cast<const double*>(dxy_buf.view.buf),
        static_cast<const double*>(hdg_buf.view.buf),
        m, dt, jp, vel_ptr, acc_ptr);
    const double v0 = (m > 0) ? vel_ptr[0] : 0.0;
    PyObject* res = Py_BuildValue("(dOO)", v0, acc_obj, vel_obj);
    Py_DECREF(vel_obj);
    Py_DECREF(acc_obj);
    return res;
}

// fit_curv_rate_exact_c(dhdg: f64[M], vel: f64[M], dt: f64, crp: f64, icp: f64, alloc_1d)
// -> (k0: float, curv_rate: f64[M-1], curv: f64[M])
PyObject* py_fit_curv_rate_exact_c(PyObject* /*self*/, PyObject* args) {
    PyObject* dhdg_obj = nullptr;
    PyObject* vel_obj = nullptr;
    double dt = 0.0, crp = 0.0, icp = 0.0;
    PyObject* alloc_1d = nullptr;
    if (!PyArg_ParseTuple(args, "OOdddO", &dhdg_obj, &vel_obj, &dt, &crp, &icp, &alloc_1d)) {
        return nullptr;
    }
    ScopedBuffer dhdg_buf, vel_buf;
    if (!dhdg_buf.acquire(dhdg_obj) || !vel_buf.acquire(vel_obj)) {
        return nullptr;
    }
    const Py_ssize_t m = dhdg_buf.view.shape[0];
    if (vel_buf.view.shape[0] != m) {
        PyErr_SetString(PyExc_ValueError, "velocity_profile length mismatch");
        return nullptr;
    }
    PyObject* curv_obj = PyObject_CallFunction(alloc_1d, "n", m);
    if (!curv_obj) return nullptr;
    PyObject* dk_obj = PyObject_CallFunction(alloc_1d, "n", m > 0 ? m - 1 : 0);
    if (!dk_obj) {
        Py_DECREF(curv_obj);
        return nullptr;
    }
    ScopedBuffer curv_buf, dk_buf;
    if (!curv_buf.acquire(curv_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !dk_buf.acquire(dk_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        Py_DECREF(curv_obj);
        Py_DECREF(dk_obj);
        return nullptr;
    }
    double* curv_ptr = static_cast<double*>(curv_buf.view.buf);
    double* dk_ptr = (m > 1) ? static_cast<double*>(dk_buf.view.buf) : nullptr;
    bool zero_denom = false;
    solve_curv_rate_exact_dd(
        static_cast<const double*>(dhdg_buf.view.buf),
        static_cast<const double*>(vel_buf.view.buf),
        m, dt, crp, icp, curv_ptr, dk_ptr, &zero_denom);
    if (zero_denom) [[unlikely]] {
        Py_DECREF(curv_obj);
        Py_DECREF(dk_obj);
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    const double k0 = (m > 0) ? curv_ptr[0] : 0.0;
    PyObject* res = Py_BuildValue("(dOO)", k0, dk_obj, curv_obj);
    Py_DECREF(curv_obj);
    Py_DECREF(dk_obj);
    return res;
}

// Fused end-to-end exact LQR tracker step for fast InterpolatedTrajectory:
// lqr_track_step_exact_c(
//   cur_t_us, ego_ra_x, ego_ra_y, ego_ra_h, ego_vx, ego_sa,
//   traj_times_us: int64[K], traj_linear: f64[K, 8], traj_headings: f64[K],
//   dt, horizon, wheel_base, q_lon, r_lon, q_lat0, q_lat1, q_lat2, r_lat,
//   jerk_penalty, curv_rate_penalty, init_curv_penalty, stop_gain, stop_vel
// ) -> (accel_cmd, steering_rate_cmd)
PyObject* py_lqr_track_step_exact_c(PyObject* /*self*/, PyObject* args) {
    long long cur_t_us = 0;
    double ego_x = 0.0, ego_y = 0.0, ego_h = 0.0, ego_v = 0.0, ego_sa = 0.0;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* hdgs_obj = nullptr;
    double dt = 0.0;
    Py_ssize_t horizon = 0;
    double wb = 0.0, q_lon = 0.0, r_lon = 0.0;
    double q0 = 0.0, q1 = 0.0, q2 = 0.0, r_lat = 0.0;
    double jp = 0.0, crp = 0.0, icp = 0.0, stop_gain = 0.0, stop_vel = 0.0;

    if (!PyArg_ParseTuple(
            args, "LdddddOOOdndddddddddddd",
            &cur_t_us, &ego_x, &ego_y, &ego_h, &ego_v, &ego_sa,
            &times_obj, &linear_obj, &hdgs_obj,
            &dt, &horizon, &wb, &q_lon, &r_lon, &q0, &q1, &q2, &r_lat,
            &jp, &crp, &icp, &stop_gain, &stop_vel)) {
        return nullptr;
    }

    if (horizon < 0) {
        PyErr_SetString(PyExc_ValueError, "horizon must be non-negative");
        return nullptr;
    }
    ScopedBuffer t_buf, lin_buf, h_buf;
    if (!t_buf.acquire(times_obj) || !lin_buf.acquire(linear_obj) || !h_buf.acquire(hdgs_obj)) {
        return nullptr;
    }
    if (t_buf.view.ndim != 1 || t_buf.view.itemsize != sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "times must be contiguous int64[K]");
        return nullptr;
    }
    const Py_ssize_t k_len = t_buf.view.shape[0];
    if (k_len < 2) {
        PyErr_SetString(PyExc_ValueError, "trajectory must have at least 2 states");
        return nullptr;
    }
    if (lin_buf.view.ndim != 2 || lin_buf.view.shape[0] != k_len || lin_buf.view.shape[1] != 8 ||
        lin_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "linear must be contiguous float64[K, 8]");
        return nullptr;
    }
    if (h_buf.view.ndim != 1 || h_buf.view.shape[0] != k_len || h_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "headings must be contiguous float64[K]");
        return nullptr;
    }
    const auto* t_us = static_cast<const int64_t*>(t_buf.view.buf);
    const auto* lin = static_cast<const double*>(lin_buf.view.buf);
    const auto* hu = static_cast<const double*>(h_buf.view.buf);

    // Local-origin exact initial tracking error relative to r_lo (zero UTM ULP loss on inter-knot alpha):
    //   ego - (r_lo + alpha * (r_hi - r_lo)) = (ego - r_lo) - alpha * (r_hi - r_lo)
    const std::span<const int64_t> t_span{t_us, static_cast<size_t>(k_len)};
    DD x_err_dd(0.0), y_err_dd(0.0), ref_h0_dd(0.0);
    {
        const int64_t q_us = static_cast<int64_t>(cur_t_us);
        if (q_us < t_us[0] || q_us > t_us[k_len - 1]) [[unlikely]] {
            PyErr_Format(
                PyExc_AssertionError,
                "Interpolation time %lld not in trajectory time window! %lld <= %lld <= %lld",
                static_cast<long long>(q_us),
                static_cast<long long>(t_us[0]),
                static_cast<long long>(q_us),
                static_cast<long long>(t_us[k_len - 1]));
            return nullptr;
        }
        const auto it = std::ranges::lower_bound(t_span, q_us);
        Py_ssize_t hi = std::distance(t_span.begin(), it);
        if (hi < 1) hi = 1;
        else if (hi >= k_len) hi = k_len - 1;
        const Py_ssize_t lo = hi - 1;
        const double* r_lo = lin + lo * 8;
        const double* r_hi = lin + hi * 8;
        x_err_dd = DD(ego_x) - exact_lerp_i64_dd(t_us[lo], t_us[hi], q_us, r_lo[1], r_hi[1]);
        y_err_dd = DD(ego_y) - exact_lerp_i64_dd(t_us[lo], t_us[hi], q_us, r_lo[2], r_hi[2]);
        ref_h0_dd = exact_interp_heading_i64_dd(t_us[lo], t_us[hi], q_us, hu[lo], hu[hi]);
    }
    DD sh0{}, ch0{};
    dd_sincos_dd(ref_h0_dd, sh0, ch0);
    const double lat_err = (y_err_dd * ch0 - x_err_dd * sh0).hi;
    const double hdg_err = principal_value_exact_dd(principal_value_exact_f64_dd(ego_h) - ref_h0_dd).hi;

    // 2. Resample trajectory poses at exact continuous timestamps t_i = start_us + i * (dt * 1e6)
    // (eliminates integer-microsecond truncation error at 30 Hz / 60 Hz / non-integer us intervals!).
    const int64_t start_us = t_us[0];
    const int64_t end_us = t_us[k_len - 1];
    const int64_t span_us = end_us - start_us;
    if (!(dt > 0.0) || span_us <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid trajectory time span or discretization_time");
        return nullptr;
    }
    const DD step_us_dd = dd_two_prod(dt, 1e6);
    const DD span_us_dd = dd_from_i64(span_us);
    Py_ssize_t n_samp = static_cast<Py_ssize_t>(std::floor(static_cast<double>(span_us) / step_us_dd.hi + 1e-12)) + 1;
    while (n_samp > 1 && dd_gt(DD(static_cast<double>(n_samp - 1)) * step_us_dd, span_us_dd + DD(1e-9))) {
        --n_samp;
    }
    if (n_samp < 2) {
        PyErr_SetString(
            PyExc_AssertionError,
            "Cannot get displacements given an empty or single element pose trajectory.");
        return nullptr;
    }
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

    // Anchor at lin[0] rear-axle (cols 1, 2) so UTM coordinates are subtracted before interpolation!
    const double x_anchor = lin[1];
    const double y_anchor = lin[2];
    bool fast_time = (span_us > 0 && span_us < 1000000000000LL);
    if (fast_time) {
        for (Py_ssize_t k = 0; k < k_len; ++k) {
            if (!std::isfinite(hu[k]) || std::fabs(hu[k]) >= kPi) [[unlikely]] {
                fast_time = false;
                break;
            }
        }
    }
    Py_ssize_t cur_lo = 0;
    if (fast_time) [[likely]] {
        const double step_us_f = dt * 1e6;
        const double span_us_f = static_cast<double>(span_us);
        for (Py_ssize_t i = 0; i < n_samp; ++i) {
            double q_rel = static_cast<double>(i) * step_us_f;
            if (q_rel > span_us_f) q_rel = span_us_f;
            ts_s[i] = static_cast<double>(i) * dt;
            while (cur_lo + 2 < k_len && static_cast<double>(t_us[cur_lo + 1] - start_us) < q_rel) {
                ++cur_lo;
            }
            const Py_ssize_t hi = cur_lo + 1;
            const double t_lo = static_cast<double>(t_us[cur_lo] - start_us);
            const double t_hi = static_cast<double>(t_us[hi] - start_us);
            const double dt_seg = t_hi - t_lo;
            const double alpha = (dt_seg != 0.0) ? ((q_rel - t_lo) / dt_seg) : 0.0;
            const double* r_lo = lin + cur_lo * 8;
            const double* r_hi = lin + hi * 8;
            px[i] = (r_lo[1] - x_anchor) + alpha * (r_hi[1] - r_lo[1]);
            py[i] = (r_lo[2] - y_anchor) + alpha * (r_hi[2] - r_lo[2]);
            const double h_lo = hu[cur_lo];
            const double h_hi = hu[hi];
            if (alpha == 0.0) {
                ph[i] = (h_lo == 0.0) ? 0.0 : h_lo;
            } else if (alpha == 1.0) {
                ph[i] = (h_hi == 0.0) ? 0.0 : h_hi;
            } else if (std::fabs(h_hi - h_lo) < 3.0) [[likely]] {
                const double hv = h_lo + alpha * (h_hi - h_lo);
                ph[i] = (hv == 0.0) ? 0.0 : hv;
            } else {
                DD q_rel_dd = DD(static_cast<double>(i)) * step_us_dd;
                if (dd_gt(q_rel_dd, span_us_dd)) {
                    q_rel_dd = span_us_dd;
                }
                ph[i] = exact_interp_heading_dd_x(
                    dd_from_i64(t_us[cur_lo] - start_us),
                    dd_from_i64(t_us[hi] - start_us),
                    q_rel_dd, h_lo, h_hi);
            }
        }
    } else {
        for (Py_ssize_t i = 0; i < n_samp; ++i) {
            DD q_rel_dd = DD(static_cast<double>(i)) * step_us_dd;
            if (dd_gt(q_rel_dd, span_us_dd)) {
                q_rel_dd = span_us_dd;
            }
            ts_s[i] = static_cast<double>(i) * dt;
            while (cur_lo + 2 < k_len && dd_lt(dd_from_i64(t_us[cur_lo + 1] - start_us), q_rel_dd)) {
                ++cur_lo;
            }
            const Py_ssize_t hi = cur_lo + 1;
            const DD t_lo_rel = dd_from_i64(t_us[cur_lo] - start_us);
            const DD t_hi_rel = dd_from_i64(t_us[hi] - start_us);
            const double* r_lo = lin + cur_lo * 8;
            const double* r_hi = lin + hi * 8;
            px[i] = (exact_lerp_dd_x(t_lo_rel, t_hi_rel, q_rel_dd, r_lo[1], r_hi[1]) - DD(x_anchor)).hi;
            py[i] = (exact_lerp_dd_x(t_lo_rel, t_hi_rel, q_rel_dd, r_lo[2], r_hi[2]) - DD(y_anchor)).hi;
            ph[i] = exact_interp_heading_dd_x(t_lo_rel, t_hi_rel, q_rel_dd, hu[cur_lo], hu[hi]);
        }
    }
    bool has_nonfinite_traj = (!std::isfinite(x_anchor) || !std::isfinite(y_anchor));
    for (Py_ssize_t i = 0; i < n_samp; ++i) {
        if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(ph[i])) [[unlikely]] {
            has_nonfinite_traj = true;
            break;
        }
    }
    if (has_nonfinite_traj) [[unlikely]] {
        PyObject* np_linalg = PyImport_ImportModule("numpy.linalg");
        if (np_linalg) {
            PyObject* exc = PyObject_GetAttrString(np_linalg, "LinAlgError");
            Py_DECREF(np_linalg);
            if (exc) {
                PyErr_SetString(exc, "Array must not contain infs or NaNs");
                Py_DECREF(exc);
                return nullptr;
            }
        }
        PyErr_SetString(PyExc_ValueError, "Array must not contain infs or NaNs");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        dxy[2 * i] = px[i + 1] - px[i];
        dxy[2 * i + 1] = py[i + 1] - py[i];
        dhdg[i] = angle_diff_exact(ph[i + 1], ph[i]);
    }

    // 3. Exact 106-bit DoubleDouble banded velocity & curvature fits
    solve_vel_accel_exact_dd(dxy.data(), ph.data(), m, dt, jp, vel_fit.data(), nullptr);
    bool curv_zero = false;
    solve_curv_rate_exact_dd(dhdg.data(), vel_fit.data(), m, dt, crp, icp, curv_fit.data(), nullptr, &curv_zero);
    if (curv_zero) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }

    // 4. Interpolate reference velocity & curvature profile in relative seconds from start_us
    const std::span<const double> ts_span{ts_s.data(), static_cast<size_t>(m)};
    const std::span<const double> vel_span{vel_fit.data(), static_cast<size_t>(m)};
    const std::span<const double> curv_span{curv_fit.data(), static_cast<size_t>(m)};
    const double cur_t_s = static_cast<double>(static_cast<int64_t>(cur_t_us) - start_us) * 1e-6;
    const double ref_t = cur_t_s + static_cast<double>(horizon) * dt;
    const double ref_vel = interp_1d_sorted(ts_span, vel_span, ref_t);

    if (ref_vel <= stop_vel && ego_v <= stop_vel) [[unlikely]] {
        const double accel_cmd = -stop_gain * (ego_v - ref_vel);
        return Py_BuildValue("(dd)", accel_cmd, 0.0);
    }

    // 5. Longitudinal LQR (exact scalar)
    const double b_lon = static_cast<double>(horizon) * dt;
    const double denom_lon = b_lon * b_lon * q_lon + r_lon;
    if (denom_lon == 0.0) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    const double accel_cmd = -(b_lon * q_lon * (ego_v - ref_vel)) / denom_lon;

    for (Py_ssize_t k = 0; k < horizon; ++k) {
        vel_h[k] = ego_v + static_cast<double>(k) * (accel_cmd * dt);
        curv_h[k] = interp_1d_sorted(ts_span, curv_span, cur_t_s + static_cast<double>(k) * dt);
    }

    // 6. Lateral LQR (exact continuous-time ZOH)
    bool zero_denom = false;
    const double steer_rate_cmd = solve_lateral_lqr_exact_raw(
        lat_err, hdg_err, ego_sa,
        vel_h.data(), curv_h.data(),
        horizon, dt, wb, q0, q1, q2, r_lat, &zero_denom);
    if (zero_denom) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }

    return Py_BuildValue("(dd)", accel_cmd, steer_rate_cmd);
}

// Pure float64 O(M) pentadiagonal LDL^T velocity profile solver for algo_exact mode.
// Returns false on ill-conditioning or non-finite pivots so caller falls back to 106-bit DD.
[[nodiscard]] bool solve_vel_accel_f64_fast(
    const double* dxy,
    const double* hdg,
    Py_ssize_t m,
    double dt,
    double jerk_penalty,
    double* out_vel) noexcept {
    if (m <= 0 || !(dt > 0.0) || !(jerk_penalty >= 0.0) || !std::isfinite(dt) || !std::isfinite(jerk_penalty)) {
        return false;
    }
    if (m == 1) {
        const double d0 = dxy[0] * std::cos(hdg[0]) + dxy[1] * std::sin(hdg[0]);
        const double v0 = d0 / dt;
        if (!std::isfinite(v0)) return false;
        out_vel[0] = v0;
        return true;
    }
    if (m == 2) {
        for (Py_ssize_t k = 0; k < 2; ++k) {
            const double dk = dxy[2 * k] * std::cos(hdg[k]) + dxy[2 * k + 1] * std::sin(hdg[k]);
            const double vk = dk / dt;
            if (!std::isfinite(vk)) return false;
            out_vel[k] = vk;
        }
        return true;
    }
    const double dt2 = dt * dt;
    const double w = jerk_penalty / dt2;
    if (!(dt2 > 0.0) || !std::isfinite(w) || !std::isfinite(dt2)) return false;
    thread_local std::vector<double> p_diag, l1, l2, y_fwd;
    const size_t n = static_cast<size_t>(m);
    p_diag.resize(n);
    l1.resize(n);
    l2.resize(n);
    y_fwd.resize(n);
    const double w_neg2 = -2.0 * w;
    const double w_neg4 = -4.0 * w;
    const double w4 = 4.0 * w;
    const double w5 = 5.0 * w;
    const double w6 = 6.0 * w;
    double prev_h = std::numeric_limits<double>::quiet_NaN();
    double prev_c = 1.0, prev_s = 0.0;
    for (Py_ssize_t i = 0; i < m; ++i) {
        const double hi = hdg[i];
        if (!std::isfinite(hi)) return false;
        double diag = dt2;
        if (m == 3) diag += (i == 1 ? w4 : w);
        else if (m == 4) diag += ((i == 0 || i == 3) ? w : w5);
        else {
            if (i == 0 || i == m - 1) diag += w;
            else if (i == 1 || i == m - 2) diag += w5;
            else diag += w6;
        }
        double pi = diag;
        if (i >= 1) pi -= l1[i - 1] * l1[i - 1] * p_diag[i - 1];
        if (i >= 2) pi -= l2[i - 2] * l2[i - 2] * p_diag[i - 2];
        if (!(pi > 1e-12 * diag) || !std::isfinite(pi)) return false;
        p_diag[i] = pi;
        const double inv_pi = 1.0 / pi;
        if (i + 1 < m) {
            double t1 = (i == 0 || i == m - 2) ? w_neg2 : w_neg4;
            if (i >= 1) t1 -= l1[i - 1] * l2[i - 1] * p_diag[i - 1];
            l1[i] = t1 * inv_pi;
        }
        if (i + 2 < m) l2[i] = w * inv_pi;
        double di = 0.0;
        if (hi == 0.0) {
            di = dxy[2 * i];
        } else {
            if (hi != prev_h) {
                prev_c = std::cos(hi);
                prev_s = std::sin(hi);
                prev_h = hi;
            }
            di = dxy[2 * i] * prev_c + dxy[2 * i + 1] * prev_s;
        }
        double yi = dt * di;
        if (i >= 1) yi -= l1[i - 1] * y_fwd[i - 1];
        if (i >= 2) yi -= l2[i - 2] * y_fwd[i - 2];
        y_fwd[i] = yi;
    }
    for (Py_ssize_t i = m - 1; i >= 0; --i) {
        double vi = y_fwd[i] / p_diag[i];
        if (i + 1 < m) vi -= l1[i] * out_vel[i + 1];
        if (i + 2 < m) vi -= l2[i] * out_vel[i + 2];
        if (!std::isfinite(vi)) return false;
        out_vel[i] = vi;
    }
    return true;
}

// Pure float64 O(M) tridiagonal LDL^T curvature profile solver for algo_exact mode.
// Returns false on ill-conditioning or zero/non-finite pivots so caller falls back to 106-bit DD.
[[nodiscard]] bool solve_curv_rate_f64_fast(
    const double* dhdg,
    const double* vel,
    Py_ssize_t m,
    double dt,
    double curv_rate_penalty,
    double init_curv_penalty,
    double* out_curv) noexcept {
    if (m <= 0 || !(dt > 0.0) || !(curv_rate_penalty >= 0.0) || !(init_curv_penalty >= 0.0) ||
        !std::isfinite(dt) || !std::isfinite(curv_rate_penalty) || !std::isfinite(init_curv_penalty)) {
        return false;
    }
    if (m == 1) {
        const double vdt = vel[0] * dt;
        const double denom = vdt * vdt + init_curv_penalty;
        if (!(denom > 0.0) || !std::isfinite(denom)) return false;
        const double k0 = (vdt * dhdg[0]) / denom;
        if (!std::isfinite(k0)) return false;
        out_curv[0] = k0;
        return true;
    }
    const double dt2 = dt * dt;
    const double w = curv_rate_penalty / dt2;
    if (!(dt2 > 0.0) || !std::isfinite(w)) return false;
    thread_local std::vector<double> p_diag, l1, y_fwd;
    const size_t n = static_cast<size_t>(m);
    p_diag.resize(n);
    l1.resize(n);
    y_fwd.resize(n);
    const double w2 = 2.0 * w;
    const double neg_w = -w;
    for (Py_ssize_t i = 0; i < m; ++i) {
        const double vdt = vel[i] * dt;
        const double vdt2 = vdt * vdt;
        if (!std::isfinite(vdt2)) return false;
        double diag = vdt2 + ((i == 0 || i == m - 1) ? w : w2);
        if (i == 0) diag += init_curv_penalty;
        if (!(diag > 0.0) || !std::isfinite(diag)) return false;
        double pi = diag;
        if (i >= 1) pi -= l1[i - 1] * neg_w;
        if (!(pi > 1e-12 * diag) || !std::isfinite(pi)) return false;
        p_diag[i] = pi;
        if (i + 1 < m) l1[i] = neg_w / pi;
        double yi = vdt * dhdg[i];
        if (i >= 1) yi -= l1[i - 1] * y_fwd[i - 1];
        y_fwd[i] = yi;
    }
    const double k_last = y_fwd[m - 1] / p_diag[m - 1];
    if (!std::isfinite(k_last)) return false;
    out_curv[m - 1] = k_last;
    for (Py_ssize_t i = m - 2; i >= 0; --i) {
        const double ki = (y_fwd[i] / p_diag[i]) - l1[i] * out_curv[i + 1];
        if (!std::isfinite(ki)) return false;
        out_curv[i] = ki;
    }
    return true;
}

// Fused end-to-end algo_exact LQR tracker step (exact upstream discrete-time resampling,
// O(M) float64 pentadiagonal/tridiagonal profile fitting, and discrete-time LTV lateral LQR).
PyObject* py_lqr_track_step_algo_c(PyObject* /*self*/, PyObject* args) {
    long long cur_t_us = 0;
    double ego_x = 0.0, ego_y = 0.0, ego_h = 0.0, ego_v = 0.0, ego_sa = 0.0;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* hdgs_obj = nullptr;
    double dt = 0.0;
    Py_ssize_t horizon = 0;
    double wb = 0.0, q_lon = 0.0, r_lon = 0.0;
    double q0 = 0.0, q1 = 0.0, q2 = 0.0, r_lat = 0.0;
    double jp = 0.0, crp = 0.0, icp = 0.0, stop_gain = 0.0, stop_vel = 0.0;

    if (!PyArg_ParseTuple(
            args, "LdddddOOOdndddddddddddd",
            &cur_t_us, &ego_x, &ego_y, &ego_h, &ego_v, &ego_sa,
            &times_obj, &linear_obj, &hdgs_obj,
            &dt, &horizon, &wb, &q_lon, &r_lon, &q0, &q1, &q2, &r_lat,
            &jp, &crp, &icp, &stop_gain, &stop_vel)) {
        return nullptr;
    }

    if (horizon < 0) {
        PyErr_SetString(PyExc_ValueError, "horizon must be non-negative");
        return nullptr;
    }
    ScopedBuffer t_buf, lin_buf, h_buf;
    if (!t_buf.acquire(times_obj) || !lin_buf.acquire(linear_obj) || !h_buf.acquire(hdgs_obj)) {
        return nullptr;
    }
    if (t_buf.view.ndim != 1 || t_buf.view.itemsize != sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "times must be contiguous int64[K]");
        return nullptr;
    }
    const Py_ssize_t k_len = t_buf.view.shape[0];
    if (k_len < 2) {
        PyErr_SetString(PyExc_ValueError, "trajectory must have at least 2 states");
        return nullptr;
    }
    if (lin_buf.view.ndim != 2 || lin_buf.view.shape[0] != k_len || lin_buf.view.shape[1] != 8 ||
        lin_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "linear must be contiguous float64[K, 8]");
        return nullptr;
    }
    if (h_buf.view.ndim != 1 || h_buf.view.shape[0] != k_len || h_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "headings must be contiguous float64[K]");
        return nullptr;
    }
    const auto* t_us = static_cast<const int64_t*>(t_buf.view.buf);
    const auto* lin = static_cast<const double*>(lin_buf.view.buf);
    const auto* hu = static_cast<const double*>(h_buf.view.buf);

    const std::span<const int64_t> t_span{t_us, static_cast<size_t>(k_len)};
    double lat_err = 0.0, hdg_err = 0.0;
    {
        const int64_t q_us = static_cast<int64_t>(cur_t_us);
        if (q_us < t_us[0] || q_us > t_us[k_len - 1]) [[unlikely]] {
            PyErr_Format(
                PyExc_AssertionError,
                "Interpolation time %lld not in trajectory time window! %lld <= %lld <= %lld",
                static_cast<long long>(q_us),
                static_cast<long long>(t_us[0]),
                static_cast<long long>(q_us),
                static_cast<long long>(t_us[k_len - 1]));
            return nullptr;
        }
        const auto it = std::ranges::lower_bound(t_span, q_us);
        Py_ssize_t hi = std::distance(t_span.begin(), it);
        if (hi < 1) hi = 1;
        else if (hi >= k_len) hi = k_len - 1;
        const Py_ssize_t lo = hi - 1;
        const double dt_seg = static_cast<double>(t_us[hi] - t_us[lo]);
        const double alpha = (dt_seg != 0.0) ? (static_cast<double>(q_us - t_us[lo]) / dt_seg) : 0.0;
        const double* r_lo = lin + lo * 8;
        const double* r_hi = lin + hi * 8;
        const double x_err = (ego_x - r_lo[1]) - alpha * (r_hi[1] - r_lo[1]);
        const double y_err = (ego_y - r_lo[2]) - alpha * (r_hi[2] - r_lo[2]);
        const double ref_h0 = principal_value_t(hu[lo] + alpha * (hu[hi] - hu[lo]));
        lat_err = y_err * std::cos(ref_h0) - x_err * std::sin(ref_h0);
        hdg_err = principal_value_t(ego_h - ref_h0);
    }

    const int64_t start_us = t_us[0];
    const int64_t end_us = t_us[k_len - 1];
    const int64_t span_us = end_us - start_us;
    if (!std::isfinite(dt) || !(dt > 0.0) || span_us <= 0 || dt > 9e12) {
        PyErr_SetString(PyExc_ValueError, "Invalid trajectory time span or discretization_time");
        return nullptr;
    }
    // Match upstream TimePoint(int(dt * 1e6)) discrete microsecond sampling grid
    const int64_t step_us = static_cast<int64_t>(dt * 1e6);
    if (step_us <= 0) {
        PyErr_SetString(PyExc_ValueError, "discretization_time too small for microsecond grid");
        return nullptr;
    }
    const Py_ssize_t n_samp = static_cast<Py_ssize_t>(span_us / step_us) + 1;
    if (n_samp < 2) {
        PyErr_SetString(
            PyExc_AssertionError,
            "Cannot get displacements given an empty or single element pose trajectory.");
        return nullptr;
    }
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

    Py_ssize_t cur_lo = 0;
    bool has_nonfinite_traj = false;
    for (Py_ssize_t i = 0; i < n_samp; ++i) {
        const int64_t q_us = start_us + static_cast<int64_t>(i) * step_us;
        ts_s[i] = static_cast<double>(q_us) / 1e6;
        while (cur_lo + 2 < k_len && t_us[cur_lo + 1] < q_us) {
            ++cur_lo;
        }
        const Py_ssize_t hi = cur_lo + 1;
        const double dt_seg = static_cast<double>(t_us[hi] - t_us[cur_lo]);
        const double alpha = (dt_seg != 0.0) ? (static_cast<double>(q_us - t_us[cur_lo]) / dt_seg) : 0.0;
        const double* r_lo = lin + cur_lo * 8;
        const double* r_hi = lin + hi * 8;
        px[i] = r_lo[1] + alpha * (r_hi[1] - r_lo[1]);
        py[i] = r_lo[2] + alpha * (r_hi[2] - r_lo[2]);
        ph[i] = principal_value_t(hu[cur_lo] + alpha * (hu[hi] - hu[cur_lo]));
        if (!std::isfinite(px[i]) || !std::isfinite(py[i]) || !std::isfinite(ph[i])) [[unlikely]] {
            has_nonfinite_traj = true;
        }
    }
    if (has_nonfinite_traj) [[unlikely]] {
        PyObject* np_linalg = PyImport_ImportModule("numpy.linalg");
        if (np_linalg) {
            PyObject* exc = PyObject_GetAttrString(np_linalg, "LinAlgError");
            Py_DECREF(np_linalg);
            if (exc) {
                PyErr_SetString(exc, "Array must not contain infs or NaNs");
                Py_DECREF(exc);
                return nullptr;
            }
        }
        PyErr_SetString(PyExc_ValueError, "Array must not contain infs or NaNs");
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        dxy[2 * i] = px[i + 1] - px[i];
        dxy[2 * i + 1] = py[i + 1] - py[i];
        dhdg[i] = principal_value_t(ph[i + 1] - ph[i]);
    }

    if (!solve_vel_accel_f64_fast(dxy.data(), ph.data(), m, dt, jp, vel_fit.data())) [[unlikely]] {
        solve_vel_accel_exact_dd(dxy.data(), ph.data(), m, dt, jp, vel_fit.data(), nullptr);
    }
    if (!solve_curv_rate_f64_fast(dhdg.data(), vel_fit.data(), m, dt, crp, icp, curv_fit.data())) [[unlikely]] {
        bool curv_zero = false;
        solve_curv_rate_exact_dd(dhdg.data(), vel_fit.data(), m, dt, crp, icp, curv_fit.data(), nullptr, &curv_zero);
        if (curv_zero) [[unlikely]] {
            PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
            return nullptr;
        }
    }

    const std::span<const double> ts_span{ts_s.data(), static_cast<size_t>(m)};
    const std::span<const double> vel_span{vel_fit.data(), static_cast<size_t>(m)};
    const std::span<const double> curv_span{curv_fit.data(), static_cast<size_t>(m)};
    const double cur_t_s = static_cast<double>(static_cast<int64_t>(cur_t_us)) * 1e-6;
    const double ref_t = cur_t_s + static_cast<double>(horizon) * dt;
    const double ref_vel = interp_1d_sorted(ts_span, vel_span, ref_t);

    if (ref_vel <= stop_vel && ego_v <= stop_vel) [[unlikely]] {
        const double accel_cmd = -stop_gain * (ego_v - ref_vel);
        return Py_BuildValue("(dd)", accel_cmd, 0.0);
    }

    const double b_lon = static_cast<double>(horizon) * dt;
    const double denom_lon = b_lon * b_lon * q_lon + r_lon;
    if (denom_lon == 0.0) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    const double accel_cmd = -(b_lon * q_lon * (ego_v - ref_vel)) / denom_lon;

    for (Py_ssize_t k = 0; k < horizon; ++k) {
        vel_h[k] = ego_v + static_cast<double>(k) * (accel_cmd * dt);
        curv_h[k] = interp_1d_sorted(ts_span, curv_span, cur_t_s + static_cast<double>(k) * dt);
    }

    bool zero_denom = false;
    const double steer_rate_cmd = solve_lateral_lqr_algo_raw(
        lat_err, hdg_err, ego_sa,
        vel_h.data(), curv_h.data(),
        horizon, dt, wb, q0, q1, q2, r_lat, &zero_denom);
    if (zero_denom) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    return Py_BuildValue("(dd)", accel_cmd, steer_rate_cmd);
}

namespace {

[[nodiscard]] inline double dd_dot_f64_dd(
    const double* x, const double* ch, const double* cl, Py_ssize_t w) noexcept {
    // Fast float64 pass with automatic cancellation & extreme-exponent guard -> 106-bit DD fallback.
    double acc_f = 0.0;
    double abs_f = 0.0;
    double max_abs = 0.0;
    for (Py_ssize_t k = 0; k < w; ++k) {
        const double xk = x[k];
        const double ax = std::fabs(xk);
        if (ax > max_abs) max_abs = ax;
        const double p = xk * ch[k];
        acc_f += p;
        abs_f += std::fabs(p);
    }
    constexpr double kU = 1.1102230246251565e-16;  // 2^-53
    const double dot_err = static_cast<double>(w + 4) * kU * abs_f;
    if ((max_abs == 0.0 || max_abs > 1e-290) && max_abs < 1e290 && std::isfinite(acc_f) && std::isfinite(abs_f) &&
        (abs_f == 0.0 || dot_err <= 1e-13 * std::fabs(acc_f))) [[likely]] {
        return acc_f;
    }
    max_abs = 0.0;
    for (Py_ssize_t k = 0; k < w; ++k) {
        const double ax = std::fabs(x[k]);
        if (std::isfinite(ax) && ax > max_abs) max_abs = ax;
    }
    int exp = 0;
    if (max_abs > 1e295 || (max_abs > 0.0 && max_abs < 1e-295)) [[unlikely]] {
        (void)std::frexp(max_abs, &exp);
    }
    DD acc(0.0);
    for (Py_ssize_t k = 0; k < w; ++k) {
        const double xk = exp ? std::ldexp(x[k], -exp) : x[k];
        const DD p = dd_two_prod(xk, ch[k]);
        acc = acc + dd_two_sum(p.hi, p.lo + xk * cl[k]);
    }
    const double res = acc.hi + acc.lo;
    return exp ? std::ldexp(res, exp) : res;
}

}  // namespace

void savgol_apply_exact_raw(
    const double* x,
    Py_ssize_t m,
    Py_ssize_t n,
    const double* c_hi,
    const double* c_lo,
    Py_ssize_t w,
    const double* el_hi,
    const double* el_lo,
    const double* er_hi,
    const double* er_lo,
    Py_ssize_t halflen,
    bool is_even_w,
    double* out) noexcept {
    const Py_ssize_t win_shift = is_even_w ? 1 : 0;
    const Py_ssize_t int_end = n - halflen;
    for (Py_ssize_t r = 0; r < m; ++r) {
        const double* xr = x + r * n;
        double* yr = out + r * n;
        for (Py_ssize_t i = 0; i < halflen; ++i) {
            yr[i] = dd_dot_f64_dd(xr, el_hi + i * w, el_lo + i * w, w);
        }
        for (Py_ssize_t i = halflen; i < int_end; ++i) {
            yr[i] = dd_dot_f64_dd(xr + (i - halflen + win_shift), c_hi, c_lo, w);
        }
        const double* xr_tail = xr + (n - w);
        for (Py_ssize_t j = 0; j < halflen; ++j) {
            yr[int_end + j] = dd_dot_f64_dd(xr_tail, er_hi + j * w, er_lo + j * w, w);
        }
    }
}

}  // namespace nuplan_fast
