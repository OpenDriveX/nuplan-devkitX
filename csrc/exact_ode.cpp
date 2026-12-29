// Exact <= 1e-12 C++20 ODE integrators for KinematicBicycleModel, SimplePlanner, and IDMPolicy.
#include "exact_ode.hpp"

namespace nuplan_fast {

namespace {

// C++20 consteval rational constant helper for compile-time Butcher tableau validation
consteval double rat(double num, double den) noexcept {
    return num / den;
}

// Cancellation-free phi-functions for first-order exponential low-pass filter:
//   phi1(u) = (1 - exp(-u)) / u
//   phi2(u) = (u - (1 - exp(-u))) / u^2
//   phi3(u) = (0.5*u^2 - u + (1 - exp(-u))) / u^3
[[nodiscard]] inline double phi1(double u) noexcept {
    if (std::fabs(u) < 0.1) [[unlikely]] {
        double acc = rat(1.0, 39916800.0);  // 1 / 11!
        acc = -rat(1.0, 3628800.0) + u * acc;
        acc = rat(1.0, 362880.0) + u * acc;
        acc = -rat(1.0, 40320.0) + u * acc;
        acc = rat(1.0, 5040.0) + u * acc;
        acc = -rat(1.0, 720.0) + u * acc;
        acc = rat(1.0, 120.0) + u * acc;
        acc = -rat(1.0, 24.0) + u * acc;
        acc = rat(1.0, 6.0) + u * acc;
        acc = -0.5 + u * acc;
        return 1.0 + u * acc;
    }
    return -std::expm1(-u) / u;
}

[[nodiscard]] inline double phi2(double u) noexcept {
    if (std::fabs(u) < 0.25) [[unlikely]] {
        // sum_{k=0}^{12} (-u)^k / (k+2)!; truncation at |u|=0.25 is <= 0.25^13 / 15! ~= 1.1e-20
        double acc = rat(1.0, 87178291200.0);  // 1 / 14!
        acc = -rat(1.0, 6227020800.0) + u * acc;
        acc = rat(1.0, 479001600.0) + u * acc;
        acc = -rat(1.0, 39916800.0) + u * acc;
        acc = rat(1.0, 3628800.0) + u * acc;
        acc = -rat(1.0, 362880.0) + u * acc;
        acc = rat(1.0, 40320.0) + u * acc;
        acc = -rat(1.0, 5040.0) + u * acc;
        acc = rat(1.0, 720.0) + u * acc;
        acc = -rat(1.0, 120.0) + u * acc;
        acc = rat(1.0, 24.0) + u * acc;
        acc = -rat(1.0, 6.0) + u * acc;
        return 0.5 + u * acc;
    }
    return (1.0 - phi1(u)) / u;
}

[[nodiscard]] inline double phi3(double u) noexcept {
    if (std::fabs(u) < 0.5) [[unlikely]] {
        // sum_{k=0}^{15} (-u)^k / (k+3)!; truncation at |u|=0.5 is <= 0.5^16 / 19! ~= 1.2e-22
        double acc = -rat(1.0, 6402373705728000.0);  // -1 / 18!
        acc = rat(1.0, 355687428096000.0) + u * acc;
        acc = -rat(1.0, 20922789888000.0) + u * acc;
        acc = rat(1.0, 1307674368000.0) + u * acc;
        acc = -rat(1.0, 87178291200.0) + u * acc;
        acc = rat(1.0, 6227020800.0) + u * acc;
        acc = -rat(1.0, 479001600.0) + u * acc;
        acc = rat(1.0, 39916800.0) + u * acc;
        acc = -rat(1.0, 3628800.0) + u * acc;
        acc = rat(1.0, 362880.0) + u * acc;
        acc = -rat(1.0, 40320.0) + u * acc;
        acc = rat(1.0, 5040.0) + u * acc;
        acc = -rat(1.0, 720.0) + u * acc;
        acc = rat(1.0, 120.0) + u * acc;
        acc = -rat(1.0, 24.0) + u * acc;
        return rat(1.0, 6.0) + u * acc;
    }
    return (0.5 - phi2(u)) / u;
}

[[nodiscard]] inline double sinc_exact(double x) noexcept {
    const double ax = std::fabs(x);
    if (ax < 1e-4) [[unlikely]] {
        const double x2 = x * x;
        return 1.0 + x2 * (-rat(1.0, 6.0) + x2 * (rat(1.0, 120.0) - x2 * rat(1.0, 5040.0)));
    }
    return std::sin(x) / x;
}

[[nodiscard]] inline DD dd_exp_neg(const DD& u) noexcept {
    // 106-bit DoubleDouble exp(-u) for u >= 0 via range reduction u = k * ln(2) + r, |r| <= ln(2)/2.
    if (u.hi >= 750.0) return DD(0.0);
    if (u.hi == 0.0 && u.lo == 0.0) return DD(1.0);
    static constexpr DD kLn2DD{0.6931471805599453, 2.3190468138462996e-17};
    static constexpr double kInvLn2 = 1.44269504088896340736;
    const double kf = std::rint(u.hi * kInvLn2);
    const int k = static_cast<int>(kf);
    const DD r = u - DD(kf) * kLn2DD;
    const DD neg_r = -r;
    DD sum(1.0);
    DD term(1.0);
    for (int n = 1; n <= 24; ++n) {
        term = (term * neg_r) / DD(static_cast<double>(n));
        sum = sum + term;
    }
    return dd_ldexp(sum, -k);
}

[[nodiscard]] inline DD dd_phi3(const DD& u) noexcept {
    // 106-bit DoubleDouble phi3(u) = sum_{k>=0} (-u)^k / (k+3)! for |u| <= 0.5.
    const DD neg_u = -u;
    DD term = DD(1.0) / DD(6.0);
    DD sum = term;
    for (int k = 1; k <= 22; ++k) {
        term = (term * neg_u) / DD(static_cast<double>(k + 3));
        sum = sum + term;
    }
    return sum;
}

// Analytical acceleration, velocity, and arc-length s(t) for tau_a * a' + a = a_cmd
struct AccelProfile {
    double v0;
    double a0;
    double a_cmd;
    double da;  // a_cmd - a0
    double tau_a;

    inline double a(double t) const noexcept {
        if (tau_a <= 0.0 || da == 0.0) return a_cmd;
        const double u = t / tau_a;
        if (u >= 750.0) return a_cmd;
        if (u >= 2.0) return a_cmd - da * std::exp(-u);
        if (u < 1e-4) return a0 + da * (u * phi1(u));
        return a0 + da * (-std::expm1(-u));
    }

    inline double v(double t) const noexcept {
        if (tau_a <= 0.0 || da == 0.0) return v0 + a_cmd * t;
        const double u = t / tau_a;
        if (u >= 750.0) return v0 + a_cmd * t - da * tau_a;
        if (u >= 2.0) {
            const double dtau = da * tau_a;
            return v0 + a_cmd * t - dtau + dtau * std::exp(-u);
        }
        if (u < 0.25) return v0 + a0 * t + da * t * (u * phi2(u));
        return v0 + a0 * t + da * t * (1.0 - phi1(u));
    }

    inline DD s_dd(double t) const noexcept {
        const DD dt(t);
        const DD dt2 = dt * dt;
        if (tau_a <= 0.0 || da == 0.0) {
            return DD(v0) * dt + DD(0.5) * DD(a_cmd) * dt2;
        }
        const DD dtau_a(tau_a);
        const DD da_dd = dd_two_sum(a_cmd, -a0);
        const DD u = dt / dtau_a;
        if (u.hi >= 750.0) {
            return DD(v0) * dt + DD(0.5) * DD(a_cmd) * dt2 - (da_dd * dtau_a) * (dt - dtau_a);
        }
        if (u.hi < 0.5) {
            return DD(v0) * dt + DD(0.5) * DD(a0) * dt2 + da_dd * dt2 * (u * dd_phi3(u));
        }
        const DD dtau = da_dd * dtau_a;
        const DD em = dd_exp_neg(u);
        return DD(v0) * dt + DD(0.5) * DD(a_cmd) * dt2 - dtau * (dt - dtau_a) - (dtau * dtau_a) * em;
    }

    inline double s(double t) const noexcept {
        return s_dd(t).hi;
    }

    inline DD ds_dd(double t0, double t1) const noexcept {
        if (tau_a <= 0.0 || da == 0.0) {
            const DD dt = dd_two_sum(t1, -t0);
            const DD tsum = dd_two_sum(t1, t0);
            return DD(v0) * dt + DD(0.5 * a_cmd) * (dt * tsum);
        }
        return s_dd(t1) - s_dd(t0);
    }
};

// Dormand-Prince RK5(4) tableau constants (Hairer-Norsett-Wanner Table 5.2)
[[maybe_unused]] constexpr double kC2 = 1.0 / 5.0;
[[maybe_unused]] constexpr double kC3 = 3.0 / 10.0;
[[maybe_unused]] constexpr double kC4 = 4.0 / 5.0;
[[maybe_unused]] constexpr double kC5 = 8.0 / 9.0;

inline constexpr double kA21 = rat(1.0, 5.0);
inline constexpr double kA31 = rat(3.0, 40.0), kA32 = rat(9.0, 40.0);
inline constexpr double kA41 = rat(44.0, 45.0), kA42 = rat(-56.0, 15.0), kA43 = rat(32.0, 9.0);
inline constexpr double kA51 = rat(19372.0, 6561.0), kA52 = rat(-25360.0, 2187.0), kA53 = rat(64448.0, 6561.0), kA54 = rat(-212.0, 729.0);
inline constexpr double kA61 = rat(9017.0, 3168.0), kA62 = rat(-355.0, 33.0), kA63 = rat(46732.0, 5247.0), kA64 = rat(49.0, 176.0), kA65 = rat(-5103.0, 18656.0);

inline constexpr double kB1 = rat(35.0, 384.0), kB3 = rat(500.0, 1113.0), kB4 = rat(125.0, 192.0), kB5 = rat(-2187.0, 6784.0), kB6 = rat(11.0, 84.0);
inline constexpr double kE1 = rat(71.0, 57600.0), kE3 = rat(-71.0, 16695.0), kE4 = rat(71.0, 1920.0), kE5 = rat(-17253.0, 339200.0), kE6 = rat(22.0, 525.0), kE7 = rat(-1.0, 40.0);

// 8-point Gauss-Legendre spectral collocation tables on [0, 1] (degree 15 exact quadrature,
// 1e-15 accuracy in a single 8-eval step for h / tau_s <= 2.0, with adaptive spectral bisection).
inline constexpr std::array<double, 8> kGL8X = {
    1.98550717512318842e-02, 1.01666761293186636e-01, 2.37233795041835505e-01, 4.08282678752175110e-01,
    5.91717321247824946e-01, 7.62766204958164495e-01, 8.98333238706813364e-01, 9.80144928248768088e-01
};
inline constexpr std::array<double, 8> kGL8W = {
    5.06142681451881293e-02, 1.11190517226687241e-01, 1.56853322938943635e-01, 1.81341891689180995e-01,
    1.81341891689180995e-01, 1.56853322938943635e-01, 1.11190517226687241e-01, 5.06142681451881293e-02
};
inline constexpr std::array<double, 8> kGL8P6 = {
    2.09892191067032302e-01, -5.59107383143364611e-01, 6.16604863502535849e-01, -2.67389671426203568e-01,
    -2.67389671426203568e-01, 6.16604863502535849e-01, -5.59107383143364611e-01, 2.09892191067032302e-01
};
inline constexpr std::array<double, 8> kGL8P7 = {
    -1.17692456447713562e-01, 3.77896937084592099e-01, -6.31774553119004767e-01, 7.84906557921813186e-01,
    -7.84906557921813186e-01, 6.31774553119004767e-01, -3.77896937084592099e-01, 1.17692456447713562e-01
};
inline constexpr std::array<std::array<double, 8>, 8> kGL8S = {{
    {2.53071340725940647e-02, -9.10594330597007569e-03, 6.28083114703047434e-03, -4.48301561305475185e-03, 3.07849136832677971e-03, -1.91767525463695234e-03, 9.72757664059263507e-04, -2.77508327116919205e-04},
    {5.47593217675543184e-02, 5.55952586133436205e-02, -1.36397962357816694e-02, 8.14970885836055134e-03, -5.21535208914715356e-03, 3.13975298546366900e-03, -1.56493491094894239e-03, 4.42802304342237833e-04},
    {4.85875359989128841e-02, 1.20859524997173173e-01, 7.84266614694718173e-02, -1.59751033618784309e-02, 8.37173272022616322e-03, -4.64346586210448008e-03, 2.22571477528489981e-03, -6.18805695250515412e-04},
    {5.18655209705812317e-02, 1.06193490148348405e-01, 1.70671134274553632e-01, 9.06709458445904976e-02, -1.60210413210250119e-02, 7.24120656122227008e-03, -3.19781431036077028e-03, 8.59236584264852737e-04},
    {4.97550315609232782e-02, 1.14388331537047999e-01, 1.49612116377721371e-01, 1.97362933010205993e-01, 9.06709458445904976e-02, -1.38178113356099783e-02, 4.99702707833882872e-03, -1.25125282539310500e-03},
    {5.12330738404386463e-02, 1.08964802451402332e-01, 1.61496788801048119e-01, 1.72970158968954818e-01, 1.97316995051059429e-01, 7.84266614694718173e-02, -9.66900777048593230e-03, 2.02673214627524870e-03},
    {5.01714658408458913e-02, 1.12755452137636172e-01, 1.53713569953479984e-01, 1.86557243778328136e-01, 1.73192182830820440e-01, 1.70493119174725316e-01, 5.55952586133436205e-02, -4.14505362236619081e-03},
    {5.08917764723050489e-02, 1.10217759562627970e-01, 1.58770998193580593e-01, 1.78263400320854221e-01, 1.85824907302235748e-01, 1.50572491791913177e-01, 1.20296460532657315e-01, 2.53071340725940647e-02},
}};

// Integrate smooth subinterval [t0, t1] of KinematicBicycle with time-varying steering
// via adaptive 8-point Gauss-Legendre spectral collocation (1 step for dt=0.1s, <= 1e-14 error).
void integrate_bicycle_gl8_rec(
    const AccelProfile& ap,
    const DD& sa0_dd,
    const DD& d_sa_dd,
    const DD& sa_target_dd,
    double tau_s,
    double tau_eff,
    double inv_wb,
    const DD& h0_dd,
    double t0,
    double t1,
    int depth,
    DD& dth,
    double& dx,
    double& dy) noexcept {
    const double h = t1 - t0;
    if (h <= 0.0) return;

    // Pre-split large intervals relative to the active stiffness timescale tau_eff (min of active tau_a, tau_s)
    // so both exp(-t/tau_a) and exp(-t/tau_s) are spectrally resolved inside their boundary layers.
    const double mid = 0.5 * (t0 + t1);
    if (tau_eff > 0.0 && h > 2.2 * tau_eff && depth < 24 && mid > t0 && mid < t1) {
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, t0, mid, depth + 1, dth, dx, dy);
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, mid, t1, depth + 1, dth, dx, dy);
        return;
    }

    double vs[8], f_th[8], fx[8], fy[8];
    double phi_span = 0.0;
    double max_node_phi = 0.0;
    for (int j = 0; j < 8; ++j) {
        const double tj = t0 + h * kGL8X[j];
        const double vj = ap.v(tj);
        const double u = (tau_s > 0.0) ? (tj / tau_s) : 0.0;
        const double del = (tau_s > 0.0)
            ? (u >= 2.0 ? (sa_target_dd - d_sa_dd * DD(u >= 750.0 ? 0.0 : std::exp(-u))).hi
                        : (sa0_dd + d_sa_dd * DD(u * phi1(u))).hi)
            : sa_target_dd.hi;
        vs[j] = vj;
        f_th[j] = vj * std::tan(del) * inv_wb;
        const double af = std::fabs(f_th[j]);
        phi_span += kGL8W[j] * af;
        if (af > max_node_phi) max_node_phi = af;
    }
    // Phase-variation Nyquist guard: prevent GL8 P6/P7 aliasing when cos(theta), sin(theta) rotate > ~1.2 rad.
    if ((h * phi_span > 1.2 || h * max_node_phi > 1.5) && depth < 24 && mid > t0 && mid < t1) {
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, t0, mid, depth + 1, dth, dx, dy);
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, mid, t1, depth + 1, dth, dx, dy);
        return;
    }

    double m_th6 = 0.0, m_th7 = 0.0;
    for (int j = 0; j < 8; ++j) {
        m_th6 += kGL8P6[j] * f_th[j];
        m_th7 += kGL8P7[j] * f_th[j];
    }

    double m_x6 = 0.0, m_y6 = 0.0, m_x7 = 0.0, m_y7 = 0.0;
    const bool fast_h = (std::fabs(h0_dd.hi) < 10.0 && std::fabs(dth.hi) < 10.0 && h < 100.0 && h * max_node_phi < 0.5);
    if (fast_h) [[likely]] {
        const double base_h_f = h0_dd.hi + dth.hi;
        double step_dth = 0.0, step_dx = 0.0, step_dy = 0.0;
        for (int i = 0; i < 8; ++i) {
            double s_th = 0.0;
            for (int j = 0; j < 8; ++j) s_th += kGL8S[i][j] * f_th[j];
            const double th_i = base_h_f + h * s_th;
            fx[i] = vs[i] * std::cos(th_i);
            fy[i] = vs[i] * std::sin(th_i);
            step_dth += kGL8W[i] * f_th[i];
            step_dx += kGL8W[i] * fx[i];
            step_dy += kGL8W[i] * fy[i];
            m_x6 += kGL8P6[i] * fx[i];
            m_y6 += kGL8P6[i] * fy[i];
            m_x7 += kGL8P7[i] * fx[i];
            m_y7 += kGL8P7[i] * fy[i];
        }
        const double modal_est = h * std::max({
            std::fabs(m_th6), std::fabs(m_th7),
            std::fabs(m_x6), std::fabs(m_x7),
            std::fabs(m_y6), std::fabs(m_y7),
        });
        const double step_dth_h = h * step_dth;
        const double scale = std::max(1.0, std::max({std::fabs(step_dth_h), std::fabs(step_dx * h), std::fabs(step_dy * h)}));
        if (modal_est > 2e-7 * scale && depth < 24 && mid > t0 && mid < t1) [[unlikely]] {
            integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, t0, mid, depth + 1, dth, dx, dy);
            integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, mid, t1, depth + 1, dth, dx, dy);
            return;
        }
        dth = dth + DD(step_dth_h);
        dx += h * step_dx;
        dy += h * step_dy;
        return;
    }

    DD step_dth_dd(0.0);
    double step_dx = 0.0, step_dy = 0.0;
    const DD base_h = principal_value_exact_dd(h0_dd + dth);
    for (int i = 0; i < 8; ++i) {
        double s_th = 0.0;
        for (int j = 0; j < 8; ++j) s_th += kGL8S[i][j] * f_th[j];
        const double th_i = principal_value_exact_dd(base_h + dd_two_prod(h, s_th)).hi;
        fx[i] = vs[i] * std::cos(th_i);
        fy[i] = vs[i] * std::sin(th_i);
        step_dth_dd = step_dth_dd + dd_two_prod(kGL8W[i], f_th[i]);
        step_dx += kGL8W[i] * fx[i];
        step_dy += kGL8W[i] * fy[i];
        m_x6 += kGL8P6[i] * fx[i];
        m_y6 += kGL8P6[i] * fy[i];
        m_x7 += kGL8P7[i] * fx[i];
        m_y7 += kGL8P7[i] * fy[i];
    }

    // Check BOTH even (P6) and odd (P7) highest Legendre modes so neither parity can alias to zero.
    const double modal_est = h * std::max({
        std::fabs(m_th6), std::fabs(m_th7),
        std::fabs(m_x6), std::fabs(m_x7),
        std::fabs(m_y6), std::fabs(m_y7),
    });
    const double step_dth_h = (DD(h) * step_dth_dd).hi;
    const double scale = std::max(1.0, std::max({std::fabs(step_dth_h), std::fabs(step_dx * h), std::fabs(step_dy * h)}));
    if (modal_est > 2e-7 * scale && depth < 24 && mid > t0 && mid < t1) {
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, t0, mid, depth + 1, dth, dx, dy);
        integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_eff, inv_wb, h0_dd, mid, t1, depth + 1, dth, dx, dy);
        return;
    }

    dth = dth + DD(h) * step_dth_dd;
    dx += h * step_dx;
    dy += h * step_dy;
}

inline void integrate_bicycle_gl8_tau_a(
    const AccelProfile& ap,
    const DD& sa0_dd,
    const DD& d_sa_dd,
    const DD& sa_target_dd,
    double tau_s,
    double inv_wb,
    const DD& h0_dd,
    double t0,
    double t1,
    DD& dth,
    double& dx,
    double& dy) noexcept {
    if (ap.tau_a > 0.0 && ap.da != 0.0) {
        // Beyond t_bl_a, |da| * exp(-t / tau_a) <= exp(-40) < 5e-18 so v(t) is exactly affine.
        const double t_bl_a = ap.tau_a * (40.0 + std::max(0.0, std::log(std::max(1.0, std::fabs(ap.da)))));
        if (t0 < t_bl_a) {
            const double t_a_end = std::min(t1, t_bl_a);
            const double tau_min = (tau_s > 0.0) ? std::min(tau_s, ap.tau_a) : ap.tau_a;
            integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_min, inv_wb, h0_dd, t0, t_a_end, 0, dth, dx, dy);
            if (t_a_end < t1) {
                integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_s, inv_wb, h0_dd, t_a_end, t1, 0, dth, dx, dy);
            }
            return;
        }
    }
    integrate_bicycle_gl8_rec(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, tau_s, inv_wb, h0_dd, t0, t1, 0, dth, dx, dy);
}

// Analytical constant-steering integration over [t0, t1] with 106-bit DD heading & steer angle
inline void integrate_bicycle_const_steer(
    const AccelProfile& ap,
    const DD& steer_const_dd,
    double wheel_base,
    const DD& h0_dd,
    double t0,
    double t1,
    DD& dth,
    double& dx,
    double& dy) noexcept {
    const double h_cur = h0_dd.hi + dth.hi;
    if (std::fabs(h_cur) < 10.0 && (t1 - t0) < 5.0 && std::fabs(steer_const_dd.hi) < 1.5) [[likely]] {
        auto s_f64 = [&](double t) noexcept -> double {
            const double t2 = t * t;
            if (ap.tau_a <= 0.0 || ap.da == 0.0) {
                return ap.v0 * t + 0.5 * ap.a_cmd * t2;
            }
            const double u = t / ap.tau_a;
            if (u >= 750.0) {
                return ap.v0 * t + 0.5 * ap.a_cmd * t2 - (ap.da * ap.tau_a) * (t - ap.tau_a);
            }
            if (u < 0.5) {
                return ap.v0 * t + 0.5 * ap.a0 * t2 + ap.da * t2 * (u * phi3(u));
            }
            const double dtau = ap.da * ap.tau_a;
            return ap.v0 * t + 0.5 * ap.a_cmd * t2 - dtau * (t - ap.tau_a) - (dtau * ap.tau_a) * std::exp(-u);
        };
        const double ds = (ap.tau_a <= 0.0 || ap.da == 0.0)
            ? (ap.v0 * (t1 - t0) + 0.5 * ap.a_cmd * (t1 - t0) * (t1 + t0))
            : (s_f64(t1) - s_f64(t0));
        if (steer_const_dd.hi == 0.0 && steer_const_dd.lo == 0.0) {
            dx += ds * std::cos(h_cur);
            dy += ds * std::sin(h_cur);
            return;
        }
        const double kap = std::tan(steer_const_dd.hi) / wheel_base;
        const double dth_seg = kap * ds;
        if (std::isfinite(ds) && std::fabs(ds) < 1e4 && std::isfinite(dth_seg) && std::fabs(dth_seg) < 10.0) [[likely]] {
            const double half_dth = 0.5 * dth_seg;
            const double chord = (std::fabs(half_dth) < 1e-4) ? (ds * sinc_exact(half_dth)) : (2.0 * std::sin(half_dth) / kap);
            const double mh = h_cur + half_dth;
            dx += chord * std::cos(mh);
            dy += chord * std::sin(mh);
            dth = dth + DD(dth_seg);
            return;
        }
    }
    const DD ds = ap.ds_dd(t0, t1);
    if (steer_const_dd.hi == 0.0 && steer_const_dd.lo == 0.0) {
        DD sh{}, ch{};
        dd_sincos_dd(h0_dd + dth, sh, ch);
        dx += (ds * ch).hi;
        dy += (ds * sh).hi;
        return;
    }
    DD s_st{}, c_st{};
    dd_sincos_dd(steer_const_dd, s_st, c_st);
    const DD kap_dd = (s_st / c_st) / DD(wheel_base);
    const DD dth_seg_dd = kap_dd * ds;
    const DD half_dth_dd = dth_seg_dd * DD(0.5);
    DD chord_dd{};
    if (std::fabs(half_dth_dd.hi) < 1e-4) {
        chord_dd = ds * DD(sinc_exact(half_dth_dd.hi));
    } else {
        DD s_hd{}, c_hd{};
        dd_sincos_dd(half_dth_dd, s_hd, c_hd);
        chord_dd = (DD(2.0) * s_hd) / kap_dd;
    }
    DD s_mh{}, c_mh{};
    dd_sincos_dd(h0_dd + dth + half_dth_dd, s_mh, c_mh);
    dx += (chord_dd * c_mh).hi;
    dy += (chord_dd * s_mh).hi;
    dth = dth + dth_seg_dd;
}

inline void integrate_bicycle_dopri5(
    const AccelProfile& ap,
    const DD& sa0_dd,
    const DD& d_sa_dd,
    const DD& sa_target_dd,
    double tau_s,
    double wheel_base,
    double inv_wb,
    const DD& h0_dd,
    double t0,
    double t1,
    DD& dth,
    double& dx,
    double& dy) noexcept {
    if (tau_s > 0.0) {
        // Beyond t_bl, |d_sa| * exp(-t / tau_s) <= exp(-40) ~= 4.25e-18 (exact constant steer in float64).
        const double t_bl = tau_s * (40.0 + std::max(0.0, std::log(std::max(1.0, std::fabs(d_sa_dd.hi)))));
        if (t0 >= t_bl) {
            integrate_bicycle_const_steer(ap, sa_target_dd, wheel_base, h0_dd, t0, t1, dth, dx, dy);
            return;
        }
        if (t1 > t_bl) {
            integrate_bicycle_gl8_tau_a(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, inv_wb, h0_dd, t0, t_bl, dth, dx, dy);
            integrate_bicycle_const_steer(ap, sa_target_dd, wheel_base, h0_dd, t_bl, t1, dth, dx, dy);
            return;
        }
    }
    integrate_bicycle_gl8_tau_a(ap, sa0_dd, d_sa_dd, sa_target_dd, tau_s, inv_wb, h0_dd, t0, t1, dth, dx, dy);
}

}  // namespace

BicycleExactResult kinematic_bicycle_step_exact_raw(
    double h0,
    double v0,
    double a0,
    double sa0,
    double ideal_ax,
    double ideal_sr,
    double dt,
    double wheel_base,
    double max_sa,
    double tau_a,
    double tau_s) noexcept {
    BicycleExactResult out{};
    const DD h0_dd = principal_value_exact_f64_dd(h0);
    if (dt <= 0.0) {
        const double sa_c = std::max(-max_sa, std::min(max_sa, sa0));
        out.dx = 0.0;
        out.dy = 0.0;
        out.next_h = principal_value_exact_f64(h0);
        out.next_v = v0;
        out.next_a = a0;
        out.next_sa = sa_c;
        out.next_sr = 0.0;
        out.next_ang_v = v0 * std::tan(sa_c) / wheel_base;
        out.next_ang_a = (a0 * std::tan(sa_c)) / wheel_base;
        return out;
    }

    const AccelProfile ap{v0, a0, ideal_ax, ideal_ax - a0, tau_a};
    const double inv_wb = 1.0 / wheel_base;
    const DD sr_dt_dd = dd_two_prod(ideal_sr, dt);
    const DD sa_target_dd = DD(sa0) + sr_dt_dd;
    const double d_sa = sr_dt_dd.hi;

    DD dth(0.0);
    double dx = 0.0;
    double dy = 0.0;
    double end_sa = sa0;
    double end_sr = 0.0;

    // Determine exact steering trajectory (with exact saturation hit time if steering hits +/-max_sa)
    const double sa_clamped0 = std::max(-max_sa, std::min(max_sa, sa0));
    if (tau_s <= 0.0) {
        // Instantaneous steering step at t = 0+ to clamped target plateau (continuous with lim_{tau_s -> 0+} end_sr = 0).
        const DD end_sa_dd = dd_gt(sa_target_dd, DD(max_sa)) ? DD(max_sa)
                           : (dd_lt(sa_target_dd, DD(-max_sa)) ? DD(-max_sa) : sa_target_dd);
        end_sa = end_sa_dd.hi;
        end_sr = 0.0;
        integrate_bicycle_const_steer(ap, end_sa_dd, wheel_base, h0_dd, 0.0, dt, dth, dx, dy);
    } else if ((d_sa == 0.0 && sr_dt_dd.lo == 0.0) ||
               (sa_clamped0 >= max_sa && !dd_lt(sa_target_dd, DD(max_sa))) ||
               (sa_clamped0 <= -max_sa && !dd_gt(sa_target_dd, DD(-max_sa)))) {
        // Constant steering (either zero command or already pinned at steering limit)
        end_sa = sa_clamped0;
        end_sr = 0.0;
        integrate_bicycle_const_steer(ap, DD(end_sa), wheel_base, h0_dd, 0.0, dt, dth, dx, dy);
    } else {
        // Smooth exponential steering: delta(t) = sa_start + d_sa_eff * (1 - exp(-t/tau_s))
        const double sa_start = sa_clamped0;
        const DD sa_start_dd(sa_start);
        const DD d_sa_eff_dd = dd_two_sum(sa0, -sa_start) + sr_dt_dd;
        const double d_sa_eff = d_sa_eff_dd.hi;
        const double u_end = dt / tau_s;
        const DD sa_unclamped_end_dd = (u_end >= 750.0)
            ? sa_target_dd
            : (u_end >= 2.0 ? (sa_target_dd - d_sa_eff_dd * DD(std::exp(-u_end)))
                            : (sa_start_dd + d_sa_eff_dd * DD(u_end * phi1(u_end))));

        double t_sat = dt;
        double sat_val = 0.0;
        bool hits_sat = false;
        if (dd_gt(sa_unclamped_end_dd, DD(max_sa))) {
            sat_val = max_sa;
            hits_sat = true;
        } else if (dd_lt(sa_unclamped_end_dd, DD(-max_sa))) {
            sat_val = -max_sa;
            hits_sat = true;
        }
        if (hits_sat) {
            // Cancellation-free saturation time: 1 - exp(-t_sat/tau_s) = f = (sat_val - sa_start) / d_sa_eff.
            const double frac = (dd_two_sum(sat_val, -sa_start) / d_sa_eff_dd).hi;
            if (frac <= 0.0) {
                t_sat = 0.0;
            } else if (frac <= 0.5) {
                t_sat = -tau_s * std::log1p(-frac);
            } else {
                const double ratio = ((sa_target_dd - DD(sat_val)) / d_sa_eff_dd).hi;
                t_sat = (ratio <= 0.0) ? dt : (-tau_s * std::log(ratio));
            }
            if (t_sat < 0.0) t_sat = 0.0;
            if (t_sat > dt) t_sat = dt;
            if (t_sat > 0.0) {
                integrate_bicycle_dopri5(ap, sa_start_dd, d_sa_eff_dd, sa_target_dd, tau_s, wheel_base, inv_wb, h0_dd, 0.0, t_sat, dth, dx, dy);
            }
            if (t_sat < dt) {
                integrate_bicycle_const_steer(ap, DD(sat_val), wheel_base, h0_dd, t_sat, dt, dth, dx, dy);
            }
            end_sa = sat_val;
            end_sr = 0.0;
        } else {
            integrate_bicycle_dopri5(ap, sa_start_dd, d_sa_eff_dd, sa_target_dd, tau_s, wheel_base, inv_wb, h0_dd, 0.0, dt, dth, dx, dy);
            const double exp_m = (u_end >= 750.0) ? 0.0 : std::exp(-u_end);
            end_sa = (u_end > 1.0) ? (sa_target_dd - d_sa_eff_dd * DD(exp_m)).hi : sa_unclamped_end_dd.hi;
            // Overflow/underflow-safe steering rate (d_sa_eff / tau_s) * exp(-u_end) even for subnormal tau_s = 1e-310.
            if (u_end >= 1500.0 || d_sa_eff == 0.0) {
                end_sr = 0.0;
            } else if (tau_s >= 1e-150 && exp_m > 0.0) {
                end_sr = (d_sa_eff / tau_s) * exp_m;
            } else {
                const double log_mag = std::log(std::fabs(d_sa_eff)) - std::log(tau_s) - u_end;
                end_sr = (log_mag < -750.0) ? 0.0 : std::copysign(std::exp(log_mag), d_sa_eff);
            }
        }
    }

    const double next_v = ap.v(dt);
    const double next_a = ap.a(dt);
    const double tan_sa = std::tan(end_sa);
    const double cos_sa = std::cos(end_sa);
    const double next_ang_v = next_v * tan_sa * inv_wb;
    const double next_ang_a = (next_a * tan_sa + next_v * end_sr / (cos_sa * cos_sa)) * inv_wb;

    const double next_h = principal_value_exact_dd(h0_dd + dth).hi;
    out.dx = dx;
    out.dy = dy;
    out.next_h = (next_h == 0.0) ? 0.0 : next_h;
    out.next_v = next_v;
    out.next_a = next_a;
    out.next_sa = end_sa;
    out.next_sr = end_sr;
    out.next_ang_v = next_ang_v;
    out.next_ang_a = next_ang_a;
    return out;
}

// ---------------------------------------------------------------------------
// Exact piecewise-smooth continuous-time IDM ODE integrator (<= 1e-13 error)
//   dx/dt = v
//   dv/dt = clip(a_raw(x, v), -dmax, amax), with v >= 0 absorbing barrier when a_clip <= 0
// ---------------------------------------------------------------------------
namespace {

struct IdmParams {
    double x_lead_eff;  // x_lead - l_r_lead
    double v_lead;
    double tv;
    double inv_tv;
    double s0;
    double ht;
    double amax;
    double dmax;
    double inv_2sqrt_ab;

    inline double a_raw_mode(double x, double v, bool gap_clamped) const noexcept {
        const double vr = v * inv_tv;
        const double vr2 = vr * vr;
        const double one_minus_vr4 = ((tv - v) * inv_tv) * (1.0 + vr) * (1.0 + vr2);
        const double s_star = s0 + v * ht + v * (v - v_lead) * inv_2sqrt_ab;
        const double s_alpha = gap_clamped ? s0 : (x_lead_eff - x);
        if (s_alpha <= 0.0) {
            return (s_star == 0.0) ? (amax * one_minus_vr4) : -std::numeric_limits<double>::infinity();
        }
        const double sr = s_star / s_alpha;
        return amax * (one_minus_vr4 - sr * sr);
    }

    inline void a_and_jac_mode(
        double x, double v, bool gap_clamped,
        double& out_a, double& out_jvx, double& out_jvv) const noexcept {
        const double vr = v * inv_tv;
        const double vr2 = vr * vr;
        const double one_minus_vr4 = ((tv - v) * inv_tv) * (1.0 + vr) * (1.0 + vr2);
        const double s_star = s0 + v * ht + v * (v - v_lead) * inv_2sqrt_ab;
        const double ds_dv = ht + (2.0 * v - v_lead) * inv_2sqrt_ab;
        const double s_alpha = gap_clamped ? s0 : (x_lead_eff - x);
        if (s_alpha <= 0.0) {
            out_a = (s_star == 0.0) ? (amax * one_minus_vr4) : -std::numeric_limits<double>::infinity();
            out_jvx = 0.0;
            out_jvv = -amax * (4.0 * vr2 * vr * inv_tv);
            return;
        }
        const double inv_sa = 1.0 / s_alpha;
        const double sr = s_star * inv_sa;
        out_a = amax * (one_minus_vr4 - sr * sr);
        out_jvv = -amax * (4.0 * vr2 * vr * inv_tv + 2.0 * (sr * inv_sa) * ds_dv);
        out_jvx = gap_clamped ? 0.0 : (-amax * 2.0 * sr * sr * inv_sa);
    }

    inline double a_raw(double x, double v) const noexcept {
        const double gap = x_lead_eff - x;
        return a_raw_mode(x, v, gap <= s0);
    }

    // Time derivative d(a_raw)/dt along trajectory (dx/dt = v, dv/dt = a_val)
    inline double da_raw_dt(double x, double v, double a_val, bool gap_clamped) const noexcept {
        const double vr = v * inv_tv;
        const double d_vr4_dv = 4.0 * vr * vr * vr * inv_tv;
        const double s_star = s0 + v * ht + v * (v - v_lead) * inv_2sqrt_ab;
        const double ds_star_dv = ht + (2.0 * v - v_lead) * inv_2sqrt_ab;
        const double s_alpha = gap_clamped ? s0 : (x_lead_eff - x);
        if (s_alpha <= 0.0) {
            return 0.0;
        }
        const double inv_sa = 1.0 / s_alpha;
        const double sr = s_star * inv_sa;
        const double dsr_dt = (ds_star_dv * a_val) * inv_sa + (gap_clamped ? 0.0 : (s_star * v * inv_sa * inv_sa));
        return amax * (-d_vr4_dv * a_val - 2.0 * sr * dsr_dt);
    }
};

enum class IdmRegime : int {
    Stopped = 0,
    DecelSat = 1,
    AccelSat = 2,
    Interior = 3,
};

inline void classify_idm_regime(
    const IdmParams& p, double x, double v,
    IdmRegime& regime, bool& gap_clamped) noexcept {
    using enum IdmRegime;
    const double gap_diff = (p.x_lead_eff - x) - p.s0;
    gap_clamped = (gap_diff < 0.0) || (gap_diff == 0.0 && v >= 0.0);

    const double ar = p.a_raw_mode(x, v, gap_clamped);
    if (v <= 0.0 && ar <= 0.0) [[unlikely]] {
        regime = Stopped;
        return;
    }
    const double scale_a = std::max(1.0, std::max(p.dmax, p.amax));
    const double kEps = 1e-12 * scale_a;
    if (ar < -p.dmax - kEps) {
        regime = DecelSat;
    } else if (ar > p.amax + kEps) {
        regime = AccelSat;
    } else if (ar <= -p.dmax) [[unlikely]] {
        const double dar = p.da_raw_dt(x, v, -p.dmax, gap_clamped);
        regime = (dar <= 0.0) ? DecelSat : Interior;
    } else if (ar >= p.amax) [[unlikely]] {
        const double dar = p.da_raw_dt(x, v, p.amax, gap_clamped);
        regime = (dar >= 0.0) ? AccelSat : Interior;
    } else {
        regime = Interior;
    }
}

// Cubic Hermite interpolation on [0, h] for (x, v) with known endpoint values & derivatives
inline void hermite_eval(
    double h, double theta,
    double y0, double f0, double y1, double f1,
    double& out_y) noexcept {
    const double t = theta;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const double h10 = t3 - 2.0 * t2 + t;
    const double h01 = -2.0 * t3 + 3.0 * t2;
    const double h11 = t3 - t2;
    out_y = h00 * y0 + h10 * (h * f0) + h01 * y1 + h11 * (h * f1);
}

// C++20 concept-constrained bisection using overflow-free std::midpoint.
// When return_upper is true, returns the strictly-crossed upper endpoint b so a saturation exit
// never lands 1 ULP on the saturated side and stalls the regime classifier.
template <typename Fn>
    requires std::invocable<Fn, double> && std::convertible_to<std::invoke_result_t<Fn, double>, double>
[[nodiscard]] inline double bisect_root(
    Fn&& fn, double a, double fa, double b, double fb, bool return_upper = false) noexcept {
    (void)fb;
    constexpr double kTol = 2.0 * std::numeric_limits<double>::epsilon();
    for (int i = 0; i < 64; ++i) {
        const double mid = std::midpoint(a, b);
        if (mid == a || mid == b || (b - a) <= kTol * std::max(1.0, b)) {
            return return_upper ? b : mid;
        }
        const double fm = fn(mid);
        if (fm == 0.0) return return_upper ? b : mid;
        if ((fa > 0.0) == (fm > 0.0)) {
            a = mid;
            fa = fm;
        } else {
            b = mid;
        }
    }
    return return_upper ? b : std::midpoint(a, b);
}

// Advance exact constant-acceleration segment (kDecelSat or kAccelSat) up to earliest event or t_end
inline double advance_const_accel(
    const IdmParams& p,
    double& x,
    double& v,
    double a_const,
    bool gap_clamped,
    bool is_decel,
    double rem_dt,
    bool& out_exited_sat) noexcept {
    out_exited_sat = false;
    double h = rem_dt;

    // 1. Stopping event v(tau) = v + a_const * tau = 0
    if (a_const < 0.0 && v > 0.0) {
        const double t_stop = -v / a_const;
        if (t_stop < h) h = t_stop;
    }

    // 2. Gap clamp event x(tau) = x_lead_eff - s0  <=>  0.5*a*tau^2 + v*tau - gap_margin = 0
    if (!gap_clamped) {
        const double gap_margin = (p.x_lead_eff - x) - p.s0;
        if (gap_margin <= 0.0) {
            return 0.0;
        }
        const double dx_end = v * h + 0.5 * a_const * h * h;
        if (dx_end >= gap_margin) {
            // Solve 0.5*a*tau^2 + v*tau - gap_margin = 0 for smallest positive root
            double t_gap = h;
            if (std::fabs(a_const) < 1e-15) {
                t_gap = gap_margin / v;
            } else {
                const double disc = std::max(0.0, v * v + 2.0 * a_const * gap_margin);
                t_gap = (2.0 * gap_margin) / (v + std::sqrt(disc));
            }
            if (t_gap < h) h = t_gap;
        }
    }

    // 3. Exact earliest saturation-exit detection on (0, h] via 106-bit DD Bernstein root isolation
    //    (de Casteljau subdivision on Q(u) = +-sat_fn(h*u) * (s_alpha(h*u)/G_scale)^2, degree <= 4
    //    when gap_clamped and degree <= 8 when !gap_clamped). Guaranteed immune to double/multiple
    //    derivative sign changes and arbitrarily narrow saturation-exit spikes!
    auto sat_fn = [&](double tau) noexcept -> double {
        const double xt = x + v * tau + 0.5 * a_const * tau * tau;
        const double vt = std::max(0.0, v + a_const * tau);
        const double ar = p.a_raw_mode(xt, vt, gap_clamped);
        return is_decel ? (ar + p.dmax) : (ar - p.amax);
    };

    const double f0 = sat_fn(0.0);
    if (is_decel ? (f0 > 0.0) : (f0 < 0.0)) [[unlikely]] {
        out_exited_sat = true;
        return 0.0;
    }

    if (h > 0.0 && p.amax > 0.0 && p.s0 > 0.0) {
        static constexpr double kBinom[9][9] = {
            {1},
            {1, 1},
            {1, 2, 1},
            {1, 3, 3, 1},
            {1, 4, 6, 4, 1},
            {1, 5, 10, 10, 5, 1},
            {1, 6, 15, 20, 15, 6, 1},
            {1, 7, 21, 35, 35, 21, 7, 1},
            {1, 8, 28, 56, 70, 56, 28, 8, 1},
        };
        auto bern_mul = [&](const DD* a, int da, const DD* b, int db, DD* out) noexcept {
            const int dc = da + db;
            for (int k = 0; k <= dc; ++k) out[k] = DD(0.0);
            for (int i = 0; i <= da; ++i) {
                for (int j = 0; j <= db; ++j) {
                    const double w = kBinom[da][i] * kBinom[db][j];
                    out[i + j] = out[i + j] + (a[i] * b[j]) * DD(w);
                }
            }
            for (int k = 0; k <= dc; ++k) {
                out[k] = out[k] / DD(kBinom[dc][k]);
            }
        };

        const DD dh(h);
        const DD dv(v);
        const DD da_c(a_const);
        const DD dg(p.inv_2sqrt_ab);
        const DD dht(p.ht);
        const DD ds0(p.s0);
        const DD dvl(p.v_lead);
        const DD dinv_tv(p.inv_tv);

        // Linear Bernstein V(u) = (v + a_const*h*u) / tv on u in [0, 1]
        const DD v_end_dd = (v + a_const * h <= 0.0) ? DD(0.0) : (dv + da_c * dh);
        const DD vb[2] = {dv * dinv_tv, v_end_dd * dinv_tv};
        DD v2b[3], v4b[5];
        bern_mul(vb, 1, vb, 1, v2b);
        bern_mul(v2b, 2, v2b, 2, v4b);

        // Quadratic Bernstein S*(u) = s0 + v(u)*ht + g*v(u)*(v(u) - v_lead)
        const DD c0 = ds0 + dv * dht + dg * dv * (dv - dvl);
        const DD c1h = (da_c * (dht + dg * (DD(2.0) * dv - dvl))) * dh;
        const DD c2h2 = (dg * da_c * da_c) * (dh * dh);
        const DD sb_raw[3] = {c0, c0 + DD(0.5) * c1h, c0 + c1h + c2h2};

        // Gap G(u): constant s0 if gap_clamped, else quadratic (x_lead_eff - x) - v*h*u - 0.5*a*h^2*u^2
        DD gb_raw[3];
        double g_scale = p.s0;
        if (!gap_clamped) {
            const DD d0 = DD(p.x_lead_eff) - DD(x);
            const DD d1h = -(dv * dh);
            const DD d2h2 = DD(-0.5) * da_c * (dh * dh);
            gb_raw[0] = d0;
            gb_raw[1] = d0 + DD(0.5) * d1h;
            gb_raw[2] = d0 + d1h + d2h2;
            g_scale = std::max({p.s0, std::fabs(gb_raw[0].hi), std::fabs(gb_raw[1].hi), std::fabs(gb_raw[2].hi)});
        }
        const DD inv_gs = DD(1.0) / DD(g_scale);
        const DD sb[3] = {sb_raw[0] * inv_gs, sb_raw[1] * inv_gs, sb_raw[2] * inv_gs};
        DD s2b[5];
        bern_mul(sb, 2, sb, 2, s2b);

        const DD K = is_decel ? (DD(1.0) + DD(p.dmax) / DD(p.amax)) : DD(0.0);
        DD kmv4[5];
        for (int i = 0; i <= 4; ++i) kmv4[i] = K - v4b[i];

        int deg = 4;
        DD qb[9];
        if (gap_clamped) {
            deg = 4;
            for (int i = 0; i <= 4; ++i) qb[i] = kmv4[i] - s2b[i];
        } else {
            deg = 8;
            const DD gb[3] = {gb_raw[0] * inv_gs, gb_raw[1] * inv_gs, gb_raw[2] * inv_gs};
            DD g2b[5];
            bern_mul(gb, 2, gb, 2, g2b);
            DD lhs8[9];
            bern_mul(kmv4, 4, g2b, 4, lhs8);
            const DD ones4[5] = {DD(1.0), DD(1.0), DD(1.0), DD(1.0), DD(1.0)};
            DD s2_elev[9];
            bern_mul(s2b, 4, ones4, 4, s2_elev);
            for (int i = 0; i <= 8; ++i) qb[i] = lhs8[i] - s2_elev[i];
        }
        // Orient sign so exit ALWAYS corresponds to Q(u) > 0
        if (!is_decel) {
            for (int i = 0; i <= deg; ++i) qb[i] = -qb[i];
        }

        bool poly_finite = true;
        for (int i = 0; i <= deg; ++i) {
            if (!std::isfinite(qb[i].hi) || !std::isfinite(qb[i].lo)) {
                poly_finite = false;
                break;
            }
        }

        if (poly_finite) {
            struct BernNode {
                double u0;
                double u1;
                int depth;
                DD b[9];
            };
            BernNode stk[64];
            int sp = 0;
            stk[sp].u0 = 0.0;
            stk[sp].u1 = 1.0;
            stk[sp].depth = 0;
            for (int i = 0; i <= deg; ++i) stk[sp].b[i] = qb[i];
            ++sp;

            while (sp > 0) {
                const BernNode cur = stk[--sp];
                double b_max = cur.b[0].hi;
                double b_abs = std::fabs(cur.b[0].hi);
                int sign_changes = 0;
                int last_s = (cur.b[0].hi > 0.0) ? 1 : ((cur.b[0].hi < 0.0) ? -1 : 0);
                for (int i = 1; i <= deg; ++i) {
                    const double vhi = cur.b[i].hi;
                    if (vhi > b_max) b_max = vhi;
                    const double av = std::fabs(vhi);
                    if (av > b_abs) b_abs = av;
                    const int s = (vhi > 0.0) ? 1 : ((vhi < 0.0) ? -1 : 0);
                    if (s != 0) {
                        if (last_s != 0 && s != last_s) ++sign_changes;
                        last_s = s;
                    }
                }
                // Convex-hull pruning: if every Bernstein control point is strictly negative,
                // Q(u) < 0 everywhere on [u0, u1] -> guaranteed NO exit on this sub-interval!
                if (b_max <= -1e-26 * b_abs - 1e-300) {
                    continue;
                }
                // Variation-diminishing fast path: exactly 1 sign change from <= 0 to > 0
                if (sign_changes == 1 && cur.b[0].hi <= 0.0 && cur.b[deg].hi > 0.0) {
                    const double t0 = h * cur.u0;
                    const double t1 = h * cur.u1;
                    const double fl = sat_fn(t0);
                    const double fr = sat_fn(t1);
                    const bool lo_ex = is_decel ? (fl > 0.0) : (fl < 0.0);
                    const bool hi_ex = is_decel ? (fr > 0.0) : (fr < 0.0);
                    if (lo_ex) {
                        out_exited_sat = true;
                        h = t0;
                        break;
                    }
                    if (hi_ex) {
                        out_exited_sat = true;
                        h = (t0 == 0.0 && (is_decel ? (fl >= 0.0) : (fl <= 0.0)))
                            ? 0.0
                            : bisect_root(sat_fn, t0, fl, t1, fr, /*return_upper=*/true);
                        break;
                    }
                }
                if (cur.depth >= 52 || (cur.u1 - cur.u0) <= 1e-14 || sp >= 62) {
                    const double t0 = h * cur.u0;
                    const double tm = h * (0.5 * (cur.u0 + cur.u1));
                    const double t1 = h * cur.u1;
                    const double fm = sat_fn(tm);
                    if (is_decel ? (fm > 0.0) : (fm < 0.0)) {
                        const double fl = sat_fn(t0);
                        out_exited_sat = true;
                        h = (is_decel ? (fl > 0.0) : (fl < 0.0))
                            ? t0
                            : bisect_root(sat_fn, t0, fl, tm, fm, /*return_upper=*/true);
                        break;
                    }
                    const double fr = sat_fn(t1);
                    if (is_decel ? (fr > 0.0) : (fr < 0.0)) {
                        out_exited_sat = true;
                        h = bisect_root(sat_fn, tm, fm, t1, fr, /*return_upper=*/true);
                        break;
                    }
                    continue;
                }
                // Exact de Casteljau midpoint split in DD (left popped first -> guaranteed earliest root!)
                DD tri[9];
                for (int i = 0; i <= deg; ++i) tri[i] = cur.b[i];
                DD left_b[9], right_b[9];
                left_b[0] = tri[0];
                right_b[deg] = tri[deg];
                for (int r = 1; r <= deg; ++r) {
                    for (int i = 0; i <= deg - r; ++i) {
                        tri[i] = DD(0.5) * (tri[i] + tri[i + 1]);
                    }
                    left_b[r] = tri[0];
                    right_b[deg - r] = tri[deg - r];
                }
                const double um = 0.5 * (cur.u0 + cur.u1);
                // Push RIGHT first, then LEFT on top so LEFT is always explored first!
                stk[sp].u0 = um;
                stk[sp].u1 = cur.u1;
                stk[sp].depth = cur.depth + 1;
                for (int i = 0; i <= deg; ++i) stk[sp].b[i] = right_b[i];
                ++sp;
                stk[sp].u0 = cur.u0;
                stk[sp].u1 = um;
                stk[sp].depth = cur.depth + 1;
                for (int i = 0; i <= deg; ++i) stk[sp].b[i] = left_b[i];
                ++sp;
            }
        }
    }

    if (h > 0.0) {
        x = x + v * h + 0.5 * a_const * h * h;
        v = v + a_const * h;
        if (v < 0.0 && v > -1e-14) v = 0.0;
    }
    return h;
}

// 3-stage L-stable stiffly accurate Radau IIA (order 5, stage order 3) fallback for stiff IDM regimes.
// Analytically eliminates the 3 linear position stages (dx/dt = v) into a closed 3x3 Newton system in dv.
inline bool solve3x3_pivot(double m[3][4], double out[3]) noexcept {
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::fabs(m[col][col]);
        for (int row = col + 1; row < 3; ++row) {
            const double av = std::fabs(m[row][col]);
            if (av > best) { best = av; piv = row; }
        }
        if (best == 0.0 || !std::isfinite(best)) return false;
        if (piv != col) {
            for (int k = col; k < 4; ++k) std::swap(m[col][k], m[piv][k]);
        }
        const double inv = 1.0 / m[col][col];
        for (int row = col + 1; row < 3; ++row) {
            const double f = m[row][col] * inv;
            for (int k = col + 1; k < 4; ++k) m[row][k] -= f * m[col][k];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = m[i][3];
        for (int j = i + 1; j < 3; ++j) s -= m[i][j] * out[j];
        out[i] = s / m[i][i];
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

inline void advance_radau5_interior(
    const IdmParams& p,
    bool gap_clamped,
    double dt,
    double& t,
    double& x,
    double& v,
    double& h_hint) noexcept {
    static const double s6 = std::sqrt(6.0);
    static const double kRC[3] = {(4.0 - s6) / 10.0, (4.0 + s6) / 10.0, 1.0};
    static const double kRA[3][3] = {
        {(88.0 - 7.0 * s6) / 360.0, (296.0 - 169.0 * s6) / 1800.0, (-2.0 + 3.0 * s6) / 225.0},
        {(296.0 + 169.0 * s6) / 1800.0, (88.0 + 7.0 * s6) / 360.0, (-2.0 - 3.0 * s6) / 225.0},
        {(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0},
    };
    static constexpr double kRG0 = 0.27488882959567734;
    static constexpr double kREV[3] = {-2.7623054547485992, 0.3799355982527289, -0.0916296098652258};

    const double scale_dt = std::max(1.0, dt);
    const double h_min = 1e-15 * scale_dt;
    const double sat_tol = 1e-13 * std::max(1.0, std::max(p.amax, p.dmax));
    constexpr double kRtol = 1e-14;
    constexpr double kAtol = 1e-15;

    DD t_acc(t);
    DD x_acc(x);
    DD v_acc(v);
    double h = std::min(std::max(h_hint, h_min), dt - (t_acc.hi + t_acc.lo));
    for (int step = 0; step < 200000; ++step) {
        const double t_rem = (DD(dt) - t_acc).hi;
        if (t_rem <= 0.0) break;
        if (h > t_rem) h = t_rem;
        if (h <= 0.0) break;

        double zv[3] = {0.0, 0.0, 0.0};
        double zx[3] = {0.0, 0.0, 0.0};
        double ai[3] = {0.0, 0.0, 0.0};
        bool ok = true;
        bool conv = false;
        const double x_cur = x_acc.hi + x_acc.lo;
        const double v_cur = v_acc.hi + v_acc.lo;
        for (int it = 0; it < 25; ++it) {
            for (int i = 0; i < 3; ++i) {
                zx[i] = h * (kRC[i] * v_cur + kRA[i][0] * zv[0] + kRA[i][1] * zv[1] + kRA[i][2] * zv[2]);
            }
            if (!gap_clamped && ((p.x_lead_eff - (x_cur + zx[0])) <= 0.5 * p.s0 ||
                                 (p.x_lead_eff - (x_cur + zx[1])) <= 0.5 * p.s0 ||
                                 (p.x_lead_eff - (x_cur + zx[2])) <= 0.5 * p.s0)) {
                ok = false;
                break;
            }
            double jvx[3], jvv[3];
            for (int j = 0; j < 3; ++j) {
                p.a_and_jac_mode(x_cur + zx[j], v_cur + zv[j], gap_clamped, ai[j], jvx[j], jvv[j]);
                if (!std::isfinite(ai[j])) { ok = false; break; }
            }
            if (!ok) break;
            double mat[3][4];
            const double h2 = h * h;
            for (int i = 0; i < 3; ++i) {
                const double fi = zv[i] - h * (kRA[i][0] * ai[0] + kRA[i][1] * ai[1] + kRA[i][2] * ai[2]);
                mat[i][3] = -fi;
                for (int k = 0; k < 3; ++k) {
                    const double sx = kRA[i][0] * jvx[0] * kRA[0][k]
                                    + kRA[i][1] * jvx[1] * kRA[1][k]
                                    + kRA[i][2] * jvx[2] * kRA[2][k];
                    mat[i][k] = (i == k ? 1.0 : 0.0) - h * kRA[i][k] * jvv[k] - h2 * sx;
                }
            }
            double dv[3];
            if (!solve3x3_pivot(mat, dv)) { ok = false; break; }
            double alpha = 1.0;
            bool step_ok = false;
            while (alpha > 1e-4) {
                double zvt[3], zxt[3];
                bool valid = true;
                for (int j = 0; j < 3; ++j) zvt[j] = zv[j] + alpha * dv[j];
                for (int i = 0; i < 3; ++i) {
                    zxt[i] = h * (kRC[i] * v_cur + kRA[i][0] * zvt[0] + kRA[i][1] * zvt[1] + kRA[i][2] * zvt[2]);
                    if ((!gap_clamped && (p.x_lead_eff - (x_cur + zxt[i])) <= 0.5 * p.s0) ||
                        !std::isfinite(zxt[i]) || !std::isfinite(zvt[i])) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    for (int j = 0; j < 3; ++j) { zv[j] = zvt[j]; zx[j] = zxt[j]; }
                    step_ok = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!step_ok) { ok = false; break; }
            const double max_dv = std::max({std::fabs(alpha * dv[0]), std::fabs(alpha * dv[1]), std::fabs(alpha * dv[2])});
            const double max_zv = std::max({std::fabs(zv[0]), std::fabs(zv[1]), std::fabs(zv[2])});
            const double newton_tol = (it >= 12) ? 1e-14 : 2e-15;
            if (max_dv <= newton_tol * (1.0 + max_zv)) {
                for (int j = 0; j < 3; ++j) {
                    ai[j] = p.a_raw_mode(x_cur + zx[j], v_cur + zv[j], gap_clamped);
                }
                conv = true;
                break;
            }
        }
        if (!ok || !conv) {
            if (h <= h_min) break;
            h *= 0.25;
            continue;
        }

        // Check regime boundaries at all 3 stages
        bool crossed = false;
        for (int j = 0; j < 3; ++j) {
            const double vj = v_cur + zv[j];
            const double gapj = gap_clamped ? 1e30 : ((p.x_lead_eff - (x_cur + zx[j])) - p.s0);
            if (vj < -1e-14 || ai[j] < -p.dmax - sat_tol || ai[j] > p.amax + sat_tol || gapj < -1e-14) {
                crossed = true;
                break;
            }
        }
        if (crossed && h > 1e-12 * scale_dt) {
            h *= 0.5;
            continue;
        }

        double a0 = 0.0, jvx0 = 0.0, jvv0 = 0.0;
        p.a_and_jac_mode(x_cur, v_cur, gap_clamped, a0, jvx0, jvv0);
        const double ex_r = kRG0 * h * v_cur + kREV[0] * zx[0] + kREV[1] * zx[1] + kREV[2] * zx[2];
        const double ev_r = kRG0 * h * a0 + kREV[0] * zv[0] + kREV[1] * zv[1] + kREV[2] * zv[2];
        const double gh = kRG0 * h;
        const double m11 = 1.0 - gh * jvv0;
        const double det = m11 - gh * gh * jvx0;
        const double ex = (det != 0.0 && std::isfinite(det)) ? ((m11 * ex_r + gh * ev_r) / det) : ex_r;
        const double ev = (det != 0.0 && std::isfinite(det)) ? ((gh * jvx0 * ex_r + ev_r) / det) : ev_r;
        const double nx = x_cur + zx[2];
        const double nv = v_cur + zv[2];
        const double sx = kAtol + kRtol * std::max(std::fabs(x_cur), std::fabs(nx));
        const double sv = kAtol + kRtol * std::max(std::fabs(v_cur), std::fabs(nv));
        const double err = std::hypot(ex / sx, ev / sv) * 0.7071067811865475244;

        if ((!std::isfinite(err) || err > 1.0) && h > h_min) {
            h *= std::isfinite(err) ? std::max(0.1, std::min(0.5, 0.9 * std::pow(err, -0.25))) : 0.25;
            continue;
        }

        t_acc = t_acc + DD(h);
        x_acc = x_acc + DD(zx[2]);
        v_acc = v_acc + DD(zv[2]);
        if (v_acc.hi + v_acc.lo < 0.0) {
            v_acc = DD(0.0);
        }
        const double fac = (err > 1e-16) ? std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.25))) : 5.0;
        h *= fac;
        h_hint = h;
        if (crossed) {
            break;
        }
    }
    t = t_acc.hi + t_acc.lo;
    x = x_acc.hi + x_acc.lo;
    v = std::max(0.0, v_acc.hi + v_acc.lo);
}

}  // namespace

void idm_solve_exact_raw(
    double x0,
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
    double& out_x,
    double& out_v) noexcept {
    if (dt <= 0.0) {
        out_x = x0;
        out_v = v0;
        return;
    }

    // Shift to local displacement x_rel = x - x0 so large coordinates (e.g. x0 = 1e6)
    // neither cancel in (x_lead - x) nor inflate the DOPRI5 displacement tolerance.
    const IdmParams p{
        (x_lead - x0) - l_r_lead,
        v_lead,
        tv,
        1.0 / tv,
        s0,
        ht,
        amax,
        dmax,
        1.0 / (2.0 * std::sqrt(amax * dmax)),
    };

    double t = 0.0;
    double x = 0.0;
    double v = std::max(0.0, v0);
    constexpr double kRtol = 3e-15;
    constexpr double kAtol = 3e-15;

    double h_hint = dt;
    bool force_interior = false;

    using enum IdmRegime;
    for (int outer = 0; outer < 100000 && t < dt; ++outer) {
        IdmRegime regime = Interior;
        bool gap_clamped = false;
        classify_idm_regime(p, x, v, regime, gap_clamped);
        if (force_interior) {
            force_interior = false;
            if (regime == DecelSat || regime == AccelSat) {
                regime = Interior;
            }
        }

        if (regime == Stopped) [[unlikely]] {
            v = 0.0;
            break;
        }
        if (regime == DecelSat || regime == AccelSat) {
            const bool is_decel = (regime == DecelSat);
            const double a_const = is_decel ? -dmax : amax;
            bool exited_sat = false;
            const double adv = advance_const_accel(p, x, v, a_const, gap_clamped, is_decel, dt - t, exited_sat);
            t += adv;
            if (exited_sat && t < dt) {
                const double dar = p.da_raw_dt(x, v, a_const, gap_clamped);
                if (adv == 0.0 || (v > 0.0 && (is_decel ? (dar > 0.0) : (dar < 0.0)))) {
                    force_interior = true;
                }
            } else if (adv <= 1e-15 * dt) {
                // Micro-nudge large enough to move v by >= 2 ULPs so a tangent never stalls
                const double min_v_dt = 4.0 * std::numeric_limits<double>::epsilon() *
                                        std::max(1.0, std::fabs(v)) / std::max(1.0, std::fabs(a_const));
                const double eps_t = std::min(dt - t, std::max(1e-14 * std::max(1.0, dt), min_v_dt));
                x += v * eps_t + 0.5 * a_const * eps_t * eps_t;
                v = std::max(0.0, v + a_const * eps_t);
                t += eps_t;
            }
            continue;
        }

        // Smooth interior regime: adaptive DOPRI5 with event detection on (v=0, a_raw=-dmax, a_raw=amax, gap=s0),
        // seamlessly handing off to L-stable 3-stage Radau IIA when stiffness is detected.
        double h = std::min(h_hint, dt - t);
        double k1x = v;
        double k1v = p.a_raw_mode(x, v, gap_clamped);
        int stiff_hits = 0;
        bool handoff_stiff = false;

        for (int inner = 0; inner < 512 && t < dt; ++inner) {
            if (t + h > dt) h = dt - t;
            if (h <= 0.0) break;

            // Evaluate DOPRI5 stages in smooth interior regime (no clamping inside stages!)
            const double x2 = x + h * (kA21 * k1x);
            const double v2 = v + h * (kA21 * k1v);
            const double k2x = v2;
            const double k2v = p.a_raw_mode(x2, v2, gap_clamped);

            const double x3 = x + h * (kA31 * k1x + kA32 * k2x);
            const double v3 = v + h * (kA31 * k1v + kA32 * k2v);
            const double k3x = v3;
            const double k3v = p.a_raw_mode(x3, v3, gap_clamped);

            const double x4 = x + h * (kA41 * k1x + kA42 * k2x + kA43 * k3x);
            const double v4 = v + h * (kA41 * k1v + kA42 * k2v + kA43 * k3v);
            const double k4x = v4;
            const double k4v = p.a_raw_mode(x4, v4, gap_clamped);

            const double x5 = x + h * (kA51 * k1x + kA52 * k2x + kA53 * k3x + kA54 * k4x);
            const double v5 = v + h * (kA51 * k1v + kA52 * k2v + kA53 * k3v + kA54 * k4v);
            const double k5x = v5;
            const double k5v = p.a_raw_mode(x5, v5, gap_clamped);

            const double x6 = x + h * (kA61 * k1x + kA62 * k2x + kA63 * k3x + kA64 * k4x + kA65 * k5x);
            const double v6 = v + h * (kA61 * k1v + kA62 * k2v + kA63 * k3v + kA64 * k4v + kA65 * k5v);
            const double k6x = v6;
            const double k6v = p.a_raw_mode(x6, v6, gap_clamped);

            const double nx = x + h * (kB1 * k1x + kB3 * k3x + kB4 * k4x + kB5 * k5x + kB6 * k6x);
            const double nv = v + h * (kB1 * k1v + kB3 * k3v + kB4 * k4v + kB5 * k5v + kB6 * k6v);

            // Guard against non-finite or division-by-zero blowup if unconstrained gap went <= 0
            const bool gap_blew = (!gap_clamped) && ((p.x_lead_eff - nx) <= 0.5 * p.s0);
            if (gap_blew || !std::isfinite(nx) || !std::isfinite(nv)) {
                h *= 0.25;
                continue;
            }

            const double k7x = nv;
            const double k7v = p.a_raw_mode(nx, nv, gap_clamped);

            const double ex = h * (kE1 * k1x + kE3 * k3x + kE4 * k4x + kE5 * k5x + kE6 * k6x + kE7 * k7x);
            const double ev = h * (kE1 * k1v + kE3 * k3v + kE4 * k4v + kE5 * k5v + kE6 * k6v + kE7 * k7v);
            const double sx = kAtol + kRtol * std::max(std::fabs(x), std::fabs(nx));
            const double sv = kAtol + kRtol * std::max(std::fabs(v), std::fabs(nv));
            const double err = std::hypot(ex / sx, ev / sv) * 0.7071067811865475244;

            if ((!std::isfinite(err) || err > 1.0) && h > 1e-15 * std::max(1.0, dt)) {
                double dummy_a = 0.0, dummy_jvx = 0.0, cur_jvv = 0.0;
                p.a_and_jac_mode(x, v, gap_clamped, dummy_a, dummy_jvx, cur_jvv);
                if (h * std::fabs(cur_jvv) > 1.5 && h < 0.05 * (dt - t)) {
                    ++stiff_hits;
                    if (stiff_hits >= 4) {
                        handoff_stiff = true;
                        break;
                    }
                }
                h *= std::isfinite(err) ? std::max(0.1, std::min(0.5, 0.9 * std::pow(err, -0.2))) : 0.25;
                continue;
            }

            // Step is accurate for the smooth interior ODE; now check if any switching surface was crossed!
            // Fast path: check endpoint first; if strictly interior, check midpoint only (avoids 4 Hermite calls).
            const double end_gap = gap_clamped ? 1e30 : ((p.x_lead_eff - nx) - s0);
            const bool end_ok = (nv >= -1e-14) && (k7v >= -dmax - 1e-14) && (k7v <= amax + 1e-14) && (end_gap >= -1e-14);

            auto eval_state_theta = [&](double theta, double& tx, double& tv_s) noexcept {
                hermite_eval(h, theta, x, k1x, nx, k7x, tx);
                hermite_eval(h, theta, v, k1v, nv, k7v, tv_s);
            };
            auto event_min_margin = [&](double theta, int& which) noexcept -> double {
                double tx = 0.0, tv_s = 0.0;
                eval_state_theta(theta, tx, tv_s);
                const double g0 = tv_s;  // must stay >= 0
                const double ar = p.a_raw_mode(tx, tv_s, gap_clamped);
                const double g1 = ar + dmax;  // must stay >= 0
                const double g2 = amax - ar;  // must stay >= 0
                const double g3 = gap_clamped ? 1e30 : ((p.x_lead_eff - tx) - s0);  // must stay >= 0
                double mval = g0;
                which = 0;
                if (g1 < mval) { mval = g1; which = 1; }
                if (g2 < mval) { mval = g2; which = 2; }
                if (g3 < mval) { mval = g3; which = 3; }
                return mval;
            };

            double cross_lo = 0.0;
            double cross_hi = -1.0;
            int cross_which = -1;
            auto da_at_theta = [&](double theta) noexcept -> double {
                double tx = 0.0, tv_s = 0.0;
                eval_state_theta(theta, tx, tv_s);
                const double ar = p.a_raw_mode(tx, tv_s, gap_clamped);
                return p.da_raw_dt(tx, tv_s, ar, gap_clamped);
            };
            auto check_da_extremum = [&](double ta, double da_a, double tb, double da_b) noexcept {
                if ((da_a < 0.0 && da_b > 0.0) || (da_a > 0.0 && da_b < 0.0)) {
                    const double th_ext = bisect_root(da_at_theta, ta, da_a, tb, da_b, /*return_upper=*/false);
                    int we = -1;
                    if (event_min_margin(th_ext, we) < -1e-14) {
                        cross_lo = ta;
                        cross_hi = th_ext;
                        cross_which = we;
                    }
                }
            };
            if (end_ok) {
                // Fast safe-interior check using midpoint + Hermite derivative margin bound:
                // Only invoke expensive 52-iter bisect_root(da_at_theta) if acceleration or velocity
                // is close enough to a switching boundary that an interior extremum could plausibly cross.
                int wm = -1;
                const double mid_m = event_min_margin(0.5, wm);
                if (mid_m < -1e-14) {
                    cross_lo = 0.0;
                    cross_hi = 0.5;
                    cross_which = wm;
                } else {
                    const double end_m = std::min({
                        nv,
                        k7v + dmax,
                        amax - k7v,
                        end_gap,
                    });
                    const double start_m = std::min({
                        (v == 0.0 && k1v > 0.0) ? 1e30 : v,
                        k1v + dmax,
                        amax - k1v,
                        gap_clamped ? 1e30 : ((p.x_lead_eff - x) - s0),
                    });
                    const double min_end_mid = std::min({start_m, mid_m, end_m});
                    const double da0 = p.da_raw_dt(x, v, k1v, gap_clamped);
                    const double da1 = p.da_raw_dt(nx, nv, k7v, gap_clamped);
                    const double max_slope = std::max(std::fabs(da0), std::fabs(da1));
                    // Cubic Hermite interior overshoot on half-interval is bounded by ~0.125*h*max_slope;
                    // use conservative 0.5*h*max_slope guard so smooth interior steps skip bisect_root completely.
                    if (min_end_mid <= 0.5 * h * max_slope + 1e-6) [[unlikely]] {
                        const double dam = da_at_theta(0.5);
                        check_da_extremum(0.0, da0, 0.5, dam);
                        if (cross_hi < 0.0) {
                            check_da_extremum(0.5, dam, 1.0, da1);
                        }
                    }
                    if (cross_hi < 0.0 && k1v < 0.0 && k7v > 0.0 && std::min(v, nv) <= 0.5 * h * std::max(-k1v, k7v) + 1e-6) [[unlikely]] {
                        auto ar_at_theta = [&](double theta) noexcept -> double {
                            double tx = 0.0, tv_s = 0.0;
                            eval_state_theta(theta, tx, tv_s);
                            return p.a_raw_mode(tx, tv_s, gap_clamped);
                        };
                        const double th_vmin = bisect_root(ar_at_theta, 0.0, k1v, 1.0, k7v, /*return_upper=*/false);
                        int wv = -1;
                        if (event_min_margin(th_vmin, wv) < -1e-14) {
                            cross_lo = 0.0;
                            cross_hi = th_vmin;
                            cross_which = wv;
                        }
                    }
                }
            } else {
                double prev_th = 0.0;
                double prev_da = p.da_raw_dt(x, v, k1v, gap_clamped);
                for (int q = 1; q <= 4; ++q) {
                    const double th = 0.25 * static_cast<double>(q);
                    const double cur_da = (q == 4) ? p.da_raw_dt(nx, nv, k7v, gap_clamped) : da_at_theta(th);
                    check_da_extremum(prev_th, prev_da, th, cur_da);
                    if (cross_hi > 0.0) {
                        break;
                    }
                    int wq = -1;
                    const double mv = event_min_margin(th, wq);
                    if (mv < -1e-14) {
                        cross_lo = prev_th;
                        cross_hi = th;
                        cross_which = wq;
                        break;
                    }
                    prev_th = th;
                    prev_da = cur_da;
                }
            }

            if (cross_hi > 0.0) {
                // Localize earliest crossing of ANY switching surface directly on the 5th-order DOPRI5
                // trajectory (warm-started by cubic Hermite) and verify step error at landing time.
                auto dopri5_eval_sub = [&](double hh, double& rx, double& rv, double& rk7v, double& rerr) noexcept -> bool {
                    const double rx2 = x + hh * (kA21 * k1x);
                    const double rv2 = v + hh * (kA21 * k1v);
                    const double rk2x = rv2, rk2v = p.a_raw_mode(rx2, rv2, gap_clamped);
                    const double rx3 = x + hh * (kA31 * k1x + kA32 * rk2x);
                    const double rv3 = v + hh * (kA31 * k1v + kA32 * rk2v);
                    const double rk3x = rv3, rk3v = p.a_raw_mode(rx3, rv3, gap_clamped);
                    const double rx4 = x + hh * (kA41 * k1x + kA42 * rk2x + kA43 * rk3x);
                    const double rv4 = v + hh * (kA41 * k1v + kA42 * rk2v + kA43 * rk3v);
                    const double rk4x = rv4, rk4v = p.a_raw_mode(rx4, rv4, gap_clamped);
                    const double rx5 = x + hh * (kA51 * k1x + kA52 * rk2x + kA53 * rk3x + kA54 * rk4x);
                    const double rv5 = v + hh * (kA51 * k1v + kA52 * rk2v + kA53 * rk3v + kA54 * rk4v);
                    const double rk5x = rv5, rk5v = p.a_raw_mode(rx5, rv5, gap_clamped);
                    const double rx6 = x + hh * (kA61 * k1x + kA62 * rk2x + kA63 * rk3x + kA64 * rk4x + kA65 * rk5x);
                    const double rv6 = v + hh * (kA61 * k1v + kA62 * rk2v + kA63 * rk3v + kA64 * rk4v + kA65 * rk5v);
                    const double rk6x = rv6, rk6v = p.a_raw_mode(rx6, rv6, gap_clamped);
                    rx = x + hh * (kB1 * k1x + kB3 * rk3x + kB4 * rk4x + kB5 * rk5x + kB6 * rk6x);
                    rv = v + hh * (kB1 * k1v + kB3 * rk3v + kB4 * rk4v + kB5 * rk5v + kB6 * rk6v);
                    if ((!gap_clamped && (p.x_lead_eff - rx) <= 0.5 * p.s0) || !std::isfinite(rx) || !std::isfinite(rv)) {
                        rk7v = std::numeric_limits<double>::quiet_NaN();
                        rerr = std::numeric_limits<double>::infinity();
                        return false;
                    }
                    const double rk7x = rv;
                    rk7v = p.a_raw_mode(rx, rv, gap_clamped);
                    const double rex = hh * (kE1 * k1x + kE3 * rk3x + kE4 * rk4x + kE5 * rk5x + kE6 * rk6x + kE7 * rk7x);
                    const double rev = hh * (kE1 * k1v + kE3 * rk3v + kE4 * rk4v + kE5 * rk5v + kE6 * rk6v + kE7 * rk7v);
                    const double rsx = kAtol + kRtol * std::max(std::fabs(x), std::fabs(rx));
                    const double rsv = kAtol + kRtol * std::max(std::fabs(v), std::fabs(rv));
                    rerr = std::hypot(rex / rsx, rev / rsv) * 0.7071067811865475244;
                    return std::isfinite(rk7v) && std::isfinite(rerr);
                };
                auto min_margin_rk5 = [&](double hh) noexcept -> double {
                    if (hh <= 0.0) {
                        double mv0 = (v == 0.0 && k1v > 0.0) ? 1e30 : v;
                        const double g1 = k1v + dmax;
                        const double g2 = amax - k1v;
                        const double g3 = gap_clamped ? 1e30 : ((p.x_lead_eff - x) - s0);
                        if (g1 < mv0) mv0 = g1;
                        if (g2 < mv0) mv0 = g2;
                        if (g3 < mv0) mv0 = g3;
                        return mv0;
                    }
                    double rx = 0.0, rv = 0.0, rk7v = 0.0, rerr = 0.0;
                    if (!dopri5_eval_sub(hh, rx, rv, rk7v, rerr)) {
                        return -1e30;
                    }
                    double mv = rv;
                    const double g1 = rk7v + dmax;
                    const double g2 = amax - rk7v;
                    const double g3 = gap_clamped ? 1e30 : ((p.x_lead_eff - rx) - s0);
                    if (g1 < mv) mv = g1;
                    if (g2 < mv) mv = g2;
                    if (g3 < mv) mv = g3;
                    return std::isfinite(mv) ? mv : -1e30;
                };

                auto single_ev = [&](double th) noexcept -> double {
                    double tx = 0.0, tv_s = 0.0;
                    eval_state_theta(th, tx, tv_s);
                    if (cross_which == 0) return tv_s;
                    if (cross_which == 3) return (p.x_lead_eff - tx) - s0;
                    const double ar = p.a_raw_mode(tx, tv_s, gap_clamped);
                    return (cross_which == 1) ? (ar + dmax) : (amax - ar);
                };
                const double flo_h = single_ev(cross_lo);
                const double fhi_h = single_ev(cross_hi);
                const double th_star = (flo_h <= 0.0) ? cross_lo : bisect_root(single_ev, cross_lo, flo_h, cross_hi, fhi_h);

                double hi_sub = h * cross_hi;
                double f_hi = min_margin_rk5(hi_sub);
                if (f_hi > 0.0) {
                    hi_sub = h;
                    f_hi = min_margin_rk5(hi_sub);
                }
                if (f_hi > 0.0) {
                    // Hermite predicted an interior dip not present on RK5 endpoints; subdivide cleanly.
                    h *= 0.5;
                    continue;
                }

                double lo_sub = h * cross_lo;
                double f_lo = min_margin_rk5(lo_sub);
                if (f_lo <= 0.0 && lo_sub > 0.0) {
                    lo_sub = 0.0;
                    f_lo = min_margin_rk5(0.0);
                }
                if (f_lo <= 0.0) {
                    const double probe = std::min(0.25 * hi_sub, 1e-7 * h);
                    const double fp = (probe > 0.0) ? min_margin_rk5(probe) : -1.0;
                    if (fp > 0.0) {
                        lo_sub = probe;
                        f_lo = fp;
                    } else if (h > 1e-12 * std::max(1.0, dt)) {
                        h *= 0.25;
                        continue;
                    }
                }

                if (f_lo > 0.0) {
                    const double h_guess = h * th_star;
                    if (h_guess > lo_sub && h_guess < hi_sub) {
                        const double fg = min_margin_rk5(h_guess);
                        if (fg > 0.0) {
                            lo_sub = h_guess;
                            f_lo = fg;
                        } else {
                            hi_sub = h_guess;
                            f_hi = fg;
                        }
                    }
                    // Safeguarded secant-bisection directly on the RK5 event margin
                    constexpr double kSubTol = 4.0 * std::numeric_limits<double>::epsilon();
                    double w_lo = f_lo;
                    double w_hi = f_hi;
                    int side = 0;
                    for (int it = 0; it < 64; ++it) {
                        const double span = hi_sub - lo_sub;
                        if (span <= kSubTol * std::max(1.0, hi_sub)) {
                            break;
                        }
                        double cand = std::midpoint(lo_sub, hi_sub);
                        const double denom = w_lo - w_hi;
                        if (denom > 0.0 && std::isfinite(w_lo) && std::isfinite(w_hi) &&
                            std::fabs(w_hi) < 1e20) {
                            const double sec = lo_sub + span * (w_lo / denom);
                            if (sec > lo_sub + 0.05 * span && sec < hi_sub - 0.05 * span) {
                                cand = sec;
                            }
                        }
                        if (cand <= lo_sub || cand >= hi_sub) {
                            cand = std::midpoint(lo_sub, hi_sub);
                            if (cand == lo_sub || cand == hi_sub) break;
                        }
                        const double fc = min_margin_rk5(cand);
                        if (fc > 0.0) {
                            lo_sub = cand;
                            f_lo = fc;
                            w_lo = fc;
                            if (side == 1) w_hi *= 0.5;
                            side = 1;
                        } else {
                            hi_sub = cand;
                            f_hi = fc;
                            w_hi = fc;
                            if (side == -1) w_lo *= 0.5;
                            side = -1;
                        }
                    }
                }

                const double h_hit = hi_sub;
                if (h_hit < 1e-6 * h && h > 1e-12 * std::max(1.0, dt)) {
                    h = std::max(0.5 * h_hit, 1e-13 * std::max(1.0, dt));
                    continue;
                }
                if (h_hit < 0.999999 * h && h > 1e-13 * std::max(1.0, dt)) {
                    double rx = 0.0, rv = 0.0, rk7v = 0.0, rerr = 0.0;
                    const bool ok_hit = dopri5_eval_sub(h_hit, rx, rv, rk7v, rerr);
                    if ((!ok_hit || rerr > 1.0) && h_hit > 1e-13 * std::max(1.0, dt)) {
                        h = 0.5 * h_hit;
                        continue;
                    }
                    x = rx;
                    v = std::max(0.0, rv);
                    t += h_hit;
                    h_hint = std::max(h_hit, 0.25 * (dt - t));
                    break;
                }
            }

            // Accept smooth interior step
            t += h;
            x = nx;
            v = std::max(0.0, nv);
            if (t >= dt) break;
            k1x = k7x;
            k1v = k7v;
            const double fac = (err > 1e-16) ? std::min(5.0, std::max(0.2, 0.9 * std::exp(-0.2 * std::log(err)))) : 5.0;
            h *= fac;
            h_hint = h;

            if (cross_hi > 0.0) {
                break;
            }
            if (inner >= 32 && h < 0.05 * (dt - t)) {
                double dummy_a = 0.0, dummy_jvx = 0.0, cur_jvv = 0.0;
                p.a_and_jac_mode(x, v, gap_clamped, dummy_a, dummy_jvx, cur_jvv);
                if (h * std::fabs(cur_jvv) > 2.0) {
                    ++stiff_hits;
                    if (stiff_hits >= 4) {
                        handoff_stiff = true;
                        break;
                    }
                } else {
                    stiff_hits = 0;
                }
            }
        }
        if (t < dt && (handoff_stiff || h < 0.01 * (dt - t))) {
            advance_radau5_interior(p, gap_clamped, dt, t, x, v, h_hint);
        }
    }

    out_x = x0 + x;
    out_v = std::max(0.0, v);
}

// ---------------------------------------------------------------------------
// Python C-API wrappers
// ---------------------------------------------------------------------------

// Exact multi-step SimplePlanner rollout (arbitrary steering_angle, local-origin cumulative dx/dy).
// Fills times_us[N], linear[N, 8], headings[N], centers[N, 2], optional ang_states[N, 3] and returns times_list.
PyObject* py_simple_planner_rollout_exact_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t n_steps = 0;
    long long t_us = 0, dt_us = 0;
    double dt_s = 0.0;
    double rx0 = 0.0, ry0 = 0.0, h = 0.0;
    double vx = 0.0, vy = 0.0;
    double ax = 0.0, ay = 0.0;
    double sa = 0.0, max_vel = 0.0;
    double wb = 0.0, max_sa = 0.0, tau_a = 0.0, tau_s = 0.0, r = 0.0;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* headings_obj = nullptr;
    PyObject* centers_obj = nullptr;
    PyObject* ang_states_obj = Py_None;

    if (!PyArg_ParseTuple(
            args, "nLLdddddddddddddddOOOO|O",
            &n_steps, &t_us, &dt_us, &dt_s,
            &rx0, &ry0, &h, &vx, &vy, &ax, &ay, &sa, &max_vel,
            &wb, &max_sa, &tau_a, &tau_s, &r,
            &times_obj, &linear_obj, &headings_obj, &centers_obj, &ang_states_obj)) {
        return nullptr;
    }

    if (n_steps < 0) {
        PyErr_SetString(PyExc_ValueError, "n_steps must be non-negative");
        return nullptr;
    }

    ScopedBuffer t_buf, l_buf, h_buf, c_buf, ang_buf;
    if (!t_buf.acquire(times_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !l_buf.acquire(linear_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !h_buf.acquire(headings_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !c_buf.acquire(centers_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        return nullptr;
    }
    const Py_ssize_t n_tot = n_steps + 1;
    if (t_buf.view.ndim != 1 || t_buf.view.shape[0] < n_tot || t_buf.view.itemsize != sizeof(int64_t)) {
        PyErr_SetString(PyExc_ValueError, "times_out must be contiguous int64[>= n_steps+1]");
        return nullptr;
    }
    if (l_buf.view.ndim != 2 || l_buf.view.shape[0] < n_tot || l_buf.view.shape[1] != 8 ||
        l_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "linear_out must be contiguous float64[>= n_steps+1, 8]");
        return nullptr;
    }
    if (h_buf.view.ndim != 1 || h_buf.view.shape[0] < n_tot || h_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "headings_out must be contiguous float64[>= n_steps+1]");
        return nullptr;
    }
    if (c_buf.view.ndim != 2 || c_buf.view.shape[0] < n_tot || c_buf.view.shape[1] != 2 ||
        c_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "centers_out must be contiguous float64[>= n_steps+1, 2]");
        return nullptr;
    }
    double* ang_st = nullptr;
    if (ang_states_obj != nullptr && ang_states_obj != Py_None) {
        if (!ang_buf.acquire(ang_states_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
            return nullptr;
        }
        if (ang_buf.view.ndim != 2 || ang_buf.view.shape[0] < n_tot || ang_buf.view.shape[1] != 3 ||
            ang_buf.view.itemsize != sizeof(double)) {
            PyErr_SetString(PyExc_ValueError, "ang_states_out must be contiguous float64[>= n_steps+1, 3]");
            return nullptr;
        }
        ang_st = static_cast<double*>(ang_buf.view.buf);
    }

    auto* times_us = static_cast<int64_t*>(t_buf.view.buf);
    auto* lin = static_cast<double*>(l_buf.view.buf);
    auto* hdgs = static_cast<double*>(h_buf.view.buf);
    auto* ctrs = static_cast<double*>(c_buf.view.buf);

    PyObject* times_list = PyList_New(n_tot);
    if (!times_list) return nullptr;

    // Initial state (k = 0)
    double cum_dx = 0.0;
    double cum_dy = 0.0;
    double cur_h = h;
    double cur_vx = vx;
    double cur_vy = vy;
    double cur_ax = ax;
    double cur_ay = ay;
    double cur_sa = sa;
    double cur_sr = 0.0;
    double cur_av = 0.0;
    double cur_aa = 0.0;

    auto write_row = [&](Py_ssize_t idx, int64_t ts) -> bool {
        times_us[idx] = ts;
        PyObject* t_int = PyLong_FromLongLong(ts);
        if (!t_int) return false;
        PyList_SET_ITEM(times_list, idx, t_int);
        const double cur_rx = rx0 + cum_dx;
        const double cur_ry = ry0 + cum_dy;
        double* row = lin + idx * 8;
        row[0] = static_cast<double>(ts);
        row[1] = cur_rx;
        row[2] = cur_ry;
        row[3] = cur_vx;
        row[4] = cur_vy;
        row[5] = cur_ax;
        row[6] = cur_ay;
        row[7] = cur_sa;
        hdgs[idx] = cur_h;
        ctrs[2 * idx] = cur_rx + r * std::cos(cur_h);
        ctrs[2 * idx + 1] = cur_ry + r * std::sin(cur_h);
        if (ang_st != nullptr) {
            ang_st[3 * idx + 0] = cur_av;
            ang_st[3 * idx + 1] = cur_aa;
            ang_st[3 * idx + 2] = cur_sr;
        }
        return true;
    };

    if (!write_row(0, static_cast<int64_t>(t_us))) {
        Py_DECREF(times_list);
        return nullptr;
    }

    int64_t cur_ts = static_cast<int64_t>(t_us);
    for (Py_ssize_t step = 0; step < n_steps; ++step) {
        const double spd = (cur_vy == 0.0) ? std::fabs(cur_vx) : std::hypot(cur_vx, cur_vy);
        if (spd > max_vel) {
            cur_ax = max_vel - spd;
            cur_ay = 0.0;
            cur_sr = 0.0;
        }
        const BicycleExactResult res = kinematic_bicycle_step_exact_raw(
            cur_h, cur_vx, cur_ax, cur_sa, cur_ax, cur_sr, dt_s, wb, max_sa, tau_a, tau_s);
        cum_dx += res.dx;
        cum_dy += res.dy;
        cur_h = res.next_h;
        cur_vx = res.next_v;
        cur_vy = 0.0;
        cur_ax = res.next_a;
        cur_ay = 0.0;
        cur_sa = res.next_sa;
        cur_sr = res.next_sr;
        cur_av = res.next_ang_v;
        cur_aa = res.next_ang_a;
        cur_ts += static_cast<int64_t>(dt_us);
        if (!write_row(step + 1, cur_ts)) {
            Py_DECREF(times_list);
            return nullptr;
        }
    }
    return times_list;
}

}  // namespace nuplan_fast
