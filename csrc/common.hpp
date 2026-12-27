// Shared C++20 primitives, std::span buffers, <bit>/<concepts>/<numbers> helpers, and 106-bit DoubleDouble.
#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#define NUPLAN_HAS_DLOPEN 1
#else
#define NUPLAN_HAS_DLOPEN 0
#endif

namespace nuplan_fast {

consteval double make_pi_scaled(double factor) noexcept {
    return factor * std::numbers::pi_v<double>;
}

inline constexpr double kPi = std::numbers::pi_v<double>;
inline constexpr double kHalfPi = make_pi_scaled(0.5);
inline constexpr double kTwoPi = make_pi_scaled(2.0);
inline constexpr double kInvPi = std::numbers::inv_pi_v<double>;

// C++20 <bit> + <span> zero-aliasing byte/float64 hashing (std::bit_cast + std::rotl)
[[nodiscard]] inline uint64_t hash_f64_span(std::span<const double> vals, uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t h = seed ^ static_cast<uint64_t>(vals.size());
    for (double v : vals) {
        const uint64_t bits = std::bit_cast<uint64_t>(v);
        h = std::rotl(h ^ bits, 13) * 1099511628211ULL;
    }
    return h ^ (h >> 33);
}

[[nodiscard]] inline uint64_t hash_bytes_span(std::span<const uint8_t> bytes) noexcept {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(bytes.size());
    size_t i = 0;
    for (; i + 8 <= bytes.size(); i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bytes.data() + i, 8);
        h = std::rotl(h ^ w, 17) * 1099511628211ULL;
    }
    for (; i < bytes.size(); ++i) {
        h = (h ^ bytes[i]) * 1099511628211ULL;
    }
    return h ^ (h >> 33);
}

// C++20 <concepts>-constrained generic math helpers
template <std::floating_point T>
[[nodiscard]] constexpr T clamp_unit_t(T x) noexcept {
    return x < T{-1} ? T{-1} : (x > T{1} ? T{1} : x);
}

template <std::floating_point T>
[[nodiscard]] inline T principal_value_t(T angle) noexcept {
    constexpr T pi_v = std::numbers::pi_v<T>;
    constexpr T two_pi_v = T{2} * pi_v;
    const T s = angle + pi_v;
    T rem = std::fmod(s, two_pi_v);
    if (rem != T{0} && rem < T{0}) [[unlikely]] {
        rem += two_pi_v;
    } else if (rem == T{0}) {
        rem = T{0};
    }
    return rem - pi_v;
}

// ---------------------------------------------------------------------------
// Portable 106-bit IEEE-754 DoubleDouble arithmetic (Knuth TwoSum + std::fma)
// Used exclusively by exact-math banded solvers for <= 1e-15 conditioning safety.
// ---------------------------------------------------------------------------
struct DD {
    double hi;
    double lo;

    constexpr DD() noexcept : hi(0.0), lo(0.0) {}
    constexpr DD(double h) noexcept : hi(h), lo(0.0) {}
    constexpr DD(double h, double l) noexcept : hi(h), lo(l) {}
};

inline DD dd_quick_two_sum(double a, double b) noexcept {
    const double s = a + b;
    if (!std::isfinite(s)) [[unlikely]] {
        return {s, 0.0};
    }
    const double e = b - (s - a);
    return {s, e};
}

inline DD dd_two_sum(double a, double b) noexcept {
    const double s = a + b;
    if (!std::isfinite(s)) [[unlikely]] {
        return {s, 0.0};
    }
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

inline DD dd_two_prod(double a, double b) noexcept {
    const double p = a * b;
#if defined(__FMA__) || defined(__AVX2__)
    const double e = std::isfinite(p) ? std::fma(a, b, -p) : 0.0;
    return {p, e};
#else
    if (!std::isfinite(p)) [[unlikely]] {
        return {p, 0.0};
    }
    const double aa = std::fabs(a);
    const double ab = std::fabs(b);
    if (aa > 1e299 || ab > 1e299 || (aa > 0.0 && aa < 1e-299) || (ab > 0.0 && ab < 1e-299)) [[unlikely]] {
        const int sa = (aa > 1e299) ? -54 : ((aa > 0.0 && aa < 1e-299) ? 54 : 0);
        const int sb = (ab > 1e299) ? -54 : ((ab > 0.0 && ab < 1e-299) ? 54 : 0);
        const double as = sa ? std::ldexp(a, sa) : a;
        const double bs = sb ? std::ldexp(b, sb) : b;
        const double ps = as * bs;
        constexpr double kSplit = 134217729.0;  // 2^27 + 1
        const double ca = kSplit * as;
        const double a_hi = ca - (ca - as);
        const double a_lo = as - a_hi;
        const double cb = kSplit * bs;
        const double b_hi = cb - (cb - bs);
        const double b_lo = bs - b_hi;
        const double es = ((a_hi * b_hi - ps) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        return {p, std::ldexp(es, -(sa + sb))};
    }
    // Portable Veltkamp-Dekker exact split (zero libm fma@PLT call; exact under -ffp-contract=off)
    constexpr double kSplit = 134217729.0;  // 2^27 + 1
    const double ca = kSplit * a;
    const double a_hi = ca - (ca - a);
    const double a_lo = a - a_hi;
    const double cb = kSplit * b;
    const double b_hi = cb - (cb - b);
    const double b_lo = b - b_hi;
    const double e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return {p, e};
#endif
}

inline DD operator+(const DD& a, const DD& b) noexcept {
    const DD s = dd_two_sum(a.hi, b.hi);
    const DD t = dd_two_sum(a.lo, b.lo);
    const DD c = dd_quick_two_sum(s.hi, s.lo + t.hi);
    return dd_quick_two_sum(c.hi, c.lo + t.lo);
}

inline DD operator-(const DD& a, const DD& b) noexcept {
    return a + DD(-b.hi, -b.lo);
}

inline DD operator-(const DD& a) noexcept {
    return {-a.hi, -a.lo};
}

inline DD operator*(const DD& a, const DD& b) noexcept {
    const DD p = dd_two_prod(a.hi, b.hi);
    const double e = a.hi * b.lo + a.lo * b.hi + p.lo;
    return dd_quick_two_sum(p.hi, e);
}

inline DD operator/(const DD& a, const DD& b) noexcept {
    const double q1 = a.hi / b.hi;
    if (!std::isfinite(q1)) [[unlikely]] {
        return DD(q1);
    }
    const DD r1 = a - b * DD(q1);
    const double q2 = r1.hi / b.hi;
    const DD r2 = r1 - b * DD(q2);
    const double q3 = r2.hi / b.hi;
    const DD s = dd_quick_two_sum(q1, q2);
    return s + DD(q3);
}

inline DD dd_neg_mul_add(const DD& a, const DD& b, const DD& c) noexcept {
    return c - a * b;
}

inline DD dd_abs(const DD& v) noexcept {
    return (v.hi < 0.0 || (v.hi == 0.0 && v.lo < 0.0)) ? -v : v;
}

inline bool dd_gt(const DD& u, const DD& v) noexcept {
    return (u.hi > v.hi) || (u.hi == v.hi && u.lo > v.lo);
}

inline bool dd_lt(const DD& u, const DD& v) noexcept {
    return (u.hi < v.hi) || (u.hi == v.hi && u.lo < v.lo);
}

inline bool dd_le(const DD& u, const DD& v) noexcept {
    return (u.hi < v.hi) || (u.hi == v.hi && u.lo <= v.lo);
}

inline bool dd_ge(const DD& u, const DD& v) noexcept {
    return (u.hi > v.hi) || (u.hi == v.hi && u.lo >= v.lo);
}

inline DD dd_sqrt(const DD& a) noexcept {
    if (a.hi <= 0.0) return DD(0.0);
    const double x = std::sqrt(a.hi);
    if (!std::isfinite(x)) return DD(x);
    const DD rem = a - dd_two_prod(x, x);
    return DD(x) + rem / DD(2.0 * x);
}

inline DD dd_ldexp(const DD& a, int exp) noexcept {
    if (exp == 0) return a;
    return {std::ldexp(a.hi, exp), std::ldexp(a.lo, exp)};
}

inline DD dd_hypot(const DD& a, const DD& b) noexcept {
    if (!std::isfinite(a.hi) || !std::isfinite(b.hi)) [[unlikely]] {
        return DD(std::hypot(a.hi, b.hi));
    }
    DD ax = dd_abs(a);
    DD by = dd_abs(b);
    if (dd_lt(ax, by)) std::swap(ax, by);
    if (by.hi == 0.0 && by.lo == 0.0) return ax;
    int exp = 0;
    if (ax.hi > 1e150 || ax.hi < 1e-150) [[unlikely]] {
        (void)std::frexp(ax.hi, &exp);
        ax = DD(std::ldexp(ax.hi, -exp), std::ldexp(ax.lo, -exp));
        by = DD(std::ldexp(by.hi, -exp), std::ldexp(by.lo, -exp));
    }
    const DD r = dd_sqrt(ax * ax + by * by);
    if (exp != 0) [[unlikely]] {
        const double rh = std::ldexp(r.hi, exp);
        return std::isfinite(rh) ? DD(rh, std::ldexp(r.lo, exp)) : DD(rh, 0.0);
    }
    return r;
}

inline DD dd_from_i64(int64_t v) noexcept {
    if (v >= -9007199254740992LL && v <= 9007199254740992LL) [[likely]] {
        return DD(static_cast<double>(v));
    }
    const int64_t top = (v >> 21) << 21;
    return dd_two_sum(static_cast<double>(top), static_cast<double>(v - top));
}

// Endpoint-exact 106-bit DoubleDouble linear interpolation on [p0, p1]:
//   y(p) = ((p1 - p) * y0 + (p - p0) * y1) / (p1 - p0)
// Eliminates both (y1 - y0) rounding and (1 - alpha) cancellation near p == p1.
// Scales inputs by 2^-2 if (p1 - p0) overflows float64 (e.g. p0=-1e308, p1=+1e308).
inline DD exact_lerp_dd(double p0, double p1, double p, double y0, double y1) noexcept {
    if (p == p0 || y0 == y1) return DD(y0);
    if (p == p1) return DD(y1);
    if (!std::isfinite(p1 - p0) || !std::isfinite(p1 - p) || !std::isfinite(p - p0)) [[unlikely]] {
        p0 = std::ldexp(p0, -2);
        p1 = std::ldexp(p1, -2);
        p = std::ldexp(p, -2);
    }
    const DD w0 = dd_two_sum(p1, -p);
    const DD w1 = dd_two_sum(p, -p0);
    const DD dp = dd_two_sum(p1, -p0);
    return (w0 * DD(y0) + w1 * DD(y1)) / dp;
}

inline DD exact_lerp_dd_x(const DD& p0, const DD& p1, const DD& p, double y0, double y1) noexcept {
    if ((p.hi == p0.hi && p.lo == p0.lo) || y0 == y1) return DD(y0);
    if (p.hi == p1.hi && p.lo == p1.lo) return DD(y1);
    const DD w0 = p1 - p;
    const DD w1 = p - p0;
    const DD dp = p1 - p0;
    return (w0 * DD(y0) + w1 * DD(y1)) / dp;
}

inline DD exact_lerp_i64_dd(int64_t t0, int64_t t1, int64_t t, double y0, double y1) noexcept {
    if (t == t0 || y0 == y1) return DD(y0);
    if (t == t1) return DD(y1);
    const DD w0 = dd_from_i64(t1 - t);
    const DD w1 = dd_from_i64(t - t0);
    const DD dt = dd_from_i64(t1 - t0);
    return (w0 * DD(y0) + w1 * DD(y1)) / dt;
}

// ---------------------------------------------------------------------------
// Exact arbitrary-magnitude angle reduction to [-pi, pi) for math_exact mode:
//   - |angle| < pi: 0-overhead pass-through
//   - pi <= |angle| < 2^53: 159-bit 3-limb Cody-Waite reduction (<= 1e-16 err)
//   - |angle| >= 2^53: 1216-bit 3-word Payne-Hanek reduction (<= 5e-17 err up to DBL_MAX)
// ---------------------------------------------------------------------------
namespace detail {

inline constexpr double kExactTwoPi0 = 6.28318530717958623e+00;
inline constexpr double kExactTwoPi1 = 2.44929359829470641e-16;
inline constexpr double kExactTwoPi2 = -5.98953961943667933e-33;
inline constexpr double kExactTwoPi3 = 2.22490844172673060e-49;
inline constexpr double kExactInvTwoPi = 1.0 / kExactTwoPi0;
inline constexpr DD kTwoPiDD{kExactTwoPi0, kExactTwoPi1};
inline constexpr DD kPiDD{kExactTwoPi0 * 0.5, kExactTwoPi1 * 0.5};
inline constexpr DD kNegPiDD{-kExactTwoPi0 * 0.5, -kExactTwoPi1 * 0.5};

inline constexpr std::array<uint64_t, 19> kInvTwoPiWords = {
    0x28be60db9391054aULL, 0x7f09d5f47d4d3770ULL, 0x36d8a5664f10e410ULL,
    0x7f9458eaf7aef158ULL, 0x6dc91b8e909374b8ULL, 0x01924bba82746487ULL,
    0x3f877ac72c4a69cfULL, 0xba208d7d4baed121ULL, 0x3a671c09ad17df90ULL,
    0x4e64758e60d4ce7dULL, 0x272117e2ef7e4a0eULL, 0xc7fe25fff7816603ULL,
    0xfbcbc462d6829b47ULL, 0xdb4d9fb3c9f2c26dULL, 0xd3d18fd9a797fa8bULL,
    0x5d49eeb1faf97c5eULL, 0xcf41ce7de294a4baULL, 0x9afed7ec47e35742ULL,
    0x1580cc11bf1edaeaULL,
};

inline void mul_u64_full(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) noexcept {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#else
    const uint64_t a0 = a & 0xffffffffULL;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & 0xffffffffULL;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    lo = (p00 & 0xffffffffULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

inline DD payne_hanek_reduce_dd(double x) noexcept {
    const bool neg = x < 0.0;
    const double ax = std::fabs(x);
    int exp = 0;
    const double frac = std::frexp(ax, &exp);
    const uint64_t m = static_cast<uint64_t>(std::ldexp(frac, 53));
    const int e = exp - 53;  // >= 0 because |x| >= 2^53
    const int wi = e >> 6;
    const int bs = e & 63;

    auto get_w = [](int idx) noexcept -> uint64_t {
        return (idx >= 0 && idx < 19) ? kInvTwoPiWords[static_cast<size_t>(idx)] : 0ULL;
    };
    auto shift_w = [&](int k) noexcept -> uint64_t {
        if (bs == 0) return get_w(k);
        return (get_w(k) << bs) | (get_w(k + 1) >> (64 - bs));
    };

    const uint64_t a0 = shift_w(wi);
    const uint64_t a1 = shift_w(wi + 1);
    const uint64_t a2 = shift_w(wi + 2);

    uint64_t p2_hi = 0, p2_lo = 0;
    mul_u64_full(m, a2, p2_hi, p2_lo);
    (void)p2_lo;

    uint64_t p1_hi = 0, p1_lo = 0;
    mul_u64_full(m, a1, p1_hi, p1_lo);
    const uint64_t f_lo = p1_lo + p2_hi;
    const uint64_t c1 = p1_hi + (f_lo < p1_lo ? 1ULL : 0ULL);

    uint64_t p0_hi = 0, p0_lo = 0;
    mul_u64_full(m, a0, p0_hi, p0_lo);
    (void)p0_hi;
    const uint64_t f_hi = p0_lo + c1;

    uint64_t mag_hi = f_hi;
    uint64_t mag_lo = f_lo;
    bool flip = false;
    if (f_hi >= (1ULL << 63)) {
        flip = true;
        mag_lo = (~f_lo) + 1ULL;
        const uint64_t carry = (mag_lo == 0ULL) ? 1ULL : 0ULL;
        mag_hi = (~f_hi) + carry;
    }

    const double hi32 = static_cast<double>(mag_hi >> 32) * (1.0 / 4294967296.0);
    const double lo32 = static_cast<double>(mag_hi & 0xffffffffULL) * (1.0 / 18446744073709551616.0);
    const double flod = static_cast<double>(mag_lo) * (1.0 / 3.4028236692093846346e38);
    DD f_dd = dd_two_sum(hi32, lo32) + DD(flod);
    if (flip != neg) {
        f_dd = -f_dd;
    }
    DD r = f_dd * kTwoPiDD;
    if (dd_ge(r, kPiDD)) {
        r = r - kTwoPiDD;
    } else if (dd_lt(r, kNegPiDD)) {
        r = r + kTwoPiDD;
    }
    return r;
}

}  // namespace detail

[[nodiscard]] inline DD principal_value_exact_f64_dd(double angle) noexcept {
    if (!std::isfinite(angle)) [[unlikely]] {
        return DD(std::numeric_limits<double>::quiet_NaN());
    }
    // Both -kPi and +kPi lie strictly inside (-pi_true, +pi_true) since kPi < pi_true by 1.2246e-16.
    if (angle >= -kPi && angle <= kPi) [[likely]] {
        return DD(angle == 0.0 ? 0.0 : angle);
    }
    if (std::fabs(angle) >= 9007199254740992.0) [[unlikely]] {  // 2^53
        return detail::payne_hanek_reduce_dd(angle);
    }
    const double k = std::rint(angle * detail::kExactInvTwoPi);
    const DD p0 = dd_two_prod(k, detail::kExactTwoPi0);
    const DD p1 = dd_two_prod(k, detail::kExactTwoPi1);
    const DD p2 = dd_two_prod(k, detail::kExactTwoPi2);
    // Full 106-bit DD accumulation across all 4 limbs (no 53-bit truncation when |k| <= 2^51).
    DD r = dd_two_sum(angle, -p0.hi);
    r = r - DD(p0.lo);
    r = r - p1;
    r = r - p2;
    r = r - DD(k * detail::kExactTwoPi3);
    if (dd_ge(r, detail::kPiDD)) {
        r = r - detail::kTwoPiDD;
    } else if (dd_lt(r, detail::kNegPiDD)) {
        r = r + detail::kTwoPiDD;
    }
    return r;
}

[[nodiscard]] inline double principal_value_exact_f64(double angle) noexcept {
    const double r = principal_value_exact_f64_dd(angle).hi;
    return r == 0.0 ? 0.0 : r;
}

[[nodiscard]] inline DD principal_value_exact_dd(const DD& angle) noexcept {
    if (!std::isfinite(angle.hi) || !std::isfinite(angle.lo)) [[unlikely]] {
        return DD(std::numeric_limits<double>::quiet_NaN());
    }
    if (angle.lo == 0.0) {
        return principal_value_exact_f64_dd(angle.hi);
    }
    const DD r_hi = principal_value_exact_f64_dd(angle.hi);
    const DD r_lo = (std::fabs(angle.lo) <= kPi) ? DD(angle.lo) : principal_value_exact_f64_dd(angle.lo);
    DD r = r_hi + r_lo;
    if (dd_ge(r, detail::kPiDD)) {
        r = r - detail::kTwoPiDD;
    } else if (dd_lt(r, detail::kNegPiDD)) {
        r = r + detail::kTwoPiDD;
    }
    if (dd_ge(r, detail::kPiDD)) {
        r = r - detail::kTwoPiDD;
    } else if (dd_lt(r, detail::kNegPiDD)) {
        r = r + detail::kTwoPiDD;
    }
    return r;
}

// 106-bit DoubleDouble shortest-arc signed angular difference (x - y) mod 2*pi_true in (-pi_true, pi_true]
// matching np.unwrap tie convention at exact +pi_true while eliminating multi-revolution unwrap drift.
[[nodiscard]] inline DD angle_diff_exact_dd(double x, double y) noexcept {
    if (!std::isfinite(x) || !std::isfinite(y)) [[unlikely]] {
        return DD(std::numeric_limits<double>::quiet_NaN());
    }
    const double diff = x - y;
    DD r = std::isfinite(diff)
        ? principal_value_exact_dd(dd_two_sum(x, -y))
        : principal_value_exact_dd(principal_value_exact_f64_dd(x) - principal_value_exact_f64_dd(y));
    if (dd_le(r, detail::kNegPiDD) && x > y) [[unlikely]] {
        r = r + detail::kTwoPiDD;
    }
    return r;
}

// Exact overflow-safe wrapped angle difference (x - y) mod 2*pi_true consistent with angle_diff_exact_dd.
[[nodiscard]] inline double angle_diff_exact(double x, double y) noexcept {
    const double r = angle_diff_exact_dd(x, y).hi;
    return r == 0.0 ? 0.0 : r;
}

// Wrap-free 106-bit DoubleDouble shortest-arc heading interpolation from raw knot headings.
[[nodiscard]] inline double exact_interp_heading_f64(
    double x_lo, double x_hi, double x, double h_lo, double h_hi) noexcept {
    if (!std::isfinite(h_lo) || !std::isfinite(h_hi) || x_hi == x_lo) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == x_lo) return principal_value_exact_f64(h_lo);
    if (x == x_hi) return principal_value_exact_f64(h_hi);
    const DD b_dd = principal_value_exact_f64_dd(h_lo);
    const DD dh_dd = angle_diff_exact_dd(h_hi, h_lo);
    if (!std::isfinite(x_hi - x_lo) || !std::isfinite(x - x_lo)) [[unlikely]] {
        x_lo = std::ldexp(x_lo, -2);
        x_hi = std::ldexp(x_hi, -2);
        x = std::ldexp(x, -2);
    }
    const DD alpha_dd = dd_two_sum(x, -x_lo) / dd_two_sum(x_hi, -x_lo);
    const double rh = principal_value_exact_dd(b_dd + alpha_dd * dh_dd).hi;
    return rh == 0.0 ? 0.0 : rh;
}

[[nodiscard]] inline DD exact_interp_heading_i64_dd(
    int64_t t_lo, int64_t t_hi, int64_t t, double h_lo, double h_hi) noexcept {
    if (!std::isfinite(h_lo) || !std::isfinite(h_hi) || t_hi == t_lo) [[unlikely]] {
        return DD(std::numeric_limits<double>::quiet_NaN());
    }
    if (t == t_lo) return principal_value_exact_f64_dd(h_lo);
    if (t == t_hi) return principal_value_exact_f64_dd(h_hi);
    const DD b_dd = principal_value_exact_f64_dd(h_lo);
    const DD dh_dd = angle_diff_exact_dd(h_hi, h_lo);
    const DD alpha_dd = dd_from_i64(t - t_lo) / dd_from_i64(t_hi - t_lo);
    return principal_value_exact_dd(b_dd + alpha_dd * dh_dd);
}

[[nodiscard]] inline double exact_interp_heading_i64(
    int64_t t_lo, int64_t t_hi, int64_t t, double h_lo, double h_hi) noexcept {
    const double rh = exact_interp_heading_i64_dd(t_lo, t_hi, t, h_lo, h_hi).hi;
    return rh == 0.0 ? 0.0 : rh;
}

[[nodiscard]] inline double exact_interp_heading_dd_x(
    const DD& x_lo, const DD& x_hi, const DD& x, double h_lo, double h_hi) noexcept {
    if (!std::isfinite(h_lo) || !std::isfinite(h_hi) || (x_hi.hi == x_lo.hi && x_hi.lo == x_lo.lo)) [[unlikely]] {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x.hi == x_lo.hi && x.lo == x_lo.lo) return principal_value_exact_f64(h_lo);
    if (x.hi == x_hi.hi && x.lo == x_hi.lo) return principal_value_exact_f64(h_hi);
    const DD b_dd = principal_value_exact_f64_dd(h_lo);
    const DD dh_dd = angle_diff_exact_dd(h_hi, h_lo);
    const DD alpha_dd = (x - x_lo) / (x_hi - x_lo);
    const double rh = principal_value_exact_dd(b_dd + alpha_dd * dh_dd).hi;
    return rh == 0.0 ? 0.0 : rh;
}

// 106-bit DoubleDouble sin/cos for a reduced DD angle x in [-pi, pi) (<= 2e-31 error).
inline void dd_sincos_reduced(const DD& x, DD& out_sin, DD& out_cos) noexcept {
    if (!std::isfinite(x.hi) || !std::isfinite(x.lo)) [[unlikely]] {
        const double q = std::numeric_limits<double>::quiet_NaN();
        out_sin = DD(q);
        out_cos = DD(q);
        return;
    }
    static constexpr DD kHalfPiDD{1.5707963267948966, 6.123233995736766e-17};
    static constexpr double kInvHalfPi = 0.636619772367581343075535;
    static constexpr DD kSinC[14] = {
        {-0.16666666666666666, -9.25185853854297e-18},
        {0.008333333333333333, 1.1564823173178714e-19},
        {-0.0001984126984126984, -1.7209558293420705e-22},
        {2.7557319223985893e-06, -1.858393274046472e-22},
        {-2.505210838544172e-08, 1.448814070935912e-24},
        {1.6059043836821613e-10, 1.2585294588752098e-26},
        {-7.647163731819816e-13, -7.03872877733453e-30},
        {2.8114572543455206e-15, 1.6508842730861433e-31},
        {-8.22063524662433e-18, -2.2141894119604265e-34},
        {1.9572941063391263e-20, -1.3643503830087908e-36},
        {-3.868170170630684e-23, 8.843177655482344e-40},
        {6.446950284384474e-26, -1.9330404233703465e-42},
        {-9.183689863795546e-29, -1.4303150396787322e-45},
        {1.1309962886447716e-31, 1.0498015412959506e-47},
    };
    static constexpr DD kCosC[14] = {
        {-0.5, 0.0},
        {0.041666666666666664, 2.3129646346357427e-18},
        {-0.001388888888888889, 5.300543954373577e-20},
        {2.48015873015873e-05, 2.1511947866775882e-23},
        {-2.755731922398589e-07, -2.3767714622250297e-23},
        {2.08767569878681e-09, -1.20734505911326e-25},
        {-1.1470745597729725e-11, -2.0655512752830745e-28},
        {4.779477332387385e-14, 4.399205485834081e-31},
        {-1.5619206968586225e-16, -1.1910679660273754e-32},
        {4.110317623312165e-19, 1.4412973378659527e-36},
        {-8.896791392450574e-22, 7.911402614872376e-38},
        {1.6117375710961184e-24, -3.6846573564509766e-41},
        {-2.4795962632247976e-27, 1.2953730964765229e-43},
        {3.279889237069838e-30, 1.5117542744029879e-46},
    };
    const int q = static_cast<int>(std::rint(x.hi * kInvHalfPi));
    const DD r = x - DD(static_cast<double>(q)) * kHalfPiDD;
    const DD r2 = r * r;
    // Upper terms i=13..8 have magnitude <= 3.3e-18 (float64 error <= 4e-34 << 2^-106);
    // evaluating them in float64 before switching to 106-bit DD at i=7 preserves full 106-bit accuracy.
    const double r2f = r2.hi;
    double ps_f = kSinC[13].hi;
    double pc_f = kCosC[13].hi;
    for (int i = 12; i >= 8; --i) {
        ps_f = ps_f * r2f + kSinC[i].hi;
        pc_f = pc_f * r2f + kCosC[i].hi;
    }
    DD ps(ps_f);
    DD pc(pc_f);
    for (int i = 7; i >= 0; --i) {
        ps = ps * r2 + kSinC[i];
        pc = pc * r2 + kCosC[i];
    }
    const DD sin_r = r + (r * r2) * ps;
    const DD cos_r = DD(1.0) + r2 * pc;
    switch (q & 3) {
        case 0: out_sin = sin_r; out_cos = cos_r; break;
        case 1: out_sin = cos_r; out_cos = -sin_r; break;
        case 2: out_sin = -sin_r; out_cos = -cos_r; break;
        default: out_sin = -cos_r; out_cos = sin_r; break;
    }
}

// 106-bit DoubleDouble sin/cos for arbitrary finite double angle (<= 2e-31 error).
inline void dd_sincos(double angle, DD& out_sin, DD& out_cos) noexcept {
    if (!std::isfinite(angle)) [[unlikely]] {
        const double q = std::numeric_limits<double>::quiet_NaN();
        out_sin = DD(q);
        out_cos = DD(q);
        return;
    }
    const DD reduced = (std::fabs(angle) <= kPi) ? DD(angle) : principal_value_exact_f64_dd(angle);
    dd_sincos_reduced(reduced, out_sin, out_cos);
}

// 106-bit DoubleDouble sin/cos for arbitrary finite DD angle (<= 2e-31 error).
inline void dd_sincos_dd(const DD& angle, DD& out_sin, DD& out_cos) noexcept {
    if (!std::isfinite(angle.hi) || !std::isfinite(angle.lo)) [[unlikely]] {
        const double q = std::numeric_limits<double>::quiet_NaN();
        out_sin = DD(q);
        out_cos = DD(q);
        return;
    }
    dd_sincos_reduced(principal_value_exact_dd(angle), out_sin, out_cos);
}

constexpr Py_ssize_t kBlockSegs = 8;

struct OBB2D {
    double cx;
    double cy;
    double hx;
    double hy;
    double ux;
    double uy;
    double minx;
    double miny;
    double maxx;
    double maxy;
};

struct BlockAABB {
    double minx;
    double miny;
    double maxx;
    double maxy;
    Py_ssize_t seg_start;
    Py_ssize_t seg_end;
};

struct CandHit {
    double d_lb;
    Py_ssize_t idx;
    uint8_t status;  // 1 = borderline (verify with Shapely), 2 = proven intersecting

    auto operator<=>(const CandHit&) const = default;
};

inline double point_to_segment_dist_sq(
    double px, double py,
    double ax, double ay,
    double bx, double by) noexcept {
    const double abx = bx - ax;
    const double aby = by - ay;
    const double apx = px - ax;
    const double apy = py - ay;
    const double ab_len2 = abx * abx + aby * aby;
    if (ab_len2 <= 0.0) {
        return apx * apx + apy * apy;
    }
    double t = (apx * abx + apy * aby) / ab_len2;
    if (t < 0.0) {
        t = 0.0;
    } else if (t > 1.0) {
        t = 1.0;
    }
    const double dx = apx - t * abx;
    const double dy = apy - t * aby;
    return dx * dx + dy * dy;
}

inline double segment_to_segment_dist_sq(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy) noexcept {
    const double abx = bx - ax;
    const double aby = by - ay;
    const double cdx = dx - cx;
    const double cdy = dy - cy;

    const double o1 = abx * (cy - ay) - aby * (cx - ax);
    const double o2 = abx * (dy - ay) - aby * (dx - ax);
    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) {
        const double o3 = cdx * (ay - cy) - cdy * (ax - cx);
        const double o4 = cdx * (by - cy) - cdy * (bx - cx);
        if ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) {
            return 0.0;
        }
    }

    double d2 = point_to_segment_dist_sq(ax, ay, cx, cy, dx, dy);
    const double d2b = point_to_segment_dist_sq(bx, by, cx, cy, dx, dy);
    if (d2b < d2) d2 = d2b;
    const double d2c = point_to_segment_dist_sq(cx, cy, ax, ay, bx, by);
    if (d2c < d2) d2 = d2c;
    const double d2d = point_to_segment_dist_sq(dx, dy, ax, ay, bx, by);
    if (d2d < d2) d2 = d2d;
    return d2;
}

inline bool point_within_polyline(
    double px, double py,
    const double* q_pts, Py_ssize_t m,
    double thr2) noexcept {
    if (m <= 0) {
        return false;
    }
    if (m == 1) {
        const double dx = px - q_pts[0];
        const double dy = py - q_pts[1];
        return (dx * dx + dy * dy) <= thr2;
    }
    for (Py_ssize_t j = 0; j < m - 1; ++j) {
        const double ax = q_pts[2 * j];
        const double ay = q_pts[2 * j + 1];
        const double bx = q_pts[2 * j + 2];
        const double by = q_pts[2 * j + 3];
        if (point_to_segment_dist_sq(px, py, ax, ay, bx, by) <= thr2) {
            return true;
        }
    }
    return false;
}

inline bool polyline_within_polyline(
    const double* p_pts, Py_ssize_t k,
    const double* q_pts, Py_ssize_t m,
    double thr, double thr2) noexcept {
    if (k <= 0 || m <= 0) {
        return false;
    }
    if (k == 1) {
        return point_within_polyline(p_pts[0], p_pts[1], q_pts, m, thr2);
    }
    if (m == 1) {
        return point_within_polyline(q_pts[0], q_pts[1], p_pts, k, thr2);
    }
    for (Py_ssize_t i = 0; i < k - 1; ++i) {
        const double ax = p_pts[2 * i];
        const double ay = p_pts[2 * i + 1];
        const double bx = p_pts[2 * i + 2];
        const double by = p_pts[2 * i + 3];
        const double p_minx = (ax < bx ? ax : bx) - thr;
        const double p_maxx = (ax > bx ? ax : bx) + thr;
        const double p_miny = (ay < by ? ay : by) - thr;
        const double p_maxy = (ay > by ? ay : by) + thr;

        for (Py_ssize_t j = 0; j < m - 1; ++j) {
            const double cx = q_pts[2 * j];
            const double cy = q_pts[2 * j + 1];
            const double dx = q_pts[2 * j + 2];
            const double dy = q_pts[2 * j + 3];
            const double q_minx = cx < dx ? cx : dx;
            const double q_maxx = cx > dx ? cx : dx;
            if (q_maxx < p_minx || q_minx > p_maxx) continue;
            const double q_miny = cy < dy ? cy : dy;
            const double q_maxy = cy > dy ? cy : dy;
            if (q_maxy < p_miny || q_miny > p_maxy) continue;
            if (segment_to_segment_dist_sq(ax, ay, bx, by, cx, cy, dx, dy) <= thr2) {
                return true;
            }
        }
    }
    return false;
}

inline OBB2D make_obb(double cx, double cy, double hx, double hy, double ux, double uy) noexcept {
    const double aux = std::fabs(ux);
    const double auy = std::fabs(uy);
    const double ex = (aux == 0.0 ? 0.0 : aux * hx) + (auy == 0.0 ? 0.0 : auy * hy);
    const double ey = (auy == 0.0 ? 0.0 : auy * hx) + (aux == 0.0 ? 0.0 : aux * hy);
    return OBB2D{cx, cy, hx, hy, ux, uy, cx - ex, cy - ey, cx + ex, cy + ey};
}

// 2D OBB-vs-OBB SAT test with signed slack:
//   slack > 0 (e.g. +1e-9): conservative outer test (zero false negatives)
//   slack < 0 (e.g. -1e-9): strict inner test (zero false positives)
inline bool obb_intersects_obb_slack(const OBB2D& a, const OBB2D& b, double slack) noexcept {
    if (a.maxx + slack < b.minx || a.minx - slack > b.maxx ||
        a.maxy + slack < b.miny || a.miny - slack > b.maxy) [[likely]] {
        return false;
    }
    const double dx = b.cx - a.cx;
    const double dy = b.cy - a.cy;

    const double c00 = std::fabs(a.ux * b.ux + a.uy * b.uy);
    const double c01 = std::fabs(-a.ux * b.uy + a.uy * b.ux);

    if (std::fabs(dx * a.ux + dy * a.uy) > a.hx + b.hx * c00 + b.hy * c01 + slack) [[likely]] {
        return false;
    }
    if (std::fabs(-dx * a.uy + dy * a.ux) > a.hy + b.hx * c01 + b.hy * c00 + slack) [[likely]] {
        return false;
    }
    if (std::fabs(dx * b.ux + dy * b.uy) > b.hx + a.hx * c00 + a.hy * c01 + slack) {
        return false;
    }
    if (std::fabs(-dx * b.uy + dy * b.ux) > b.hy + a.hx * c01 + a.hy * c00 + slack) {
        return false;
    }
    return true;
}

// Conservative exact 2D OBB-vs-disk test (r and r2 include outer eps margin).
inline bool obb_intersects_disk(const OBB2D& obb, double px, double py, double r, double r2) noexcept {
    if (px + r < obb.minx || px - r > obb.maxx || py + r < obb.miny || py - r > obb.maxy) [[likely]] {
        return false;
    }
    const double dx = px - obb.cx;
    const double dy = py - obb.cy;
    const double lx = std::fabs(dx * obb.ux + dy * obb.uy);
    const double ly = std::fabs(-dx * obb.uy + dy * obb.ux);
    const double ex = lx > obb.hx ? (lx - obb.hx) : 0.0;
    const double ey = ly > obb.hy ? (ly - obb.hy) : 0.0;
    return (ex * ex + ey * ey) <= r2;
}

inline double aabb_dist(const double* a, const double* b) noexcept {
    double dx = 0.0;
    if (a[2] < b[0]) {
        dx = b[0] - a[2];
    } else if (b[2] < a[0]) {
        dx = a[0] - b[2];
    }
    double dy = 0.0;
    if (a[3] < b[1]) {
        dy = b[1] - a[3];
    } else if (b[3] < a[1]) {
        dy = a[1] - b[3];
    }
    return std::hypot(dx, dy);
}

// Build coarse block AABBs over q_pts segments (pure min/max, zero hypot) and track valid segments.
inline void build_q_blocks(
    const double* q_pts,
    Py_ssize_t m,
    double q_pad,
    std::vector<BlockAABB>& blocks,
    bool& any_nondeg_seg) {
    blocks.clear();
    any_nondeg_seg = false;
    if (m < 2) {
        return;
    }
    const Py_ssize_t n_segs = m - 1;
    blocks.reserve(static_cast<size_t>((n_segs + kBlockSegs - 1) / kBlockSegs));
    for (Py_ssize_t s0 = 0; s0 < n_segs; s0 += kBlockSegs) {
        const Py_ssize_t s1 = (s0 + kBlockSegs < n_segs) ? (s0 + kBlockSegs) : n_segs;
        double minx = q_pts[2 * s0];
        double maxx = minx;
        double miny = q_pts[2 * s0 + 1];
        double maxy = miny;
        for (Py_ssize_t v = s0 + 1; v <= s1; ++v) {
            const double x = q_pts[2 * v];
            const double y = q_pts[2 * v + 1];
            if (x < minx) minx = x;
            if (x > maxx) maxx = x;
            if (y < miny) miny = y;
            if (y > maxy) maxy = y;
            if (!any_nondeg_seg) {
                const double dx = x - q_pts[2 * (v - 1)];
                const double dy = y - q_pts[2 * (v - 1) + 1];
                if (dx * dx + dy * dy > 1e-24) {
                    any_nondeg_seg = true;
                }
            }
        }
        blocks.push_back(BlockAABB{minx - q_pad, miny - q_pad, maxx + q_pad, maxy + q_pad, s0, s1});
    }
}

// Classify OBB against flat-capped query polyline q_pts using lazy block-AABB traversal:
//   0 = proven disjoint
//   1 = borderline (may intersect; verify with Shapely)
//   2 = proven strictly intersecting interior of a query segment rectangle
inline uint8_t classify_obb_vs_q(
    const OBB2D& box_outer,
    const OBB2D& box_inner,
    bool has_inner_box,
    const double* q_pts,
    Py_ssize_t m,
    double q_half_w,
    double eps,
    double inner_eps,
    const std::vector<BlockAABB>& q_blocks,
    bool q_has_nondeg) noexcept {
    const double q_r = q_half_w + eps;
    const double q_r2 = q_r * q_r;
    if (!q_has_nondeg) {
        return obb_intersects_disk(box_outer, q_pts[0], q_pts[1], q_r, q_r2) ? 1 : 0;
    }

    const double q_hw_in = q_half_w - inner_eps;
    const bool can_inner_q = has_inner_box && (q_hw_in > 1e-3);
    const Py_ssize_t last_seg = m - 2;
    const bool q_closed = (m >= 3 &&
        std::fabs(q_pts[0] - q_pts[2 * (m - 1)]) <= 1e-12 &&
        std::fabs(q_pts[1] - q_pts[2 * (m - 1) + 1]) <= 1e-12);
    uint8_t status = 0;

    for (const auto& blk : q_blocks) {
        if (blk.maxx < box_outer.minx || blk.minx > box_outer.maxx ||
            blk.maxy < box_outer.miny || blk.miny > box_outer.maxy) {
            continue;
        }
        for (Py_ssize_t j = blk.seg_start; j < blk.seg_end; ++j) {
            const double ax = q_pts[2 * j];
            const double ay = q_pts[2 * j + 1];
            const double bx = q_pts[2 * j + 2];
            const double by = q_pts[2 * j + 3];
            const double s_minx = (ax < bx ? ax : bx) - q_r;
            const double s_maxx = (ax > bx ? ax : bx) + q_r;
            if (s_maxx < box_outer.minx || s_minx > box_outer.maxx) {
                continue;
            }
            const double s_miny = (ay < by ? ay : by) - q_r;
            const double s_maxy = (ay > by ? ay : by) + q_r;
            if (s_maxy < box_outer.miny || s_miny > box_outer.maxy) {
                continue;
            }
            const double dx = bx - ax;
            const double dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 1e-24) {
                if (dx != 0.0 || dy != 0.0) {
                    // Microscopic non-zero segment: GEOS still treats it as a real segment; mark borderline.
                    const double r_tiny = q_r + std::hypot(dx, dy);
                    if (obb_intersects_disk(box_outer, ax, ay, r_tiny, r_tiny * r_tiny)) {
                        status = 1;
                    }
                }
                continue;
            }
            const double len = std::sqrt(len2);
            const double inv_len = 1.0 / len;
            const double ux = dx * inv_len;
            const double uy = dy * inv_len;
            const double scx = 0.5 * (ax + bx);
            const double scy = 0.5 * (ay + by);

            if (can_inner_q) {
                const double hl_in = 0.5 * len - inner_eps;
                if (hl_in > 1e-3) {
                    const OBB2D seg_in = make_obb(scx, scy, hl_in, q_hw_in, ux, uy);
                    if (obb_intersects_obb_slack(box_inner, seg_in, -1e-9)) {
                        return 2;
                    }
                }
            }
            if (status == 0) {
                const OBB2D seg_out = make_obb(scx, scy, 0.5 * len + eps, q_r, ux, uy);
                if (obb_intersects_obb_slack(box_outer, seg_out, 1e-9)) {
                    status = 1;
                } else {
                    // Check round-join disks at interior vertices and at the closed-loop seam.
                    if ((q_closed || j > 0) && obb_intersects_disk(box_outer, ax, ay, q_r, q_r2)) {
                        status = 1;
                    } else if ((q_closed || j < last_seg) && obb_intersects_disk(box_outer, bx, by, q_r, q_r2)) {
                        status = 1;
                    }
                }
            }
        }
    }
    return status;
}

// Classify candidate flat-capped polyline p_pts (width p_hw) against query polyline q_pts:
//   0 = proven disjoint, 1 = borderline, 2 = proven intersecting.
inline uint8_t classify_polyline_vs_q(
    const double* p_pts,
    Py_ssize_t k,
    double p_hw,
    const double* q_pts,
    Py_ssize_t m,
    double q_half_w,
    double eps,
    double inner_eps,
    const std::vector<BlockAABB>& q_blocks,
    bool q_has_nondeg) noexcept {
    if (k <= 0) {
        return 0;
    }
    const double p_r = p_hw + eps;
    const double q_r = q_half_w + eps;
    const double p_hw_in = p_hw - inner_eps;
    const bool can_inner_p = p_hw_in > 1e-3;
    const double q_hw_in = q_half_w - inner_eps;
    const bool can_inner_q = can_inner_p && (q_hw_in > 1e-3);
    const Py_ssize_t p_last = k - 2;
    const Py_ssize_t q_last = m - 2;
    const bool p_closed = (k >= 3 &&
        std::fabs(p_pts[0] - p_pts[2 * (k - 1)]) <= 1e-12 &&
        std::fabs(p_pts[1] - p_pts[2 * (k - 1) + 1]) <= 1e-12);
    const bool q_closed = (m >= 3 &&
        std::fabs(q_pts[0] - q_pts[2 * (m - 1)]) <= 1e-12 &&
        std::fabs(q_pts[1] - q_pts[2 * (m - 1) + 1]) <= 1e-12);

    if (k == 1) {
        const double px = p_pts[0];
        const double py = p_pts[1];
        const double rr = p_r + q_r;
        return point_within_polyline(px, py, q_pts, m, rr * rr) ? 1 : 0;
    }

    uint8_t status = 0;
    bool p_has_nondeg = false;
    const double p_r2 = p_r * p_r;
    const double q_r2 = q_r * q_r;
    const double rr = p_r + q_r;
    const double rr2 = rr * rr;

    for (Py_ssize_t i = 0; i < k - 1; ++i) {
        const double pax = p_pts[2 * i];
        const double pay = p_pts[2 * i + 1];
        const double pbx = p_pts[2 * i + 2];
        const double pby = p_pts[2 * i + 3];
        const double pdx = pbx - pax;
        const double pdy = pby - pay;
        const double plen2 = pdx * pdx + pdy * pdy;
        if (plen2 <= 1e-24) {
            if (pdx != 0.0 || pdy != 0.0) {
                return 1;
            }
            continue;
        }
        p_has_nondeg = true;
        const double p_minx = (pax < pbx ? pax : pbx) - p_r;
        const double p_maxx = (pax > pbx ? pax : pbx) + p_r;
        const double p_miny = (pay < pby ? pay : pby) - p_r;
        const double p_maxy = (pay > pby ? pay : pby) + p_r;

        if (!q_has_nondeg) {
            if (status == 0) {
                const double plen = std::sqrt(plen2);
                const double inv = 1.0 / plen;
                const OBB2D p_out = make_obb(0.5 * (pax + pbx), 0.5 * (pay + pby), 0.5 * plen + eps, p_r, pdx * inv, pdy * inv);
                if (obb_intersects_disk(p_out, q_pts[0], q_pts[1], q_r, q_r2)) {
                    status = 1;
                }
            }
            continue;
        }

        bool p_obb_ready = false;
        OBB2D p_out{};
        OBB2D p_in{};
        bool p_in_valid = false;

        for (const auto& blk : q_blocks) {
            if (blk.maxx < p_minx || blk.minx > p_maxx ||
                blk.maxy < p_miny || blk.miny > p_maxy) {
                continue;
            }
            for (Py_ssize_t j = blk.seg_start; j < blk.seg_end; ++j) {
                const double qax = q_pts[2 * j];
                const double qay = q_pts[2 * j + 1];
                const double qbx = q_pts[2 * j + 2];
                const double qby = q_pts[2 * j + 3];
                const double q_minx = (qax < qbx ? qax : qbx) - q_r;
                const double q_maxx = (qax > qbx ? qax : qbx) + q_r;
                if (q_maxx < p_minx || q_minx > p_maxx) continue;
                const double q_miny = (qay < qby ? qay : qby) - q_r;
                const double q_maxy = (qay > qby ? qay : qby) + q_r;
                if (q_maxy < p_miny || q_miny > p_maxy) continue;

                const double qdx = qbx - qax;
                const double qdy = qby - qay;
                const double qlen2 = qdx * qdx + qdy * qdy;
                if (qlen2 <= 1e-24) {
                    if (qdx != 0.0 || qdy != 0.0) {
                        return 1;
                    }
                    continue;
                }

                if (!p_obb_ready) {
                    const double plen = std::sqrt(plen2);
                    const double pinv = 1.0 / plen;
                    const double pux = pdx * pinv;
                    const double puy = pdy * pinv;
                    const double pcx = 0.5 * (pax + pbx);
                    const double pcy = 0.5 * (pay + pby);
                    p_out = make_obb(pcx, pcy, 0.5 * plen + eps, p_r, pux, puy);
                    const double phl_in = 0.5 * plen - inner_eps;
                    p_in_valid = can_inner_q && (phl_in > 1e-3);
                    if (p_in_valid) {
                        p_in = make_obb(pcx, pcy, phl_in, p_hw_in, pux, puy);
                    }
                    p_obb_ready = true;
                }

                const double qlen = std::sqrt(qlen2);
                const double qinv = 1.0 / qlen;
                const double qux = qdx * qinv;
                const double quy = qdy * qinv;
                const double qcx = 0.5 * (qax + qbx);
                const double qcy = 0.5 * (qay + qby);

                if (p_in_valid) {
                    const double qhl_in = 0.5 * qlen - inner_eps;
                    if (qhl_in > 1e-3) {
                        const OBB2D q_in = make_obb(qcx, qcy, qhl_in, q_hw_in, qux, quy);
                        if (obb_intersects_obb_slack(p_in, q_in, -1e-9)) {
                            return 2;
                        }
                    }
                }
                if (status == 0) {
                    const OBB2D q_out = make_obb(qcx, qcy, 0.5 * qlen + eps, q_r, qux, quy);
                    const bool p_has_a = p_closed || i > 0;
                    const bool p_has_b = p_closed || i < p_last;
                    const bool q_has_a = q_closed || j > 0;
                    const bool q_has_b = q_closed || j < q_last;
                    if (obb_intersects_obb_slack(p_out, q_out, 1e-9)) {
                        status = 1;
                    } else if ((q_has_a && obb_intersects_disk(p_out, qax, qay, q_r, q_r2)) ||
                               (q_has_b && obb_intersects_disk(p_out, qbx, qby, q_r, q_r2)) ||
                               (p_has_a && obb_intersects_disk(q_out, pax, pay, p_r, p_r2)) ||
                               (p_has_b && obb_intersects_disk(q_out, pbx, pby, p_r, p_r2))) {
                        status = 1;
                    } else if (p_has_a && q_has_a &&
                               ((pax - qax) * (pax - qax) + (pay - qay) * (pay - qay) <= rr2)) {
                        status = 1;
                    } else if (p_has_a && q_has_b &&
                               ((pax - qbx) * (pax - qbx) + (pay - qby) * (pay - qby) <= rr2)) {
                        status = 1;
                    } else if (p_has_b && q_has_a &&
                               ((pbx - qax) * (pbx - qax) + (pby - qay) * (pby - qay) <= rr2)) {
                        status = 1;
                    } else if (p_has_b && q_has_b &&
                               ((pbx - qbx) * (pbx - qbx) + (pby - qby) * (pby - qby) <= rr2)) {
                        status = 1;
                    }
                }
            }
        }
    }

    if (!p_has_nondeg) {
        return point_within_polyline(p_pts[0], p_pts[1], q_pts, m, rr2) ? 1 : 0;
    }
    return status;
}

struct ScopedBuffer {
    Py_buffer view{};
    bool valid{false};

    bool acquire(PyObject* obj, int flags = PyBUF_ND | PyBUF_C_CONTIGUOUS) noexcept {
        if (PyObject_GetBuffer(obj, &view, flags) != 0) [[unlikely]] {
            return false;
        }
        valid = true;
        return true;
    }

    template <typename T>
    [[nodiscard]] std::span<const T> as_const_span() const noexcept {
        const auto count = static_cast<size_t>(view.len / static_cast<Py_ssize_t>(sizeof(T)));
        return {static_cast<const T*>(view.buf), count};
    }

    template <typename T>
    [[nodiscard]] std::span<T> as_mut_span() const noexcept {
        const auto count = static_cast<size_t>(view.len / static_cast<Py_ssize_t>(sizeof(T)));
        return {static_cast<T*>(view.buf), count};
    }

    ~ScopedBuffer() {
        if (valid) {
            PyBuffer_Release(&view);
        }
    }
};


inline bool has_any_local_seg(
    const double* q_pts,
    const std::vector<BlockAABB>& q_blocks,
    const double* b,
    double pad,
    Py_ssize_t first_seg = -1,
    Py_ssize_t last_seg = -1,
    double end_pad = -1.0) noexcept {
    const double bx0 = b[0], by0 = b[1], bx1 = b[2], by1 = b[3];
    const double ep = (end_pad > pad) ? end_pad : pad;
    for (const auto& blk : q_blocks) {
        if (blk.maxx < bx0 || blk.minx > bx1 || blk.maxy < by0 || blk.miny > by1) {
            continue;
        }
        for (Py_ssize_t j = blk.seg_start; j < blk.seg_end; ++j) {
            const double sp = (j == first_seg || j == last_seg) ? ep : pad;
            const double ax = q_pts[2 * j];
            const double ay = q_pts[2 * j + 1];
            const double cx = q_pts[2 * j + 2];
            const double cy = q_pts[2 * j + 3];
            const double sminx = (ax < cx ? ax : cx) - sp;
            const double smaxx = (ax > cx ? ax : cx) + sp;
            if (smaxx < bx0 || sminx > bx1) continue;
            const double sminy = (ay < cy ? ay : cy) - sp;
            const double smaxy = (ay > cy ? ay : cy) + sp;
            if (smaxy < by0 || sminy > by1) continue;
            return true;
        }
    }
    return false;
}

// Collect coalesced vertex runs [v_start, v_end] (inclusive) of segments whose padded AABB overlaps b.
inline void collect_local_seg_runs(
    const double* q_pts,
    const std::vector<BlockAABB>& q_blocks,
    const double* b,
    double pad,
    std::vector<std::pair<Py_ssize_t, Py_ssize_t>>& runs,
    Py_ssize_t first_seg = -1,
    Py_ssize_t last_seg = -1,
    double end_pad = -1.0) noexcept {
    runs.clear();
    const double bx0 = b[0], by0 = b[1], bx1 = b[2], by1 = b[3];
    const double ep = (end_pad > pad) ? end_pad : pad;
    for (const auto& blk : q_blocks) {
        if (blk.maxx < bx0 || blk.minx > bx1 || blk.maxy < by0 || blk.miny > by1) {
            continue;
        }
        for (Py_ssize_t j = blk.seg_start; j < blk.seg_end; ++j) {
            const double sp = (j == first_seg || j == last_seg) ? ep : pad;
            const double ax = q_pts[2 * j];
            const double ay = q_pts[2 * j + 1];
            const double cx = q_pts[2 * j + 2];
            const double cy = q_pts[2 * j + 3];
            const double sminx = (ax < cx ? ax : cx) - sp;
            const double smaxx = (ax > cx ? ax : cx) + sp;
            if (smaxx < bx0 || sminx > bx1) continue;
            const double sminy = (ay < cy ? ay : cy) - sp;
            const double smaxy = (ay > cy ? ay : cy) + sp;
            if (smaxy < by0 || sminy > by1) continue;
            if (!runs.empty() && runs.back().second == j) {
                runs.back().second = j + 1;
            } else {
                runs.emplace_back(j, j + 1);
            }
        }
    }
}

// Block-AABB lazy 3-state OBB-vs-flat-corridor prefilter returning
// [(slot_idx, dist_lb, status), ...] sorted by (dist_lb, slot_idx) ascending.
//   status == 1: borderline (verify geom.intersects(q_buf) with Shapely)
//   status == 2: mathematically proven intersecting (skip q_buf construction & intersects!)

// Runtime SciPy interp1d linear formula selector:
//   false (default, SciPy >= 1.16): de Boor convex combination w_hi*y_hi + w_lo*y_lo
//   true  (SciPy <= 1.15):          slope formula ((y_hi - y_lo) / dx) * (p - x_lo) + y_lo
inline bool g_scipy_linear_slope = false;

// Exact linear scalar (x, y) interpolation matching installed scipy.interpolate.interp1d bit-for-bit.
inline void de_boor_interp_xy(
    const double* prog, const double* xy, Py_ssize_t n, double p, double& out_x, double& out_y) noexcept {
    const double* it = std::lower_bound(prog, prog + n, p);
    Py_ssize_t hi = it - prog;
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    const double dx = x_hi - x_lo;
    if (!g_scipy_linear_slope) [[likely]] {
        const double w_hi = (p - x_lo) / dx;
        const double w_lo = (x_hi - p) / dx;
        out_x = w_hi * xy[2 * hi] + w_lo * xy[2 * lo];
        out_y = w_hi * xy[2 * hi + 1] + w_lo * xy[2 * lo + 1];
    } else {
        const double dp = p - x_lo;
        out_x = ((xy[2 * hi] - xy[2 * lo]) / dx) * dp + xy[2 * lo];
        out_y = ((xy[2 * hi + 1] - xy[2 * lo + 1]) / dx) * dp + xy[2 * lo + 1];
    }
}


// Exact local-origin linear scalar (x, y) interpolation matching math_exact Python fast_path_interp_xy.
inline void exact_interp_xy(
    const double* prog, const double* xy, Py_ssize_t n, double p, double& out_x, double& out_y) noexcept {
    const double* it = std::lower_bound(prog, prog + n, p);
    Py_ssize_t hi = it - prog;
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    const double dx = x_hi - x_lo;
    if (dx == 0.0) [[unlikely]] {
        out_x = std::numeric_limits<double>::quiet_NaN();
        out_y = std::numeric_limits<double>::quiet_NaN();
        return;
    }
    out_x = exact_lerp_dd(x_lo, x_hi, p, xy[2 * lo], xy[2 * hi]).hi;
    out_y = exact_lerp_dd(x_lo, x_hi, p, xy[2 * lo + 1], xy[2 * hi + 1]).hi;
}


inline PyObject* call_alloc_k2(PyObject* alloc_fn, Py_ssize_t k) noexcept {
    PyObject* k_obj = PyLong_FromSsize_t(k);
    if (!k_obj) return nullptr;
    PyObject* out = PyObject_CallOneArg(alloc_fn, k_obj);
    Py_DECREF(k_obj);
    return out;
}

// path_trim_xy_c(prog_arr, xy_arr, start, end, alloc_k2_fn) -> ndarray[K, 2]

// Zero-alloc thread-local path slicing for direct C++ GEOS corridor queries.
inline const double* slice_path_up_to_tl(
    const double* prog, const double* xy, Py_ssize_t n, double progress,
    std::vector<double>& buf, Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_idx = std::upper_bound(prog, prog + n, progress) - prog;
    if (trim_idx < n) {
        double sx = 0.0, sy = 0.0;
        de_boor_interp_xy(prog, xy, n, progress, sx, sy);
        const Py_ssize_t tail_count = n - trim_idx;
        const Py_ssize_t k = tail_count + 1;
        buf.resize(static_cast<size_t>(2 * k));
        buf[0] = sx;
        buf[1] = sy;
        std::memcpy(buf.data() + 2, xy + 2 * trim_idx, static_cast<size_t>(tail_count) * 2 * sizeof(double));
        out_m = k;
        return buf.data();
    }
    out_m = 2;
    return xy + 2 * (n - 2);
}

inline const double* slice_path_range_tl(
    const double* prog, const double* xy, Py_ssize_t n, double start, double end,
    std::vector<double>& buf, Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_front = std::upper_bound(prog, prog + n, start) - prog;
    if (trim_front >= n) {
        out_m = 2;
        return xy + 2 * (n - 2);
    }
    const Py_ssize_t trim_end = (std::lower_bound(prog, prog + n, end) - prog) - 1;
    if (trim_end < 0) {
        out_m = 2;
        return xy;
    }
    double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
    de_boor_interp_xy(prog, xy, n, start, sx, sy);
    de_boor_interp_xy(prog, xy, n, end, ex, ey);
    const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
    const Py_ssize_t k = mid_count + 2;
    buf.resize(static_cast<size_t>(2 * k));
    buf[0] = sx;
    buf[1] = sy;
    if (mid_count > 0) {
        std::memcpy(buf.data() + 2, xy + 2 * trim_front, static_cast<size_t>(mid_count) * 2 * sizeof(double));
    }
    buf[static_cast<size_t>(2 * (k - 1))] = ex;
    buf[static_cast<size_t>(2 * (k - 1) + 1)] = ey;
    out_m = k;
    return buf.data();
}


// Prevent GCC -O3 constant-exponent pow folding so pow(x, 4.0) and pow(x, 2.0) match Python `**` bit-for-bit.
inline double pow_exact(double base, double exp) noexcept {
    volatile double ve = exp;
    return std::pow(base, ve);
}

inline double principal_value_f64(double angle) noexcept {
    return principal_value_t<double>(angle);
}

inline bool de_boor_interp_pose_raw(
    const double* prog, const double* xy, const double* hu, Py_ssize_t n, double p,
    double& out_x, double& out_y, double& out_h) noexcept {
    const std::span<const double> prog_span{prog, static_cast<size_t>(n)};
    const auto it = std::ranges::lower_bound(prog_span, p);
    Py_ssize_t hi = std::distance(prog_span.begin(), it);
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    const double dx = x_hi - x_lo;
    if (dx == 0.0) {
        return false;
    }
    double h_raw = 0.0;
    if (!g_scipy_linear_slope) [[likely]] {
        const double w_hi = (p - x_lo) / dx;
        const double w_lo = (x_hi - p) / dx;
        out_x = w_hi * xy[2 * hi] + w_lo * xy[2 * lo];
        out_y = w_hi * xy[2 * hi + 1] + w_lo * xy[2 * lo + 1];
        h_raw = w_hi * hu[hi] + w_lo * hu[lo];
    } else {
        const double dp = p - x_lo;
        out_x = ((xy[2 * hi] - xy[2 * lo]) / dx) * dp + xy[2 * lo];
        out_y = ((xy[2 * hi + 1] - xy[2 * lo + 1]) / dx) * dp + xy[2 * lo + 1];
        h_raw = ((hu[hi] - hu[lo]) / dx) * dp + hu[lo];
    }
    if (!std::isfinite(h_raw)) {
        return false;
    }
    out_h = principal_value_f64(h_raw);
    return true;
}


struct KinematicBicycleAlgoOut {
    double cx, cy, next_x, next_y, ra_rt_x, ra_rt_y, next_h;
    double next_vx, upd_ax, next_ang_v, ang_a, nsa, upd_sr;
};

[[nodiscard]] inline bool kinematic_bicycle_step_algo_raw(
    double ra_x, double ra_y, double h, double vx, double accel,
    double sa, double prev_ang_v, double ideal_ax, double ideal_sr,
    double dt, double accel_tc, double steer_tc, double max_sa, double wb, double r,
    KinematicBicycleAlgoOut& out) noexcept {
    const double ideal_sa = dt * ideal_sr + sa;
    const double upd_ax = dt / (dt + accel_tc) * (ideal_ax - accel) + accel;
    const double upd_sa = dt / (dt + steer_tc) * (ideal_sa - sa) + sa;
    const double upd_sr = (upd_sa - sa) / dt;

    const double ch_cur = std::cos(h), sh_cur = std::sin(h);
    double x_dot = vx * ch_cur, y_dot = vx * sh_cur;
    const double tan_sa = (sa == 0.0 && wb != 0.0) ? sa : std::tan(sa);
    const double yaw_dot = vx * tan_sa / wb;
    if (yaw_dot == 0.0) {
        x_dot = (x_dot + r) + (-r);
        y_dot = (y_dot + 0.0) + (-0.0);
    } else {
        const double yd_c = std::cos(yaw_dot), yd_s = std::sin(yaw_dot);
        x_dot = (x_dot + r * yd_c) + (-r) * yd_c;
        y_dot = (y_dot + r * yd_s) + (-r) * yd_s;
    }

    const double next_x = ra_x + x_dot * dt;
    const double next_y = ra_y + y_dot * dt;
    const double nh_raw = h + yaw_dot * dt;
    if (!std::isfinite(nh_raw)) [[unlikely]] return false;

    double mod_val = std::fmod(nh_raw - (-kPi), kTwoPi);
    if (mod_val != 0.0) {
        if ((mod_val < 0.0) != (kTwoPi < 0.0)) mod_val += kTwoPi;
    } else {
        mod_val = std::copysign(0.0, kTwoPi);
    }
    const double next_h = mod_val + (-kPi);

    const double next_vx = vx + upd_ax * dt;
    double nsa = sa + upd_sr * dt;
    if (std::isnan(max_sa)) {
        nsa = max_sa;
    } else {
        if (nsa < -max_sa) nsa = -max_sa;
        if (nsa > max_sa) nsa = max_sa;
    }
    const double tan_nsa = (nsa == 0.0 && wb != 0.0) ? nsa : std::tan(nsa);
    const double next_ang_v = next_vx * tan_nsa / wb;
    const double ang_a = (next_ang_v - prev_ang_v) / dt;

    const double ch = std::cos(next_h), sh = std::sin(next_h);
    const double cx = next_x + r * ch, cy = next_y + r * sh;
    out = KinematicBicycleAlgoOut{
        cx, cy, next_x, next_y, cx + (-r) * ch, cy + (-r) * sh, next_h,
        next_vx, upd_ax, next_ang_v, ang_a, nsa, upd_sr};
    return true;
}

}  // namespace nuplan_fast
