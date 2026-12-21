// Exact 106-bit DoubleDouble O(M) banded LQR profile solvers and exact ZOH lateral LQR.
#pragma once

#include "common.hpp"

namespace nuplan_fast {

// Raw C++ solvers (also reusable by fused trajectory tracker)
void solve_vel_accel_exact_dd(
    const double* dxy,
    const double* hdg,
    Py_ssize_t m,
    double dt,
    double jerk_penalty,
    double* out_vel,
    double* out_accel) noexcept;

void solve_curv_rate_exact_dd(
    const double* dhdg,
    const double* vel,
    Py_ssize_t m,
    double dt,
    double curv_rate_penalty,
    double init_curv_penalty,
    double* out_curv,
    double* out_curv_rate,
    bool* out_zero_denom = nullptr) noexcept;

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
    bool* out_zero_denom = nullptr) noexcept;

double solve_lateral_lqr_exact_mat_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    const double* q_mat_3x3,
    double r_lat,
    bool* out_zero_denom = nullptr) noexcept;

// 106-bit DoubleDouble Savitzky-Golay convolution + edge polynomial operator (odd & even windows)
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
    double* out) noexcept;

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
    bool* out_zero_denom = nullptr) noexcept;

double solve_lateral_lqr_algo_mat_raw(
    double lat_err,
    double hdg_err,
    double steer_angle,
    const double* vel_profile,
    const double* curv_profile,
    Py_ssize_t horizon,
    double dt,
    double wheel_base,
    const double* q_mat_3x3,
    double r_lat,
    bool* out_zero_denom = nullptr) noexcept;

[[nodiscard]] bool solve_vel_accel_f64_fast(
    const double* dxy,
    const double* hdg,
    Py_ssize_t m,
    double dt,
    double jerk_penalty,
    double* out_vel) noexcept;

[[nodiscard]] bool solve_curv_rate_f64_fast(
    const double* dhdg,
    const double* vel,
    Py_ssize_t m,
    double dt,
    double curv_rate_penalty,
    double init_curv_penalty,
    double* out_curv) noexcept;

// Python C-API entrypoints
PyObject* py_fit_vel_accel_exact_c(PyObject* self, PyObject* args);
PyObject* py_fit_curv_rate_exact_c(PyObject* self, PyObject* args);
PyObject* py_lqr_track_step_exact_c(PyObject* self, PyObject* args);
PyObject* py_lqr_track_step_algo_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
