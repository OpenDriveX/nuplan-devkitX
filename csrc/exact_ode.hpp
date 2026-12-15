// Exact <= 1e-12 ODE integrators for KinematicBicycleModel, SimplePlanner, and IDMPolicy.
#pragma once

#include "common.hpp"

namespace nuplan_fast {

struct BicycleExactResult {
    double dx;
    double dy;
    double next_h;
    double next_v;
    double next_a;
    double next_sa;
    double next_sr;
    double next_ang_v;
    double next_ang_a;
};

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
    double tau_s) noexcept;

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
    double& out_v) noexcept;

PyObject* py_simple_planner_rollout_exact_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
