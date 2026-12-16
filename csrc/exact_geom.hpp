// Pure C++20 exact Euclidean geometry, zero-GEOS exact corridor queries,
// exact IDM rollouts/upserts, continuous-time swept-OBB SAT TTC, and polyline projection.
#pragma once

#include "common.hpp"

namespace nuplan_fast {

// Exact 2D Euclidean primitives (local shifted coordinates, <= 1e-14 accuracy)
bool obb_exact_intersects_obb(const OBB2D& a, const OBB2D& b) noexcept;
bool obb_exact_intersects_dd(
    double x1, double y1, double h1, double w1, double l1,
    double x2, double y2, double h2, double w2, double l2) noexcept;
double obb_exact_dist_point(const OBB2D& b, double px, double py) noexcept;
double obb_exact_dist_obb(const OBB2D& a, const OBB2D& b) noexcept;
double obb_exact_dist_dd(
    double x1, double y1, double h1, double w1, double l1,
    double x2, double y2, double h2, double w2, double l2) noexcept;
double obb_exact_dist_segment(const OBB2D& b, double ax, double ay, double bx, double by) noexcept;
double polyline_project_point_exact_strided_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride, double px, double py) noexcept;
double polyline_project_point_exact_raw(std::span<const double> pts_xy, double px, double py) noexcept;

// Precomputed polyline spatial/arc-length indices (PyCapsule-owned, C++20)
struct ExactPolylineIndex;
struct AlgoPolylineIndex;
ExactPolylineIndex* build_exact_polyline_index_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride);
void destroy_exact_polyline_index_raw(ExactPolylineIndex* idx) noexcept;
double exact_polyline_index_project_raw(ExactPolylineIndex* idx, double px, double py) noexcept;
double exact_polyline_index_length_raw(const ExactPolylineIndex* idx) noexcept;
void exact_polyline_index_nearest_pose_raw(
    ExactPolylineIndex* idx, double px, double py, double dh,
    double& out_x, double& out_y, double& out_heading) noexcept;
double exact_polyline_index_curvature_raw(
    const ExactPolylineIndex* idx, double arc_length, double dist) noexcept;

AlgoPolylineIndex* build_algo_polyline_index_raw(
    const double* pts, Py_ssize_t k, Py_ssize_t stride);
void destroy_algo_polyline_index_raw(AlgoPolylineIndex* idx) noexcept;
double algo_polyline_index_project_raw(AlgoPolylineIndex* idx, double px, double py) noexcept;
void algo_polyline_index_interpolate_xy_raw(
    const AlgoPolylineIndex* idx, double arc_length, double& out_x, double& out_y) noexcept;
void algo_polyline_index_nearest_pose_raw(
    AlgoPolylineIndex* idx, double px, double py, double dh,
    double& out_x, double& out_y, double& out_heading) noexcept;

// Continuous-time exact swept-OBB SAT TTC on [0, time_horizon].
// Returns exact t_enter in [0, time_horizon], or -1.0 if no collision occurs.
double swept_obb_ttc_exact(
    double ax, double ay, double ah, double al, double aw, double avx, double avy,
    double bx, double by, double bh, double bl, double bw, double bvx, double bvy,
    double time_horizon) noexcept;

// Swap-remove sync hook for ExactCorridorCache capsule owned by FastOccupancyIndex
void exact_corridor_cache_swap_pop(PyObject* cap, Py_ssize_t slot, Py_ssize_t last) noexcept;

// Python C-API entrypoints
PyObject* py_compute_ttc_frame_exact_c(PyObject* self, PyObject* args);
PyObject* py_compute_ttc_frame_algo_c(PyObject* self, PyObject* args);
PyObject* py_corridor_query_nearest_path_exact_c(PyObject* self, PyObject* args);
PyObject* py_planner_corridor_query_nearest_path_exact_c(PyObject* self, PyObject* args);
PyObject* py_idm_planner_rollout_exact_c(PyObject* self, PyObject* args);
PyObject* py_idm_planner_plan_exact_c(PyObject* self, PyObject* args);
PyObject* py_idm_planner_plan_algo_c(PyObject* self, PyObject* args);
PyObject* py_build_precomputed_path_segments_c(PyObject* self, PyObject* args);
PyObject* py_build_red_light_path_hits_c(PyObject* self, PyObject* args);
PyObject* py_exact_corridor_cache_create_c(PyObject* self, PyObject* args);
PyObject* py_idm_propagate_agents_batch_exact_c(PyObject* self, PyObject* args);
PyObject* py_idm_propagate_agents_batch_algo_c(PyObject* self, PyObject* args);
PyObject* py_find_new_collisions_exact_c(PyObject* self, PyObject* args);
PyObject* py_find_new_collisions_algo_c(PyObject* self, PyObject* args);
PyObject* py_upsert_idm_path_range_exact_c(PyObject* self, PyObject* args);
PyObject* py_upsert_corridor_rel_exact_c(PyObject* self, PyObject* args);
PyObject* py_corridor_path_intersects_geom_c(PyObject* self, PyObject* args);
PyObject* py_exact_corridor_slot_dist_geom_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
