// Bit-exact corridor prefilter, GEOS corridor queries, and occupancy slot mutations.
#pragma once

#include "common.hpp"

namespace nuplan_fast {

struct PlannerQueryRaw {
    enum Kind { kNone = 0, kHit = 1, kTie = 2, kError = 3 };
    Kind kind{kNone};
    PyObject* gid{nullptr};       // borrowed from ids_list
    PyObject* geom_py{nullptr};   // borrowed from geoms_list
    double dist{0.0};
    Py_ssize_t lazy_delta{0};
};

PlannerQueryRaw planner_corridor_query_raw(
    const double* q_pts,
    Py_ssize_t m,
    double q_half_w,
    double ego_cx,
    double ego_cy,
    double ego_h,
    double ego_w,
    double ego_l,
    Py_ssize_t n,
    const double* aabbs,
    const uint8_t* kinds,
    const double* cx,
    const double* cy,
    const double* hx,
    const double* hy,
    const double* ux,
    const double* uy,
    PyObject* ego_token_obj,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    PyObject* geom_map_dict,
    double eps) noexcept;

PyObject* py_corridor_prefilter(PyObject* self, PyObject* args);
PyObject* py_corridor_prefilter_obb(PyObject* self, PyObject* args);
PyObject* py_corridor_query_nearest_geos(PyObject* self, PyObject* args);
PyObject* py_corridor_query_nearest_path_geos(PyObject* self, PyObject* args);
PyObject* py_planner_corridor_query_nearest_geos(PyObject* self, PyObject* args);
PyObject* py_planner_corridor_query_nearest_path_geos(PyObject* self, PyObject* args);
PyObject* py_upsert_open_loop_boxes_c(PyObject* self, PyObject* args);
PyObject* py_upsert_idm_c(PyObject* self, PyObject* args);
PyObject* py_remove_batch_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
