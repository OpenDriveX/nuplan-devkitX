// Bit-exact SQLite batch parser, path/trajectory de Boor, LQR pinv cache, and rollouts.
#pragma once

#include "common.hpp"

namespace nuplan_fast {

PyObject* py_parse_tracked_objects_batch_c(PyObject* self, PyObject* args);
PyObject* py_path_interp_pose_c(PyObject* self, PyObject* args);
PyObject* py_path_trim_xy_c(PyObject* self, PyObject* args);
PyObject* py_path_trim_up_to_xy_c(PyObject* self, PyObject* args);
PyObject* py_lqr_pinv_cache_create_c(PyObject* self, PyObject* args);
PyObject* py_lqr_pinv_cache_get_c(PyObject* self, PyObject* args);
PyObject* py_lqr_pinv_cache_put_c(PyObject* self, PyObject* args);
PyObject* py_init_fast_ego_trajectory_c(PyObject* self, PyObject* args);
PyObject* py_simple_planner_rollout_c(PyObject* self, PyObject* args);
PyObject* py_idm_planner_rollout_c(PyObject* self, PyObject* args);
PyObject* py_idm_post_step_upsert_c(PyObject* self, PyObject* args);
PyObject* py_create_path_from_se2_c(PyObject* self, PyObject* args);
PyObject* py_calculate_progress_exact_c(PyObject* self, PyObject* args);
PyObject* py_materialize_lazy_rollout_c(PyObject* self, PyObject* args);
PyObject* py_kinematic_bicycle_propagate_algo_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
