// Bundled SQLite 3.55.0 amalgamation C++20 bridge for zero-tuple TrackedObject,
// traffic-light, lidar_pc timeline, and ego-state loading.
#pragma once

#include "common.hpp"

#include <cstdint>
#include <string>

namespace nuplan_fast {

// Returns true (always active via privately bundled SQLite amalgamation).
[[nodiscard]] bool sqlite_bridge_available() noexcept;

// Returns the bundled SQLite library version string (e.g. "3.55.0").
[[nodiscard]] const char* sqlite_bridge_version() noexcept;

// Close and evict all thread-local cached read-only sqlite3* handles and metadata caches.
void clear_sqlite_bridge_cache() noexcept;

// Bulk fetch raw lidar_box rows + embedded frame timestamps & track categories into a
// GIL-safe C++ PyCapsule store (ZERO track_id side effects!).
// Returns PyCapsule or Py_None if query fails.
PyObject* fetch_raw_tracked_objects_store_raw(
    const char* log_file,
    PyObject* tokens_seq);

// Materialize TrackedObjects for a SINGLE frame token from a RawFrameStore PyCapsule in exact
// SQLite row order. Always invokes track_id_fn for every valid row BEFORE allowed_cats filtering
// so global get_unique_incremental_track_id counters remain 100% bit-exact with upstream.
// track_to_cat and lp_to_ts may be None to use the store's embedded C++ metadata directly.
// Returns tuple/list of TrackedObject, or Py_None if an unknown category is encountered.
PyObject* materialize_tracked_objects_from_store_raw(
    PyObject* store_cap,
    PyObject* tok_hex_obj,
    PyObject* track_to_cat,
    PyObject* lp_to_ts,
    PyObject* cat_map,
    PyObject* allowed_cats,
    PyObject* hex_cache,
    PyObject* track_id_fn,
    PyObject* cls_agent,
    PyObject* cls_static,
    PyObject* cls_box,
    PyObject* cls_meta,
    PyObject* cls_se2,
    PyObject* cls_vec2,
    PyObject* cls_tp,
    int return_tuple);

// Direct C++20 libsqlite3 bulk fetch + Agent/StaticObject construction (in exact tokens_seq order).
// Returns dict[str, tuple[TrackedObject, ...]] or Py_None if bridge unavailable or unknown category.
PyObject* fetch_parsed_tracked_objects_direct_raw(
    const char* log_file,
    PyObject* tokens_seq,
    PyObject* track_to_cat,
    PyObject* lp_to_ts,
    PyObject* filter_cat_toks,
    PyObject* cat_map,
    PyObject* allowed_cats,
    PyObject* hex_cache,
    PyObject* track_id_fn,
    PyObject* cls_agent,
    PyObject* cls_static,
    PyObject* cls_box,
    PyObject* cls_meta,
    PyObject* cls_se2,
    PyObject* cls_vec2,
    PyObject* cls_tp);

// Cached C++20 bulk traffic light status fetch (single scan per DB, O(1) per subsequent scenario).
// Returns dict[str, tuple[TrafficLightStatusData, ...]] or Py_None to fall back to Python.
PyObject* fetch_traffic_light_status_raw(
    const char* log_file,
    PyObject* tokens_seq,
    PyObject* cls_tl,
    PyObject* status_tuple);

// Cached C++20 bulk lidar_pc timestamp lookup.
// Returns dict[str, int] or Py_None to fall back to Python.
PyObject* fetch_timestamps_raw(
    const char* log_file,
    PyObject* tokens_seq);

// Cached C++20 bulk ego_pose fetch for lidar_pc tokens (PK lookup via cached lidar_pc timeline).
// Returns list of (tok_hex, x, y, qw, qx, qy, qz, ts, vx, vy, ax, ay) or Py_None to fall back.
PyObject* fetch_ego_states_rows_raw(
    const char* log_file,
    PyObject* tokens_seq);

// Cached C++20 time-window lidar_pc token sampling (replaces ROW_NUMBER() OVER full sort).
// Returns list[str] of hex tokens or Py_None to fall back.
PyObject* sample_lidarpc_tokens_in_window_raw(
    const char* log_file,
    const char* channel,
    int64_t start_ts,
    int64_t end_ts,
    int64_t subsample_interval);

// Cached C++20 index-sampled lidar_pc rows (replaces ROW_NUMBER() OVER full sort).
// Returns list of 8-tuples (tok, next, prev, ego_pose, lidar, scene, filename, ts) or Py_None.
PyObject* sample_lidarpcs_rows_raw(
    const char* log_file,
    const char* initial_token_hex,
    const char* channel,
    PyObject* sample_indexes_seq,
    int future);

// Cached C++20 index-sampled ego_pose rows (replaces ROW_NUMBER() OVER full sort).
// Returns list of 11-tuples (x, y, qw, qx, qy, qz, ts, vx, vy, ax, ay) or Py_None.
PyObject* sample_ego_states_rows_raw(
    const char* log_file,
    const char* initial_token_hex,
    const char* channel,
    PyObject* sample_indexes_seq,
    int future);

// Fast C++20 single-DB scenario discovery matching get_scenarios_from_db SQL semantics exactly.
// Returns list of (token_bytes, timestamp_or_None, map_name_or_None, scenario_type_or_None),
// or Py_None to fall back to Python SQL.
PyObject* discover_scenarios_from_db_raw(
    const char* log_file,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras);

// GIL-free multi-threaded C++20 batch scenario discovery across local DB files.
// Returns list of per-DB results in exact input order; each element is either
// list[(token_hex_str, timestamp_or_None, map_name_or_None, scenario_type_or_None)]
// or None if that DB failed and should fall back to Python.
PyObject* discover_scenarios_batch_raw(
    PyObject* db_paths_seq,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras,
    int num_threads);

// GIL-free multi-threaded C++20 batch scenario discovery returning a dict grouped by scenario_type
// (replacing NULL with default_scenario_name) in exact DB & within-DB order:
//   dict[scenario_type, list[(db_idx, token_hex_str, timestamp_or_None, map_name_or_None)]]
// When equisample_per_type > 0, applies exact deterministic equisampling (lst[::max(n//k,1)][:k])
// in C++ before allocating Python tuples. Returns Py_None if any DB failed.
PyObject* discover_scenarios_grouped_raw(
    PyObject* db_paths_seq,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras,
    int num_threads,
    const char* default_scenario_name,
    Py_ssize_t equisample_per_type);

// GIL-free multi-threaded C++20 bulk mission-goal prefetch across local DBs.
// Input db_groups_seq: sequence of (abs_db_path: str, token_bytes_seq: sequence[bytes]).
// Returns list aligned 1:1 with db_groups_seq; each element is either None (DB error) or
// list aligned 1:1 with token_bytes_seq of either (x, y, qw, qx, qy, qz) or None.
PyObject* fetch_mission_goals_batch_raw(
    PyObject* db_groups_seq,
    int num_threads);

}  // namespace nuplan_fast
