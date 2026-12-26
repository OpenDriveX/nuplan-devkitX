// C++20 nanobind module entrypoint for nuplan._fast._fast_sim_cpp.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <memory>

#include "algo_exact_corridor.hpp"
#include "algo_exact_sim.hpp"
#include "exact_geom.hpp"
#include "exact_lqr.hpp"
#include "exact_ode.hpp"
#include "geos_bridge.hpp"
#include "native_eval.hpp"
#include "native_features.hpp"
#include "native_map.hpp"
#include "sqlite_bridge.hpp"

namespace nb = nanobind;

namespace {

using namespace nuplan_fast;
using ConstF64_1D = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstF64_2D = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using MutF64_2D = nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

using LegacyPyCFunc = PyObject* (*)(PyObject*, PyObject*);

// Thin zero-copy adapter for legacy CPython multi-container entrypoints with full Python error propagation.
template <LegacyPyCFunc Fn>
nb::object call_legacy(const nb::args& args) {
    PyObject* res = Fn(nullptr, args.ptr());
    if (!res) [[unlikely]] {
        throw nb::python_error();
    }
    return nb::steal<nb::object>(res);
}

}  // namespace

namespace nuplan_fast {
nb::dict run_native_eval_batch_py(
    nb::list specs_list, nb::dict mcfg_dict, bool math_exact, int num_threads);
void register_native_external_eval(nb::module_& m);
void register_omegaconf_fast_c(nb::module_& m);
}  // namespace nuplan_fast

NB_MODULE(_fast_sim_cpp, m) {
    m.doc() = "C++20 nanobind dual-mode (algo_exact & math_exact) accelerators for nuplan-devkitX.";
    m.attr("__cpp_standard__") = 202002L;

    // -----------------------------------------------------------------------
    // Runtime C-API bridge status & direct zero-tuple libsqlite3 reader
    // -----------------------------------------------------------------------
    m.def(
        "geos_bridge_available",
        []() { return ensure_geos_bridge(); },
        "Return True if runtime Shapely PyCapsule + libgeos_c bridge is active.");
    m.def(
        "sqlite_bridge_available",
        &sqlite_bridge_available,
        "Return True when the privately bundled SQLite amalgamation C-API bridge is active.");
    m.def(
        "sqlite_bridge_version",
        []() { return std::string(sqlite_bridge_version()); },
        "Return the version string of the privately bundled SQLite amalgamation.");
    m.def(
        "set_scipy_linear_slope_mode",
        [](bool enabled) { g_scipy_linear_slope = enabled; },
        nb::arg("enabled"),
        "Select SciPy <= 1.15 linear slope formula (true) vs SciPy >= 1.16 de Boor formula (false) for bit-exact mode.");

    m.def(
        "clear_sqlite_bridge_cache",
        &clear_sqlite_bridge_cache,
        "Close and clear all thread-local cached read-only libsqlite3 connections.");
    m.def(
        "fetch_raw_tracked_objects_store_c",
        [](const std::string& log_file, nb::handle tokens_seq) -> nb::object {
            PyObject* res = fetch_raw_tracked_objects_store_raw(log_file.c_str(), tokens_seq.ptr());
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("tokens_seq"),
        "Bulk C++20 libsqlite3 fetch of raw lidar_box rows into a zero-side-effect PyCapsule frame store.");
    m.def(
        "materialize_tracked_objects_from_store_c",
        [](nb::handle store_cap,
           nb::handle tok_hex,
           nb::handle track_to_cat,
           nb::handle lp_to_ts,
           nb::handle cat_map,
           nb::handle allowed_cats,
           nb::handle hex_cache,
           nb::handle track_id_fn,
           nb::handle cls_agent,
           nb::handle cls_static,
           nb::handle cls_box,
           nb::handle cls_meta,
           nb::handle cls_se2,
           nb::handle cls_vec2,
           nb::handle cls_tp,
           bool return_tuple) -> nb::object {
            PyObject* res = materialize_tracked_objects_from_store_raw(
                store_cap.ptr(),
                tok_hex.ptr(),
                track_to_cat.ptr(),
                lp_to_ts.ptr(),
                cat_map.ptr(),
                allowed_cats.ptr(),
                hex_cache.ptr(),
                track_id_fn.ptr(),
                cls_agent.ptr(),
                cls_static.ptr(),
                cls_box.ptr(),
                cls_meta.ptr(),
                cls_se2.ptr(),
                cls_vec2.ptr(),
                cls_tp.ptr(),
                return_tuple ? 1 : 0);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("store_cap"),
        nb::arg("tok_hex"),
        nb::arg("track_to_cat").none(),
        nb::arg("lp_to_ts").none(),
        nb::arg("cat_map"),
        nb::arg("allowed_cats").none(),
        nb::arg("hex_cache"),
        nb::arg("track_id_fn"),
        nb::arg("cls_agent"),
        nb::arg("cls_static"),
        nb::arg("cls_box"),
        nb::arg("cls_meta"),
        nb::arg("cls_se2"),
        nb::arg("cls_vec2"),
        nb::arg("cls_tp"),
        nb::arg("return_tuple") = true,
        "On-demand single-frame TrackedObject materialization from RawFrameStore preserving exact track_id order.");
    m.def(
        "fetch_parsed_tracked_objects_direct_c",
        [](const std::string& log_file,
           nb::handle tokens_seq,
           nb::handle track_to_cat,
           nb::handle lp_to_ts,
           nb::handle filter_cat_toks,
           nb::handle cat_map,
           nb::handle allowed_cats,
           nb::handle hex_cache,
           nb::handle track_id_fn,
           nb::handle cls_agent,
           nb::handle cls_static,
           nb::handle cls_box,
           nb::handle cls_meta,
           nb::handle cls_se2,
           nb::handle cls_vec2,
           nb::handle cls_tp) -> nb::object {
            PyObject* res = fetch_parsed_tracked_objects_direct_raw(
                log_file.c_str(),
                tokens_seq.ptr(),
                track_to_cat.ptr(),
                lp_to_ts.ptr(),
                filter_cat_toks.ptr(),
                cat_map.ptr(),
                allowed_cats.ptr(),
                hex_cache.ptr(),
                track_id_fn.ptr(),
                cls_agent.ptr(),
                cls_static.ptr(),
                cls_box.ptr(),
                cls_meta.ptr(),
                cls_se2.ptr(),
                cls_vec2.ptr(),
                cls_tp.ptr());
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("tokens_seq"),
        nb::arg("track_to_cat").none(),
        nb::arg("lp_to_ts").none(),
        nb::arg("filter_cat_toks").none(),
        nb::arg("cat_map"),
        nb::arg("allowed_cats").none(),
        nb::arg("hex_cache"),
        nb::arg("track_id_fn"),
        nb::arg("cls_agent"),
        nb::arg("cls_static"),
        nb::arg("cls_box"),
        nb::arg("cls_meta"),
        nb::arg("cls_se2"),
        nb::arg("cls_vec2"),
        nb::arg("cls_tp"),
        "Direct zero-tuple C++20 libsqlite3 bulk fetch and TrackedObject batch construction.");
    m.def(
        "fetch_traffic_light_status_c",
        [](const std::string& log_file, nb::handle tokens_seq, nb::handle cls_tl, nb::handle status_tuple) -> nb::object {
            PyObject* res = fetch_traffic_light_status_raw(
                log_file.c_str(), tokens_seq.ptr(), cls_tl.ptr(), status_tuple.ptr());
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("tokens_seq"),
        nb::arg("cls_tl"),
        nb::arg("status_tuple"),
        "Cached per-DB C++20 libsqlite3 traffic_light_status bulk fetch.");
    m.def(
        "fetch_timestamps_c",
        [](const std::string& log_file, nb::handle tokens_seq) -> nb::object {
            PyObject* res = fetch_timestamps_raw(log_file.c_str(), tokens_seq.ptr());
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("tokens_seq"),
        "Cached per-DB C++20 libsqlite3 lidar_pc timestamp bulk lookup.");
    m.def(
        "fetch_ego_states_rows_c",
        [](const std::string& log_file, nb::handle tokens_seq) -> nb::object {
            PyObject* res = fetch_ego_states_rows_raw(log_file.c_str(), tokens_seq.ptr());
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("tokens_seq"),
        "Cached per-DB C++20 libsqlite3 PK-indexed ego_pose bulk fetch for lidar_pc tokens.");
    m.def(
        "sample_lidarpc_tokens_in_window_c",
        [](const std::string& log_file, const std::string& channel, int64_t start_ts, int64_t end_ts, int64_t subsample_interval) -> nb::object {
            PyObject* res = sample_lidarpc_tokens_in_window_raw(
                log_file.c_str(), channel.c_str(), start_ts, end_ts, subsample_interval);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("channel"),
        nb::arg("start_ts"),
        nb::arg("end_ts"),
        nb::arg("subsample_interval"),
        "Cached per-DB C++20 binary-search time-window lidar_pc token sampling.");
    m.def(
        "sample_lidarpcs_rows_c",
        [](const std::string& log_file, const std::string& initial_token, const std::string& channel, nb::handle sample_indexes, bool future) -> nb::object {
            PyObject* res = sample_lidarpcs_rows_raw(
                log_file.c_str(), initial_token.c_str(), channel.c_str(), sample_indexes.ptr(), future ? 1 : 0);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("initial_token"),
        nb::arg("channel"),
        nb::arg("sample_indexes"),
        nb::arg("future"),
        "Cached per-DB C++20 binary-search lidar_pc index sampling.");
    m.def(
        "sample_ego_states_rows_c",
        [](const std::string& log_file, const std::string& initial_token, const std::string& channel, nb::handle sample_indexes, bool future) -> nb::object {
            PyObject* res = sample_ego_states_rows_raw(
                log_file.c_str(), initial_token.c_str(), channel.c_str(), sample_indexes.ptr(), future ? 1 : 0);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("initial_token"),
        nb::arg("channel"),
        nb::arg("sample_indexes"),
        nb::arg("future"),
        "Cached per-DB C++20 binary-search ego_pose index sampling.");
    m.def(
        "discover_scenarios_from_db_c",
        [](const std::string& log_file,
           nb::handle filter_tokens_bytes,
           nb::handle filter_types,
           nb::handle filter_map_names,
           bool include_invalid_mission_goals,
           bool include_cameras) -> nb::object {
            PyObject* res = discover_scenarios_from_db_raw(
                log_file.c_str(),
                filter_tokens_bytes.ptr(),
                filter_types.ptr(),
                filter_map_names.ptr(),
                include_invalid_mission_goals ? 1 : 0,
                include_cameras ? 1 : 0);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("log_file"),
        nb::arg("filter_tokens_bytes").none(),
        nb::arg("filter_types").none(),
        nb::arg("filter_map_names").none(),
        nb::arg("include_invalid_mission_goals"),
        nb::arg("include_cameras"),
        "Fast single-DB C++20 SQLite scenario discovery with exact SQLite semantics.");
    m.def(
        "discover_scenarios_batch_c",
        [](nb::handle db_paths,
           nb::handle filter_tokens_bytes,
           nb::handle filter_types,
           nb::handle filter_map_names,
           bool include_invalid_mission_goals,
           bool include_cameras,
           int num_threads) -> nb::object {
            PyObject* res = discover_scenarios_batch_raw(
                db_paths.ptr(),
                filter_tokens_bytes.ptr(),
                filter_types.ptr(),
                filter_map_names.ptr(),
                include_invalid_mission_goals ? 1 : 0,
                include_cameras ? 1 : 0,
                num_threads);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("db_paths"),
        nb::arg("filter_tokens_bytes").none(),
        nb::arg("filter_types").none(),
        nb::arg("filter_map_names").none(),
        nb::arg("include_invalid_mission_goals"),
        nb::arg("include_cameras"),
        nb::arg("num_threads"),
        "GIL-free multi-threaded C++20 batch scenario discovery across local SQLite DB files.");
    m.def(
        "discover_scenarios_grouped_c",
        [](nb::handle db_paths,
           nb::handle filter_tokens_bytes,
           nb::handle filter_types,
           nb::handle filter_map_names,
           bool include_invalid_mission_goals,
           bool include_cameras,
           int num_threads,
           const std::string& default_scenario_name,
           Py_ssize_t equisample_per_type) -> nb::object {
            PyObject* res = discover_scenarios_grouped_raw(
                db_paths.ptr(),
                filter_tokens_bytes.ptr(),
                filter_types.ptr(),
                filter_map_names.ptr(),
                include_invalid_mission_goals ? 1 : 0,
                include_cameras ? 1 : 0,
                num_threads,
                default_scenario_name.c_str(),
                equisample_per_type);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("db_paths"),
        nb::arg("filter_tokens_bytes").none(),
        nb::arg("filter_types").none(),
        nb::arg("filter_map_names").none(),
        nb::arg("include_invalid_mission_goals"),
        nb::arg("include_cameras"),
        nb::arg("num_threads"),
        nb::arg("default_scenario_name"),
        nb::arg("equisample_per_type") = 0,
        "GIL-free multi-threaded C++20 grouped scenario discovery with optional C++-side equisampling.");
    m.def(
        "fetch_mission_goals_batch_c",
        [](nb::handle db_groups, int num_threads) -> nb::object {
            PyObject* res = fetch_mission_goals_batch_raw(db_groups.ptr(), num_threads);
            if (!res) [[unlikely]] {
                throw nb::python_error();
            }
            return nb::steal<nb::object>(res);
        },
        nb::arg("db_groups"),
        nb::arg("num_threads") = 1,
        "GIL-free multi-threaded C++20 bulk mission-goal prefetch across local SQLite DB files.");
    m.def(
        "pack_numeric_list_col_c",
        [](nb::handle col_obj) -> nb::object {
            PyObject* col = col_obj.ptr();
            if (!PyList_CheckExact(col)) {
                return nb::none();
            }
            const Py_ssize_t n = PyList_GET_SIZE(col);
            if (n <= 0) {
                return nb::none();
            }

            auto offsets = std::make_unique<int32_t[]>(static_cast<size_t>(n) + 1);
            offsets[0] = 0;
            bool has_null = false;
            std::unique_ptr<bool[]> null_mask;
            int64_t total = 0;
            int mode = 0;  // 0=unknown, 1=int64, 2=float64

            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* elem = PyList_GET_ITEM(col, i);
                if (elem == Py_None) {
                    if (!has_null) {
                        has_null = true;
                        null_mask = std::make_unique<bool[]>(static_cast<size_t>(n));
                        std::fill_n(null_mask.get(), static_cast<size_t>(n), false);
                    }
                    null_mask[static_cast<size_t>(i)] = true;
                    offsets[static_cast<size_t>(i) + 1] = static_cast<int32_t>(total);
                    continue;
                }
                if (!PyList_CheckExact(elem)) {
                    return nb::none();
                }
                const Py_ssize_t m = PyList_GET_SIZE(elem);
                total += m;
                if (total > INT32_MAX) {
                    return nb::none();
                }
                offsets[static_cast<size_t>(i) + 1] = static_cast<int32_t>(total);
                if (mode == 0 && m > 0) {
                    PyObject* first = PyList_GET_ITEM(elem, 0);
                    if (PyLong_CheckExact(first)) {
                        mode = 1;
                    } else if (PyFloat_CheckExact(first)) {
                        mode = 2;
                    } else {
                        return nb::none();
                    }
                }
            }
            if (mode == 0) {
                return nb::none();
            }

            const size_t tot_sz = static_cast<size_t>(total);
            std::unique_ptr<int64_t[]> i64_vals;
            std::unique_ptr<double[]> f64_vals;
            if (mode == 1) {
                i64_vals = std::make_unique<int64_t[]>(tot_sz);
            } else {
                f64_vals = std::make_unique<double[]>(tot_sz);
            }

            size_t pos = 0;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* elem = PyList_GET_ITEM(col, i);
                if (elem == Py_None) continue;
                const Py_ssize_t m = PyList_GET_SIZE(elem);
                for (Py_ssize_t j = 0; j < m; ++j) {
                    PyObject* item = PyList_GET_ITEM(elem, j);
                    if (mode == 1) {
                        if (PyLong_CheckExact(item)) [[likely]] {
                            int overflow = 0;
                            const long long v = PyLong_AsLongLongAndOverflow(item, &overflow);
                            if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
                                PyErr_Clear();
                                return nb::none();
                            }
                            i64_vals[pos++] = static_cast<int64_t>(v);
                        } else if (PyFloat_CheckExact(item)) {
                            const double dv = PyFloat_AS_DOUBLE(item);
                            if (std::isnan(dv)) [[unlikely]] {
                                return nb::none();
                            }
                            // Promote cleanly from int64 to float64 when mixed int+float occur
                            f64_vals = std::make_unique<double[]>(tot_sz);
                            for (size_t k = 0; k < pos; ++k) {
                                const int64_t iv = i64_vals[k];
                                if (iv > (1LL << 53) || iv < -(1LL << 53)) {
                                    return nb::none();
                                }
                                f64_vals[k] = static_cast<double>(iv);
                            }
                            i64_vals.reset();
                            mode = 2;
                            f64_vals[pos++] = dv;
                        } else {
                            return nb::none();
                        }
                    } else {
                        if (PyFloat_CheckExact(item)) [[likely]] {
                            const double dv = PyFloat_AS_DOUBLE(item);
                            if (std::isnan(dv)) [[unlikely]] {
                                return nb::none();
                            }
                            f64_vals[pos++] = dv;
                        } else if (PyLong_CheckExact(item)) {
                            int overflow = 0;
                            const long long iv = PyLong_AsLongLongAndOverflow(item, &overflow);
                            if (overflow != 0 || (iv == -1 && PyErr_Occurred())) {
                                PyErr_Clear();
                                return nb::none();
                            }
                            if (iv > (1LL << 53) || iv < -(1LL << 53)) {
                                return nb::none();
                            }
                            f64_vals[pos++] = static_cast<double>(iv);
                        } else {
                            return nb::none();
                        }
                    }
                }
            }

            int32_t* off_raw = offsets.release();
            nb::capsule off_owner(off_raw, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
            size_t off_shape[1] = {static_cast<size_t>(n) + 1};
            nb::object off_arr = nb::cast(
                nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>(off_raw, 1, off_shape, off_owner));

            size_t val_shape[1] = {tot_sz};
            nb::object val_arr;
            if (mode == 1) {
                int64_t* v_raw = i64_vals.release();
                nb::capsule v_owner(v_raw, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
                val_arr = nb::cast(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(v_raw, 1, val_shape, v_owner));
            } else {
                double* v_raw = f64_vals.release();
                nb::capsule v_owner(v_raw, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                val_arr = nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(v_raw, 1, val_shape, v_owner));
            }

            nb::object mask_obj = nb::none();
            if (has_null) {
                bool* m_raw = null_mask.release();
                nb::capsule m_owner(m_raw, [](void* p) noexcept { delete[] static_cast<bool*>(p); });
                size_t m_shape[1] = {static_cast<size_t>(n)};
                mask_obj = nb::cast(nb::ndarray<nb::numpy, bool, nb::ndim<1>>(m_raw, 1, m_shape, m_owner));
            }
            return nb::make_tuple(off_arr, val_arr, mask_obj);
        },
        nb::arg("col_list").none(),
        "Pack a Python list[list[int|float]|None] into contiguous Arrow-ready (offsets, values, null_mask) arrays.");

    // -----------------------------------------------------------------------
    // Native typed nanobind + GIL-released pure C++20 compute kernels
    // -----------------------------------------------------------------------
    m.def(
        "polyline_aabb",
        [](ConstF64_2D pts, double pad) -> std::tuple<double, double, double, double> {
            const size_t k = pts.shape(0);
            const size_t stride = pts.shape(1);
            if (stride < 2) [[unlikely]] {
                throw nb::value_error("pts must have at least 2 columns");
            }
            if (k == 0) [[unlikely]] {
                constexpr double inf = std::numeric_limits<double>::infinity();
                return {inf, inf, -inf, -inf};
            }
            const double* p = pts.data();
            double minx = p[0], maxx = p[0], miny = p[1], maxy = p[1];
            for (size_t i = 1; i < k; ++i) {
                const double x = p[stride * i];
                const double y = p[stride * i + 1];
                if (x < minx) minx = x;
                if (x > maxx) maxx = x;
                if (y < miny) miny = y;
                if (y > maxy) maxy = y;
            }
            return {minx - pad, miny - pad, maxx + pad, maxy + pad};
        },
        nb::arg("pts"),
        nb::arg("pad"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Compute padded (minx, miny, maxx, maxy) AABB of a float64[K, >=2] polyline.");

    m.def(
        "fill_lqr_vel_a_c",
        [](ConstF64_1D ch, ConstF64_1D sh, double dt, double dt2, MutF64_2D a_mat) {
            const size_t n = ch.shape(0);
            if (sh.shape(0) != n || a_mat.shape(0) != 2 * n || a_mat.shape(1) != n) {
                throw nb::value_error("Invalid matrix shape for fill_lqr_vel_a_c");
            }
            const double* c = ch.data();
            const double* s = sh.data();
            double* a = a_mat.data();
            for (size_t i = 0; i < n; ++i) {
                const double ci = c[i];
                const double si = s[i];
                double* row0 = a + (2 * i) * n;
                double* row1 = a + (2 * i + 1) * n;
                row0[0] = ci * dt;
                row1[0] = si * dt;
                const double c_dt2 = ci * dt2;
                const double s_dt2 = si * dt2;
                for (size_t j = 1; j <= i; ++j) {
                    row0[j] = c_dt2;
                    row1[j] = s_dt2;
                }
                for (size_t j = i + 1; j < n; ++j) {
                    row0[j] = 0.0;
                    row1[j] = 0.0;
                }
            }
        },
        nb::arg("ch"),
        nb::arg("sh"),
        nb::arg("dt"),
        nb::arg("dt2"),
        nb::arg("a_mat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Bit-exact C++20 fill for LQR velocity least-squares A matrix.");

    m.def(
        "fill_lqr_curv_a_c",
        [](ConstF64_1D vel, double dt, double dt2, MutF64_2D a_mat) {
            const size_t n = vel.shape(0);
            if (a_mat.shape(0) != n || a_mat.shape(1) != n) {
                throw nb::value_error("Invalid matrix shape for fill_lqr_curv_a_c");
            }
            const double* v = vel.data();
            double* a = a_mat.data();
            for (size_t i = 0; i < n; ++i) {
                const double vi = v[i];
                double* row = a + i * n;
                row[0] = vi * dt;
                const double v_dt2 = vi * dt2;
                for (size_t j = 1; j <= i; ++j) {
                    row[j] = v_dt2;
                }
                const double upper_val = (i == 0)
                    ? 0.0
                    : (std::isfinite(v_dt2) ? std::copysign(0.0, v_dt2) : std::numeric_limits<double>::quiet_NaN());
                for (size_t j = i + 1; j < n; ++j) {
                    row[j] = upper_val;
                }
            }
        },
        nb::arg("vel"),
        nb::arg("dt"),
        nb::arg("dt2"),
        nb::arg("a_mat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Bit-exact C++20 fill for LQR curvature least-squares A matrix.");

    m.def(
        "lqr_lateral_exact_c",
        [](double lat_err, double hdg_err, double steer_angle,
           ConstF64_1D vel, ConstF64_1D curv,
           double dt, double wheel_base, double q0, double q1, double q2, double r_lat) -> double {
            const Py_ssize_t h = static_cast<Py_ssize_t>(vel.shape(0));
            if (static_cast<Py_ssize_t>(curv.shape(0)) != h) {
                throw nb::value_error("velocity_profile and curvature_profile length mismatch");
            }
            bool zero_denom = false;
            const double res = solve_lateral_lqr_exact_raw(
                lat_err, hdg_err, steer_angle, vel.data(), curv.data(),
                h, dt, wheel_base, q0, q1, q2, r_lat, &zero_denom);
            if (zero_denom) {
                nb::gil_scoped_acquire gil;
                PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
                throw nb::python_error();
            }
            return res;
        },
        nb::arg("lat_err"),
        nb::arg("hdg_err"),
        nb::arg("steer_angle"),
        nb::arg("vel_profile"),
        nb::arg("curv_profile"),
        nb::arg("dt"),
        nb::arg("wheel_base"),
        nb::arg("q0"),
        nb::arg("q1"),
        nb::arg("q2"),
        nb::arg("r_lat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact continuous-time ZOH LTV lateral LQR solver (diagonal Q).");

    m.def(
        "lqr_lateral_exact_c",
        [](double lat_err, double hdg_err, double steer_angle,
           ConstF64_1D vel, ConstF64_1D curv,
           double dt, double wheel_base, ConstF64_2D q_lat, double r_lat) -> double {
            const Py_ssize_t h = static_cast<Py_ssize_t>(vel.shape(0));
            if (static_cast<Py_ssize_t>(curv.shape(0)) != h) {
                throw nb::value_error("velocity_profile and curvature_profile length mismatch");
            }
            if (q_lat.shape(0) != 3 || q_lat.shape(1) != 3) {
                throw nb::value_error("q_lat must have shape (3, 3)");
            }
            bool zero_denom = false;
            const double res = solve_lateral_lqr_exact_mat_raw(
                lat_err, hdg_err, steer_angle, vel.data(), curv.data(),
                h, dt, wheel_base, q_lat.data(), r_lat, &zero_denom);
            if (zero_denom) {
                nb::gil_scoped_acquire gil;
                PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
                throw nb::python_error();
            }
            return res;
        },
        nb::arg("lat_err"),
        nb::arg("hdg_err"),
        nb::arg("steer_angle"),
        nb::arg("vel_profile"),
        nb::arg("curv_profile"),
        nb::arg("dt"),
        nb::arg("wheel_base"),
        nb::arg("q_lat"),
        nb::arg("r_lat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact continuous-time ZOH LTV lateral LQR solver (general 3x3 Q).");

    m.def(
        "lqr_lateral_algo_c",
        [](double lat_err, double hdg_err, double steer_angle,
           ConstF64_1D vel, ConstF64_1D curv,
           double dt, double wheel_base, double q0, double q1, double q2, double r_lat) -> double {
            const Py_ssize_t h = static_cast<Py_ssize_t>(vel.shape(0));
            if (static_cast<Py_ssize_t>(curv.shape(0)) != h) {
                throw nb::value_error("velocity_profile and curvature_profile length mismatch");
            }
            bool zero_denom = false;
            const double res = solve_lateral_lqr_algo_raw(
                lat_err, hdg_err, steer_angle, vel.data(), curv.data(),
                h, dt, wheel_base, q0, q1, q2, r_lat, &zero_denom);
            if (zero_denom) {
                nb::gil_scoped_acquire gil;
                PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
                throw nb::python_error();
            }
            return res;
        },
        nb::arg("lat_err"),
        nb::arg("hdg_err"),
        nb::arg("steer_angle"),
        nb::arg("vel_profile"),
        nb::arg("curv_profile"),
        nb::arg("dt"),
        nb::arg("wheel_base"),
        nb::arg("q0"),
        nb::arg("q1"),
        nb::arg("q2"),
        nb::arg("r_lat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Upstream discrete-time LTV lateral LQR solver (diagonal Q, algo_exact).");

    m.def(
        "lqr_lateral_algo_c",
        [](double lat_err, double hdg_err, double steer_angle,
           ConstF64_1D vel, ConstF64_1D curv,
           double dt, double wheel_base, ConstF64_2D q_lat, double r_lat) -> double {
            const Py_ssize_t h = static_cast<Py_ssize_t>(vel.shape(0));
            if (static_cast<Py_ssize_t>(curv.shape(0)) != h) {
                throw nb::value_error("velocity_profile and curvature_profile length mismatch");
            }
            if (q_lat.shape(0) != 3 || q_lat.shape(1) != 3) {
                throw nb::value_error("q_lat must have shape (3, 3)");
            }
            bool zero_denom = false;
            const double res = solve_lateral_lqr_algo_mat_raw(
                lat_err, hdg_err, steer_angle, vel.data(), curv.data(),
                h, dt, wheel_base, q_lat.data(), r_lat, &zero_denom);
            if (zero_denom) {
                nb::gil_scoped_acquire gil;
                PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
                throw nb::python_error();
            }
            return res;
        },
        nb::arg("lat_err"),
        nb::arg("hdg_err"),
        nb::arg("steer_angle"),
        nb::arg("vel_profile"),
        nb::arg("curv_profile"),
        nb::arg("dt"),
        nb::arg("wheel_base"),
        nb::arg("q_lat"),
        nb::arg("r_lat"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Upstream discrete-time LTV lateral LQR solver (general 3x3 Q, algo_exact).");

    m.def(
        "kinematic_bicycle_step_exact_c",
        [](double h0, double v0, double a0, double sa0,
           double ideal_ax, double ideal_sr, double dt,
           double wheel_base, double max_sa, double tau_a, double tau_s)
            -> std::tuple<double, double, double, double, double, double, double, double, double> {
            const BicycleExactResult r = kinematic_bicycle_step_exact_raw(
                h0, v0, a0, sa0, ideal_ax, ideal_sr, dt, wheel_base, max_sa, tau_a, tau_s);
            return {r.dx, r.dy, r.next_h, r.next_v, r.next_a, r.next_sa, r.next_sr, r.next_ang_v, r.next_ang_a};
        },
        nb::arg("h0"),
        nb::arg("v0"),
        nb::arg("a0"),
        nb::arg("sa0"),
        nb::arg("ideal_ax"),
        nb::arg("ideal_sr"),
        nb::arg("dt"),
        nb::arg("wheel_base"),
        nb::arg("max_sa"),
        nb::arg("tau_a"),
        nb::arg("tau_s"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact analytical + GL8 spectral KinematicBicycleModel propagation step (<= 1e-13).");

    m.def(
        "idm_solve_exact_c",
        [](double x0, double v0, double x_lead, double v_lead, double l_r_lead,
           double tv, double s0, double ht, double amax, double dmax, double dt) -> std::pair<double, double> {
            if (dt > 0.0) {
                const double ad = amax * dmax;
                if (ad < 0.0) {
                    nb::gil_scoped_acquire gil;
                    PyErr_SetString(PyExc_ValueError, "math domain error");
                    throw nb::python_error();
                }
                if (tv == 0.0 || ad == 0.0) {
                    nb::gil_scoped_acquire gil;
                    PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
                    throw nb::python_error();
                }
            }
            double out_x = 0.0, out_v = 0.0;
            idm_solve_exact_raw(x0, v0, x_lead, v_lead, l_r_lead, tv, s0, ht, amax, dmax, dt, out_x, out_v);
            return {out_x, out_v};
        },
        nb::arg("x0"),
        nb::arg("v0"),
        nb::arg("x_lead"),
        nb::arg("v_lead"),
        nb::arg("l_r_lead"),
        nb::arg("tv"),
        nb::arg("s0"),
        nb::arg("ht"),
        nb::arg("amax"),
        nb::arg("dmax"),
        nb::arg("dt"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact piecewise-smooth DOPRI5 + event-localized IDM ODE solver (<= 1e-13).");

    m.def(
        "obb_exact_intersects_c",
        [](double x1, double y1, double h1, double w1, double l1,
           double x2, double y2, double h2, double w2, double l2) -> bool {
            return obb_exact_intersects_dd(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2);
        },
        nb::arg("x1"), nb::arg("y1"), nb::arg("h1"), nb::arg("w1"), nb::arg("l1"),
        nb::arg("x2"), nb::arg("y2"), nb::arg("h2"), nb::arg("w2"), nb::arg("l2"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact 106-bit DoubleDouble local-origin 4-axis SAT OBB intersection test.");

    m.def(
        "obb_exact_distance_c",
        [](double x1, double y1, double h1, double w1, double l1,
           double x2, double y2, double h2, double w2, double l2) -> double {
            return obb_exact_dist_dd(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2);
        },
        nb::arg("x1"), nb::arg("y1"), nb::arg("h1"), nb::arg("w1"), nb::arg("l1"),
        nb::arg("x2"), nb::arg("y2"), nb::arg("h2"), nb::arg("w2"), nb::arg("l2"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact 106-bit DoubleDouble local-origin Euclidean OBB-to-OBB distance.");

    m.def(
        "swept_obb_ttc_exact_c",
        [](double ax, double ay, double ah, double al, double aw, double avx, double avy,
           double bx, double by, double bh, double bl, double bw, double bvx, double bvy,
           double time_horizon) -> std::optional<double> {
            const double t = swept_obb_ttc_exact(
                ax, ay, ah, al, aw, avx, avy, bx, by, bh, bl, bw, bvx, bvy, time_horizon);
            if (t < 0.0) {
                return std::nullopt;
            }
            return t;
        },
        nb::arg("ax"), nb::arg("ay"), nb::arg("ah"), nb::arg("al"), nb::arg("aw"), nb::arg("avx"), nb::arg("avy"),
        nb::arg("bx"), nb::arg("by"), nb::arg("bh"), nb::arg("bl"), nb::arg("bw"), nb::arg("bvx"), nb::arg("bvy"),
        nb::arg("time_horizon"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact continuous-time analytical swept-OBB SAT TTC on [0, time_horizon].");

    m.def(
        "polyline_project_point_exact_c",
        [](ConstF64_2D pts, double px, double py) -> double {
            const size_t k = pts.shape(0);
            const size_t stride = pts.shape(1);
            if (stride < 2) [[unlikely]] {
                throw nb::value_error("pts must have at least 2 columns");
            }
            return polyline_project_point_exact_strided_raw(
                pts.data(), static_cast<Py_ssize_t>(k), static_cast<Py_ssize_t>(stride), px, py);
        },
        nb::arg("pts"),
        nb::arg("px"),
        nb::arg("py"),
        nb::call_guard<nb::gil_scoped_release>(),
        "Exact local-origin arc-length projection of point onto float64[K, >=2] polyline.");

    m.def(
        "build_exact_polyline_index_c",
        [](ConstF64_2D pts) -> nb::object {
            const size_t k = pts.shape(0);
            const size_t stride = pts.shape(1);
            if (stride < 2) [[unlikely]] {
                throw nb::value_error("pts must have at least 2 columns");
            }
            ExactPolylineIndex* idx = nullptr;
            {
                nb::gil_scoped_release rel;
                idx = build_exact_polyline_index_raw(
                    pts.data(), static_cast<Py_ssize_t>(k), static_cast<Py_ssize_t>(stride));
            }
            PyObject* cap = PyCapsule_New(
                idx, "nuplan_exact_polyline_index_v1",
                [](PyObject* c) {
                    auto* p = static_cast<ExactPolylineIndex*>(
                        PyCapsule_GetPointer(c, "nuplan_exact_polyline_index_v1"));
                    destroy_exact_polyline_index_raw(p);
                });
            if (!cap) {
                destroy_exact_polyline_index_raw(idx);
                throw nb::python_error();
            }
            return nb::steal(cap);
        },
        nb::arg("pts"),
        "Build a reusable C++20 106-bit DD ExactPolylineIndex PyCapsule.");

    m.def(
        "exact_polyline_index_project_c",
        [](nb::object cap, double px, double py) -> double {
            auto* idx = static_cast<ExactPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_exact_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            nb::gil_scoped_release rel;
            return exact_polyline_index_project_raw(idx, px, py);
        },
        nb::arg("cap"), nb::arg("px"), nb::arg("py"),
        "Project point onto a precomputed ExactPolylineIndex in 106-bit DD.");

    m.def(
        "exact_polyline_index_length_c",
        [](nb::object cap) -> double {
            auto* idx = static_cast<const ExactPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_exact_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            return exact_polyline_index_length_raw(idx);
        },
        nb::arg("cap"),
        "Return exact 106-bit DD total arc length of a precomputed ExactPolylineIndex.");

    m.def(
        "exact_polyline_index_nearest_pose_c",
        [](nb::object cap, double px, double py, double dh) -> nb::tuple {
            auto* idx = static_cast<ExactPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_exact_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            double ox = 0.0, oy = 0.0, oh = 0.0;
            {
                nb::gil_scoped_release rel;
                exact_polyline_index_nearest_pose_raw(idx, px, py, dh, ox, oy, oh);
            }
            return nb::make_tuple(ox, oy, oh);
        },
        nb::arg("cap"), nb::arg("px"), nb::arg("py"), nb::arg("dh"),
        "Return exact 106-bit DD nearest (x, y, heading) pose on a precomputed ExactPolylineIndex.");

    m.def(
        "exact_polyline_index_curvature_c",
        [](nb::object cap, double arc_length, double dist) -> double {
            auto* idx = static_cast<const ExactPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_exact_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            nb::gil_scoped_release rel;
            return exact_polyline_index_curvature_raw(idx, arc_length, dist);
        },
        nb::arg("cap"), nb::arg("arc_length"), nb::arg("dist"),
        "Return exact 106-bit DD Menger curvature at arc_length on a precomputed ExactPolylineIndex.");

    m.def(
        "build_algo_polyline_index_c",
        [](ConstF64_2D pts) -> nb::object {
            const size_t k = pts.shape(0);
            const size_t stride = pts.shape(1);
            if (stride < 2) [[unlikely]] {
                throw nb::value_error("pts must have at least 2 columns");
            }
            AlgoPolylineIndex* idx = nullptr;
            {
                nb::gil_scoped_release rel;
                idx = build_algo_polyline_index_raw(
                    pts.data(), static_cast<Py_ssize_t>(k), static_cast<Py_ssize_t>(stride));
            }
            PyObject* cap = PyCapsule_New(
                idx, "nuplan_algo_polyline_index_v1",
                [](PyObject* c) {
                    auto* p = static_cast<AlgoPolylineIndex*>(
                        PyCapsule_GetPointer(c, "nuplan_algo_polyline_index_v1"));
                    destroy_algo_polyline_index_raw(p);
                });
            if (!cap) {
                destroy_algo_polyline_index_raw(idx);
                throw nb::python_error();
            }
            return nb::steal(cap);
        },
        nb::arg("pts"),
        "Build a reusable C++20 float64 AlgoPolylineIndex PyCapsule.");

    m.def(
        "algo_polyline_index_project_c",
        [](nb::object cap, double px, double py) -> double {
            auto* idx = static_cast<AlgoPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_algo_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            nb::gil_scoped_release rel;
            return algo_polyline_index_project_raw(idx, px, py);
        },
        nb::arg("cap"), nb::arg("px"), nb::arg("py"),
        "Project point onto a precomputed float64 AlgoPolylineIndex.");

    m.def(
        "algo_polyline_index_interpolate_xy_c",
        [](nb::object cap, double arc_length) -> nb::tuple {
            auto* idx = static_cast<AlgoPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_algo_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            double ox = 0.0, oy = 0.0;
            {
                nb::gil_scoped_release rel;
                algo_polyline_index_interpolate_xy_raw(idx, arc_length, ox, oy);
            }
            return nb::make_tuple(ox, oy);
        },
        nb::arg("cap"), nb::arg("arc_length"),
        "Interpolate (x, y) at arc_length on a precomputed float64 AlgoPolylineIndex.");

    m.def(
        "algo_polyline_index_nearest_pose_c",
        [](nb::object cap, double px, double py, double dh) -> nb::tuple {
            auto* idx = static_cast<AlgoPolylineIndex*>(
                PyCapsule_GetPointer(cap.ptr(), "nuplan_algo_polyline_index_v1"));
            if (!idx) {
                throw nb::python_error();
            }
            double ox = 0.0, oy = 0.0, oh = 0.0;
            {
                nb::gil_scoped_release rel;
                algo_polyline_index_nearest_pose_raw(idx, px, py, dh, ox, oy, oh);
            }
            return nb::make_tuple(ox, oy, oh);
        },
        nb::arg("cap"), nb::arg("px"), nb::arg("py"), nb::arg("dh"),
        "Compute nearest (x, y, heading) on a precomputed float64 AlgoPolylineIndex.");

    m.def(
        "savgol_apply_exact_c",
        [](ConstF64_2D x_2d,
           ConstF64_1D c_hi,
           ConstF64_1D c_lo,
           ConstF64_2D el_hi,
           ConstF64_2D el_lo,
           ConstF64_2D er_hi,
           ConstF64_2D er_lo,
           bool is_even_w,
           MutF64_2D out_2d) {
            const Py_ssize_t m = static_cast<Py_ssize_t>(x_2d.shape(0));
            const Py_ssize_t n = static_cast<Py_ssize_t>(x_2d.shape(1));
            const Py_ssize_t w = static_cast<Py_ssize_t>(c_hi.shape(0));
            const Py_ssize_t halflen = static_cast<Py_ssize_t>(el_hi.shape(0));
            if (static_cast<Py_ssize_t>(out_2d.shape(0)) != m ||
                static_cast<Py_ssize_t>(out_2d.shape(1)) != n ||
                static_cast<Py_ssize_t>(c_lo.shape(0)) != w ||
                static_cast<Py_ssize_t>(el_hi.shape(1)) != w ||
                static_cast<Py_ssize_t>(el_lo.shape(0)) != halflen ||
                static_cast<Py_ssize_t>(el_lo.shape(1)) != w ||
                static_cast<Py_ssize_t>(er_hi.shape(0)) != halflen ||
                static_cast<Py_ssize_t>(er_hi.shape(1)) != w ||
                static_cast<Py_ssize_t>(er_lo.shape(0)) != halflen ||
                static_cast<Py_ssize_t>(er_lo.shape(1)) != w ||
                w < 2 || n < w || halflen != w / 2) {
                throw nb::value_error("Invalid array dimensions for savgol_apply_exact_c");
            }
            savgol_apply_exact_raw(
                x_2d.data(), m, n,
                c_hi.data(), c_lo.data(), w,
                el_hi.data(), el_lo.data(),
                er_hi.data(), er_lo.data(),
                halflen, is_even_w, out_2d.data());
        },
        nb::arg("x_2d"),
        nb::arg("c_hi"),
        nb::arg("c_lo"),
        nb::arg("el_hi"),
        nb::arg("el_lo"),
        nb::arg("er_hi"),
        nb::arg("er_lo"),
        nb::arg("is_even_w"),
        nb::arg("out_2d"),
        nb::call_guard<nb::gil_scoped_release>(),
        "106-bit DoubleDouble Savitzky-Golay convolution and edge operator for odd and even windows.");

    // -----------------------------------------------------------------------
    // Bit-exact GEOS bridge, occupancy, SQLite, LQR cache, and simulation rollouts
    // -----------------------------------------------------------------------
    m.def("corridor_prefilter", &call_legacy<py_corridor_prefilter>,
          "Exact IEEE-754 corridor prefilter for IDM agent occupancy queries (v1 compatible).");
    m.def("corridor_prefilter_obb", &call_legacy<py_corridor_prefilter_obb>,
          "Exact IEEE-754 3-state OBB-vs-flat-corridor prefilter returning (slot_idx, dist_lb, status).");
    m.def("geos_box_polygon", &call_legacy<py_geos_box_polygon>,
          "Build exact 4-corner OBB Shapely Polygon via GEOS C-API.");
    m.def("geos_buffer_linestring", &call_legacy<py_geos_buffer_linestring>,
          "Build exact buffered LineString Polygon via GEOS C-API (cap_style: 2=flat, 3=square).");
    m.def("geos_idm_projected_footprint", &call_legacy<py_geos_idm_projected_footprint>,
          "Build exact unary_union(buffer(pts, hw), box) Polygon in one GEOS C-API call.");
    m.def("geos_union_pair", &call_legacy<py_geos_union_pair>,
          "Exact GEOSUnaryUnion of two Shapely geometries via GEOS C-API.");
    m.def("geos_nearest_distance", &call_legacy<py_geos_nearest_distance>,
          "Exact nearest_points Euclidean distance via GEOS C-API.");
    m.def("geos_layer_index_create_c", &call_legacy<py_geos_layer_index_create_c>,
          "Build zero-Point-allocation C++20 GeosLayerIndex spatial index over Shapely geometries.");
    m.def("geos_layer_contains_xy_c", &call_legacy<py_geos_layer_contains_xy_c>,
          "Zero-alloc C++20 point-in-layer containment query on a GeosLayerIndex.");
    m.def("geos_layer_containing_indices_xy_c", &call_legacy<py_geos_layer_containing_indices_xy_c>,
          "Zero-alloc C++20 sorted containing geometry indices query on a GeosLayerIndex.");
    m.def("geos_layer_nearest_xy_c", &call_legacy<py_geos_layer_nearest_xy_c>,
          "Fast C++20 nearest (index, distance) point query on a GeosLayerIndex.");
    m.def("geos_layer_distances_xy_batch_c", &call_legacy<py_geos_layer_distances_xy_batch_c>,
          "Batch C++20 nearest-geometry distance query for float64 (xs, ys) arrays on a GeosLayerIndex.");
    m.def("geos_layer_contains_xy_batch_c", &call_legacy<py_geos_layer_contains_xy_batch_c>,
          "Batch C++20 point-in-layer containment query for float64 (xs, ys) arrays into uint8 buffer.");
    m.def("geos_layer_containing_indices_xy_batch_c", &call_legacy<py_geos_layer_containing_indices_xy_batch_c>,
          "Batch C++20 sorted containing geometry indices query for float64 (xs, ys) arrays.");
    m.def("corridor_query_nearest_geos", &call_legacy<py_corridor_query_nearest_geos>,
          "End-to-end C++20 corridor prefilter + lazy GEOS materialization + exact nearest query.");
    m.def("corridor_query_nearest_path_geos", &call_legacy<py_corridor_query_nearest_path_geos>,
          "Zero-alloc path-slicing C++20 IDM agent corridor query using packed state tuple.");
    m.def("planner_corridor_query_nearest_geos", &call_legacy<py_planner_corridor_query_nearest_geos>,
          "End-to-end C++20 square-cap + ego-box corridor query for AbstractIDMPlanner.");
    m.def("planner_corridor_query_nearest_path_geos", &call_legacy<py_planner_corridor_query_nearest_path_geos>,
          "Zero-alloc path-slicing C++20 square-cap + ego-box corridor query for AbstractIDMPlanner.");
    m.def("upsert_open_loop_boxes_c", &call_legacy<py_upsert_open_loop_boxes_c>,
          "Batch-upsert open-loop TrackedObjects into FastOccupancyIndex slot arrays in C++20.");
    m.def("upsert_idm_c", &call_legacy<py_upsert_idm_c>,
          "Update one IDM agent slot in FastOccupancyIndex arrays in C++20.");
    m.def("remove_batch_c", &call_legacy<py_remove_batch_c>,
          "Batch swap-remove geometry IDs from STRTreeOccupancyMap and FastOccupancyIndex in C++20.");
    m.def("path_interp_pose_c", &call_legacy<py_path_interp_pose_c>,
          "Exact de Boor scalar (progress, x, y, heading) path interpolation in C++20.");
    m.def("path_trim_xy_c", &call_legacy<py_path_trim_xy_c>,
          "Exact de Boor trimmed float64[K, 2] path slice in C++20.");
    m.def("path_trim_up_to_xy_c", &call_legacy<py_path_trim_up_to_xy_c>,
          "Exact de Boor trimmed float64[K, 2] path tail in C++20.");
    m.def("lqr_pinv_cache_create_c", &call_legacy<py_lqr_pinv_cache_create_c>,
          "Create a thread-local exact byte-matched LQR pinv LRU cache capsule.");
    m.def("lqr_pinv_cache_get_c", &call_legacy<py_lqr_pinv_cache_get_c>,
          "Lookup an exact byte-matched square float64 matrix in the LQR pinv cache.");
    m.def("lqr_pinv_cache_put_c", &call_legacy<py_lqr_pinv_cache_put_c>,
          "Store an exact byte-matched square float64 matrix and its pinv in the LQR pinv cache.");
    m.def("init_fast_ego_trajectory_c", &call_legacy<py_init_fast_ego_trajectory_c>,
          "Fast C++20 extraction of EgoState trajectory into contiguous interpolation buffers.");
    m.def("materialize_lazy_rollout_c", &call_legacy<py_materialize_lazy_rollout_c>,
          "C++20 bulk materializer for lazy rollout EgoState trajectories.");
    m.def("kinematic_bicycle_propagate_algo_c", &call_legacy<py_kinematic_bicycle_propagate_algo_c>,
          "0-ULP C++20 algo_exact KinematicBicycleModel.propagate_state.");
    m.def("simple_planner_rollout_c", &call_legacy<py_simple_planner_rollout_c>,
          "Zero-EgoState C++20 straight-line rollout for SimplePlanner.");
    m.def("idm_planner_rollout_c", &call_legacy<py_idm_planner_rollout_c>,
          "End-to-end C++20 multi-step rollout for AbstractIDMPlanner.");
    m.def("idm_post_step_upsert_c", &call_legacy<py_idm_post_step_upsert_c>,
          "Fused C++20 IDM agent propagation, Agent creation, and occupancy slot upsert.");
    m.def("create_path_from_se2_c", &call_legacy<py_create_path_from_se2_c>,
          "Single-pass C++20 ProgressStateSE2 and InterpolatedPath array builder from StateSE2 list.");
    m.def("calculate_progress_exact_c", &call_legacy<py_calculate_progress_exact_c>,
          "DoubleDouble compensated cumulative path progress calculator for math_exact mode.");
    m.def("parse_tracked_objects_batch_c", &call_legacy<py_parse_tracked_objects_batch_c>,
          "Batch C++20 SQLite tuple -> Agent/StaticObject parser with cached track_token hex.");

    // -----------------------------------------------------------------------
    // Exact mathematical theoretical value (<= 1e-12) C++20 kernels
    // -----------------------------------------------------------------------
    m.def("fit_vel_accel_exact_c", &call_legacy<py_fit_vel_accel_exact_c>,
          "Exact 106-bit DoubleDouble O(M) pentadiagonal velocity/acceleration LQR profile fit.");
    m.def("fit_curv_rate_exact_c", &call_legacy<py_fit_curv_rate_exact_c>,
          "Exact 106-bit DoubleDouble O(M) tridiagonal curvature/curvature-rate LQR profile fit.");
    m.def("lqr_track_step_exact_c", &call_legacy<py_lqr_track_step_exact_c>,
          "Fused end-to-end exact LQR tracker step for fast InterpolatedTrajectory.");
    m.def("lqr_track_step_algo_c", &call_legacy<py_lqr_track_step_algo_c>,
          "Fused end-to-end algo_exact LQR tracker step (O(M) banded profile fit + discrete LTV lateral LQR).");
    m.def("simple_planner_rollout_exact_c", &call_legacy<py_simple_planner_rollout_exact_c>,
          "Exact local-origin multi-step SimplePlanner rollout (arbitrary steering).");
    m.def("compute_ttc_frame_exact_c", &call_legacy<py_compute_ttc_frame_exact_c>,
          "Single-call exact continuous-time minimal TTC across all frame TrackedObjects.");
    m.def("compute_ttc_frame_algo_c", &call_legacy<py_compute_ttc_frame_algo_c>,
          "Single-call algo_exact discrete-step minimal TTC across all frame TrackedObjects.");
    m.def("corridor_query_nearest_path_exact_c", &call_legacy<py_corridor_query_nearest_path_exact_c>,
          "Zero-GEOS exact Euclidean flat-cap corridor nearest query for IDM agents.");
    m.def("planner_corridor_query_nearest_path_exact_c", &call_legacy<py_planner_corridor_query_nearest_path_exact_c>,
          "Zero-GEOS exact Euclidean square-cap + ego-box corridor query for IDM planner.");
    m.def("idm_planner_rollout_exact_c", &call_legacy<py_idm_planner_rollout_exact_c>,
          "End-to-end zero-GEOS exact IDMPlanner multi-step rollout.");
    m.def("idm_planner_plan_exact_c", &call_legacy<py_idm_planner_plan_exact_c>,
          "Fused zero-STRTree exact IDMPlanner occupancy extraction + 16-step rollout.");
    m.def("idm_planner_plan_algo_c", &call_legacy<py_idm_planner_plan_algo_c>,
          "Fused zero-STRTree algo_exact IDMPlanner occupancy extraction + 16-step Euler rollout.");
    m.def("build_precomputed_path_segments_c", &call_legacy<py_build_precomputed_path_segments_c>,
          "Build a reusable PyCapsule-cached PrecomputedPathSegments with 8-segment block AABBs.");
    m.def("build_red_light_path_hits_c", &call_legacy<py_build_red_light_path_hits_c>,
          "Build a reusable PyCapsule-cached ExactGeomPathHits for O(log H) red-light corridor checks.");
    m.def("exact_corridor_cache_create_c", &call_legacy<py_exact_corridor_cache_create_c>,
          "Create a FastOccupancyIndex-owned C++20 ExactCorridorCache PyCapsule.");
    m.def(
        "exact_corridor_cache_swap_pop_c",
        [](nb::object cap, Py_ssize_t slot, Py_ssize_t last) {
            exact_corridor_cache_swap_pop(cap.ptr(), slot, last);
        },
        nb::arg("cap"),
        nb::arg("slot"),
        nb::arg("last"),
        "Synchronize swap-pop slot removal on an ExactCorridorCache PyCapsule.");
    m.def("idm_propagate_agents_batch_exact_c", &call_legacy<py_idm_propagate_agents_batch_exact_c>,
          "Batched C++20 exact IDM agent propagation with O(1) ExactCorridorCache.");
    m.def("idm_propagate_agents_batch_algo_c", &call_legacy<py_idm_propagate_agents_batch_algo_c>,
          "Batched C++20 algo_exact IDM agent propagation (Euler IDM + analytical corridor cache).");
    m.def("find_new_collisions_exact_c", &call_legacy<py_find_new_collisions_exact_c>,
          "Batch exact local-origin SAT collision detection for no_ego_at_fault_collisions.");
    m.def("find_new_collisions_algo_c", &call_legacy<py_find_new_collisions_algo_c>,
          "Batch algo_exact fast float64 SAT collision detection for no_ego_at_fault_collisions.");
    m.def("upsert_idm_path_range_exact_c", &call_legacy<py_upsert_idm_path_range_exact_c>,
          "Single-slot exact local-origin path-range corridor upsert into FastOccupancyIndex + ExactCorridorCache.");
    m.def("upsert_corridor_rel_exact_c", &call_legacy<py_upsert_corridor_rel_exact_c>,
          "Single-slot exact local-origin corridor + box union upsert into FastOccupancyIndex + ExactCorridorCache.");
    m.def("corridor_path_intersects_geom_c", &call_legacy<py_corridor_path_intersects_geom_c>,
          "Analytical PrecomputedPathSegments corridor-vs-geometry intersection test (0=disjoint, 1=hit, -1=fallback).");
    m.def("exact_corridor_slot_dist_geom_c", &call_legacy<py_exact_corridor_slot_dist_geom_c>,
          "Exact Euclidean distance between an occupancy slot and external Shapely geometry without materializing.");

    // -----------------------------------------------------------------------
    // NativeCityMap C++20 GPKG loader & spatial query bindings
    // -----------------------------------------------------------------------
    m.def(
        "clear_native_city_map_cache",
        &clear_native_city_map_cache,
        "Clear the process-wide file-identity-validated NativeCityMap cache.");
    m.def(
        "native_city_map_info_c",
        [](const std::string& gpkg_path, int num_threads) {
            std::shared_ptr<const NativeCityMap> cmap;
            {
                nb::gil_scoped_release release;
                cmap = get_or_load_native_city_map(gpkg_path, num_threads);
            }
            nb::dict d;
            if (!cmap) {
                d["ok"] = false;
                return d;
            }
            d["ok"] = true;
            d["utm_zone"] = cmap->utm_zone;
            d["utm_north"] = cmap->utm_north;
            d["n_lanes"] = cmap->lanes.size();
            d["n_lane_connectors"] = cmap->lane_connectors.size();
            d["n_roadblocks"] = cmap->num_roadblocks;
            d["n_roadblock_connectors"] = cmap->roadblocks.size() - cmap->num_roadblocks;
            d["n_baselines"] = cmap->baselines.size();
            d["n_stop_lines"] = cmap->stop_lines.size();
            d["n_intersections"] = cmap->intersection_polys.size();
            d["n_drivable"] = cmap->drivable_polys.size();
            d["n_poly_pts"] = cmap->poly_xy.size() / 2;
            d["n_line_pts"] = cmap->line_xy.size() / 2;
            return d;
        },
        nb::arg("gpkg_path"),
        nb::arg("num_threads") = 1,
        "Load (or reuse cached) NativeCityMap from a GPKG file and return metadata/stats.");
    m.def(
        "native_city_map_query_batch_c",
        [](const std::string& gpkg_path, ConstF64_2D pts_xy, int num_threads) {
            std::shared_ptr<const NativeCityMap> cmap;
            {
                nb::gil_scoped_release release;
                cmap = get_or_load_native_city_map(gpkg_path, num_threads);
            }
            if (!cmap) {
                throw std::runtime_error("Failed to load NativeCityMap from " + gpkg_path);
            }
            const size_t n = pts_xy.shape(0);
            nb::list out;
            std::vector<uint32_t> tmp_lanes, tmp_lcs;
            for (size_t i = 0; i < n; ++i) {
                const double x = pts_xy(i, 0);
                const double y = pts_xy(i, 1);
                const bool in_driv = cmap->is_in_drivable_area(x, y);
                const bool in_inter = cmap->is_in_intersection(x, y);
                const double dist_driv = cmap->distance_to_nearest_drivable(x, y);
                cmap->get_all_lanes_at(x, y, tmp_lanes);
                cmap->get_all_lcs_at(x, y, tmp_lcs);
                nb::list l_fids;
                for (uint32_t li : tmp_lanes) l_fids.append(cmap->lanes[li].fid);
                nb::list lc_fids;
                for (uint32_t lci : tmp_lcs) lc_fids.append(cmap->lane_connectors[lci].fid);
                double px = 0.0, py = 0.0, ph = 0.0, ps = 0.0, pcurv = 0.0;
                if (!tmp_lanes.empty() && cmap->lanes[tmp_lanes[0]].baseline_idx >= 0) {
                    const int32_t bi = cmap->lanes[tmp_lanes[0]].baseline_idx;
                    cmap->baseline_nearest_pose(bi, x, y, px, py, ph, ps);
                    pcurv = cmap->baseline_curvature_at(bi, ps);
                }
                out.append(nb::make_tuple(in_driv, in_inter, dist_driv, l_fids, lc_fids, px, py, ph, ps, pcurv));
            }
            return out;
        },
        nb::arg("gpkg_path"),
        nb::arg("pts_xy"),
        nb::arg("num_threads") = 1,
        "Batch-query NativeCityMap spatial/baseline predicates for parity verification.");
    m.def(
        "native_sim_single_test_c",
        [](const std::string& log_file,
           const std::string& gpkg_path,
           const std::string& scenario_token,
           int64_t initial_ts,
           double duration_s,
           double offset_s,
           double subsample_ratio,
           bool reactive,
           bool math_exact) {
            // Ensure GEOS bridge is initialized on main thread before releasing GIL
            (void)ensure_geos_bridge();
            NativeScenarioSpec spec{};
            spec.log_file = log_file;
            spec.gpkg_path = gpkg_path;
            spec.scenario_token = scenario_token;
            spec.initial_lidar_timestamp = initial_ts;
            spec.has_extraction_info = true;
            spec.scenario_duration = duration_s;
            spec.extraction_offset = offset_s;
            spec.subsample_ratio = subsample_ratio;
            spec.idm_agents.enabled = reactive;
            if (reactive) {
                spec.idm_agents.open_loop_types_order = {
                    NativeObjType::PEDESTRIAN,
                    NativeObjType::BARRIER,
                    NativeObjType::CZONE_SIGN,
                    NativeObjType::TRAFFIC_CONE,
                    NativeObjType::GENERIC_OBJECT,
                };
            }
            std::vector<NativeDbScenarioData> db_vec;
            NativeSimHistory hist{};
            std::string err;
            bool ok = false;
            double map_ms = 0.0, db_ms = 0.0, sim_ms = 0.0;
            {
                nb::gil_scoped_release release;
                const auto t0 = std::chrono::steady_clock::now();
                auto cmap = get_or_load_native_city_map(gpkg_path, 8);
                const auto t1 = std::chrono::steady_clock::now();
                map_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (!cmap) {
                    err = "Failed to load NativeCityMap";
                } else {
                    std::vector<const NativeScenarioSpec*> ptrs{&spec};
                    if (load_native_db_group(log_file, ptrs, math_exact, db_vec, err)) {
                        const auto t2 = std::chrono::steady_clock::now();
                        db_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                        ok = run_native_simulation_single(spec, db_vec[0], *cmap, math_exact, hist, err);
                        const auto t3 = std::chrono::steady_clock::now();
                        sim_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                    }
                }
            }
            if (!ok) {
                throw std::runtime_error(err.empty() ? "native_sim_single_test_c failed" : err);
            }
            nb::list rows;
            for (const auto& e : hist.ego_states) {
                rows.append(nb::make_tuple(
                    e.time_us, e.cx, e.cy, e.ra_x, e.ra_y, e.ra_h, e.vx_ra, e.ax_ra, e.tire_sa, e.ang_vel, e.ang_acc));
            }
            nb::dict timing;
            timing["map_ms"] = map_ms;
            timing["db_ms"] = db_ms;
            timing["sim_ms"] = sim_ms;
            return nb::make_tuple(rows, timing);
        },
        nb::arg("log_file"),
        nb::arg("gpkg_path"),
        nb::arg("scenario_token"),
        nb::arg("initial_ts"),
        nb::arg("duration_s") = 15.0,
        nb::arg("offset_s") = -2.0,
        nb::arg("subsample_ratio") = 0.5,
        nb::arg("reactive") = false,
        nb::arg("math_exact") = false,
        "Run one scenario in GIL-free C++20 NativeSimEngine and return ego trajectory states for parity verification.");
    m.def(
        "run_native_eval_batch_c",
        &nuplan_fast::run_native_eval_batch_py,
        nb::arg("specs_list"),
        nb::arg("mcfg_dict"),
        nb::arg("math_exact") = false,
        nb::arg("num_threads") = 1,
        "Run full closed-loop evaluation batch (map preload + DB load + NR/R sim + all 15 metrics) in GIL-free C++20.");
    nuplan_fast::register_native_external_eval(m);
    nuplan_fast::register_native_features(m);
    nuplan_fast::register_omegaconf_fast_c(m);
}
