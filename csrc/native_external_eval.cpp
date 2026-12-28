// C++20 Native External-Planner Closed-Loop Evaluation Session & Fast CPython C-API Builders.
//
// Enables ANY custom Python AbstractPlanner (MLPlanner, SimplePlanner, user neural models, etc.)
// to run DB loading, NativeCityMap, LQRTracker, KinematicBicycleModel, IDMAgents (R mode), and
// all 18 stock metrics in GIL-free C++20 while calling the user's genuine Python
// planner.initialize() and planner.compute_trajectory() / compute_planner_trajectories().

#include "native_eval.hpp"
#include "native_eval_py_helpers.hpp"
#include "native_features.hpp"
#include "geos_bridge.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nb = nanobind;

namespace nuplan_fast {

namespace {

// ---------------------------------------------------------------------------
// Immortal process-local CPython C-API type, string, enum, and slot offset cache
// ---------------------------------------------------------------------------
struct ExtPyCache {
    bool initialized{false};

    GuardedPyType g_time_point;
    GuardedPyType g_se2;
    GuardedPyType g_vec2;
    GuardedPyType g_car_fp;
    GuardedPyType g_dyn_car;
    GuardedPyType g_ego_state;
    GuardedPyType g_box;
    GuardedPyType g_meta;
    GuardedPyType g_agent;
    GuardedPyType g_static;
    GuardedPyType g_tracked_objs;
    GuardedPyType g_tl_data;
    GuardedPyType g_sim_iter;
    GuardedPyType g_vehicle_params;

    // Enum members (borrowed immortal refs)
    PyObject* obj_types[8]{nullptr};
    PyObject* cat_names[8]{nullptr};
    PyObject* tl_statuses[4]{nullptr};

    // Interned attribute strings & constant floats
    PyObject* s_time_us{nullptr};
    PyObject* s_x{nullptr};
    PyObject* s_y{nullptr};
    PyObject* s_heading{nullptr};
    PyObject* s__x{nullptr};
    PyObject* s__y{nullptr};
    PyObject* s__array{nullptr};

    PyObject* s__center{nullptr};
    PyObject* s__length{nullptr};
    PyObject* s__width{nullptr};
    PyObject* s__height{nullptr};
    PyObject* s__vehicle_parameters{nullptr};
    PyObject* s_rear_axle{nullptr};
    PyObject* s__exact_rear_axle{nullptr};

    PyObject* s__rear_axle_to_center_dist{nullptr};
    PyObject* s__angular_velocity{nullptr};
    PyObject* s__angular_acceleration{nullptr};
    PyObject* s__rear_axle_velocity_2d{nullptr};
    PyObject* s__rear_axle_acceleration_2d{nullptr};
    PyObject* s__tire_steering_rate{nullptr};

    PyObject* s__car_footprint{nullptr};
    PyObject* s__tire_steering_angle{nullptr};
    PyObject* s__is_in_auto_mode{nullptr};
    PyObject* s__time_point{nullptr};
    PyObject* s__dynamic_car_state{nullptr};

    PyObject* s_timestamp_us{nullptr};
    PyObject* s_token{nullptr};
    PyObject* s_track_id{nullptr};
    PyObject* s_track_token{nullptr};
    PyObject* s_category_name{nullptr};

    PyObject* s__initial_time_stamp{nullptr};
    PyObject* s__predictions{nullptr};
    PyObject* s__past_trajectory{nullptr};
    PyObject* s__metadata{nullptr};
    PyObject* s_instance_token{nullptr};
    PyObject* s__tracked_object_type{nullptr};
    PyObject* s__box{nullptr};
    PyObject* s__velocity{nullptr};
    PyObject* s_predictions{nullptr};
    PyObject* s_past_trajectory{nullptr};
    PyObject* s_velocity{nullptr};
    PyObject* s_tracked_objects{nullptr};
    PyObject* s__ranges_per_type{nullptr};

    PyObject* s_width{nullptr};
    PyObject* s_length{nullptr};
    PyObject* s_height{nullptr};
    PyObject* s_rear_length{nullptr};

    PyObject* s_status{nullptr};
    PyObject* s_lane_connector_id{nullptr};
    PyObject* s_timestamp{nullptr};
    PyObject* s_time_point{nullptr};
    PyObject* s_index{nullptr};

    PyObject* f_zero{nullptr};
    PyObject* f_nan{nullptr};
};

ExtPyCache g_ext_py;

inline bool refresh_ext_py_guards() noexcept {
    auto& c = g_ext_py;
    return c.g_time_point.refresh() &&
           c.g_se2.refresh() &&
           c.g_vec2.refresh() &&
           c.g_car_fp.refresh() &&
           c.g_dyn_car.refresh() &&
           c.g_ego_state.refresh() &&
           c.g_box.refresh() &&
           c.g_meta.refresh() &&
           c.g_agent.refresh() &&
           c.g_static.refresh() &&
           c.g_tracked_objs.refresh() &&
           c.g_tl_data.refresh() &&
           c.g_sim_iter.refresh() &&
           c.g_vehicle_params.refresh();
}

bool ensure_ext_py_cache() {
    if (g_ext_py.initialized) {
        return refresh_ext_py_guards();
    }
    auto& c = g_ext_py;

    if (!c.g_time_point.init(
            "nuplan.common.actor_state.state_representation", "TimePoint", true, false, 1, "time_us", nullptr, nullptr, nullptr, true) ||
        !c.g_se2.init(
            "nuplan.common.actor_state.state_representation", "StateSE2", true, false, 3, "x", "y", "heading", nullptr, true) ||
        !c.g_vec2.init(
            "nuplan.common.actor_state.state_representation", "StateVector2D", true, false, 3, "_x", "_y", "_array", nullptr, false) ||
        !c.g_car_fp.init("nuplan.common.actor_state.car_footprint", "CarFootprint", false, false) ||
        !c.g_dyn_car.init("nuplan.common.actor_state.dynamic_car_state", "DynamicCarState", false, false) ||
        !c.g_ego_state.init("nuplan.common.actor_state.ego_state", "EgoState", false, false) ||
        !c.g_box.init("nuplan.common.actor_state.oriented_box", "OrientedBox", false, false) ||
        !c.g_meta.init("nuplan.common.actor_state.scene_object", "SceneObjectMetadata", false, true, 0, nullptr, nullptr, nullptr, nullptr, true) ||
        !c.g_agent.init("nuplan.common.actor_state.agent", "Agent", false, false) ||
        !c.g_static.init("nuplan.common.actor_state.static_object", "StaticObject", false, false) ||
        !c.g_tracked_objs.init("nuplan.common.actor_state.tracked_objects", "TrackedObjects", false, false) ||
        !c.g_tl_data.init("nuplan.common.maps.maps_datatypes", "TrafficLightStatusData", false, false, 0, nullptr, nullptr, nullptr, nullptr, true) ||
        !c.g_sim_iter.init(
            "nuplan.planning.simulation.simulation_time_controller.simulation_iteration",
            "SimulationIteration",
            false,
            false,
            0,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            true) ||
        !c.g_vehicle_params.init(
            "nuplan.common.actor_state.vehicle_parameters",
            "VehicleParameters",
            false,
            false,
            0,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            true)) {
        return false;
    }

    // Cache TrackedObjectType enums & canonical category names
    {
        PyObject* mod = PyImport_ImportModule("nuplan.common.actor_state.tracked_objects_types");
        if (!mod) return false;
        PyObject* enum_cls = PyObject_GetAttrString(mod, "TrackedObjectType");
        Py_DECREF(mod);
        if (!enum_cls) return false;
        const char* names[8] = {
            "VEHICLE", "PEDESTRIAN", "BICYCLE", "TRAFFIC_CONE", "BARRIER", "CZONE_SIGN", "GENERIC_OBJECT", "EGO"};
        const char* cats[8] = {
            "vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object", "ego"};
        for (int i = 0; i < 8; ++i) {
            c.obj_types[i] = PyObject_GetAttrString(enum_cls, names[i]);
            c.cat_names[i] = PyUnicode_InternFromString(cats[i]);
            if (!c.obj_types[i] || !c.cat_names[i]) {
                Py_DECREF(enum_cls);
                return false;
            }
        }
        Py_DECREF(enum_cls);
    }

    // Cache TrafficLightStatusType enums
    {
        PyObject* mod = PyImport_ImportModule("nuplan.common.maps.maps_datatypes");
        if (!mod) return false;
        PyObject* enum_cls = PyObject_GetAttrString(mod, "TrafficLightStatusType");
        Py_DECREF(mod);
        if (!enum_cls) return false;
        const char* names[4] = {"GREEN", "YELLOW", "RED", "UNKNOWN"};
        for (int i = 0; i < 4; ++i) {
            c.tl_statuses[i] = PyObject_GetAttrString(enum_cls, names[i]);
            if (!c.tl_statuses[i]) {
                Py_DECREF(enum_cls);
                return false;
            }
        }
        Py_DECREF(enum_cls);
    }

    auto intern = [](const char* s) -> PyObject* { return PyUnicode_InternFromString(s); };
    c.s_time_us = intern("time_us");
    c.s_x = intern("x");
    c.s_y = intern("y");
    c.s_heading = intern("heading");
    c.s__x = intern("_x");
    c.s__y = intern("_y");
    c.s__array = intern("_array");

    c.s__center = intern("_center");
    c.s__length = intern("_length");
    c.s__width = intern("_width");
    c.s__height = intern("_height");
    c.s__vehicle_parameters = intern("_vehicle_parameters");
    c.s_rear_axle = intern("rear_axle");
    c.s__exact_rear_axle = intern("_exact_rear_axle");

    c.s__rear_axle_to_center_dist = intern("_rear_axle_to_center_dist");
    c.s__angular_velocity = intern("_angular_velocity");
    c.s__angular_acceleration = intern("_angular_acceleration");
    c.s__rear_axle_velocity_2d = intern("_rear_axle_velocity_2d");
    c.s__rear_axle_acceleration_2d = intern("_rear_axle_acceleration_2d");
    c.s__tire_steering_rate = intern("_tire_steering_rate");

    c.s__car_footprint = intern("_car_footprint");
    c.s__tire_steering_angle = intern("_tire_steering_angle");
    c.s__is_in_auto_mode = intern("_is_in_auto_mode");
    c.s__time_point = intern("_time_point");
    c.s__dynamic_car_state = intern("_dynamic_car_state");

    c.s_timestamp_us = intern("timestamp_us");
    c.s_token = intern("token");
    c.s_track_id = intern("track_id");
    c.s_track_token = intern("track_token");
    c.s_category_name = intern("category_name");

    c.s__initial_time_stamp = intern("_initial_time_stamp");
    c.s__predictions = intern("_predictions");
    c.s__past_trajectory = intern("_past_trajectory");
    c.s__metadata = intern("_metadata");
    c.s_instance_token = intern("instance_token");
    c.s__tracked_object_type = intern("_tracked_object_type");
    c.s__box = intern("_box");
    c.s__velocity = intern("_velocity");
    c.s_predictions = intern("predictions");
    c.s_past_trajectory = intern("past_trajectory");
    c.s_velocity = intern("velocity");
    c.s_tracked_objects = intern("tracked_objects");
    c.s__ranges_per_type = intern("_ranges_per_type");

    c.s_width = intern("width");
    c.s_length = intern("length");
    c.s_height = intern("height");
    c.s_rear_length = intern("rear_length");

    c.s_status = intern("status");
    c.s_lane_connector_id = intern("lane_connector_id");
    c.s_timestamp = intern("timestamp");
    c.s_time_point = intern("time_point");
    c.s_index = intern("index");

    c.f_zero = PyFloat_FromDouble(0.0);
    c.f_nan = PyFloat_FromDouble(std::numeric_limits<double>::quiet_NaN());

    c.initialized = true;
    return true;
}

// Fast hex encoder for 1..16 byte binary tokens (returns new PyUnicode ref)
inline PyObject* token_to_hex_py(uint64_t lo, uint64_t hi, uint8_t nbytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    const uint8_t nb = (nbytes > 16) ? 16 : nbytes;
    uint8_t raw[16];
    std::memcpy(raw, &lo, 8);
    std::memcpy(raw + 8, &hi, 8);
    char out[32];
    for (uint8_t i = 0; i < nb; ++i) {
        out[2 * i] = kHex[raw[i] >> 4];
        out[2 * i + 1] = kHex[raw[i] & 0x0FU];
    }
    return PyUnicode_FromStringAndSize(out, static_cast<Py_ssize_t>(nb) * 2);
}

inline PyObject* make_py_time_point(int64_t ts_us) {
    const auto& c = g_ext_py;
    PyObject* o_ts = PyLong_FromLongLong(ts_us);
    if (!o_ts) return nullptr;
    if (c.g_time_point.fast_ok) [[likely]] {
        PyObject* tp = c.g_time_point.alloc_fast();
        if (!tp) {
            Py_DECREF(o_ts);
            return nullptr;
        }
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(tp) + c.g_time_point.slot_offsets[0]) = o_ts;
        return tp;
    }
    PyObject* cls_ref = c.g_time_point.live_cls_newref();
    PyObject* tp = cls_ref ? PyObject_CallOneArg(cls_ref, o_ts) : nullptr;
    Py_XDECREF(cls_ref);
    Py_DECREF(o_ts);
    return tp;
}

inline PyObject* make_py_se2(double x, double y, double h) {
    const auto& c = g_ext_py;
    PyObject* ox = PyFloat_FromDouble(x);
    PyObject* oy = PyFloat_FromDouble(y);
    PyObject* oh = PyFloat_FromDouble(h);
    if (!ox || !oy || !oh) {
        Py_XDECREF(ox);
        Py_XDECREF(oy);
        Py_XDECREF(oh);
        return nullptr;
    }
    if (c.g_se2.fast_ok) [[likely]] {
        PyObject* p = c.g_se2.alloc_fast();
        if (!p) {
            Py_DECREF(ox);
            Py_DECREF(oy);
            Py_DECREF(oh);
            return nullptr;
        }
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(p) + c.g_se2.slot_offsets[0]) = ox;
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(p) + c.g_se2.slot_offsets[1]) = oy;
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(p) + c.g_se2.slot_offsets[2]) = oh;
        return p;
    }
    PyObject* cls_ref = c.g_se2.live_cls_newref();
    PyObject* p = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, ox, oy, oh, nullptr) : nullptr;
    Py_XDECREF(cls_ref);
    Py_DECREF(ox);
    Py_DECREF(oy);
    Py_DECREF(oh);
    return p;
}

inline PyObject* make_py_vec2(double x, double y) {
    const auto& c = g_ext_py;
    PyObject* ox = (x == 0.0 && !std::signbit(x)) ? (Py_INCREF(c.f_zero), c.f_zero) : PyFloat_FromDouble(x);
    PyObject* oy = (y == 0.0 && !std::signbit(y)) ? (Py_INCREF(c.f_zero), c.f_zero) : PyFloat_FromDouble(y);
    if (!ox || !oy) {
        Py_XDECREF(ox);
        Py_XDECREF(oy);
        return nullptr;
    }
    if (c.g_vec2.fast_ok) [[likely]] {
        PyObject* v = c.g_vec2.alloc_fast();
        if (!v) {
            Py_DECREF(ox);
            Py_DECREF(oy);
            return nullptr;
        }
        Py_INCREF(Py_None);
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(v) + c.g_vec2.slot_offsets[0]) = ox;
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(v) + c.g_vec2.slot_offsets[1]) = oy;
        *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(v) + c.g_vec2.slot_offsets[2]) = Py_None;
        return v;
    }
    PyObject* cls_ref = c.g_vec2.live_cls_newref();
    PyObject* v = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, ox, oy, nullptr) : nullptr;
    Py_XDECREF(cls_ref);
    Py_DECREF(ox);
    Py_DECREF(oy);
    return v;
}

inline PyObject* make_py_float_fast(double x) {
    if (x == 0.0 && !std::signbit(x)) {
        Py_INCREF(g_ext_py.f_zero);
        return g_ext_py.f_zero;
    }
    return PyFloat_FromDouble(x);
}

inline PyObject* make_py_iteration(int64_t ts_us, int64_t index) {
    const auto& c = g_ext_py;
    PyObject* tp = make_py_time_point(ts_us);
    PyObject* oi = PyLong_FromLongLong(index);
    if (!tp || !oi) {
        Py_XDECREF(tp);
        Py_XDECREF(oi);
        return nullptr;
    }
    PyObject* it = nullptr;
    int ok = 0;
    if (c.g_sim_iter.fast_ok) [[likely]] {
        it = c.g_sim_iter.alloc_fast();
        ok =
            it != nullptr &&
            PyObject_GenericSetAttr(it, c.s_time_point, tp) == 0 &&
            PyObject_GenericSetAttr(it, c.s_index, oi) == 0;
    } else {
        PyObject* cls_ref = c.g_sim_iter.live_cls_newref();
        it = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, tp, oi, nullptr) : nullptr;
        Py_XDECREF(cls_ref);
        ok = (it != nullptr);
    }
    Py_DECREF(tp);
    Py_DECREF(oi);
    if (!ok) {
        Py_XDECREF(it);
        return nullptr;
    }
    return it;
}

struct ScenarioVpFloatCache {
    PyObject* o_len{nullptr};
    PyObject* o_wid{nullptr};
    PyObject* o_hgt{nullptr};
    PyObject* o_r{nullptr};

    ~ScenarioVpFloatCache() { clear(); }
    void clear() noexcept {
        Py_XDECREF(o_len); o_len = nullptr;
        Py_XDECREF(o_wid); o_wid = nullptr;
        Py_XDECREF(o_hgt); o_hgt = nullptr;
        Py_XDECREF(o_r); o_r = nullptr;
    }
    bool ensure(const NativeVehicleParams& vp) noexcept {
        if (o_len && o_wid && o_hgt && o_r) [[likely]] return true;
        clear();
        o_len = PyFloat_FromDouble(vp.length);
        o_wid = PyFloat_FromDouble(vp.width);
        o_hgt = PyFloat_FromDouble(vp.height);
        o_r = PyFloat_FromDouble(vp.rear_axle_to_center);
        if (!o_len || !o_wid || !o_hgt || !o_r) {
            clear();
            return false;
        }
        return true;
    }
};

PyObject* make_py_ego_state(
    const NativeEgoState& e,
    const NativeVehicleParams& vp,
    PyObject* py_vp,
    bool math_exact,
    ScenarioVpFloatCache* vp_cache = nullptr) {
    const auto& c = g_ext_py;

    PyObject* center_se2 = make_py_se2(e.cx, e.cy, e.ra_h);
    PyObject* ra_se2 = make_py_se2(e.ra_x, e.ra_y, e.ra_h);
    PyObject* cf = nullptr;
    int cf_ok = 0;
    const bool use_cache = (vp_cache != nullptr && vp_cache->ensure(vp));
    if (center_se2 && ra_se2) {
        if (c.g_car_fp.fast_ok) [[likely]] {
            PyObject* o_len = use_cache ? (Py_INCREF(vp_cache->o_len), vp_cache->o_len) : PyFloat_FromDouble(vp.length);
            PyObject* o_wid = use_cache ? (Py_INCREF(vp_cache->o_wid), vp_cache->o_wid) : PyFloat_FromDouble(vp.width);
            PyObject* o_hgt = use_cache ? (Py_INCREF(vp_cache->o_hgt), vp_cache->o_hgt) : PyFloat_FromDouble(vp.height);
            cf = (o_len && o_wid && o_hgt) ? c.g_car_fp.alloc_fast() : nullptr;
            if (cf) {
                if (math_exact) {
                    // In math_exact mode CarFootprint.rear_axle reads _exact_rear_axle via inline values (zero heap dict).
                    cf_ok =
                        PyObject_GenericSetAttr(cf, c.s__center, center_se2) == 0 &&
                        PyObject_GenericSetAttr(cf, c.s__length, o_len) == 0 &&
                        PyObject_GenericSetAttr(cf, c.s__width, o_wid) == 0 &&
                        PyObject_GenericSetAttr(cf, c.s__height, o_hgt) == 0 &&
                        PyObject_GenericSetAttr(cf, c.s__vehicle_parameters, py_vp) == 0 &&
                        PyObject_GenericSetAttr(cf, c.s__exact_rear_axle, ra_se2) == 0;
                } else {
                    // CarFootprint.rear_axle is a data descriptor checking __dict__["rear_axle"] in algo_exact mode.
                    PyObject* cf_d = PyObject_GenericGetDict(cf, nullptr);
                    cf_ok =
                        cf_d != nullptr &&
                        PyDict_SetItem(cf_d, c.s__center, center_se2) == 0 &&
                        PyDict_SetItem(cf_d, c.s__length, o_len) == 0 &&
                        PyDict_SetItem(cf_d, c.s__width, o_wid) == 0 &&
                        PyDict_SetItem(cf_d, c.s__height, o_hgt) == 0 &&
                        PyDict_SetItem(cf_d, c.s__vehicle_parameters, py_vp) == 0 &&
                        PyDict_SetItem(cf_d, c.s__exact_rear_axle, ra_se2) == 0 &&
                        PyDict_SetItem(cf_d, c.s_rear_axle, ra_se2) == 0;
                    Py_XDECREF(cf_d);
                }
            }
            Py_XDECREF(o_len);
            Py_XDECREF(o_wid);
            Py_XDECREF(o_hgt);
        } else {
            PyObject* cls_ref = c.g_car_fp.live_cls_newref();
            cf = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, center_se2, py_vp, nullptr) : nullptr;
            Py_XDECREF(cls_ref);
            if (cf) {
                if (PyObject_SetAttr(cf, c.s_rear_axle, ra_se2) != 0) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                        PyErr_Clear();
                    } else {
                        Py_DECREF(cf);
                        cf = nullptr;
                    }
                }
                cf_ok = (cf != nullptr);
            }
        }
    }
    Py_XDECREF(center_se2);
    Py_XDECREF(ra_se2);
    if (!cf_ok) {
        Py_XDECREF(cf);
        return nullptr;
    }

    PyObject* o_r = use_cache ? (Py_INCREF(vp_cache->o_r), vp_cache->o_r) : PyFloat_FromDouble(vp.rear_axle_to_center);
    PyObject* o_av = make_py_float_fast(e.ang_vel);
    PyObject* o_aa = make_py_float_fast(e.ang_acc);
    PyObject* o_sr = make_py_float_fast(e.tire_sr);
    PyObject* v2 = make_py_vec2(e.vx_ra, e.vy_ra);
    PyObject* a2 = make_py_vec2(e.ax_ra, e.ay_ra);
    PyObject* dcs = nullptr;
    int dcs_ok = 0;
    if (o_r && o_av && o_aa && o_sr && v2 && a2) {
        if (c.g_dyn_car.fast_ok) [[likely]] {
            dcs = c.g_dyn_car.alloc_fast();
            dcs_ok =
                dcs != nullptr &&
                PyObject_GenericSetAttr(dcs, c.s__rear_axle_to_center_dist, o_r) == 0 &&
                PyObject_GenericSetAttr(dcs, c.s__angular_velocity, o_av) == 0 &&
                PyObject_GenericSetAttr(dcs, c.s__angular_acceleration, o_aa) == 0 &&
                PyObject_GenericSetAttr(dcs, c.s__rear_axle_velocity_2d, v2) == 0 &&
                PyObject_GenericSetAttr(dcs, c.s__rear_axle_acceleration_2d, a2) == 0 &&
                PyObject_GenericSetAttr(dcs, c.s__tire_steering_rate, o_sr) == 0;
        } else {
            PyObject* cls_ref = c.g_dyn_car.live_cls_newref();
            dcs = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, o_r, v2, a2, o_av, o_aa, o_sr, nullptr) : nullptr;
            Py_XDECREF(cls_ref);
            dcs_ok = (dcs != nullptr);
        }
    }
    Py_XDECREF(o_r);
    Py_XDECREF(o_av);
    Py_XDECREF(o_aa);
    Py_XDECREF(o_sr);
    Py_XDECREF(v2);
    Py_XDECREF(a2);
    if (!dcs_ok) {
        Py_XDECREF(dcs);
        Py_DECREF(cf);
        return nullptr;
    }

    PyObject* o_sa = make_py_float_fast(e.tire_sa);
    PyObject* tp = make_py_time_point(e.time_us);
    PyObject* ego = nullptr;
    int ego_ok = 0;
    if (o_sa && tp) {
        if (c.g_ego_state.fast_ok) [[likely]] {
            ego = c.g_ego_state.alloc_fast();
            ego_ok =
                ego != nullptr &&
                PyObject_GenericSetAttr(ego, c.s__car_footprint, cf) == 0 &&
                PyObject_GenericSetAttr(ego, c.s__tire_steering_angle, o_sa) == 0 &&
                PyObject_GenericSetAttr(ego, c.s__is_in_auto_mode, Py_True) == 0 &&
                PyObject_GenericSetAttr(ego, c.s__time_point, tp) == 0 &&
                PyObject_GenericSetAttr(ego, c.s__dynamic_car_state, dcs) == 0;
        } else {
            PyObject* cls_ref = c.g_ego_state.live_cls_newref();
            ego = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, cf, dcs, o_sa, Py_True, tp, nullptr) : nullptr;
            Py_XDECREF(cls_ref);
            ego_ok = (ego != nullptr);
        }
    }
    Py_DECREF(cf);
    Py_XDECREF(o_sa);
    Py_XDECREF(tp);
    Py_DECREF(dcs);
    if (!ego_ok) {
        Py_XDECREF(ego);
        return nullptr;
    }
    return ego;
}

PyObject* make_py_tl_list(const NativeTlEntry* tls, size_t n, int64_t ts_us) {
    const auto& c = g_ext_py;
    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(n));
    if (!lst) return nullptr;
    if (n == 0) return lst;

    PyObject* tp = make_py_time_point(ts_us);
    if (!tp) {
        Py_DECREF(lst);
        return nullptr;
    }
    for (size_t i = 0; i < n; ++i) {
        const auto& te = tls[i];
        const uint8_t st_idx = std::min<uint8_t>(static_cast<uint8_t>(te.status), 3U);
        PyObject* o_lc = PyLong_FromLongLong(te.lc_fid);
        PyObject* d = nullptr;
        int ok = 0;
        if (o_lc) {
            if (c.g_tl_data.fast_ok) [[likely]] {
                d = c.g_tl_data.alloc_fast();
                ok =
                    d != nullptr &&
                    PyObject_GenericSetAttr(d, c.s_status, c.tl_statuses[st_idx]) == 0 &&
                    PyObject_GenericSetAttr(d, c.s_lane_connector_id, o_lc) == 0 &&
                    PyObject_GenericSetAttr(d, c.s_timestamp, tp) == 0;
            } else {
                PyObject* cls_ref = c.g_tl_data.live_cls_newref();
                d = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, c.tl_statuses[st_idx], o_lc, tp, nullptr) : nullptr;
                Py_XDECREF(cls_ref);
                ok = (d != nullptr);
            }
        }
        Py_XDECREF(o_lc);
        if (!ok) {
            Py_XDECREF(d);
            Py_DECREF(tp);
            Py_DECREF(lst);
            return nullptr;
        }
        PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), d);  // steals ref
    }
    Py_DECREF(tp);
    return lst;
}

struct TrackStrKey {
    uint64_t lo;
    uint64_t hi;
    uint8_t nb;
    bool operator==(const TrackStrKey& o) const noexcept {
        return lo == o.lo && hi == o.hi && nb == o.nb;
    }
};

struct TrackStrKeyHash {
    size_t operator()(const TrackStrKey& k) const noexcept {
        uint64_t x = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(k.nb) * 0x517cc1b727220a95ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

struct TrackInternEntry {
    PyObject* hex{nullptr};
    PyObject* tid{nullptr};
    double w{0.0};
    double l{0.0};
    double h{0.0};
    PyObject* ow{nullptr};
    PyObject* ol{nullptr};
    PyObject* oh{nullptr};
};

struct ScenarioTrackIntern {
    std::unordered_map<TrackStrKey, TrackInternEntry, TrackStrKeyHash> map;
    int64_t next_id{0};

    ~ScenarioTrackIntern() {
        clear();
    }

    void clear() {
        for (auto& kv : map) {
            Py_XDECREF(kv.second.hex);
            Py_XDECREF(kv.second.tid);
            Py_XDECREF(kv.second.ow);
            Py_XDECREF(kv.second.ol);
            Py_XDECREF(kv.second.oh);
        }
        map.clear();
        next_id = 0;
    }

    bool get_or_create(
        uint64_t lo, uint64_t hi, uint8_t nb, double w, double l, double h,
        PyObject*& out_hex, PyObject*& out_tid,
        PyObject*& out_ow, PyObject*& out_ol, PyObject*& out_oh) {
        TrackStrKey key{lo, hi, nb};
        auto it = map.find(key);
        if (it != map.end()) {
            auto& ent = it->second;
            out_hex = ent.hex;
            out_tid = ent.tid;
            if (ent.w == w && ent.l == l && ent.h == h && ent.ow && ent.ol && ent.oh) {
                Py_INCREF(ent.ow);
                Py_INCREF(ent.ol);
                Py_INCREF(ent.oh);
                out_ow = ent.ow;
                out_ol = ent.ol;
                out_oh = ent.oh;
            } else {
                out_ow = PyFloat_FromDouble(w);
                out_ol = PyFloat_FromDouble(l);
                out_oh = PyFloat_FromDouble(h);
                if (!out_ow || !out_ol || !out_oh) {
                    Py_XDECREF(out_ow);
                    Py_XDECREF(out_ol);
                    Py_XDECREF(out_oh);
                    return false;
                }
            }
            return true;
        }
        PyObject* hex = token_to_hex_py(lo, hi, nb);
        PyObject* tid = PyLong_FromLongLong(next_id++);
        PyObject* ow = PyFloat_FromDouble(w);
        PyObject* ol = PyFloat_FromDouble(l);
        PyObject* oh = PyFloat_FromDouble(h);
        if (!hex || !tid || !ow || !ol || !oh) {
            Py_XDECREF(hex);
            Py_XDECREF(tid);
            Py_XDECREF(ow);
            Py_XDECREF(ol);
            Py_XDECREF(oh);
            return false;
        }
        TrackInternEntry ent{hex, tid, w, l, h, ow, ol, oh};
        map.emplace(key, ent);
        out_hex = hex;
        out_tid = tid;
        Py_INCREF(ow);
        Py_INCREF(ol);
        Py_INCREF(oh);
        out_ow = ow;
        out_ol = ol;
        out_oh = oh;
        return true;
    }
};

PyObject* make_py_tracked_objects(
    const NativeBoxObj* objs,
    size_t n,
    int64_t ts_us,
    ScenarioTrackIntern& intern,
    bool preserve_order = false) {
    const auto& c = g_ext_py;

    std::vector<size_t> order(n);
    if (preserve_order) {
        // IDMAgents.get_observation() extends active vehicles with open_loop_detections
        // in config order without re-sorting; snapshot_active_obs already matches that exact order.
        for (size_t i = 0; i < n; ++i) order[i] = i;
    } else {
        // 7-bucket stable counting sort by TrackedObjectType.value (0..6), matching TrackedObjects.__init__!
        size_t counts[8]{};
        for (size_t i = 0; i < n; ++i) {
            const uint8_t t = std::min<uint8_t>(static_cast<uint8_t>(objs[i].type), 7U);
            ++counts[t];
        }
        size_t offsets[8]{};
        size_t cur_off = 0;
        for (int t = 0; t < 8; ++t) {
            offsets[t] = cur_off;
            cur_off += counts[t];
        }
        for (size_t i = 0; i < n; ++i) {
            const uint8_t t = std::min<uint8_t>(static_cast<uint8_t>(objs[i].type), 7U);
            order[offsets[t]++] = i;
        }
    }

    PyObject* lst = PyList_New(static_cast<Py_ssize_t>(n));
    if (!lst) return nullptr;

    if (n > 0) {
        PyObject* ts_long = PyLong_FromLongLong(ts_us);
        PyObject* tp_obj = make_py_time_point(ts_us);
        if (!ts_long || !tp_obj) {
            Py_XDECREF(ts_long);
            Py_XDECREF(tp_obj);
            Py_DECREF(lst);
            return nullptr;
        }
        int64_t alt_ts_val = 0;
        PyObject* alt_ts_long = nullptr;
        PyObject* alt_tp_obj = nullptr;
        auto cleanup_frame = [&]() noexcept {
            Py_XDECREF(alt_ts_long);
            Py_XDECREF(alt_tp_obj);
            Py_DECREF(ts_long);
            Py_DECREF(tp_obj);
            Py_DECREF(lst);
        };

        for (size_t out_i = 0; out_i < n; ++out_i) {
            const auto& ob = objs[order[out_i]];
            const uint8_t ot_u = std::min<uint8_t>(static_cast<uint8_t>(ob.type), 7U);
            PyObject* py_ot = c.obj_types[ot_u];
            PyObject* py_cat = c.cat_names[ot_u];

            PyObject* use_ts_long = ts_long;
            PyObject* use_tp_obj = tp_obj;
            if (ob.ts_us != 0 && ob.ts_us != ts_us) {
                if (!alt_ts_long || alt_ts_val != ob.ts_us) {
                    Py_XDECREF(alt_ts_long);
                    Py_XDECREF(alt_tp_obj);
                    alt_ts_long = PyLong_FromLongLong(ob.ts_us);
                    alt_tp_obj = make_py_time_point(ob.ts_us);
                    alt_ts_val = ob.ts_us;
                    if (!alt_ts_long || !alt_tp_obj) {
                        cleanup_frame();
                        return nullptr;
                    }
                }
                use_ts_long = alt_ts_long;
                use_tp_obj = alt_tp_obj;
            }

            PyObject* tt_hex = nullptr;
            PyObject* track_id = nullptr;
            PyObject* ow = nullptr;
            PyObject* ol = nullptr;
            PyObject* oh = nullptr;
            if (!intern.get_or_create(
                    ob.track_lo, ob.track_hi, ob.track_nbytes,
                    ob.width, ob.length, ob.height,
                    tt_hex, track_id, ow, ol, oh)) {
                cleanup_frame();
                return nullptr;
            }
            PyObject* tok_hex = nullptr;
            bool owns_tok = false;
            if (ob.box_nbytes > 0) {
                tok_hex = token_to_hex_py(ob.box_lo, ob.box_hi, ob.box_nbytes);
                if (!tok_hex) {
                    Py_DECREF(ow);
                    Py_DECREF(ol);
                    Py_DECREF(oh);
                    cleanup_frame();
                    return nullptr;
                }
                owns_tok = true;
            } else {
                tok_hex = tt_hex;
            }

            PyObject* pose = make_py_se2(ob.cx, ob.cy, ob.yaw);
            PyObject* box = nullptr;
            int box_ok = 0;
            if (pose) {
                if (c.g_box.fast_ok) [[likely]] {
                    box = c.g_box.alloc_fast();
                    box_ok =
                        box != nullptr &&
                        PyObject_GenericSetAttr(box, c.s__center, pose) == 0 &&
                        PyObject_GenericSetAttr(box, c.s__width, ow) == 0 &&
                        PyObject_GenericSetAttr(box, c.s__length, ol) == 0 &&
                        PyObject_GenericSetAttr(box, c.s__height, oh) == 0;
                } else {
                    PyObject* cls_ref = c.g_box.live_cls_newref();
                    box = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, pose, ol, ow, oh, nullptr) : nullptr;
                    Py_XDECREF(cls_ref);
                    box_ok = (box != nullptr);
                }
            }
            Py_XDECREF(pose);
            Py_DECREF(ow);
            Py_DECREF(ol);
            Py_DECREF(oh);
            if (!box_ok) {
                if (owns_tok) Py_DECREF(tok_hex);
                Py_XDECREF(box);
                cleanup_frame();
                return nullptr;
            }

            PyObject* meta = nullptr;
            int meta_ok = 0;
            if (c.g_meta.fast_ok) [[likely]] {
                meta = c.g_meta.alloc_fast();
                meta_ok =
                    meta != nullptr &&
                    PyObject_GenericSetAttr(meta, c.s_timestamp_us, use_ts_long) == 0 &&
                    PyObject_GenericSetAttr(meta, c.s_token, tok_hex) == 0 &&
                    PyObject_GenericSetAttr(meta, c.s_track_id, track_id) == 0 &&
                    PyObject_GenericSetAttr(meta, c.s_track_token, tt_hex) == 0 &&
                    PyObject_GenericSetAttr(meta, c.s_category_name, py_cat) == 0;
            } else {
                PyObject* cls_ref = c.g_meta.live_cls_newref();
                meta = cls_ref
                           ? PyObject_CallFunctionObjArgs(cls_ref, use_ts_long, tok_hex, track_id, tt_hex, py_cat, nullptr)
                           : nullptr;
                Py_XDECREF(cls_ref);
                meta_ok = (meta != nullptr);
            }
            if (owns_tok) Py_DECREF(tok_hex);
            if (!meta_ok) {
                Py_XDECREF(meta);
                Py_DECREF(box);
                cleanup_frame();
                return nullptr;
            }

            PyObject* vec = ob.is_agent ? make_py_vec2(ob.vx, ob.vy) : make_py_vec2(0.0, 0.0);
            if (!vec) {
                Py_DECREF(meta);
                Py_DECREF(box);
                cleanup_frame();
                return nullptr;
            }

            PyObject* item = nullptr;
            if (ob.is_agent) {
                // Match upstream IDMAgent._get_agent_at_progress (angular_velocity=None for reactive IDM vehicles)
                // vs DB _parse_tracked_object_row (angular_velocity=np.nan for DB-loaded agents).
                PyObject* py_ang_vel = (preserve_order && ob.type == NativeObjType::VEHICLE) ? Py_None : c.f_nan;
                PyObject* preds = PyList_New(0);
                int ag_ok = 0;
                if (preds) {
                    if (c.g_agent.fast_ok) [[likely]] {
                        item = c.g_agent.alloc_fast();
                        ag_ok =
                            item != nullptr &&
                            PyObject_GenericSetAttr(item, c.s__initial_time_stamp, use_tp_obj) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__predictions, preds) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__past_trajectory, Py_None) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__metadata, meta) == 0 &&
                            PyObject_GenericSetAttr(item, c.s_instance_token, Py_None) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__tracked_object_type, py_ot) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__box, box) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__velocity, vec) == 0 &&
                            PyObject_GenericSetAttr(item, c.s__angular_velocity, py_ang_vel) == 0;
                    } else {
                        PyObject* cls_ref = c.g_agent.live_cls_newref();
                        item = cls_ref
                                   ? PyObject_CallFunctionObjArgs(
                                         cls_ref, py_ot, box, vec, meta, py_ang_vel, preds, Py_None, nullptr)
                                   : nullptr;
                        Py_XDECREF(cls_ref);
                        ag_ok = (item != nullptr);
                    }
                }
                Py_XDECREF(preds);
                Py_DECREF(vec);
                Py_DECREF(meta);
                Py_DECREF(box);
                if (!ag_ok) {
                    Py_XDECREF(item);
                    cleanup_frame();
                    return nullptr;
                }
            } else {
                int st_ok = 0;
                if (c.g_static.fast_ok) [[likely]] {
                    item = c.g_static.alloc_fast();
                    st_ok =
                        item != nullptr &&
                        PyObject_GenericSetAttr(item, c.s__metadata, meta) == 0 &&
                        PyObject_GenericSetAttr(item, c.s_instance_token, Py_None) == 0 &&
                        PyObject_GenericSetAttr(item, c.s__tracked_object_type, py_ot) == 0 &&
                        PyObject_GenericSetAttr(item, c.s__box, box) == 0 &&
                        PyObject_GenericSetAttr(item, c.s_predictions, Py_None) == 0 &&
                        PyObject_GenericSetAttr(item, c.s_past_trajectory, Py_None) == 0 &&
                        PyObject_GenericSetAttr(item, c.s_velocity, vec) == 0;
                } else {
                    PyObject* cls_ref = c.g_static.live_cls_newref();
                    item = cls_ref ? PyObject_CallFunctionObjArgs(cls_ref, py_ot, box, meta, nullptr) : nullptr;
                    Py_XDECREF(cls_ref);
                    st_ok = (item != nullptr);
                }
                Py_DECREF(vec);
                Py_DECREF(meta);
                Py_DECREF(box);
                if (!st_ok) {
                    Py_XDECREF(item);
                    cleanup_frame();
                    return nullptr;
                }
            }
            PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(out_i), item);  // steals ref
        }
        Py_XDECREF(alt_ts_long);
        Py_XDECREF(alt_tp_obj);
        Py_DECREF(ts_long);
        Py_DECREF(tp_obj);
    }

    PyObject* tos = nullptr;
    int ok = 0;
    if (c.g_tracked_objs.fast_ok) [[likely]] {
        tos = c.g_tracked_objs.alloc_fast();
        ok = tos != nullptr && PyObject_GenericSetAttr(tos, c.s_tracked_objects, lst) == 0;
        if (ok) {
            // Pre-populate TrackedObjects._ranges_per_type cached_property in C++ (eliminates O(N) Python scan!)
            PyObject* ranges_dict = PyDict_New();
            if (!ranges_dict) {
                ok = 0;
            } else {
                if (n > 0) {
                    uint8_t last_t = std::min<uint8_t>(static_cast<uint8_t>(objs[order[0]].type), 7U);
                    size_t start_r = 0;
                    bool seen[8]{};
                    auto put_range = [&](uint8_t t, size_t a, size_t b) -> bool {
                        PyObject* pa = PyLong_FromSize_t(a);
                        PyObject* pb = PyLong_FromSize_t(b);
                        if (!pa || !pb) {
                            Py_XDECREF(pa);
                            Py_XDECREF(pb);
                            return false;
                        }
                        PyObject* tup = PyTuple_New(2);
                        if (!tup) {
                            Py_DECREF(pa);
                            Py_DECREF(pb);
                            return false;
                        }
                        PyTuple_SET_ITEM(tup, 0, pa);
                        PyTuple_SET_ITEM(tup, 1, pb);
                        const int rc = PyDict_SetItem(ranges_dict, c.obj_types[t], tup);
                        Py_DECREF(tup);
                        seen[t] = true;
                        return rc == 0;
                    };
                    for (size_t idx = 0; idx < n && ok; ++idx) {
                        const uint8_t cur_t = std::min<uint8_t>(static_cast<uint8_t>(objs[order[idx]].type), 7U);
                        if (cur_t != last_t) {
                            if (!put_range(last_t, start_r, idx)) ok = 0;
                            start_r = idx;
                            last_t = cur_t;
                        }
                    }
                    if (ok && !put_range(last_t, start_r, n)) ok = 0;
                    PyObject* end_tup = nullptr;
                    for (uint8_t t = 0; t < 8 && ok; ++t) {
                        if (!seen[t]) {
                            if (!end_tup) {
                                PyObject* pn0 = PyLong_FromSize_t(n);
                                PyObject* pn1 = PyLong_FromSize_t(n);
                                if (!pn0 || !pn1) {
                                    Py_XDECREF(pn0);
                                    Py_XDECREF(pn1);
                                    ok = 0;
                                    break;
                                }
                                end_tup = PyTuple_New(2);
                                if (!end_tup) {
                                    Py_DECREF(pn0);
                                    Py_DECREF(pn1);
                                    ok = 0;
                                    break;
                                }
                                PyTuple_SET_ITEM(end_tup, 0, pn0);
                                PyTuple_SET_ITEM(end_tup, 1, pn1);
                            }
                            if (PyDict_SetItem(ranges_dict, c.obj_types[t], end_tup) != 0) ok = 0;
                        }
                    }
                    Py_XDECREF(end_tup);
                }
                if (ok && PyObject_GenericSetAttr(tos, c.s__ranges_per_type, ranges_dict) != 0) {
                    ok = 0;
                }
                Py_DECREF(ranges_dict);
            }
        }
    } else {
        PyObject* cls_ref = c.g_tracked_objs.live_cls_newref();
        tos = cls_ref ? PyObject_CallOneArg(cls_ref, lst) : nullptr;
        Py_XDECREF(cls_ref);
        ok = (tos != nullptr);
    }
    Py_DECREF(lst);
    if (!ok) {
        Py_XDECREF(tos);
        return nullptr;
    }
    return tos;
}

}  // namespace

// ---------------------------------------------------------------------------
// Preload unique NativeCityMaps in parallel (safe to call before fork()!)
// ---------------------------------------------------------------------------
bool preload_native_city_maps_py(nb::list gpkg_paths, int num_threads, bool preload_features = false) {
    (void)ensure_geos_bridge();
    std::vector<std::string> unique_paths;
    std::unordered_map<std::string, bool> seen;
    for (size_t i = 0; i < nb::len(gpkg_paths); ++i) {
        std::string p = nb::cast<std::string>(gpkg_paths[i]);
        if (seen.emplace(p, true).second) {
            unique_paths.push_back(std::move(p));
        }
    }
    if (unique_paths.empty()) return true;

    const int n_thr = std::max(1, num_threads);
    const size_t n_maps = unique_paths.size();
    std::vector<std::shared_ptr<const NativeCityMap>> loaded(n_maps);
    std::vector<uint8_t> feat_ok(n_maps, 1U);
    {
        nb::gil_scoped_release release;
        if (n_maps == 1) {
            loaded[0] = get_or_load_native_city_map(unique_paths[0], n_thr);
            if (loaded[0] && preload_features) {
                feat_ok[0] = (loaded[0]->ensure_feature_layers(n_thr) != nullptr) ? 1U : 0U;
            }
        } else {
            // Allocate threads proportionally to GPKG file size so huge maps (e.g. Las Vegas)
            // receive the bulk of threads while smaller cities finish alongside them.
            std::vector<uint64_t> sizes(n_maps, 1);
            uint64_t total_sz = 0;
            for (size_t mi = 0; mi < n_maps; ++mi) {
                std::error_code ec;
                const auto fsz = std::filesystem::file_size(unique_paths[mi], ec);
                sizes[mi] = (!ec && fsz > 0) ? static_cast<uint64_t>(fsz) : 1ULL;
                total_sz += sizes[mi];
            }
            std::vector<int> map_thrs(n_maps, 1);
            int rem = std::max(0, n_thr - static_cast<int>(n_maps));
            if (rem > 0 && total_sz > 0) {
                std::vector<double> exact(n_maps, 0.0);
                for (size_t mi = 0; mi < n_maps; ++mi) {
                    exact[mi] = static_cast<double>(rem) * static_cast<double>(sizes[mi]) / static_cast<double>(total_sz);
                    const int add = static_cast<int>(exact[mi]);
                    map_thrs[mi] += add;
                    rem -= add;
                }
                std::vector<size_t> order(n_maps);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return (exact[a] - std::floor(exact[a])) > (exact[b] - std::floor(exact[b]));
                });
                for (size_t k = 0; k < n_maps && rem > 0; ++k, --rem) {
                    map_thrs[order[k]] += 1;
                }
            }
            std::vector<std::thread> ths;
            ths.reserve(n_maps);
            for (size_t mi = 0; mi < n_maps; ++mi) {
                const int mt = map_thrs[mi];
                ths.emplace_back([&, mi, mt]() {
                    loaded[mi] = get_or_load_native_city_map(unique_paths[mi], mt);
                    if (loaded[mi] && preload_features) {
                        feat_ok[mi] = (loaded[mi]->ensure_feature_layers(mt) != nullptr) ? 1U : 0U;
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
    }
    for (size_t mi = 0; mi < n_maps; ++mi) {
        if (!loaded[mi] || !feat_ok[mi]) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// NativeExternalDbGroup: holds ONE DB group's loaded scenarios, slots, & metrics
// ---------------------------------------------------------------------------
class NativeExternalDbGroup {
public:
    NativeExternalDbGroup(const NativeExternalDbGroup&) = delete;
    NativeExternalDbGroup& operator=(const NativeExternalDbGroup&) = delete;
    bool ok{false};
    std::string error_msg;
    bool math_exact{false};
    NativeMetricsConfig mcfg{};
    std::shared_ptr<const NativeCityMap> cmap;
    std::vector<NativeScenarioSpec> specs;
    std::vector<NativeDbScenarioData> db_vec;
    std::vector<NativeExternalSimSlot> slots;
    std::vector<NativeScenarioMetricsOut> metrics_out;
    std::vector<ScenarioTrackIntern> track_interns;
    std::vector<ScenarioVpFloatCache> vp_caches;

    NativeExternalDbGroup(
        nb::list specs_list,
        nb::dict mcfg_dict,
        bool is_math_exact,
        int map_threads)
        : math_exact(is_math_exact) {
        (void)ensure_geos_bridge();
        if (!ensure_ext_py_cache()) {
            error_msg = "Failed to initialize Python state class cache";
            return;
        }

        const size_t n = nb::len(specs_list);
        if (n == 0) {
            ok = true;
            return;
        }
        specs.resize(n);
        for (size_t i = 0; i < n; ++i) {
            parse_native_scenario_spec_py(nb::cast<nb::tuple>(specs_list[i]), static_cast<uint32_t>(i), specs[i]);
        }
        mcfg = parse_native_metrics_config_py(mcfg_dict);

        // Verify single gpkg & single log_file per group
        const std::string& gpkg_path = specs[0].gpkg_path;
        const std::string& log_file = specs[0].log_file;
        for (size_t i = 1; i < n; ++i) {
            if (specs[i].gpkg_path != gpkg_path || specs[i].log_file != log_file) {
                error_msg = "NativeExternalDbGroup requires identical gpkg_path and log_file";
                return;
            }
        }

        std::vector<const NativeScenarioSpec*> ptrs(n);
        for (size_t i = 0; i < n; ++i) ptrs[i] = &specs[i];

        std::string db_err;
        bool db_ok = false;
        {
            nb::gil_scoped_release release;
            cmap = get_or_load_native_city_map(gpkg_path, std::max(1, map_threads));
            if (cmap) {
                db_ok = load_native_db_group(log_file, ptrs, math_exact, db_vec, db_err);
            }
        }
        if (!cmap) {
            error_msg = "Failed to load NativeCityMap: " + gpkg_path;
            return;
        }
        if (!db_ok || db_vec.size() != n) {
            error_msg = db_err.empty() ? "Failed to load DB group" : db_err;
            return;
        }

        slots.resize(n);
        metrics_out.resize(n);
        track_interns.resize(n);
        vp_caches.resize(n);
        ok = true;
    }

    nb::tuple init_scenario(size_t idx, nb::object py_vp) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index in NativeExternalDbGroup");
        }
        if (!refresh_ext_py_guards()) {
            throw std::runtime_error("Failed to refresh Python state class guards");
        }
        std::string err;
        bool init_ok = false;
        {
            nb::gil_scoped_release release;
            init_ok = init_native_external_slot(specs[idx], db_vec[idx], *cmap, math_exact, slots[idx], err);
        }
        if (!init_ok) {
            return nb::make_tuple(false, err, nb::none(), nb::none(), 0, nb::none(), 0, nb::none(), nb::none(), nb::none());
        }

        const auto& db = db_vec[idx];
        const auto& sp = specs[idx];

        // 1. route_roadblock_ids as list[str]
        nb::list route_rbs;
        for (int64_t fid : db.route_rb_fids) {
            route_rbs.append(nb::str(std::to_string(fid).c_str()));
        }

        // 2. mission_goal as StateSE2 or None
        nb::object mission_goal = nb::none();
        if (db.has_mission_goal) {
            PyObject* mg = make_py_se2(db.goal_x, db.goal_y, db.goal_h);
            if (!mg) throw nb::python_error();
            mission_goal = nb::steal(mg);
        }

        // 3. Past ego states as list[EgoState]
        const size_t np = db.past_ego.size();
        nb::list past_egos;
        for (size_t pi = 0; pi < np; ++pi) {
            PyObject* pe = make_py_ego_state(db.past_ego[pi], sp.vehicle, py_vp.ptr(), math_exact, &vp_caches[idx]);
            if (!pe) throw nb::python_error();
            past_egos.append(nb::steal(pe));
        }

        // 4. Current frame 0 state, traffic lights, and iteration
        size_t step = 0, n_sim = 0, n_obs = 0, n_tl = 0;
        bool done = false;
        NativeEgoState ego0{};
        const NativeBoxObj* obs_ptr = nullptr;
        const NativeTlEntry* tl_ptr = nullptr;
        (void)get_native_external_slot_view(slots[idx], db, step, n_sim, done, ego0, obs_ptr, n_obs, tl_ptr, n_tl);

        // Degenerate <=3-frame scenario with active metrics (n_frames <= SavGol poly_order=3):
        // defer to upstream Python MetricsEngine for identical exception/metric behavior.
        if (n_sim < 3 && mcfg.compute_metrics) {
            slots[idx].reset();
            return nb::make_tuple(false, nb::str("Short scenario (<=3 frames) with metrics"), nb::none(), nb::none(), 0, nb::none(), 0, nb::none(), nb::none(), nb::none());
        }

        PyObject* py_ego0 = make_py_ego_state(ego0, sp.vehicle, py_vp.ptr(), math_exact, &vp_caches[idx]);
        if (!py_ego0) throw nb::python_error();
        PyObject* py_tl0 = make_py_tl_list(tl_ptr, n_tl, ego0.time_us);
        if (!py_tl0) {
            Py_DECREF(py_ego0);
            throw nb::python_error();
        }
        PyObject* py_iter0 = make_py_iteration(ego0.time_us, 0);
        if (!py_iter0) {
            Py_DECREF(py_ego0);
            Py_DECREF(py_tl0);
            throw nb::python_error();
        }

        return nb::make_tuple(
            true,
            nb::str(""),
            route_rbs,
            mission_goal,
            static_cast<int64_t>(n_sim),
            past_egos,
            static_cast<int64_t>(np),
            nb::steal(py_ego0),
            nb::steal(py_tl0),
            nb::steal(py_iter0));
    }

    nb::object materialize_tracked_objects(size_t idx, bool is_past, size_t frame_idx) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        if (!refresh_ext_py_guards()) {
            throw std::runtime_error("Failed to refresh Python state class guards");
        }
        const auto& db = db_vec[idx];
        const NativeBoxObj* ptr = nullptr;
        size_t n_obs = 0;
        int64_t ts_us = 0;

        if (is_past) {
            if (frame_idx >= db.past_timestamps.size() || frame_idx + 1 >= db.past_obj_offsets.size()) {
                throw std::out_of_range("Invalid past frame index");
            }
            ts_us = db.past_timestamps[frame_idx];
            const uint32_t o0 = db.past_obj_offsets[frame_idx];
            const uint32_t o1 = db.past_obj_offsets[frame_idx + 1];
            ptr = db.past_objs.data() + o0;
            n_obs = static_cast<size_t>(o1 - o0);
        } else {
            if (!get_native_external_slot_frame_obs(slots[idx], db, frame_idx, ptr, n_obs, ts_us)) {
                throw std::out_of_range("Invalid simulation frame index");
            }
        }

        const bool preserve_order = (!is_past && specs[idx].idm_agents.enabled);
        PyObject* tos = make_py_tracked_objects(ptr, n_obs, ts_us, track_interns[idx], preserve_order);
        if (!tos) throw nb::python_error();
        return nb::steal(tos);
    }

    nb::tuple extract_agents_features(
        size_t idx,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> ego_f64,
        nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> timestamps_us,
        const std::vector<uint8_t>& is_past_flags,
        const std::vector<size_t>& frame_indices,
        const std::vector<uint8_t>& want_types,
        bool generic_mode,
        bool use_math_exact) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        const size_t T = ego_f64.shape(0);
        if (ego_f64.shape(1) != 7 || timestamps_us.shape(0) != T ||
            is_past_flags.size() != T || frame_indices.size() != T) {
            throw nb::value_error("Mismatched frame count in extract_agents_features");
        }
        const auto& db = db_vec[idx];
        std::vector<RawObsFrameView> views(T);
        for (size_t t = 0; t < T; ++t) {
            const NativeBoxObj* ptr = nullptr;
            size_t n_obs = 0;
            int64_t ts_us = 0;
            if (is_past_flags[t]) {
                const size_t fi = frame_indices[t];
                if (fi >= db.past_timestamps.size() || fi + 1 >= db.past_obj_offsets.size()) {
                    throw std::out_of_range("Invalid past frame index");
                }
                const uint32_t o0 = db.past_obj_offsets[fi];
                const uint32_t o1 = db.past_obj_offsets[fi + 1];
                ptr = db.past_objs.data() + o0;
                n_obs = static_cast<size_t>(o1 - o0);
            } else {
                if (!get_native_external_slot_frame_obs(slots[idx], db, frame_indices[t], ptr, n_obs, ts_us)) {
                    throw std::out_of_range("Invalid simulation frame index");
                }
            }
            views[t] = RawObsFrameView{ptr, n_obs};
        }
        return extract_agents_features_from_views_py(
            ego_f64.data(), timestamps_us.data(), T, views, want_types, generic_mode, use_math_exact);
    }

    nb::object extract_raster_agents_quads(
        size_t idx,
        bool is_past,
        size_t frame_idx,
        double ego_ra_x,
        double ego_ra_y,
        double ego_ra_h,
        double xmin,
        double xmax,
        double ymin,
        double ymax,
        int width,
        int height,
        int bit_shift) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        const auto& db = db_vec[idx];
        const NativeBoxObj* ptr = nullptr;
        size_t n_obs = 0;
        int64_t ts_us = 0;
        if (is_past) {
            if (frame_idx >= db.past_timestamps.size() || frame_idx + 1 >= db.past_obj_offsets.size()) {
                throw std::out_of_range("Invalid past frame index");
            }
            const uint32_t o0 = db.past_obj_offsets[frame_idx];
            const uint32_t o1 = db.past_obj_offsets[frame_idx + 1];
            ptr = db.past_objs.data() + o0;
            n_obs = static_cast<size_t>(o1 - o0);
        } else {
            if (!get_native_external_slot_frame_obs(slots[idx], db, frame_idx, ptr, n_obs, ts_us)) {
                throw std::out_of_range("Invalid simulation frame index");
            }
        }
        return extract_raster_agents_quads_from_view_py(
            ego_ra_x, ego_ra_y, ego_ra_h, xmin, xmax, ymin, ymax, width, height, bit_shift, ptr, n_obs);
    }

    nb::object render_raster(
        size_t idx,
        bool is_past,
        size_t frame_idx,
        const std::string& gpkg_path,
        double ego_cx,
        double ego_cy,
        double ego_ch,
        double ego_ra_x,
        double ego_ra_y,
        double ego_ra_h,
        const std::vector<int>& poly_layer_codes,
        const std::vector<float>& poly_layer_colors,
        double xmin,
        double xmax,
        double ymin,
        double ymax,
        int raster_rows,
        int raster_cols,
        double resolution,
        int baseline_thickness,
        double ego_longitudinal_offset,
        int ego_width_px,
        int ego_front_px,
        int ego_rear_px) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        const auto& db = db_vec[idx];
        const NativeBoxObj* ptr = nullptr;
        size_t n_obs = 0;
        int64_t ts_us = 0;
        if (is_past) {
            if (frame_idx >= db.past_timestamps.size() || frame_idx + 1 >= db.past_obj_offsets.size()) {
                throw std::out_of_range("Invalid past frame index");
            }
            const uint32_t o0 = db.past_obj_offsets[frame_idx];
            const uint32_t o1 = db.past_obj_offsets[frame_idx + 1];
            ptr = db.past_objs.data() + o0;
            n_obs = static_cast<size_t>(o1 - o0);
        } else {
            if (!get_native_external_slot_frame_obs(slots[idx], db, frame_idx, ptr, n_obs, ts_us)) {
                throw std::out_of_range("Invalid simulation frame index");
            }
        }
        return render_raster_from_view_py(
            gpkg_path, ego_cx, ego_cy, ego_ch, ego_ra_x, ego_ra_y, ego_ra_h,
            poly_layer_codes, poly_layer_colors, xmin, xmax, ymin, ymax,
            raster_rows, raster_cols, resolution, baseline_thickness,
            ego_longitudinal_offset, ego_width_px, ego_front_px, ego_rear_px,
            ptr, n_obs, 1);
    }

    nb::tuple step_linear(
        size_t idx,
        nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> t_us,
        nb::ndarray<const double, nb::ndim<2>, nb::c_contig> linear_2d,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig> h_raw,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig> h_unw,
        nb::object py_vp) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        const size_t k_len = static_cast<size_t>(t_us.shape(0));
        if (linear_2d.shape(0) != k_len || linear_2d.shape(1) < 3 ||
            h_raw.shape(0) != k_len || h_unw.shape(0) != k_len) {
            return nb::make_tuple(false, nb::str("Mismatched trajectory array shapes"), true, nb::none(), nb::none(), nb::none());
        }
        const size_t row_stride = static_cast<size_t>(linear_2d.shape(1));
        const double* lin_ptr = linear_2d.data();
        return do_step_impl(
            idx, t_us.data(), lin_ptr + 1, lin_ptr + 2, h_raw.data(), k_len, row_stride, row_stride, h_unw.data(), py_vp);
    }

    nb::tuple step_arrays(
        size_t idx,
        nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig> t_us,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig> rx,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig> ry,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig> rh,
        nb::object py_vp) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        const size_t k_len = static_cast<size_t>(t_us.shape(0));
        if (rx.shape(0) != k_len || ry.shape(0) != k_len || rh.shape(0) != k_len) {
            return nb::make_tuple(false, nb::str("Mismatched trajectory array shapes"), true, nb::none(), nb::none(), nb::none());
        }
        return do_step_impl(idx, t_us.data(), rx.data(), ry.data(), rh.data(), k_len, 1, 1, nullptr, py_vp);
    }

    nb::tuple finish_scenario(size_t idx, bool compute_metrics) {
        if (!ok || idx >= specs.size()) {
            throw std::out_of_range("Invalid scenario index");
        }
        std::string err;
        bool met_ok = true;
        {
            nb::gil_scoped_release release;
            NativeSimHistory hist = take_native_external_slot_history(slots[idx]);
            slots[idx].reset();
            auto& out = metrics_out[idx];
            out.orig_index = static_cast<uint32_t>(idx);
            if (compute_metrics && mcfg.compute_metrics) {
                met_ok = compute_native_metrics_single(
                    specs[idx], db_vec[idx], hist, *cmap, mcfg, math_exact, out);
                if (!met_ok) err = out.error_msg.empty() ? "Native metrics failed" : out.error_msg;
            } else {
                out.success = true;
            }
            // Free per-scenario DB buffers immediately to keep worker RSS flat
            db_vec[idx] = NativeDbScenarioData{};
        }
        track_interns[idx].clear();
        vp_caches[idx].clear();
        return nb::make_tuple(met_ok, nb::str(err.c_str()));
    }

    void release_scenario(size_t idx) {
        if (idx >= specs.size()) return;
        slots[idx].reset();
        db_vec[idx] = NativeDbScenarioData{};
        track_interns[idx].clear();
        vp_caches[idx].clear();
    }

    nb::object pack_metrics(nb::list indices_list) {
        if (!mcfg.compute_metrics) return nb::none();
        const size_t m = nb::len(indices_list);
        if (m == 0) return nb::none();
        std::vector<size_t> idxs;
        idxs.reserve(m);
        std::unordered_set<size_t> seen_idxs;
        seen_idxs.reserve(m * 2 + 1);
        for (size_t i = 0; i < m; ++i) {
            const size_t idx = nb::cast<size_t>(indices_list[i]);
            if (idx >= metrics_out.size() || !metrics_out[idx].success) {
                throw std::runtime_error("Cannot pack metrics for incomplete/failed or already-packed scenario");
            }
            if (!seen_idxs.insert(idx).second) {
                throw std::runtime_error("Duplicate scenario index in pack_metrics");
            }
            idxs.push_back(idx);
        }
        std::vector<NativeScenarioMetricsOut> sub;
        sub.reserve(m);
        for (size_t idx : idxs) {
            sub.push_back(std::move(metrics_out[idx]));
            metrics_out[idx].success = false;
        }
        return pack_native_metrics_dict_py(sub, mcfg);
    }

private:
    nb::tuple do_step_impl(
        size_t idx,
        const int64_t* t_us,
        const double* rx,
        const double* ry,
        const double* rh,
        size_t k_len,
        size_t rx_stride,
        size_t ry_stride,
        const double* h_unw_opt,
        nb::object& py_vp) {
        std::string err;
        bool step_ok = false;
        size_t next_step = 0, n_sim = 0, n_obs = 0, n_tl = 0;
        bool done = false;
        NativeEgoState next_ego{};
        const NativeBoxObj* obs_ptr = nullptr;
        const NativeTlEntry* tl_ptr = nullptr;

        {
            nb::gil_scoped_release release;
            step_ok = step_native_external_slot(
                slots[idx], specs[idx], db_vec[idx], *cmap, math_exact,
                t_us, rx, ry, rh, k_len, err, rx_stride, ry_stride, h_unw_opt);
            if (step_ok) {
                (void)get_native_external_slot_view(
                    slots[idx], db_vec[idx], next_step, n_sim, done, next_ego, obs_ptr, n_obs, tl_ptr, n_tl);
            }
        }
        if (!step_ok) {
            return nb::make_tuple(false, nb::str(err.c_str()), true, nb::none(), nb::none(), nb::none());
        }
        if (done) {
            return nb::make_tuple(true, nb::str(""), true, nb::none(), nb::none(), nb::none());
        }
        if (!refresh_ext_py_guards()) {
            throw std::runtime_error("Failed to refresh Python state class guards");
        }

        PyObject* py_ego = make_py_ego_state(next_ego, specs[idx].vehicle, py_vp.ptr(), math_exact, &vp_caches[idx]);
        if (!py_ego) throw nb::python_error();
        PyObject* py_tl = make_py_tl_list(tl_ptr, n_tl, next_ego.time_us);
        if (!py_tl) {
            Py_DECREF(py_ego);
            throw nb::python_error();
        }
        PyObject* py_iter = make_py_iteration(next_ego.time_us, static_cast<int64_t>(next_step));
        if (!py_iter) {
            Py_DECREF(py_ego);
            Py_DECREF(py_tl);
            throw nb::python_error();
        }
        return nb::make_tuple(
            true,
            nb::str(""),
            false,
            nb::steal(py_ego),
            nb::steal(py_tl),
            nb::steal(py_iter));
    }
};

// ---------------------------------------------------------------------------
// Fast guarded C-API EgoState.build_from_rear_axle (10x+ faster for external planners!)
// ---------------------------------------------------------------------------
nb::object build_ego_state_from_rear_axle_py(
    nb::object rear_axle_pose,
    nb::object rear_axle_velocity_2d,
    nb::object rear_axle_acceleration_2d,
    nb::object tire_steering_angle,
    nb::object time_point,
    nb::object vehicle_parameters,
    nb::object is_in_auto_mode,
    nb::object angular_vel,
    nb::object angular_accel,
    nb::object tire_steering_rate,
    bool math_exact) {
    if (!g_ext_py.initialized) {
        if (!ensure_ext_py_cache()) return nb::none();
    } else {
        auto& mut_c = g_ext_py;
        if (!mut_c.g_ego_state.refresh() || !mut_c.g_car_fp.refresh() || !mut_c.g_dyn_car.refresh() ||
            !mut_c.g_se2.refresh() || !mut_c.g_vehicle_params.refresh()) {
            return nb::none();
        }
    }
    const auto& c = g_ext_py;
    if (!c.g_ego_state.fast_ok || !c.g_car_fp.fast_ok || !c.g_dyn_car.fast_ok ||
        !c.g_se2.fast_ok || !c.g_vehicle_params.fast_ok) {
        return nb::none();
    }

    PyObject* ra_obj = rear_axle_pose.ptr();
    PyObject* vp_obj = vehicle_parameters.ptr();
    if (Py_TYPE(ra_obj) != c.g_se2.fast_tp || Py_TYPE(vp_obj) != c.g_vehicle_params.fast_tp) {
        return nb::none();
    }

    // Read StateSE2 slots directly; fall back to Python on non-float scalar types (e.g. Decimal/np.float32).
    PyObject* ox = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(ra_obj) + c.g_se2.slot_offsets[0]);
    PyObject* oy = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(ra_obj) + c.g_se2.slot_offsets[1]);
    PyObject* oh = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(ra_obj) + c.g_se2.slot_offsets[2]);
    if (!ox || !oy || !oh || !PyFloat_CheckExact(ox) || !PyFloat_CheckExact(oy) || !PyFloat_CheckExact(oh)) {
        return nb::none();
    }
    const double rx = PyFloat_AS_DOUBLE(ox);
    const double ry = PyFloat_AS_DOUBLE(oy);
    const double rh = PyFloat_AS_DOUBLE(oh);

    // Read VehicleParameters fields directly from __dict__ (mutation-safe, zero property dispatch).
    PyObject* vp_d = PyObject_GenericGetDict(vp_obj, nullptr);
    if (!vp_d) {
        PyErr_Clear();
        return nb::none();
    }
    PyObject* o_wid = PyDict_GetItem(vp_d, c.s_width);
    PyObject* o_len = PyDict_GetItem(vp_d, c.s_length);
    PyObject* o_hgt = PyDict_GetItem(vp_d, c.s_height);
    PyObject* o_rl = PyDict_GetItem(vp_d, c.s_rear_length);
    if (!o_wid || !o_len || !o_hgt || !o_rl ||
        !PyFloat_CheckExact(o_wid) || !PyFloat_CheckExact(o_len) || !PyFloat_CheckExact(o_rl) ||
        !(PyFloat_CheckExact(o_hgt) || o_hgt == Py_None)) {
        Py_DECREF(vp_d);
        return nb::none();
    }
    const double r = (PyFloat_AS_DOUBLE(o_len) / 2.0) - PyFloat_AS_DOUBLE(o_rl);
    Py_INCREF(o_wid);
    Py_INCREF(o_len);
    Py_INCREF(o_hgt);
    Py_DECREF(vp_d);

    double ch = std::numeric_limits<double>::quiet_NaN();
    double sh = std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(rh)) [[likely]] {
        ch = std::cos(rh);
        sh = std::sin(rh);
    }
    const double cx = rx + r * ch;
    const double cy = ry + r * sh;

    PyObject* center_se2 = make_py_se2(cx, cy, rh);
    if (!center_se2) {
        Py_DECREF(o_wid);
        Py_DECREF(o_len);
        Py_DECREF(o_hgt);
        throw nb::python_error();
    }

    PyObject* cf = c.g_car_fp.alloc_fast();
    int cf_ok = 0;
    if (cf) {
        if (math_exact) {
            cf_ok =
                PyObject_GenericSetAttr(cf, c.s__center, center_se2) == 0 &&
                PyObject_GenericSetAttr(cf, c.s__length, o_len) == 0 &&
                PyObject_GenericSetAttr(cf, c.s__width, o_wid) == 0 &&
                PyObject_GenericSetAttr(cf, c.s__height, o_hgt) == 0 &&
                PyObject_GenericSetAttr(cf, c.s__vehicle_parameters, vp_obj) == 0 &&
                PyObject_GenericSetAttr(cf, c.s__exact_rear_axle, ra_obj) == 0;
        } else {
            // Exact match to fast_car_rear_axle(center, r) in algo_exact mode: cx + (-r)*cos(h)
            const double d_neg = -r;
            const double ra_rt_x = cx + d_neg * ch;
            const double ra_rt_y = cy + d_neg * sh;
            PyObject* ra_rt = nullptr;
            bool owns_ra_rt = false;
            if (std::memcmp(&ra_rt_x, &rx, sizeof(double)) == 0 &&
                std::memcmp(&ra_rt_y, &ry, sizeof(double)) == 0) {
                ra_rt = ra_obj;
            } else {
                ra_rt = make_py_se2(ra_rt_x, ra_rt_y, rh);
                owns_ra_rt = true;
            }
            if (ra_rt) {
                PyObject* cf_d = PyObject_GenericGetDict(cf, nullptr);
                cf_ok =
                    cf_d != nullptr &&
                    PyDict_SetItem(cf_d, c.s__center, center_se2) == 0 &&
                    PyDict_SetItem(cf_d, c.s__length, o_len) == 0 &&
                    PyDict_SetItem(cf_d, c.s__width, o_wid) == 0 &&
                    PyDict_SetItem(cf_d, c.s__height, o_hgt) == 0 &&
                    PyDict_SetItem(cf_d, c.s__vehicle_parameters, vp_obj) == 0 &&
                    PyDict_SetItem(cf_d, c.s__exact_rear_axle, ra_obj) == 0 &&
                    PyDict_SetItem(cf_d, c.s_rear_axle, ra_rt) == 0;
                Py_XDECREF(cf_d);
                if (owns_ra_rt) Py_DECREF(ra_rt);
            }
        }
    }
    Py_DECREF(center_se2);
    Py_DECREF(o_wid);
    Py_DECREF(o_len);
    Py_DECREF(o_hgt);
    if (!cf_ok) {
        Py_XDECREF(cf);
        throw nb::python_error();
    }

    PyObject* o_r = PyFloat_FromDouble(r);
    PyObject* dcs = o_r ? c.g_dyn_car.alloc_fast() : nullptr;
    PyObject* dcs_d = dcs ? PyObject_GenericGetDict(dcs, nullptr) : nullptr;
    int dcs_ok =
        dcs_d != nullptr &&
        PyDict_SetItem(dcs_d, c.s__rear_axle_to_center_dist, o_r) == 0 &&
        PyDict_SetItem(dcs_d, c.s__angular_velocity, angular_vel.ptr()) == 0 &&
        PyDict_SetItem(dcs_d, c.s__angular_acceleration, angular_accel.ptr()) == 0 &&
        PyDict_SetItem(dcs_d, c.s__rear_axle_velocity_2d, rear_axle_velocity_2d.ptr()) == 0 &&
        PyDict_SetItem(dcs_d, c.s__rear_axle_acceleration_2d, rear_axle_acceleration_2d.ptr()) == 0 &&
        PyDict_SetItem(dcs_d, c.s__tire_steering_rate, tire_steering_rate.ptr()) == 0;
    Py_XDECREF(dcs_d);
    Py_XDECREF(o_r);
    if (!dcs_ok) {
        Py_XDECREF(dcs);
        Py_DECREF(cf);
        throw nb::python_error();
    }

    PyObject* ego = c.g_ego_state.alloc_fast();
    PyObject* ego_d = ego ? PyObject_GenericGetDict(ego, nullptr) : nullptr;
    int ego_ok =
        ego_d != nullptr &&
        PyDict_SetItem(ego_d, c.s__car_footprint, cf) == 0 &&
        PyDict_SetItem(ego_d, c.s__tire_steering_angle, tire_steering_angle.ptr()) == 0 &&
        PyDict_SetItem(ego_d, c.s__is_in_auto_mode, is_in_auto_mode.ptr()) == 0 &&
        PyDict_SetItem(ego_d, c.s__time_point, time_point.ptr()) == 0 &&
        PyDict_SetItem(ego_d, c.s__dynamic_car_state, dcs) == 0;
    Py_XDECREF(ego_d);
    Py_DECREF(cf);
    Py_DECREF(dcs);
    if (!ego_ok) {
        Py_XDECREF(ego);
        throw nb::python_error();
    }
    return nb::steal(ego);
}

// ---------------------------------------------------------------------------
// Cross-group GIL-free parallel wave stepper for batched external planners
// Each job tuple: (group, local_idx, t_us, rx_or_lin, ry_or_none, rh, h_unw_or_none, vp)
// ---------------------------------------------------------------------------
struct ScopedPyBufExt {
    Py_buffer view{};
    bool active{false};
    ScopedPyBufExt() = default;
    ScopedPyBufExt(const ScopedPyBufExt&) = delete;
    ScopedPyBufExt& operator=(const ScopedPyBufExt&) = delete;
    ScopedPyBufExt(ScopedPyBufExt&& o) noexcept : view(o.view), active(o.active) {
        o.active = false;
    }
    ~ScopedPyBufExt() {
        if (active) PyBuffer_Release(&view);
    }
    bool acquire(PyObject* obj, int flags) noexcept {
        if (PyObject_GetBuffer(obj, &view, flags) != 0) return false;
        active = true;
        return true;
    }
};

nb::list step_batch_groups_py(nb::list jobs_list, int num_threads) {
    const size_t m = nb::len(jobs_list);
    nb::list out_list;
    if (m == 0) return out_list;
    if (!ensure_ext_py_cache()) {
        throw std::runtime_error("Failed to initialize/refresh external Python class guards");
    }

    struct BatchJob {
        NativeExternalDbGroup* grp{nullptr};
        size_t idx{0};
        const int64_t* t_us{nullptr};
        const double* rx{nullptr};
        const double* ry{nullptr};
        const double* rh{nullptr};
        const double* h_unw{nullptr};
        size_t k_len{0};
        size_t rx_stride{1};
        size_t ry_stride{1};
        PyObject* py_vp{nullptr};

        ScopedPyBufExt b_t;
        ScopedPyBufExt b_x;
        ScopedPyBufExt b_y;
        ScopedPyBufExt b_h;
        ScopedPyBufExt b_hu;

        bool step_ok{false};
        std::string err;
        size_t next_step{0};
        size_t n_sim{0};
        size_t n_obs{0};
        size_t n_tl{0};
        bool done{true};
        NativeEgoState next_ego{};
        const NativeBoxObj* obs_ptr{nullptr};
        const NativeTlEntry* tl_ptr{nullptr};
    };

    std::vector<BatchJob> jobs(m);
    std::unordered_set<uint64_t> seen_slots;
    seen_slots.reserve(m * 2 + 1);

    for (size_t i = 0; i < m; ++i) {
        nb::tuple jt = nb::cast<nb::tuple>(jobs_list[i]);
        if (nb::len(jt) != 8) {
            throw nb::value_error("step_batch_groups_c job must be an 8-tuple");
        }
        auto* grp = nb::cast<NativeExternalDbGroup*>(jt[0]);
        const size_t idx = nb::cast<size_t>(jt[1]);
        if (!grp || !grp->ok || idx >= grp->specs.size()) {
            throw std::out_of_range("Invalid group or scenario index in step_batch_groups_c");
        }
        const uint64_t skey = (reinterpret_cast<uintptr_t>(grp) * 0x9e3779b97f4a7c15ULL) ^ static_cast<uint64_t>(idx);
        if (!seen_slots.insert(skey).second) {
            // Double-check exact collision vs true duplicate
            for (size_t prev = 0; prev < i; ++prev) {
                if (jobs[prev].grp == grp && jobs[prev].idx == idx) {
                    throw nb::value_error("Duplicate (group, idx) slot in step_batch_groups_c");
                }
            }
        }
        auto& job = jobs[i];
        job.grp = grp;
        job.idx = idx;
        job.py_vp = jt[7].ptr();

        PyObject* o_t = jt[2].ptr();
        PyObject* o_x = jt[3].ptr();
        PyObject* o_y = jt[4].ptr();
        PyObject* o_h = jt[5].ptr();
        PyObject* o_hu = jt[6].ptr();

        constexpr int kCContig = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
        auto is_i64_fmt = [](const char* f) noexcept -> bool {
            if (!f) return false;
            if (*f == '@' || *f == '=' || *f == '<') ++f;
            return (*f == 'q' || *f == 'l') && f[1] == '\0';
        };
        auto is_f64_fmt = [](const char* f) noexcept -> bool {
            if (!f) return false;
            if (*f == '@' || *f == '=' || *f == '<') ++f;
            return (*f == 'd') && f[1] == '\0';
        };
        if (!job.b_t.acquire(o_t, kCContig) || job.b_t.view.ndim != 1 ||
            job.b_t.view.itemsize != sizeof(int64_t) || !is_i64_fmt(job.b_t.view.format)) {
            throw nb::value_error("t_us must be 1D C-contiguous int64 array");
        }
        job.k_len = static_cast<size_t>(job.b_t.view.shape[0]);
        job.t_us = static_cast<const int64_t*>(job.b_t.view.buf);

        if (job.k_len > 0) {
            if (!job.b_x.acquire(o_x, kCContig) || job.b_x.view.itemsize != sizeof(double) ||
                !is_f64_fmt(job.b_x.view.format)) {
                throw nb::value_error("rx_or_lin must be C-contiguous float64 array");
            }
            if (!job.b_h.acquire(o_h, kCContig) || job.b_h.view.ndim != 1 ||
                static_cast<size_t>(job.b_h.view.shape[0]) != job.k_len ||
                job.b_h.view.itemsize != sizeof(double) || !is_f64_fmt(job.b_h.view.format)) {
                throw nb::value_error("rh must be 1D C-contiguous float64 array matching t_us");
            }
            job.rh = static_cast<const double*>(job.b_h.view.buf);

            if (o_y == Py_None) {
                if (job.b_x.view.ndim != 2 || static_cast<size_t>(job.b_x.view.shape[0]) != job.k_len ||
                    job.b_x.view.shape[1] < 3) {
                    throw nb::value_error("linear_2d must have shape (K, >=3)");
                }
                const size_t stride = static_cast<size_t>(job.b_x.view.shape[1]);
                const auto* lp = static_cast<const double*>(job.b_x.view.buf);
                job.rx = lp + 1;
                job.ry = lp + 2;
                job.rx_stride = stride;
                job.ry_stride = stride;
            } else {
                if (job.b_x.view.ndim != 1 || static_cast<size_t>(job.b_x.view.shape[0]) != job.k_len) {
                    throw nb::value_error("rx must be 1D float64 array matching t_us");
                }
                if (!job.b_y.acquire(o_y, kCContig) || job.b_y.view.ndim != 1 ||
                    static_cast<size_t>(job.b_y.view.shape[0]) != job.k_len ||
                    job.b_y.view.itemsize != sizeof(double) || !is_f64_fmt(job.b_y.view.format)) {
                    throw nb::value_error("ry must be 1D C-contiguous float64 array matching t_us");
                }
                job.rx = static_cast<const double*>(job.b_x.view.buf);
                job.ry = static_cast<const double*>(job.b_y.view.buf);
                job.rx_stride = 1;
                job.ry_stride = 1;
            }
            if (o_hu != Py_None) {
                if (!job.b_hu.acquire(o_hu, kCContig) || job.b_hu.view.ndim != 1 ||
                    static_cast<size_t>(job.b_hu.view.shape[0]) != job.k_len ||
                    job.b_hu.view.itemsize != sizeof(double) || !is_f64_fmt(job.b_hu.view.format)) {
                    throw nb::value_error("h_unw must be 1D C-contiguous float64 array matching t_us");
                }
                job.h_unw = static_cast<const double*>(job.b_hu.view.buf);
            }
        }
    }

    auto run_one = [&](size_t i) {
        auto& job = jobs[i];
        auto* grp = job.grp;
        const size_t idx = job.idx;
        job.step_ok = step_native_external_slot(
            grp->slots[idx], grp->specs[idx], grp->db_vec[idx], *grp->cmap, grp->math_exact,
            job.t_us, job.rx, job.ry, job.rh, job.k_len, job.err,
            job.rx_stride, job.ry_stride, job.h_unw);
        if (job.step_ok) {
            (void)get_native_external_slot_view(
                grp->slots[idx], grp->db_vec[idx],
                job.next_step, job.n_sim, job.done, job.next_ego,
                job.obs_ptr, job.n_obs, job.tl_ptr, job.n_tl);
        }
    };

    {
        nb::gil_scoped_release release;
        const int n_th = std::min<int>(std::max(1, num_threads), static_cast<int>(m));
        if (n_th <= 1 || m <= 2) {
            for (size_t i = 0; i < m; ++i) run_one(i);
        } else {
            std::atomic<size_t> cursor{0};
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(n_th));
            for (int t = 0; t < n_th; ++t) {
                ths.emplace_back([&]() {
                    while (true) {
                        const size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (i >= m) break;
                        run_one(i);
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
    }

    for (size_t i = 0; i < m; ++i) {
        const auto& job = jobs[i];
        if (!job.step_ok) {
            out_list.append(nb::make_tuple(false, nb::str(job.err.c_str()), true, nb::none(), nb::none(), nb::none()));
            continue;
        }
        if (job.done) {
            out_list.append(nb::make_tuple(true, nb::str(""), true, nb::none(), nb::none(), nb::none()));
            continue;
        }
        auto* grp = job.grp;
        PyObject* py_ego = make_py_ego_state(
            job.next_ego, grp->specs[job.idx].vehicle, job.py_vp, grp->math_exact, &grp->vp_caches[job.idx]);
        if (!py_ego) throw nb::python_error();
        PyObject* py_tl = make_py_tl_list(job.tl_ptr, job.n_tl, job.next_ego.time_us);
        if (!py_tl) {
            Py_DECREF(py_ego);
            throw nb::python_error();
        }
        PyObject* py_iter = make_py_iteration(job.next_ego.time_us, static_cast<int64_t>(job.next_step));
        if (!py_iter) {
            Py_DECREF(py_ego);
            Py_DECREF(py_tl);
            throw nb::python_error();
        }
        out_list.append(
            nb::make_tuple(true, nb::str(""), false, nb::steal(py_ego), nb::steal(py_tl), nb::steal(py_iter)));
    }
    return out_list;
}

nb::dict build_external_py_samples_for_test_py(nb::object py_vp, bool math_exact) {
    if (!ensure_ext_py_cache()) {
        throw std::runtime_error("Failed to initialize/refresh external Python class guards");
    }
    NativeVehicleParams vp{};
    vp.width = 2.297;
    vp.length = 5.176;
    vp.height = 1.777;
    vp.wheel_base = 3.089;
    vp.rear_axle_to_center = 1.449;
    vp.cog_position_from_rear_axle = 1.67;
    vp.front_length = 4.049;
    vp.rear_length = 1.127;

    NativeEgoState e{};
    e.time_us = 1000000;
    e.ra_x = 10.0;
    e.ra_y = 20.0;
    e.ra_h = 0.25;
    e.cx = 10.0 + vp.rear_axle_to_center * std::cos(0.25);
    e.cy = 20.0 + vp.rear_axle_to_center * std::sin(0.25);
    e.vx_ra = 5.0;
    e.vy_ra = 0.1;
    e.ax_ra = 0.5;
    e.ay_ra = -0.1;
    e.tire_sa = 0.05;
    e.tire_sr = 0.01;
    e.ang_vel = 0.02;
    e.ang_acc = 0.0;

    PyObject* py_ego = make_py_ego_state(e, vp, py_vp.ptr(), math_exact);
    if (!py_ego) throw nb::python_error();

    NativeBoxObj objs[2]{};
    objs[0].track_lo = 0x1122334455667788ULL;
    objs[0].track_nbytes = 8;
    objs[0].box_lo = 0x0102030405060708ULL;
    objs[0].box_nbytes = 8;
    objs[0].cx = 30.0;
    objs[0].cy = 40.0;
    objs[0].yaw = 0.5;
    objs[0].width = 2.0;
    objs[0].length = 4.5;
    objs[0].height = 1.6;
    objs[0].vx = 6.0;
    objs[0].vy = 0.2;
    objs[0].ts_us = 1000000;
    objs[0].type = NativeObjType::VEHICLE;
    objs[0].is_agent = true;

    objs[1].track_lo = 0x8877665544332211ULL;
    objs[1].track_nbytes = 8;
    objs[1].box_lo = 0x0807060504030201ULL;
    objs[1].box_nbytes = 8;
    objs[1].cx = 35.0;
    objs[1].cy = 42.0;
    objs[1].yaw = 0.0;
    objs[1].width = 0.6;
    objs[1].length = 0.6;
    objs[1].height = 0.9;
    objs[1].ts_us = 1000000;
    objs[1].type = NativeObjType::TRAFFIC_CONE;
    objs[1].is_agent = false;

    ScenarioTrackIntern intern;
    PyObject* py_tos = make_py_tracked_objects(objs, 2, 1000000, intern, false);
    if (!py_tos) {
        Py_DECREF(py_ego);
        throw nb::python_error();
    }

    NativeTlEntry tl{};
    tl.lc_fid = 12345;
    tl.status = NativeTlStatus::GREEN;
    PyObject* py_tls = make_py_tl_list(&tl, 1, 1000000);
    if (!py_tls) {
        Py_DECREF(py_ego);
        Py_DECREF(py_tos);
        throw nb::python_error();
    }

    PyObject* py_iter = make_py_iteration(1000000, 3);
    if (!py_iter) {
        Py_DECREF(py_ego);
        Py_DECREF(py_tos);
        Py_DECREF(py_tls);
        throw nb::python_error();
    }

    const auto& c = g_ext_py;
    nb::dict flags;
    flags["TimePoint"] = c.g_time_point.fast_ok;
    flags["StateSE2"] = c.g_se2.fast_ok;
    flags["StateVector2D"] = c.g_vec2.fast_ok;
    flags["CarFootprint"] = c.g_car_fp.fast_ok;
    flags["DynamicCarState"] = c.g_dyn_car.fast_ok;
    flags["EgoState"] = c.g_ego_state.fast_ok;
    flags["OrientedBox"] = c.g_box.fast_ok;
    flags["SceneObjectMetadata"] = c.g_meta.fast_ok;
    flags["Agent"] = c.g_agent.fast_ok;
    flags["StaticObject"] = c.g_static.fast_ok;
    flags["TrackedObjects"] = c.g_tracked_objs.fast_ok;
    flags["TrafficLightStatusData"] = c.g_tl_data.fast_ok;
    flags["SimulationIteration"] = c.g_sim_iter.fast_ok;

    nb::dict out;
    out["ego"] = nb::steal(py_ego);
    out["tracked_objects"] = nb::steal(py_tos);
    out["tl_list"] = nb::steal(py_tls);
    out["iteration"] = nb::steal(py_iter);
    out["fast_flags"] = flags;
    return out;
}

void register_native_external_eval(nb::module_& m) {
    m.def(
        "build_ego_state_from_rear_axle_c",
        &build_ego_state_from_rear_axle_py,
        nb::arg("rear_axle_pose"),
        nb::arg("rear_axle_velocity_2d"),
        nb::arg("rear_axle_acceleration_2d"),
        nb::arg("tire_steering_angle"),
        nb::arg("time_point"),
        nb::arg("vehicle_parameters"),
        nb::arg("is_in_auto_mode") = true,
        nb::arg("angular_vel") = 0.0,
        nb::arg("angular_accel") = 0.0,
        nb::arg("tire_steering_rate") = 0.0,
        nb::arg("math_exact") = false,
        "Fast guarded C-API EgoState.build_from_rear_axle constructor (returns None to fall back on subclasses).");

    m.def(
        "step_batch_groups_c",
        &step_batch_groups_py,
        nb::arg("jobs"),
        nb::arg("num_threads") = 1,
        "GIL-free parallel C++20 wave stepper across one or multiple NativeExternalDbGroup slots.");

    m.def(
        "_build_external_py_samples_for_test_c",
        &build_external_py_samples_for_test_py,
        nb::arg("vehicle_params"),
        nb::arg("math_exact") = false,
        "Construct guarded EgoState/TrackedObjects/TrafficLightStatusData/SimulationIteration samples.");

    m.def(
        "preload_native_city_maps_c",
        &preload_native_city_maps_py,
        nb::arg("gpkg_paths"),
        nb::arg("num_threads") = 1,
        nb::arg("preload_features") = false,
        "Preload unique NativeCityMaps (and optionally feature layers) in parallel (joins all threads before returning; fork-safe).");

    nb::class_<NativeExternalDbGroup>(m, "NativeExternalDbGroup")
        .def(
            nb::init<nb::list, nb::dict, bool, int>(),
            nb::arg("specs_list"),
            nb::arg("mcfg_dict"),
            nb::arg("math_exact") = false,
            nb::arg("map_threads") = 1)
        .def_ro("ok", &NativeExternalDbGroup::ok)
        .def_ro("error_msg", &NativeExternalDbGroup::error_msg)
        .def("init_scenario", &NativeExternalDbGroup::init_scenario, nb::arg("idx"), nb::arg("vehicle_params"))
        .def(
            "materialize_tracked_objects",
            &NativeExternalDbGroup::materialize_tracked_objects,
            nb::arg("idx"),
            nb::arg("is_past"),
            nb::arg("frame_idx"))
        .def(
            "extract_agents_features",
            &NativeExternalDbGroup::extract_agents_features,
            nb::arg("idx"),
            nb::arg("ego_f64"),
            nb::arg("timestamps_us"),
            nb::arg("is_past_flags"),
            nb::arg("frame_indices"),
            nb::arg("want_types"),
            nb::arg("generic_mode") = false,
            nb::arg("math_exact") = false)
        .def(
            "extract_raster_agents_quads",
            &NativeExternalDbGroup::extract_raster_agents_quads,
            nb::arg("idx"),
            nb::arg("is_past"),
            nb::arg("frame_idx"),
            nb::arg("ego_ra_x"),
            nb::arg("ego_ra_y"),
            nb::arg("ego_ra_h"),
            nb::arg("xmin"),
            nb::arg("xmax"),
            nb::arg("ymin"),
            nb::arg("ymax"),
            nb::arg("width"),
            nb::arg("height"),
            nb::arg("bit_shift") = 9)
        .def(
            "render_raster",
            &NativeExternalDbGroup::render_raster,
            nb::arg("idx"),
            nb::arg("is_past"),
            nb::arg("frame_idx"),
            nb::arg("gpkg_path"),
            nb::arg("ego_cx"),
            nb::arg("ego_cy"),
            nb::arg("ego_ch"),
            nb::arg("ego_ra_x"),
            nb::arg("ego_ra_y"),
            nb::arg("ego_ra_h"),
            nb::arg("poly_layer_codes"),
            nb::arg("poly_layer_colors"),
            nb::arg("xmin"),
            nb::arg("xmax"),
            nb::arg("ymin"),
            nb::arg("ymax"),
            nb::arg("raster_rows"),
            nb::arg("raster_cols"),
            nb::arg("resolution"),
            nb::arg("baseline_thickness"),
            nb::arg("ego_longitudinal_offset"),
            nb::arg("ego_width_px"),
            nb::arg("ego_front_px"),
            nb::arg("ego_rear_px"))
        .def(
            "step_linear",
            &NativeExternalDbGroup::step_linear,
            nb::arg("idx"),
            nb::arg("t_us"),
            nb::arg("linear_2d"),
            nb::arg("h_raw"),
            nb::arg("h_unw"),
            nb::arg("vehicle_params"))
        .def(
            "step_arrays",
            &NativeExternalDbGroup::step_arrays,
            nb::arg("idx"),
            nb::arg("t_us"),
            nb::arg("rx"),
            nb::arg("ry"),
            nb::arg("rh"),
            nb::arg("vehicle_params"))
        .def(
            "finish_scenario",
            &NativeExternalDbGroup::finish_scenario,
            nb::arg("idx"),
            nb::arg("compute_metrics") = true)
        .def("release_scenario", &NativeExternalDbGroup::release_scenario, nb::arg("idx"))
        .def("pack_metrics", &NativeExternalDbGroup::pack_metrics, nb::arg("indices"));
}

}  // namespace nuplan_fast
