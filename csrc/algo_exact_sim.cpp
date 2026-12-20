// Bit-exact SQLite parser, path/trajectory interpolation, LQR cache, and rollouts.
#include "algo_exact_sim.hpp"
#include "algo_exact_corridor.hpp"
#include "geos_bridge.hpp"

namespace nuplan_fast {

struct SqliteStrings {
    bool ready{false};
    PyObject* s_x{nullptr};
    PyObject* s_y{nullptr};
    PyObject* s_heading{nullptr};
    PyObject* s_ux{nullptr};
    PyObject* s_uy{nullptr};
    PyObject* s_uarray{nullptr};
    PyObject* s_time_us{nullptr};
    PyObject* s_center{nullptr};
    PyObject* s_width{nullptr};
    PyObject* s_length{nullptr};
    PyObject* s_height{nullptr};
    PyObject* s_timestamp_us{nullptr};
    PyObject* s_token{nullptr};
    PyObject* s_track_id{nullptr};
    PyObject* s_track_token{nullptr};
    PyObject* s_category_name{nullptr};
    PyObject* s_initial_time_stamp{nullptr};
    PyObject* s_predictions{nullptr};
    PyObject* s_past_trajectory{nullptr};
    PyObject* s_metadata{nullptr};
    PyObject* s_instance_token{nullptr};
    PyObject* s_tracked_object_type{nullptr};
    PyObject* s_box{nullptr};
    PyObject* s_velocity{nullptr};
    PyObject* s_angular_velocity{nullptr};
    PyObject* s_pub_predictions{nullptr};
    PyObject* s_pub_past_trajectory{nullptr};
    PyObject* s_pub_velocity{nullptr};
    PyObject* f_zero{nullptr};
    PyObject* f_nan{nullptr};
};

SqliteStrings g_sql;

inline void ensure_sqlite_strings() noexcept {
    if (g_sql.ready) {
        return;
    }
    g_sql.s_x = PyUnicode_InternFromString("x");
    g_sql.s_y = PyUnicode_InternFromString("y");
    g_sql.s_heading = PyUnicode_InternFromString("heading");
    g_sql.s_ux = PyUnicode_InternFromString("_x");
    g_sql.s_uy = PyUnicode_InternFromString("_y");
    g_sql.s_uarray = PyUnicode_InternFromString("_array");
    g_sql.s_time_us = PyUnicode_InternFromString("time_us");
    g_sql.s_center = PyUnicode_InternFromString("_center");
    g_sql.s_width = PyUnicode_InternFromString("_width");
    g_sql.s_length = PyUnicode_InternFromString("_length");
    g_sql.s_height = PyUnicode_InternFromString("_height");
    g_sql.s_timestamp_us = PyUnicode_InternFromString("timestamp_us");
    g_sql.s_token = PyUnicode_InternFromString("token");
    g_sql.s_track_id = PyUnicode_InternFromString("track_id");
    g_sql.s_track_token = PyUnicode_InternFromString("track_token");
    g_sql.s_category_name = PyUnicode_InternFromString("category_name");
    g_sql.s_initial_time_stamp = PyUnicode_InternFromString("_initial_time_stamp");
    g_sql.s_predictions = PyUnicode_InternFromString("_predictions");
    g_sql.s_past_trajectory = PyUnicode_InternFromString("_past_trajectory");
    g_sql.s_metadata = PyUnicode_InternFromString("_metadata");
    g_sql.s_instance_token = PyUnicode_InternFromString("instance_token");
    g_sql.s_tracked_object_type = PyUnicode_InternFromString("_tracked_object_type");
    g_sql.s_box = PyUnicode_InternFromString("_box");
    g_sql.s_velocity = PyUnicode_InternFromString("_velocity");
    g_sql.s_angular_velocity = PyUnicode_InternFromString("_angular_velocity");
    g_sql.s_pub_predictions = PyUnicode_InternFromString("predictions");
    g_sql.s_pub_past_trajectory = PyUnicode_InternFromString("past_trajectory");
    g_sql.s_pub_velocity = PyUnicode_InternFromString("velocity");
    g_sql.f_zero = PyFloat_FromDouble(0.0);
    g_sql.f_nan = PyFloat_FromDouble(std::numeric_limits<double>::quiet_NaN());
    g_sql.ready = true;
}

inline PyObject* bytes_to_hex_unicode(PyObject* bytes_obj) noexcept {
    char* raw = nullptr;
    Py_ssize_t len = 0;
    if (PyBytes_AsStringAndSize(bytes_obj, &raw, &len) != 0) {
        return nullptr;
    }
    static constexpr char kHex[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
    };
    if (len <= 32) {
        char buf[64];
        for (Py_ssize_t i = 0; i < len; ++i) {
            const unsigned char b = static_cast<unsigned char>(raw[i]);
            buf[2 * i] = kHex[b >> 4];
            buf[2 * i + 1] = kHex[b & 0x0f];
        }
        return PyUnicode_FromStringAndSize(buf, 2 * len);
    }
    std::vector<char> buf(static_cast<size_t>(2 * len));
    for (Py_ssize_t i = 0; i < len; ++i) {
        const unsigned char b = static_cast<unsigned char>(raw[i]);
        buf[static_cast<size_t>(2 * i)] = kHex[b >> 4];
        buf[static_cast<size_t>(2 * i + 1)] = kHex[b & 0x0f];
    }
    return PyUnicode_FromStringAndSize(buf.data(), 2 * len);
}

// Fast C++ batch construction of Agent / StaticObject from SQLite row tuples.
// Returns a tuple (if return_tuple=True) or list of TrackedObject; returns None if any unknown
// category is encountered so Python can lazily populate cat_map and fall back.
PyObject* py_parse_tracked_objects_batch_c(PyObject* /*self*/, PyObject* args) {
    PyObject* rows_seq = nullptr;
    PyObject* cat_map = nullptr;
    PyObject* allowed_cats = nullptr;  // frozenset or None
    PyObject* hex_cache = nullptr;     // dict[bytes, str]
    PyObject* track_id_fn = nullptr;
    PyObject* cls_agent = nullptr;
    PyObject* cls_static = nullptr;
    PyObject* cls_box = nullptr;
    PyObject* cls_meta = nullptr;
    PyObject* cls_se2 = nullptr;
    PyObject* cls_vec2 = nullptr;
    PyObject* cls_tp = nullptr;
    int return_tuple = 1;
    PyObject* track_to_cat = nullptr;  // optional dict[bytes, str] for 1-table lidar_box 12-tuples
    PyObject* ts_override = nullptr;   // optional int timestamp for 1-table frames

    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOO|pOO",
            &rows_seq, &cat_map, &allowed_cats, &hex_cache, &track_id_fn,
            &cls_agent, &cls_static, &cls_box, &cls_meta, &cls_se2, &cls_vec2, &cls_tp,
            &return_tuple, &track_to_cat, &ts_override)) {
        return nullptr;
    }
    ensure_sqlite_strings();

    const bool use_1tbl = (track_to_cat != nullptr && track_to_cat != Py_None);
    if (use_1tbl && (!PyDict_Check(track_to_cat) || ts_override == nullptr || ts_override == Py_None)) {
        PyErr_SetString(PyExc_TypeError, "track_to_cat must be a dict and ts_override must be provided for 1-table rows");
        return nullptr;
    }

    if (!PyDict_Check(cat_map) || !PyDict_Check(hex_cache) ||
        !PyType_Check(cls_agent) || !PyType_Check(cls_static) || !PyType_Check(cls_box) ||
        !PyType_Check(cls_meta) || !PyType_Check(cls_se2) || !PyType_Check(cls_vec2) || !PyType_Check(cls_tp)) {
        PyErr_SetString(PyExc_TypeError, "Invalid types passed to parse_tracked_objects_batch_c");
        return nullptr;
    }
    const bool filter_cats = (allowed_cats != Py_None);
    if (filter_cats && !PyAnySet_Check(allowed_cats)) {
        PyErr_SetString(PyExc_TypeError, "allowed_cats must be a set/frozenset or None");
        return nullptr;
    }

    PyObject* fast_seq = PySequence_Fast(rows_seq, "rows must be a sequence");
    if (!fast_seq) {
        return nullptr;
    }
    const Py_ssize_t n_rows = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);

    auto* tp_agent = reinterpret_cast<PyTypeObject*>(cls_agent);
    auto* tp_static = reinterpret_cast<PyTypeObject*>(cls_static);
    auto* tp_box = reinterpret_cast<PyTypeObject*>(cls_box);
    auto* tp_meta = reinterpret_cast<PyTypeObject*>(cls_meta);
    auto* tp_se2 = reinterpret_cast<PyTypeObject*>(cls_se2);
    auto* tp_vec2 = reinterpret_cast<PyTypeObject*>(cls_vec2);
    auto* tp_tp = reinterpret_cast<PyTypeObject*>(cls_tp);

    // Fetch public C-API slot descriptors once per batch (including SceneObjectMetadata slots!).
    PyObject* d_se2_x = PyObject_GetAttr(cls_se2, g_sql.s_x);
    PyObject* d_se2_y = PyObject_GetAttr(cls_se2, g_sql.s_y);
    PyObject* d_se2_h = PyObject_GetAttr(cls_se2, g_sql.s_heading);
    PyObject* d_v_x = PyObject_GetAttr(cls_vec2, g_sql.s_ux);
    PyObject* d_v_y = PyObject_GetAttr(cls_vec2, g_sql.s_uy);
    PyObject* d_v_a = PyObject_GetAttr(cls_vec2, g_sql.s_uarray);
    PyObject* d_tp_t = PyObject_GetAttr(cls_tp, g_sql.s_time_us);
    PyObject* d_m_ts = PyObject_GetAttr(cls_meta, g_sql.s_timestamp_us);
    PyObject* d_m_tok = PyObject_GetAttr(cls_meta, g_sql.s_token);
    PyObject* d_m_tid = PyObject_GetAttr(cls_meta, g_sql.s_track_id);
    PyObject* d_m_tt = PyObject_GetAttr(cls_meta, g_sql.s_track_token);
    PyObject* d_m_cat = PyObject_GetAttr(cls_meta, g_sql.s_category_name);
    if (!d_se2_x || !d_se2_y || !d_se2_h || !d_v_x || !d_v_y || !d_v_a || !d_tp_t) {
        Py_XDECREF(d_se2_x); Py_XDECREF(d_se2_y); Py_XDECREF(d_se2_h);
        Py_XDECREF(d_v_x); Py_XDECREF(d_v_y); Py_XDECREF(d_v_a); Py_XDECREF(d_tp_t);
        Py_XDECREF(d_m_ts); Py_XDECREF(d_m_tok); Py_XDECREF(d_m_tid); Py_XDECREF(d_m_tt); Py_XDECREF(d_m_cat);
        Py_DECREF(fast_seq);
        return nullptr;
    }
    const bool meta_has_slots =
        d_m_ts && d_m_tok && d_m_tid && d_m_tt && d_m_cat &&
        Py_TYPE(d_m_ts)->tp_descr_set != nullptr &&
        Py_TYPE(d_m_tok)->tp_descr_set != nullptr &&
        Py_TYPE(d_m_tid)->tp_descr_set != nullptr &&
        Py_TYPE(d_m_tt)->tp_descr_set != nullptr &&
        Py_TYPE(d_m_cat)->tp_descr_set != nullptr;
    if (!meta_has_slots) {
        PyErr_Clear();
    }
    const auto set_se2_x = Py_TYPE(d_se2_x)->tp_descr_set;
    const auto set_se2_y = Py_TYPE(d_se2_y)->tp_descr_set;
    const auto set_se2_h = Py_TYPE(d_se2_h)->tp_descr_set;
    const auto set_v_x = Py_TYPE(d_v_x)->tp_descr_set;
    const auto set_v_y = Py_TYPE(d_v_y)->tp_descr_set;
    const auto set_v_a = Py_TYPE(d_v_a)->tp_descr_set;
    const auto set_tp_t = Py_TYPE(d_tp_t)->tp_descr_set;
    const auto set_m_ts = meta_has_slots ? Py_TYPE(d_m_ts)->tp_descr_set : nullptr;
    const auto set_m_tok = meta_has_slots ? Py_TYPE(d_m_tok)->tp_descr_set : nullptr;
    const auto set_m_tid = meta_has_slots ? Py_TYPE(d_m_tid)->tp_descr_set : nullptr;
    const auto set_m_tt = meta_has_slots ? Py_TYPE(d_m_tt)->tp_descr_set : nullptr;
    const auto set_m_cat = meta_has_slots ? Py_TYPE(d_m_cat)->tp_descr_set : nullptr;

    auto release_descrs = [&]() noexcept {
        Py_DECREF(d_se2_x); Py_DECREF(d_se2_y); Py_DECREF(d_se2_h);
        Py_DECREF(d_v_x); Py_DECREF(d_v_y); Py_DECREF(d_v_a); Py_DECREF(d_tp_t);
        Py_XDECREF(d_m_ts); Py_XDECREF(d_m_tok); Py_XDECREF(d_m_tid); Py_XDECREF(d_m_tt); Py_XDECREF(d_m_cat);
    };

    std::vector<PyObject*> out_objs;
    out_objs.reserve(static_cast<size_t>(n_rows));
    PyObject* cached_tp = nullptr;
    long long cached_ts_val = 0;
    bool has_cached_tp = false;

    auto abort_cleanup = [&]() -> PyObject* {
        Py_XDECREF(cached_tp);
        for (PyObject* o : out_objs) {
            Py_DECREF(o);
        }
        release_descrs();
        Py_DECREF(fast_seq);
        return nullptr;
    };

    if (PyDict_GET_SIZE(hex_cache) > 65536) {
        PyDict_Clear(hex_cache);
    }

    for (Py_ssize_t i = 0; i < n_rows; ++i) {
        PyObject* row = items[i];
        const Py_ssize_t min_cols = use_1tbl ? 11 : 13;
        if (!PyTuple_Check(row) || PyTuple_GET_SIZE(row) < min_cols) {
            PyErr_SetString(PyExc_ValueError, "Each SQLite row must be a tuple of required width");
            return abort_cleanup();
        }
        PyObject* tt_bytes = nullptr;
        PyObject* cat_name = nullptr;
        PyObject* ts = nullptr;
        if (use_1tbl) {
            tt_bytes = PyTuple_GET_ITEM(row, 0);
            cat_name = PyDict_GetItem(track_to_cat, tt_bytes);  // borrowed
            if (cat_name == nullptr) {
                continue;  // dangling FK excluded just like INNER JOIN
            }
            ts = ts_override;
        } else {
            cat_name = PyTuple_GET_ITEM(row, 0);
            tt_bytes = PyTuple_GET_ITEM(row, 11);
            ts = PyTuple_GET_ITEM(row, 12);
        }
        PyObject* info = PyDict_GetItem(cat_map, cat_name);  // borrowed
        if (info == nullptr) {
            Py_XDECREF(cached_tp);
            for (PyObject* o : out_objs) {
                Py_DECREF(o);
            }
            release_descrs();
            Py_DECREF(fast_seq);
            Py_RETURN_NONE;
        }
        // Always register track_token with track_id_fn in exact SQLite row order BEFORE
        // allowed_cats filtering so global incremental track_id matches upstream bit-for-bit.
        // hex_cache stores ONLY immutable (tt_bytes -> tt_hex); track_id is always queried live.
        PyObject* tt_hex = PyDict_GetItem(hex_cache, tt_bytes);  // borrowed str
        if (tt_hex != nullptr) {
            Py_INCREF(tt_hex);
        } else {
            tt_hex = bytes_to_hex_unicode(tt_bytes);
            if (!tt_hex) {
                return abort_cleanup();
            }
            if (PyDict_SetItem(hex_cache, tt_bytes, tt_hex) != 0) {
                Py_DECREF(tt_hex);
                return abort_cleanup();
            }
        }
        PyObject* track_id = PyObject_CallOneArg(track_id_fn, tt_hex);
        if (!track_id) {
            Py_DECREF(tt_hex);
            return abort_cleanup();
        }
        if (filter_cats) {
            const int has_cat = PySet_Contains(allowed_cats, cat_name);
            if (has_cat < 0) {
                Py_DECREF(track_id);
                Py_DECREF(tt_hex);
                return abort_cleanup();
            }
            if (has_cat == 0) {
                Py_DECREF(track_id);
                Py_DECREF(tt_hex);
                continue;
            }
        }
        PyObject* tracked_type = PyTuple_GET_ITEM(info, 0);
        const bool is_agent = PyObject_IsTrue(PyTuple_GET_ITEM(info, 1)) > 0;

        // StateSE2(row[1], row[2], row[4]) via tp_alloc + direct descriptor set
        PyObject* pose = tp_se2->tp_alloc(tp_se2, 0);
        if (!pose) { Py_DECREF(track_id); Py_DECREF(tt_hex); return abort_cleanup(); }
        if (set_se2_x(d_se2_x, pose, PyTuple_GET_ITEM(row, 1)) != 0 ||
            set_se2_y(d_se2_y, pose, PyTuple_GET_ITEM(row, 2)) != 0 ||
            set_se2_h(d_se2_h, pose, PyTuple_GET_ITEM(row, 4)) != 0) {
            Py_DECREF(pose); Py_DECREF(track_id); Py_DECREF(tt_hex);
            return abort_cleanup();
        }

        // OrientedBox via tp_alloc + inline split-table GenericSetAttr (avoids heap PyDictObject + GC pressure)
        PyObject* box = tp_box->tp_alloc(tp_box, 0);
        if (!box) { Py_DECREF(pose); Py_DECREF(track_id); Py_DECREF(tt_hex); return abort_cleanup(); }
        const int box_ok =
            PyObject_GenericSetAttr(box, g_sql.s_center, pose) == 0 &&
            PyObject_GenericSetAttr(box, g_sql.s_width, PyTuple_GET_ITEM(row, 5)) == 0 &&
            PyObject_GenericSetAttr(box, g_sql.s_length, PyTuple_GET_ITEM(row, 6)) == 0 &&
            PyObject_GenericSetAttr(box, g_sql.s_height, PyTuple_GET_ITEM(row, 7)) == 0;
        Py_DECREF(pose);
        if (!box_ok) { Py_DECREF(box); Py_DECREF(track_id); Py_DECREF(tt_hex); return abort_cleanup(); }

        // token hex
        PyObject* tok_hex = bytes_to_hex_unicode(PyTuple_GET_ITEM(row, 10));
        if (!tok_hex) { Py_DECREF(box); Py_DECREF(track_id); Py_DECREF(tt_hex); return abort_cleanup(); }

        // SceneObjectMetadata via tp_alloc + direct C slot descriptors (fallback GenericSetAttr)
        PyObject* meta = tp_meta->tp_alloc(tp_meta, 0);
        if (!meta) {
            Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tok_hex); Py_DECREF(box);
            return abort_cleanup();
        }
        const int meta_ok = meta_has_slots
            ? (set_m_ts(d_m_ts, meta, ts) == 0 &&
               set_m_tok(d_m_tok, meta, tok_hex) == 0 &&
               set_m_tid(d_m_tid, meta, track_id) == 0 &&
               set_m_tt(d_m_tt, meta, tt_hex) == 0 &&
               set_m_cat(d_m_cat, meta, cat_name) == 0)
            : (PyObject_GenericSetAttr(meta, g_sql.s_timestamp_us, ts) == 0 &&
               PyObject_GenericSetAttr(meta, g_sql.s_token, tok_hex) == 0 &&
               PyObject_GenericSetAttr(meta, g_sql.s_track_id, track_id) == 0 &&
               PyObject_GenericSetAttr(meta, g_sql.s_track_token, tt_hex) == 0 &&
               PyObject_GenericSetAttr(meta, g_sql.s_category_name, cat_name) == 0);
        Py_DECREF(track_id);
        Py_DECREF(tt_hex);
        Py_DECREF(tok_hex);
        if (!meta_ok) { Py_DECREF(meta); Py_DECREF(box); return abort_cleanup(); }

        // StateVector2D via tp_alloc + direct descriptor set (_array=None lazy for plain float/int!)
        PyObject* vx_obj = is_agent ? PyTuple_GET_ITEM(row, 8) : g_sql.f_zero;
        PyObject* vy_obj = is_agent ? PyTuple_GET_ITEM(row, 9) : g_sql.f_zero;
        PyObject* vec = nullptr;
        if (is_agent && ((!PyFloat_CheckExact(vx_obj) && !PyLong_CheckExact(vx_obj)) ||
                         (!PyFloat_CheckExact(vy_obj) && !PyLong_CheckExact(vy_obj)))) {
            vec = PyObject_CallFunctionObjArgs(reinterpret_cast<PyObject*>(tp_vec2), vx_obj, vy_obj, nullptr);
            if (!vec) { Py_DECREF(meta); Py_DECREF(box); return abort_cleanup(); }
        } else {
            vec = tp_vec2->tp_alloc(tp_vec2, 0);
            if (!vec) { Py_DECREF(meta); Py_DECREF(box); return abort_cleanup(); }
            if (set_v_x(d_v_x, vec, vx_obj) != 0 ||
                set_v_y(d_v_y, vec, vy_obj) != 0 ||
                set_v_a(d_v_a, vec, Py_None) != 0) {
                Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
                return abort_cleanup();
            }
        }

        if (is_agent) {
            const long long ts_val = PyLong_AsLongLong(ts);
            if (ts_val == -1 && PyErr_Occurred()) {
                Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
                return abort_cleanup();
            }
            PyObject* tp_obj = nullptr;
            if (has_cached_tp && ts_val == cached_ts_val) {
                tp_obj = cached_tp;
                Py_INCREF(tp_obj);
            } else {
                tp_obj = tp_tp->tp_alloc(tp_tp, 0);
                if (!tp_obj) { Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box); return abort_cleanup(); }
                if (set_tp_t(d_tp_t, tp_obj, ts) != 0) {
                    Py_DECREF(tp_obj); Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
                    return abort_cleanup();
                }
                Py_XDECREF(cached_tp);
                cached_tp = tp_obj;
                Py_INCREF(cached_tp);
                cached_ts_val = ts_val;
                has_cached_tp = true;
            }
            PyObject* preds = PyList_New(0);
            if (!preds) {
                Py_DECREF(tp_obj); Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
                return abort_cleanup();
            }
            PyObject* ag = tp_agent->tp_alloc(tp_agent, 0);
            if (!ag) {
                Py_DECREF(preds); Py_DECREF(tp_obj); Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
                return abort_cleanup();
            }
            const int ag_ok =
                PyObject_GenericSetAttr(ag, g_sql.s_initial_time_stamp, tp_obj) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_predictions, preds) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_past_trajectory, Py_None) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_metadata, meta) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_instance_token, Py_None) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_tracked_object_type, tracked_type) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_box, box) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_velocity, vec) == 0 &&
                PyObject_GenericSetAttr(ag, g_sql.s_angular_velocity, g_sql.f_nan) == 0;
            Py_DECREF(preds);
            Py_DECREF(tp_obj);
            Py_DECREF(vec);
            Py_DECREF(meta);
            Py_DECREF(box);
            if (!ag_ok) { Py_DECREF(ag); return abort_cleanup(); }
            out_objs.push_back(ag);
        } else {
            PyObject* sobj = tp_static->tp_alloc(tp_static, 0);
            if (!sobj) { Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box); return abort_cleanup(); }
            const int st_ok =
                PyObject_GenericSetAttr(sobj, g_sql.s_metadata, meta) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_instance_token, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_tracked_object_type, tracked_type) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_box, box) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_pub_predictions, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_pub_past_trajectory, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_sql.s_pub_velocity, vec) == 0;
            Py_DECREF(vec);
            Py_DECREF(meta);
            Py_DECREF(box);
            if (!st_ok) { Py_DECREF(sobj); return abort_cleanup(); }
            out_objs.push_back(sobj);
        }
    }
    Py_XDECREF(cached_tp);
    release_descrs();
    Py_DECREF(fast_seq);

    const Py_ssize_t n_out = static_cast<Py_ssize_t>(out_objs.size());
    if (return_tuple) {
        PyObject* tup = PyTuple_New(n_out);
        if (!tup) {
            for (PyObject* o : out_objs) Py_DECREF(o);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < n_out; ++i) {
            PyTuple_SET_ITEM(tup, i, out_objs[static_cast<size_t>(i)]);
        }
        return tup;
    }
    PyObject* lst = PyList_New(n_out);
    if (!lst) {
        for (PyObject* o : out_objs) Py_DECREF(o);
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < n_out; ++i) {
        PyList_SET_ITEM(lst, i, out_objs[static_cast<size_t>(i)]);
    }
    return lst;
}


// path_interp_pose_c(prog_arr, xy_arr, h_arr, progress) -> (p_val, x_val, y_val, h_val)
PyObject* py_path_interp_pose_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    PyObject* h_obj = nullptr;
    double p = 0.0;
    if (!PyArg_ParseTuple(args, "OOOd", &prog_obj, &xy_obj, &h_obj, &p)) {
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf, h_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !h_buf.acquire(h_obj)) {
        return nullptr;
    }
    const Py_ssize_t n = prog_buf.view.shape[0];
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const auto* hu = static_cast<const double*>(h_buf.view.buf);

    const double* it = std::lower_bound(prog, prog + n, p);
    Py_ssize_t hi = it - prog;
    if (hi < 1) hi = 1;
    else if (hi >= n) hi = n - 1;
    const Py_ssize_t lo = hi - 1;
    const double x_lo = prog[lo];
    const double x_hi = prog[hi];
    const double dx = x_hi - x_lo;
    double p_val = 0.0, x_val = 0.0, y_val = 0.0, h_raw = 0.0;
    if (dx == 0.0) [[unlikely]] {
        p_val = std::numeric_limits<double>::quiet_NaN();
        x_val = std::numeric_limits<double>::quiet_NaN();
        y_val = std::numeric_limits<double>::quiet_NaN();
        h_raw = std::numeric_limits<double>::quiet_NaN();
    } else if (!g_scipy_linear_slope) [[likely]] {
        const double w_hi = (p - x_lo) / dx;
        const double w_lo = (x_hi - p) / dx;
        p_val = w_hi * x_hi + w_lo * x_lo;
        x_val = w_hi * xy[2 * hi] + w_lo * xy[2 * lo];
        y_val = w_hi * xy[2 * hi + 1] + w_lo * xy[2 * lo + 1];
        h_raw = w_hi * hu[hi] + w_lo * hu[lo];
    } else {
        const double dp = p - x_lo;
        p_val = ((x_hi - x_lo) / dx) * dp + x_lo;
        x_val = ((xy[2 * hi] - xy[2 * lo]) / dx) * dp + xy[2 * lo];
        y_val = ((xy[2 * hi + 1] - xy[2 * lo + 1]) / dx) * dp + xy[2 * lo + 1];
        h_raw = ((hu[hi] - hu[lo]) / dx) * dp + hu[lo];
    }
    if (!std::isfinite(h_raw)) [[unlikely]] {
        PyErr_SetString(PyExc_AssertionError, "angle is not finite");
        return nullptr;
    }
    // Match Python `(h_raw + math.pi) % (2.0 * math.pi) - math.pi` exact floor-mod semantics
    const double s = h_raw + kPi;
    double rem = std::fmod(s, kTwoPi);
    if (rem != 0.0 && rem < 0.0) {
        rem += kTwoPi;
    } else if (rem == 0.0) {
        rem = 0.0;  // avoid -0.0
    }
    const double h_val = rem - kPi;
    return Py_BuildValue("(dddd)", p_val, x_val, y_val, h_val);
}


PyObject* py_path_trim_xy_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double start = 0.0;
    double end = 0.0;
    PyObject* alloc_fn = nullptr;
    int exact_math = 0;
    if (!PyArg_ParseTuple(args, "OOddO|p", &prog_obj, &xy_obj, &start, &end, &alloc_fn, &exact_math)) {
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    if (prog_buf.view.ndim != 1 || prog_buf.view.shape[0] < 2 ||
        xy_buf.view.ndim != 2 || xy_buf.view.shape[0] < prog_buf.view.shape[0] || xy_buf.view.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "path_trim_xy_c expects 1D progress[N>=2] and 2D xy[N,2]");
        return nullptr;
    }
    const Py_ssize_t n = prog_buf.view.shape[0];
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);

    const Py_ssize_t trim_front = std::upper_bound(prog, prog + n, start) - prog;
    if (trim_front >= n) {
        PyObject* out = call_alloc_k2(alloc_fn, 2);
        if (!out) return nullptr;
        ScopedBuffer out_buf;
        if (!out_buf.acquire(out, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
            Py_DECREF(out); return nullptr;
        }
        std::memcpy(out_buf.view.buf, xy + 2 * (n - 2), 4 * sizeof(double));
        return out;
    }
    const Py_ssize_t trim_end = (std::lower_bound(prog, prog + n, end) - prog) - 1;
    if (trim_end < 0) {
        PyObject* out = call_alloc_k2(alloc_fn, 2);
        if (!out) return nullptr;
        ScopedBuffer out_buf;
        if (!out_buf.acquire(out, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
            Py_DECREF(out); return nullptr;
        }
        std::memcpy(out_buf.view.buf, xy, 4 * sizeof(double));
        return out;
    }

    double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
    if (exact_math) {
        exact_interp_xy(prog, xy, n, start, sx, sy);
        exact_interp_xy(prog, xy, n, end, ex, ey);
    } else {
        de_boor_interp_xy(prog, xy, n, start, sx, sy);
        de_boor_interp_xy(prog, xy, n, end, ex, ey);
    }
    const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
    const Py_ssize_t k = mid_count + 2;

    PyObject* out = call_alloc_k2(alloc_fn, k);
    if (!out) return nullptr;
    ScopedBuffer out_buf;
    if (!out_buf.acquire(out, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        Py_DECREF(out); return nullptr;
    }
    auto* dst = static_cast<double*>(out_buf.view.buf);
    dst[0] = sx;
    dst[1] = sy;
    if (mid_count > 0) {
        std::memcpy(dst + 2, xy + 2 * trim_front, static_cast<size_t>(mid_count) * 2 * sizeof(double));
    }
    dst[2 * (k - 1)] = ex;
    dst[2 * (k - 1) + 1] = ey;
    return out;
}

// path_trim_up_to_xy_c(prog_arr, xy_arr, progress, alloc_k2_fn[, exact_math]) -> ndarray[K, 2]
PyObject* py_path_trim_up_to_xy_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double progress = 0.0;
    PyObject* alloc_fn = nullptr;
    int exact_math = 0;
    if (!PyArg_ParseTuple(args, "OOdO|p", &prog_obj, &xy_obj, &progress, &alloc_fn, &exact_math)) {
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    if (prog_buf.view.ndim != 1 || prog_buf.view.shape[0] < 2 ||
        xy_buf.view.ndim != 2 || xy_buf.view.shape[0] < prog_buf.view.shape[0] || xy_buf.view.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "path_trim_up_to_xy_c expects 1D progress[N>=2] and 2D xy[N,2]");
        return nullptr;
    }
    const Py_ssize_t n = prog_buf.view.shape[0];
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);

    const Py_ssize_t trim_idx = std::upper_bound(prog, prog + n, progress) - prog;
    if (trim_idx < n) {
        double sx = 0.0, sy = 0.0;
        if (exact_math) {
            exact_interp_xy(prog, xy, n, progress, sx, sy);
        } else {
            de_boor_interp_xy(prog, xy, n, progress, sx, sy);
        }
        const Py_ssize_t tail_count = n - trim_idx;
        const Py_ssize_t k = tail_count + 1;
        PyObject* out = call_alloc_k2(alloc_fn, k);
        if (!out) return nullptr;
        ScopedBuffer out_buf;
        if (!out_buf.acquire(out, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
            Py_DECREF(out); return nullptr;
        }
        auto* dst = static_cast<double*>(out_buf.view.buf);
        dst[0] = sx;
        dst[1] = sy;
        std::memcpy(dst + 2, xy + 2 * trim_idx, static_cast<size_t>(tail_count) * 2 * sizeof(double));
        return out;
    }
    PyObject* out = call_alloc_k2(alloc_fn, 2);
    if (!out) return nullptr;
    ScopedBuffer out_buf;
    if (!out_buf.acquire(out, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        Py_DECREF(out); return nullptr;
    }
    std::memcpy(out_buf.view.buf, xy + 2 * (n - 2), 4 * sizeof(double));
    return out;
}

// Thread-local (via PyCapsule owned by Python threading.local) exact byte-matched LRU cache
// for LQR square float64 pinv matrices (up to 256x256). Values are stored in a caller-owned
// Python list so C++ destructors never touch Python refcounts (100% GIL-safe on thread teardown).
struct LqrPinvSlot {
    uint64_t hash{0};
    Py_ssize_t n{0};
    uint64_t tick{0};
    std::vector<double> data;
};

struct LqrPinvCache {
    static constexpr size_t kCap = 64;
    uint64_t tick{0};
    LqrPinvSlot slots[kCap];
};

static const char* kLqrPinvCacheCapsuleName = "nuplan._fast.lqr_pinv_cache";

void lqr_pinv_cache_destructor(PyObject* cap) {
    auto* cache = static_cast<LqrPinvCache*>(PyCapsule_GetPointer(cap, kLqrPinvCacheCapsuleName));
    delete cache;
}

[[nodiscard]] inline uint64_t hash_f64_bytes(const void* buf, size_t n_u64) noexcept {
    // C++20 strict-aliasing-safe std::bit_cast + std::rotl over std::span<const double>
    const std::span<const double> vals{static_cast<const double*>(buf), n_u64};
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(n_u64) * 0xbf58476d1ce4e5b9ULL);
    uint64_t h1 = 0x94d049bb133111ebULL;
    size_t i = 0;
    for (; i + 4 <= n_u64; i += 4) {
        h0 = std::rotl(h0 ^ std::bit_cast<uint64_t>(vals[i]), 13) * 0xbf58476d1ce4e5b9ULL;
        h1 = std::rotl(h1 ^ std::bit_cast<uint64_t>(vals[i + 1]), 17) * 0x94d049bb133111ebULL;
        h0 = std::rotl(h0 ^ std::bit_cast<uint64_t>(vals[i + 2]), 13) * 0xbf58476d1ce4e5b9ULL;
        h1 = std::rotl(h1 ^ std::bit_cast<uint64_t>(vals[i + 3]), 17) * 0x94d049bb133111ebULL;
    }
    for (; i < n_u64; ++i) {
        h0 = std::rotl(h0 ^ std::bit_cast<uint64_t>(vals[i]), 13) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t h = h0 ^ (h1 * 0x9e3779b97f4a7c15ULL);
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    return h;
}

PyObject* py_lqr_pinv_cache_create_c(PyObject* /*self*/, PyObject* /*args*/) {
    auto* cache = new (std::nothrow) LqrPinvCache();
    if (!cache) {
        return PyErr_NoMemory();
    }
    PyObject* cap = PyCapsule_New(cache, kLqrPinvCacheCapsuleName, lqr_pinv_cache_destructor);
    if (!cap) {
        delete cache;
        return nullptr;
    }
    return cap;
}

PyObject* py_lqr_pinv_cache_get_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* mat_obj = nullptr;
    PyObject* vals_list = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &mat_obj, &vals_list)) {
        return nullptr;
    }
    auto* cache = static_cast<LqrPinvCache*>(PyCapsule_GetPointer(cap, kLqrPinvCacheCapsuleName));
    if (!cache || !PyList_Check(vals_list) || PyList_GET_SIZE(vals_list) < static_cast<Py_ssize_t>(LqrPinvCache::kCap)) {
        PyErr_SetString(PyExc_TypeError, "Invalid cache capsule or vals list");
        return nullptr;
    }
    ScopedBuffer buf;
    if (!buf.acquire(mat_obj)) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (buf.view.ndim != 2 || buf.view.itemsize != sizeof(double)) {
        Py_RETURN_NONE;
    }
    const Py_ssize_t n = buf.view.shape[0];
    if (n <= 0 || n > 256 || buf.view.shape[1] != n) {
        Py_RETURN_NONE;
    }
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t nbytes = count * sizeof(double);
    const uint64_t h = hash_f64_bytes(buf.view.buf, count);
    for (size_t i = 0; i < LqrPinvCache::kCap; ++i) {
        auto& slot = cache->slots[i];
        if (slot.n == n && slot.hash == h &&
            std::memcmp(slot.data.data(), buf.view.buf, nbytes) == 0) {
            slot.tick = ++cache->tick;
            PyObject* val = PyList_GET_ITEM(vals_list, static_cast<Py_ssize_t>(i));
            Py_INCREF(val);
            return val;
        }
    }
    Py_RETURN_NONE;
}

PyObject* py_lqr_pinv_cache_put_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* mat_obj = nullptr;
    PyObject* pinv_obj = nullptr;
    PyObject* vals_list = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &mat_obj, &pinv_obj, &vals_list)) {
        return nullptr;
    }
    auto* cache = static_cast<LqrPinvCache*>(PyCapsule_GetPointer(cap, kLqrPinvCacheCapsuleName));
    if (!cache || !PyList_Check(vals_list) || PyList_GET_SIZE(vals_list) < static_cast<Py_ssize_t>(LqrPinvCache::kCap)) {
        PyErr_SetString(PyExc_TypeError, "Invalid cache capsule or vals list");
        return nullptr;
    }
    ScopedBuffer buf;
    if (!buf.acquire(mat_obj)) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    if (buf.view.ndim != 2 || buf.view.itemsize != sizeof(double)) {
        Py_RETURN_NONE;
    }
    const Py_ssize_t n = buf.view.shape[0];
    if (n <= 0 || n > 256 || buf.view.shape[1] != n) {
        Py_RETURN_NONE;
    }
    const size_t count = static_cast<size_t>(n) * static_cast<size_t>(n);
    const size_t nbytes = count * sizeof(double);
    const uint64_t h = hash_f64_bytes(buf.view.buf, count);

    size_t target = 0;
    uint64_t min_tick = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < LqrPinvCache::kCap; ++i) {
        auto& slot = cache->slots[i];
        if (slot.n == n && slot.hash == h &&
            std::memcmp(slot.data.data(), buf.view.buf, nbytes) == 0) {
            target = i;
            break;
        }
        if (slot.n == 0) {
            target = i;
            break;
        }
        if (slot.tick < min_tick) {
            min_tick = slot.tick;
            target = i;
        }
    }
    auto& slot = cache->slots[target];
    slot.data.resize(count);
    std::memcpy(slot.data.data(), buf.view.buf, nbytes);
    slot.n = n;
    slot.hash = h;
    slot.tick = ++cache->tick;
    Py_INCREF(pinv_obj);
    PyList_SetItem(vals_list, static_cast<Py_ssize_t>(target), pinv_obj);
    Py_RETURN_NONE;
}

// Fast C++20 extraction of EgoState trajectory into (times_us, linear[N,8], headings[N]).
// Optional exact_mode (-1=property, 0=algo_exact, 1=math_exact) and ego_cls (type check) bypass Python @property overhead!
// Returns (times_list, needs_unwrap_bool). When needs_unwrap is False, headings is already bit-exact to np.unwrap.
PyObject* py_init_fast_ego_trajectory_c(PyObject* /*self*/, PyObject* args) {
    PyObject* traj_obj = nullptr;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* headings_obj = nullptr;
    int exact_mode = -1;
    PyObject* ego_cls = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO|iO", &traj_obj, &times_obj, &linear_obj, &headings_obj, &exact_mode, &ego_cls)) {
        return nullptr;
    }
    ensure_interned_strings();
    static PyObject* s_exact_rear_axle = nullptr;
    static PyObject* s_vehicle_parameters = nullptr;
    static PyObject* s_rear_axle_to_center = nullptr;
    if (!s_exact_rear_axle) {
        s_exact_rear_axle = PyUnicode_InternFromString("_exact_rear_axle");
        s_vehicle_parameters = PyUnicode_InternFromString("_vehicle_parameters");
        s_rear_axle_to_center = PyUnicode_InternFromString("rear_axle_to_center");
    }

    PyObject* fast_traj = PySequence_Fast(traj_obj, "trajectory must be a sequence");
    if (!fast_traj) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast_traj);
    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer times_buf, linear_buf, headings_buf;
    if (!times_buf.acquire(times_obj, kWriteFlags) ||
        !linear_buf.acquire(linear_obj, kWriteFlags) ||
        !headings_buf.acquire(headings_obj, kWriteFlags)) {
        Py_DECREF(fast_traj);
        return nullptr;
    }
    auto* times_us = static_cast<int64_t*>(times_buf.view.buf);
    auto* linear = static_cast<double*>(linear_buf.view.buf);
    auto* headings = static_cast<double*>(headings_buf.view.buf);

    PyObject* times_list = PyList_New(n);
    if (!times_list) {
        Py_DECREF(fast_traj);
        return nullptr;
    }
    PyObject** items = PySequence_Fast_ITEMS(fast_traj);
    PyTypeObject* ego_tp = (ego_cls != nullptr && ego_cls != Py_None && PyType_Check(ego_cls))
        ? reinterpret_cast<PyTypeObject*>(ego_cls)
        : nullptr;
    bool needs_unwrap = false;
    double prev_h = 0.0;

    static PyTypeObject* s_tp_tp = nullptr;
    static Py_ssize_t s_tp_off = -1;
    static PyTypeObject* s_se2_tp = nullptr;
    static Py_ssize_t s_se2_ox = -1, s_se2_oy = -1, s_se2_oh = -1;
    static PyTypeObject* s_vec_tp = nullptr;
    static Py_ssize_t s_vec_ox = -1, s_vec_oy = -1;

    auto probe_slot = [](PyTypeObject* tp, PyObject* attr) noexcept -> Py_ssize_t {
#if defined(Py_T_OBJECT_EX)
        PyObject* d = PyObject_GetAttr(reinterpret_cast<PyObject*>(tp), attr);
        if (!d) { PyErr_Clear(); return -1; }
        Py_ssize_t off = -1;
        if (Py_TYPE(d) == &PyMemberDescr_Type) {
            const auto* md = reinterpret_cast<const PyMemberDescrObject*>(d);
            if (md->d_member && md->d_member->type == Py_T_OBJECT_EX && md->d_member->flags == 0 && md->d_member->offset > 0) {
                off = md->d_member->offset;
            }
        }
        Py_DECREF(d);
        return off;
#else
        (void)tp; (void)attr;
        return -1;
#endif
    };
    auto to_f64 = [](PyObject* o, double& out) noexcept -> bool {
        if (PyFloat_CheckExact(o)) [[likely]] {
            out = PyFloat_AS_DOUBLE(o);
            return true;
        }
        out = PyFloat_AsDouble(o);
        return !(out == -1.0 && PyErr_Occurred());
    };
    auto read_se2_fast = [&](PyObject* obj, double& ox, double& oy, double& oh) noexcept -> bool {
        PyTypeObject* tp = Py_TYPE(obj);
        if (s_se2_tp == nullptr) {
            const Py_ssize_t a = probe_slot(tp, g_geos.str_x);
            const Py_ssize_t b = probe_slot(tp, g_geos.str_y);
            const Py_ssize_t c = probe_slot(tp, g_geos.str_heading);
            if (a > 0 && b > 0 && c > 0) { s_se2_tp = tp; s_se2_ox = a; s_se2_oy = b; s_se2_oh = c; }
        }
        if (tp == s_se2_tp && s_se2_tp != nullptr) [[likely]] {
            PyObject* vx = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + s_se2_ox);
            PyObject* vy = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + s_se2_oy);
            PyObject* vh = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + s_se2_oh);
            if (vx && vy && vh) [[likely]] {
                return to_f64(vx, ox) && to_f64(vy, oy) && to_f64(vh, oh);
            }
        }
        PyObject* px = PyObject_GetAttr(obj, g_geos.str_x);
        PyObject* py = px ? PyObject_GetAttr(obj, g_geos.str_y) : nullptr;
        PyObject* ph = py ? PyObject_GetAttr(obj, g_geos.str_heading) : nullptr;
        if (!px || !py || !ph) { Py_XDECREF(px); Py_XDECREF(py); Py_XDECREF(ph); return false; }
        const bool ok = to_f64(px, ox) && to_f64(py, oy) && to_f64(ph, oh);
        Py_DECREF(px); Py_DECREF(py); Py_DECREF(ph);
        return ok;
    };
    auto read_vec_fast = [&](PyObject* obj, double& ox, double& oy) noexcept -> bool {
        PyTypeObject* tp = Py_TYPE(obj);
        if (s_vec_tp == nullptr) {
            const Py_ssize_t a = probe_slot(tp, g_geos.str_ux);
            const Py_ssize_t b = probe_slot(tp, g_geos.str_uy);
            if (a > 0 && b > 0) { s_vec_tp = tp; s_vec_ox = a; s_vec_oy = b; }
        }
        if (tp == s_vec_tp && s_vec_tp != nullptr) [[likely]] {
            PyObject* vx = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + s_vec_ox);
            PyObject* vy = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + s_vec_oy);
            if (vx && vy) [[likely]] {
                return to_f64(vx, ox) && to_f64(vy, oy);
            }
        }
        PyObject* px = PyObject_GetAttr(obj, g_geos.str_ux);
        PyObject* py = px ? PyObject_GetAttr(obj, g_geos.str_uy) : nullptr;
        if (!px || !py) { Py_XDECREF(px); Py_XDECREF(py); return false; }
        const bool ok = to_f64(px, ox) && to_f64(py, oy);
        Py_DECREF(px); Py_DECREF(py);
        return ok;
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* pt = items[i];
        if (ego_tp != nullptr && Py_TYPE(pt) != ego_tp) [[unlikely]] {
            if (PyObject_IsInstance(pt, ego_cls) != 1) {
                Py_DECREF(times_list);
                Py_DECREF(fast_traj);
                if (!PyErr_Occurred()) {
                    PyErr_SetString(PyExc_AssertionError, "All trajectory states must match trajectory[0].__class__");
                }
                return nullptr;
            }
        }
        PyObject* tp = PyObject_GetAttr(pt, g_geos.str_time_point);
        if (!tp) { Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        PyObject* t_obj = nullptr;
        if (s_tp_tp == nullptr) {
            const Py_ssize_t o = probe_slot(Py_TYPE(tp), g_geos.str_time_us);
            if (o > 0) { s_tp_tp = Py_TYPE(tp); s_tp_off = o; }
        }
        if (Py_TYPE(tp) == s_tp_tp && s_tp_tp != nullptr) [[likely]] {
            t_obj = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(tp) + s_tp_off);
            Py_XINCREF(t_obj);
        }
        if (!t_obj) {
            t_obj = PyObject_GetAttr(tp, g_geos.str_time_us);
        }
        Py_DECREF(tp);
        if (!t_obj) { Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        const long long t_us = PyLong_AsLongLong(t_obj);
        if (t_us == -1 && PyErr_Occurred()) { Py_DECREF(t_obj); Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        // Reuse exact PyLong object directly in times_list (zero PyLong_FromLongLong allocation!)
        PyObject* t_py = PyLong_CheckExact(t_obj) ? t_obj : PyLong_FromLongLong(t_us);
        if (t_py != t_obj) {
            Py_DECREF(t_obj);
            if (!t_py) { Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        }
        PyList_SET_ITEM(times_list, i, t_py);

        PyObject* cf = PyObject_GetAttr(pt, g_geos.str_car_footprint);
        if (!cf) { Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        double rx = 0.0, ry = 0.0, rh = 0.0;
        PyObject* ra_owned = nullptr;
        PyObject* ra_borrowed = nullptr;
        bool got_ra_direct = false;

        if (exact_mode == 0) {
            PyObject** dptr = _PyObject_GetDictPtr(cf);
            if (dptr != nullptr && *dptr != nullptr && PyDict_CheckExact(*dptr)) [[likely]] {
                ra_borrowed = PyDict_GetItem(*dptr, g_geos.str_rear_axle);
            }
            if (ra_borrowed == nullptr) {
                PyObject* center = nullptr;
                PyObject* vp = nullptr;
#if PY_VERSION_HEX >= 0x030D0000
                if (PyObject_GetOptionalAttr(cf, g_geos.str_center, &center) == 1 &&
                    PyObject_GetOptionalAttr(cf, s_vehicle_parameters, &vp) == 1) {
#else
                center = PyObject_GetAttr(cf, g_geos.str_center);
                vp = center ? PyObject_GetAttr(cf, s_vehicle_parameters) : nullptr;
                if (center && vp) {
#endif
                    PyObject* or_obj = PyObject_GetAttr(vp, s_rear_axle_to_center);
                    double r = 0.0, cx = 0.0, cy = 0.0, ch = 0.0;
                    if (or_obj && to_f64(or_obj, r) && read_se2_fast(center, cx, cy, ch)) {
                        const double neg_r = -r;
                        rx = cx + neg_r * std::cos(ch);
                        ry = cy + neg_r * std::sin(ch);
                        rh = ch;
                        got_ra_direct = true;
                    } else {
                        PyErr_Clear();
                    }
                    Py_XDECREF(or_obj);
                } else {
                    PyErr_Clear();
                }
                Py_XDECREF(center);
                Py_XDECREF(vp);
            }
        } else if (exact_mode == 1) {
#if PY_VERSION_HEX >= 0x030D0000
            if (PyObject_GetOptionalAttr(cf, s_exact_rear_axle, &ra_owned) < 0) {
                PyErr_Clear();
                ra_owned = nullptr;
            }
#else
            PyObject** dptr = _PyObject_GetDictPtr(cf);
            if (dptr != nullptr && *dptr != nullptr && PyDict_CheckExact(*dptr)) {
                ra_borrowed = PyDict_GetItem(*dptr, s_exact_rear_axle);
            }
#endif
        }

        if (!got_ra_direct) {
            PyObject* ra = ra_borrowed ? ra_borrowed : ra_owned;
            if (ra == nullptr) {
                ra_owned = PyObject_GetAttr(cf, g_geos.str_rear_axle);
                if (!ra_owned) { Py_DECREF(cf); Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
                ra = ra_owned;
            }
            const bool ok_ra = read_se2_fast(ra, rx, ry, rh);
            Py_XDECREF(ra_owned);
            if (!ok_ra) {
                Py_DECREF(cf); Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr;
            }
        } else {
            Py_XDECREF(ra_owned);
        }
        Py_DECREF(cf);

        PyObject* dyn = PyObject_GetAttr(pt, g_geos.str_dynamic_car_state);
        if (!dyn) { Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr; }
        PyObject* rv = PyObject_GetAttr(dyn, g_geos.str_rear_axle_velocity_2d);
        PyObject* racc = PyObject_GetAttr(dyn, g_geos.str_rear_axle_acceleration_2d);
        Py_DECREF(dyn);
        if (!rv || !racc) {
            Py_XDECREF(rv); Py_XDECREF(racc);
            Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr;
        }
        double vx = 0.0, vy = 0.0, ax = 0.0, ay = 0.0, tsa = 0.0;
        const bool ok_va = read_vec_fast(rv, vx, vy) && read_vec_fast(racc, ax, ay);
        Py_DECREF(rv); Py_DECREF(racc);
        if (!ok_va) {
            Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr;
        }
        PyObject* otsa = PyObject_GetAttr(pt, g_geos.str_tire_steering_angle);
        if (!otsa || !to_f64(otsa, tsa)) {
            Py_XDECREF(otsa);
            Py_DECREF(times_list); Py_DECREF(fast_traj); return nullptr;
        }
        Py_DECREF(otsa);

        times_us[i] = static_cast<int64_t>(t_us);

        double* row = linear + 8 * i;
        row[0] = static_cast<double>(t_us);
        row[1] = rx;
        row[2] = ry;
        row[3] = vx;
        row[4] = vy;
        row[5] = ax;
        row[6] = ay;
        row[7] = tsa;
        headings[i] = rh;
        if (i > 0 && !(std::fabs(rh - prev_h) < kPi)) {
            needs_unwrap = true;
        }
        prev_h = rh;
    }
    Py_DECREF(fast_traj);
    if (!needs_unwrap) {
        // Match np.unwrap: out[1:] = p[1:] + 0.0 (normalizes -0.0 to +0.0 on indices >= 1).
        for (Py_ssize_t i = 1; i < n; ++i) {
            headings[i] = headings[i] + 0.0;
        }
    }
    PyObject* res = Py_BuildValue("(OO)", times_list, needs_unwrap ? Py_True : Py_False);
    Py_DECREF(times_list);
    return res;
}


// End-to-end straight-line SimplePlanner rollout (steering_angle == 0.0, constant heading h).
// Fills times_us[N], linear[N, 8], headings[N], centers[N, 2] and returns times_list.
PyObject* py_simple_planner_rollout_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t n_steps = 0;
    long long t_us = 0, dt_us = 0;
    double dt_s = 0.0;
    double rx = 0.0, ry = 0.0, h = 0.0;
    double vx = 0.0, vy = 0.0, spd0 = 0.0;
    double ax = 0.0, ay = 0.0;
    double max_vel = 0.0, accel_tc = 0.0, r = 0.0;
    double np_ch = 0.0, np_sh = 0.0, m_ch = 0.0, m_sh = 0.0;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* headings_obj = nullptr;
    PyObject* centers_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "nLLddddddddddddddddOOOO",
            &n_steps, &t_us, &dt_us, &dt_s,
            &rx, &ry, &h, &vx, &vy, &spd0, &ax, &ay,
            &max_vel, &accel_tc, &r, &np_ch, &np_sh, &m_ch, &m_sh,
            &times_obj, &linear_obj, &headings_obj, &centers_obj)) {
        return nullptr;
    }

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer times_buf, linear_buf, headings_buf, centers_buf;
    if (!times_buf.acquire(times_obj, kWriteFlags) ||
        !linear_buf.acquire(linear_obj, kWriteFlags) ||
        !headings_buf.acquire(headings_obj, kWriteFlags) ||
        !centers_buf.acquire(centers_obj, kWriteFlags)) {
        return nullptr;
    }

    auto* times_us = static_cast<int64_t*>(times_buf.view.buf);
    auto* linear = static_cast<double*>(linear_buf.view.buf);
    auto* headings = static_cast<double*>(headings_buf.view.buf);
    auto* centers = static_cast<double*>(centers_buf.view.buf);

    const Py_ssize_t n_total = n_steps + 1;
    PyObject* times_list = PyList_New(n_total);
    if (!times_list) {
        return nullptr;
    }

    // Index 0: unmodified initial state
    times_us[0] = static_cast<int64_t>(t_us);
    PyObject* t0_py = PyLong_FromLongLong(t_us);
    if (!t0_py) { Py_DECREF(times_list); return nullptr; }
    PyList_SET_ITEM(times_list, 0, t0_py);
    linear[0] = static_cast<double>(t_us);
    linear[1] = rx;
    linear[2] = ry;
    linear[3] = vx;
    linear[4] = vy;
    linear[5] = ax;
    linear[6] = ay;
    linear[7] = 0.0;
    headings[0] = h;
    centers[0] = rx + r * m_ch;
    centers[1] = ry + r * m_sh;

    const double neg_r = -r;
    const double alpha = dt_s / (dt_s + accel_tc);
    const double h_out = h + 0.0;

    for (Py_ssize_t s = 1; s <= n_steps; ++s) {
        const double spd = (s == 1) ? spd0 : std::fabs(vx);
        if (spd > max_vel) {
            ax = max_vel - spd;
        }
        const double upd_ax = alpha * (ax - ax) + ax;
        // Match EgoStateDot.build_from_rear_axle -> rear_axle (+r / -r at yaw_dot=0) rounding.
        const double x_dot = (vx * np_ch + r) + neg_r;
        const double y_dot = (vx * np_sh + 0.0) + (-0.0);
        const double next_x = rx + x_dot * dt_s;
        const double next_y = ry + y_dot * dt_s;
        const double next_vx = vx + upd_ax * dt_s;

        const double cx = next_x + r * m_ch;
        const double cy = next_y + r * m_sh;
        rx = cx + neg_r * m_ch;
        ry = cy + neg_r * m_sh;
        vx = next_vx;
        ax = upd_ax;
        t_us += dt_us;

        times_us[s] = static_cast<int64_t>(t_us);
        PyObject* ts_py = PyLong_FromLongLong(t_us);
        if (!ts_py) { Py_DECREF(times_list); return nullptr; }
        PyList_SET_ITEM(times_list, s, ts_py);

        double* row = linear + 8 * s;
        row[0] = static_cast<double>(t_us);
        row[1] = rx;
        row[2] = ry;
        row[3] = vx;
        row[4] = 0.0;
        row[5] = upd_ax;
        row[6] = 0.0;
        row[7] = 0.0;
        headings[s] = h_out;
        centers[2 * s] = cx;
        centers[2 * s + 1] = cy;
    }
    return times_list;
}

// End-to-end C++20 AbstractIDMPlanner._get_planned_trajectory rollout.
// Returns (times_list, needs_unwrap_bool, total_lazy_delta), or ("TIE", total_lazy_delta) on exact distance tie.
PyObject* py_idm_planner_rollout_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    PyObject* hu_obj = nullptr;
    double lo = 0.0, hi = 0.0, p = 0.0, v = 0.0;
    long long t_us = 0, dt_us = 0;
    double dt_s = 0.0, horizon = 0.0;
    double tv = 0.0, mg = 0.0, ht = 0.0, amax = 0.0, dmax = 0.0;
    double ego_cx0 = 0.0, ego_cy0 = 0.0, ego_h0 = 0.0, ego_w = 0.0, ego_l = 0.0, r = 0.0;
    Py_ssize_t n_samples = 0, occ_n = 0;
    PyObject* ego_token_obj = nullptr;
    PyObject* red_light_tok_obj = nullptr;
    PyObject* occ_state = nullptr;
    PyObject* unique_obs_dict = nullptr;
    PyObject* cls_agent = nullptr;
    PyObject* np_hypot_fn = nullptr;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* headings_obj = nullptr;
    PyObject* centers_obj = nullptr;
    double eps = 0.005;

    if (!PyArg_ParseTuple(
            args, "OOOddddLLdddddddddddddnnOOOOOOOOOO|d",
            &prog_obj, &xy_obj, &hu_obj,
            &lo, &hi, &p, &v, &t_us, &dt_us, &dt_s, &horizon,
            &tv, &mg, &ht, &amax, &dmax,
            &ego_cx0, &ego_cy0, &ego_h0, &ego_w, &ego_l, &r,
            &n_samples, &occ_n,
            &ego_token_obj, &red_light_tok_obj, &occ_state, &unique_obs_dict, &cls_agent, &np_hypot_fn,
            &times_obj, &linear_obj, &headings_obj, &centers_obj, &eps)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS bridge unavailable");
        return nullptr;
    }
    if (!PyTuple_Check(occ_state) || PyTuple_GET_SIZE(occ_state) != 14 ||
        !PyDict_Check(unique_obs_dict) || !PyType_Check(cls_agent)) {
        PyErr_SetString(PyExc_TypeError, "Invalid container types for idm_planner_rollout_c");
        return nullptr;
    }

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer prog_buf, xy_buf, hu_buf;
    ScopedBuffer aabbs_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf;
    ScopedBuffer times_buf, linear_buf, headings_buf, centers_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !hu_buf.acquire(hu_obj) ||
        !aabbs_buf.acquire(PyTuple_GET_ITEM(occ_state, 0)) ||
        !kinds_buf.acquire(PyTuple_GET_ITEM(occ_state, 1)) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(occ_state, 2)) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(occ_state, 3)) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(occ_state, 4)) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(occ_state, 5)) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(occ_state, 6)) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(occ_state, 7)) ||
        !times_buf.acquire(times_obj, kWriteFlags) ||
        !linear_buf.acquire(linear_obj, kWriteFlags) ||
        !headings_buf.acquire(headings_obj, kWriteFlags) ||
        !centers_buf.acquire(centers_obj, kWriteFlags)) {
        return nullptr;
    }

    const Py_ssize_t pn = prog_buf.view.shape[0];
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const auto* hu = static_cast<const double*>(hu_buf.view.buf);

    const auto* aabbs = static_cast<const double*>(aabbs_buf.view.buf);
    const auto* kinds = static_cast<const uint8_t*>(kinds_buf.view.buf);
    const auto* cx_arr = static_cast<const double*>(cx_buf.view.buf);
    const auto* cy_arr = static_cast<const double*>(cy_buf.view.buf);
    const auto* hx_arr = static_cast<const double*>(hx_buf.view.buf);
    const auto* hy_arr = static_cast<const double*>(hy_buf.view.buf);
    const auto* ux_arr = static_cast<const double*>(ux_buf.view.buf);
    const auto* uy_arr = static_cast<const double*>(uy_buf.view.buf);
    PyObject* ids_list = PyTuple_GET_ITEM(occ_state, 10);
    PyObject* geoms_list = PyTuple_GET_ITEM(occ_state, 11);
    PyObject* lazy_spec_list = PyTuple_GET_ITEM(occ_state, 12);
    PyObject* geom_map_dict = PyTuple_GET_ITEM(occ_state, 13);

    auto* times_us = static_cast<int64_t*>(times_buf.view.buf);
    auto* linear = static_cast<double*>(linear_buf.view.buf);
    auto* headings = static_cast<double*>(headings_buf.view.buf);
    auto* centers = static_cast<double*>(centers_buf.view.buf);
    auto* tp_agent = reinterpret_cast<PyTypeObject*>(cls_agent);

    const Py_ssize_t n_total = n_samples + 1;
    PyObject* times_list = PyList_New(n_total);
    if (!times_list) {
        return nullptr;
    }

    const double q_hw = ego_w / 2.0;
    const double neg_r = -r;
    const double free_lr = ego_l / 2.0;
    const double max_lookahead = std::fabs(tv) * horizon;

    auto idm_euler_step_checked = [](
        double p_in, double v_in, double lead_d, double lead_v, double lead_lr,
        double tv_in, double mg_in, double ht_in, double amax_in, double dmax_in, double dt_in,
        double& out_p, double& out_v) noexcept -> bool {
        const double ad = amax_in * dmax_in;
        if (ad < 0.0) [[unlikely]] {
            PyErr_SetString(PyExc_ValueError, "math domain error");
            return false;
        }
        const double two_sqrt = 2.0 * std::sqrt(ad);
        if (two_sqrt == 0.0) [[unlikely]] {
            PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
            return false;
        }
        const double s_star = mg_in + v_in * ht_in + (v_in * (v_in - lead_v)) / two_sqrt;
        const double s_alpha_raw = lead_d - 0.0 - lead_lr;
        const double s_alpha = (mg_in > s_alpha_raw) ? mg_in : s_alpha_raw;
        if (tv_in == 0.0 || s_alpha == 0.0) [[unlikely]] {
            PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
            return false;
        }
        const double r_v = v_in / tv_in;
        const double p4 = pow_exact(r_v, 4.0);
        if (std::isfinite(r_v) && std::isinf(p4)) [[unlikely]] {
            PyErr_SetString(PyExc_OverflowError, "(34, 'Numerical result out of range')");
            return false;
        }
        const double r_s = s_star / s_alpha;
        const double p2 = pow_exact(r_s, 2.0);
        if (std::isfinite(r_s) && std::isinf(p2)) [[unlikely]] {
            PyErr_SetString(PyExc_OverflowError, "(34, 'Numerical result out of range')");
            return false;
        }
        const double v_dot = amax_in * (1.0 - p4 - p2);
        out_p = p_in + (0.0 + dt_in * v_in);
        const double v_lo = (v_dot > -dmax_in) ? v_dot : -dmax_in;
        const double v_clamped = (amax_in < v_lo) ? amax_in : v_lo;
        const double nv = v_in + dt_in * v_clamped;
        out_v = (0.0 > nv) ? 0.0 : nv;
        return true;
    };

    auto clamp_p = [&](double val) noexcept {
        return !(val > lo) ? lo : (val > hi ? hi : val);
    };

    // Index 0: projected_ego_state = _idm_state_to_ego_state(ego_idm_state, current_time_point, vp)
    double nx = 0.0, ny = 0.0, nh = 0.0;
    if (!de_boor_interp_pose_raw(prog, xy, hu, pn, clamp_p(p), nx, ny, nh)) [[unlikely]] {
        Py_DECREF(times_list);
        PyErr_SetString(PyExc_AssertionError, "angle is not finite");
        return nullptr;
    }
    times_us[0] = static_cast<int64_t>(t_us);
    PyObject* t0_py = PyLong_FromLongLong(t_us);
    if (!t0_py) { Py_DECREF(times_list); return nullptr; }
    PyList_SET_ITEM(times_list, 0, t0_py);
    linear[0] = static_cast<double>(t_us);
    linear[1] = nx + neg_r * std::cos(nh);
    linear[2] = ny + neg_r * std::sin(nh);
    linear[3] = v + (-0.0);
    linear[4] = 0.0;
    linear[5] = 0.0;
    linear[6] = 0.0;
    linear[7] = 0.0;
    headings[0] = nh;
    centers[0] = nx;
    centers[1] = ny;

    bool needs_unwrap = false;
    double prev_h_stored = nh;
    double cur_ego_cx = ego_cx0;
    double cur_ego_cy = ego_cy0;
    double cur_ego_h = ego_h0;
    Py_ssize_t total_lazy_delta = 0;

    thread_local std::vector<double> tl_q_pts;

    for (Py_ssize_t s = 0; s < n_samples; ++s) {
        double lead_d = 0.0;
        double lead_v = 0.0;
        double lead_lr = 0.0;

        if (occ_n > 0) {
            const double start_p = clamp_p(p);
            const double end_p = clamp_p(p + max_lookahead);
            Py_ssize_t m = 0;
            const double* q_pts = slice_path_range_tl(prog, xy, pn, start_p, end_p, tl_q_pts, m);
            const PlannerQueryRaw qres = planner_corridor_query_raw(
                q_pts, m, q_hw, cur_ego_cx, cur_ego_cy, cur_ego_h, ego_w, ego_l, occ_n,
                aabbs, kinds, cx_arr, cy_arr, hx_arr, hy_arr, ux_arr, uy_arr,
                ego_token_obj, ids_list, geoms_list, lazy_spec_list, geom_map_dict, eps);
            total_lazy_delta += qres.lazy_delta;
            if (qres.kind == PlannerQueryRaw::kError) {
                Py_DECREF(times_list);
                return nullptr;
            }
            if (qres.kind == PlannerQueryRaw::kTie) {
                Py_DECREF(times_list);
                return Py_BuildValue("(On)", g_geos.str_tie_tag, total_lazy_delta);
            }
            if (qres.kind == PlannerQueryRaw::kHit) {
                lead_d = qres.dist;
                lead_lr = 0.0;
                const int is_rl = PyUnicode_Contains(qres.gid, red_light_tok_obj);
                if (is_rl < 0) { Py_DECREF(times_list); return nullptr; }
                if (is_rl) {
                    lead_v = 0.0;
                } else {
                    PyObject* ag = PyDict_GetItem(unique_obs_dict, qres.gid);  // borrowed
                    if (!ag) {
                        Py_DECREF(times_list);
                        PyErr_SetObject(PyExc_KeyError, qres.gid);
                        return nullptr;
                    }
                    if (PyObject_TypeCheck(ag, tp_agent)) {
                        PyObject* vel_obj = PyObject_GetAttr(ag, g_geos.str_velocity);
                        if (!vel_obj) { Py_DECREF(times_list); return nullptr; }
                        PyObject* ovx = PyObject_GetAttr(vel_obj, g_geos.str_ux);
                        PyObject* ovy = PyObject_GetAttr(vel_obj, g_geos.str_uy);
                        Py_DECREF(vel_obj);
                        if (!ovx || !ovy) {
                            Py_XDECREF(ovx); Py_XDECREF(ovy);
                            Py_DECREF(times_list);
                            return nullptr;
                        }
                        const double avx = PyFloat_AsDouble(ovx);
                        const double avy = PyFloat_AsDouble(ovy);
                        double long_v = 0.0;
                        if (avy == 0.0) {
                            long_v = std::fabs(avx);
                            Py_DECREF(ovx);
                            Py_DECREF(ovy);
                        } else {
                            PyObject* mag = PyObject_CallFunctionObjArgs(np_hypot_fn, ovx, ovy, nullptr);
                            Py_DECREF(ovx);
                            Py_DECREF(ovy);
                            if (!mag) { Py_DECREF(times_list); return nullptr; }
                            long_v = PyFloat_AsDouble(mag);
                            Py_DECREF(mag);
                        }
                        PyObject* abox = PyObject_GetAttr(ag, g_geos.str_box);
                        if (!abox) { Py_DECREF(times_list); return nullptr; }
                        PyObject* acen = PyObject_GetAttr(abox, g_geos.str_center);
                        Py_DECREF(abox);
                        if (!acen) { Py_DECREF(times_list); return nullptr; }
                        PyObject* ah_obj = PyObject_GetAttr(acen, g_geos.str_heading);
                        Py_DECREF(acen);
                        if (!ah_obj) { Py_DECREF(times_list); return nullptr; }
                        const double ag_h = PyFloat_AsDouble(ah_obj);
                        Py_DECREF(ah_obj);
                        if (PyErr_Occurred()) { Py_DECREF(times_list); return nullptr; }
                        if (!std::isfinite(ag_h - cur_ego_h)) [[unlikely]] {
                            Py_DECREF(times_list);
                            PyErr_SetString(PyExc_AssertionError, "angle is not finite");
                            return nullptr;
                        }
                        const double rel_h = principal_value_f64(ag_h - cur_ego_h);
                        lead_v = std::cos(rel_h) * long_v + 0.0;
                    } else {
                        lead_v = 0.0;
                    }
                }
            } else {
                lead_d = hi - p;
                lead_v = 0.0;
                lead_lr = free_lr;
            }
        } else {
            lead_d = hi - p;
            lead_v = 0.0;
            lead_lr = free_lr;
        }

        // Exact forward-Euler IDM propagation matching Python max()/min() NaN & exception semantics
        if (!idm_euler_step_checked(p, v, lead_d, lead_v, lead_lr, tv, mg, ht, amax, dmax, dt_s, p, v)) [[unlikely]] {
            Py_DECREF(times_list);
            return nullptr;
        }

        t_us += dt_us;
        if (!de_boor_interp_pose_raw(prog, xy, hu, pn, clamp_p(p), nx, ny, nh)) [[unlikely]] {
            Py_DECREF(times_list);
            PyErr_SetString(PyExc_AssertionError, "angle is not finite");
            return nullptr;
        }

        const Py_ssize_t out_idx = s + 1;
        times_us[out_idx] = static_cast<int64_t>(t_us);
        PyObject* ts_py = PyLong_FromLongLong(t_us);
        if (!ts_py) { Py_DECREF(times_list); return nullptr; }
        PyList_SET_ITEM(times_list, out_idx, ts_py);

        double* row = linear + 8 * out_idx;
        row[0] = static_cast<double>(t_us);
        row[1] = nx + neg_r * std::cos(nh);
        row[2] = ny + neg_r * std::sin(nh);
        row[3] = v + (-0.0);
        row[4] = 0.0;
        row[5] = 0.0;
        row[6] = 0.0;
        row[7] = 0.0;
        headings[out_idx] = nh;
        centers[2 * out_idx] = nx;
        centers[2 * out_idx + 1] = ny;

        if (!(std::fabs(nh - prev_h_stored) < kPi)) {
            needs_unwrap = true;
        }
        prev_h_stored = nh;
        cur_ego_cx = nx;
        cur_ego_cy = ny;
        cur_ego_h = nh;
    }

    if (!needs_unwrap) {
        for (Py_ssize_t i = 1; i < n_total; ++i) {
            headings[i] = headings[i] + 0.0;
        }
    }
    PyObject* res = Py_BuildValue("(OOn)", times_list, needs_unwrap ? Py_True : Py_False, total_lazy_delta);
    Py_DECREF(times_list);
    return res;
}

// Fused C++20 IDM agent propagation + Agent construction + projected footprint trim + occupancy upsert.
// occ_upsert_tuple = (id_to_slot, geoms, lazy_spec, polylines, geom_map, bounds, kinds, cx, cy, hx, hy, ux, uy, r_box, entry_hw)
// agent_static_tuple = (initial_ts, metadata, tracked_type)
// cls_tuple = (Agent, OrientedBox, StateSE2, StateVector2D, alloc_k2_fn)
// Returns None if agent_token is not yet in id_to_slot (caller falls back to allocate slot);
// otherwise returns (new_p, new_v, px, py, ph, ag, spec_key, spec_val, lazy_delta).
PyObject* py_idm_post_step_upsert_c(PyObject* /*self*/, PyObject* args) {
    PyObject* agent_token = nullptr;
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    PyObject* hu_obj = nullptr;
    double p_cur = 0.0, v_cur = 0.0, lo = 0.0, hi = 0.0;
    double tv = 0.0, mg = 0.0, ht = 0.0, amax = 0.0, dmax = 0.0;
    double lead_d = 0.0, lead_v = 0.0, lead_lr = 0.0, tspan = 0.0;
    double fast_w = 0.0, fast_l = 0.0, fast_h = 0.0;
    long long path_ver = 0;
    PyObject* prev_spec_key = nullptr;
    PyObject* prev_spec_val = nullptr;
    PyObject* prev_fp_key = nullptr;
    PyObject* prev_fp_val = nullptr;
    PyObject* agent_static_tuple = nullptr;
    PyObject* cls_tuple = nullptr;
    PyObject* occ_upsert_tuple = nullptr;
    double eps = 0.02;

    if (!PyArg_ParseTuple(
            args, "OOOOddddddddddddddddLOOOOOOO|d",
            &agent_token, &prog_obj, &xy_obj, &hu_obj,
            &p_cur, &v_cur, &lo, &hi,
            &tv, &mg, &ht, &amax, &dmax,
            &lead_d, &lead_v, &lead_lr, &tspan,
            &fast_w, &fast_l, &fast_h, &path_ver,
            &prev_spec_key, &prev_spec_val, &prev_fp_key, &prev_fp_val,
            &agent_static_tuple, &cls_tuple, &occ_upsert_tuple, &eps)) {
        return nullptr;
    }
    ensure_interned_strings();
    ensure_sqlite_strings();

    if (!PyTuple_Check(occ_upsert_tuple) || PyTuple_GET_SIZE(occ_upsert_tuple) != 15 ||
        !PyTuple_Check(agent_static_tuple) || PyTuple_GET_SIZE(agent_static_tuple) != 3 ||
        !PyTuple_Check(cls_tuple) || PyTuple_GET_SIZE(cls_tuple) != 5) {
        PyErr_SetString(PyExc_TypeError, "Invalid tuple sizes for idm_post_step_upsert_c");
        return nullptr;
    }

    PyObject* id_to_slot = PyTuple_GET_ITEM(occ_upsert_tuple, 0);
    PyObject* slot_obj = PyDict_GetItem(id_to_slot, agent_token);  // borrowed
    if (slot_obj == nullptr) {
        Py_RETURN_NONE;
    }
    const Py_ssize_t slot = PyLong_AsSsize_t(slot_obj);

    ScopedBuffer prog_buf, xy_buf, hu_buf;
    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !hu_buf.acquire(hu_obj) ||
        !bounds_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 5), kWriteFlags) ||
        !kinds_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 6), kWriteFlags) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 7), kWriteFlags) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 8), kWriteFlags) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 9), kWriteFlags) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 10), kWriteFlags) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 11), kWriteFlags) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 12), kWriteFlags) ||
        !r_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 13), kWriteFlags) ||
        !hw_buf.acquire(PyTuple_GET_ITEM(occ_upsert_tuple, 14), kWriteFlags)) {
        return nullptr;
    }

    // 1. Exact IDM forward-Euler propagation matching Python max()/min() NaN & exception semantics
    const double ad = amax * dmax;
    if (ad < 0.0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "math domain error");
        return nullptr;
    }
    const double two_sqrt_ad = 2.0 * std::sqrt(ad);
    if (two_sqrt_ad == 0.0) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    const double s_star = mg + v_cur * ht + (v_cur * (v_cur - lead_v)) / two_sqrt_ad;
    const double s_alpha_raw = lead_d - 0.0 - lead_lr;
    const double s_alpha = (mg > s_alpha_raw) ? mg : s_alpha_raw;
    if (tv == 0.0 || s_alpha == 0.0) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        return nullptr;
    }
    const double r_v = v_cur / tv;
    const double p4 = pow_exact(r_v, 4.0);
    if (std::isfinite(r_v) && std::isinf(p4)) [[unlikely]] {
        PyErr_SetString(PyExc_OverflowError, "(34, 'Numerical result out of range')");
        return nullptr;
    }
    const double r_s = s_star / s_alpha;
    const double p2 = pow_exact(r_s, 2.0);
    if (std::isfinite(r_s) && std::isinf(p2)) [[unlikely]] {
        PyErr_SetString(PyExc_OverflowError, "(34, 'Numerical result out of range')");
        return nullptr;
    }
    const double v_dot = amax * (1.0 - p4 - p2);
    const double new_p = p_cur + (0.0 + tspan * v_cur);
    const double v_lo = (v_dot > -dmax) ? v_dot : -dmax;
    const double v_clamped = (amax < v_lo) ? amax : v_lo;
    const double nv = v_cur + tspan * v_clamped;
    const double new_v = (0.0 > nv) ? 0.0 : nv;

    auto clamp_p = [&](double val) noexcept {
        return !(val > lo) ? lo : (val > hi ? hi : val);
    };
    const double half_l = fast_l / 2.0;
    const double half_w = fast_w / 2.0;
    const double start_progress = clamp_p(new_p - half_l);
    const double end_progress = clamp_p(new_p + half_l + new_v * ht);
    const double bounded_progress = clamp_p(new_p);

    const Py_ssize_t pn = prog_buf.view.shape[0];
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const auto* hu = static_cast<const double*>(hu_buf.view.buf);

    // 2. Exact de Boor pose interpolation + Agent construction (inline split-table attrs, zero heap dict)
    double px = 0.0, py = 0.0, ph = 0.0;
    if (!de_boor_interp_pose_raw(prog, xy, hu, pn, bounded_progress, px, py, ph)) [[unlikely]] {
        PyErr_SetString(PyExc_AssertionError, "angle is not finite");
        return nullptr;
    }

    auto* tp_agent = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(cls_tuple, 0));
    auto* tp_box = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(cls_tuple, 1));
    auto* tp_se2 = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(cls_tuple, 2));
    auto* tp_vec2 = reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(cls_tuple, 3));
    PyObject* alloc_k2_fn = PyTuple_GET_ITEM(cls_tuple, 4);

    // Build StateSE2, OrientedBox, StateVector2D, Agent
    PyObject* py_px = PyFloat_FromDouble(px);
    PyObject* py_py = PyFloat_FromDouble(py);
    PyObject* py_ph = PyFloat_FromDouble(ph);
    PyObject* py_w = PyFloat_FromDouble(fast_w);
    PyObject* py_l = PyFloat_FromDouble(fast_l);
    PyObject* py_h = PyFloat_FromDouble(fast_h);
    const double ch = std::cos(ph);
    const double sh = std::sin(ph);
    PyObject* py_vx = PyFloat_FromDouble(new_v * ch);
    PyObject* py_vy = PyFloat_FromDouble(new_v * sh);
    if (!py_px || !py_py || !py_ph || !py_w || !py_l || !py_h || !py_vx || !py_vy) {
        Py_XDECREF(py_px); Py_XDECREF(py_py); Py_XDECREF(py_ph);
        Py_XDECREF(py_w); Py_XDECREF(py_l); Py_XDECREF(py_h);
        Py_XDECREF(py_vx); Py_XDECREF(py_vy);
        return nullptr;
    }

    PyObject* pose = tp_se2->tp_alloc(tp_se2, 0);
    PyObject* box = tp_box->tp_alloc(tp_box, 0);
    PyObject* vec = tp_vec2->tp_alloc(tp_vec2, 0);
    PyObject* preds = PyList_New(0);
    PyObject* ag = tp_agent->tp_alloc(tp_agent, 0);
    if (!pose || !box || !vec || !preds || !ag) {
        Py_XDECREF(pose); Py_XDECREF(box); Py_XDECREF(vec); Py_XDECREF(preds); Py_XDECREF(ag);
        Py_DECREF(py_px); Py_DECREF(py_py); Py_DECREF(py_ph);
        Py_DECREF(py_w); Py_DECREF(py_l); Py_DECREF(py_h);
        Py_DECREF(py_vx); Py_DECREF(py_vy);
        return nullptr;
    }

    const int init_ok =
        PyObject_GenericSetAttr(pose, g_sql.s_x, py_px) == 0 &&
        PyObject_GenericSetAttr(pose, g_sql.s_y, py_py) == 0 &&
        PyObject_GenericSetAttr(pose, g_sql.s_heading, py_ph) == 0 &&
        PyObject_GenericSetAttr(box, g_sql.s_center, pose) == 0 &&
        PyObject_GenericSetAttr(box, g_sql.s_length, py_l) == 0 &&
        PyObject_GenericSetAttr(box, g_sql.s_width, py_w) == 0 &&
        PyObject_GenericSetAttr(box, g_sql.s_height, py_h) == 0 &&
        PyObject_GenericSetAttr(vec, g_sql.s_ux, py_vx) == 0 &&
        PyObject_GenericSetAttr(vec, g_sql.s_uy, py_vy) == 0 &&
        PyObject_GenericSetAttr(vec, g_sql.s_uarray, Py_None) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_initial_time_stamp, PyTuple_GET_ITEM(agent_static_tuple, 0)) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_predictions, preds) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_past_trajectory, Py_None) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_metadata, PyTuple_GET_ITEM(agent_static_tuple, 1)) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_instance_token, Py_None) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_tracked_object_type, PyTuple_GET_ITEM(agent_static_tuple, 2)) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_box, box) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_velocity, vec) == 0 &&
        PyObject_GenericSetAttr(ag, g_sql.s_angular_velocity, Py_None) == 0;
    Py_DECREF(pose); Py_DECREF(vec); Py_DECREF(preds);
    Py_DECREF(py_px); Py_DECREF(py_py); Py_DECREF(py_ph);
    Py_DECREF(py_w); Py_DECREF(py_l); Py_DECREF(py_h);
    Py_DECREF(py_vx); Py_DECREF(py_vy);
    if (!init_ok) {
        Py_DECREF(box); Py_DECREF(ag);
        return nullptr;
    }

    // 3. Check spec cache key (path_ver, start_progress, end_progress, bounded_progress, exact_mode=False)
    bool spec_hit = false;
    if (prev_spec_key != Py_None && prev_spec_val != Py_None && PyTuple_Check(prev_spec_key) &&
        PyTuple_GET_SIZE(prev_spec_key) == 5 && PyTuple_GET_ITEM(prev_spec_key, 4) == Py_False) {
        if (PyLong_AsLongLong(PyTuple_GET_ITEM(prev_spec_key, 0)) == path_ver &&
            PyFloat_AsDouble(PyTuple_GET_ITEM(prev_spec_key, 1)) == start_progress &&
            PyFloat_AsDouble(PyTuple_GET_ITEM(prev_spec_key, 2)) == end_progress &&
            PyFloat_AsDouble(PyTuple_GET_ITEM(prev_spec_key, 3)) == bounded_progress &&
            !PyErr_Occurred()) {
            spec_hit = true;
        }
    }

    PyObject* spec_key = nullptr;
    PyObject* spec_val = nullptr;
    PyObject* pts_obj = nullptr;
    PyObject* use_box = nullptr;
    PyObject* poly_holder = nullptr;

    if (spec_hit) {
        spec_key = prev_spec_key;
        spec_val = prev_spec_val;
        Py_INCREF(spec_key);
        Py_INCREF(spec_val);
        pts_obj = PyTuple_GET_ITEM(spec_val, 0);
        use_box = PyTuple_GET_ITEM(spec_val, 2);
        poly_holder = PyTuple_GET_ITEM(spec_val, 3);
        Py_INCREF(pts_obj);
        Py_INCREF(use_box);
        Py_INCREF(poly_holder);
        Py_DECREF(box);
    } else {
        spec_key = Py_BuildValue("(LdddO)", path_ver, start_progress, end_progress, bounded_progress, Py_False);
        if (!spec_key) { Py_DECREF(box); Py_DECREF(ag); return nullptr; }

        // Trim polyline directly into a newly allocated float64[K, 2] ndarray
        const Py_ssize_t trim_front = std::upper_bound(prog, prog + pn, start_progress) - prog;
        if (trim_front >= pn) {
            pts_obj = call_alloc_k2(alloc_k2_fn, 2);
            if (!pts_obj) { Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr; }
            ScopedBuffer ob;
            if (!ob.acquire(pts_obj, kWriteFlags)) {
                Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr;
            }
            std::memcpy(ob.view.buf, xy + 2 * (pn - 2), 4 * sizeof(double));
        } else {
            const Py_ssize_t trim_end = (std::lower_bound(prog, prog + pn, end_progress) - prog) - 1;
            if (trim_end < 0) {
                pts_obj = call_alloc_k2(alloc_k2_fn, 2);
                if (!pts_obj) { Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr; }
                ScopedBuffer ob;
                if (!ob.acquire(pts_obj, kWriteFlags)) {
                    Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr;
                }
                std::memcpy(ob.view.buf, xy, 4 * sizeof(double));
            } else {
                double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
                de_boor_interp_xy(prog, xy, pn, start_progress, sx, sy);
                de_boor_interp_xy(prog, xy, pn, end_progress, ex, ey);
                const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
                const Py_ssize_t k = mid_count + 2;
                pts_obj = call_alloc_k2(alloc_k2_fn, k);
                if (!pts_obj) { Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr; }
                ScopedBuffer ob;
                if (!ob.acquire(pts_obj, kWriteFlags)) {
                    Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr;
                }
                auto* dst = static_cast<double*>(ob.view.buf);
                dst[0] = sx;
                dst[1] = sy;
                if (mid_count > 0) {
                    std::memcpy(dst + 2, xy + 2 * trim_front, static_cast<size_t>(mid_count) * 2 * sizeof(double));
                }
                dst[2 * (k - 1)] = ex;
                dst[2 * (k - 1) + 1] = ey;
            }
        }

        PyObject* cached_fp = Py_None;
        if (prev_fp_key != Py_None && prev_fp_val != Py_None) {
            const int eq = PyObject_RichCompareBool(prev_fp_key, spec_key, Py_EQ);
            if (eq < 0) {
                Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr;
            }
            if (eq == 1) {
                cached_fp = prev_fp_val;
            }
        }
        poly_holder = PyList_New(1);
        if (!poly_holder) { Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(box); Py_DECREF(ag); return nullptr; }
        Py_INCREF(cached_fp);
        PyList_SET_ITEM(poly_holder, 0, cached_fp);

        use_box = box;  // steals our ref to box
        PyObject* hw_py = PyFloat_FromDouble(half_w);
        spec_val = PyTuple_New(4);
        if (!hw_py || !spec_val) {
            Py_XDECREF(hw_py); Py_XDECREF(spec_val);
            Py_DECREF(poly_holder); Py_DECREF(pts_obj); Py_DECREF(spec_key); Py_DECREF(use_box); Py_DECREF(ag);
            return nullptr;
        }
        Py_INCREF(pts_obj);
        Py_INCREF(use_box);
        Py_INCREF(poly_holder);
        PyTuple_SET_ITEM(spec_val, 0, pts_obj);
        PyTuple_SET_ITEM(spec_val, 1, hw_py);
        PyTuple_SET_ITEM(spec_val, 2, use_box);
        PyTuple_SET_ITEM(spec_val, 3, poly_holder);
    }

    // 4. Direct in-place FastOccupancyIndex slot upsert (zero Python _alloc_or_get_slot / upsert_idm wrapper)
    PyObject* geoms_list = PyTuple_GET_ITEM(occ_upsert_tuple, 1);
    PyObject* lazy_spec_list = PyTuple_GET_ITEM(occ_upsert_tuple, 2);
    PyObject* polylines_list = PyTuple_GET_ITEM(occ_upsert_tuple, 3);
    PyObject* geom_map_dict = PyTuple_GET_ITEM(occ_upsert_tuple, 4);

    ScopedBuffer pts_buf;
    if (!pts_buf.acquire(pts_obj)) {
        Py_DECREF(poly_holder); Py_DECREF(use_box); Py_DECREF(pts_obj);
        Py_DECREF(spec_val); Py_DECREF(spec_key); Py_DECREF(ag);
        return nullptr;
    }

    Py_ssize_t lazy_delta = 0;
    if (PyList_GET_ITEM(geoms_list, slot) == Py_None) {
        lazy_delta -= 1;
    }

    const Py_ssize_t k = pts_buf.view.shape[0];
    double pminx = std::numeric_limits<double>::infinity();
    double pminy = std::numeric_limits<double>::infinity();
    double pmaxx = -std::numeric_limits<double>::infinity();
    double pmaxy = -std::numeric_limits<double>::infinity();
    const double ahw = std::fabs(half_w);
    if (k > 0) {
        const auto* pts = static_cast<const double*>(pts_buf.view.buf);
        pminx = pmaxx = pts[0];
        pminy = pmaxy = pts[1];
        for (Py_ssize_t i = 1; i < k; ++i) {
            const double tx = pts[2 * i];
            const double ty = pts[2 * i + 1];
            if (tx < pminx) pminx = tx;
            if (tx > pmaxx) pmaxx = tx;
            if (ty < pminy) pminy = ty;
            if (ty > pmaxy) pmaxy = ty;
        }
        pminx -= ahw;
        pminy -= ahw;
        pmaxx += ahw;
        pmaxy += ahw;
    }

    const double hx_v = 0.5 * fast_l;
    const double hy_v = 0.5 * fast_w;
    const double ahx = std::fabs(hx_v);
    const double ahy = std::fabs(hy_v);
    const bool finite_all = std::isfinite(px) && std::isfinite(py) && std::isfinite(ph) &&
                            std::isfinite(ahx) && std::isfinite(ahy) && std::isfinite(ahw) &&
                            std::isfinite(pminx) && std::isfinite(pminy) &&
                            std::isfinite(pmaxx) && std::isfinite(pmaxy);
    double* b = static_cast<double*>(bounds_buf.view.buf) + 4 * slot;
    uint8_t slot_kind = 1;
    if (!finite_all) [[unlikely]] {
        b[0] = -std::numeric_limits<double>::infinity();
        b[1] = -std::numeric_limits<double>::infinity();
        b[2] = std::numeric_limits<double>::infinity();
        b[3] = std::numeric_limits<double>::infinity();
        slot_kind = 2;
    } else {
        const double ex = std::fabs(ch) * ahx + std::fabs(sh) * ahy;
        const double ey = std::fabs(sh) * ahx + std::fabs(ch) * ahy;
        const double b_minx = px - ex;
        const double b_miny = py - ey;
        const double b_maxx = px + ex;
        const double b_maxy = py + ey;
        b[0] = (pminx < b_minx ? pminx : b_minx) - eps;
        b[1] = (pminy < b_miny ? pminy : b_miny) - eps;
        b[2] = (pmaxx > b_maxx ? pmaxx : b_maxx) + eps;
        b[3] = (pmaxy > b_maxy ? pmaxy : b_maxy) + eps;
        if (fast_w < 0.0 || fast_l < 0.0 || k == 0) [[unlikely]] {
            slot_kind = 2;
        }
    }

    static_cast<uint8_t*>(kinds_buf.view.buf)[slot] = slot_kind;
    static_cast<double*>(cx_buf.view.buf)[slot] = px;
    static_cast<double*>(cy_buf.view.buf)[slot] = py;
    static_cast<double*>(hx_buf.view.buf)[slot] = ahx;
    static_cast<double*>(hy_buf.view.buf)[slot] = ahy;
    static_cast<double*>(ux_buf.view.buf)[slot] = ch;
    static_cast<double*>(uy_buf.view.buf)[slot] = sh;
    static_cast<double*>(r_buf.view.buf)[slot] = std::hypot(ahx, ahy);
    static_cast<double*>(hw_buf.view.buf)[slot] = half_w;

    Py_INCREF(pts_obj);
    PyList_SetItem(polylines_list, slot, pts_obj);

    PyObject* lazy_spec = PyTuple_New(5);
    PyObject* hw_py = PyFloat_FromDouble(half_w);
    if (!lazy_spec || !hw_py) {
        Py_XDECREF(lazy_spec); Py_XDECREF(hw_py);
        Py_DECREF(poly_holder); Py_DECREF(use_box); Py_DECREF(pts_obj);
        Py_DECREF(spec_val); Py_DECREF(spec_key); Py_DECREF(ag);
        return nullptr;
    }
    Py_INCREF(g_geos.str_idm_tag);
    Py_INCREF(pts_obj);
    Py_INCREF(use_box);
    Py_INCREF(poly_holder);
    PyTuple_SET_ITEM(lazy_spec, 0, g_geos.str_idm_tag);
    PyTuple_SET_ITEM(lazy_spec, 1, pts_obj);
    PyTuple_SET_ITEM(lazy_spec, 2, hw_py);
    PyTuple_SET_ITEM(lazy_spec, 3, use_box);
    PyTuple_SET_ITEM(lazy_spec, 4, poly_holder);
    PyList_SetItem(lazy_spec_list, slot, lazy_spec);

    PyObject* cached_poly = PyList_GET_ITEM(poly_holder, 0);
    if (cached_poly != Py_None) {
        Py_INCREF(cached_poly);
        PyList_SetItem(geoms_list, slot, cached_poly);
        if (PyDict_SetItem(geom_map_dict, agent_token, cached_poly) != 0) {
            Py_DECREF(poly_holder); Py_DECREF(use_box); Py_DECREF(pts_obj);
            Py_DECREF(spec_val); Py_DECREF(spec_key); Py_DECREF(ag);
            return nullptr;
        }
    } else {
        Py_INCREF(Py_None);
        PyList_SetItem(geoms_list, slot, Py_None);
        lazy_delta += 1;
        if (PyDict_SetItem(geom_map_dict, agent_token, Py_None) != 0) {
            Py_DECREF(poly_holder); Py_DECREF(use_box); Py_DECREF(pts_obj);
            Py_DECREF(spec_val); Py_DECREF(spec_key); Py_DECREF(ag);
            return nullptr;
        }
    }

    Py_DECREF(poly_holder);
    Py_DECREF(use_box);
    Py_DECREF(pts_obj);
    PyObject* res = Py_BuildValue("(dddddOOOn)", new_p, new_v, px, py, ph, ag, spec_key, spec_val, lazy_delta);
    Py_DECREF(ag);
    Py_DECREF(spec_key);
    Py_DECREF(spec_val);
    return res;
}

// Fast C++20 create_path_from_se2 builder: computes exact cumulative progress, filters repeated states
// (|diff| <= 1e-8 over len-1), and populates ProgressStateSE2 list + all InterpolatedPath arrays in one pass.
PyObject* py_create_path_from_se2_c(PyObject* /*self*/, PyObject* args) {
    PyObject* states_obj = nullptr;
    PyObject* cls_prog_se2 = nullptr;
    PyObject* alloc_1d_fn = nullptr;
    PyObject* alloc_k2_fn = nullptr;
    int exact_mode = 0;
    int lazy_states = 0;
    if (!PyArg_ParseTuple(
            args, "OOOO|pp", &states_obj, &cls_prog_se2, &alloc_1d_fn, &alloc_k2_fn, &exact_mode, &lazy_states)) {
        return nullptr;
    }
    ensure_interned_strings();
    if (!PyType_Check(cls_prog_se2)) {
        PyErr_SetString(PyExc_TypeError, "cls_prog_se2 must be a type");
        return nullptr;
    }
    PyObject* fast_states = PySequence_Fast(states_obj, "states must be a sequence");
    if (!fast_states) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast_states);
    if (n < 3) {
        Py_DECREF(fast_states);
        Py_RETURN_NONE;
    }

    PyObject** items = PySequence_Fast_ITEMS(fast_states);
    thread_local std::vector<double> tl_x, tl_y, tl_h, tl_prog;
    tl_x.resize(static_cast<size_t>(n));
    tl_y.resize(static_cast<size_t>(n));
    tl_h.resize(static_cast<size_t>(n));
    tl_prog.resize(static_cast<size_t>(n));

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* pt = items[i];
        PyObject* ox = PyObject_GetAttr(pt, g_geos.str_x);
        PyObject* oy = PyObject_GetAttr(pt, g_geos.str_y);
        PyObject* oh = PyObject_GetAttr(pt, g_geos.str_heading);
        if (!ox || !oy || !oh) {
            Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oh);
            Py_DECREF(fast_states);
            return nullptr;
        }
        if ((!PyFloat_Check(ox) && !PyLong_Check(ox)) ||
            (!PyFloat_Check(oy) && !PyLong_Check(oy)) ||
            (!PyFloat_Check(oh) && !PyLong_Check(oh))) [[unlikely]] {
            Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh);
            Py_DECREF(fast_states);
            Py_RETURN_NONE;
        }
        tl_x[static_cast<size_t>(i)] = PyFloat_AsDouble(ox);
        tl_y[static_cast<size_t>(i)] = PyFloat_AsDouble(oy);
        tl_h[static_cast<size_t>(i)] = PyFloat_AsDouble(oh);
        Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh);
        if (PyErr_Occurred()) {
            Py_DECREF(fast_states);
            return nullptr;
        }
    }
    Py_DECREF(fast_states);

    tl_prog[0] = 0.0;
    if (exact_mode) {
        DD cum(0.0, 0.0);
        for (Py_ssize_t i = 0; i < n - 1; ++i) {
            const DD dx_dd = dd_two_sum(tl_x[static_cast<size_t>(i + 1)], -tl_x[static_cast<size_t>(i)]);
            const DD dy_dd = dd_two_sum(tl_y[static_cast<size_t>(i + 1)], -tl_y[static_cast<size_t>(i)]);
            cum = cum + dd_hypot(dx_dd, dy_dd);
            tl_prog[static_cast<size_t>(i + 1)] = std::isfinite(cum.hi) ? (cum.hi + cum.lo) : cum.hi;
        }
    } else {
        double acc = 0.0;
        for (Py_ssize_t i = 0; i < n - 1; ++i) {
            const double dx = tl_x[static_cast<size_t>(i + 1)] - tl_x[static_cast<size_t>(i)];
            const double dy = tl_y[static_cast<size_t>(i + 1)] - tl_y[static_cast<size_t>(i)];
            acc += std::sqrt(dx * dx + dy * dy);
            tl_prog[static_cast<size_t>(i + 1)] = acc;
        }
    }

    thread_local std::vector<Py_ssize_t> keep_idx;
    keep_idx.clear();
    keep_idx.reserve(static_cast<size_t>(n - 1));
    for (Py_ssize_t i = 0; i < n - 1; ++i) {
        const double diff = tl_prog[static_cast<size_t>(i + 1)] - tl_prog[static_cast<size_t>(i)];
        if (!(std::fabs(diff) <= 1e-8)) {
            keep_idx.push_back(i);
        }
    }
    const Py_ssize_t m = static_cast<Py_ssize_t>(keep_idx.size());
    if (m <= 1) {
        Py_RETURN_NONE;
    }

    PyTypeObject* tp_pse2 = reinterpret_cast<PyTypeObject*>(cls_prog_se2);
    PyObject* d_x = nullptr;
    PyObject* d_y = nullptr;
    PyObject* d_h = nullptr;
    PyObject* d_p = nullptr;
    descrsetfunc set_x = nullptr;
    descrsetfunc set_y = nullptr;
    descrsetfunc set_h = nullptr;
    descrsetfunc set_p = nullptr;
    if (!lazy_states) {
        d_x = PyObject_GetAttr(cls_prog_se2, g_geos.str_x);
        d_y = PyObject_GetAttr(cls_prog_se2, g_geos.str_y);
        d_h = PyObject_GetAttr(cls_prog_se2, g_geos.str_heading);
        d_p = PyObject_GetAttr(cls_prog_se2, g_geos.str_progress);
        if (!d_x || !d_y || !d_h || !d_p) {
            Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
            return nullptr;
        }
        set_x = Py_TYPE(d_x)->tp_descr_set;
        set_y = Py_TYPE(d_y)->tp_descr_set;
        set_h = Py_TYPE(d_h)->tp_descr_set;
        set_p = Py_TYPE(d_p)->tp_descr_set;
    }

    PyObject* m_obj = PyLong_FromSsize_t(m);
    if (!m_obj) {
        Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
        return nullptr;
    }
    PyObject* prog_arr_obj = PyObject_CallOneArg(alloc_1d_fn, m_obj);
    PyObject* h_arr_obj = prog_arr_obj ? PyObject_CallOneArg(alloc_1d_fn, m_obj) : nullptr;
    PyObject* xy_arr_obj = h_arr_obj ? PyObject_CallOneArg(alloc_k2_fn, m_obj) : nullptr;
    Py_DECREF(m_obj);
    if (!prog_arr_obj || !h_arr_obj || !xy_arr_obj) {
        Py_XDECREF(prog_arr_obj); Py_XDECREF(h_arr_obj); Py_XDECREF(xy_arr_obj);
        Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
        return nullptr;
    }

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer p_buf, h_buf, xy_buf;
    if (!p_buf.acquire(prog_arr_obj, kWriteFlags) ||
        !h_buf.acquire(h_arr_obj, kWriteFlags) ||
        !xy_buf.acquire(xy_arr_obj, kWriteFlags)) {
        Py_DECREF(prog_arr_obj); Py_DECREF(h_arr_obj); Py_DECREF(xy_arr_obj);
        Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
        return nullptr;
    }
    auto* p_arr = static_cast<double*>(p_buf.view.buf);
    auto* h_arr = static_cast<double*>(h_buf.view.buf);
    auto* xy_arr = static_cast<double*>(xy_buf.view.buf);

    PyObject* states_list = lazy_states ? (Py_INCREF(Py_None), Py_None) : PyList_New(m);
    PyObject* prog_list = PyList_New(m);
    PyObject* x_list = PyList_New(m);
    PyObject* y_list = PyList_New(m);
    PyObject* h_list = PyList_New(m);
    if (!states_list || !prog_list || !x_list || !y_list || !h_list) {
        Py_XDECREF(states_list); Py_XDECREF(prog_list); Py_XDECREF(x_list); Py_XDECREF(y_list); Py_XDECREF(h_list);
        Py_DECREF(prog_arr_obj); Py_DECREF(h_arr_obj); Py_DECREF(xy_arr_obj);
        Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
        return nullptr;
    }

    bool needs_unwrap = false;
    double prev_h = 0.0;
    for (Py_ssize_t out_i = 0; out_i < m; ++out_i) {
        const size_t src = static_cast<size_t>(keep_idx[static_cast<size_t>(out_i)]);
        const double pv = tl_prog[src];
        const double xv = tl_x[src];
        const double yv = tl_y[src];
        const double hv = tl_h[src];

        p_arr[out_i] = pv;
        xy_arr[2 * out_i] = xv;
        xy_arr[2 * out_i + 1] = yv;
        h_arr[out_i] = hv;
        if (out_i > 0 && !(std::fabs(hv - prev_h) < kPi)) {
            needs_unwrap = true;
        }
        prev_h = hv;

        PyObject* op = PyFloat_FromDouble(pv);
        PyObject* ox = PyFloat_FromDouble(xv);
        PyObject* oy = PyFloat_FromDouble(yv);
        PyObject* oh = PyFloat_FromDouble(hv);
        if (!op || !ox || !oy || !oh) {
            Py_XDECREF(op); Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oh);
            Py_DECREF(states_list); Py_DECREF(prog_list); Py_DECREF(x_list); Py_DECREF(y_list); Py_DECREF(h_list);
            Py_DECREF(prog_arr_obj); Py_DECREF(h_arr_obj); Py_DECREF(xy_arr_obj);
            Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
            return nullptr;
        }
        if (!lazy_states) {
            PyObject* ps = tp_pse2->tp_alloc(tp_pse2, 0);
            if (!ps || set_p(d_p, ps, op) != 0 || set_x(d_x, ps, ox) != 0 ||
                set_y(d_y, ps, oy) != 0 || set_h(d_h, ps, oh) != 0) {
                Py_DECREF(op); Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh); Py_XDECREF(ps);
                Py_DECREF(states_list); Py_DECREF(prog_list); Py_DECREF(x_list); Py_DECREF(y_list); Py_DECREF(h_list);
                Py_DECREF(prog_arr_obj); Py_DECREF(h_arr_obj); Py_DECREF(xy_arr_obj);
                Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
                return nullptr;
            }
            PyList_SET_ITEM(states_list, out_i, ps);  // steals ref
        }
        PyList_SET_ITEM(prog_list, out_i, op);    // steals ref
        PyList_SET_ITEM(x_list, out_i, ox);       // steals ref
        PyList_SET_ITEM(y_list, out_i, oy);       // steals ref
        PyList_SET_ITEM(h_list, out_i, oh);       // steals ref (valid if !needs_unwrap)
    }

    Py_XDECREF(d_x); Py_XDECREF(d_y); Py_XDECREF(d_h); Py_XDECREF(d_p);
    if (!needs_unwrap) {
        for (Py_ssize_t i = 1; i < m; ++i) {
            if (h_arr[i] == 0.0 && std::signbit(h_arr[i])) {
                // Keep raw h_arr / h_list -0.0 sign bits intact for lazy ProgressStateSE2
                // materialization; delegate +0.0 canonicalization of unwrapped headings to np.unwrap.
                needs_unwrap = true;
                break;
            }
        }
    }
    PyObject* res = Py_BuildValue(
        "(OOOOOOOOO)",
        states_list, prog_list, x_list, y_list, h_list,
        prog_arr_obj, xy_arr_obj, h_arr_obj, needs_unwrap ? Py_True : Py_False);
    Py_DECREF(states_list); Py_DECREF(prog_list); Py_DECREF(x_list); Py_DECREF(y_list); Py_DECREF(h_list);
    Py_DECREF(prog_arr_obj); Py_DECREF(h_arr_obj); Py_DECREF(xy_arr_obj);
    return res;
}

PyObject* py_calculate_progress_exact_c(PyObject* /*self*/, PyObject* args) {
    PyObject* states_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O", &states_obj)) {
        return nullptr;
    }
    ensure_interned_strings();
    PyObject* fast_states = PySequence_Fast(states_obj, "states must be a sequence");
    if (!fast_states) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast_states);
    if (n == 0) {
        Py_DECREF(fast_states);
        PyObject* out = PyList_New(1);
        if (!out) return nullptr;
        PyObject* z = PyFloat_FromDouble(0.0);
        if (!z) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, 0, z);
        return out;
    }
    PyObject** items = PySequence_Fast_ITEMS(fast_states);
    PyObject* out = PyList_New(n);
    if (!out) {
        Py_DECREF(fast_states);
        return nullptr;
    }
    double prev_x = 0.0;
    double prev_y = 0.0;
    DD cum(0.0, 0.0);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* pt = items[i];
        PyObject* ox = PyObject_GetAttr(pt, g_geos.str_x);
        PyObject* oy = ox ? PyObject_GetAttr(pt, g_geos.str_y) : nullptr;
        if (!ox || !oy) {
            Py_XDECREF(ox); Py_XDECREF(oy);
            Py_DECREF(out); Py_DECREF(fast_states);
            return nullptr;
        }
        const double x = PyFloat_AsDouble(ox);
        const double y = PyFloat_AsDouble(oy);
        Py_DECREF(ox); Py_DECREF(oy);
        if (PyErr_Occurred()) {
            Py_DECREF(out); Py_DECREF(fast_states);
            return nullptr;
        }
        double val = 0.0;
        if (i > 0) {
            const DD dx_dd = dd_two_sum(x, -prev_x);
            const DD dy_dd = dd_two_sum(y, -prev_y);
            cum = cum + dd_hypot(dx_dd, dy_dd);
            val = std::isfinite(cum.hi) ? (cum.hi + cum.lo) : cum.hi;
        }
        prev_x = x;
        prev_y = y;
        PyObject* fv = PyFloat_FromDouble(val);
        if (!fv) {
            Py_DECREF(out); Py_DECREF(fast_states);
            return nullptr;
        }
        PyList_SET_ITEM(out, i, fv);
    }
    Py_DECREF(fast_states);
    return out;
}

namespace {

struct EgoCtorCache {
    bool ready{false};
    PyObject* se2_cls{nullptr};
    PyObject* vec2_cls{nullptr};
    PyObject* tp_cls{nullptr};
    PyObject* d_se2_x{nullptr};
    PyObject* d_se2_y{nullptr};
    PyObject* d_se2_h{nullptr};
    PyObject* d_v_x{nullptr};
    PyObject* d_v_y{nullptr};
    PyObject* d_v_a{nullptr};
    PyObject* d_tp_t{nullptr};
    descrsetfunc set_se2_x{nullptr};
    descrsetfunc set_se2_y{nullptr};
    descrsetfunc set_se2_h{nullptr};
    descrsetfunc set_v_x{nullptr};
    descrsetfunc set_v_y{nullptr};
    descrsetfunc set_v_a{nullptr};
    descrsetfunc set_tp_t{nullptr};
    PyObject* s_x{nullptr};
    PyObject* s_y{nullptr};
    PyObject* s_h{nullptr};
    PyObject* s_ux{nullptr};
    PyObject* s_uy{nullptr};
    PyObject* s_uarray{nullptr};
    PyObject* s_time_us{nullptr};
    PyObject* s_center{nullptr};
    PyObject* s_width{nullptr};
    PyObject* s_length{nullptr};
    PyObject* s_height{nullptr};
    PyObject* s_vp{nullptr};
    PyObject* s_ra{nullptr};
    PyObject* s_era{nullptr};
    PyObject* s_r2c{nullptr};
    PyObject* s_av{nullptr};
    PyObject* s_aa{nullptr};
    PyObject* s_rv{nullptr};
    PyObject* s_racc{nullptr};
    PyObject* s_tsr{nullptr};
    PyObject* s_cf{nullptr};
    PyObject* s_dcs{nullptr};
    PyObject* s_tsa{nullptr};
    PyObject* s_auto{nullptr};
    PyObject* s_tp{nullptr};
    PyObject* f_zero{nullptr};
    PyObject* i_zero{nullptr};
};

EgoCtorCache g_ego_ctor{};

inline bool ensure_ego_ctor_cache(PyObject* se2_cls, PyObject* vec2_cls, PyObject* tp_cls) noexcept {
    if (g_ego_ctor.ready && g_ego_ctor.se2_cls == se2_cls && g_ego_ctor.vec2_cls == vec2_cls && g_ego_ctor.tp_cls == tp_cls) [[likely]] {
        return true;
    }
    if (!g_ego_ctor.s_x) {
        g_ego_ctor.s_x = PyUnicode_InternFromString("x");
        g_ego_ctor.s_y = PyUnicode_InternFromString("y");
        g_ego_ctor.s_h = PyUnicode_InternFromString("heading");
        g_ego_ctor.s_ux = PyUnicode_InternFromString("_x");
        g_ego_ctor.s_uy = PyUnicode_InternFromString("_y");
        g_ego_ctor.s_uarray = PyUnicode_InternFromString("_array");
        g_ego_ctor.s_time_us = PyUnicode_InternFromString("time_us");
        g_ego_ctor.s_center = PyUnicode_InternFromString("_center");
        g_ego_ctor.s_width = PyUnicode_InternFromString("_width");
        g_ego_ctor.s_length = PyUnicode_InternFromString("_length");
        g_ego_ctor.s_height = PyUnicode_InternFromString("_height");
        g_ego_ctor.s_vp = PyUnicode_InternFromString("_vehicle_parameters");
        g_ego_ctor.s_ra = PyUnicode_InternFromString("rear_axle");
        g_ego_ctor.s_era = PyUnicode_InternFromString("_exact_rear_axle");
        g_ego_ctor.s_r2c = PyUnicode_InternFromString("_rear_axle_to_center_dist");
        g_ego_ctor.s_av = PyUnicode_InternFromString("_angular_velocity");
        g_ego_ctor.s_aa = PyUnicode_InternFromString("_angular_acceleration");
        g_ego_ctor.s_rv = PyUnicode_InternFromString("_rear_axle_velocity_2d");
        g_ego_ctor.s_racc = PyUnicode_InternFromString("_rear_axle_acceleration_2d");
        g_ego_ctor.s_tsr = PyUnicode_InternFromString("_tire_steering_rate");
        g_ego_ctor.s_cf = PyUnicode_InternFromString("_car_footprint");
        g_ego_ctor.s_dcs = PyUnicode_InternFromString("_dynamic_car_state");
        g_ego_ctor.s_tsa = PyUnicode_InternFromString("_tire_steering_angle");
        g_ego_ctor.s_auto = PyUnicode_InternFromString("_is_in_auto_mode");
        g_ego_ctor.s_tp = PyUnicode_InternFromString("_time_point");
        g_ego_ctor.f_zero = PyFloat_FromDouble(0.0);
        g_ego_ctor.i_zero = PyLong_FromLong(0);
    }
    Py_XDECREF(g_ego_ctor.d_se2_x); Py_XDECREF(g_ego_ctor.d_se2_y); Py_XDECREF(g_ego_ctor.d_se2_h);
    Py_XDECREF(g_ego_ctor.d_v_x); Py_XDECREF(g_ego_ctor.d_v_y); Py_XDECREF(g_ego_ctor.d_v_a);
    Py_XDECREF(g_ego_ctor.d_tp_t);
    g_ego_ctor.d_se2_x = PyObject_GetAttr(se2_cls, g_ego_ctor.s_x);
    g_ego_ctor.d_se2_y = PyObject_GetAttr(se2_cls, g_ego_ctor.s_y);
    g_ego_ctor.d_se2_h = PyObject_GetAttr(se2_cls, g_ego_ctor.s_h);
    g_ego_ctor.d_v_x = PyObject_GetAttr(vec2_cls, g_ego_ctor.s_ux);
    g_ego_ctor.d_v_y = PyObject_GetAttr(vec2_cls, g_ego_ctor.s_uy);
    g_ego_ctor.d_v_a = PyObject_GetAttr(vec2_cls, g_ego_ctor.s_uarray);
    g_ego_ctor.d_tp_t = PyObject_GetAttr(tp_cls, g_ego_ctor.s_time_us);
    if (!g_ego_ctor.d_se2_x || !g_ego_ctor.d_se2_y || !g_ego_ctor.d_se2_h ||
        !g_ego_ctor.d_v_x || !g_ego_ctor.d_v_y || !g_ego_ctor.d_v_a || !g_ego_ctor.d_tp_t) {
        g_ego_ctor.ready = false;
        return false;
    }
    g_ego_ctor.set_se2_x = Py_TYPE(g_ego_ctor.d_se2_x)->tp_descr_set;
    g_ego_ctor.set_se2_y = Py_TYPE(g_ego_ctor.d_se2_y)->tp_descr_set;
    g_ego_ctor.set_se2_h = Py_TYPE(g_ego_ctor.d_se2_h)->tp_descr_set;
    g_ego_ctor.set_v_x = Py_TYPE(g_ego_ctor.d_v_x)->tp_descr_set;
    g_ego_ctor.set_v_y = Py_TYPE(g_ego_ctor.d_v_y)->tp_descr_set;
    g_ego_ctor.set_v_a = Py_TYPE(g_ego_ctor.d_v_a)->tp_descr_set;
    g_ego_ctor.set_tp_t = Py_TYPE(g_ego_ctor.d_tp_t)->tp_descr_set;
    g_ego_ctor.se2_cls = se2_cls;
    g_ego_ctor.vec2_cls = vec2_cls;
    g_ego_ctor.tp_cls = tp_cls;
    g_ego_ctor.ready = true;
    return true;
}

inline PyObject* make_se2_fast(PyTypeObject* tp_se2, double x, double y, double h) noexcept {
    PyObject* obj = tp_se2->tp_alloc(tp_se2, 0);
    if (!obj) return nullptr;
    PyObject* ox = PyFloat_FromDouble(x);
    PyObject* oy = PyFloat_FromDouble(y);
    PyObject* oh = PyFloat_FromDouble(h);
    if (!ox || !oy || !oh ||
        g_ego_ctor.set_se2_x(g_ego_ctor.d_se2_x, obj, ox) != 0 ||
        g_ego_ctor.set_se2_y(g_ego_ctor.d_se2_y, obj, oy) != 0 ||
        g_ego_ctor.set_se2_h(g_ego_ctor.d_se2_h, obj, oh) != 0) {
        Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oh);
        Py_DECREF(obj);
        return nullptr;
    }
    Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh);
    return obj;
}

inline PyObject* make_vec2_fast(PyTypeObject* tp_vec2, PyObject* ox, PyObject* oy) noexcept {
    PyObject* obj = tp_vec2->tp_alloc(tp_vec2, 0);
    if (!obj) return nullptr;
    if (g_ego_ctor.set_v_x(g_ego_ctor.d_v_x, obj, ox) != 0 ||
        g_ego_ctor.set_v_y(g_ego_ctor.d_v_y, obj, oy) != 0 ||
        g_ego_ctor.set_v_a(g_ego_ctor.d_v_a, obj, Py_None) != 0) {
        Py_DECREF(obj);
        return nullptr;
    }
    return obj;
}

inline PyObject* make_ego_state_full_fast(
    PyTypeObject* tp_ego,
    PyTypeObject* tp_cf,
    PyTypeObject* tp_dcs,
    PyTypeObject* tp_se2,
    PyTypeObject* tp_vec2,
    PyTypeObject* tp_tp,
    double cx, double cy, double h,
    double ra_x, double ra_y,
    bool set_ra_key,
    bool set_era_key,
    double era_x, double era_y,
    PyObject* w_obj, PyObject* l_obj, PyObject* h_obj, PyObject* vp_obj, PyObject* r_obj,
    double vx, double vy, double ax, PyObject* ay_py,
    double ang_v, double ang_a, double tsr, double tsa,
    PyObject* t_us_obj) noexcept {
    PyObject* center_se2 = make_se2_fast(tp_se2, cx, cy, h);
    if (!center_se2) return nullptr;
    PyObject* cf = tp_cf->tp_alloc(tp_cf, 0);
    if (!cf) { Py_DECREF(center_se2); return nullptr; }
    bool ok =
        PyObject_GenericSetAttr(cf, g_ego_ctor.s_center, center_se2) == 0 &&
        PyObject_GenericSetAttr(cf, g_ego_ctor.s_width, w_obj) == 0 &&
        PyObject_GenericSetAttr(cf, g_ego_ctor.s_length, l_obj) == 0 &&
        PyObject_GenericSetAttr(cf, g_ego_ctor.s_height, h_obj) == 0 &&
        PyObject_GenericSetAttr(cf, g_ego_ctor.s_vp, vp_obj) == 0;
    Py_DECREF(center_se2);
    if (!ok) { Py_DECREF(cf); return nullptr; }

    if (set_ra_key || set_era_key) {
        PyObject* cf_dict = PyObject_GenericGetDict(cf, nullptr);
        if (!cf_dict) { Py_DECREF(cf); return nullptr; }
        if (set_ra_key) {
            PyObject* ra_se2 = make_se2_fast(tp_se2, ra_x, ra_y, h);
            if (!ra_se2 || PyDict_SetItem(cf_dict, g_ego_ctor.s_ra, ra_se2) != 0) {
                Py_XDECREF(ra_se2); Py_DECREF(cf_dict); Py_DECREF(cf); return nullptr;
            }
            Py_DECREF(ra_se2);
        }
        if (set_era_key) {
            PyObject* era_se2 = make_se2_fast(tp_se2, era_x, era_y, h);
            if (!era_se2 || PyDict_SetItem(cf_dict, g_ego_ctor.s_era, era_se2) != 0) {
                Py_XDECREF(era_se2); Py_DECREF(cf_dict); Py_DECREF(cf); return nullptr;
            }
            Py_DECREF(era_se2);
        }
        Py_DECREF(cf_dict);
    }

    PyObject* ovx = PyFloat_FromDouble(vx);
    PyObject* ovy = (vy == 0.0 && !std::signbit(vy)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(vy);
    PyObject* oax = (ax == 0.0 && !std::signbit(ax)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(ax);
    PyObject* v_vec = (ovx && ovy) ? make_vec2_fast(tp_vec2, ovx, ovy) : nullptr;
    PyObject* a_vec = (oax && ay_py) ? make_vec2_fast(tp_vec2, oax, ay_py) : nullptr;
    Py_XDECREF(ovx); Py_XDECREF(ovy); Py_XDECREF(oax);
    if (!v_vec || !a_vec) { Py_XDECREF(v_vec); Py_XDECREF(a_vec); Py_DECREF(cf); return nullptr; }

    PyObject* oav = (ang_v == 0.0 && !std::signbit(ang_v)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(ang_v);
    PyObject* oaa = (ang_a == 0.0 && !std::signbit(ang_a)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(ang_a);
    PyObject* otsr = (tsr == 0.0 && !std::signbit(tsr)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(tsr);
    PyObject* ndyn = (oav && oaa && otsr) ? tp_dcs->tp_alloc(tp_dcs, 0) : nullptr;
    if (!ndyn) {
        Py_XDECREF(oav); Py_XDECREF(oaa); Py_XDECREF(otsr);
        Py_DECREF(v_vec); Py_DECREF(a_vec); Py_DECREF(cf); return nullptr;
    }
    ok =
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_r2c, r_obj) == 0 &&
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_av, oav) == 0 &&
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_aa, oaa) == 0 &&
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_rv, v_vec) == 0 &&
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_racc, a_vec) == 0 &&
        PyObject_GenericSetAttr(ndyn, g_ego_ctor.s_tsr, otsr) == 0;
    Py_DECREF(oav); Py_DECREF(oaa); Py_DECREF(otsr); Py_DECREF(v_vec); Py_DECREF(a_vec);
    if (!ok) { Py_DECREF(ndyn); Py_DECREF(cf); return nullptr; }

    PyObject* tp_obj = tp_tp->tp_alloc(tp_tp, 0);
    if (!tp_obj || g_ego_ctor.set_tp_t(g_ego_ctor.d_tp_t, tp_obj, t_us_obj) != 0) {
        Py_XDECREF(tp_obj); Py_DECREF(ndyn); Py_DECREF(cf); return nullptr;
    }
    PyObject* otsa = (tsa == 0.0 && !std::signbit(tsa)) ? (Py_INCREF(g_ego_ctor.f_zero), g_ego_ctor.f_zero) : PyFloat_FromDouble(tsa);
    PyObject* ego = otsa ? tp_ego->tp_alloc(tp_ego, 0) : nullptr;
    if (!ego) { Py_XDECREF(otsa); Py_DECREF(tp_obj); Py_DECREF(ndyn); Py_DECREF(cf); return nullptr; }
    ok =
        PyObject_GenericSetAttr(ego, g_ego_ctor.s_cf, cf) == 0 &&
        PyObject_GenericSetAttr(ego, g_ego_ctor.s_dcs, ndyn) == 0 &&
        PyObject_GenericSetAttr(ego, g_ego_ctor.s_tsa, otsa) == 0 &&
        PyObject_GenericSetAttr(ego, g_ego_ctor.s_auto, Py_True) == 0 &&
        PyObject_GenericSetAttr(ego, g_ego_ctor.s_tp, tp_obj) == 0;
    Py_DECREF(otsa); Py_DECREF(tp_obj); Py_DECREF(ndyn); Py_DECREF(cf);
    if (!ok) { Py_DECREF(ego); return nullptr; }
    return ego;
}

}  // namespace

// C++20 bulk materializer for lazy rollout InterpolatedTrajectory -> List[EgoState] (0-ULP identical to Python loop).
PyObject* py_materialize_lazy_rollout_c(PyObject* /*self*/, PyObject* args) {
    PyObject* first_ego = nullptr;
    PyObject* times_list = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* headings_obj = nullptr;
    PyObject* centers_obj = nullptr;
    PyObject* orig_xy_obj = nullptr;
    int orig_exact = 0;
    PyObject* vp = nullptr;
    PyObject* ang_states_obj = nullptr;
    int int_zero_acc_y = 0;
    double prev_av = 0.0;
    PyObject* cls_tuple = nullptr;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiOOidO",
            &first_ego, &times_list, &linear_obj, &headings_obj, &centers_obj,
            &orig_xy_obj, &orig_exact, &vp, &ang_states_obj, &int_zero_acc_y, &prev_av, &cls_tuple)) {
        return nullptr;
    }
    if (!PyList_Check(times_list) || !PyTuple_Check(cls_tuple) || PyTuple_GET_SIZE(cls_tuple) != 6) {
        PyErr_SetString(PyExc_TypeError, "Invalid arguments to materialize_lazy_rollout_c");
        return nullptr;
    }
    PyObject* cls_ego = PyTuple_GET_ITEM(cls_tuple, 0);
    PyObject* cls_cf = PyTuple_GET_ITEM(cls_tuple, 1);
    PyObject* cls_dcs = PyTuple_GET_ITEM(cls_tuple, 2);
    PyObject* cls_se2 = PyTuple_GET_ITEM(cls_tuple, 3);
    PyObject* cls_vec2 = PyTuple_GET_ITEM(cls_tuple, 4);
    PyObject* cls_tp = PyTuple_GET_ITEM(cls_tuple, 5);
    if (!ensure_ego_ctor_cache(cls_se2, cls_vec2, cls_tp)) {
        return nullptr;
    }
    ScopedBuffer lin_buf, hdg_buf, ctr_buf, orig_buf, ang_buf;
    if (!lin_buf.acquire(linear_obj) || !hdg_buf.acquire(headings_obj) ||
        !ctr_buf.acquire(centers_obj) || !orig_buf.acquire(orig_xy_obj)) {
        return nullptr;
    }
    const bool has_ang = (ang_states_obj != nullptr && ang_states_obj != Py_None);
    if (has_ang && !ang_buf.acquire(ang_states_obj)) {
        return nullptr;
    }
    const Py_ssize_t n = PyList_GET_SIZE(times_list);
    const auto* lin = static_cast<const double*>(lin_buf.view.buf);
    const auto* hdgs = static_cast<const double*>(hdg_buf.view.buf);
    const auto* ctrs = static_cast<const double*>(ctr_buf.view.buf);
    const auto* oxy = static_cast<const double*>(orig_buf.view.buf);
    const Py_ssize_t oxy_stride = orig_buf.view.strides[0] / static_cast<Py_ssize_t>(sizeof(double));
    const auto* ang = has_ang ? static_cast<const double*>(ang_buf.view.buf) : nullptr;

    PyObject* w_obj = PyObject_GetAttrString(vp, "width");
    PyObject* l_obj = PyObject_GetAttrString(vp, "length");
    PyObject* h_obj = PyObject_GetAttrString(vp, "height");
    PyObject* r_attr = PyObject_GetAttrString(vp, "rear_axle_to_center");
    PyObject* wb_attr = (int_zero_acc_y && !has_ang) ? PyObject_GetAttrString(vp, "wheel_base") : nullptr;
    if (!w_obj || !l_obj || !h_obj || !r_attr || (int_zero_acc_y && !has_ang && !wb_attr)) {
        Py_XDECREF(w_obj); Py_XDECREF(l_obj); Py_XDECREF(h_obj); Py_XDECREF(r_attr); Py_XDECREF(wb_attr);
        return nullptr;
    }
    const double r_val = PyFloat_AsDouble(r_attr);
    const double wb_val = wb_attr ? PyFloat_AsDouble(wb_attr) : 1.0;
    Py_DECREF(r_attr);
    Py_XDECREF(wb_attr);
    if (PyErr_Occurred()) {
        Py_DECREF(w_obj); Py_DECREF(l_obj); Py_DECREF(h_obj);
        return nullptr;
    }
    PyObject* r_obj = PyFloat_FromDouble(r_val);
    PyObject* out_list = r_obj ? PyList_New(n) : nullptr;
    if (!out_list) {
        Py_XDECREF(r_obj); Py_DECREF(w_obj); Py_DECREF(l_obj); Py_DECREF(h_obj);
        return nullptr;
    }
    Py_ssize_t start_k = 0;
    if (first_ego != Py_None && n > 0) {
        Py_INCREF(first_ego);
        PyList_SET_ITEM(out_list, 0, first_ego);
        start_k = 1;
    }

    auto* tp_ego = reinterpret_cast<PyTypeObject*>(cls_ego);
    auto* tp_cf = reinterpret_cast<PyTypeObject*>(cls_cf);
    auto* tp_dcs = reinterpret_cast<PyTypeObject*>(cls_dcs);
    auto* tp_se2 = reinterpret_cast<PyTypeObject*>(cls_se2);
    auto* tp_vec2 = reinterpret_cast<PyTypeObject*>(cls_vec2);
    auto* tp_tp = reinterpret_cast<PyTypeObject*>(cls_tp);

    for (Py_ssize_t k = start_k; k < n; ++k) {
        const double h = hdgs[k];
        const double* row = lin + 8 * k;
        const double ay_val = row[6];
        PyObject* ay_py = nullptr;
        if (int_zero_acc_y && ay_val == 0.0 && !std::signbit(ay_val)) {
            Py_INCREF(g_ego_ctor.i_zero);
            ay_py = g_ego_ctor.i_zero;
        } else if (ay_val == 0.0 && !std::signbit(ay_val)) {
            Py_INCREF(g_ego_ctor.f_zero);
            ay_py = g_ego_ctor.f_zero;
        } else {
            ay_py = PyFloat_FromDouble(ay_val);
        }
        double av = 0.0, aa = 0.0, tsr = 0.0;
        if (has_ang) {
            av = ang[3 * k];
            aa = ang[3 * k + 1];
            tsr = ang[3 * k + 2];
        } else if (int_zero_acc_y) {
            av = row[3] * 0.0 / wb_val;
            double dt_k = 1.0;
            if (k > 0) {
                const long long tk = PyLong_AsLongLong(PyList_GET_ITEM(times_list, k));
                const long long tp_prev = PyLong_AsLongLong(PyList_GET_ITEM(times_list, k - 1));
                dt_k = static_cast<double>(tk - tp_prev) * 1e-6;
            }
            aa = (dt_k != 0.0) ? ((av - prev_av) / dt_k) : 0.0;
            tsr = 0.0;
            prev_av = av;
        }
        const double ox_k = oxy[k * oxy_stride];
        const double oy_k = oxy[k * oxy_stride + 1];
        PyObject* ego = ay_py ? make_ego_state_full_fast(
            tp_ego, tp_cf, tp_dcs, tp_se2, tp_vec2, tp_tp,
            ctrs[2 * k], ctrs[2 * k + 1], h,
            ox_k, oy_k,
            !orig_exact, orig_exact != 0, ox_k, oy_k,
            w_obj, l_obj, h_obj, vp, r_obj,
            row[3], row[4], row[5], ay_py,
            av, aa, tsr, row[7],
            PyList_GET_ITEM(times_list, k)) : nullptr;
        Py_XDECREF(ay_py);
        if (!ego) {
            Py_DECREF(out_list); Py_DECREF(r_obj); Py_DECREF(w_obj); Py_DECREF(l_obj); Py_DECREF(h_obj);
            return nullptr;
        }
        PyList_SET_ITEM(out_list, k, ego);
    }
    Py_DECREF(r_obj); Py_DECREF(w_obj); Py_DECREF(l_obj); Py_DECREF(h_obj);
    return out_list;
}

// 0-ULP C++20 algo_exact KinematicBicycleModel.propagate_state (exact IEEE-754 order + direct C-API EgoState ctor).
PyObject* py_kinematic_bicycle_propagate_algo_c(PyObject* /*self*/, PyObject* args) {
    double dt = 0.0;
    long long next_t_us = 0;
    double ra_x = 0.0, ra_y = 0.0, h = 0.0;
    double vx = 0.0, accel = 0.0, sa = 0.0, prev_ang_v = 0.0;
    double ideal_ax = 0.0, ideal_sr = 0.0;
    double accel_tc = 0.0, steer_tc = 0.0, max_sa = 0.0;
    double wb = 0.0, r = 0.0;
    PyObject* vp = nullptr;
    PyObject* cls_tuple = nullptr;
    if (!PyArg_ParseTuple(
            args, "dLddddddddddddddOO",
            &dt, &next_t_us, &ra_x, &ra_y, &h,
            &vx, &accel, &sa, &prev_ang_v,
            &ideal_ax, &ideal_sr,
            &accel_tc, &steer_tc, &max_sa, &wb, &r,
            &vp, &cls_tuple)) {
        return nullptr;
    }
    if (!PyTuple_Check(cls_tuple) || PyTuple_GET_SIZE(cls_tuple) != 6) {
        PyErr_SetString(PyExc_TypeError, "Invalid cls_tuple");
        return nullptr;
    }
    PyObject* cls_ego = PyTuple_GET_ITEM(cls_tuple, 0);
    PyObject* cls_cf = PyTuple_GET_ITEM(cls_tuple, 1);
    PyObject* cls_dcs = PyTuple_GET_ITEM(cls_tuple, 2);
    PyObject* cls_se2 = PyTuple_GET_ITEM(cls_tuple, 3);
    PyObject* cls_vec2 = PyTuple_GET_ITEM(cls_tuple, 4);
    PyObject* cls_tp = PyTuple_GET_ITEM(cls_tuple, 5);
    if (!ensure_ego_ctor_cache(cls_se2, cls_vec2, cls_tp)) {
        return nullptr;
    }

    const double ideal_sa = dt * ideal_sr + sa;
    const double upd_ax = dt / (dt + accel_tc) * (ideal_ax - accel) + accel;
    const double upd_sa = dt / (dt + steer_tc) * (ideal_sa - sa) + sa;
    const double upd_sr = (upd_sa - sa) / dt;

    const double ch_cur = std::cos(h);
    const double sh_cur = std::sin(h);
    double x_dot = vx * ch_cur;
    double y_dot = vx * sh_cur;
    const double tan_sa = (sa == 0.0 && wb != 0.0) ? sa : std::tan(sa);
    const double yaw_dot = vx * tan_sa / wb;

    if (yaw_dot == 0.0) {
        x_dot = (x_dot + r) + (-r);
        y_dot = (y_dot + 0.0) + (-0.0);
    } else {
        const double yd_c = std::cos(yaw_dot);
        const double yd_s = std::sin(yaw_dot);
        x_dot = (x_dot + r * yd_c) + (-r) * yd_c;
        y_dot = (y_dot + r * yd_s) + (-r) * yd_s;
    }

    const double next_x = ra_x + x_dot * dt;
    const double next_y = ra_y + y_dot * dt;
    const double nh_raw = h + yaw_dot * dt;
    if (!std::isfinite(nh_raw)) [[unlikely]] {
        PyErr_SetString(PyExc_AssertionError, "angle is not finite");
        return nullptr;
    }
    // Exact Python `(nh_raw - (-pi)) % (2*pi) + (-pi)` semantics!
    constexpr double kNegPi = -3.14159265358979323846;
    constexpr double kTwoPiLocal = 6.28318530717958647692;
    const double diff_pi = nh_raw - kNegPi;
    double mod_val = std::fmod(diff_pi, kTwoPiLocal);
    if (mod_val != 0.0) {
        if ((mod_val < 0.0) != (kTwoPiLocal < 0.0)) {
            mod_val += kTwoPiLocal;
        }
    } else {
        mod_val = std::copysign(0.0, kTwoPiLocal);
    }
    const double next_h = mod_val + kNegPi;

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

    const double ch = std::cos(next_h);
    const double sh = std::sin(next_h);
    const double cx = next_x + r * ch;
    const double cy = next_y + r * sh;
    const double neg_r = -r;
    const double ra_rt_x = cx + neg_r * ch;
    const double ra_rt_y = cy + neg_r * sh;

    PyObject* w_obj = PyObject_GetAttrString(vp, "width");
    PyObject* l_obj = PyObject_GetAttrString(vp, "length");
    PyObject* h_obj = PyObject_GetAttrString(vp, "height");
    PyObject* r_obj = PyFloat_FromDouble(r);
    PyObject* t_obj = PyLong_FromLongLong(next_t_us);
    if (!w_obj || !l_obj || !h_obj || !r_obj || !t_obj) {
        Py_XDECREF(w_obj); Py_XDECREF(l_obj); Py_XDECREF(h_obj); Py_XDECREF(r_obj); Py_XDECREF(t_obj);
        return nullptr;
    }
    PyObject* ego = make_ego_state_full_fast(
        reinterpret_cast<PyTypeObject*>(cls_ego),
        reinterpret_cast<PyTypeObject*>(cls_cf),
        reinterpret_cast<PyTypeObject*>(cls_dcs),
        reinterpret_cast<PyTypeObject*>(cls_se2),
        reinterpret_cast<PyTypeObject*>(cls_vec2),
        reinterpret_cast<PyTypeObject*>(cls_tp),
        cx, cy, next_h,
        ra_rt_x, ra_rt_y,
        true, true, next_x, next_y,
        w_obj, l_obj, h_obj, vp, r_obj,
        next_vx, 0.0, upd_ax, g_ego_ctor.i_zero,
        next_ang_v, ang_a, upd_sr, nsa,
        t_obj);
    Py_DECREF(w_obj); Py_DECREF(l_obj); Py_DECREF(h_obj); Py_DECREF(r_obj); Py_DECREF(t_obj);
    return ego;
}

}  // namespace nuplan_fast
