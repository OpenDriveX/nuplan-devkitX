// Runtime Shapely 2.x PyCapsule + libgeos_c bridge implementation.
#include "geos_bridge.hpp"

#include <charconv>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace nuplan_fast {

namespace {

void noop_geos_msg_handler(const char* /*msg*/, void* /*userdata*/) noexcept {}

void* fallback_init_geos_ctx() noexcept {
    struct ThreadGeosCtx {
        void* ctx{nullptr};
        void (*finish)(void*){nullptr};
        ~ThreadGeosCtx() {
            if (ctx != nullptr && finish != nullptr) {
                finish(ctx);
            }
        }
    };
    thread_local ThreadGeosCtx tl{};
    if (tl.ctx == nullptr && g_geos.geos_init_r != nullptr) {
        tl.ctx = g_geos.geos_init_r();
        tl.finish = g_geos.geos_finish_r;
        if (tl.ctx != nullptr) {
            if (g_geos.geos_set_error_handler_r != nullptr) {
                g_geos.geos_set_error_handler_r(tl.ctx, &noop_geos_msg_handler, nullptr);
            }
            if (g_geos.geos_set_notice_handler_r != nullptr) {
                g_geos.geos_set_notice_handler_r(tl.ctx, &noop_geos_msg_handler, nullptr);
            }
        }
    }
    return tl.ctx;
}

bool parse_shapely_major_minor(int& out_major, int& out_minor) noexcept {
    out_major = 0;
    out_minor = 0;
    PyObject* smod = PyImport_ImportModule("shapely");
    if (!smod) {
        PyErr_Clear();
        return false;
    }
    PyObject* ver_obj = PyObject_GetAttrString(smod, "__version__");
    Py_DECREF(smod);
    if (!ver_obj || !PyUnicode_Check(ver_obj)) {
        Py_XDECREF(ver_obj);
        PyErr_Clear();
        return false;
    }
    Py_ssize_t vlen = 0;
    const char* vstr = PyUnicode_AsUTF8AndSize(ver_obj, &vlen);
    if (!vstr || vlen <= 0) {
        Py_DECREF(ver_obj);
        PyErr_Clear();
        return false;
    }
    const char* end = vstr + vlen;
    auto [p1, ec1] = std::from_chars(vstr, end, out_major);
    if (ec1 != std::errc{} || p1 >= end || *p1 != '.') {
        Py_DECREF(ver_obj);
        return false;
    }
    auto [p2, ec2] = std::from_chars(p1 + 1, end, out_minor);
    Py_DECREF(ver_obj);
    return ec2 == std::errc{};
}

}  // namespace

GeosBridge g_geos;

void* get_thread_local_geos_ctx() noexcept {
    if (g_geos.state != 1) return nullptr;
    return fallback_init_geos_ctx();
}

void ensure_interned_strings() noexcept {
    if (g_geos.str_geometry != nullptr) {
        return;
    }
    g_geos.str_geometry = PyUnicode_InternFromString("geometry");
    g_geos.str_center = PyUnicode_InternFromString("_center");
    g_geos.str_x = PyUnicode_InternFromString("x");
    g_geos.str_y = PyUnicode_InternFromString("y");
    g_geos.str_heading = PyUnicode_InternFromString("heading");
    g_geos.str_width = PyUnicode_InternFromString("_width");
    g_geos.str_length = PyUnicode_InternFromString("_length");
    g_geos.str_box = PyUnicode_InternFromString("_box");
    g_geos.str_metadata = PyUnicode_InternFromString("_metadata");
    g_geos.str_track_token = PyUnicode_InternFromString("track_token");
    g_geos.str_box_tag = PyUnicode_InternFromString("box");
    g_geos.str_idm_tag = PyUnicode_InternFromString("idm");
    g_geos.str_idm_agent_tag = PyUnicode_InternFromString("idm_agent");
    g_geos.str_projected_footprint = PyUnicode_InternFromString("projected_footprint");
    g_geos.str_tie_tag = PyUnicode_InternFromString("TIE");
    g_geos.str_time_point = PyUnicode_InternFromString("_time_point");
    g_geos.str_time_us = PyUnicode_InternFromString("time_us");
    g_geos.str_car_footprint = PyUnicode_InternFromString("_car_footprint");
    g_geos.str_rear_axle = PyUnicode_InternFromString("rear_axle");
    g_geos.str_dynamic_car_state = PyUnicode_InternFromString("_dynamic_car_state");
    g_geos.str_rear_axle_velocity_2d = PyUnicode_InternFromString("_rear_axle_velocity_2d");
    g_geos.str_rear_axle_acceleration_2d = PyUnicode_InternFromString("_rear_axle_acceleration_2d");
    g_geos.str_tire_steering_angle = PyUnicode_InternFromString("_tire_steering_angle");
    g_geos.str_ux = PyUnicode_InternFromString("_x");
    g_geos.str_uy = PyUnicode_InternFromString("_y");
    g_geos.str_velocity = PyUnicode_InternFromString("_velocity");
    g_geos.str_progress = PyUnicode_InternFromString("progress");
}

void* make_coordseq_xy(void* ctx, const double* xy, unsigned int n) noexcept {
    if (g_geos.cs_copy_from_buf != nullptr) {
        return g_geos.cs_copy_from_buf(ctx, xy, n, 0, 0);
    }
    void* cs = g_geos.cs_create(ctx, n, 2);
    if (!cs) {
        return nullptr;
    }
    for (unsigned int i = 0; i < n; ++i) {
        if (!g_geos.cs_set_xy(ctx, cs, i, xy[2 * i], xy[2 * i + 1])) {
            g_geos.cs_destroy(ctx, cs);
            return nullptr;
        }
    }
    return cs;
}

// Build exact 4-corner OBB GEOS Polygon (orthogonal basis in math_exact mode, h+pi/2 bit-exact in bit_exact mode).
void* make_box_geos(
    void* ctx, double cx, double cy, double h, double width, double length, bool exact_mode) noexcept {
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(h) ||
        !std::isfinite(width) || !std::isfinite(length)) {
        return nullptr;
    }
    const double hl = length / 2.0;
    const double hw = width / 2.0;
    const double ch = std::cos(h);
    const double sh = std::sin(h);
    double ring[10];
    if (exact_mode) {
        const double lx = hl * ch;
        const double ly = hl * sh;
        const double wx = hw * (-sh);
        const double wy = hw * ch;
        const double flx = cx + (wx + lx);
        const double fly = cy + (wy + ly);
        ring[0] = flx;               ring[1] = fly;
        ring[2] = cx + (wx - lx);    ring[3] = cy + (wy - ly);
        ring[4] = cx + (-wx - lx);   ring[5] = cy + (-wy - ly);
        ring[6] = cx + (-wx + lx);   ring[7] = cy + (-wy + ly);
        ring[8] = flx;               ring[9] = fly;
    } else {
        const double hp = h + kHalfPi;
        const double chp = std::cos(hp);
        const double shp = std::sin(hp);
        const double lat_p_x = hw * chp;
        const double lat_n_x = (-hw) * chp;
        const double lat_p_y = hw * shp;
        const double lat_n_y = (-hw) * shp;
        const double lon_p_x = hl * ch;
        const double lon_n_x = (-hl) * ch;
        const double lon_p_y = hl * sh;
        const double lon_n_y = (-hl) * sh;

        const double flx = cx + (lat_p_x + lon_p_x);
        const double fly = cy + (lat_p_y + lon_p_y);
        ring[0] = flx;                        ring[1] = fly;
        ring[2] = cx + (lat_p_x + lon_n_x);   ring[3] = cy + (lat_p_y + lon_n_y);
        ring[4] = cx + (lat_n_x + lon_n_x);   ring[5] = cy + (lat_n_y + lon_n_y);
        ring[6] = cx + (lat_n_x + lon_p_x);   ring[7] = cy + (lat_n_y + lon_p_y);
        ring[8] = flx;                        ring[9] = fly;
    }
    for (int i = 0; i < 8; ++i) {
        if (!std::isfinite(ring[i])) {
            return nullptr;
        }
    }
    // Match Shapely LinearRing closure: omit the 5th closing vertex when vertex 0 already equals vertex 3 (e.g. width==0).
    const unsigned int n_pts = (ring[0] == ring[6] && ring[1] == ring[7]) ? 4u : 5u;
    void* cs = make_coordseq_xy(ctx, ring, n_pts);
    if (!cs) {
        return nullptr;
    }
    // GEOSGeom_createLinearRing_r always takes ownership of `cs`, even on failure (never call cs_destroy).
    void* lr = g_geos.create_linearring(ctx, cs);
    if (!lr) {
        return nullptr;
    }
    // GEOSGeom_createPolygon_r takes ownership of `lr`, even on failure (never call geom_destroy on `lr`).
    return g_geos.create_polygon(ctx, lr, nullptr, 0);
}

void* make_buffer_geos(
    void* ctx, const double* pts, Py_ssize_t k, double half_w, int cap_style) noexcept {
    if (k < 2) {
        return nullptr;
    }
    void* cs = make_coordseq_xy(ctx, pts, static_cast<unsigned int>(k));
    if (!cs) {
        return nullptr;
    }
    // GEOSGeom_createLineString_r always takes ownership of `cs`, even on failure.
    void* ls = g_geos.create_linestring(ctx, cs);
    if (!ls) {
        return nullptr;
    }
    void* params = g_geos.buf_params_create(ctx);
    if (!params) {
        g_geos.geom_destroy(ctx, ls);
        return nullptr;
    }
    g_geos.buf_params_set_quad(ctx, params, 16);
    g_geos.buf_params_set_cap(ctx, params, cap_style);
    g_geos.buf_params_set_join(ctx, params, 1);  // round
    g_geos.buf_params_set_mitre(ctx, params, 5.0);
    g_geos.buf_params_set_single(ctx, params, 0);

    void* out = g_geos.buffer_with_params(ctx, ls, params, half_w);
    g_geos.buf_params_destroy(ctx, params);
    g_geos.geom_destroy(ctx, ls);
    return out;
}

void* make_idm_footprint_geos(
    void* ctx,
    const double* pts,
    Py_ssize_t k,
    double half_w,
    double cx,
    double cy,
    double h,
    double width,
    double length,
    int cap_style,
    bool exact_mode) noexcept {
    void* buf = make_buffer_geos(ctx, pts, k, half_w, cap_style);
    if (!buf) {
        return nullptr;
    }
    void* box = make_box_geos(ctx, cx, cy, h, width, length, exact_mode);
    if (!box) {
        g_geos.geom_destroy(ctx, buf);
        return nullptr;
    }
    void* pair[2] = {buf, box};
    // GEOSGeom_createCollection_r takes ownership of all `pair` elements, even on failure.
    void* gc = g_geos.create_collection(ctx, 7 /* GEOS_GEOMETRYCOLLECTION */, pair, 2);
    if (!gc) {
        return nullptr;
    }
    void* out = g_geos.unary_union(ctx, gc);
    g_geos.geom_destroy(ctx, gc);
    return out;
}

bool geos_nearest_dist_raw(void* ctx, const void* g1, const void* g2, double& out_dist) noexcept {
    void* cs = g_geos.nearest_points(ctx, g1, g2);
    if (!cs) {
        return false;
    }
    double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0;
    const int ok =
        g_geos.cs_get_x(ctx, cs, 0, &x1) &&
        g_geos.cs_get_y(ctx, cs, 0, &y1) &&
        g_geos.cs_get_x(ctx, cs, 1, &x2) &&
        g_geos.cs_get_y(ctx, cs, 1, &y2);
    g_geos.cs_destroy(ctx, cs);
    if (!ok) {
        return false;
    }
    const double dx = x1 - x2;
    const double dy = y1 - y2;
    const double d = std::sqrt(dx * dx + dy * dy);
    if (std::isnan(d)) {
        return false;
    }
    out_dist = d;
    return true;
}

bool geos_project_xy_raw(void* ctx, const void* ls_g, double x, double y, double& out_dist) noexcept {
    if (!g_geos.project || !ls_g) {
        return false;
    }
    void* pt = nullptr;
    if (g_geos.create_point_xy) {
        pt = g_geos.create_point_xy(ctx, x, y);
    } else if (g_geos.create_point) {
        double xy[2] = {x, y};
        void* cs = make_coordseq_xy(ctx, xy, 1);
        if (cs) {
            pt = g_geos.create_point(ctx, cs);
        }
    }
    if (!pt) {
        return false;
    }
    const double d = g_geos.project(ctx, ls_g, pt);
    g_geos.geom_destroy(ctx, pt);
    if (d < 0.0 || std::isnan(d)) {
        return false;
    }
    out_dist = d;
    return true;
}

bool ensure_geos_bridge() noexcept {
    if (g_geos.state != 0) {
        return g_geos.state == 1;
    }
    ensure_interned_strings();
#if !NUPLAN_HAS_DLOPEN && !defined(_WIN32)
    g_geos.state = -1;
    return false;
#else
    PyObject* slib = PyImport_ImportModule("shapely.lib");
    if (!slib) {
        PyErr_Clear();
        g_geos.state = -1;
        return false;
    }
#if defined(_WIN32)
    Py_DECREF(slib);
    HMODULE win_handle = nullptr;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
    if (snap != INVALID_HANDLE_VALUE) {
        MODULEENTRY32 me{};
        me.dwSize = sizeof(me);
        if (Module32First(snap, &me)) {
            do {
                if (GetProcAddress(me.hModule, "GEOSGeom_destroy_r") != nullptr) {
                    win_handle = me.hModule;
                    break;
                }
            } while (Module32Next(snap, &me));
        }
        CloseHandle(snap);
    }
    if (!win_handle) {
        g_geos.state = -1;
        return false;
    }
#else
    PyObject* file_obj = PyObject_GetAttrString(slib, "__file__");
    Py_DECREF(slib);
    if (!file_obj || !PyUnicode_Check(file_obj)) {
        Py_XDECREF(file_obj);
        PyErr_Clear();
        g_geos.state = -1;
        return false;
    }
    const char* slib_path = PyUnicode_AsUTF8(file_obj);
    void* handle = slib_path ? dlopen(slib_path, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    Py_DECREF(file_obj);
    if (!handle) {
        g_geos.state = -1;
        return false;
    }
#endif

    int shapely_major = 0;
    int shapely_minor = 0;
    if (!parse_shapely_major_minor(shapely_major, shapely_minor) || shapely_major != 2) {
        g_geos.state = -1;
        return false;
    }

    auto** api = static_cast<void**>(PyCapsule_Import("shapely.lib._C_API", 0));
    if (!api) {
        PyErr_Clear();
        g_geos.state = -1;
        return false;
    }
    g_geos.py_create_geom = reinterpret_cast<PyObject* (*)(void*, void*)>(api[0]);
    g_geos.py_get_geom = reinterpret_cast<char (*)(PyObject*, void**)>(api[1]);

    auto load_sym = [&](auto& fn, const char* name, bool required = true) -> bool {
#if defined(_WIN32)
        void* sym = reinterpret_cast<void*>(GetProcAddress(win_handle, name));
#else
        void* sym = dlsym(handle, name);
#endif
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(sym);
        return (!required) || (sym != nullptr);
    };

    load_sym(g_geos.geos_init_r, "GEOS_init_r", false);
    load_sym(g_geos.geos_finish_r, "GEOS_finish_r", false);
    load_sym(g_geos.geos_set_error_handler_r, "GEOSContext_setErrorMessageHandler_r", false);
    load_sym(g_geos.geos_set_notice_handler_r, "GEOSContext_setNoticeMessageHandler_r", false);

    // Shapely 2.2+ exposes PyGEOS_InitGEOSContext at api[3]; Shapely 2.0/2.1 only have api[0..2].
    if (shapely_minor >= 2 && api[3] != nullptr) {
        g_geos.py_init_ctx = reinterpret_cast<void* (*)()>(api[3]);
    } else if (g_geos.geos_init_r != nullptr) {
        g_geos.py_init_ctx = &fallback_init_geos_ctx;
    } else {
        g_geos.py_init_ctx = nullptr;
    }
    if (!g_geos.py_create_geom || !g_geos.py_get_geom || !g_geos.py_init_ctx) {
        g_geos.state = -1;
        return false;
    }

    bool ok = true;
    ok &= load_sym(g_geos.cs_copy_from_buf, "GEOSCoordSeq_copyFromBuffer_r", false);
    ok &= load_sym(g_geos.cs_create, "GEOSCoordSeq_create_r");
    ok &= load_sym(g_geos.cs_set_xy, "GEOSCoordSeq_setXY_r");
    ok &= load_sym(g_geos.cs_get_x, "GEOSCoordSeq_getX_r");
    ok &= load_sym(g_geos.cs_get_y, "GEOSCoordSeq_getY_r");
    ok &= load_sym(g_geos.cs_destroy, "GEOSCoordSeq_destroy_r");
    load_sym(g_geos.create_point, "GEOSGeom_createPoint_r", false);
    load_sym(g_geos.create_point_xy, "GEOSGeom_createPointFromXY_r", false);
    ok &= load_sym(g_geos.create_linestring, "GEOSGeom_createLineString_r");
    ok &= load_sym(g_geos.create_linearring, "GEOSGeom_createLinearRing_r");
    ok &= load_sym(g_geos.create_polygon, "GEOSGeom_createPolygon_r");
    ok &= load_sym(g_geos.create_collection, "GEOSGeom_createCollection_r");
    ok &= load_sym(g_geos.geom_clone, "GEOSGeom_clone_r");
    ok &= load_sym(g_geos.geom_destroy, "GEOSGeom_destroy_r");
    load_sym(g_geos.is_empty, "GEOSisEmpty_r", false);
    ok &= load_sym(g_geos.buf_params_create, "GEOSBufferParams_create_r");
    ok &= load_sym(g_geos.buf_params_destroy, "GEOSBufferParams_destroy_r");
    ok &= load_sym(g_geos.buf_params_set_cap, "GEOSBufferParams_setEndCapStyle_r");
    ok &= load_sym(g_geos.buf_params_set_join, "GEOSBufferParams_setJoinStyle_r");
    ok &= load_sym(g_geos.buf_params_set_mitre, "GEOSBufferParams_setMitreLimit_r");
    ok &= load_sym(g_geos.buf_params_set_quad, "GEOSBufferParams_setQuadrantSegments_r");
    ok &= load_sym(g_geos.buf_params_set_single, "GEOSBufferParams_setSingleSided_r");
    ok &= load_sym(g_geos.buffer_with_params, "GEOSBufferWithParams_r");
    ok &= load_sym(g_geos.unary_union, "GEOSUnaryUnion_r");
    ok &= load_sym(g_geos.intersects, "GEOSIntersects_r");
    ok &= load_sym(g_geos.distance, "GEOSDistance_r");
    ok &= load_sym(g_geos.nearest_points, "GEOSNearestPoints_r");
    load_sym(g_geos.project, "GEOSProject_r", false);
    load_sym(g_geos.strtree_create, "GEOSSTRtree_create_r", false);
    load_sym(g_geos.strtree_insert, "GEOSSTRtree_insert_r", false);
    load_sym(g_geos.strtree_build, "GEOSSTRtree_build_r", false);
    load_sym(g_geos.strtree_query, "GEOSSTRtree_query_r", false);
    load_sym(g_geos.strtree_nearest_generic, "GEOSSTRtree_nearest_generic_r", false);
    load_sym(g_geos.strtree_destroy, "GEOSSTRtree_destroy_r", false);
    load_sym(g_geos.geom_get_extent, "GEOSGeom_getExtent_r", false);
    load_sym(g_geos.prep_create, "GEOSPrepare_r", false);
    load_sym(g_geos.prep_destroy, "GEOSPreparedGeom_destroy_r", false);
    load_sym(g_geos.prep_contains_xy, "GEOSPreparedContainsXY_r", false);
    load_sym(g_geos.prep_dwithin, "GEOSPreparedDistanceWithin_r", false);

    load_sym(g_geos.geom_type_id, "GEOSGeomTypeId_r", false);
    load_sym(g_geos.get_num_geometries, "GEOSGetNumGeometries_r", false);
    load_sym(g_geos.get_geometry_n, "GEOSGetGeometryN_r", false);
    load_sym(g_geos.get_exterior_ring, "GEOSGetExteriorRing_r", false);
    load_sym(g_geos.get_num_interior_rings, "GEOSGetNumInteriorRings_r", false);
    load_sym(g_geos.get_interior_ring_n, "GEOSGetInteriorRingN_r", false);
    load_sym(g_geos.get_coord_seq, "GEOSGeom_getCoordSeq_r", false);
    load_sym(g_geos.cs_get_size, "GEOSCoordSeq_getSize_r", false);
    load_sym(g_geos.cs_copy_to_buf, "GEOSCoordSeq_copyToBuffer_r", false);

    if (!ok) {
        g_geos.state = -1;
        return false;
    }

    // Self-test PyCapsule ABI and GEOS roundtrip before enabling.
    void* ctx = g_geos.py_init_ctx();
    if (!ctx) {
        g_geos.state = -1;
        return false;
    }
    void* test_poly = make_box_geos(ctx, 1.0, 2.0, 0.0, 2.0, 4.0);
    if (!test_poly) {
        g_geos.state = -1;
        return false;
    }
    PyObject* py_poly = g_geos.py_create_geom(test_poly, ctx);
    if (!py_poly) {
        PyErr_Clear();
        g_geos.geom_destroy(ctx, test_poly);
        g_geos.state = -1;
        return false;
    }
    void* roundtrip = nullptr;
    char got = g_geos.py_get_geom(py_poly, &roundtrip);
    double test_d = -1.0;
    const bool valid = got && roundtrip != nullptr && g_geos.distance(ctx, roundtrip, roundtrip, &test_d) && test_d == 0.0;
    Py_DECREF(py_poly);
    if (!valid) {
        g_geos.state = -1;
        return false;
    }
    g_geos.state = 1;
    return true;
#endif
}

PyObject* py_geos_box_polygon(PyObject* /*self*/, PyObject* args) {
    double cx, cy, h, width, length;
    int exact_mode = 0;
    if (!PyArg_ParseTuple(args, "ddddd|p", &cx, &cy, &h, &width, &length, &exact_mode)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        Py_RETURN_NONE;
    }
    void* ctx = g_geos.py_init_ctx();
    void* poly = make_box_geos(ctx, cx, cy, h, width, length, exact_mode != 0);
    if (!poly) {
        Py_RETURN_NONE;
    }
    return g_geos.py_create_geom(poly, ctx);
}

PyObject* py_geos_buffer_linestring(PyObject* /*self*/, PyObject* args) {
    PyObject* pts_obj = nullptr;
    double half_w = 0.0;
    int cap_style = 2;
    if (!PyArg_ParseTuple(args, "Od|i", &pts_obj, &half_w, &cap_style)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        Py_RETURN_NONE;
    }
    ScopedBuffer pts_buf;
    if (!pts_buf.acquire(pts_obj)) {
        return nullptr;
    }
    if (pts_buf.view.ndim != 2 || pts_buf.view.shape[1] != 2 || pts_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "pts_xy must be contiguous float64[K, 2]");
        return nullptr;
    }
    void* ctx = g_geos.py_init_ctx();
    void* out = make_buffer_geos(
        ctx, static_cast<const double*>(pts_buf.view.buf), pts_buf.view.shape[0], half_w, cap_style);
    if (!out) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS buffer failed");
        return nullptr;
    }
    return g_geos.py_create_geom(out, ctx);
}

PyObject* py_geos_idm_projected_footprint(PyObject* /*self*/, PyObject* args) {
    PyObject* pts_obj = nullptr;
    double half_w, cx, cy, h, width, length;
    int cap_style = 2;
    int exact_mode = -1;
    if (!PyArg_ParseTuple(args, "Odddddd|ip", &pts_obj, &half_w, &cx, &cy, &h, &width, &length, &cap_style, &exact_mode)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        Py_RETURN_NONE;
    }
    bool use_exact = (exact_mode > 0);
    if (exact_mode < 0) {
        static PyObject* s_is_exact_fn = nullptr;
        if (!s_is_exact_fn) {
            PyObject* cfg_mod = PyImport_ImportModule("nuplan._fast.config");
            if (cfg_mod) {
                s_is_exact_fn = PyObject_GetAttrString(cfg_mod, "is_exact_math_mode");
                Py_DECREF(cfg_mod);
            } else {
                PyErr_Clear();
            }
        }
        if (s_is_exact_fn) {
            PyObject* res = PyObject_CallNoArgs(s_is_exact_fn);
            if (res) {
                use_exact = (PyObject_IsTrue(res) == 1);
                Py_DECREF(res);
            } else {
                PyErr_Clear();
            }
        }
    }
    ScopedBuffer pts_buf;
    if (!pts_buf.acquire(pts_obj)) {
        return nullptr;
    }
    if (pts_buf.view.ndim != 2 || pts_buf.view.shape[1] != 2 || pts_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "pts_xy must be contiguous float64[K, 2]");
        return nullptr;
    }
    void* ctx = g_geos.py_init_ctx();
    void* out = make_idm_footprint_geos(
        ctx, static_cast<const double*>(pts_buf.view.buf), pts_buf.view.shape[0], half_w, cx, cy, h, width, length, cap_style, use_exact);
    if (!out) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS projected footprint union failed");
        return nullptr;
    }
    return g_geos.py_create_geom(out, ctx);
}

PyObject* py_geos_union_pair(PyObject* /*self*/, PyObject* args) {
    PyObject* ga_obj = nullptr;
    PyObject* gb_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &ga_obj, &gb_obj)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        Py_RETURN_NONE;
    }
    void* ga = nullptr;
    void* gb = nullptr;
    if (!g_geos.py_get_geom(ga_obj, &ga) || !g_geos.py_get_geom(gb_obj, &gb) || !ga || !gb) {
        Py_RETURN_NONE;
    }
    void* ctx = g_geos.py_init_ctx();
    void* ca = g_geos.geom_clone(ctx, ga);
    void* cb = g_geos.geom_clone(ctx, gb);
    if (!ca || !cb) {
        if (ca) g_geos.geom_destroy(ctx, ca);
        if (cb) g_geos.geom_destroy(ctx, cb);
        PyErr_SetString(PyExc_RuntimeError, "GEOS clone failed");
        return nullptr;
    }
    void* pair[2] = {ca, cb};
    void* gc = g_geos.create_collection(ctx, 7, pair, 2);
    if (!gc) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS create_collection failed");
        return nullptr;
    }
    void* out = g_geos.unary_union(ctx, gc);
    g_geos.geom_destroy(ctx, gc);
    if (!out) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS unary_union failed");
        return nullptr;
    }
    return g_geos.py_create_geom(out, ctx);
}

PyObject* py_geos_nearest_distance(PyObject* /*self*/, PyObject* args) {
    PyObject* ga_obj = nullptr;
    PyObject* gb_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &ga_obj, &gb_obj)) {
        return nullptr;
    }
    if (!ensure_geos_bridge()) {
        Py_RETURN_NONE;
    }
    void* ga = nullptr;
    void* gb = nullptr;
    if (!g_geos.py_get_geom(ga_obj, &ga) || !g_geos.py_get_geom(gb_obj, &gb) || !ga || !gb) {
        Py_RETURN_NONE;
    }
    void* ctx = g_geos.py_init_ctx();
    double d = 0.0;
    if (!geos_nearest_dist_raw(ctx, ga, gb, d)) {
        Py_RETURN_NONE;
    }
    return PyFloat_FromDouble(d);
}

// Helper: extract (x, y, heading, width, length) from an OrientedBox PyObject.
static struct {
    PyTypeObject* se2_tp{nullptr};
    Py_ssize_t off_x{-1};
    Py_ssize_t off_y{-1};
    Py_ssize_t off_h{-1};
} g_se2_read_cache{};

static inline bool read_f64_fast(PyObject* o, double& out) noexcept {
    if (PyFloat_CheckExact(o)) [[likely]] {
        out = PyFloat_AS_DOUBLE(o);
        return true;
    }
    out = PyFloat_AsDouble(o);
    return !(out == -1.0 && PyErr_Occurred());
}

bool read_oriented_box(
    PyObject* box_obj, double& cx, double& cy, double& h, double& w, double& l) noexcept {
    PyObject* center = PyObject_GetAttr(box_obj, g_geos.str_center);
    if (!center) return false;

    bool got_center = false;
#if defined(Py_T_OBJECT_EX)
    PyTypeObject* ctp = Py_TYPE(center);
    if (ctp != g_se2_read_cache.se2_tp && g_se2_read_cache.se2_tp == nullptr) {
        auto probe_off = [&](PyObject* attr) noexcept -> Py_ssize_t {
            PyObject* d = PyObject_GetAttr(reinterpret_cast<PyObject*>(ctp), attr);
            if (!d) { PyErr_Clear(); return -1; }
            Py_ssize_t off = -1;
            if (Py_TYPE(d) == &PyMemberDescr_Type) {
                const auto* md = reinterpret_cast<const PyMemberDescrObject*>(d);
                if (md->d_member != nullptr && md->d_member->type == Py_T_OBJECT_EX &&
                    md->d_member->flags == 0 && md->d_member->offset > 0) {
                    off = md->d_member->offset;
                }
            }
            Py_DECREF(d);
            return off;
        };
        const Py_ssize_t ox_o = probe_off(g_geos.str_x);
        const Py_ssize_t oy_o = probe_off(g_geos.str_y);
        const Py_ssize_t oh_o = probe_off(g_geos.str_heading);
        if (ox_o > 0 && oy_o > 0 && oh_o > 0) {
            g_se2_read_cache.se2_tp = ctp;
            g_se2_read_cache.off_x = ox_o;
            g_se2_read_cache.off_y = oy_o;
            g_se2_read_cache.off_h = oh_o;
        }
    }
    if (ctp == g_se2_read_cache.se2_tp && g_se2_read_cache.se2_tp != nullptr) [[likely]] {
        PyObject* ox = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(center) + g_se2_read_cache.off_x);
        PyObject* oy = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(center) + g_se2_read_cache.off_y);
        PyObject* oh = *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(center) + g_se2_read_cache.off_h);
        if (ox && oy && oh) [[likely]] {
            got_center = read_f64_fast(ox, cx) && read_f64_fast(oy, cy) && read_f64_fast(oh, h);
            Py_DECREF(center);
            if (!got_center) return false;
        }
    }
#endif
    if (!got_center) {
        PyObject* ox = PyObject_GetAttr(center, g_geos.str_x);
        PyObject* oy = PyObject_GetAttr(center, g_geos.str_y);
        PyObject* oh = PyObject_GetAttr(center, g_geos.str_heading);
        Py_DECREF(center);
        if (!ox || !oy || !oh) {
            Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oh);
            return false;
        }
        const bool ok_c = read_f64_fast(ox, cx) && read_f64_fast(oy, cy) && read_f64_fast(oh, h);
        Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh);
        if (!ok_c) return false;
    }

    PyObject* ow = PyObject_GetAttr(box_obj, g_geos.str_width);
    PyObject* ol = PyObject_GetAttr(box_obj, g_geos.str_length);
    if (!ow || !ol) {
        Py_XDECREF(ow); Py_XDECREF(ol);
        return false;
    }
    const bool ok_wl = read_f64_fast(ow, w) && read_f64_fast(ol, l);
    Py_DECREF(ow); Py_DECREF(ol);
    return ok_wl;
}

// Helper: materialize slot `idx` directly via GEOS C-API, updating geoms/lazy_spec/geom_map/poly_holder.
// Returns borrowed PyObject* geometry on success, nullptr on error.
PyObject* materialize_slot_geos(
    void* ctx,
    Py_ssize_t idx,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    PyObject* geom_map_dict,
    Py_ssize_t& lazy_delta,
    bool exact_mode) noexcept {
    PyObject* g_obj = PyList_GET_ITEM(geoms_list, idx);
    if (g_obj != Py_None) {
        return g_obj;
    }
    PyObject* spec = PyList_GET_ITEM(lazy_spec_list, idx);
    if (!spec || !PyTuple_Check(spec) || PyTuple_GET_SIZE(spec) < 2) {
        PyErr_SetString(PyExc_RuntimeError, "Invalid lazy_spec during C++ GEOS materialization");
        return nullptr;
    }
    PyObject* tag = PyTuple_GET_ITEM(spec, 0);
    PyObject* new_geom = nullptr;

    if (tag == g_geos.str_box_tag || PyUnicode_Compare(tag, g_geos.str_box_tag) == 0) {
        PyObject* box_obj = PyTuple_GET_ITEM(spec, 1);
        PyObject** dict_ptr = _PyObject_GetDictPtr(box_obj);
        PyObject* box_dict = dict_ptr ? *dict_ptr : nullptr;
        PyObject* cached = box_dict ? PyDict_GetItem(box_dict, g_geos.str_geometry) : nullptr;
        if (cached != nullptr) {
            Py_INCREF(cached);
            new_geom = cached;
        } else {
            // Check whether center attributes are plain float64/int; fall back to box.geometry for float32/non-finite.
            PyObject* center = PyObject_GetAttr(box_obj, g_geos.str_center);
            if (!center) return nullptr;
            PyObject* ox = PyObject_GetAttr(center, g_geos.str_x);
            PyObject* oy = PyObject_GetAttr(center, g_geos.str_y);
            PyObject* oh = PyObject_GetAttr(center, g_geos.str_heading);
            Py_DECREF(center);
            PyObject* ow = PyObject_GetAttr(box_obj, g_geos.str_width);
            PyObject* ol = PyObject_GetAttr(box_obj, g_geos.str_length);
            if (!ox || !oy || !oh || !ow || !ol) {
                Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oh); Py_XDECREF(ow); Py_XDECREF(ol);
                return nullptr;
            }
            const bool plain_f64 =
                (PyFloat_CheckExact(ox) || PyLong_CheckExact(ox)) &&
                (PyFloat_CheckExact(oy) || PyLong_CheckExact(oy)) &&
                (PyFloat_CheckExact(oh) || PyLong_CheckExact(oh)) &&
                (PyFloat_CheckExact(ow) || PyLong_CheckExact(ow)) &&
                (PyFloat_CheckExact(ol) || PyLong_CheckExact(ol));
            const double bx = PyFloat_AsDouble(ox);
            const double by = PyFloat_AsDouble(oy);
            const double bh = PyFloat_AsDouble(oh);
            const double bw = PyFloat_AsDouble(ow);
            const double bl = PyFloat_AsDouble(ol);
            Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oh); Py_DECREF(ow); Py_DECREF(ol);
            if (PyErr_Occurred()) {
                return nullptr;
            }
            void* raw = plain_f64 ? make_box_geos(ctx, bx, by, bh, bw, bl, exact_mode) : nullptr;
            if (!raw) {
                new_geom = PyObject_GetAttr(box_obj, g_geos.str_geometry);
                if (!new_geom) {
                    return nullptr;
                }
            } else {
                new_geom = g_geos.py_create_geom(raw, ctx);
                if (!new_geom) {
                    g_geos.geom_destroy(ctx, raw);
                    return nullptr;
                }
                if (box_dict != nullptr) {
                    if (PyDict_SetItem(box_dict, g_geos.str_geometry, new_geom) != 0) {
                        Py_DECREF(new_geom);
                        return nullptr;
                    }
                } else {
                    PyObject* materialized_dict = PyObject_GenericGetDict(box_obj, nullptr);
                    if (!materialized_dict) {
                        Py_DECREF(new_geom);
                        return nullptr;
                    }
                    const int set_ok = PyDict_SetItem(materialized_dict, g_geos.str_geometry, new_geom);
                    Py_DECREF(materialized_dict);
                    if (set_ok != 0) {
                        Py_DECREF(new_geom);
                        return nullptr;
                    }
                }
            }
        }
    } else if (tag == g_geos.str_idm_agent_tag || PyUnicode_Compare(tag, g_geos.str_idm_agent_tag) == 0) {
        // ("idm_agent", agent) written by math_exact batch propagator: materialize via agent.projected_footprint.
        PyObject* agent_obj = PyTuple_GET_ITEM(spec, 1);
        new_geom = PyObject_GetAttr(agent_obj, g_geos.str_projected_footprint);
        if (!new_geom) {
            return nullptr;
        }
    } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_corridor_rel") == 0) {
        if (PyTuple_GET_SIZE(spec) < 8) {
            PyErr_SetString(
                PyExc_RuntimeError,
                "Invalid exact_corridor_rel lazy_spec tuple size during C++ GEOS materialization");
            return nullptr;
        }
        PyObject* mat_fn = PyTuple_GET_ITEM(spec, 7);
        if (!PyCallable_Check(mat_fn)) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid materialize_fn in exact_corridor_rel lazy_spec");
            return nullptr;
        }
        new_geom = PyObject_CallNoArgs(mat_fn);
        if (!new_geom) {
            return nullptr;
        }
    } else if (PyUnicode_Check(tag) && PyUnicode_CompareWithASCIIString(tag, "exact_path_range") == 0) {
        if (PyTuple_GET_SIZE(spec) < 8) {
            PyErr_SetString(
                PyExc_RuntimeError,
                "Invalid exact_path_range lazy_spec tuple size during C++ GEOS materialization");
            return nullptr;
        }
        PyObject* inner = PyTuple_GET_ITEM(spec, 7);
        if (PyTuple_Check(inner) && PyTuple_GET_SIZE(inner) >= 2 &&
            (PyTuple_GET_ITEM(inner, 0) == g_geos.str_idm_agent_tag ||
             (PyUnicode_Check(PyTuple_GET_ITEM(inner, 0)) &&
              PyUnicode_Compare(PyTuple_GET_ITEM(inner, 0), g_geos.str_idm_agent_tag) == 0))) {
            new_geom = PyObject_GetAttr(PyTuple_GET_ITEM(inner, 1), g_geos.str_projected_footprint);
            if (!new_geom) {
                return nullptr;
            }
        } else if (PyCallable_Check(inner)) {
            new_geom = PyObject_CallNoArgs(inner);
            if (!new_geom) {
                return nullptr;
            }
        } else {
            // Fallback matching FastOccupancyIndex._materialize_spec: slice xy_arr to [start_p, end_p], flat-buffer, union box.
            PyObject* prog_obj = PyTuple_GET_ITEM(spec, 1);
            PyObject* pts_obj = PyTuple_GET_ITEM(spec, 2);
            double sp = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 3));
            double ep = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 4));
            const double half_w = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 5));
            PyObject* box_obj = PyTuple_GET_ITEM(spec, 6);
            if (PyErr_Occurred()) {
                return nullptr;
            }
            ScopedBuffer prog_buf;
            ScopedBuffer p_buf;
            if (!prog_buf.acquire(prog_obj) || !p_buf.acquire(pts_obj)) {
                return nullptr;
            }
            double bx = 0.0, by = 0.0, bh = 0.0, bw = 0.0, bl = 0.0;
            if (!read_oriented_box(box_obj, bx, by, bh, bw, bl)) {
                return nullptr;
            }
            const double* xy_ptr = static_cast<const double*>(p_buf.view.buf);
            Py_ssize_t xy_m = p_buf.view.shape[0];
            std::vector<double> sliced_buf;
            const Py_ssize_t pn = prog_buf.view.shape[0];
            if (pn >= 2 && pn == xy_m) {
                const double* prog_ptr = static_cast<const double*>(prog_buf.view.buf);
                const double p_lo = prog_ptr[0];
                const double p_hi = prog_ptr[pn - 1];
                if (!(sp > p_lo)) {
                    sp = p_lo;
                } else if (sp > p_hi) {
                    sp = p_hi;
                }
                if (!(ep > p_lo)) {
                    ep = p_lo;
                } else if (ep > p_hi) {
                    ep = p_hi;
                }
                if (ep < sp) {
                    ep = sp;
                }
                xy_ptr = slice_path_range_tl(prog_ptr, xy_ptr, pn, sp, ep, sliced_buf, xy_m);
            }
            void* raw = make_idm_footprint_geos(
                ctx,
                xy_ptr,
                xy_m,
                half_w,
                bx, by, bh, bw, bl,
                2,
                exact_mode);
            if (!raw) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS exact_path_range footprint materialization failed");
                return nullptr;
            }
            new_geom = g_geos.py_create_geom(raw, ctx);
            if (!new_geom) {
                g_geos.geom_destroy(ctx, raw);
                return nullptr;
            }
        }
    } else {
        // ("idm", pts_xy, half_w, box, poly_holder)
        if (PyTuple_GET_SIZE(spec) < 5) {
            PyErr_SetString(PyExc_RuntimeError, "Invalid idm lazy_spec tuple size during C++ GEOS materialization");
            return nullptr;
        }
        PyObject* pts_obj = PyTuple_GET_ITEM(spec, 1);
        const double half_w = PyFloat_AsDouble(PyTuple_GET_ITEM(spec, 2));
        PyObject* box_obj = PyTuple_GET_ITEM(spec, 3);
        PyObject* holder = PyTuple_GET_ITEM(spec, 4);
        if (PyErr_Occurred() || !PyList_Check(holder) || PyList_GET_SIZE(holder) < 1) {
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_RuntimeError, "Invalid poly_holder in idm lazy_spec");
            }
            return nullptr;
        }
        PyObject* cached = PyList_GET_ITEM(holder, 0);
        if (cached != Py_None) {
            Py_INCREF(cached);
            new_geom = cached;
        } else {
            ScopedBuffer p_buf;
            if (!p_buf.acquire(pts_obj)) {
                return nullptr;
            }
            double bx = 0.0, by = 0.0, bh = 0.0, bw = 0.0, bl = 0.0;
            if (!read_oriented_box(box_obj, bx, by, bh, bw, bl)) {
                return nullptr;
            }
            void* raw = make_idm_footprint_geos(
                ctx,
                static_cast<const double*>(p_buf.view.buf),
                p_buf.view.shape[0],
                half_w,
                bx, by, bh, bw, bl,
                2,
                exact_mode);
            if (!raw) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS idm footprint materialization failed");
                return nullptr;
            }
            new_geom = g_geos.py_create_geom(raw, ctx);
            if (!new_geom) {
                g_geos.geom_destroy(ctx, raw);
                return nullptr;
            }
            Py_INCREF(new_geom);
            PyList_SetItem(holder, 0, new_geom);  // steals ref
        }
    }

    PyObject* gid = PyList_GET_ITEM(ids_list, idx);
    if (PyDict_SetItem(geom_map_dict, gid, new_geom) != 0) {
        Py_DECREF(new_geom);
        return nullptr;
    }
    // Keep lazy_spec_list[idx] intact so cross-mode switches can cleanly re-materialize from the source spec.
    PyList_SetItem(geoms_list, idx, new_geom);     // steals ref to new_geom
    lazy_delta -= 1;
    return new_geom;  // borrowed from geoms_list[idx]
}

// Build a temporary GEOS LineString or MultiLineString from coalesced vertex runs of q_pts.
void* make_local_ls_geos(
    void* ctx,
    const double* q_pts,
    const std::vector<std::pair<Py_ssize_t, Py_ssize_t>>& runs) noexcept {
    if (runs.empty()) {
        return nullptr;
    }
    if (runs.size() == 1) {
        const Py_ssize_t vs = runs[0].first;
        const Py_ssize_t nv = runs[0].second - vs + 1;
        void* cs = make_coordseq_xy(ctx, q_pts + 2 * vs, static_cast<unsigned int>(nv));
        if (!cs) return nullptr;
        void* ls = g_geos.create_linestring(ctx, cs);
        if (!ls) {
            return nullptr;
        }
        return ls;
    }
    std::vector<void*> parts;
    parts.reserve(runs.size());
    for (const auto& run : runs) {
        const Py_ssize_t vs = run.first;
        const Py_ssize_t nv = run.second - vs + 1;
        void* cs = make_coordseq_xy(ctx, q_pts + 2 * vs, static_cast<unsigned int>(nv));
        if (!cs) {
            for (void* p : parts) g_geos.geom_destroy(ctx, p);
            return nullptr;
        }
        void* ls = g_geos.create_linestring(ctx, cs);
        if (!ls) {
            for (void* p : parts) g_geos.geom_destroy(ctx, p);
            return nullptr;
        }
        parts.push_back(ls);
    }
    void* mls = g_geos.create_collection(
        ctx, 5 /* GEOS_MULTILINESTRING */, parts.data(), static_cast<unsigned int>(parts.size()));
    if (!mls) {
        return nullptr;
    }
    return mls;
}

struct PrepCacheSlot {
    const void* raw_g{nullptr};
    const void* prep{nullptr};
    PyObject* owner{nullptr};
    uint64_t tick{0};
};

struct PrepGeomCache {
    static constexpr size_t kSets = 32;
    static constexpr size_t kWays = 4;
    uint64_t tick{0};
    PrepCacheSlot slots[kSets * kWays];
};

static const char* kPrepCacheCapsuleName = "nuplan._fast.geos_prep_cache";
static const char* kPrepCacheDictKey = "_nuplan_fast_geos_prep_cache";

void prep_geom_cache_destructor(PyObject* cap) {
    auto* cache = static_cast<PrepGeomCache*>(PyCapsule_GetPointer(cap, kPrepCacheCapsuleName));
    if (!cache) return;
    void* ctx = (g_geos.state == 1 && g_geos.py_init_ctx && g_geos.prep_destroy) ? g_geos.py_init_ctx() : nullptr;
    for (auto& s : cache->slots) {
        if (s.prep && ctx) {
            g_geos.prep_destroy(ctx, s.prep);
        }
        s.prep = nullptr;
        s.raw_g = nullptr;
        Py_XDECREF(s.owner);
        s.owner = nullptr;
    }
    delete cache;
}

const void* get_cached_prepared_geos(void* ctx, PyObject* owner_py, const void* raw_g) noexcept {
    if (!g_geos.prep_create || !g_geos.prep_destroy || !raw_g || !owner_py) {
        return nullptr;
    }
    PyObject* tdict = PyThreadState_GetDict();
    if (!tdict) {
        return nullptr;
    }
    PyObject* cap = PyDict_GetItemString(tdict, kPrepCacheDictKey);
    PrepGeomCache* cache = nullptr;
    if (cap != nullptr) {
        cache = static_cast<PrepGeomCache*>(PyCapsule_GetPointer(cap, kPrepCacheCapsuleName));
    } else {
        cache = new (std::nothrow) PrepGeomCache();
        if (!cache) return nullptr;
        PyObject* new_cap = PyCapsule_New(cache, kPrepCacheCapsuleName, prep_geom_cache_destructor);
        if (!new_cap) {
            PyErr_Clear();
            delete cache;
            return nullptr;
        }
        const int rc = PyDict_SetItemString(tdict, kPrepCacheDictKey, new_cap);
        Py_DECREF(new_cap);
        if (rc != 0) {
            PyErr_Clear();
            return nullptr;
        }
    }
    if (!cache) return nullptr;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(raw_g);
    const size_t set_idx = ((addr >> 4) ^ (addr >> 11)) & (PrepGeomCache::kSets - 1);
    const size_t base = set_idx * PrepGeomCache::kWays;

    size_t victim = base;
    uint64_t min_tick = std::numeric_limits<uint64_t>::max();
    for (size_t w = 0; w < PrepGeomCache::kWays; ++w) {
        auto& s = cache->slots[base + w];
        if (s.raw_g == raw_g && s.owner == owner_py && s.prep != nullptr) {
            s.tick = ++cache->tick;
            return s.prep;
        }
        if (s.prep == nullptr) {
            victim = base + w;
            min_tick = 0;
        } else if (s.tick < min_tick) {
            min_tick = s.tick;
            victim = base + w;
        }
    }

    const void* pg = g_geos.prep_create(ctx, raw_g);
    if (!pg) {
        return nullptr;
    }
    auto& dst = cache->slots[victim];
    if (dst.prep != nullptr) {
        g_geos.prep_destroy(ctx, dst.prep);
    }
    Py_XDECREF(dst.owner);
    Py_INCREF(owner_py);
    dst.raw_g = raw_g;
    dst.prep = pg;
    dst.owner = owner_py;
    dst.tick = ++cache->tick;
    return pg;
}

int strtree_confirmed_dist_cb(const void* a, const void* b, double* dist, void* userdata) noexcept {
    const auto* ha = static_cast<const ConfirmedHit*>(a);
    const auto* hb = static_cast<const ConfirmedHit*>(b);
    return g_geos.distance(userdata, ha->cand_g, hb->cand_g, dist);
}

// ---------------------------------------------------------------------------
// Zero-Point-allocation C++20 map layer spatial index (GeosLayerIndex)
// ---------------------------------------------------------------------------
namespace {

static const char* kGeosLayerIndexCapsuleName = "nuplan._fast.geos_layer_index";

inline void* make_point_geos(void* ctx, double x, double y) noexcept {
    if (g_geos.create_point_xy != nullptr) {
        return g_geos.create_point_xy(ctx, x, y);
    }
    if (g_geos.create_point != nullptr) {
        void* cs = g_geos.cs_create(ctx, 1, 2);
        if (!cs) return nullptr;
        if (!g_geos.cs_set_xy(ctx, cs, 0, x, y)) {
            g_geos.cs_destroy(ctx, cs);
            return nullptr;
        }
        return g_geos.create_point(ctx, cs);
    }
    return nullptr;
}

[[maybe_unused]] inline double point_aabb_dist_sq(double x, double y, double x0, double y0, double x1, double y1) noexcept {
    const double dx = (x < x0) ? (x0 - x) : ((x > x1) ? (x - x1) : 0.0);
    const double dy = (y < y0) ? (y0 - y) : ((y > y1) ? (y - y1) : 0.0);
    return dx * dx + dy * dy;
}

struct FlatRing {
    uint32_t xy_off{0};
    uint32_t n_pts{0};
    double minx{0.0}, miny{0.0}, maxx{0.0}, maxy{0.0};
};

struct FlatPoly {
    uint32_t ring_start{0};
    uint32_t n_rings{0};
    double minx{0.0}, miny{0.0}, maxx{0.0}, maxy{0.0};
};

struct FlatGeomSpan {
    uint32_t poly_start{0};
    uint32_t n_polys{0};
    uint8_t is_flat{0};  // 1 = exact pure-C++ polygon/multipolygon
};

struct FlatBvhNode {
    double minx{0.0}, miny{0.0}, maxx{0.0}, maxy{0.0};
    int32_t left{-1};    // internal: left child index; leaf: -(start + 1)
    int32_t right{0};    // internal: right child index; leaf: count
};

struct GeosLayerIndex {
    PyObject* geoms_keepalive{nullptr};  // strong ref to sequence of Shapely geometries
    Py_ssize_t n{0};
    Py_ssize_t n_valid{0};
    std::vector<const void*> raw_geoms;
    std::vector<const void*> preps;
    std::vector<double> aabbs;      // 4 * n: [xmin, ymin, xmax, ymax]
    std::vector<double> blk_aabbs;  // 4 * ((n + 7) / 8)
    void* strtree{nullptr};

    // Pure-C++ flat polygon & BVH acceleration (zero GEOSPoint/GEOSDistance/STRtree calls!)
    std::vector<double> ring_xy;
    std::vector<FlatRing> rings;
    std::vector<FlatPoly> polys;
    std::vector<FlatGeomSpan> geom_spans;
    std::vector<FlatBvhNode> bvh_nodes;
    std::vector<Py_ssize_t> bvh_prims;

    const void* get_or_prepare(void* ctx, Py_ssize_t idx) noexcept {
        const void* pg = preps[static_cast<size_t>(idx)];
        if (pg != nullptr) {
            return pg;
        }
        const void* g = raw_geoms[static_cast<size_t>(idx)];
        if (!g || !g_geos.prep_create) {
            return nullptr;
        }
        pg = g_geos.prep_create(ctx, g);
        preps[static_cast<size_t>(idx)] = pg;
        return pg;
    }
};

// Extract one linear ring into idx->ring_xy and idx->rings. Returns false on empty/invalid ring.
static bool extract_flat_ring(void* ctx, const void* ring_g, GeosLayerIndex* idx, FlatRing& out) noexcept {
    if (!ring_g || !g_geos.get_coord_seq || !g_geos.cs_get_size || !g_geos.cs_copy_to_buf) {
        return false;
    }
    const void* cs = g_geos.get_coord_seq(ctx, ring_g);
    if (!cs) return false;
    unsigned int sz = 0;
    if (!g_geos.cs_get_size(ctx, cs, &sz) || sz < 4) {
        return false;
    }
    const size_t base = idx->ring_xy.size();
    idx->ring_xy.resize(base + 2 * static_cast<size_t>(sz));
    double* dst = idx->ring_xy.data() + base;
    if (!g_geos.cs_copy_to_buf(ctx, cs, dst, 0, 0)) {
        idx->ring_xy.resize(base);
        return false;
    }
    double x0 = dst[0], x1 = dst[0], y0 = dst[1], y1 = dst[1];
    if (!std::isfinite(x0) || !std::isfinite(y0)) {
        idx->ring_xy.resize(base);
        return false;
    }
    for (unsigned int k = 1; k < sz; ++k) {
        const double x = dst[2 * k], y = dst[2 * k + 1];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            idx->ring_xy.resize(base);
            return false;
        }
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
    }
    out.xy_off = static_cast<uint32_t>(base);
    out.n_pts = static_cast<uint32_t>(sz);
    out.minx = x0; out.miny = y0; out.maxx = x1; out.maxy = y1;
    return true;
}

static bool extract_flat_single_poly(void* ctx, const void* poly_g, GeosLayerIndex* idx) noexcept {
    if (!g_geos.get_exterior_ring || !g_geos.get_num_interior_rings) return false;
    const void* ext_g = g_geos.get_exterior_ring(ctx, poly_g);
    const size_t r_start = idx->rings.size();
    const size_t xy_mark = idx->ring_xy.size();
    FlatRing ext_r{};
    if (!extract_flat_ring(ctx, ext_g, idx, ext_r)) {
        idx->ring_xy.resize(xy_mark);
        return false;
    }
    idx->rings.push_back(ext_r);
    const int n_holes = g_geos.get_num_interior_rings(ctx, poly_g);
    if (n_holes < 0) {
        idx->rings.resize(r_start);
        idx->ring_xy.resize(xy_mark);
        return false;
    }
    for (int h = 0; h < n_holes; ++h) {
        if (!g_geos.get_interior_ring_n) {
            idx->rings.resize(r_start);
            idx->ring_xy.resize(xy_mark);
            return false;
        }
        const void* hg = g_geos.get_interior_ring_n(ctx, poly_g, h);
        FlatRing hr{};
        if (!extract_flat_ring(ctx, hg, idx, hr)) {
            idx->rings.resize(r_start);
            idx->ring_xy.resize(xy_mark);
            return false;
        }
        idx->rings.push_back(hr);
    }
    idx->polys.push_back(FlatPoly{
        .ring_start = static_cast<uint32_t>(r_start),
        .n_rings = static_cast<uint32_t>(idx->rings.size() - r_start),
        .minx = ext_r.minx,
        .miny = ext_r.miny,
        .maxx = ext_r.maxx,
        .maxy = ext_r.maxy,
    });
    return true;
}

static void extract_flat_geom(void* ctx, const void* raw_g, GeosLayerIndex* idx, FlatGeomSpan& span) noexcept {
    span = FlatGeomSpan{0, 0, 0};
    if (!raw_g || !g_geos.geom_type_id) return;
    const int tid = g_geos.geom_type_id(ctx, raw_g);
    const size_t p_start = idx->polys.size();
    const size_t r_mark = idx->rings.size();
    const size_t xy_mark = idx->ring_xy.size();
    if (tid == 3) {  // GEOS_POLYGON
        if (!extract_flat_single_poly(ctx, raw_g, idx)) {
            idx->polys.resize(p_start);
            idx->rings.resize(r_mark);
            idx->ring_xy.resize(xy_mark);
            return;
        }
    } else if (tid == 6) {  // GEOS_MULTIPOLYGON
        if (!g_geos.get_num_geometries || !g_geos.get_geometry_n) return;
        const int ng = g_geos.get_num_geometries(ctx, raw_g);
        if (ng <= 0) return;
        for (int j = 0; j < ng; ++j) {
            const void* sub = g_geos.get_geometry_n(ctx, raw_g, j);
            if (!sub || g_geos.geom_type_id(ctx, sub) != 3 || !extract_flat_single_poly(ctx, sub, idx)) {
                idx->polys.resize(p_start);
                idx->rings.resize(r_mark);
                idx->ring_xy.resize(xy_mark);
                return;
            }
        }
    } else {
        return;
    }
    span.poly_start = static_cast<uint32_t>(p_start);
    span.n_polys = static_cast<uint32_t>(idx->polys.size() - p_start);
    span.is_flat = (span.n_polys > 0) ? 1 : 0;
}

// Single-pass ray-cast + minimum squared edge distance for one ring.
static inline void ring_pip_and_dist2(
    const double* xy, uint32_t n_pts, double x, double y, bool& out_inside, double& out_min_d2) noexcept {
    bool inside = false;
    double min_d2 = std::numeric_limits<double>::infinity();
    for (uint32_t k = 0; k + 1 < n_pts; ++k) {
        const double x0 = xy[2 * k], y0 = xy[2 * k + 1];
        const double x1 = xy[2 * k + 2], y1 = xy[2 * k + 3];
        const double dx = x1 - x0;
        const double dy = y1 - y0;
        const double px = x - x0;
        const double py = y - y0;
        const double l2 = dx * dx + dy * dy;
        double t = (l2 > 0.0) ? ((px * dx + py * dy) / l2) : 0.0;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
        const double ex = px - t * dx;
        const double ey = py - t * dy;
        const double d2 = ex * ex + ey * ey;
        if (d2 < min_d2) min_d2 = d2;
        if ((y0 > y) != (y1 > y)) {
            const double x_int = x0 + (y - y0) * dx / dy;
            if (x < x_int) inside = !inside;
        }
    }
    out_inside = inside;
    out_min_d2 = min_d2;
}

// Pure-C++ strict interior containment matching GEOSPreparedContainsXY.
// Returns: 1 = strictly inside, 0 = strictly outside, -1 = boundary-near (<1e-9m) or non-flat (use GEOS).
static inline int flat_geom_contains_xy(const GeosLayerIndex* idx, Py_ssize_t gi, double x, double y) noexcept {
    const auto& span = idx->geom_spans[static_cast<size_t>(gi)];
    if (!span.is_flat) return -1;
    const double* xy_base = idx->ring_xy.data();
    bool boundary_near = false;
    for (uint32_t pi = 0; pi < span.n_polys; ++pi) {
        const auto& poly = idx->polys[span.poly_start + pi];
        if (x < poly.minx - 1e-8 || x > poly.maxx + 1e-8 ||
            y < poly.miny - 1e-8 || y > poly.maxy + 1e-8) {
            continue;
        }
        const auto& ext = idx->rings[poly.ring_start];
        bool in_ext = false;
        double d2_ext = 0.0;
        ring_pip_and_dist2(xy_base + ext.xy_off, ext.n_pts, x, y, in_ext, d2_ext);
        if (!(d2_ext > 1e-18)) {
            boundary_near = true;
            continue;
        }
        if (!in_ext) continue;
        bool in_hole = false;
        bool hole_near = false;
        for (uint32_t hi = 1; hi < poly.n_rings; ++hi) {
            const auto& hr = idx->rings[poly.ring_start + hi];
            if (x < hr.minx - 1e-8 || x > hr.maxx + 1e-8 ||
                y < hr.miny - 1e-8 || y > hr.maxy + 1e-8) {
                continue;
            }
            bool ih = false;
            double d2_h = 0.0;
            ring_pip_and_dist2(xy_base + hr.xy_off, hr.n_pts, x, y, ih, d2_h);
            if (!(d2_h > 1e-18)) {
                hole_near = true;
                break;
            }
            if (ih) {
                in_hole = true;
                break;
            }
        }
        if (hole_near) {
            boundary_near = true;
            continue;
        }
        if (!in_hole) {
            return 1;
        }
    }
    return boundary_near ? -1 : 0;
}

// Pure-C++ point-to-polygon distance (0.0 if inside/on boundary). Returns false to fall back to GEOS.
static inline bool flat_geom_dist_xy(
    const GeosLayerIndex* idx, Py_ssize_t gi, double x, double y, double& out_dist) noexcept {
    const auto& span = idx->geom_spans[static_cast<size_t>(gi)];
    if (!span.is_flat) return false;
    const double* xy_base = idx->ring_xy.data();
    double best_d2 = std::numeric_limits<double>::infinity();
    for (uint32_t pi = 0; pi < span.n_polys; ++pi) {
        const auto& poly = idx->polys[span.poly_start + pi];
        const double dx = (x < poly.minx) ? (poly.minx - x) : ((x > poly.maxx) ? (x - poly.maxx) : 0.0);
        const double dy = (y < poly.miny) ? (poly.miny - y) : ((y > poly.maxy) ? (y - poly.maxy) : 0.0);
        const double lb2 = dx * dx + dy * dy;
        if (lb2 > best_d2 && std::isfinite(best_d2)) continue;
        const auto& ext = idx->rings[poly.ring_start];
        bool in_ext = false;
        double d2_ext = 0.0;
        ring_pip_and_dist2(xy_base + ext.xy_off, ext.n_pts, x, y, in_ext, d2_ext);
        if (in_ext) {
            if (!(d2_ext > 1e-18)) {
                return false;  // boundary-near: exact GEOS tie/zero semantics
            }
            bool in_hole = false;
            double hole_d2 = std::numeric_limits<double>::infinity();
            for (uint32_t hi = 1; hi < poly.n_rings; ++hi) {
                const auto& hr = idx->rings[poly.ring_start + hi];
                if (x < hr.minx - 1e-8 || x > hr.maxx + 1e-8 ||
                    y < hr.miny - 1e-8 || y > hr.maxy + 1e-8) {
                    continue;
                }
                bool ih = false;
                double d2_h = 0.0;
                ring_pip_and_dist2(xy_base + hr.xy_off, hr.n_pts, x, y, ih, d2_h);
                if (!(d2_h > 1e-18)) return false;
                if (ih) {
                    in_hole = true;
                    if (d2_h < hole_d2) hole_d2 = d2_h;
                }
            }
            if (!in_hole) {
                out_dist = 0.0;
                return true;
            }
            if (hole_d2 < best_d2) best_d2 = hole_d2;
        } else {
            if (d2_ext < best_d2) best_d2 = d2_ext;
        }
    }
    if (!std::isfinite(best_d2) || best_d2 <= 1e-290) {
        return false;  // subnormal or degenerate: exact GEOS fallback
    }
    out_dist = std::sqrt(best_d2);
    return true;
}

static int32_t build_flat_bvh_rec(GeosLayerIndex* idx, size_t lo, size_t hi) noexcept {
    const int32_t node_id = static_cast<int32_t>(idx->bvh_nodes.size());
    idx->bvh_nodes.push_back(FlatBvhNode{});
    const double* ab = idx->aabbs.data();
    double x0 = std::numeric_limits<double>::infinity();
    double y0 = std::numeric_limits<double>::infinity();
    double x1 = -std::numeric_limits<double>::infinity();
    double y1 = -std::numeric_limits<double>::infinity();
    for (size_t k = lo; k < hi; ++k) {
        const double* g = ab + 4 * idx->bvh_prims[k];
        if (g[0] < x0) x0 = g[0];
        if (g[1] < y0) y0 = g[1];
        if (g[2] > x1) x1 = g[2];
        if (g[3] > y1) y1 = g[3];
    }
    const size_t count = hi - lo;
    if (count <= 8) {
        auto& nd = idx->bvh_nodes[static_cast<size_t>(node_id)];
        nd.minx = x0; nd.miny = y0; nd.maxx = x1; nd.maxy = y1;
        nd.left = -static_cast<int32_t>(lo + 1);
        nd.right = static_cast<int32_t>(count);
        return node_id;
    }
    const bool split_x = (x1 - x0) >= (y1 - y0);
    const size_t mid = lo + count / 2;
    std::nth_element(
        idx->bvh_prims.begin() + static_cast<ptrdiff_t>(lo),
        idx->bvh_prims.begin() + static_cast<ptrdiff_t>(mid),
        idx->bvh_prims.begin() + static_cast<ptrdiff_t>(hi),
        [ab, split_x](Py_ssize_t a, Py_ssize_t b) noexcept {
            const double ca = split_x ? (ab[4 * a] + ab[4 * a + 2]) : (ab[4 * a + 1] + ab[4 * a + 3]);
            const double cb = split_x ? (ab[4 * b] + ab[4 * b + 2]) : (ab[4 * b + 1] + ab[4 * b + 3]);
            return ca < cb;
        });
    const int32_t lc = build_flat_bvh_rec(idx, lo, mid);
    const int32_t rc = build_flat_bvh_rec(idx, mid, hi);
    auto& nd = idx->bvh_nodes[static_cast<size_t>(node_id)];
    nd.minx = x0; nd.miny = y0; nd.maxx = x1; nd.maxy = y1;
    nd.left = lc;
    nd.right = rc;
    return node_id;
}

static inline bool layer_geom_contains_xy(void* ctx, GeosLayerIndex* idx, Py_ssize_t ci, double x, double y) noexcept {
    const int fc = flat_geom_contains_xy(idx, ci, x, y);
    if (fc >= 0) [[likely]] {
        return fc == 1;
    }
    const void* pg = idx->get_or_prepare(ctx, ci);
    return pg != nullptr && g_geos.prep_contains_xy(ctx, pg, x, y) == 1;
}

void geos_layer_index_destructor(PyObject* cap) {
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return;
    void* ctx = (g_geos.state == 1 && g_geos.py_init_ctx) ? g_geos.py_init_ctx() : nullptr;
    if (ctx) {
        if (idx->strtree && g_geos.strtree_destroy) {
            g_geos.strtree_destroy(ctx, idx->strtree);
        }
        if (g_geos.prep_destroy) {
            for (const void* pg : idx->preps) {
                if (pg) g_geos.prep_destroy(ctx, pg);
            }
        }
    }
    idx->strtree = nullptr;
    Py_XDECREF(idx->geoms_keepalive);
    idx->geoms_keepalive = nullptr;
    delete idx;
}

// Collect AABB-hitting candidate indices into `cands` using pure-C++ BVH or 8-wide block AABBs (ZERO GEOS calls!).
void layer_collect_point_candidates(
    void* /*ctx*/, GeosLayerIndex* idx, double x, double y, std::vector<Py_ssize_t>& cands) noexcept {
    cands.clear();
    const double* ab = idx->aabbs.data();
    if (!idx->bvh_nodes.empty()) {
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        const auto* nodes = idx->bvh_nodes.data();
        const auto* prims = idx->bvh_prims.data();
        while (sp > 0) {
            const auto& nd = nodes[stack[--sp]];
            if (x < nd.minx || x > nd.maxx || y < nd.miny || y > nd.maxy) continue;
            if (nd.left < 0) {
                const size_t start = static_cast<size_t>(-(nd.left + 1));
                const size_t end = start + static_cast<size_t>(nd.right);
                for (size_t k = start; k < end; ++k) {
                    const Py_ssize_t i = prims[k];
                    const double* gi = ab + 4 * i;
                    if (x >= gi[0] && x <= gi[2] && y >= gi[1] && y <= gi[3]) {
                        cands.push_back(i);
                    }
                }
            } else {
                if (sp + 2 <= 64) {
                    stack[sp++] = nd.right;
                    stack[sp++] = nd.left;
                }
            }
        }
        return;
    }
    const Py_ssize_t n = idx->n;
    const double* bab = idx->blk_aabbs.data();
    const Py_ssize_t n_blk = (n + 7) / 8;
    for (Py_ssize_t b = 0; b < n_blk; ++b) {
        const double* bb = bab + 4 * b;
        if (x < bb[0] || x > bb[2] || y < bb[1] || y > bb[3]) {
            continue;
        }
        const Py_ssize_t i0 = b * 8;
        const Py_ssize_t i1 = std::min(i0 + 8, n);
        for (Py_ssize_t i = i0; i < i1; ++i) {
            const double* gi = ab + 4 * i;
            if (x >= gi[0] && x <= gi[2] && y >= gi[1] && y <= gi[3]) {
                cands.push_back(i);
            }
        }
    }
}

// Exact underflow- and overflow-safe Euclidean distance from point (x, y) to AABB [x0, x1] x [y0, y1].
static inline double point_aabb_dist_exact(
    double x, double y, double x0, double y0, double x1, double y1) noexcept {
    const double dx = (x < x0) ? (x0 - x) : ((x > x1) ? (x - x1) : 0.0);
    const double dy = (y < y0) ? (y0 - y) : ((y > y1) ? (y - y1) : 0.0);
    if (dx == 0.0) return dy;
    if (dy == 0.0) return dx;
    const double d2 = dx * dx + dy * dy;
    return (d2 > 0.0 && std::isfinite(d2)) ? std::sqrt(d2) : std::hypot(dx, dy);
}

bool layer_nearest_point_raw(
    void* ctx, GeosLayerIndex* idx, double x, double y, Py_ssize_t& out_idx, double& out_dist) noexcept {
    if (idx->n_valid == 0 || !std::isfinite(x) || !std::isfinite(y)) {
        return false;
    }
    void* pt_g = nullptr;
    auto eval_dist = [&](Py_ssize_t ci, double& out_d) noexcept -> bool {
        if (flat_geom_dist_xy(idx, ci, x, y, out_d)) [[likely]] {
            return true;
        }
        const void* g = idx->raw_geoms[static_cast<size_t>(ci)];
        if (!g) return false;
        if (!pt_g) {
            pt_g = make_point_geos(ctx, x, y);
            if (!pt_g) return false;
        }
        return g_geos.distance(ctx, pt_g, g, &out_d) != 0;
    };
    auto cleanup_pt = [&]() noexcept {
        if (pt_g) {
            g_geos.geom_destroy(ctx, pt_g);
            pt_g = nullptr;
        }
    };

    thread_local std::vector<Py_ssize_t> cands;
    layer_collect_point_candidates(ctx, idx, x, y, cands);
    if (!cands.empty()) {
        if (cands.size() > 1 && !idx->bvh_nodes.empty()) {
            std::sort(cands.begin(), cands.end());
        }
        for (size_t pos = 0; pos < cands.size(); ++pos) {
            const Py_ssize_t ci = cands[pos];
            if (layer_geom_contains_xy(ctx, idx, ci, x, y)) {
                if (pos == 0) {
                    cleanup_pt();
                    out_idx = ci;
                    out_dist = 0.0;
                    return true;
                }
                // Check earlier AABB-hitting candidates (ascending row index) for boundary touch (dist == 0.0)
                for (size_t prev = 0; prev < pos; ++prev) {
                    const Py_ssize_t pi = cands[prev];
                    double d = 0.0;
                    if (eval_dist(pi, d) && d == 0.0) {
                        cleanup_pt();
                        out_idx = pi;
                        out_dist = 0.0;
                        return true;
                    }
                }
                cleanup_pt();
                out_idx = ci;
                out_dist = 0.0;
                return true;
            }
        }
    }

    double best_d = std::numeric_limits<double>::infinity();
    Py_ssize_t best_i = -1;
    // Check AABB-containing candidates first (catches exact boundary touch d == 0.0 in ascending row order).
    for (Py_ssize_t ci : cands) {
        double d = 0.0;
        if (eval_dist(ci, d)) {
            if (d < best_d || (d == best_d && (best_i < 0 || ci < best_i))) {
                best_d = d;
                best_i = ci;
                if (best_d == 0.0) {
                    cleanup_pt();
                    out_idx = best_i;
                    out_dist = 0.0;
                    return true;
                }
            }
        }
    }

    const double* ab = idx->aabbs.data();
    if (!idx->bvh_nodes.empty()) {
        // Pure-C++ BVH branch-and-bound nearest query with exact ascending row-index tie-breaking (ZERO GEOSPoint!).
        struct StackItem { int32_t node; double lb; };
        StackItem stack[128];
        int sp = 0;
        const auto* nodes = idx->bvh_nodes.data();
        const auto* prims = idx->bvh_prims.data();
        const double root_lb = point_aabb_dist_exact(x, y, nodes[0].minx, nodes[0].miny, nodes[0].maxx, nodes[0].maxy);
        if (root_lb <= best_d) {
            stack[sp++] = StackItem{0, root_lb};
        }
        while (sp > 0) {
            const auto item = stack[--sp];
            if (item.lb > best_d) continue;
            const auto& nd = nodes[item.node];
            if (nd.left < 0) {
                const size_t start = static_cast<size_t>(-(nd.left + 1));
                const size_t end = start + static_cast<size_t>(nd.right);
                for (size_t k = start; k < end; ++k) {
                    const Py_ssize_t i = prims[k];
                    const double* gi = ab + 4 * i;
                    if (x >= gi[0] && x <= gi[2] && y >= gi[1] && y <= gi[3]) continue;
                    const double lb = point_aabb_dist_exact(x, y, gi[0], gi[1], gi[2], gi[3]);
                    if (lb > best_d) continue;
                    double d = 0.0;
                    if (eval_dist(i, d)) {
                        if (d < best_d || (d == best_d && (best_i < 0 || i < best_i))) {
                            best_d = d;
                            best_i = i;
                        }
                    }
                }
            } else {
                const auto& nl = nodes[nd.left];
                const auto& nr = nodes[nd.right];
                const double lbl = point_aabb_dist_exact(x, y, nl.minx, nl.miny, nl.maxx, nl.maxy);
                const double lbr = point_aabb_dist_exact(x, y, nr.minx, nr.miny, nr.maxx, nr.maxy);
                // Push farther child first so closer child is popped & tightens best_d first!
                if (lbl <= lbr) {
                    if (lbr <= best_d && sp < 128) stack[sp++] = StackItem{nd.right, lbr};
                    if (lbl <= best_d && sp < 128) stack[sp++] = StackItem{nd.left, lbl};
                } else {
                    if (lbl <= best_d && sp < 128) stack[sp++] = StackItem{nd.left, lbl};
                    if (lbr <= best_d && sp < 128) stack[sp++] = StackItem{nd.right, lbr};
                }
            }
        }
        cleanup_pt();
        if (best_i < 0 || !std::isfinite(best_d)) {
            return false;
        }
        out_idx = best_i;
        out_dist = best_d;
        return true;
    }

    // Small layer (n <= 64): exact underflow-safe AABB branch-and-bound with stable tie-breaking.
    thread_local std::vector<std::pair<double, Py_ssize_t>> cand_d;
    cand_d.clear();
    const Py_ssize_t n = idx->n;
    const double* bab = idx->blk_aabbs.data();
    const Py_ssize_t n_blk = (n + 7) / 8;

    for (Py_ssize_t b = 0; b < n_blk; ++b) {
        const double* bb = bab + 4 * b;
        if (std::isnan(bb[0])) continue;
        if (point_aabb_dist_exact(x, y, bb[0], bb[1], bb[2], bb[3]) > best_d) {
            continue;
        }
        const Py_ssize_t i0 = b * 8;
        const Py_ssize_t i1 = std::min(i0 + 8, n);
        for (Py_ssize_t i = i0; i < i1; ++i) {
            if (!idx->raw_geoms[static_cast<size_t>(i)]) continue;
            const double* gi = ab + 4 * i;
            if (x >= gi[0] && x <= gi[2] && y >= gi[1] && y <= gi[3]) {
                continue;
            }
            const double lb = point_aabb_dist_exact(x, y, gi[0], gi[1], gi[2], gi[3]);
            if (lb <= best_d) {
                cand_d.emplace_back(lb, i);
            }
        }
    }
    std::sort(cand_d.begin(), cand_d.end());
    for (const auto& [lb, ci] : cand_d) {
        if (lb > best_d) {
            break;
        }
        double d = 0.0;
        if (eval_dist(ci, d)) {
            if (d < best_d || (d == best_d && (best_i < 0 || ci < best_i))) {
                best_d = d;
                best_i = ci;
            }
        }
    }
    cleanup_pt();
    if (best_i < 0 || !std::isfinite(best_d)) {
        return false;
    }
    out_idx = best_i;
    out_dist = best_d;
    return true;
}

}  // namespace

PyObject* py_geos_layer_index_create_c(PyObject* /*self*/, PyObject* args) {
    PyObject* geoms_obj = nullptr;
    if (!PyArg_ParseTuple(args, "O", &geoms_obj)) {
        return nullptr;
    }
    if (!ensure_geos_bridge() || !g_geos.geom_get_extent || !g_geos.prep_contains_xy ||
        (!g_geos.create_point_xy && !g_geos.create_point)) {
        Py_RETURN_NONE;
    }
    PyObject* fast_seq = PySequence_Fast(geoms_obj, "geoms must be a sequence");
    if (!fast_seq) {
        return nullptr;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast_seq);
    PyObject** items = PySequence_Fast_ITEMS(fast_seq);
    void* ctx = g_geos.py_init_ctx();

    auto* idx = new (std::nothrow) GeosLayerIndex();
    if (!idx) {
        Py_DECREF(fast_seq);
        return PyErr_NoMemory();
    }
    idx->geoms_keepalive = fast_seq;  // steals ownership
    idx->n = n;
    idx->raw_geoms.assign(static_cast<size_t>(n), nullptr);
    idx->preps.assign(static_cast<size_t>(n), nullptr);
    idx->aabbs.assign(static_cast<size_t>(4 * n), std::numeric_limits<double>::quiet_NaN());
    idx->geom_spans.assign(static_cast<size_t>(n), FlatGeomSpan{});
    idx->polys.reserve(static_cast<size_t>(n));
    idx->rings.reserve(static_cast<size_t>(n));
    idx->ring_xy.reserve(static_cast<size_t>(n) * 32);
    const Py_ssize_t n_blk = (n + 7) / 8;
    idx->blk_aabbs.assign(static_cast<size_t>(4 * n_blk), std::numeric_limits<double>::quiet_NaN());

    Py_ssize_t n_valid = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        void* raw = nullptr;
        if (!g_geos.py_get_geom(items[i], &raw) || !raw) {
            continue;
        }
        if (g_geos.is_empty && g_geos.is_empty(ctx, raw) == 1) {
            continue;
        }
        double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
        if (!g_geos.geom_get_extent(ctx, raw, &x0, &y0, &x1, &y1) ||
            !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1)) {
            continue;
        }
        idx->raw_geoms[static_cast<size_t>(i)] = raw;
        idx->aabbs[4 * static_cast<size_t>(i) + 0] = x0;
        idx->aabbs[4 * static_cast<size_t>(i) + 1] = y0;
        idx->aabbs[4 * static_cast<size_t>(i) + 2] = x1;
        idx->aabbs[4 * static_cast<size_t>(i) + 3] = y1;
        extract_flat_geom(ctx, raw, idx, idx->geom_spans[static_cast<size_t>(i)]);
        ++n_valid;
    }
    idx->n_valid = n_valid;

    for (Py_ssize_t b = 0; b < n_blk; ++b) {
        const Py_ssize_t i0 = b * 8;
        const Py_ssize_t i1 = std::min(i0 + 8, n);
        double bx0 = std::numeric_limits<double>::infinity();
        double by0 = std::numeric_limits<double>::infinity();
        double bx1 = -std::numeric_limits<double>::infinity();
        double by1 = -std::numeric_limits<double>::infinity();
        bool any = false;
        for (Py_ssize_t i = i0; i < i1; ++i) {
            if (!idx->raw_geoms[static_cast<size_t>(i)]) continue;
            const double* gi = idx->aabbs.data() + 4 * i;
            if (gi[0] < bx0) bx0 = gi[0];
            if (gi[1] < by0) by0 = gi[1];
            if (gi[2] > bx1) bx1 = gi[2];
            if (gi[3] > by1) by1 = gi[3];
            any = true;
        }
        if (any) {
            idx->blk_aabbs[4 * static_cast<size_t>(b) + 0] = bx0;
            idx->blk_aabbs[4 * static_cast<size_t>(b) + 1] = by0;
            idx->blk_aabbs[4 * static_cast<size_t>(b) + 2] = bx1;
            idx->blk_aabbs[4 * static_cast<size_t>(b) + 3] = by1;
        }
    }

    if (n_valid > 64) {
        idx->bvh_prims.reserve(static_cast<size_t>(n_valid));
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (idx->raw_geoms[static_cast<size_t>(i)] != nullptr) {
                idx->bvh_prims.push_back(i);
            }
        }
        idx->bvh_nodes.reserve(static_cast<size_t>(n_valid) / 3 + 16);
        (void)build_flat_bvh_rec(idx, 0, idx->bvh_prims.size());
    }

    PyObject* cap = PyCapsule_New(idx, kGeosLayerIndexCapsuleName, geos_layer_index_destructor);
    if (!cap) {
        if (idx->strtree && g_geos.strtree_destroy) {
            g_geos.strtree_destroy(ctx, idx->strtree);
        }
        Py_XDECREF(idx->geoms_keepalive);
        delete idx;
        return nullptr;
    }
    return cap;
}

PyObject* py_geos_layer_contains_xy_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    double x = 0.0, y = 0.0;
    if (!PyArg_ParseTuple(args, "Odd", &cap, &x, &y)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    if (idx->n_valid == 0 || !std::isfinite(x) || !std::isfinite(y)) {
        Py_RETURN_FALSE;
    }
    void* ctx = g_geos.py_init_ctx();
    thread_local std::vector<Py_ssize_t> cands;
    layer_collect_point_candidates(ctx, idx, x, y, cands);
    for (Py_ssize_t ci : cands) {
        if (layer_geom_contains_xy(ctx, idx, ci, x, y)) {
            Py_RETURN_TRUE;
        }
    }
    Py_RETURN_FALSE;
}

PyObject* py_geos_layer_containing_indices_xy_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    double x = 0.0, y = 0.0;
    if (!PyArg_ParseTuple(args, "Odd", &cap, &x, &y)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    PyObject* res = PyList_New(0);
    if (!res) return nullptr;
    if (idx->n_valid == 0 || !std::isfinite(x) || !std::isfinite(y)) {
        return res;
    }
    void* ctx = g_geos.py_init_ctx();
    thread_local std::vector<Py_ssize_t> cands;
    layer_collect_point_candidates(ctx, idx, x, y, cands);
    if (cands.size() > 1 && !idx->bvh_nodes.empty()) {
        std::sort(cands.begin(), cands.end());
    }
    for (Py_ssize_t ci : cands) {
        if (layer_geom_contains_xy(ctx, idx, ci, x, y)) {
            PyObject* py_i = PyLong_FromSsize_t(ci);
            if (!py_i) {
                Py_DECREF(res);
                return nullptr;
            }
            if (PyList_Append(res, py_i) != 0) {
                Py_DECREF(py_i);
                Py_DECREF(res);
                return nullptr;
            }
            Py_DECREF(py_i);
        }
    }
    return res;
}

PyObject* py_geos_layer_nearest_xy_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    double x = 0.0, y = 0.0;
    if (!PyArg_ParseTuple(args, "Odd", &cap, &x, &y)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    void* ctx = g_geos.py_init_ctx();
    Py_ssize_t best_i = -1;
    double best_d = 0.0;
    if (!layer_nearest_point_raw(ctx, idx, x, y, best_i, best_d)) {
        Py_RETURN_NONE;
    }
    return Py_BuildValue("(nd)", best_i, best_d);
}

PyObject* py_geos_layer_distances_xy_batch_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* xs_obj = nullptr;
    PyObject* ys_obj = nullptr;
    PyObject* out_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &xs_obj, &ys_obj, &out_obj)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    ScopedBuffer xs_buf, ys_buf;
    Py_buffer out_view{};
    if (!xs_buf.acquire(xs_obj) || !ys_buf.acquire(ys_obj)) {
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &out_view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        return nullptr;
    }
    const Py_ssize_t m = xs_buf.view.shape[0];
    if (ys_buf.view.shape[0] != m || out_view.shape[0] != m) {
        PyBuffer_Release(&out_view);
        PyErr_SetString(PyExc_ValueError, "xs, ys, out length mismatch");
        return nullptr;
    }
    const auto* xs = static_cast<const double*>(xs_buf.view.buf);
    const auto* ys = static_cast<const double*>(ys_buf.view.buf);
    auto* out = static_cast<double*>(out_view.buf);
    void* ctx = g_geos.py_init_ctx();
    for (Py_ssize_t k = 0; k < m; ++k) {
        Py_ssize_t bi = -1;
        double bd = std::numeric_limits<double>::quiet_NaN();
        if (layer_nearest_point_raw(ctx, idx, xs[k], ys[k], bi, bd)) {
            out[k] = bd;
        } else {
            out[k] = std::numeric_limits<double>::quiet_NaN();
        }
    }
    PyBuffer_Release(&out_view);
    Py_RETURN_NONE;
}

PyObject* py_geos_layer_contains_xy_batch_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* xs_obj = nullptr;
    PyObject* ys_obj = nullptr;
    PyObject* out_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOOO", &cap, &xs_obj, &ys_obj, &out_obj)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    ScopedBuffer xs_buf, ys_buf;
    Py_buffer out_view{};
    if (!xs_buf.acquire(xs_obj) || !ys_buf.acquire(ys_obj)) {
        return nullptr;
    }
    if (PyObject_GetBuffer(out_obj, &out_view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        return nullptr;
    }
    const Py_ssize_t m = xs_buf.view.shape[0];
    if (ys_buf.view.shape[0] != m || out_view.shape[0] != m || out_view.itemsize != 1) {
        PyBuffer_Release(&out_view);
        PyErr_SetString(PyExc_ValueError, "xs, ys, out uint8 length mismatch");
        return nullptr;
    }
    const auto* xs = static_cast<const double*>(xs_buf.view.buf);
    const auto* ys = static_cast<const double*>(ys_buf.view.buf);
    auto* out = static_cast<uint8_t*>(out_view.buf);
    if (idx->n_valid == 0) {
        if (m > 0) std::memset(out, 0, static_cast<size_t>(m));
        PyBuffer_Release(&out_view);
        Py_RETURN_NONE;
    }
    void* ctx = g_geos.py_init_ctx();
    thread_local std::vector<Py_ssize_t> cands;
    for (Py_ssize_t k = 0; k < m; ++k) {
        const double x = xs[k], y = ys[k];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            out[k] = 0;
            continue;
        }
        layer_collect_point_candidates(ctx, idx, x, y, cands);
        uint8_t hit = 0;
        for (Py_ssize_t ci : cands) {
            if (layer_geom_contains_xy(ctx, idx, ci, x, y)) {
                hit = 1;
                break;
            }
        }
        out[k] = hit;
    }
    PyBuffer_Release(&out_view);
    Py_RETURN_NONE;
}

PyObject* py_geos_layer_containing_indices_xy_batch_c(PyObject* /*self*/, PyObject* args) {
    PyObject* cap = nullptr;
    PyObject* xs_obj = nullptr;
    PyObject* ys_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &xs_obj, &ys_obj)) {
        return nullptr;
    }
    auto* idx = static_cast<GeosLayerIndex*>(PyCapsule_GetPointer(cap, kGeosLayerIndexCapsuleName));
    if (!idx) return nullptr;
    ScopedBuffer xs_buf, ys_buf;
    if (!xs_buf.acquire(xs_obj) || !ys_buf.acquire(ys_obj)) {
        return nullptr;
    }
    const Py_ssize_t m = xs_buf.view.shape[0];
    if (ys_buf.view.shape[0] != m) {
        PyErr_SetString(PyExc_ValueError, "xs, ys length mismatch");
        return nullptr;
    }
    PyObject* out_list = PyList_New(m);
    if (!out_list) return nullptr;
    void* ctx = (idx->n_valid > 0) ? g_geos.py_init_ctx() : nullptr;
    thread_local std::vector<Py_ssize_t> cands;
    thread_local std::vector<Py_ssize_t> hits;
    for (Py_ssize_t k = 0; k < m; ++k) {
        hits.clear();
        const double x = static_cast<const double*>(xs_buf.view.buf)[k];
        const double y = static_cast<const double*>(ys_buf.view.buf)[k];
        if (idx->n_valid > 0 && std::isfinite(x) && std::isfinite(y)) {
            layer_collect_point_candidates(ctx, idx, x, y, cands);
            if (cands.size() > 1 && !idx->bvh_nodes.empty()) {
                std::sort(cands.begin(), cands.end());
            }
            for (Py_ssize_t ci : cands) {
                if (layer_geom_contains_xy(ctx, idx, ci, x, y)) {
                    hits.push_back(ci);
                }
            }
        }
        PyObject* sub = PyList_New(static_cast<Py_ssize_t>(hits.size()));
        if (!sub) {
            Py_DECREF(out_list);
            return nullptr;
        }
        for (size_t j = 0; j < hits.size(); ++j) {
            PyObject* py_i = PyLong_FromSsize_t(hits[j]);
            if (!py_i) {
                Py_DECREF(sub);
                Py_DECREF(out_list);
                return nullptr;
            }
            PyList_SET_ITEM(sub, static_cast<Py_ssize_t>(j), py_i);
        }
        PyList_SET_ITEM(out_list, k, sub);
    }
    return out_list;
}

}  // namespace nuplan_fast
