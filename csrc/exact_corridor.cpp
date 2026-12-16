// C++20 zero-GEOS exact corridor queries, ExactCorridorCache management, and slot upserts.
#include "exact_corridor_internal.hpp"

namespace nuplan_fast {

PyObject* py_corridor_query_nearest_path_exact_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double progress = 0.0;
    double q_half_w = 0.0;
    Py_ssize_t n = 0;
    Py_ssize_t self_idx = -1;
    PyObject* state_tuple = nullptr;
    PyObject* exact_cache_cap = Py_None;
    PyObject* pre_segs_cap = Py_None;

    if (!PyArg_ParseTuple(
            args, "OOddnnO|OO",
            &prog_obj, &xy_obj, &progress, &q_half_w, &n, &self_idx, &state_tuple, &exact_cache_cap, &pre_segs_cap)) {
        return nullptr;
    }
    if (!PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14) {
        PyErr_SetString(PyExc_TypeError, "state_tuple must be a 14-tuple");
        return nullptr;
    }
    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }
    const PrecomputedPathSegments* pre_ptr = nullptr;
    if (pre_segs_cap != nullptr && pre_segs_cap != Py_None &&
        PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
        pre_ptr = static_cast<const PrecomputedPathSegments*>(
            PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    const Py_ssize_t pn = prog_buf.view.shape[0];
    if (pn < 2 || n <= 1 || self_idx < 0 || self_idx >= n) {
        Py_RETURN_NONE;
    }

    ScopedBuffer b_buf, k_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, ehw_buf;
    if (!b_buf.acquire(PyTuple_GET_ITEM(state_tuple, 0)) ||
        !k_buf.acquire(PyTuple_GET_ITEM(state_tuple, 1)) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 2)) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 3)) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 4)) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 5)) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(state_tuple, 6)) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 7)) ||
        !ehw_buf.acquire(PyTuple_GET_ITEM(state_tuple, 9))) {
        return nullptr;
    }
    const ExactCorridorHit hit = corridor_query_nearest_path_exact_raw(
        static_cast<const double*>(prog_buf.view.buf),
        static_cast<const double*>(xy_buf.view.buf),
        pn, progress, q_half_w, n, self_idx,
        static_cast<const double*>(b_buf.view.buf),
        static_cast<const uint8_t*>(k_buf.view.buf),
        static_cast<const double*>(cx_buf.view.buf),
        static_cast<const double*>(cy_buf.view.buf),
        static_cast<const double*>(hx_buf.view.buf),
        static_cast<const double*>(hy_buf.view.buf),
        static_cast<const double*>(ux_buf.view.buf),
        static_cast<const double*>(uy_buf.view.buf),
        static_cast<const double*>(ehw_buf.view.buf),
        PyTuple_GET_ITEM(state_tuple, 8),
        PyTuple_GET_ITEM(state_tuple, 10),
        PyTuple_GET_ITEM(state_tuple, 11),
        pre_ptr,
        corr_cache,
        PyTuple_GET_ITEM(state_tuple, 12));
    if (!hit.hit) {
        Py_RETURN_NONE;
    }
    return Py_BuildValue("(OOd)", hit.best_gid, Py_None, hit.dist);
}

PyObject* py_planner_corridor_query_nearest_path_exact_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double start_p = 0.0, end_p = 0.0, q_half_w = 0.0;
    double ego_cx = 0.0, ego_cy = 0.0, ego_h = 0.0, ego_w = 0.0, ego_l = 0.0;
    Py_ssize_t n = 0;
    PyObject* state_tuple = nullptr;
    PyObject* ego_token_obj = nullptr;
    PyObject* exact_cache_cap = nullptr;

    if (!PyArg_ParseTuple(
            args, "OOddddddddnO|OO",
            &prog_obj, &xy_obj, &start_p, &end_p, &q_half_w,
            &ego_cx, &ego_cy, &ego_h, &ego_w, &ego_l, &n, &state_tuple, &ego_token_obj, &exact_cache_cap)) {
        return nullptr;
    }
    if (!PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14) {
        PyErr_SetString(PyExc_TypeError, "state_tuple must be a 14-tuple");
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) return nullptr;
    const Py_ssize_t pn = prog_buf.view.shape[0];
    if (pn < 2 || n <= 0) Py_RETURN_NONE;

    ScopedBuffer b_buf, k_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, ehw_buf;
    if (!b_buf.acquire(PyTuple_GET_ITEM(state_tuple, 0)) ||
        !k_buf.acquire(PyTuple_GET_ITEM(state_tuple, 1)) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 2)) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 3)) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 4)) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 5)) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(state_tuple, 6)) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 7)) ||
        !ehw_buf.acquire(PyTuple_GET_ITEM(state_tuple, 9))) {
        return nullptr;
    }

    const auto* prog_ptr = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy_ptr = static_cast<const double*>(xy_buf.view.buf);
    const double ox = xy_ptr[0], oy = xy_ptr[1];
    thread_local std::vector<double> tl_q_pts;
    Py_ssize_t qm = 0;
    slice_path_range_rel_tl(prog_ptr, xy_ptr, pn, start_p, end_p, ox, oy, tl_q_pts, qm);

    const OBB2D ego_obb = make_obb(
        ego_cx, ego_cy, 0.5 * ego_l, 0.5 * ego_w, std::cos(ego_h), std::sin(ego_h));

    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }

    thread_local ExactCorridor q_corr;
    q_corr.build_rel(tl_q_pts.data(), qm, ox, oy, q_half_w, true);
    const ExactPlannerHit hit = planner_corridor_query_exact_corr(
        q_corr, ego_obb, n,
        static_cast<const double*>(b_buf.view.buf),
        static_cast<const uint8_t*>(k_buf.view.buf),
        static_cast<const double*>(cx_buf.view.buf),
        static_cast<const double*>(cy_buf.view.buf),
        static_cast<const double*>(hx_buf.view.buf),
        static_cast<const double*>(hy_buf.view.buf),
        static_cast<const double*>(ux_buf.view.buf),
        static_cast<const double*>(uy_buf.view.buf),
        PyTuple_GET_ITEM(state_tuple, 8),
        static_cast<const double*>(ehw_buf.view.buf),
        PyTuple_GET_ITEM(state_tuple, 10),
        PyTuple_GET_ITEM(state_tuple, 11),
        ego_token_obj,
        PyTuple_GET_ITEM(state_tuple, 12),
        corr_cache);
    if (!hit.hit) {
        Py_RETURN_NONE;
    }
    return Py_BuildValue("(OOd)", hit.best_gid, Py_None, hit.dist);
}

PyObject* py_build_precomputed_path_segments_c(PyObject* /*self*/, PyObject* args) {
    PyObject* xy_obj = nullptr;
    double half_w = 0.0;
    if (!PyArg_ParseTuple(args, "Od", &xy_obj, &half_w)) {
        return nullptr;
    }
    ScopedBuffer xy_buf;
    if (!xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    const Py_ssize_t pn = xy_buf.view.shape[0];
    auto* pre = new (std::nothrow) PrecomputedPathSegments();
    if (!pre) {
        return PyErr_NoMemory();
    }
    pre->build_full(static_cast<const double*>(xy_buf.view.buf), pn, half_w);
    PyObject* cap = PyCapsule_New(pre, kPreSegsCapsuleName, destroy_pre_segs_capsule);
    if (!cap) {
        delete pre;
        return nullptr;
    }
    return cap;
}

// End-to-end exact multi-step AbstractIDMPlanner rollout (ZERO GEOS, exact DOPRI5+event IDM ODE!)

// ---------------------------------------------------------------------------
// C++20 ExactCorridorCache capsule + batched IDM propagation + fused exact IDMPlanner
// ---------------------------------------------------------------------------

void exact_corridor_cache_swap_pop(PyObject* cap, Py_ssize_t slot, Py_ssize_t last) noexcept {
    if (!cap || cap == Py_None || !PyCapsule_IsValid(cap, kExactCorrCacheName)) {
        return;
    }
    auto* c = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(cap, kExactCorrCacheName));
    if (!c) return;
    const size_t su = static_cast<size_t>(slot);
    const size_t lu = static_cast<size_t>(last);
    if (slot != last) {
        if (lu < c->slots.size()) {
            if (su >= c->slots.size()) {
                c->slots.resize(su + 1);
            }
            c->slots[su] = std::move(c->slots[lu]);
            c->slots[lu].valid = false;
            c->slots[lu].has_corr = false;
        } else if (su < c->slots.size()) {
            c->slots[su].valid = false;
            c->slots[su].has_corr = false;
        }
    } else if (lu < c->slots.size()) {
        c->slots[lu].valid = false;
        c->slots[lu].has_corr = false;
    }
}

PyObject* py_exact_corridor_cache_create_c(PyObject* /*self*/, PyObject* /*args*/) {
    auto* c = new (std::nothrow) ExactCorridorCache();
    if (!c) return PyErr_NoMemory();
    PyObject* cap = PyCapsule_New(c, kExactCorrCacheName, destroy_exact_corr_cache_capsule);
    if (!cap) {
        delete c;
        return nullptr;
    }
    return cap;
}

// Batched exact IDM agent propagation: acquires occupancy arrays ONCE per batch, uses O(1)
// ExactCorridorCache (zero NumPy/list/tuple allocation per step!), and updates each IDMAgent in-place.

PyObject* py_upsert_idm_path_range_exact_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t slot = 0;
    PyObject* gid = nullptr;
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double start_p = 0.0;
    double end_p = 0.0;
    double half_w = 0.0;
    PyObject* box = nullptr;
    PyObject* lazy_spec_obj = nullptr;
    PyObject* geoms_list = nullptr;
    PyObject* lazy_spec_list = nullptr;
    PyObject* polylines_list = nullptr;
    PyObject* geom_map_dict = nullptr;
    PyObject* bounds_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* hx_obj = nullptr;
    PyObject* hy_obj = nullptr;
    PyObject* ux_obj = nullptr;
    PyObject* uy_obj = nullptr;
    PyObject* r_box_obj = nullptr;
    PyObject* entry_hw_obj = nullptr;
    PyObject* exact_cache_cap = Py_None;

    if (!PyArg_ParseTuple(
            args, "nOOOdddOOOOOOOOOOOOOOOO|O",
            &slot, &gid, &prog_obj, &xy_obj, &start_p, &end_p, &half_w, &box, &lazy_spec_obj,
            &geoms_list, &lazy_spec_list, &polylines_list, &geom_map_dict,
            &bounds_obj, &kinds_obj, &cx_obj, &cy_obj, &hx_obj, &hy_obj,
            &ux_obj, &uy_obj, &r_box_obj, &entry_hw_obj, &exact_cache_cap)) {
        return nullptr;
    }
    ensure_interned_strings();

    constexpr int kWFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer prog_buf, xy_buf, bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) ||
        !bounds_buf.acquire(bounds_obj, kWFlags) || !kinds_buf.acquire(kinds_obj, kWFlags) ||
        !cx_buf.acquire(cx_obj, kWFlags) || !cy_buf.acquire(cy_obj, kWFlags) ||
        !hx_buf.acquire(hx_obj, kWFlags) || !hy_buf.acquire(hy_obj, kWFlags) ||
        !ux_buf.acquire(ux_obj, kWFlags) || !uy_buf.acquire(uy_obj, kWFlags) ||
        !r_buf.acquire(r_box_obj, kWFlags) || !hw_buf.acquire(entry_hw_obj, kWFlags)) {
        return nullptr;
    }

    double x = 0.0, y = 0.0, h = 0.0, w = 0.0, l = 0.0;
    if (!read_oriented_box(box, x, y, h, w, l)) {
        return nullptr;
    }

    const double ahx = std::fabs(0.5 * l);
    const double ahy = std::fabs(0.5 * w);
    const double hw = std::fabs(half_w);
    const bool is_fin =
        std::isfinite(x) && std::isfinite(y) && std::isfinite(h) &&
        std::isfinite(ahx) && std::isfinite(ahy) && std::isfinite(hw);

    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }

    auto* b_arr = static_cast<double*>(bounds_buf.view.buf);
    auto* k_arr = static_cast<uint8_t*>(kinds_buf.view.buf);
    auto* cx_arr = static_cast<double*>(cx_buf.view.buf);
    auto* cy_arr = static_cast<double*>(cy_buf.view.buf);
    auto* hx_arr = static_cast<double*>(hx_buf.view.buf);
    auto* hy_arr = static_cast<double*>(hy_buf.view.buf);
    auto* ux_arr = static_cast<double*>(ux_buf.view.buf);
    auto* uy_arr = static_cast<double*>(uy_buf.view.buf);
    auto* r_arr = static_cast<double*>(r_buf.view.buf);
    auto* ehw_arr = static_cast<double*>(hw_buf.view.buf);

    if (!is_fin) [[unlikely]] {
        b_arr[4 * slot + 0] = -std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 1] = -std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 2] = std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 3] = std::numeric_limits<double>::infinity();
        k_arr[slot] = 2;
        cx_arr[slot] = x;
        cy_arr[slot] = y;
        hx_arr[slot] = ahx;
        hy_arr[slot] = ahy;
        ux_arr[slot] = std::numeric_limits<double>::quiet_NaN();
        uy_arr[slot] = std::numeric_limits<double>::quiet_NaN();
        r_arr[slot] = std::hypot(ahx, ahy);
        ehw_arr[slot] = hw;
        if (corr_cache != nullptr && static_cast<size_t>(slot) < corr_cache->slots.size()) {
            corr_cache->slots[static_cast<size_t>(slot)].valid = false;
        }
    } else {
        const auto* prog = static_cast<const double*>(prog_buf.view.buf);
        const auto* xy = static_cast<const double*>(xy_buf.view.buf);
        const Py_ssize_t pn = prog_buf.view.shape[0];
        const double ux_v = std::cos(h);
        const double uy_v = std::sin(h);
        const double ex = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy;
        const double ey = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy;
        const double b_px = utm_aabb_pad(x - ex, x + ex);
        const double b_py = utm_aabb_pad(y - ey, y + ey);
        double minx = x - ex - b_px;
        double miny = y - ey - b_py;
        double maxx = x + ex + b_px;
        double maxy = y + ey + b_py;

        thread_local std::vector<double> tl_pts;
        Py_ssize_t pm = 0;
        double ox = 0.0, oy = 0.0;
        if (pn >= 2) {
            ox = xy[0];
            oy = xy[1];
            slice_path_range_rel_tl(prog, xy, pn, start_p, end_p, ox, oy, tl_pts, pm);
        }

        if (corr_cache != nullptr) [[likely]] {
            if (static_cast<size_t>(slot) >= corr_cache->slots.size()) {
                corr_cache->slots.resize(static_cast<size_t>(slot) + 16);
            }
            auto& slot_c = corr_cache->slots[static_cast<size_t>(slot)];
            if (pm >= 2) {
                slot_c.corr.build_rel(tl_pts.data(), pm, ox, oy, hw, false);
            } else {
                slot_c.corr.clear();
            }
            slot_c.has_corr = !slot_c.corr.seg_obbs.empty();
            if (slot_c.has_corr) {
                if (slot_c.corr.minx < minx) minx = slot_c.corr.minx;
                if (slot_c.corr.miny < miny) miny = slot_c.corr.miny;
                if (slot_c.corr.maxx > maxx) maxx = slot_c.corr.maxx;
                if (slot_c.corr.maxy > maxy) maxy = slot_c.corr.maxy;
            }
            b_arr[4 * slot + 0] = minx;
            b_arr[4 * slot + 1] = miny;
            b_arr[4 * slot + 2] = maxx;
            b_arr[4 * slot + 3] = maxy;
            k_arr[slot] = 1;
            cx_arr[slot] = x;
            cy_arr[slot] = y;
            hx_arr[slot] = ahx;
            hy_arr[slot] = ahy;
            ux_arr[slot] = ux_v;
            uy_arr[slot] = uy_v;
            r_arr[slot] = std::hypot(ahx, ahy);
            ehw_arr[slot] = hw;
            slot_c.stamp = make_slot_stamp(slot, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
            slot_c.from_poly = false;
            slot_c.valid = true;
        } else {
            if (pm >= 2) {
                thread_local ExactCorridor tmp_corr;
                tmp_corr.build_rel(tl_pts.data(), pm, ox, oy, hw, false);
                if (!tmp_corr.seg_obbs.empty()) {
                    if (tmp_corr.minx < minx) minx = tmp_corr.minx;
                    if (tmp_corr.miny < miny) miny = tmp_corr.miny;
                    if (tmp_corr.maxx > maxx) maxx = tmp_corr.maxx;
                    if (tmp_corr.maxy > maxy) maxy = tmp_corr.maxy;
                }
            }
            b_arr[4 * slot + 0] = minx;
            b_arr[4 * slot + 1] = miny;
            b_arr[4 * slot + 2] = maxx;
            b_arr[4 * slot + 3] = maxy;
            k_arr[slot] = 1;
            cx_arr[slot] = x;
            cy_arr[slot] = y;
            hx_arr[slot] = ahx;
            hy_arr[slot] = ahy;
            ux_arr[slot] = ux_v;
            uy_arr[slot] = uy_v;
            r_arr[slot] = std::hypot(ahx, ahy);
            ehw_arr[slot] = hw;
        }
    }

    Py_INCREF(Py_None);
    PyList_SetItem(polylines_list, slot, Py_None);
    Py_INCREF(lazy_spec_obj);
    PyList_SetItem(lazy_spec_list, slot, lazy_spec_obj);
    Py_INCREF(Py_None);
    PyList_SetItem(geoms_list, slot, Py_None);
    if (PyDict_SetItem(geom_map_dict, gid, Py_None) != 0) {
        return nullptr;
    }
    return PyLong_FromSsize_t(1);
}

// Generic single-slot exact local-origin corridor (+ optional box union) upsert into FastOccupancyIndex + ExactCorridorCache.
PyObject* py_upsert_corridor_rel_exact_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t slot = 0;
    PyObject* gid = nullptr;
    double ox = 0.0;
    double oy = 0.0;
    PyObject* pts_rel_obj = nullptr;
    double half_w = 0.0;
    int square_caps = 0;
    PyObject* box = nullptr;
    PyObject* lazy_spec_obj = nullptr;
    PyObject* geoms_list = nullptr;
    PyObject* lazy_spec_list = nullptr;
    PyObject* polylines_list = nullptr;
    PyObject* geom_map_dict = nullptr;
    PyObject* bounds_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* hx_obj = nullptr;
    PyObject* hy_obj = nullptr;
    PyObject* ux_obj = nullptr;
    PyObject* uy_obj = nullptr;
    PyObject* r_box_obj = nullptr;
    PyObject* entry_hw_obj = nullptr;
    PyObject* exact_cache_cap = Py_None;

    if (!PyArg_ParseTuple(
            args, "nOddOdiOOOOOOOOOOOOOOOO|O",
            &slot, &gid, &ox, &oy, &pts_rel_obj, &half_w, &square_caps, &box, &lazy_spec_obj,
            &geoms_list, &lazy_spec_list, &polylines_list, &geom_map_dict,
            &bounds_obj, &kinds_obj, &cx_obj, &cy_obj, &hx_obj, &hy_obj,
            &ux_obj, &uy_obj, &r_box_obj, &entry_hw_obj, &exact_cache_cap)) {
        return nullptr;
    }
    ensure_interned_strings();

    constexpr int kWFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer pr_buf, bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf;
    if (!pr_buf.acquire(pts_rel_obj) ||
        !bounds_buf.acquire(bounds_obj, kWFlags) || !kinds_buf.acquire(kinds_obj, kWFlags) ||
        !cx_buf.acquire(cx_obj, kWFlags) || !cy_buf.acquire(cy_obj, kWFlags) ||
        !hx_buf.acquire(hx_obj, kWFlags) || !hy_buf.acquire(hy_obj, kWFlags) ||
        !ux_buf.acquire(ux_obj, kWFlags) || !uy_buf.acquire(uy_obj, kWFlags) ||
        !r_buf.acquire(r_box_obj, kWFlags) || !hw_buf.acquire(entry_hw_obj, kWFlags)) {
        return nullptr;
    }
    if (pr_buf.view.ndim != 2 || pr_buf.view.shape[1] != 2) {
        PyErr_SetString(PyExc_ValueError, "pts_rel must have shape (M, 2)");
        return nullptr;
    }

    double x = 0.0, y = 0.0, h = 0.0, w = 0.0, l = 0.0;
    if (!read_oriented_box(box, x, y, h, w, l)) {
        return nullptr;
    }

    const double ahx = std::fabs(0.5 * l);
    const double ahy = std::fabs(0.5 * w);
    const double hw = std::fabs(half_w);
    const auto* pr = static_cast<const double*>(pr_buf.view.buf);
    const Py_ssize_t pm = pr_buf.view.shape[0];
    bool is_fin =
        std::isfinite(ox) && std::isfinite(oy) && std::isfinite(x) && std::isfinite(y) &&
        std::isfinite(h) && std::isfinite(ahx) && std::isfinite(ahy) && std::isfinite(hw);
    for (Py_ssize_t i = 0; is_fin && i < 2 * pm; ++i) {
        if (!std::isfinite(pr[i])) {
            is_fin = false;
        }
    }

    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }

    auto* b_arr = static_cast<double*>(bounds_buf.view.buf);
    auto* k_arr = static_cast<uint8_t*>(kinds_buf.view.buf);
    auto* cx_arr = static_cast<double*>(cx_buf.view.buf);
    auto* cy_arr = static_cast<double*>(cy_buf.view.buf);
    auto* hx_arr = static_cast<double*>(hx_buf.view.buf);
    auto* hy_arr = static_cast<double*>(hy_buf.view.buf);
    auto* ux_arr = static_cast<double*>(ux_buf.view.buf);
    auto* uy_arr = static_cast<double*>(uy_buf.view.buf);
    auto* r_arr = static_cast<double*>(r_buf.view.buf);
    auto* ehw_arr = static_cast<double*>(hw_buf.view.buf);

    if (!is_fin) [[unlikely]] {
        b_arr[4 * slot + 0] = -std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 1] = -std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 2] = std::numeric_limits<double>::infinity();
        b_arr[4 * slot + 3] = std::numeric_limits<double>::infinity();
        k_arr[slot] = 2;
        cx_arr[slot] = x;
        cy_arr[slot] = y;
        hx_arr[slot] = ahx;
        hy_arr[slot] = ahy;
        ux_arr[slot] = std::numeric_limits<double>::quiet_NaN();
        uy_arr[slot] = std::numeric_limits<double>::quiet_NaN();
        r_arr[slot] = std::hypot(ahx, ahy);
        ehw_arr[slot] = hw;
        if (corr_cache != nullptr && static_cast<size_t>(slot) < corr_cache->slots.size()) {
            corr_cache->slots[static_cast<size_t>(slot)].valid = false;
        }
    } else {
        const double ux_v = std::cos(h);
        const double uy_v = std::sin(h);
        const double ex = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy;
        const double ey = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy;
        const double b_px = utm_aabb_pad(x - ex, x + ex);
        const double b_py = utm_aabb_pad(y - ey, y + ey);
        double minx = x - ex - b_px;
        double miny = y - ey - b_py;
        double maxx = x + ex + b_px;
        double maxy = y + ey + b_py;

        if (corr_cache != nullptr) [[likely]] {
            if (static_cast<size_t>(slot) >= corr_cache->slots.size()) {
                corr_cache->slots.resize(static_cast<size_t>(slot) + 16);
            }
            auto& slot_c = corr_cache->slots[static_cast<size_t>(slot)];
            if (pm >= 2) {
                slot_c.corr.build_rel(pr, pm, ox, oy, hw, square_caps != 0);
            } else {
                slot_c.corr.clear();
            }
            slot_c.has_corr = !slot_c.corr.seg_obbs.empty();
            if (slot_c.has_corr) {
                if (slot_c.corr.minx < minx) minx = slot_c.corr.minx;
                if (slot_c.corr.miny < miny) miny = slot_c.corr.miny;
                if (slot_c.corr.maxx > maxx) maxx = slot_c.corr.maxx;
                if (slot_c.corr.maxy > maxy) maxy = slot_c.corr.maxy;
            }
            b_arr[4 * slot + 0] = minx;
            b_arr[4 * slot + 1] = miny;
            b_arr[4 * slot + 2] = maxx;
            b_arr[4 * slot + 3] = maxy;
            k_arr[slot] = 1;
            cx_arr[slot] = x;
            cy_arr[slot] = y;
            hx_arr[slot] = ahx;
            hy_arr[slot] = ahy;
            ux_arr[slot] = ux_v;
            uy_arr[slot] = uy_v;
            r_arr[slot] = std::hypot(ahx, ahy);
            ehw_arr[slot] = hw;
            slot_c.stamp = make_slot_stamp(slot, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
            slot_c.from_poly = false;
            slot_c.valid = true;
        } else {
            if (pm >= 2) {
                thread_local ExactCorridor tmp_corr;
                tmp_corr.build_rel(pr, pm, ox, oy, hw, square_caps != 0);
                if (!tmp_corr.seg_obbs.empty()) {
                    if (tmp_corr.minx < minx) minx = tmp_corr.minx;
                    if (tmp_corr.miny < miny) miny = tmp_corr.miny;
                    if (tmp_corr.maxx > maxx) maxx = tmp_corr.maxx;
                    if (tmp_corr.maxy > maxy) maxy = tmp_corr.maxy;
                }
            }
            b_arr[4 * slot + 0] = minx;
            b_arr[4 * slot + 1] = miny;
            b_arr[4 * slot + 2] = maxx;
            b_arr[4 * slot + 3] = maxy;
            k_arr[slot] = 1;
            cx_arr[slot] = x;
            cy_arr[slot] = y;
            hx_arr[slot] = ahx;
            hy_arr[slot] = ahy;
            ux_arr[slot] = ux_v;
            uy_arr[slot] = uy_v;
            r_arr[slot] = std::hypot(ahx, ahy);
            ehw_arr[slot] = hw;
        }
    }

    Py_INCREF(Py_None);
    PyList_SetItem(polylines_list, slot, Py_None);
    Py_INCREF(lazy_spec_obj);
    PyList_SetItem(lazy_spec_list, slot, lazy_spec_obj);
    Py_INCREF(Py_None);
    PyList_SetItem(geoms_list, slot, Py_None);
    if (PyDict_SetItem(geom_map_dict, gid, Py_None) != 0) {
        return nullptr;
    }
    return PyLong_FromSsize_t(1);
}

// Analytical corridor-vs-Shapely-geometry intersection test using PrecomputedPathSegments.
// Defaults to CAP_STYLE.flat (square_caps=0) matching IDMAgent path-to-go corridor buffers;
// pass square_caps=1 for CAP_STYLE.square semantics.
// Returns:
//   1 = definitely intersects
//   0 = definitely disjoint
//  -1 = inconclusive (grazing within tolerance in algo_exact, or unsupported geometry -> fallback to Shapely)
PyObject* py_corridor_path_intersects_geom_c(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double start_p = 0.0, end_p = 0.0, hw = 0.0;
    PyObject* pre_segs_cap = Py_None;
    PyObject* geom_obj = nullptr;
    int exact_mode = 0;
    int square_caps = 0;

    if (!PyArg_ParseTuple(
            args, "OOdddOO|ii",
            &prog_obj, &xy_obj, &start_p, &end_p, &hw, &pre_segs_cap, &geom_obj, &exact_mode, &square_caps)) {
        return nullptr;
    }
    if (!(hw >= 0.0) || !std::isfinite(start_p) || !std::isfinite(end_p)) {
        return PyLong_FromLong(-1);
    }
    ExactGeomSet gs_owned;
    const ExactGeomPathHits* hits_ptr = nullptr;
    const ExactGeomSet* gs_ptr = nullptr;
    if (PyCapsule_IsValid(geom_obj, kExactGeomPathHitsName)) {
        hits_ptr = static_cast<const ExactGeomPathHits*>(
            PyCapsule_GetPointer(geom_obj, kExactGeomPathHitsName));
        if (hits_ptr == nullptr) {
            return PyLong_FromLong(-1);
        }
        gs_ptr = &hits_ptr->gs;
    } else {
        if (!extract_py_geom_exact(geom_obj, gs_owned)) {
            return PyLong_FromLong(-1);
        }
        gs_ptr = &gs_owned;
    }
    const ExactGeomSet& gs = *gs_ptr;

    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const Py_ssize_t pn = prog_buf.view.shape[0];
    if (pn < 2) {
        return PyLong_FromLong(-1);
    }

    thread_local PrecomputedPathSegments tl_pre;
    const PrecomputedPathSegments* pre_ptr = nullptr;
    if (pre_segs_cap != nullptr && pre_segs_cap != Py_None &&
        PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
        const auto* cp = static_cast<const PrecomputedPathSegments*>(
            PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
        if (cp && cp->win_lo == 0 && cp->win_hi == pn - 1 && cp->hw == hw) {
            pre_ptr = cp;
        }
    }
    if (pre_ptr == nullptr) {
        tl_pre.build_window(prog, xy, pn, std::max(prog[0], start_p - 1.0), std::min(prog[pn - 1], end_p + 1.0), hw);
        pre_ptr = &tl_pre;
    }

    CorridorSliceView q_view;
    if (!q_view.build_from_precomputed(*pre_ptr, prog, xy, pn, start_p, end_p, hw, square_caps != 0)) {
        return PyLong_FromLong(-1);
    }

    const bool use_hits = (hits_ptr != nullptr && hits_ptr->pre_ptr == pre_ptr);
    auto check_intersects = [&]() noexcept -> bool {
        return use_hits
            ? geom_path_hits_intersects_slice_view(*hits_ptr, q_view)
            : geomset_intersects_slice_view(gs, q_view);
    };

    if (exact_mode != 0) {
        return PyLong_FromLong(check_intersects() ? 1 : 0);
    }

    // algo_exact: GEOS flat-cap round-join buffer is strictly inscribed in analytical round-join sectors
    // (up to ~1e-8 float64 rounding). Check conservative margin 1e-5 around slice_view; if disjoint
    // with margin, return 0 (guaranteed disjoint); otherwise return -1 so caller confirms with GEOS.
    constexpr double kAlgoDisjointTol = 1e-5;
    if (gs.maxx + kAlgoDisjointTol < q_view.minx || gs.minx - kAlgoDisjointTol > q_view.maxx ||
        gs.maxy + kAlgoDisjointTol < q_view.miny || gs.miny - kAlgoDisjointTol > q_view.maxy) {
        return PyLong_FromLong(0);
    }
    if (check_intersects()) {
        // Interior hit fast-path for algo_exact: GEOS flat-cap round-join buffer strictly contains
        // every straight segment's shrunk core rectangle (hl - kShrink, hw - kShrink), unaffected by
        // circular arc tessellation (quad_segs=16). If gs intersects any shrunk segment core, GEOS
        // intersection is mathematically guaranteed -> return 1 directly (saves >99% of Shapely fallbacks!).
        constexpr double kShrink = 1e-4;
        const double ox = q_view.ox, oy = q_view.oy;
        const double gminx = gs.minx - ox, gminy = gs.miny - oy;
        const double gmaxx = gs.maxx - ox, gmaxy = gs.maxy - oy;
        auto hits_shrunk_obb = [&](const OBB2D& s) noexcept -> bool {
            if (s.hx <= kShrink || s.hy <= kShrink) return false;
            if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) return false;
            OBB2D core = make_obb(s.cx, s.cy, s.hx - kShrink, s.hy - kShrink, s.ux, s.uy);
            return geomset_intersects_obb_shifted(gs, core, ox, oy);
        };
        for (int i = 0; i < q_view.n_extra; ++i) {
            if (hits_shrunk_obb(q_view.extra_segs[i])) return PyLong_FromLong(1);
        }
        const PrecomputedPathSegments& pre_h = *q_view.base;
        if (use_hits) {
            if (q_view.seg_lo < q_view.seg_hi && !hits_ptr->hit_segs.empty()) {
                auto it = std::lower_bound(hits_ptr->hit_segs.begin(), hits_ptr->hit_segs.end(), q_view.seg_lo);
                for (; it != hits_ptr->hit_segs.end() && *it < q_view.seg_hi; ++it) {
                    const Py_ssize_t k = *it;
                    if (pre_h.seg_valid[k] && hits_shrunk_obb(pre_h.seg_obbs[k])) {
                        return PyLong_FromLong(1);
                    }
                }
            }
            return PyLong_FromLong(-1);
        }
        if (q_view.seg_lo < q_view.seg_hi) {
            const Py_ssize_t b0 = q_view.seg_lo / kBlockSegs;
            const Py_ssize_t b1 = (q_view.seg_hi - 1) / kBlockSegs;
            for (Py_ssize_t b = b0; b <= b1; ++b) {
                const auto& blk = pre_h.seg_blocks[b];
                if (gmaxx < blk.minx || gminx > blk.maxx || gmaxy < blk.miny || gminy > blk.maxy) continue;
                const Py_ssize_t k0 = std::max(q_view.seg_lo, blk.seg_start);
                const Py_ssize_t k1 = std::min(q_view.seg_hi, blk.seg_end);
                for (Py_ssize_t k = k0; k < k1; ++k) {
                    if (!pre_h.seg_valid[k]) continue;
                    if (hits_shrunk_obb(pre_h.seg_obbs[k])) return PyLong_FromLong(1);
                }
            }
        }
        return PyLong_FromLong(-1);
    }
    // Verify minimum Euclidean distance to all slice components exceeds kAlgoDisjointTol.
    const double ox = q_view.ox, oy = q_view.oy;
    const double gb[4] = {gs.minx - ox, gs.miny - oy, gs.maxx - ox, gs.maxy - oy};
    double best = kAlgoDisjointTol + 1.0;
    for (int i = 0; i < q_view.n_extra; ++i) {
        const auto& s = q_view.extra_segs[i];
        const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
        if (aabb_dist(gb, sb) < best) {
            best = geomset_dist_obb_shifted(gs, s, ox, oy, best);
            if (best <= kAlgoDisjointTol) return PyLong_FromLong(-1);
        }
    }
    for (int i = 0; i < q_view.n_extra_sec; ++i) {
        const auto& sc = q_view.extra_sectors[i];
        const double sb[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
        if (aabb_dist(gb, sb) < best) {
            best = geomset_dist_sector_shifted(gs, sc, ox, oy, best);
            if (best <= kAlgoDisjointTol) return PyLong_FromLong(-1);
        }
    }
    const PrecomputedPathSegments& pre = *q_view.base;
    if (q_view.seg_lo < q_view.seg_hi) {
        const Py_ssize_t b0 = q_view.seg_lo / kBlockSegs;
        const Py_ssize_t b1 = (q_view.seg_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.seg_blocks[b];
            const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
            if (aabb_dist(gb, bb) >= best) continue;
            const Py_ssize_t k0 = std::max(q_view.seg_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(q_view.seg_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (!pre.seg_valid[k]) continue;
                const auto& s = pre.seg_obbs[k];
                const double sb[4] = {s.minx, s.miny, s.maxx, s.maxy};
                if (aabb_dist(gb, sb) < best) {
                    best = geomset_dist_obb_shifted(gs, s, ox, oy, best);
                    if (best <= kAlgoDisjointTol) return PyLong_FromLong(-1);
                }
            }
        }
    }
    if (q_view.sec_lo < q_view.sec_hi) {
        const Py_ssize_t b0 = q_view.sec_lo / kBlockSegs;
        const Py_ssize_t b1 = (q_view.sec_hi - 1) / kBlockSegs;
        for (Py_ssize_t b = b0; b <= b1; ++b) {
            const auto& blk = pre.sec_blocks[b];
            if (blk.minx > blk.maxx) continue;
            const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
            if (aabb_dist(gb, bb) >= best) continue;
            const Py_ssize_t k0 = std::max(q_view.sec_lo, blk.seg_start);
            const Py_ssize_t k1 = std::min(q_view.sec_hi, blk.seg_end);
            for (Py_ssize_t k = k0; k < k1; ++k) {
                if (!pre.sector_valid[k]) continue;
                const auto& sc = pre.join_sectors[k];
                const double sb[4] = {sc.minx, sc.miny, sc.maxx, sc.maxy};
                if (aabb_dist(gb, sb) < best) {
                    best = geomset_dist_sector_shifted(gs, sc, ox, oy, best);
                    if (best <= kAlgoDisjointTol) return PyLong_FromLong(-1);
                }
            }
        }
    }
    return PyLong_FromLong(0);
}

PyObject* py_build_red_light_path_hits_c(PyObject* /*self*/, PyObject* args) {
    PyObject* geom_obj = nullptr;
    PyObject* pre_segs_cap = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &geom_obj, &pre_segs_cap)) {
        return nullptr;
    }
    if (pre_segs_cap == nullptr || pre_segs_cap == Py_None ||
        !PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
        Py_RETURN_NONE;
    }
    const auto* pre = static_cast<const PrecomputedPathSegments*>(
        PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
    if (!pre) {
        Py_RETURN_NONE;
    }
    auto* hits = new (std::nothrow) ExactGeomPathHits();
    if (!hits) {
        return PyErr_NoMemory();
    }
    if (!extract_py_geom_exact(geom_obj, hits->gs)) {
        delete hits;
        Py_RETURN_NONE;
    }
    hits->pre_ptr = pre;
    Py_INCREF(pre_segs_cap);
    hits->pre_cap_keepalive = pre_segs_cap;

    const double ox = pre->ox, oy = pre->oy;
    const double gminx = hits->gs.minx - ox, gminy = hits->gs.miny - oy;
    const double gmaxx = hits->gs.maxx - ox, gmaxy = hits->gs.maxy - oy;
    for (const auto& blk : pre->seg_blocks) {
        if (gmaxx < blk.minx || gminx > blk.maxx || gmaxy < blk.miny || gminy > blk.maxy) continue;
        for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
            if (!pre->seg_valid[k]) continue;
            const auto& s = pre->seg_obbs[k];
            if (gmaxx < s.minx || gminx > s.maxx || gmaxy < s.miny || gminy > s.maxy) continue;
            if (geomset_intersects_obb_shifted(hits->gs, s, ox, oy)) {
                hits->hit_segs.push_back(k);
            }
        }
    }
    for (const auto& blk : pre->sec_blocks) {
        if (blk.minx > blk.maxx || gmaxx < blk.minx || gminx > blk.maxx ||
            gmaxy < blk.miny || gminy > blk.maxy) continue;
        for (Py_ssize_t k = blk.seg_start; k < blk.seg_end; ++k) {
            if (!pre->sector_valid[k]) continue;
            const auto& sc = pre->join_sectors[k];
            if (gmaxx < sc.minx || gminx > sc.maxx || gmaxy < sc.miny || gminy > sc.maxy) continue;
            if (geomset_intersects_sector_shifted(hits->gs, sc, ox, oy)) {
                hits->hit_secs.push_back(k);
            }
        }
    }
    PyObject* cap = PyCapsule_New(hits, kExactGeomPathHitsName, destroy_exact_geom_path_hits_capsule);
    if (!cap) {
        Py_DECREF(hits->pre_cap_keepalive);
        hits->pre_cap_keepalive = nullptr;
        delete hits;
        return nullptr;
    }
    return cap;
}

// Compute exact Euclidean distance between an occupancy slot (OBB union cached ExactCorridor)
// and an external Shapely geometry without materializing the slot's Shapely polygon.
// Returns float distance, or None if the slot is not cached/supported.
PyObject* py_exact_corridor_slot_dist_geom_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t slot = -1;
    PyObject* state_tuple = nullptr;
    PyObject* exact_cache_cap = nullptr;
    PyObject* geom_obj = nullptr;
    double best_ub = std::numeric_limits<double>::infinity();

    if (!PyArg_ParseTuple(
            args, "nOOO|d",
            &slot, &state_tuple, &exact_cache_cap, &geom_obj, &best_ub)) {
        return nullptr;
    }
    if (slot < 0 || !PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14) {
        Py_RETURN_NONE;
    }
    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }
    ExactGeomSet gs;
    if (!extract_py_geom_exact(geom_obj, gs)) {
        Py_RETURN_NONE;
    }

    ScopedBuffer b_buf, k_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, ehw_buf;
    if (!b_buf.acquire(PyTuple_GET_ITEM(state_tuple, 0)) ||
        !k_buf.acquire(PyTuple_GET_ITEM(state_tuple, 1)) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 2)) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 3)) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 4)) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 5)) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(state_tuple, 6)) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 7)) ||
        !ehw_buf.acquire(PyTuple_GET_ITEM(state_tuple, 9))) {
        return nullptr;
    }
    const auto* b_arr = static_cast<const double*>(b_buf.view.buf);
    const auto* k_arr = static_cast<const uint8_t*>(k_buf.view.buf);
    const auto* cx_arr = static_cast<const double*>(cx_buf.view.buf);
    const auto* cy_arr = static_cast<const double*>(cy_buf.view.buf);
    const auto* hx_arr = static_cast<const double*>(hx_buf.view.buf);
    const auto* hy_arr = static_cast<const double*>(hy_buf.view.buf);
    const auto* ux_arr = static_cast<const double*>(ux_buf.view.buf);
    const auto* uy_arr = static_cast<const double*>(uy_buf.view.buf);
    const auto* ehw_arr = static_cast<const double*>(ehw_buf.view.buf);

    if (slot >= k_buf.view.shape[0]) {
        Py_RETURN_NONE;
    }
    const uint8_t kind = k_arr[slot];
    if (kind == 0) {
        // Pure OBB slot
        const OBB2D obb = make_obb(cx_arr[slot], cy_arr[slot], hx_arr[slot], hy_arr[slot], ux_arr[slot], uy_arr[slot]);
        const double d = geomset_dist_obb(gs, obb, best_ub);
        return PyFloat_FromDouble(d);
    }
    if (kind == 1 && corr_cache != nullptr && static_cast<size_t>(slot) < corr_cache->slots.size()) {
        const auto& sc = corr_cache->slots[static_cast<size_t>(slot)];
        const auto st = make_slot_stamp(slot, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
        if (sc.valid && !sc.from_poly && sc.stamp == st) {
            const OBB2D obb = make_obb(
                cx_arr[slot], cy_arr[slot], hx_arr[slot], hy_arr[slot], ux_arr[slot], uy_arr[slot]);
            double d = geomset_dist_obb(gs, obb, best_ub);
            if (d > 0.0 && sc.has_corr) {
                d = std::min(d, geomset_dist_corridor(gs, sc.corr, d));
            }
            return PyFloat_FromDouble(d);
        }
    }
    Py_RETURN_NONE;
}


}  // namespace nuplan_fast
