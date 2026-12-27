// Bit-exact corridor prefilter, GEOS queries, and occupancy index mutations.
#include "algo_exact_corridor.hpp"
#include "exact_corridor_internal.hpp"
#include "exact_geom.hpp"
#include "geos_bridge.hpp"

namespace nuplan_fast {

// Legacy v1 corridor_prefilter (kept for API compatibility).
PyObject* py_corridor_prefilter(PyObject* /*self*/, PyObject* args) {
    PyObject* q_pts_obj = nullptr;
    double q_half_w = 0.0;
    Py_ssize_t n = 0;
    PyObject* aabbs_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* r_box_obj = nullptr;
    PyObject* polylines_obj = nullptr;
    PyObject* entry_hw_obj = nullptr;
    Py_ssize_t skip_idx = -1;
    double eps = 0.02;

    if (!PyArg_ParseTuple(
            args, "OdnOOOOOOOn|d",
            &q_pts_obj, &q_half_w, &n,
            &aabbs_obj, &kinds_obj, &cx_obj, &cy_obj, &r_box_obj,
            &polylines_obj, &entry_hw_obj, &skip_idx, &eps)) {
        return nullptr;
    }
    if (!PyList_Check(polylines_obj)) {
        PyErr_SetString(PyExc_TypeError, "entry_polylines must be a list");
        return nullptr;
    }

    ScopedBuffer q_buf, aabbs_buf, kinds_buf, cx_buf, cy_buf, r_buf, hw_buf;
    if (!q_buf.acquire(q_pts_obj) ||
        !aabbs_buf.acquire(aabbs_obj) ||
        !kinds_buf.acquire(kinds_obj) ||
        !cx_buf.acquire(cx_obj) ||
        !cy_buf.acquire(cy_obj) ||
        !r_buf.acquire(r_box_obj) ||
        !hw_buf.acquire(entry_hw_obj)) {
        return nullptr;
    }

    if (q_buf.view.ndim != 2 || q_buf.view.shape[1] != 2 ||
        q_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "q_pts must be contiguous float64[M, 2]");
        return nullptr;
    }
    if (aabbs_buf.view.ndim != 2 || aabbs_buf.view.shape[1] != 4 ||
        aabbs_buf.view.itemsize != sizeof(double) || aabbs_buf.view.shape[0] < n) {
        PyErr_SetString(PyExc_ValueError, "aabbs must be contiguous float64[>=N, 4]");
        return nullptr;
    }
    if (kinds_buf.view.ndim != 1 || kinds_buf.view.itemsize != sizeof(uint8_t) ||
        kinds_buf.view.shape[0] < n) {
        PyErr_SetString(PyExc_ValueError, "kinds must be contiguous uint8[>=N]");
        return nullptr;
    }
    if (cx_buf.view.shape[0] < n || cy_buf.view.shape[0] < n ||
        r_buf.view.shape[0] < n || hw_buf.view.shape[0] < n ||
        PyList_GET_SIZE(polylines_obj) < n) {
        PyErr_SetString(PyExc_ValueError, "entry arrays length < n");
        return nullptr;
    }

    const Py_ssize_t m = q_buf.view.shape[0];
    if (m <= 0 || n <= 0) {
        return PyList_New(0);
    }

    const auto* q_pts = static_cast<const double*>(q_buf.view.buf);
    const auto* aabbs = static_cast<const double*>(aabbs_buf.view.buf);
    const auto* kinds = static_cast<const uint8_t*>(kinds_buf.view.buf);
    const auto* cx = static_cast<const double*>(cx_buf.view.buf);
    const auto* cy = static_cast<const double*>(cy_buf.view.buf);
    const auto* r_box = static_cast<const double*>(r_buf.view.buf);
    const auto* entry_hw = static_cast<const double*>(hw_buf.view.buf);

    double q_minx = q_pts[0], q_maxx = q_pts[0];
    double q_miny = q_pts[1], q_maxy = q_pts[1];
    for (Py_ssize_t j = 1; j < m; ++j) {
        const double x = q_pts[2 * j];
        const double y = q_pts[2 * j + 1];
        if (x < q_minx) q_minx = x;
        if (x > q_maxx) q_maxx = x;
        if (y < q_miny) q_miny = y;
        if (y > q_maxy) q_maxy = y;
    }
    const double q_pad = q_half_w + eps;
    q_minx -= q_pad;
    q_miny -= q_pad;
    q_maxx += q_pad;
    q_maxy += q_pad;

    std::vector<Py_ssize_t> hits;
    hits.reserve(16);

    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i == skip_idx) {
            continue;
        }
        const double* b = aabbs + 4 * i;
        if (b[2] < q_minx || b[0] > q_maxx || b[3] < q_miny || b[1] > q_maxy) {
            continue;
        }
        const uint8_t kind = kinds[i];
        if (kind == 2) {
            hits.push_back(i);
            continue;
        }
        const double thr_box = q_half_w + r_box[i] + eps;
        if (point_within_polyline(cx[i], cy[i], q_pts, m, thr_box * thr_box)) {
            hits.push_back(i);
            continue;
        }
        if (kind == 0) {
            continue;
        }
        PyObject* poly_obj = PyList_GET_ITEM(polylines_obj, i);
        if (poly_obj == Py_None) {
            hits.push_back(i);
            continue;
        }
        ScopedBuffer p_buf;
        if (!p_buf.acquire(poly_obj)) {
            return nullptr;
        }
        if (p_buf.view.ndim != 2 || p_buf.view.shape[1] != 2 ||
            p_buf.view.itemsize != sizeof(double)) {
            PyErr_SetString(PyExc_ValueError, "entry polyline must be contiguous float64[K, 2]");
            return nullptr;
        }
        const auto* p_pts = static_cast<const double*>(p_buf.view.buf);
        const Py_ssize_t k = p_buf.view.shape[0];
        const double thr_poly = q_half_w + entry_hw[i] + eps;
        if (polyline_within_polyline(p_pts, k, q_pts, m, thr_poly, thr_poly * thr_poly)) {
            hits.push_back(i);
        }
    }

    PyObject* out = PyList_New(static_cast<Py_ssize_t>(hits.size()));
    if (!out) {
        return nullptr;
    }
    for (size_t idx = 0; idx < hits.size(); ++idx) {
        PyObject* val = PyLong_FromSsize_t(hits[idx]);
        if (!val) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(idx), val);
    }
    return out;
}

// Fast block-AABB segment filter for generic polygons (kind == 2):
// returns true iff at least one segment of q_pts has its padded AABB overlapping candidate AABB b.

PyObject* py_corridor_prefilter_obb(PyObject* /*self*/, PyObject* args) {
    PyObject* q_pts_obj = nullptr;
    double q_half_w = 0.0;
    Py_ssize_t n = 0;
    PyObject* aabbs_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* hx_obj = nullptr;
    PyObject* hy_obj = nullptr;
    PyObject* ux_obj = nullptr;
    PyObject* uy_obj = nullptr;
    PyObject* polylines_obj = nullptr;
    PyObject* entry_hw_obj = nullptr;
    Py_ssize_t self_idx = -1;
    double eps = 0.005;

    if (!PyArg_ParseTuple(
            args, "OdnOOOOOOOOOOn|d",
            &q_pts_obj, &q_half_w, &n,
            &aabbs_obj, &kinds_obj,
            &cx_obj, &cy_obj, &hx_obj, &hy_obj, &ux_obj, &uy_obj,
            &polylines_obj, &entry_hw_obj, &self_idx, &eps)) {
        return nullptr;
    }
    if (!PyList_Check(polylines_obj)) {
        PyErr_SetString(PyExc_TypeError, "entry_polylines must be a list");
        return nullptr;
    }

    ScopedBuffer q_buf, aabbs_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, hw_buf;
    if (!q_buf.acquire(q_pts_obj) ||
        !aabbs_buf.acquire(aabbs_obj) ||
        !kinds_buf.acquire(kinds_obj) ||
        !cx_buf.acquire(cx_obj) ||
        !cy_buf.acquire(cy_obj) ||
        !hx_buf.acquire(hx_obj) ||
        !hy_buf.acquire(hy_obj) ||
        !ux_buf.acquire(ux_obj) ||
        !uy_buf.acquire(uy_obj) ||
        !hw_buf.acquire(entry_hw_obj)) {
        return nullptr;
    }

    if (q_buf.view.ndim != 2 || q_buf.view.shape[1] != 2 ||
        q_buf.view.itemsize != sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "q_pts must be contiguous float64[M, 2]");
        return nullptr;
    }
    if (aabbs_buf.view.ndim != 2 || aabbs_buf.view.shape[1] != 4 ||
        aabbs_buf.view.itemsize != sizeof(double) || aabbs_buf.view.shape[0] < n) {
        PyErr_SetString(PyExc_ValueError, "aabbs must be contiguous float64[>=N, 4]");
        return nullptr;
    }
    if (kinds_buf.view.ndim != 1 || kinds_buf.view.itemsize != sizeof(uint8_t) ||
        kinds_buf.view.shape[0] < n) {
        PyErr_SetString(PyExc_ValueError, "kinds must be contiguous uint8[>=N]");
        return nullptr;
    }
    if (cx_buf.view.shape[0] < n || cy_buf.view.shape[0] < n ||
        hx_buf.view.shape[0] < n || hy_buf.view.shape[0] < n ||
        ux_buf.view.shape[0] < n || uy_buf.view.shape[0] < n ||
        hw_buf.view.shape[0] < n || PyList_GET_SIZE(polylines_obj) < n) {
        PyErr_SetString(PyExc_ValueError, "entry arrays length < n");
        return nullptr;
    }

    const Py_ssize_t m = q_buf.view.shape[0];
    if (m <= 0 || n <= 0) {
        return PyList_New(0);
    }

    const auto* q_pts = static_cast<const double*>(q_buf.view.buf);
    const auto* aabbs = static_cast<const double*>(aabbs_buf.view.buf);
    const auto* kinds = static_cast<const uint8_t*>(kinds_buf.view.buf);
    const auto* cx = static_cast<const double*>(cx_buf.view.buf);
    const auto* cy = static_cast<const double*>(cy_buf.view.buf);
    const auto* hx = static_cast<const double*>(hx_buf.view.buf);
    const auto* hy = static_cast<const double*>(hy_buf.view.buf);
    const auto* ux = static_cast<const double*>(ux_buf.view.buf);
    const auto* uy = static_cast<const double*>(uy_buf.view.buf);
    const auto* entry_hw = static_cast<const double*>(hw_buf.view.buf);

    const double min_seg_len = (m >= 3 && q_half_w > 0.0) ? std::max(1e-12, 0.011 * q_half_w) : 1e-12;
    const double min_seg_len2 = min_seg_len * min_seg_len;
    bool q_has_tiny_seg = false;
    double q_minx = q_pts[0], q_maxx = q_pts[0];
    double q_miny = q_pts[1], q_maxy = q_pts[1];
    for (Py_ssize_t j = 1; j < m; ++j) {
        const double x = q_pts[2 * j];
        const double y = q_pts[2 * j + 1];
        if (x < q_minx) q_minx = x;
        if (x > q_maxx) q_maxx = x;
        if (y < q_miny) q_miny = y;
        if (y > q_maxy) q_maxy = y;
        const double dx = x - q_pts[2 * (j - 1)];
        const double dy = y - q_pts[2 * (j - 1) + 1];
        const double len2 = dx * dx + dy * dy;
        if ((dx != 0.0 || dy != 0.0) && len2 <= min_seg_len2) {
            q_has_tiny_seg = true;
        }
    }
    const bool q_endcap_safe = (!q_has_tiny_seg) && polyline_endcap_safe(q_pts, m, q_half_w);
    const double q_pad = q_has_tiny_seg ? (2.0 * q_half_w + eps) : (q_half_w + eps);
    q_minx -= q_pad;
    q_miny -= q_pad;
    q_maxx += q_pad;
    q_maxy += q_pad;

    const double inner_eps = (eps > 0.01) ? eps : 0.01;
    const double* self_aabb = (self_idx >= 0 && self_idx < n) ? (aabbs + 4 * self_idx) : nullptr;

    std::vector<BlockAABB> q_blocks;
    bool q_blocks_built = false;
    bool q_has_nondeg = false;
    Py_ssize_t q_first_seg = -1;
    Py_ssize_t q_last_seg = -1;

    auto ensure_q_blocks = [&]() noexcept {
        if (!q_blocks_built) {
            build_q_blocks(q_pts, m, q_pad, q_blocks, q_has_nondeg);
            for (Py_ssize_t j = 0; j < m - 1; ++j) {
                const double dx = q_pts[2 * j + 2] - q_pts[2 * j];
                const double dy = q_pts[2 * j + 3] - q_pts[2 * j + 1];
                const double len2 = dx * dx + dy * dy;
                if (len2 > 1e-24) {
                    if (q_first_seg < 0) q_first_seg = j;
                    q_last_seg = j;
                } else if (dx != 0.0 || dy != 0.0) {
                    q_has_tiny_seg = true;
                }
            }
            q_blocks_built = true;
        }
    };

    std::vector<CandHit> hits;
    hits.reserve(16);

    auto push_hit = [&](Py_ssize_t idx, const double* cand_aabb, uint8_t status) noexcept {
        if ((q_has_tiny_seg || !q_endcap_safe) && status == 2) {
            status = 1;
        }
        double d_lb = 0.0;
        if (self_aabb != nullptr) {
            const double raw = aabb_dist(self_aabb, cand_aabb);
            d_lb = raw > 1e-3 ? (raw - 1e-3) : 0.0;
        }
        hits.push_back(CandHit{d_lb, idx, status});
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i == self_idx) {
            continue;
        }
        const double* b = aabbs + 4 * i;
        if (b[2] < q_minx || b[0] > q_maxx || b[3] < q_miny || b[1] > q_maxy) {
            continue;
        }
        if (q_has_tiny_seg) [[unlikely]] {
            // GEOS SIMPLIFY_FACTOR=0.01 may drop short segments and shift flat-cap/offset edges
            // outside S/U; defer all AABB-overlapping candidates to exact GEOS.
            push_hit(i, b, 1);
            continue;
        }
        const uint8_t kind = kinds[i];
        ensure_q_blocks();
        if (kind == 2) {
            if (!q_has_nondeg) {
                if (q_pts[0] >= b[0] - q_pad && q_pts[0] <= b[2] + q_pad &&
                    q_pts[1] >= b[1] - q_pad && q_pts[1] <= b[3] + q_pad) {
                    push_hit(i, b, 1);
                }
            } else if (has_any_local_seg(q_pts, q_blocks, b, q_pad)) {
                push_hit(i, b, 1);
            }
            continue;
        }
        const double hxi = hx[i];
        const double hyi = hy[i];
        const OBB2D box_out = make_obb(cx[i], cy[i], hxi + eps, hyi + eps, ux[i], uy[i]);
        const bool has_inner_box = (hxi > inner_eps + 1e-3) && (hyi > inner_eps + 1e-3);
        const OBB2D box_in = has_inner_box
            ? make_obb(cx[i], cy[i], hxi - inner_eps, hyi - inner_eps, ux[i], uy[i])
            : OBB2D{};

        uint8_t status = classify_obb_vs_q(
            box_out, box_in, has_inner_box, q_pts, m, q_half_w, eps, inner_eps, q_blocks, q_has_nondeg);
        if (status == 2) {
            push_hit(i, b, 2);
            continue;
        }
        if (kind == 0) {
            if (status == 1) {
                push_hit(i, b, 1);
            }
            continue;
        }
        // kind == 1: also check IDM projected polyline (can upgrade 0->1/2 or 1->2).
        PyObject* poly_obj = PyList_GET_ITEM(polylines_obj, i);
        if (poly_obj == Py_None) {
            push_hit(i, b, 1);
            continue;
        }
        ScopedBuffer p_buf;
        if (!p_buf.acquire(poly_obj)) {
            return nullptr;
        }
        if (p_buf.view.ndim != 2 || p_buf.view.shape[1] != 2 ||
            p_buf.view.itemsize != sizeof(double)) {
            PyErr_SetString(PyExc_ValueError, "entry polyline must be contiguous float64[K, 2]");
            return nullptr;
        }
        const auto* p_pts = static_cast<const double*>(p_buf.view.buf);
        const Py_ssize_t k = p_buf.view.shape[0];
        bool p_has_short_seg = false;
        if (k >= 3 && entry_hw[i] > 0.0) {
            const double p_min = std::max(1e-12, 0.011 * entry_hw[i]);
            const double p_min2 = p_min * p_min;
            for (Py_ssize_t j = 0; j < k - 1; ++j) {
                const double pdx = p_pts[2 * j + 2] - p_pts[2 * j];
                const double pdy = p_pts[2 * j + 3] - p_pts[2 * j + 1];
                const double plen2 = pdx * pdx + pdy * pdy;
                if ((pdx != 0.0 || pdy != 0.0) && plen2 <= p_min2) {
                    p_has_short_seg = true;
                    break;
                }
            }
        }
        if (p_has_short_seg) [[unlikely]] {
            push_hit(i, b, 1);
            continue;
        }
        uint8_t p_status = classify_polyline_vs_q(
            p_pts, k, entry_hw[i], q_pts, m, q_half_w, eps, inner_eps, q_blocks, q_has_nondeg);
        if (p_status == 2 && !polyline_endcap_safe(p_pts, k, entry_hw[i])) {
            p_status = 1;
        }
        if (p_status > status) {
            status = p_status;
        }
        if (status > 0) {
            push_hit(i, b, status);
        }
    }

    if (hits.size() > 1) {
        std::sort(hits.begin(), hits.end(), [](const CandHit& a, const CandHit& b) noexcept {
            if (a.d_lb != b.d_lb) {
                return a.d_lb < b.d_lb;
            }
            return a.idx < b.idx;
        });
    }

    PyObject* out = PyList_New(static_cast<Py_ssize_t>(hits.size()));
    if (!out) {
        return nullptr;
    }
    for (size_t k = 0; k < hits.size(); ++k) {
        PyObject* tup = PyTuple_New(3);
        if (!tup) {
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* idx_obj = PyLong_FromSsize_t(hits[k].idx);
        PyObject* lb_obj = PyFloat_FromDouble(hits[k].d_lb);
        PyObject* st_obj = PyLong_FromLong(static_cast<long>(hits[k].status));
        if (!idx_obj || !lb_obj || !st_obj) {
            Py_XDECREF(idx_obj);
            Py_XDECREF(lb_obj);
            Py_XDECREF(st_obj);
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, idx_obj);
        PyTuple_SET_ITEM(tup, 1, lb_obj);
        PyTuple_SET_ITEM(tup, 2, st_obj);
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(k), tup);
    }
    return out;
}

PyObject* corridor_query_nearest_geos_impl(
    const double* q_pts,
    Py_ssize_t m,
    double q_half_w,
    Py_ssize_t n,
    PyObject* aabbs_obj,
    PyObject* kinds_obj,
    PyObject* cx_obj,
    PyObject* cy_obj,
    PyObject* hx_obj,
    PyObject* hy_obj,
    PyObject* ux_obj,
    PyObject* uy_obj,
    PyObject* polylines_obj,
    PyObject* entry_hw_obj,
    Py_ssize_t self_idx,
    double eps,
    PyObject* agent_token_obj,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    PyObject* geom_map_dict) {
    if (!ensure_geos_bridge()) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS bridge unavailable");
        return nullptr;
    }
    if (!PyList_Check(polylines_obj) || !PyList_Check(ids_list) ||
        !PyList_Check(geoms_list) || !PyList_Check(lazy_spec_list) || !PyDict_Check(geom_map_dict)) {
        PyErr_SetString(PyExc_TypeError, "Invalid container types for corridor_query_nearest_geos");
        return nullptr;
    }
    if (m <= 0 || n <= 0) {
        Py_RETURN_NONE;
    }

    ScopedBuffer aabbs_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, hw_buf;
    if (!aabbs_buf.acquire(aabbs_obj) ||
        !kinds_buf.acquire(kinds_obj) ||
        !cx_buf.acquire(cx_obj) ||
        !cy_buf.acquire(cy_obj) ||
        !hx_buf.acquire(hx_obj) ||
        !hy_buf.acquire(hy_obj) ||
        !ux_buf.acquire(ux_obj) ||
        !uy_buf.acquire(uy_obj) ||
        !hw_buf.acquire(entry_hw_obj)) {
        return nullptr;
    }

    const auto* aabbs = static_cast<const double*>(aabbs_buf.view.buf);
    const auto* kinds = static_cast<const uint8_t*>(kinds_buf.view.buf);
    const auto* cx = static_cast<const double*>(cx_buf.view.buf);
    const auto* cy = static_cast<const double*>(cy_buf.view.buf);
    const auto* hx = static_cast<const double*>(hx_buf.view.buf);
    const auto* hy = static_cast<const double*>(hy_buf.view.buf);
    const auto* ux = static_cast<const double*>(ux_buf.view.buf);
    const auto* uy = static_cast<const double*>(uy_buf.view.buf);
    const auto* entry_hw = static_cast<const double*>(hw_buf.view.buf);

    const double min_seg_len = (m >= 3 && q_half_w > 0.0) ? std::max(1e-12, 0.011 * q_half_w) : 1e-12;
    const double min_seg_len2 = min_seg_len * min_seg_len;
    bool q_has_tiny_seg = false;
    double q_minx = q_pts[0], q_maxx = q_pts[0];
    double q_miny = q_pts[1], q_maxy = q_pts[1];
    for (Py_ssize_t j = 1; j < m; ++j) {
        const double x = q_pts[2 * j];
        const double y = q_pts[2 * j + 1];
        if (x < q_minx) q_minx = x;
        if (x > q_maxx) q_maxx = x;
        if (y < q_miny) q_miny = y;
        if (y > q_maxy) q_maxy = y;
        const double dx = x - q_pts[2 * (j - 1)];
        const double dy = y - q_pts[2 * (j - 1) + 1];
        const double len2 = dx * dx + dy * dy;
        if ((dx != 0.0 || dy != 0.0) && len2 <= min_seg_len2) {
            q_has_tiny_seg = true;
        }
    }
    if (q_has_tiny_seg) [[unlikely]] {
        return Py_BuildValue("(On)", g_geos.str_tie_tag, static_cast<Py_ssize_t>(0));
    }
    const bool q_endcap_safe = polyline_endcap_safe(q_pts, m, q_half_w);
    const double q_pad = q_half_w + eps;
    q_minx -= q_pad;
    q_miny -= q_pad;
    q_maxx += q_pad;
    q_maxy += q_pad;

    const double inner_eps = (eps > 0.01) ? eps : 0.01;
    const double* self_aabb = (self_idx >= 0 && self_idx < n) ? (aabbs + 4 * self_idx) : nullptr;

    std::vector<BlockAABB> q_blocks;
    bool q_blocks_built = false;
    bool q_has_nondeg = false;
    Py_ssize_t q_first_seg = -1;
    Py_ssize_t q_last_seg = -1;

    auto ensure_q_blocks = [&]() noexcept {
        if (!q_blocks_built) {
            build_q_blocks(q_pts, m, q_pad, q_blocks, q_has_nondeg);
            for (Py_ssize_t j = 0; j < m - 1; ++j) {
                const double dx = q_pts[2 * j + 2] - q_pts[2 * j];
                const double dy = q_pts[2 * j + 3] - q_pts[2 * j + 1];
                const double len2 = dx * dx + dy * dy;
                if (len2 > 1e-24) {
                    if (q_first_seg < 0) q_first_seg = j;
                    q_last_seg = j;
                } else if (dx != 0.0 || dy != 0.0) {
                    q_has_tiny_seg = true;
                }
            }
            q_blocks_built = true;
        }
    };

    std::vector<CandHit> hits;
    hits.reserve(16);

    auto push_hit = [&](Py_ssize_t idx, const double* cand_aabb, uint8_t status) noexcept {
        if ((q_has_tiny_seg || !q_endcap_safe) && status == 2) {
            status = 1;
        }
        double d_lb = 0.0;
        if (self_aabb != nullptr) {
            const double raw = aabb_dist(self_aabb, cand_aabb);
            d_lb = raw > 1e-3 ? (raw - 1e-3) : 0.0;
        }
        hits.push_back(CandHit{d_lb, idx, status});
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        if (i == self_idx) {
            continue;
        }
        const double* b = aabbs + 4 * i;
        if (b[2] < q_minx || b[0] > q_maxx || b[3] < q_miny || b[1] > q_maxy) {
            continue;
        }
        const uint8_t kind = kinds[i];
        ensure_q_blocks();
        if (q_has_tiny_seg) [[unlikely]] {
            return Py_BuildValue("(On)", g_geos.str_tie_tag, static_cast<Py_ssize_t>(0));
        }
        if (kind == 2) {
            if (!q_has_nondeg) {
                if (q_pts[0] >= b[0] - q_pad && q_pts[0] <= b[2] + q_pad &&
                    q_pts[1] >= b[1] - q_pad && q_pts[1] <= b[3] + q_pad) {
                    push_hit(i, b, 1);
                }
            } else if (has_any_local_seg(q_pts, q_blocks, b, q_pad)) {
                push_hit(i, b, 1);
            }
            continue;
        }
        const double hxi = hx[i];
        const double hyi = hy[i];
        const OBB2D box_out = make_obb(cx[i], cy[i], hxi + eps, hyi + eps, ux[i], uy[i]);
        const bool has_inner_box = (hxi > inner_eps + 1e-3) && (hyi > inner_eps + 1e-3);
        const OBB2D box_in = has_inner_box
            ? make_obb(cx[i], cy[i], hxi - inner_eps, hyi - inner_eps, ux[i], uy[i])
            : OBB2D{};

        uint8_t status = classify_obb_vs_q(
            box_out, box_in, has_inner_box, q_pts, m, q_half_w, eps, inner_eps, q_blocks, q_has_nondeg);
        if (status == 2) {
            push_hit(i, b, 2);
            continue;
        }
        if (kind == 0) {
            if (status == 1) {
                push_hit(i, b, 1);
            }
            continue;
        }
        PyObject* poly_obj = PyList_GET_ITEM(polylines_obj, i);
        if (poly_obj == Py_None) {
            push_hit(i, b, 1);
            continue;
        }
        ScopedBuffer p_buf;
        if (!p_buf.acquire(poly_obj)) {
            return nullptr;
        }
        const auto* p_pts = static_cast<const double*>(p_buf.view.buf);
        const Py_ssize_t k = p_buf.view.shape[0];
        bool p_has_short_seg = false;
        if (k >= 3 && entry_hw[i] > 0.0) {
            const double p_min = std::max(1e-12, 0.011 * entry_hw[i]);
            const double p_min2 = p_min * p_min;
            for (Py_ssize_t j = 0; j < k - 1; ++j) {
                const double pdx = p_pts[2 * j + 2] - p_pts[2 * j];
                const double pdy = p_pts[2 * j + 3] - p_pts[2 * j + 1];
                const double plen2 = pdx * pdx + pdy * pdy;
                if ((pdx != 0.0 || pdy != 0.0) && plen2 <= p_min2) {
                    p_has_short_seg = true;
                    break;
                }
            }
        }
        if (p_has_short_seg) [[unlikely]] {
            push_hit(i, b, 1);
            continue;
        }
        uint8_t p_status = classify_polyline_vs_q(
            p_pts, k, entry_hw[i], q_pts, m, q_half_w, eps, inner_eps, q_blocks, q_has_nondeg);
        if (p_status == 2 && !polyline_endcap_safe(p_pts, k, entry_hw[i])) {
            p_status = 1;
        }
        if (p_status > status) {
            status = p_status;
        }
        if (status > 0) {
            push_hit(i, b, status);
        }
    }

    if (hits.empty()) {
        Py_RETURN_NONE;
    }
    if (hits.size() > 1) {
        std::sort(hits.begin(), hits.end(), [](const CandHit& a, const CandHit& b) noexcept {
            if (a.d_lb != b.d_lb) {
                return a.d_lb < b.d_lb;
            }
            return a.idx < b.idx;
        });
    }

    void* ctx = g_geos.py_init_ctx();
    void* q_buf_g = nullptr;
    PyObject* self_py = nullptr;
    void* self_g = nullptr;
    Py_ssize_t lazy_delta = 0;

    double best_d = std::numeric_limits<double>::infinity();
    PyObject* best_gid = nullptr;
    PyObject* best_geom_py = nullptr;
    void* best_g = nullptr;
    bool has_hit = false;
    bool has_tie = false;
    thread_local std::vector<size_t> ignored_positions;
    ignored_positions.clear();

    const size_t n_cands = hits.size();
    for (size_t pos = 0; pos < n_cands; ++pos) {
        const CandHit& hit = hits[pos];
        if (has_hit && hit.d_lb > best_d) {
            break;
        }
        PyObject* gid = PyList_GET_ITEM(ids_list, hit.idx);
        const int in_tok = PyUnicode_Contains(agent_token_obj, gid);
        if (in_tok < 0) {
            if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
            return nullptr;
        }
        if (in_tok) {
            ignored_positions.push_back(pos);
            continue;
        }

        PyObject* cand_py = materialize_slot_geos(
            ctx, hit.idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
        if (!cand_py) {
            if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
            return nullptr;
        }
        void* cand_g = nullptr;
        if (!g_geos.py_get_geom(cand_py, &cand_g) || !cand_g) {
            if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
            PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
            return nullptr;
        }

        double d_pre = -1.0;
        if (hit.status != 2) {
            // If we already have a confirmed hit with distance best_d, check cheap exact
            // GEOSDistance(self_g, cand_g) before paying to construct q_buf_g: if d > best_d,
            // this candidate cannot beat or tie best_d regardless of corridor intersection.
            if (has_hit && self_g != nullptr && !q_buf_g) {
                double d_chk = 0.0;
                if (!g_geos.distance(ctx, self_g, cand_g, &d_chk)) {
                    PyErr_SetString(PyExc_RuntimeError, "GEOS distance error");
                    return nullptr;
                }
                if (d_chk > best_d) {
                    continue;
                }
                d_pre = d_chk;
            }
            int fast_inter = -1;  // -1=unknown, 0=proven miss, 1=proven hit
            if (!q_buf_g && kinds[hit.idx] == 2 && q_has_nondeg && g_geos.prep_dwithin) {
                const double* cb = aabbs + 4 * hit.idx;
                if (cb[2] > cb[0] || cb[3] > cb[1]) {
                    thread_local std::vector<std::pair<Py_ssize_t, Py_ssize_t>> local_runs;
                    collect_local_seg_runs(q_pts, q_blocks, cb, q_pad, local_runs);
                    if (local_runs.empty()) {
                        fast_inter = 0;
                    } else if (const void* prep = get_cached_prepared_geos(ctx, cand_py, cand_g)) {
                        void* local_ls = make_local_ls_geos(ctx, q_pts, local_runs);
                        if (local_ls) {
                            const char within_miss = g_geos.prep_dwithin(ctx, prep, local_ls, q_half_w + 0.02);
                            g_geos.geom_destroy(ctx, local_ls);
                            if (within_miss == 0) {
                                fast_inter = 0;
                            } else if (within_miss == 1 && q_half_w * 0.98 > 0.02 && q_first_seg >= 0 && q_last_seg >= 0) {
                                // For flat-cap buffers, any point > 2*hw+0.05 from both endpoints has the full
                                // disk B(P, hw*cos(pi/64)) strictly inside buffer_flat(q_pts, hw).
                                const double end_guard = 2.0 * q_half_w + 0.05;
                                const double end_guard2 = end_guard * end_guard;
                                const double e0x = q_pts[2 * q_first_seg];
                                const double e0y = q_pts[2 * q_first_seg + 1];
                                const double e1x = q_pts[2 * (q_last_seg + 1)];
                                const double e1y = q_pts[2 * (q_last_seg + 1) + 1];
                                auto pt_safe = [&](Py_ssize_t vi) noexcept -> bool {
                                    const double px = q_pts[2 * vi];
                                    const double py = q_pts[2 * vi + 1];
                                    const double d0x = px - e0x, d0y = py - e0y;
                                    if (d0x * d0x + d0y * d0y <= end_guard2) return false;
                                    const double d1x = px - e1x, d1y = py - e1y;
                                    return (d1x * d1x + d1y * d1y) > end_guard2;
                                };
                                thread_local std::vector<std::pair<Py_ssize_t, Py_ssize_t>> inner_runs;
                                inner_runs.clear();
                                for (const auto& r : local_runs) {
                                    for (Py_ssize_t j = r.first; j < r.second; ++j) {
                                        if (pt_safe(j) && pt_safe(j + 1)) {
                                            if (!inner_runs.empty() && inner_runs.back().second == j) {
                                                inner_runs.back().second = j + 1;
                                            } else {
                                                inner_runs.emplace_back(j, j + 1);
                                            }
                                        }
                                    }
                                }
                                if (!inner_runs.empty()) {
                                    void* inner_ls = make_local_ls_geos(ctx, q_pts, inner_runs);
                                    if (inner_ls) {
                                        const char within_hit =
                                            g_geos.prep_dwithin(ctx, prep, inner_ls, q_half_w * 0.98 - 0.02);
                                        g_geos.geom_destroy(ctx, inner_ls);
                                        if (within_hit == 1) {
                                            fast_inter = 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (fast_inter == 0) {
                continue;
            }
            if (fast_inter < 0) {
                if (!q_buf_g) {
                    q_buf_g = make_buffer_geos(ctx, q_pts, m, q_half_w, 2);
                    if (!q_buf_g) {
                        PyErr_SetString(PyExc_RuntimeError, "GEOS q_buf creation failed");
                        return nullptr;
                    }
                }
                const char inter = g_geos.intersects(ctx, cand_g, q_buf_g);
                if (inter == 2) {
                    g_geos.geom_destroy(ctx, q_buf_g);
                    PyErr_SetString(PyExc_RuntimeError, "GEOS intersects error");
                    return nullptr;
                }
                if (inter == 0) {
                    continue;
                }
            }
        }

        if (!self_g) {
            self_py = materialize_slot_geos(
                ctx, self_idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
            if (!self_py || !g_geos.py_get_geom(self_py, &self_g) || !self_g) {
                if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
                if (!PyErr_Occurred()) {
                    PyErr_SetString(PyExc_TypeError, "Self slot is not a GEOS geometry");
                }
                return nullptr;
            }
        }

        if (!has_hit && pos == n_cands - 1) {
            if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
            double nd = 0.0;
            if (!geos_nearest_dist_raw(ctx, self_g, cand_g, nd)) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
                return nullptr;
            }
            return Py_BuildValue("(OOdn)", gid, cand_py, nd, lazy_delta);
        }

        if (!has_hit && pos < n_cands - 1) {
            double nd = 0.0;
            if (!geos_nearest_dist_raw(ctx, self_g, cand_g, nd)) {
                if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
                PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
                return nullptr;
            }
            if (hits[pos + 1].d_lb > nd + 1e-9) {
                if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
                return Py_BuildValue("(OOdn)", gid, cand_py, nd, lazy_delta);
            }
        }

        double d = d_pre;
        if (d < 0.0 && !g_geos.distance(ctx, self_g, cand_g, &d)) {
            if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
            PyErr_SetString(PyExc_RuntimeError, "GEOS distance error");
            return nullptr;
        }
        if (!has_hit || d < best_d) {
            best_d = d;
            best_gid = gid;
            best_geom_py = cand_py;
            best_g = cand_g;
            has_hit = true;
            has_tie = false;
        } else if (d == best_d) {
            has_tie = true;
        }
    }

    if (!has_hit && !ignored_positions.empty()) {
        // Upstream parity: if an entry whose id is a proper substring of agent_token intersects the
        // corridor while no non-substring entry does, intersecting_agents.size > 1 triggers
        // get_nearest_entry_to(agent_token) on an empty STRtree (raising TypeError). Route to fallback.
        for (size_t pos : ignored_positions) {
            const CandHit& hit = hits[pos];
            PyObject* cand_py = materialize_slot_geos(
                ctx, hit.idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
            if (!cand_py) {
                if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
                return nullptr;
            }
            void* cand_g = nullptr;
            if (!g_geos.py_get_geom(cand_py, &cand_g) || !cand_g) {
                if (q_buf_g) g_geos.geom_destroy(ctx, q_buf_g);
                PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
                return nullptr;
            }
            if (!q_buf_g) {
                q_buf_g = make_buffer_geos(ctx, q_pts, m, q_half_w, 2);
                if (!q_buf_g) {
                    PyErr_SetString(PyExc_RuntimeError, "GEOS q_buf creation failed");
                    return nullptr;
                }
            }
            const char inter = g_geos.intersects(ctx, cand_g, q_buf_g);
            if (inter == 2) {
                g_geos.geom_destroy(ctx, q_buf_g);
                PyErr_SetString(PyExc_RuntimeError, "GEOS intersects error");
                return nullptr;
            }
            if (inter == 1) {
                g_geos.geom_destroy(ctx, q_buf_g);
                return Py_BuildValue("(On)", g_geos.str_tie_tag, lazy_delta);
            }
        }
    }

    if (q_buf_g) {
        g_geos.geom_destroy(ctx, q_buf_g);
    }
    if (!has_hit) {
        if (lazy_delta != 0) {
            return Py_BuildValue("(On)", Py_None, lazy_delta);
        }
        Py_RETURN_NONE;
    }
    if (!has_tie) {
        double nd = 0.0;
        if (!geos_nearest_dist_raw(ctx, self_g, best_g, nd)) {
            PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
            return nullptr;
        }
        return Py_BuildValue("(OOdn)", best_gid, best_geom_py, nd, lazy_delta);
    }
    return Py_BuildValue("(On)", g_geos.str_tie_tag, lazy_delta);
}

// End-to-end C++20 corridor prefilter + lazy GEOS materialization + exact nearest query.
PyObject* py_corridor_query_nearest_geos(PyObject* /*self*/, PyObject* args) {
    PyObject* q_pts_obj = nullptr;
    double q_half_w = 0.0;
    Py_ssize_t n = 0;
    PyObject* aabbs_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* hx_obj = nullptr;
    PyObject* hy_obj = nullptr;
    PyObject* ux_obj = nullptr;
    PyObject* uy_obj = nullptr;
    PyObject* polylines_obj = nullptr;
    PyObject* entry_hw_obj = nullptr;
    Py_ssize_t self_idx = -1;
    double eps = 0.005;
    PyObject* agent_token_obj = nullptr;
    PyObject* ids_list = nullptr;
    PyObject* geoms_list = nullptr;
    PyObject* lazy_spec_list = nullptr;
    PyObject* geom_map_dict = nullptr;

    if (!PyArg_ParseTuple(
            args, "OdnOOOOOOOOOOndOOOOO",
            &q_pts_obj, &q_half_w, &n,
            &aabbs_obj, &kinds_obj,
            &cx_obj, &cy_obj, &hx_obj, &hy_obj, &ux_obj, &uy_obj,
            &polylines_obj, &entry_hw_obj, &self_idx, &eps,
            &agent_token_obj, &ids_list, &geoms_list, &lazy_spec_list, &geom_map_dict)) {
        return nullptr;
    }
    ScopedBuffer q_buf;
    if (!q_buf.acquire(q_pts_obj)) {
        return nullptr;
    }
    return corridor_query_nearest_geos_impl(
        static_cast<const double*>(q_buf.view.buf), q_buf.view.shape[0], q_half_w, n,
        aabbs_obj, kinds_obj, cx_obj, cy_obj, hx_obj, hy_obj, ux_obj, uy_obj,
        polylines_obj, entry_hw_obj, self_idx, eps,
        agent_token_obj, ids_list, geoms_list, lazy_spec_list, geom_map_dict);
}

// Classify candidate OBB against square-capped query polyline q_pts (IDMPlanner):
//   0 = proven disjoint, 1 = borderline, 2 = proven strictly intersecting interior.
inline uint8_t classify_obb_vs_q_square(
    const OBB2D& box_outer,
    const OBB2D& box_inner,
    bool has_inner_box,
    const double* q_pts,
    Py_ssize_t /*m*/,
    double q_half_w,
    double eps,
    double inner_eps,
    const std::vector<BlockAABB>& q_blocks,
    bool q_has_nondeg,
    Py_ssize_t first_seg,
    Py_ssize_t last_seg,
    bool is_closed) noexcept {
    constexpr double kSqrt2 = 1.4142135623730951;
    const double q_r = q_half_w + eps;
    const double q_r2 = q_r * q_r;
    const double q_pad_sq = q_half_w * kSqrt2 + eps;
    if (!q_has_nondeg) {
        return obb_intersects_disk(box_outer, q_pts[0], q_pts[1], q_pad_sq, q_pad_sq * q_pad_sq) ? 1 : 0;
    }

    const double q_hw_in = q_half_w - inner_eps;
    const bool can_inner_q = has_inner_box && (q_hw_in > 1e-3);
    uint8_t status = 0;

    for (const auto& blk : q_blocks) {
        if (blk.maxx < box_outer.minx || blk.minx > box_outer.maxx ||
            blk.maxy < box_outer.miny || blk.miny > box_outer.maxy) {
            continue;
        }
        for (Py_ssize_t j = blk.seg_start; j < blk.seg_end; ++j) {
            const double ax = q_pts[2 * j];
            const double ay = q_pts[2 * j + 1];
            const double bx = q_pts[2 * j + 2];
            const double by = q_pts[2 * j + 3];
            const double seg_pad = (j == first_seg || j == last_seg) ? q_pad_sq : q_r;
            const double s_minx = (ax < bx ? ax : bx) - seg_pad;
            const double s_maxx = (ax > bx ? ax : bx) + seg_pad;
            if (s_maxx < box_outer.minx || s_minx > box_outer.maxx) {
                continue;
            }
            const double s_miny = (ay < by ? ay : by) - seg_pad;
            const double s_maxy = (ay > by ? ay : by) + seg_pad;
            if (s_maxy < box_outer.miny || s_miny > box_outer.maxy) {
                continue;
            }
            const double dx = bx - ax;
            const double dy = by - ay;
            const double len2 = dx * dx + dy * dy;
            if (len2 <= 1e-24) {
                if (dx != 0.0 || dy != 0.0) {
                    return 1;
                }
                continue;
            }
            const double len = std::sqrt(len2);
            const double inv_len = 1.0 / len;
            const double ux = dx * inv_len;
            const double uy = dy * inv_len;

            const double ext_s_out = (j == first_seg) ? q_half_w : 0.0;
            const double ext_e_out = (j == last_seg) ? q_half_w : 0.0;
            const double ext_s_in = (!is_closed && j == first_seg) ? q_half_w : 0.0;
            const double ext_e_in = (!is_closed && j == last_seg) ? q_half_w : 0.0;

            if (can_inner_q) {
                const double hl_in = 0.5 * (len + ext_s_in + ext_e_in) - inner_eps;
                if (hl_in > 1e-3) {
                    const double scx_in = 0.5 * (ax + bx) + 0.5 * (ext_e_in - ext_s_in) * ux;
                    const double scy_in = 0.5 * (ay + by) + 0.5 * (ext_e_in - ext_s_in) * uy;
                    const OBB2D seg_in = make_obb(scx_in, scy_in, hl_in, q_hw_in, ux, uy);
                    if (obb_intersects_obb_slack(box_inner, seg_in, -1e-9)) {
                        return 2;
                    }
                }
            }
            if (status == 0) {
                const double hl_out = 0.5 * (len + ext_s_out + ext_e_out) + eps;
                const double scx_out = 0.5 * (ax + bx) + 0.5 * (ext_e_out - ext_s_out) * ux;
                const double scy_out = 0.5 * (ay + by) + 0.5 * (ext_e_out - ext_s_out) * uy;
                const OBB2D seg_out = make_obb(scx_out, scy_out, hl_out, q_r, ux, uy);
                if (obb_intersects_obb_slack(box_outer, seg_out, 1e-9)) {
                    status = 1;
                } else {
                    if (j > first_seg && obb_intersects_disk(box_outer, ax, ay, q_r, q_r2)) {
                        status = 1;
                    } else if (j < last_seg && obb_intersects_disk(box_outer, bx, by, q_r, q_r2)) {
                        status = 1;
                    }
                }
            }
        }
    }
    return status;
}

// Raw buffer-level square-cap + ego-box corridor query core (reused by single-query & multi-step rollout).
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
    double eps) noexcept {
    PlannerQueryRaw out;
    if (m <= 0 || n <= 0) {
        return out;
    }
    // Upstream OrientedBox.geometry uses h + pi/2 which shears/degenerates for |h| > 1e6;
    // fall back to exact Shapely/GEOS whenever ego heading exceeds safe orthogonal range
    // or any ego box scalar is non-finite.
    if (!(std::fabs(ego_h) <= 1e6) ||
        !std::isfinite(ego_cx) || !std::isfinite(ego_cy) ||
        !std::isfinite(ego_w) || !std::isfinite(ego_l)) [[unlikely]] {
        out.kind = PlannerQueryRaw::kTie;
        return out;
    }

    constexpr double kSqrt2 = 1.4142135623730951;
    const double q_r = q_half_w + eps;
    const double q_pad_sq = q_half_w * kSqrt2 + eps;
    const double inner_eps = (eps > 0.01) ? eps : 0.01;

    const double ego_hx = 0.5 * ego_l;
    const double ego_hy = 0.5 * ego_w;
    const double ego_ux = std::cos(ego_h);
    const double ego_uy = std::sin(ego_h);
    const OBB2D ego_out = make_obb(ego_cx, ego_cy, ego_hx + eps, ego_hy + eps, ego_ux, ego_uy);
    const bool has_ego_in = (ego_hx > inner_eps + 1e-3) && (ego_hy > inner_eps + 1e-3);
    const OBB2D ego_in = has_ego_in
        ? make_obb(ego_cx, ego_cy, ego_hx - inner_eps, ego_hy - inner_eps, ego_ux, ego_uy)
        : OBB2D{};
    const double ego_aabb[4] = {ego_out.minx, ego_out.miny, ego_out.maxx, ego_out.maxy};

    const double min_seg_len = (m >= 3 && q_half_w > 0.0) ? std::max(1e-12, 0.011 * q_half_w) : 1e-12;
    const double min_seg_len2 = min_seg_len * min_seg_len;
    bool q_has_tiny_seg = false;
    double q_minx = q_pts[0], q_maxx = q_pts[0];
    double q_miny = q_pts[1], q_maxy = q_pts[1];
    for (Py_ssize_t j = 1; j < m; ++j) {
        const double x = q_pts[2 * j];
        const double y = q_pts[2 * j + 1];
        if (x < q_minx) q_minx = x;
        if (x > q_maxx) q_maxx = x;
        if (y < q_miny) q_miny = y;
        if (y > q_maxy) q_maxy = y;
        const double dx = x - q_pts[2 * (j - 1)];
        const double dy = y - q_pts[2 * (j - 1) + 1];
        const double len2 = dx * dx + dy * dy;
        if ((dx != 0.0 || dy != 0.0) && len2 <= min_seg_len2) {
            q_has_tiny_seg = true;
        }
    }
    if (q_has_tiny_seg) [[unlikely]] {
        out.kind = PlannerQueryRaw::kTie;
        return out;
    }
    q_minx -= q_pad_sq;
    q_miny -= q_pad_sq;
    q_maxx += q_pad_sq;
    q_maxy += q_pad_sq;

    const double comb_minx = (q_minx < ego_out.minx) ? q_minx : ego_out.minx;
    const double comb_miny = (q_miny < ego_out.miny) ? q_miny : ego_out.miny;
    const double comb_maxx = (q_maxx > ego_out.maxx) ? q_maxx : ego_out.maxx;
    const double comb_maxy = (q_maxy > ego_out.maxy) ? q_maxy : ego_out.maxy;

    thread_local std::vector<BlockAABB> q_blocks;
    q_blocks.clear();
    bool q_blocks_built = false;
    bool q_has_nondeg = false;
    Py_ssize_t first_seg = -1;
    Py_ssize_t last_seg = -1;
    bool is_closed = false;

    thread_local std::vector<CandHit> hits;
    hits.clear();

    auto push_hit = [&](Py_ssize_t idx, const double* cand_aabb, uint8_t status) noexcept {
        const double raw = aabb_dist(ego_aabb, cand_aabb);
        const double d_lb = raw > 1e-3 ? (raw - 1e-3) : 0.0;
        hits.push_back(CandHit{d_lb, idx, status});
    };

    auto ensure_q_blocks = [&]() noexcept {
        if (!q_blocks_built) {
            build_q_blocks(q_pts, m, q_pad_sq, q_blocks, q_has_nondeg);
            for (Py_ssize_t j = 0; j < m - 1; ++j) {
                const double dx = q_pts[2 * j + 2] - q_pts[2 * j];
                const double dy = q_pts[2 * j + 3] - q_pts[2 * j + 1];
                const double len2 = dx * dx + dy * dy;
                if (len2 > 1e-24) {
                    if (first_seg < 0) first_seg = j;
                    last_seg = j;
                } else if (dx != 0.0 || dy != 0.0) {
                    q_has_tiny_seg = true;
                }
            }
            if (q_has_nondeg) {
                is_closed = (m >= 3 &&
                    std::fabs(q_pts[0] - q_pts[2 * (m - 1)]) <= 1e-12 &&
                    std::fabs(q_pts[1] - q_pts[2 * (m - 1) + 1]) <= 1e-12);
            }
            q_blocks_built = true;
        }
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        const double* b = aabbs + 4 * i;
        if (b[2] < comb_minx || b[0] > comb_maxx || b[3] < comb_miny || b[1] > comb_maxy) {
            continue;
        }
        const uint8_t kind = kinds[i];
        ensure_q_blocks();
        if (q_has_tiny_seg) [[unlikely]] {
            // Microscopic non-zero segment (0 < len <= 1e-12): GEOS still orients square caps
            // along it, so defer to exact Shapely/GEOS fallback for strict bit-exactness.
            out.kind = PlannerQueryRaw::kTie;
            return out;
        }
        if (kind != 0) {
            const bool overlaps_ego = !(b[2] < ego_out.minx || b[0] > ego_out.maxx ||
                                        b[3] < ego_out.miny || b[1] > ego_out.maxy);
            if (overlaps_ego) {
                push_hit(i, b, 1);
            } else if (!q_has_nondeg) {
                if (q_pts[0] >= b[0] - q_pad_sq && q_pts[0] <= b[2] + q_pad_sq &&
                    q_pts[1] >= b[1] - q_pad_sq && q_pts[1] <= b[3] + q_pad_sq) {
                    push_hit(i, b, 1);
                }
            } else if (has_any_local_seg(q_pts, q_blocks, b, q_r, first_seg, last_seg, q_pad_sq)) {
                push_hit(i, b, 1);
            }
            continue;
        }
        const double hxi = hx[i];
        const double hyi = hy[i];
        const OBB2D box_out = make_obb(cx[i], cy[i], hxi + eps, hyi + eps, ux[i], uy[i]);
        const bool has_inner_box = (hxi > inner_eps + 1e-3) && (hyi > inner_eps + 1e-3);
        const OBB2D box_in = has_inner_box
            ? make_obb(cx[i], cy[i], hxi - inner_eps, hyi - inner_eps, ux[i], uy[i])
            : OBB2D{};

        uint8_t status = 0;
        if (has_inner_box && has_ego_in && obb_intersects_obb_slack(box_in, ego_in, -1e-9)) {
            status = 2;
        } else {
            status = classify_obb_vs_q_square(
                box_out, box_in, has_inner_box, q_pts, m, q_half_w, eps, inner_eps,
                q_blocks, q_has_nondeg, first_seg, last_seg, is_closed);
            if (status == 0 && obb_intersects_obb_slack(box_out, ego_out, 1e-9)) {
                status = 1;
            }
        }
        if (status > 0) {
            push_hit(i, b, status);
        }
    }

    if (hits.empty()) {
        return out;
    }
    if (hits.size() > 1) {
        std::sort(hits.begin(), hits.end(), [](const CandHit& a, const CandHit& b) noexcept {
            if (a.d_lb != b.d_lb) {
                return a.d_lb < b.d_lb;
            }
            return a.idx < b.idx;
        });
    }

    void* ctx = g_geos.py_init_ctx();
    void* q_poly_g = nullptr;
    void* ego_g = nullptr;
    void* ego_in_g = nullptr;
    Py_ssize_t lazy_delta = 0;

    double best_d = std::numeric_limits<double>::infinity();
    PyObject* best_gid = nullptr;
    PyObject* best_geom_py = nullptr;
    void* best_g = nullptr;
    bool has_hit = false;
    bool has_tie = false;

    thread_local std::vector<ConfirmedHit> confirmed;
    confirmed.clear();
    thread_local std::vector<size_t> deferred_positions;
    deferred_positions.clear();

    auto cleanup = [&]() noexcept {
        if (q_poly_g) g_geos.geom_destroy(ctx, q_poly_g);
        if (ego_g) g_geos.geom_destroy(ctx, ego_g);
        if (ego_in_g) g_geos.geom_destroy(ctx, ego_in_g);
    };

    auto ensure_ego_g = [&]() noexcept -> bool {
        if (!ego_g) {
            ego_g = make_box_geos(ctx, ego_cx, ego_cy, ego_h, ego_w, ego_l);
            if (!ego_g) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS ego box creation failed");
                return false;
            }
        }
        return true;
    };

    auto test_ego_in_hit = [&](void* cand_g) noexcept -> bool {
        if (!has_ego_in) {
            return false;
        }
        if (!ego_in_g) {
            ego_in_g = make_box_geos(
                ctx, ego_cx, ego_cy, ego_h, ego_w - 2.0 * inner_eps, ego_l - 2.0 * inner_eps);
            if (!ego_in_g) {
                return false;
            }
        }
        return g_geos.intersects(ctx, cand_g, ego_in_g) == 1;
    };

    // Exact candidate intersection check: uses O(log V) cached GEOSPreparedGeometry
    // ContainsXY + DistanceWithin for generic polygons (kind != 0) before ever building
    // the full square-cap + ego-box union polygon. Returns 1=intersects, 0=disjoint, -1=error.
    auto check_cand_intersects = [&](const CandHit& hit, PyObject* cand_py, void* cand_g) noexcept -> int {
        if (hit.status == 2) {
            return 1;
        }
        if (!q_poly_g && kinds[hit.idx] != 0 && q_has_nondeg && g_geos.prep_dwithin) {
            const double* cb = aabbs + 4 * hit.idx;
            if (cb[2] > cb[0] || cb[3] > cb[1]) {
                const bool overlaps_ego_out = !(cb[2] < ego_out.minx || cb[0] > ego_out.maxx ||
                                                cb[3] < ego_out.miny || cb[1] > ego_out.maxy);
                const bool overlaps_ego_in = has_ego_in &&
                    !(cb[2] < ego_in.minx || cb[0] > ego_in.maxx ||
                      cb[3] < ego_in.miny || cb[1] > ego_in.maxy);
                const double hit_thr = q_half_w * 0.98 - 0.02;
                const double miss_thr = q_half_w + 0.02;
                thread_local std::vector<std::pair<Py_ssize_t, Py_ssize_t>> local_runs;
                collect_local_seg_runs(
                    q_pts, q_blocks, cb, q_r, local_runs, first_seg, last_seg, q_pad_sq);
                if (!local_runs.empty()) {
                    if (const void* prep = get_cached_prepared_geos(ctx, cand_py, cand_g)) {
                        // Ultra-fast O(log V) midpoint contains_xy probe (0.5 us): if any polyline
                        // vertex lies inside cand_g, d_ls == 0 < hit_thr -> proven interior hit!
                        if (hit_thr > 0.0 && g_geos.prep_contains_xy) {
                            const Py_ssize_t mid_v = (local_runs[0].first + local_runs[0].second) / 2;
                            if (g_geos.prep_contains_xy(ctx, prep, q_pts[2 * mid_v], q_pts[2 * mid_v + 1]) == 1) {
                                return 1;
                            }
                        }
                        void* local_ls = make_local_ls_geos(ctx, q_pts, local_runs);
                        if (local_ls) {
                            const char within_miss = g_geos.prep_dwithin(ctx, prep, local_ls, miss_thr);
                            if (within_miss == 1) {
                                const char within_hit = (hit_thr > 0.0)
                                    ? g_geos.prep_dwithin(ctx, prep, local_ls, hit_thr)
                                    : 0;
                                g_geos.geom_destroy(ctx, local_ls);
                                if (within_hit == 1) {
                                    return 1;
                                }
                                if (overlaps_ego_in && test_ego_in_hit(cand_g)) {
                                    return 1;
                                }
                            } else {
                                g_geos.geom_destroy(ctx, local_ls);
                                if (within_miss == 0) {
                                    // Interior segments have exact buffer radius q_half_w; only the two
                                    // square caps at first_seg / last_seg extend up to q_half_w past the
                                    // endpoints (equivalently radius q_half_w from extended cap segments).
                                    const bool near_first = (first_seg >= 0) &&
                                        (cb[0] - q_pad_sq <= q_pts[2 * first_seg] &&
                                         q_pts[2 * first_seg] <= cb[2] + q_pad_sq &&
                                         cb[1] - q_pad_sq <= q_pts[2 * first_seg + 1] &&
                                         q_pts[2 * first_seg + 1] <= cb[3] + q_pad_sq);
                                    const bool near_last = (last_seg >= 0) &&
                                        (cb[0] - q_pad_sq <= q_pts[2 * (last_seg + 1)] &&
                                         q_pts[2 * (last_seg + 1)] <= cb[2] + q_pad_sq &&
                                         cb[1] - q_pad_sq <= q_pts[2 * (last_seg + 1) + 1] &&
                                         q_pts[2 * (last_seg + 1) + 1] <= cb[3] + q_pad_sq);
                                    bool proven_miss_ls = true;
                                    if (near_first || near_last) {
                                        auto check_cap_ext = [&](double ex, double ey, double ux_cap, double uy_cap) noexcept -> bool {
                                            double seg4[4] = {ex, ey, ex + q_half_w * ux_cap, ey + q_half_w * uy_cap};
                                            void* cs = make_coordseq_xy(ctx, seg4, 2);
                                            if (!cs) return false;
                                            void* els = g_geos.create_linestring(ctx, cs);
                                            if (!els) { return false; }
                                            const char cw = g_geos.prep_dwithin(ctx, prep, els, miss_thr);
                                            g_geos.geom_destroy(ctx, els);
                                            return cw == 0;
                                        };
                                        if (near_first) {
                                            const double dx = q_pts[2 * first_seg + 2] - q_pts[2 * first_seg];
                                            const double dy = q_pts[2 * first_seg + 3] - q_pts[2 * first_seg + 1];
                                            const double l = std::sqrt(dx * dx + dy * dy);
                                            if (!(l > 1e-12 && check_cap_ext(
                                                    q_pts[2 * first_seg], q_pts[2 * first_seg + 1], -dx / l, -dy / l))) {
                                                proven_miss_ls = false;
                                            }
                                        }
                                        if (proven_miss_ls && near_last) {
                                            const double dx = q_pts[2 * (last_seg + 1)] - q_pts[2 * last_seg];
                                            const double dy = q_pts[2 * (last_seg + 1) + 1] - q_pts[2 * last_seg + 1];
                                            const double l = std::sqrt(dx * dx + dy * dy);
                                            if (!(l > 1e-12 && check_cap_ext(
                                                    q_pts[2 * (last_seg + 1)], q_pts[2 * (last_seg + 1) + 1], dx / l, dy / l))) {
                                                proven_miss_ls = false;
                                            }
                                        }
                                    }
                                    if (proven_miss_ls) {
                                        if (!overlaps_ego_out) {
                                            return 0;
                                        }
                                        if (!ensure_ego_g()) {
                                            return -1;
                                        }
                                        if (g_geos.prep_dwithin(ctx, prep, ego_g, 0.02) == 0) {
                                            return 0;
                                        }
                                        if (overlaps_ego_in && test_ego_in_hit(cand_g)) {
                                            return 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    if (!overlaps_ego_out) {
                        return 0;
                    }
                    if (!ensure_ego_g()) {
                        return -1;
                    }
                    if (const void* prep = get_cached_prepared_geos(ctx, cand_py, cand_g)) {
                        if (g_geos.prep_dwithin(ctx, prep, ego_g, 0.02) == 0) {
                            return 0;
                        }
                    }
                    if (overlaps_ego_in && test_ego_in_hit(cand_g)) {
                        return 1;
                    }
                }
            }
        }
        if (!q_poly_g) {
            q_poly_g = make_idm_footprint_geos(
                ctx, q_pts, m, q_half_w, ego_cx, ego_cy, ego_h, ego_w, ego_l, 3);
            if (!q_poly_g) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS planner query polygon failed");
                return -1;
            }
        }
        const char inter = g_geos.intersects(ctx, cand_g, q_poly_g);
        if (inter == 2) {
            PyErr_SetString(PyExc_RuntimeError, "GEOS intersects error");
            return -1;
        }
        return inter ? 1 : 0;
    };

    const size_t n_cands = hits.size();
    size_t stop_pos = n_cands;
    thread_local std::vector<size_t> planner_ignored_positions;
    planner_ignored_positions.clear();
    for (size_t pos = 0; pos < n_cands; ++pos) {
        const CandHit& hit = hits[pos];
        if (has_hit && hit.d_lb > best_d) {
            stop_pos = pos;
            break;
        }
        PyObject* gid = PyList_GET_ITEM(ids_list, hit.idx);
        const int in_tok = PyUnicode_Contains(ego_token_obj, gid);
        if (in_tok < 0) {
            cleanup();
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }
        if (in_tok) {
            planner_ignored_positions.push_back(pos);
            continue;
        }

        PyObject* cand_py = materialize_slot_geos(
            ctx, hit.idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
        if (!cand_py) {
            cleanup();
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }
        void* cand_g = nullptr;
        if (!g_geos.py_get_geom(cand_py, &cand_g) || !cand_g) {
            cleanup();
            PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }

        // If we already have a confirmed hit with distance best_d, compute cheap exact
        // GEOSDistance(ego_g, cand_g) first when hit.status != 2: if d > best_d, this
        // candidate cannot win or tie best_d (defer only in case a later exact tie occurs).
        double d_pre = -1.0;
        if (has_hit && hit.status != 2 && ego_g != nullptr && !q_poly_g) {
            double d_chk = 0.0;
            if (!g_geos.distance(ctx, ego_g, cand_g, &d_chk)) {
                cleanup();
                PyErr_SetString(PyExc_RuntimeError, "GEOS distance error");
                out.kind = PlannerQueryRaw::kError;
                out.lazy_delta = lazy_delta;
                return out;
            }
            if (d_chk > best_d) {
                deferred_positions.push_back(pos);
                continue;
            }
            d_pre = d_chk;
        }

        const int inter = check_cand_intersects(hit, cand_py, cand_g);
        if (inter < 0) {
            cleanup();
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }
        if (inter == 0) {
            continue;
        }

        if (!ensure_ego_g()) {
            cleanup();
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }

        if (!has_hit && pos == n_cands - 1) {
            double nd = 0.0;
            const bool ok_nd = geos_nearest_dist_raw(ctx, ego_g, cand_g, nd);
            cleanup();
            if (!ok_nd) {
                PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
                out.kind = PlannerQueryRaw::kError;
                out.lazy_delta = lazy_delta;
                return out;
            }
            out.kind = PlannerQueryRaw::kHit;
            out.gid = gid;
            out.geom_py = cand_py;
            out.dist = nd;
            out.lazy_delta = lazy_delta;
            return out;
        }

        if (!has_hit && pos < n_cands - 1) {
            double nd = 0.0;
            if (!geos_nearest_dist_raw(ctx, ego_g, cand_g, nd)) {
                cleanup();
                PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
                out.kind = PlannerQueryRaw::kError;
                out.lazy_delta = lazy_delta;
                return out;
            }
            if (hits[pos + 1].d_lb > nd + 1e-9) {
                cleanup();
                out.kind = PlannerQueryRaw::kHit;
                out.gid = gid;
                out.geom_py = cand_py;
                out.dist = nd;
                out.lazy_delta = lazy_delta;
                return out;
            }
        }

        confirmed.push_back(ConfirmedHit{hit.idx, gid, cand_py, cand_g});

        double d = d_pre;
        if (d < 0.0 && !g_geos.distance(ctx, ego_g, cand_g, &d)) {
            cleanup();
            PyErr_SetString(PyExc_RuntimeError, "GEOS distance error");
            out.kind = PlannerQueryRaw::kError;
            out.lazy_delta = lazy_delta;
            return out;
        }
        if (!has_hit || d < best_d) {
            best_d = d;
            best_gid = gid;
            best_geom_py = cand_py;
            best_g = cand_g;
            has_hit = true;
            has_tie = false;
        } else if (d == best_d) {
            has_tie = true;
        }
    }

    out.lazy_delta = lazy_delta;
    if (!has_hit) {
        if (!planner_ignored_positions.empty()) {
            // Upstream parity: if an entry whose id is a substring of ego_token intersects the
            // corridor while no non-substring entry does, upstream calls get_nearest_entry_to(ego_token)
            // on an empty STRtree (raising TypeError). Route to Python fallback via kTie.
            for (size_t pos : planner_ignored_positions) {
                const CandHit& hit = hits[pos];
                PyObject* cand_py = materialize_slot_geos(
                    ctx, hit.idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
                if (!cand_py) {
                    cleanup();
                    out.kind = PlannerQueryRaw::kError;
                    out.lazy_delta = lazy_delta;
                    return out;
                }
                void* cand_g = nullptr;
                if (!g_geos.py_get_geom(cand_py, &cand_g) || !cand_g) {
                    cleanup();
                    PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
                    out.kind = PlannerQueryRaw::kError;
                    out.lazy_delta = lazy_delta;
                    return out;
                }
                const int inter = check_cand_intersects(hit, cand_py, cand_g);
                if (inter < 0) {
                    cleanup();
                    out.kind = PlannerQueryRaw::kError;
                    out.lazy_delta = lazy_delta;
                    return out;
                }
                if (inter == 1) {
                    cleanup();
                    out.kind = PlannerQueryRaw::kTie;
                    out.lazy_delta = lazy_delta;
                    return out;
                }
            }
        }
        cleanup();
        out.kind = PlannerQueryRaw::kNone;
        out.lazy_delta = lazy_delta;
        return out;
    }
    if (!has_tie) {
        double nd = 0.0;
        const bool ok_nd = geos_nearest_dist_raw(ctx, ego_g, best_g, nd);
        cleanup();
        if (!ok_nd) {
            PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
            out.kind = PlannerQueryRaw::kError;
            return out;
        }
        out.kind = PlannerQueryRaw::kHit;
        out.gid = best_gid;
        out.geom_py = best_geom_py;
        out.dist = nd;
        return out;
    }

    // Exact distance tie: resolve directly via libgeos GEOSSTRtree_nearest_generic_r when the full
    // intersecting subset has <= 10 entries (single STRtree leaf node) and either n <= 10 or all
    // confirmed entries have pairwise distinct envelope centers (100% permutation-invariant in GEOS).
    if (g_geos.strtree_create && g_geos.strtree_insert && g_geos.strtree_nearest_generic &&
        g_geos.strtree_destroy && g_geos.geom_get_extent && confirmed.size() <= 10) {
        bool overflow = false;
        auto scan_extra_pos = [&](size_t pos) noexcept -> bool {
            const CandHit& hit = hits[pos];
            PyObject* gid = PyList_GET_ITEM(ids_list, hit.idx);
            const int in_tok = PyUnicode_Contains(ego_token_obj, gid);
            if (in_tok < 0) {
                return false;
            }
            if (in_tok) {
                return true;
            }
            PyObject* cand_py = materialize_slot_geos(
                ctx, hit.idx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, lazy_delta);
            if (!cand_py) {
                return false;
            }
            void* cand_g = nullptr;
            if (!g_geos.py_get_geom(cand_py, &cand_g) || !cand_g) {
                PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
                return false;
            }
            const int inter = check_cand_intersects(hit, cand_py, cand_g);
            if (inter < 0) {
                return false;
            }
            if (inter == 1) {
                if (confirmed.size() >= 10) {
                    overflow = true;
                } else {
                    confirmed.push_back(ConfirmedHit{hit.idx, gid, cand_py, cand_g});
                }
            }
            return true;
        };
        for (size_t pos : deferred_positions) {
            if (!scan_extra_pos(pos)) {
                cleanup();
                out.kind = PlannerQueryRaw::kError;
                out.lazy_delta = lazy_delta;
                return out;
            }
            if (overflow) break;
        }
        for (size_t pos = stop_pos; !overflow && pos < n_cands; ++pos) {
            if (!scan_extra_pos(pos)) {
                cleanup();
                out.kind = PlannerQueryRaw::kError;
                out.lazy_delta = lazy_delta;
                return out;
            }
        }
        out.lazy_delta = lazy_delta;
        if (!overflow && confirmed.size() <= 10) {
            std::sort(confirmed.begin(), confirmed.end(), [](const ConfirmedHit& a, const ConfirmedHit& b) noexcept {
                return a.slot_idx < b.slot_idx;
            });
            // Always require pairwise distinct envelope centers before resolving a tie via C++ STRtree:
            // swap-with-last removal can permute slot_idx relative to dict insertion order even when n <= 10,
            // whereas distinct (cx, cy) centers are 100% permutation-invariant in GEOS STRtree.
            bool order_safe = false;
            {
                double cxs[10], cys[10];
                const size_t nc = confirmed.size();
                bool ext_ok = true;
                for (size_t k = 0; k < nc; ++k) {
                    double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
                    if (!g_geos.geom_get_extent(ctx, confirmed[k].cand_g, &x0, &y0, &x1, &y1)) {
                        ext_ok = false;
                        break;
                    }
                    cxs[k] = x0 + x1;
                    cys[k] = y0 + y1;
                }
                if (ext_ok) {
                    order_safe = true;
                    for (size_t a = 0; a < nc && order_safe; ++a) {
                        for (size_t b_idx = a + 1; b_idx < nc; ++b_idx) {
                            if (cxs[a] == cxs[b_idx] && cys[a] == cys[b_idx]) {
                                order_safe = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (order_safe) {
                void* tree = g_geos.strtree_create(ctx, 10);
                if (tree) {
                    for (auto& ch_item : confirmed) {
                        g_geos.strtree_insert(ctx, tree, ch_item.cand_g, &ch_item);
                    }
                    ConfirmedHit query_item;
                    query_item.cand_g = ego_g;
                    const auto* win = static_cast<const ConfirmedHit*>(
                        g_geos.strtree_nearest_generic(
                            ctx, tree, &query_item, ego_g, strtree_confirmed_dist_cb, ctx));
                    g_geos.strtree_destroy(ctx, tree);
                    if (win != nullptr) {
                        double nd = 0.0;
                        const bool ok_nd = geos_nearest_dist_raw(ctx, ego_g, win->cand_g, nd);
                        cleanup();
                        if (!ok_nd) {
                            PyErr_SetString(PyExc_RuntimeError, "GEOS nearest_points failed");
                            out.kind = PlannerQueryRaw::kError;
                            return out;
                        }
                        out.kind = PlannerQueryRaw::kHit;
                        out.gid = win->gid;
                        out.geom_py = win->geom_py;
                        out.dist = nd;
                        return out;
                    }
                }
            }
        }
    }

    cleanup();
    out.kind = PlannerQueryRaw::kTie;
    return out;
}

// Shared C++20 square-cap + ego-box corridor query wrapper for AbstractIDMPlanner._get_leading_object.
PyObject* planner_corridor_query_nearest_geos_impl(
    const double* q_pts,
    Py_ssize_t m,
    double q_half_w,
    double ego_cx,
    double ego_cy,
    double ego_h,
    double ego_w,
    double ego_l,
    Py_ssize_t n,
    PyObject* aabbs_obj,
    PyObject* kinds_obj,
    PyObject* cx_obj,
    PyObject* cy_obj,
    PyObject* hx_obj,
    PyObject* hy_obj,
    PyObject* ux_obj,
    PyObject* uy_obj,
    PyObject* ego_token_obj,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    PyObject* geom_map_dict,
    double eps) {
    if (!ensure_geos_bridge()) {
        PyErr_SetString(PyExc_RuntimeError, "GEOS bridge unavailable");
        return nullptr;
    }
    if (m <= 0 || n <= 0) {
        Py_RETURN_NONE;
    }

    ScopedBuffer aabbs_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf;
    if (!aabbs_buf.acquire(aabbs_obj) ||
        !kinds_buf.acquire(kinds_obj) ||
        !cx_buf.acquire(cx_obj) ||
        !cy_buf.acquire(cy_obj) ||
        !hx_buf.acquire(hx_obj) ||
        !hy_buf.acquire(hy_obj) ||
        !ux_buf.acquire(ux_obj) ||
        !uy_buf.acquire(uy_obj)) {
        return nullptr;
    }

    const PlannerQueryRaw res = planner_corridor_query_raw(
        q_pts, m, q_half_w, ego_cx, ego_cy, ego_h, ego_w, ego_l, n,
        static_cast<const double*>(aabbs_buf.view.buf),
        static_cast<const uint8_t*>(kinds_buf.view.buf),
        static_cast<const double*>(cx_buf.view.buf),
        static_cast<const double*>(cy_buf.view.buf),
        static_cast<const double*>(hx_buf.view.buf),
        static_cast<const double*>(hy_buf.view.buf),
        static_cast<const double*>(ux_buf.view.buf),
        static_cast<const double*>(uy_buf.view.buf),
        ego_token_obj, ids_list, geoms_list, lazy_spec_list, geom_map_dict, eps);
    if (res.kind == PlannerQueryRaw::kError) {
        return nullptr;
    }
    if (res.kind == PlannerQueryRaw::kNone) {
        if (res.lazy_delta != 0) {
            return Py_BuildValue("(On)", Py_None, res.lazy_delta);
        }
        Py_RETURN_NONE;
    }
    if (res.kind == PlannerQueryRaw::kHit) {
        return Py_BuildValue("(OOdn)", res.gid, res.geom_py, res.dist, res.lazy_delta);
    }
    return Py_BuildValue("(On)", g_geos.str_tie_tag, res.lazy_delta);
}

// End-to-end C++20 square-cap + ego-box corridor query for AbstractIDMPlanner._get_leading_object.
PyObject* py_planner_corridor_query_nearest_geos(PyObject* /*self*/, PyObject* args) {
    PyObject* q_pts_obj = nullptr;
    double q_half_w = 0.0;
    double ego_cx = 0.0, ego_cy = 0.0, ego_h = 0.0, ego_w = 0.0, ego_l = 0.0;
    Py_ssize_t n = 0;
    PyObject* aabbs_obj = nullptr;
    PyObject* kinds_obj = nullptr;
    PyObject* cx_obj = nullptr;
    PyObject* cy_obj = nullptr;
    PyObject* hx_obj = nullptr;
    PyObject* hy_obj = nullptr;
    PyObject* ux_obj = nullptr;
    PyObject* uy_obj = nullptr;
    PyObject* ego_token_obj = nullptr;
    PyObject* ids_list = nullptr;
    PyObject* geoms_list = nullptr;
    PyObject* lazy_spec_list = nullptr;
    PyObject* geom_map_dict = nullptr;
    double eps = 0.005;

    if (!PyArg_ParseTuple(
            args, "OddddddnOOOOOOOOOOOOO|d",
            &q_pts_obj, &q_half_w,
            &ego_cx, &ego_cy, &ego_h, &ego_w, &ego_l,
            &n, &aabbs_obj, &kinds_obj,
            &cx_obj, &cy_obj, &hx_obj, &hy_obj, &ux_obj, &uy_obj,
            &ego_token_obj, &ids_list, &geoms_list, &lazy_spec_list, &geom_map_dict,
            &eps)) {
        return nullptr;
    }
    ScopedBuffer q_buf;
    if (!q_buf.acquire(q_pts_obj)) {
        return nullptr;
    }
    return planner_corridor_query_nearest_geos_impl(
        static_cast<const double*>(q_buf.view.buf), q_buf.view.shape[0], q_half_w,
        ego_cx, ego_cy, ego_h, ego_w, ego_l, n,
        aabbs_obj, kinds_obj, cx_obj, cy_obj, hx_obj, hy_obj, ux_obj, uy_obj,
        ego_token_obj, ids_list, geoms_list, lazy_spec_list, geom_map_dict, eps);
}


PyObject* py_upsert_open_loop_boxes_c(PyObject* /*self*/, PyObject* args) {
    PyObject* tracks_list = nullptr;
    PyObject* id_to_slot = nullptr;
    PyObject* ids_list = nullptr;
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
    PyObject* order_seq_obj = nullptr;
    long long next_seq = 0;
    double eps = 0.02;
    int exact_mode = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOOOOOOOLd|i",
            &tracks_list, &id_to_slot, &ids_list, &geoms_list, &lazy_spec_list,
            &polylines_list, &geom_map_dict,
            &bounds_obj, &kinds_obj, &cx_obj, &cy_obj, &hx_obj, &hy_obj,
            &ux_obj, &uy_obj, &r_box_obj, &entry_hw_obj, &order_seq_obj,
            &next_seq, &eps, &exact_mode)) {
        return nullptr;
    }
    ensure_interned_strings();
    if (!PyList_Check(tracks_list) || !PyDict_Check(id_to_slot) || !PyList_Check(ids_list) ||
        !PyList_Check(geoms_list) || !PyList_Check(lazy_spec_list) || !PyList_Check(polylines_list) ||
        !PyDict_Check(geom_map_dict)) {
        PyErr_SetString(PyExc_TypeError, "Invalid container types for upsert_open_loop_boxes_c");
        return nullptr;
    }

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf, seq_buf;
    if (!bounds_buf.acquire(bounds_obj, kWriteFlags) ||
        !kinds_buf.acquire(kinds_obj, kWriteFlags) ||
        !cx_buf.acquire(cx_obj, kWriteFlags) ||
        !cy_buf.acquire(cy_obj, kWriteFlags) ||
        !hx_buf.acquire(hx_obj, kWriteFlags) ||
        !hy_buf.acquire(hy_obj, kWriteFlags) ||
        !ux_buf.acquire(ux_obj, kWriteFlags) ||
        !uy_buf.acquire(uy_obj, kWriteFlags) ||
        !r_buf.acquire(r_box_obj, kWriteFlags) ||
        !hw_buf.acquire(entry_hw_obj, kWriteFlags) ||
        !seq_buf.acquire(order_seq_obj, kWriteFlags)) {
        return nullptr;
    }

    auto* bounds = static_cast<double*>(bounds_buf.view.buf);
    auto* kinds = static_cast<uint8_t*>(kinds_buf.view.buf);
    auto* cx = static_cast<double*>(cx_buf.view.buf);
    auto* cy = static_cast<double*>(cy_buf.view.buf);
    auto* hx = static_cast<double*>(hx_buf.view.buf);
    auto* hy = static_cast<double*>(hy_buf.view.buf);
    auto* ux = static_cast<double*>(ux_buf.view.buf);
    auto* uy = static_cast<double*>(uy_buf.view.buf);
    auto* r_box = static_cast<double*>(r_buf.view.buf);
    auto* entry_hw = static_cast<double*>(hw_buf.view.buf);
    auto* order_seq = static_cast<int64_t*>(seq_buf.view.buf);

    const Py_ssize_t n_tracks = PyList_GET_SIZE(tracks_list);
    PyObject* track_ids = PyList_New(n_tracks);
    if (!track_ids) {
        return nullptr;
    }
    Py_ssize_t lazy_delta = 0;

    for (Py_ssize_t t = 0; t < n_tracks; ++t) {
        PyObject* track = PyList_GET_ITEM(tracks_list, t);
        PyObject* meta = PyObject_GetAttr(track, g_geos.str_metadata);
        if (!meta) { Py_DECREF(track_ids); return nullptr; }
        PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
        Py_DECREF(meta);
        if (!tok) { Py_DECREF(track_ids); return nullptr; }
        Py_INCREF(tok);
        PyList_SET_ITEM(track_ids, t, tok);  // steals one ref; tok still holds one ref

        PyObject* box = PyObject_GetAttr(track, g_geos.str_box);
        if (!box) { Py_DECREF(tok); Py_DECREF(track_ids); return nullptr; }

        double x = 0.0, y = 0.0, h = 0.0, w = 0.0, l = 0.0;
        if (!read_oriented_box(box, x, y, h, w, l)) {
            Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
            return nullptr;
        }
        const bool is_finite_box =
            std::isfinite(x) && std::isfinite(y) && std::isfinite(h) && std::isfinite(w) && std::isfinite(l);
        PyObject* eager_geom = nullptr;
        if (!is_finite_box) [[unlikely]] {
            eager_geom = PyObject_GetAttrString(box, "geometry");
            if (!eager_geom) {
                Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
                return nullptr;
            }
        }

        PyObject* slot_obj = PyDict_GetItem(id_to_slot, tok);  // borrowed
        Py_ssize_t slot = 0;
        if (slot_obj == nullptr) {
            slot = PyList_GET_SIZE(ids_list);
            PyObject* new_slot = PyLong_FromSsize_t(slot);
            if (!new_slot || PyDict_SetItem(id_to_slot, tok, new_slot) != 0) {
                Py_XDECREF(eager_geom); Py_XDECREF(new_slot); Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
                return nullptr;
            }
            Py_DECREF(new_slot);
            order_seq[slot] = next_seq++;
            if (PyList_Append(ids_list, tok) != 0 ||
                PyList_Append(geoms_list, Py_None) != 0 ||
                PyList_Append(lazy_spec_list, Py_None) != 0 ||
                PyList_Append(polylines_list, Py_None) != 0) {
                Py_XDECREF(eager_geom); Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
                return nullptr;
            }
        } else {
            slot = PyLong_AsSsize_t(slot_obj);
            if (PyList_GET_ITEM(geoms_list, slot) == Py_None) {
                lazy_delta -= 1;
            }
        }

        const double hx_v = 0.5 * l;
        const double hy_v = 0.5 * w;
        const double ahx = std::fabs(hx_v);
        const double ahy = std::fabs(hy_v);
        const double ux_v = is_finite_box ? std::cos(h) : std::numeric_limits<double>::quiet_NaN();
        const double uy_v = is_finite_box ? std::sin(h) : std::numeric_limits<double>::quiet_NaN();
        double* b = bounds + 4 * slot;
        if (!is_finite_box) [[unlikely]] {
            b[0] = -std::numeric_limits<double>::infinity();
            b[1] = -std::numeric_limits<double>::infinity();
            b[2] = std::numeric_limits<double>::infinity();
            b[3] = std::numeric_limits<double>::infinity();
            kinds[slot] = 2;
        } else if (!exact_mode && std::fabs(h) > 1e6) [[unlikely]] {
            // Huge heading in bit_exact: enclose both orthogonal and h + pi/2 sheared corners.
            const double hp = h + kHalfPi;
            const double chp = std::cos(hp);
            const double shp = std::sin(hp);
            const double ex_orth = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy;
            const double ey_orth = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy;
            const double ex_shear = std::fabs(ux_v) * ahx + std::fabs(chp) * ahy;
            const double ey_shear = std::fabs(uy_v) * ahx + std::fabs(shp) * ahy;
            const double ex_s = (ex_orth > ex_shear ? ex_orth : ex_shear) + eps;
            const double ey_s = (ey_orth > ey_shear ? ey_orth : ey_shear) + eps;
            b[0] = x - ex_s;
            b[1] = y - ey_s;
            b[2] = x + ex_s;
            b[3] = y + ey_s;
            kinds[slot] = 2;
        } else {
            const double ex = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy + eps;
            const double ey = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy + eps;
            b[0] = x - ex;
            b[1] = y - ey;
            b[2] = x + ex;
            b[3] = y + ey;
            kinds[slot] = 0;
        }
        cx[slot] = x;
        cy[slot] = y;
        hx[slot] = ahx;
        hy[slot] = ahy;
        ux[slot] = ux_v;
        uy[slot] = uy_v;
        r_box[slot] = std::hypot(ahx, ahy);
        entry_hw[slot] = 0.0;
        Py_INCREF(Py_None);
        PyList_SetItem(polylines_list, slot, Py_None);

        if (eager_geom != nullptr) [[unlikely]] {
            Py_INCREF(eager_geom);
            PyList_SetItem(geoms_list, slot, eager_geom);
            Py_INCREF(Py_None);
            PyList_SetItem(lazy_spec_list, slot, Py_None);
            if (PyDict_SetItem(geom_map_dict, tok, eager_geom) != 0) {
                Py_DECREF(eager_geom); Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
                return nullptr;
            }
            Py_DECREF(eager_geom);
            Py_DECREF(box);
            Py_DECREF(tok);
            continue;
        }

        Py_INCREF(Py_None);
        PyList_SetItem(geoms_list, slot, Py_None);
        PyObject* spec = PyTuple_New(2);
        if (!spec) {
            Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
            return nullptr;
        }
        Py_INCREF(g_geos.str_box_tag);
        Py_INCREF(box);
        PyTuple_SET_ITEM(spec, 0, g_geos.str_box_tag);
        PyTuple_SET_ITEM(spec, 1, box);
        PyList_SetItem(lazy_spec_list, slot, spec);
        lazy_delta += 1;
        if (PyDict_SetItem(geom_map_dict, tok, Py_None) != 0) {
            Py_DECREF(box); Py_DECREF(tok); Py_DECREF(track_ids);
            return nullptr;
        }
        Py_DECREF(box);
        Py_DECREF(tok);
    }

    PyObject* res = Py_BuildValue("(OLn)", track_ids, next_seq, lazy_delta);
    Py_DECREF(track_ids);
    return res;
}

PyObject* py_upsert_idm_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t slot = 0;
    PyObject* gid = nullptr;
    PyObject* pts_obj = nullptr;
    double half_w = 0.0;
    PyObject* box = nullptr;
    PyObject* poly_holder = nullptr;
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
    double eps = 0.02;
    int exact_mode = 0;

    if (!PyArg_ParseTuple(
            args, "nOOdOOOOOOOOOOOOOOOOd|i",
            &slot, &gid, &pts_obj, &half_w, &box, &poly_holder,
            &geoms_list, &lazy_spec_list, &polylines_list, &geom_map_dict,
            &bounds_obj, &kinds_obj, &cx_obj, &cy_obj, &hx_obj, &hy_obj,
            &ux_obj, &uy_obj, &r_box_obj, &entry_hw_obj, &eps, &exact_mode)) {
        return nullptr;
    }
    ensure_interned_strings();

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer pts_buf, bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf;
    if (!pts_buf.acquire(pts_obj) ||
        !bounds_buf.acquire(bounds_obj, kWriteFlags) ||
        !kinds_buf.acquire(kinds_obj, kWriteFlags) ||
        !cx_buf.acquire(cx_obj, kWriteFlags) ||
        !cy_buf.acquire(cy_obj, kWriteFlags) ||
        !hx_buf.acquire(hx_obj, kWriteFlags) ||
        !hy_buf.acquire(hy_obj, kWriteFlags) ||
        !ux_buf.acquire(ux_obj, kWriteFlags) ||
        !uy_buf.acquire(uy_obj, kWriteFlags) ||
        !r_buf.acquire(r_box_obj, kWriteFlags) ||
        !hw_buf.acquire(entry_hw_obj, kWriteFlags)) {
        return nullptr;
    }

    double x = 0.0, y = 0.0, h = 0.0, w = 0.0, l = 0.0;
    if (!read_oriented_box(box, x, y, h, w, l)) {
        return nullptr;
    }

    const Py_ssize_t k = pts_buf.view.shape[0];
    double pminx = std::numeric_limits<double>::infinity();
    double pminy = std::numeric_limits<double>::infinity();
    double pmaxx = -std::numeric_limits<double>::infinity();
    double pmaxy = -std::numeric_limits<double>::infinity();
    if (k > 0) {
        const auto* pts = static_cast<const double*>(pts_buf.view.buf);
        pminx = pmaxx = pts[0];
        pminy = pmaxy = pts[1];
        for (Py_ssize_t i = 1; i < k; ++i) {
            const double px = pts[2 * i];
            const double py = pts[2 * i + 1];
            if (px < pminx) pminx = px;
            if (px > pmaxx) pmaxx = px;
            if (py < pminy) pminy = py;
            if (py > pmaxy) pmaxy = py;
        }
        pminx -= half_w;
        pminy -= half_w;
        pmaxx += half_w;
        pmaxy += half_w;
    }

    const double hx_v = 0.5 * l;
    const double hy_v = 0.5 * w;
    const double ahx = std::fabs(hx_v);
    const double ahy = std::fabs(hy_v);
    const bool is_finite_box =
        std::isfinite(h) && std::isfinite(x) && std::isfinite(y) && std::isfinite(w) && std::isfinite(l);
    if (!is_finite_box) [[unlikely]] {
        PyObject* check_geom = PyObject_GetAttrString(box, "geometry");
        if (!check_geom) {
            return nullptr;
        }
        Py_DECREF(check_geom);
    }
    const double ux_v = is_finite_box ? std::cos(h) : std::numeric_limits<double>::quiet_NaN();
    const double uy_v = is_finite_box ? std::sin(h) : std::numeric_limits<double>::quiet_NaN();
    double* b = static_cast<double*>(bounds_buf.view.buf) + 4 * slot;
    uint8_t slot_kind = 1;
    if (!is_finite_box) [[unlikely]] {
        b[0] = -std::numeric_limits<double>::infinity();
        b[1] = -std::numeric_limits<double>::infinity();
        b[2] = std::numeric_limits<double>::infinity();
        b[3] = std::numeric_limits<double>::infinity();
        slot_kind = 2;
    } else {
        double ex = 0.0, ey = 0.0;
        if (!exact_mode && std::fabs(h) > 1e6) [[unlikely]] {
            const double hp = h + kHalfPi;
            const double chp = std::cos(hp);
            const double shp = std::sin(hp);
            const double ex_orth = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy;
            const double ey_orth = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy;
            const double ex_shear = std::fabs(ux_v) * ahx + std::fabs(chp) * ahy;
            const double ey_shear = std::fabs(uy_v) * ahx + std::fabs(shp) * ahy;
            ex = ex_orth > ex_shear ? ex_orth : ex_shear;
            ey = ey_orth > ey_shear ? ey_orth : ey_shear;
            slot_kind = 2;
        } else {
            ex = std::fabs(ux_v) * ahx + std::fabs(uy_v) * ahy;
            ey = std::fabs(uy_v) * ahx + std::fabs(ux_v) * ahy;
        }
        const double b_minx = x - ex;
        const double b_miny = y - ey;
        const double b_maxx = x + ex;
        const double b_maxy = y + ey;
        b[0] = (pminx < b_minx ? pminx : b_minx) - eps;
        b[1] = (pminy < b_miny ? pminy : b_miny) - eps;
        b[2] = (pmaxx > b_maxx ? pmaxx : b_maxx) + eps;
        b[3] = (pmaxy > b_maxy ? pmaxy : b_maxy) + eps;
    }

    static_cast<uint8_t*>(kinds_buf.view.buf)[slot] = slot_kind;
    static_cast<double*>(cx_buf.view.buf)[slot] = x;
    static_cast<double*>(cy_buf.view.buf)[slot] = y;
    static_cast<double*>(hx_buf.view.buf)[slot] = ahx;
    static_cast<double*>(hy_buf.view.buf)[slot] = ahy;
    static_cast<double*>(ux_buf.view.buf)[slot] = ux_v;
    static_cast<double*>(uy_buf.view.buf)[slot] = uy_v;
    static_cast<double*>(r_buf.view.buf)[slot] = std::hypot(ahx, ahy);
    static_cast<double*>(hw_buf.view.buf)[slot] = half_w;

    Py_INCREF(pts_obj);
    PyList_SetItem(polylines_list, slot, pts_obj);

    PyObject* spec = PyTuple_New(5);
    PyObject* hw_py = PyFloat_FromDouble(half_w);
    if (!spec || !hw_py) {
        Py_XDECREF(spec);
        Py_XDECREF(hw_py);
        return nullptr;
    }
    Py_INCREF(g_geos.str_idm_tag);
    Py_INCREF(pts_obj);
    Py_INCREF(box);
    Py_INCREF(poly_holder);
    PyTuple_SET_ITEM(spec, 0, g_geos.str_idm_tag);
    PyTuple_SET_ITEM(spec, 1, pts_obj);
    PyTuple_SET_ITEM(spec, 2, hw_py);
    PyTuple_SET_ITEM(spec, 3, box);
    PyTuple_SET_ITEM(spec, 4, poly_holder);
    PyList_SetItem(lazy_spec_list, slot, spec);

    Py_ssize_t lazy_delta = 0;
    PyObject* cached_poly = PyList_GET_ITEM(poly_holder, 0);
    if (cached_poly != Py_None) {
        Py_INCREF(cached_poly);
        PyList_SetItem(geoms_list, slot, cached_poly);
        if (PyDict_SetItem(geom_map_dict, gid, cached_poly) != 0) {
            return nullptr;
        }
    } else {
        Py_INCREF(Py_None);
        PyList_SetItem(geoms_list, slot, Py_None);
        lazy_delta = 1;
        if (PyDict_SetItem(geom_map_dict, gid, Py_None) != 0) {
            return nullptr;
        }
    }
    return PyLong_FromSsize_t(lazy_delta);
}


// Zero-alloc path-slicing IDM agent corridor query using packed 14-tuple state from FastOccupancyIndex.
// state = (bounds, kinds, cx, cy, hx, hy, ux, uy, polylines, entry_hw, ids, geoms, lazy_spec, geom_map)
PyObject* py_corridor_query_nearest_path_geos(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double progress = 0.0;
    double q_half_w = 0.0;
    Py_ssize_t n = 0;
    Py_ssize_t self_idx = -1;
    double eps = 0.005;
    PyObject* agent_token_obj = nullptr;
    PyObject* state_tuple = nullptr;

    if (!PyArg_ParseTuple(
            args, "OOddnndOO",
            &prog_obj, &xy_obj, &progress, &q_half_w, &n, &self_idx, &eps, &agent_token_obj, &state_tuple)) {
        return nullptr;
    }
    if (!PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14) {
        PyErr_SetString(PyExc_TypeError, "state_tuple must be a 14-tuple");
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    const Py_ssize_t pn = prog_buf.view.shape[0];
    if (pn < 2 || n <= 0) {
        Py_RETURN_NONE;
    }
    thread_local std::vector<double> tl_q_pts;
    Py_ssize_t m = 0;
    const double* q_pts = slice_path_up_to_tl(
        static_cast<const double*>(prog_buf.view.buf),
        static_cast<const double*>(xy_buf.view.buf),
        pn, progress, tl_q_pts, m);
    return corridor_query_nearest_geos_impl(
        q_pts, m, q_half_w, n,
        PyTuple_GET_ITEM(state_tuple, 0),
        PyTuple_GET_ITEM(state_tuple, 1),
        PyTuple_GET_ITEM(state_tuple, 2),
        PyTuple_GET_ITEM(state_tuple, 3),
        PyTuple_GET_ITEM(state_tuple, 4),
        PyTuple_GET_ITEM(state_tuple, 5),
        PyTuple_GET_ITEM(state_tuple, 6),
        PyTuple_GET_ITEM(state_tuple, 7),
        PyTuple_GET_ITEM(state_tuple, 8),
        PyTuple_GET_ITEM(state_tuple, 9),
        self_idx, eps, agent_token_obj,
        PyTuple_GET_ITEM(state_tuple, 10),
        PyTuple_GET_ITEM(state_tuple, 11),
        PyTuple_GET_ITEM(state_tuple, 12),
        PyTuple_GET_ITEM(state_tuple, 13));
}

// Zero-alloc path-slicing IDMPlanner corridor query using packed 14-tuple state from FastOccupancyIndex.
PyObject* py_planner_corridor_query_nearest_path_geos(PyObject* /*self*/, PyObject* args) {
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    double start_p = 0.0, end_p = 0.0, q_half_w = 0.0;
    double ego_cx = 0.0, ego_cy = 0.0, ego_h = 0.0, ego_w = 0.0, ego_l = 0.0;
    Py_ssize_t n = 0;
    PyObject* ego_token_obj = nullptr;
    PyObject* state_tuple = nullptr;
    double eps = 0.005;

    if (!PyArg_ParseTuple(
            args, "OOddddddddnOO|d",
            &prog_obj, &xy_obj, &start_p, &end_p, &q_half_w,
            &ego_cx, &ego_cy, &ego_h, &ego_w, &ego_l,
            &n, &ego_token_obj, &state_tuple, &eps)) {
        return nullptr;
    }
    if (!PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14) {
        PyErr_SetString(PyExc_TypeError, "state_tuple must be a 14-tuple");
        return nullptr;
    }
    ScopedBuffer prog_buf, xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj)) {
        return nullptr;
    }
    const Py_ssize_t pn = prog_buf.view.shape[0];
    if (pn < 2 || n <= 0) {
        Py_RETURN_NONE;
    }
    thread_local std::vector<double> tl_q_pts;
    Py_ssize_t m = 0;
    const double* q_pts = slice_path_range_tl(
        static_cast<const double*>(prog_buf.view.buf),
        static_cast<const double*>(xy_buf.view.buf),
        pn, start_p, end_p, tl_q_pts, m);
    return planner_corridor_query_nearest_geos_impl(
        q_pts, m, q_half_w,
        ego_cx, ego_cy, ego_h, ego_w, ego_l, n,
        PyTuple_GET_ITEM(state_tuple, 0),
        PyTuple_GET_ITEM(state_tuple, 1),
        PyTuple_GET_ITEM(state_tuple, 2),
        PyTuple_GET_ITEM(state_tuple, 3),
        PyTuple_GET_ITEM(state_tuple, 4),
        PyTuple_GET_ITEM(state_tuple, 5),
        PyTuple_GET_ITEM(state_tuple, 6),
        PyTuple_GET_ITEM(state_tuple, 7),
        ego_token_obj,
        PyTuple_GET_ITEM(state_tuple, 10),
        PyTuple_GET_ITEM(state_tuple, 11),
        PyTuple_GET_ITEM(state_tuple, 12),
        PyTuple_GET_ITEM(state_tuple, 13),
        eps);
}

// Batch swap-remove on STRTreeOccupancyMap._geom_map + FastOccupancyIndex slot tables.
// Returns (removed_count, lazy_delta).
PyObject* py_remove_batch_c(PyObject* /*self*/, PyObject* args) {
    PyObject* geom_ids_obj = nullptr;
    PyObject* geom_map_dict = nullptr;
    PyObject* id_to_slot = nullptr;
    PyObject* ids_list = nullptr;
    PyObject* geoms_list = nullptr;
    PyObject* lazy_spec_list = nullptr;
    PyObject* polylines_list = nullptr;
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
    PyObject* order_seq_obj = nullptr;
    PyObject* exact_cache_cap = nullptr;

    if (!PyArg_ParseTuple(
            args, "OOOOOOOOOOOOOOOOOO|O",
            &geom_ids_obj, &geom_map_dict, &id_to_slot,
            &ids_list, &geoms_list, &lazy_spec_list, &polylines_list,
            &bounds_obj, &kinds_obj, &cx_obj, &cy_obj, &hx_obj, &hy_obj,
            &ux_obj, &uy_obj, &r_box_obj, &entry_hw_obj, &order_seq_obj, &exact_cache_cap)) {
        return nullptr;
    }
    if (!PyDict_Check(geom_map_dict) || !PyDict_Check(id_to_slot) ||
        !PyList_Check(ids_list) || !PyList_Check(geoms_list) ||
        !PyList_Check(lazy_spec_list) || !PyList_Check(polylines_list)) {
        PyErr_SetString(PyExc_TypeError, "Invalid container types for remove_batch_c");
        return nullptr;
    }

    PyObject* fast_ids = PySequence_Fast(geom_ids_obj, "geometry_ids must be a sequence");
    if (!fast_ids) {
        return nullptr;
    }
    const Py_ssize_t n_rm = PySequence_Fast_GET_SIZE(fast_ids);
    if (n_rm == 0) {
        Py_DECREF(fast_ids);
        return Py_BuildValue("(nn)", static_cast<Py_ssize_t>(0), static_cast<Py_ssize_t>(0));
    }

    constexpr int kWriteFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer bounds_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, r_buf, hw_buf, seq_buf;
    if (!bounds_buf.acquire(bounds_obj, kWriteFlags) ||
        !kinds_buf.acquire(kinds_obj, kWriteFlags) ||
        !cx_buf.acquire(cx_obj, kWriteFlags) ||
        !cy_buf.acquire(cy_obj, kWriteFlags) ||
        !hx_buf.acquire(hx_obj, kWriteFlags) ||
        !hy_buf.acquire(hy_obj, kWriteFlags) ||
        !ux_buf.acquire(ux_obj, kWriteFlags) ||
        !uy_buf.acquire(uy_obj, kWriteFlags) ||
        !r_buf.acquire(r_box_obj, kWriteFlags) ||
        !hw_buf.acquire(entry_hw_obj, kWriteFlags) ||
        !seq_buf.acquire(order_seq_obj, kWriteFlags)) {
        Py_DECREF(fast_ids);
        return nullptr;
    }

    auto* bounds = static_cast<double*>(bounds_buf.view.buf);
    auto* kinds = static_cast<uint8_t*>(kinds_buf.view.buf);
    auto* cx = static_cast<double*>(cx_buf.view.buf);
    auto* cy = static_cast<double*>(cy_buf.view.buf);
    auto* hx = static_cast<double*>(hx_buf.view.buf);
    auto* hy = static_cast<double*>(hy_buf.view.buf);
    auto* ux = static_cast<double*>(ux_buf.view.buf);
    auto* uy = static_cast<double*>(uy_buf.view.buf);
    auto* r_box = static_cast<double*>(r_buf.view.buf);
    auto* entry_hw = static_cast<double*>(hw_buf.view.buf);
    auto* order_seq = static_cast<int64_t*>(seq_buf.view.buf);

    PyObject** rm_items = PySequence_Fast_ITEMS(fast_ids);
    Py_ssize_t removed = 0;
    Py_ssize_t lazy_delta = 0;

    for (Py_ssize_t r = 0; r < n_rm; ++r) {
        PyObject* gid = rm_items[r];
        const int has = PyDict_Contains(geom_map_dict, gid);
        if (has < 0) {
            Py_DECREF(fast_ids);
            return nullptr;
        }
        if (has == 0) {
            Py_DECREF(fast_ids);
            PyErr_SetString(PyExc_AssertionError, "Geometry does not exist in occupancy map");
            return nullptr;
        }
        if (PyDict_DelItem(geom_map_dict, gid) != 0) {
            Py_DECREF(fast_ids);
            return nullptr;
        }
        PyObject* slot_obj = PyDict_GetItem(id_to_slot, gid);  // borrowed
        if (slot_obj == nullptr) {
            continue;
        }
        const Py_ssize_t slot = PyLong_AsSsize_t(slot_obj);
        if (PyDict_DelItem(id_to_slot, gid) != 0) {
            Py_DECREF(fast_ids);
            return nullptr;
        }
        removed += 1;
        if (PyList_GET_ITEM(geoms_list, slot) == Py_None) {
            lazy_delta -= 1;
        }
        const Py_ssize_t last = PyList_GET_SIZE(ids_list) - 1;
        if (slot != last) {
            PyObject* last_id = PyList_GET_ITEM(ids_list, last);
            PyObject* last_geom = PyList_GET_ITEM(geoms_list, last);
            PyObject* last_spec = PyList_GET_ITEM(lazy_spec_list, last);
            PyObject* last_poly = PyList_GET_ITEM(polylines_list, last);
            Py_INCREF(last_id);
            Py_INCREF(last_geom);
            Py_INCREF(last_spec);
            Py_INCREF(last_poly);
            PyList_SetItem(ids_list, slot, last_id);
            PyList_SetItem(geoms_list, slot, last_geom);
            PyList_SetItem(lazy_spec_list, slot, last_spec);
            PyList_SetItem(polylines_list, slot, last_poly);

            std::memcpy(bounds + 4 * slot, bounds + 4 * last, 4 * sizeof(double));
            kinds[slot] = kinds[last];
            cx[slot] = cx[last];
            cy[slot] = cy[last];
            hx[slot] = hx[last];
            hy[slot] = hy[last];
            ux[slot] = ux[last];
            uy[slot] = uy[last];
            r_box[slot] = r_box[last];
            entry_hw[slot] = entry_hw[last];
            order_seq[slot] = order_seq[last];

            PyObject* new_slot_py = PyLong_FromSsize_t(slot);
            if (!new_slot_py || PyDict_SetItem(id_to_slot, last_id, new_slot_py) != 0) {
                Py_XDECREF(new_slot_py);
                Py_DECREF(fast_ids);
                return nullptr;
            }
            Py_DECREF(new_slot_py);
        }
        if (exact_cache_cap != nullptr && exact_cache_cap != Py_None) {
            exact_corridor_cache_swap_pop(exact_cache_cap, slot, last);
        }
        if (PyList_SetSlice(ids_list, last, last + 1, nullptr) != 0 ||
            PyList_SetSlice(geoms_list, last, last + 1, nullptr) != 0 ||
            PyList_SetSlice(lazy_spec_list, last, last + 1, nullptr) != 0 ||
            PyList_SetSlice(polylines_list, last, last + 1, nullptr) != 0) {
            Py_DECREF(fast_ids);
            return nullptr;
        }
    }
    Py_DECREF(fast_ids);
    return Py_BuildValue("(nn)", removed, lazy_delta);
}


}  // namespace nuplan_fast
