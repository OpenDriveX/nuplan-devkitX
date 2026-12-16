// C++20 batched IDM agent propagation and fused IDMPlanner rollouts (algo_exact & math_exact).
#include "exact_corridor_internal.hpp"
#include "exact_ode.hpp"

namespace nuplan_fast {

PyObject* py_idm_planner_rollout_exact_c(PyObject* /*self*/, PyObject* args) {
    Py_ssize_t n_samples = 0;
    double sample_dt = 0.0;
    long long t0_us = 0;
    double ego_p = 0.0, ego_v = 0.0;
    double ego_cx = 0.0, ego_cy = 0.0, ego_h = 0.0;
    double ego_w = 0.0, ego_l = 0.0, ego_r = 0.0;
    double tv = 0.0, mg = 0.0, ht = 0.0, amax = 0.0, dmax = 0.0, horizon = 0.0;
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    PyObject* hu_obj = nullptr;
    double path_lo = 0.0, path_hi = 0.0;
    Py_ssize_t occ_n = 0;
    PyObject* occ_state = nullptr;
    PyObject* red_token_obj = nullptr;
    PyObject* unique_obs_dict = nullptr;
    PyObject* agent_cls = nullptr;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* hdgs_obj = nullptr;
    PyObject* ctrs_obj = nullptr;
    PyObject* pre_segs_cap = nullptr;
    PyObject* ego_token_obj = nullptr;
    PyObject* exact_cache_cap = nullptr;

    if (!PyArg_ParseTuple(
            args, "ndLddddddddddddddOOOddnOOOOOOOO|OOO",
            &n_samples, &sample_dt, &t0_us,
            &ego_p, &ego_v, &ego_cx, &ego_cy, &ego_h, &ego_w, &ego_l, &ego_r,
            &tv, &mg, &ht, &amax, &dmax, &horizon,
            &prog_obj, &xy_obj, &hu_obj, &path_lo, &path_hi,
            &occ_n, &occ_state, &red_token_obj, &unique_obs_dict, &agent_cls,
            &times_obj, &linear_obj, &hdgs_obj, &ctrs_obj,
            &pre_segs_cap, &ego_token_obj, &exact_cache_cap)) {
        return nullptr;
    }

    ensure_interned_strings();
    ScopedBuffer prog_buf, xy_buf, hu_buf, t_buf, l_buf, h_buf, c_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !hu_buf.acquire(hu_obj) ||
        !t_buf.acquire(times_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !l_buf.acquire(linear_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !h_buf.acquire(hdgs_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) ||
        !c_buf.acquire(ctrs_obj, PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        return nullptr;
    }

    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const auto* hu = static_cast<const double*>(hu_buf.view.buf);
    const Py_ssize_t pn = prog_buf.view.shape[0];

    ScopedBuffer aabbs_buf, kinds_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, ehw_buf;
    const double* aabbs = nullptr;
    const uint8_t* kinds = nullptr;
    const double* cx_arr = nullptr;
    const double* cy_arr = nullptr;
    const double* hx_arr = nullptr;
    const double* hy_arr = nullptr;
    const double* ux_arr = nullptr;
    const double* uy_arr = nullptr;
    const double* ehw_arr = nullptr;
    PyObject* polylines_list = nullptr;
    PyObject* ids_list = nullptr;
    PyObject* geoms_list = nullptr;

    if (occ_n > 0) {
        if (!PyTuple_Check(occ_state) || PyTuple_GET_SIZE(occ_state) != 14) {
            PyErr_SetString(PyExc_TypeError, "occ_state must be a 14-tuple");
            return nullptr;
        }
        if (!aabbs_buf.acquire(PyTuple_GET_ITEM(occ_state, 0)) ||
            !kinds_buf.acquire(PyTuple_GET_ITEM(occ_state, 1)) ||
            !cx_buf.acquire(PyTuple_GET_ITEM(occ_state, 2)) ||
            !cy_buf.acquire(PyTuple_GET_ITEM(occ_state, 3)) ||
            !hx_buf.acquire(PyTuple_GET_ITEM(occ_state, 4)) ||
            !hy_buf.acquire(PyTuple_GET_ITEM(occ_state, 5)) ||
            !ux_buf.acquire(PyTuple_GET_ITEM(occ_state, 6)) ||
            !uy_buf.acquire(PyTuple_GET_ITEM(occ_state, 7)) ||
            !ehw_buf.acquire(PyTuple_GET_ITEM(occ_state, 9))) {
            return nullptr;
        }
        aabbs = static_cast<const double*>(aabbs_buf.view.buf);
        kinds = static_cast<const uint8_t*>(kinds_buf.view.buf);
        cx_arr = static_cast<const double*>(cx_buf.view.buf);
        cy_arr = static_cast<const double*>(cy_buf.view.buf);
        hx_arr = static_cast<const double*>(hx_buf.view.buf);
        hy_arr = static_cast<const double*>(hy_buf.view.buf);
        ux_arr = static_cast<const double*>(ux_buf.view.buf);
        uy_arr = static_cast<const double*>(uy_buf.view.buf);
        polylines_list = PyTuple_GET_ITEM(occ_state, 8);
        ehw_arr = static_cast<const double*>(ehw_buf.view.buf);
        ids_list = PyTuple_GET_ITEM(occ_state, 10);
        geoms_list = PyTuple_GET_ITEM(occ_state, 11);
    }

    auto* times_us = static_cast<int64_t*>(t_buf.view.buf);
    auto* lin = static_cast<double*>(l_buf.view.buf);
    auto* hdgs = static_cast<double*>(h_buf.view.buf);
    auto* ctrs = static_cast<double*>(c_buf.view.buf);

    const Py_ssize_t n_tot = n_samples + 1;
    PyObject* times_list = PyList_New(n_tot);
    if (!times_list) return nullptr;

    // Row 0 = current ego state (filled by Python caller; we just fill times_us[0] & times_list[0])
    times_us[0] = static_cast<int64_t>(t0_us);
    PyObject* t0_int = PyLong_FromLongLong(t0_us);
    if (!t0_int) {
        Py_DECREF(times_list);
        return nullptr;
    }
    PyList_SET_ITEM(times_list, 0, t0_int);

    const double q_hw = 0.5 * ego_w;
    const double ego_hl = 0.5 * ego_l;
    const double abs_tv_h = std::fabs(tv) * horizon;

    double cur_p = ego_p;
    double cur_v = ego_v;
    double cur_cx = ego_cx;
    double cur_cy = ego_cy;
    double cur_h = ego_h;
    int64_t cur_t_us = static_cast<int64_t>(t0_us);
    bool needs_unwrap = false;
    double prev_h = hdgs[0];

    thread_local PrecomputedPathSegments tl_pre_segs;
    const PrecomputedPathSegments* active_pre = nullptr;
    thread_local std::vector<std::pair<Py_ssize_t, ExactGeomSet>> cached_geoms;
    thread_local std::vector<std::pair<Py_ssize_t, ExactCorridor>> cached_corrs;
    cached_geoms.clear();
    cached_corrs.clear();
    if (occ_n > 0) {
        if (pre_segs_cap != nullptr && pre_segs_cap != Py_None &&
            PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
            const auto* cap_ptr = static_cast<const PrecomputedPathSegments*>(
                PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
            if (cap_ptr && cap_ptr->win_lo == 0 && cap_ptr->win_hi == pn - 1 && cap_ptr->hw == q_hw) {
                active_pre = cap_ptr;
            }
        }
        if (active_pre == nullptr) {
            const double max_speed_ub = std::max(std::fabs(ego_v), std::fabs(tv)) + std::fabs(amax) * (static_cast<double>(n_samples) * sample_dt);
            const double p_min_est = std::max(path_lo, ego_p - 1.0);
            const double p_max_est = std::min(path_hi, ego_p + static_cast<double>(n_samples) * sample_dt * max_speed_ub + abs_tv_h + 2.0);
            tl_pre_segs.build_window(prog, xy, pn, p_min_est, p_max_est, q_hw);
            active_pre = &tl_pre_segs;
        }
        ExactCorridorCache* corr_cache = nullptr;
        if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
            PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
            corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
        }
        PyObject* lazy_spec_list = PyTuple_GET_ITEM(occ_state, 12);
        const bool check_ego =
            (ego_token_obj != nullptr && ego_token_obj != Py_None && PyUnicode_Check(ego_token_obj));
        // Pre-extract any kind==1 corridors and kind==2 polygons ONCE for all rollout steps!
        for (Py_ssize_t i = 0; i < occ_n; ++i) {
            if (check_ego) {
                PyObject* gid = PyList_GET_ITEM(ids_list, i);
                if (gid == ego_token_obj || (PyUnicode_Check(gid) && PyUnicode_Compare(gid, ego_token_obj) == 0)) {
                    continue;
                }
            }
            if (kinds[i] == 1) {
                ExactCorridor corr;
                const ExactCorridor* resolved = resolve_slot_corridor(
                    i, aabbs, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                    polylines_list, corr_cache, corr, lazy_spec_list);
                if (resolved != nullptr) {
                    cached_corrs.emplace_back(i, resolved == &corr ? std::move(corr) : *resolved);
                }
            } else if (kinds[i] != 0) {
                ExactGeomSet gs;
                if (extract_slot_geom_exact(i, geoms_list, lazy_spec_list, gs)) {
                    cached_geoms.emplace_back(i, std::move(gs));
                }
            }
        }
    }

    for (Py_ssize_t step = 0; step < n_samples; ++step) {
        double lead_dist = path_hi - cur_p;
        double lead_vel = 0.0;
        double lead_lr = ego_hl;

        if (occ_n > 0) {
            const double sp = std::max(path_lo, std::min(path_hi, cur_p));
            const double ep = std::max(path_lo, std::min(path_hi, cur_p + abs_tv_h));
            CorridorSliceView q_view;
            if (!q_view.build_from_precomputed(*active_pre, prog, xy, pn, sp, ep, q_hw)) {
                tl_pre_segs.build_window(prog, xy, pn, path_lo, path_hi, q_hw);
                active_pre = &tl_pre_segs;
                q_view.build_from_precomputed(*active_pre, prog, xy, pn, sp, ep, q_hw);
            }
            const OBB2D cur_ego_obb = make_obb(cur_cx, cur_cy, ego_hl, q_hw, std::cos(cur_h), std::sin(cur_h));
            const ExactPlannerHit hit = planner_corridor_query_slice_view(
                q_view, cur_ego_obb, occ_n,
                aabbs, kinds, cx_arr, cy_arr, hx_arr, hy_arr, ux_arr, uy_arr,
                ids_list, cached_geoms, cached_corrs, ego_token_obj);
            if (hit.hit) {
                lead_dist = hit.dist;
                lead_lr = 0.0;
                const int is_red = PySequence_Contains(hit.best_gid, red_token_obj);
                if (is_red < 0) {
                    Py_DECREF(times_list);
                    return nullptr;
                }
                if (is_red == 0) {
                    PyObject* obs_obj = PyDict_GetItem(unique_obs_dict, hit.best_gid);
                    if (obs_obj && PyObject_IsInstance(obs_obj, agent_cls) == 1) {
                        PyObject* vel_obj = PyObject_GetAttr(obs_obj, g_geos.str_velocity);
                        PyObject* box_obj = PyObject_GetAttr(obs_obj, g_geos.str_box);
                        if (!vel_obj || !box_obj) {
                            Py_XDECREF(vel_obj);
                            Py_XDECREF(box_obj);
                            Py_DECREF(times_list);
                            return nullptr;
                        }
                        PyObject* ovx = PyObject_GetAttr(vel_obj, g_geos.str_ux);
                        PyObject* ovy = PyObject_GetAttr(vel_obj, g_geos.str_uy);
                        PyObject* oc = PyObject_GetAttr(box_obj, g_geos.str_center);
                        Py_DECREF(vel_obj);
                        Py_DECREF(box_obj);
                        if (!ovx || !ovy || !oc) {
                            Py_XDECREF(ovx); Py_XDECREF(ovy); Py_XDECREF(oc);
                            Py_DECREF(times_list);
                            return nullptr;
                        }
                        PyObject* oh = PyObject_GetAttr(oc, g_geos.str_heading);
                        Py_DECREF(oc);
                        if (!oh) {
                            Py_DECREF(ovx); Py_DECREF(ovy);
                            Py_DECREF(times_list);
                            return nullptr;
                        }
                        const double avx = PyFloat_AsDouble(ovx);
                        const double avy = PyFloat_AsDouble(ovy);
                        const double ah = PyFloat_AsDouble(oh);
                        Py_DECREF(ovx); Py_DECREF(ovy); Py_DECREF(oh);
                        const double lspd = std::hypot(avx, avy);
                        const double rel_h = angle_diff_exact(ah, cur_h);
                        lead_vel = lspd * std::cos(rel_h);
                    }
                }
            }
        }

        // Exact piecewise-smooth IDM ODE step matching rounded microsecond waypoint spacing
        const int64_t next_t_us =
            static_cast<int64_t>(t0_us) + static_cast<int64_t>(std::llrint(static_cast<double>(step + 1) * sample_dt * 1e6));
        const double step_dt = static_cast<double>(next_t_us - cur_t_us) * 1e-6;
        double dp = 0.0, nv = 0.0;
        idm_solve_exact_raw(0.0, cur_v, lead_dist, lead_vel, lead_lr, tv, mg, ht, amax, dmax, step_dt, dp, nv);
        cur_p += dp;
        cur_v = nv;
        cur_t_us = next_t_us;

        const double bp = std::max(path_lo, std::min(path_hi, cur_p));
        exact_interp_pose(prog, xy, hu, pn, bp, cur_cx, cur_cy, cur_h);

        const Py_ssize_t idx = step + 1;
        times_us[idx] = cur_t_us;
        PyObject* t_int = PyLong_FromLongLong(cur_t_us);
        if (!t_int) {
            Py_DECREF(times_list);
            return nullptr;
        }
        PyList_SET_ITEM(times_list, idx, t_int);

        const double ch = std::cos(cur_h);
        const double sh = std::sin(cur_h);
        const double ra_x = cur_cx - ego_r * ch;
        const double ra_y = cur_cy - ego_r * sh;
        double* row = lin + idx * 8;
        row[0] = static_cast<double>(cur_t_us);
        row[1] = ra_x;
        row[2] = ra_y;
        row[3] = cur_v;
        row[4] = 0.0;
        row[5] = 0.0;
        row[6] = 0.0;
        row[7] = 0.0;
        hdgs[idx] = cur_h;
        if (std::fabs(cur_h - prev_h) > kPi) {
            needs_unwrap = true;
        }
        prev_h = cur_h;
        ctrs[2 * idx] = cur_cx;
        ctrs[2 * idx + 1] = cur_cy;
    }

    PyObject* res = Py_BuildValue("(OO)", times_list, needs_unwrap ? Py_True : Py_False);
    Py_DECREF(times_list);
    return res;
}

namespace {

struct IdmFastDescrs {
    bool ready{false};
    PyObject* se2_cls{nullptr};
    PyObject* vec2_cls{nullptr};
    PyObject* d_se2_x{nullptr};
    PyObject* d_se2_y{nullptr};
    PyObject* d_se2_h{nullptr};
    PyObject* d_v_x{nullptr};
    PyObject* d_v_y{nullptr};
    PyObject* d_v_a{nullptr};
    descrsetfunc set_se2_x{nullptr};
    descrsetfunc set_se2_y{nullptr};
    descrsetfunc set_se2_h{nullptr};
    descrsetfunc set_v_x{nullptr};
    descrsetfunc set_v_y{nullptr};
    descrsetfunc set_v_a{nullptr};
    PyObject* s_height{nullptr};
    PyObject* s_array{nullptr};
    PyObject* s_init_ts{nullptr};
    PyObject* s_preds{nullptr};
    PyObject* s_past_traj{nullptr};
    PyObject* s_inst_tok{nullptr};
    PyObject* s_tot{nullptr};
    PyObject* s_ang_vel{nullptr};
    PyObject* s_ego_sub{nullptr};
    PyObject* s_sl_sub{nullptr};
    PyObject* s_state{nullptr};
    PyObject* s_req_upd{nullptr};
    PyObject* s_state_exact{nullptr};
    PyObject* s_fast_h{nullptr};
    PyObject* s_fast_get_h{nullptr};
    PyObject* s_vel_attr{nullptr};
    PyObject* s_prog_attr{nullptr};
    PyObject* s_fast_x{nullptr};
    PyObject* s_fast_y{nullptr};
    PyObject* s_full_ag{nullptr};
    PyObject* s_proj_key{nullptr};
    PyObject* s_policy{nullptr};
    PyObject* s_tv{nullptr};
    PyObject* s_mg{nullptr};
    PyObject* s_ht{nullptr};
    PyObject* s_amax{nullptr};
    PyObject* s_dmax{nullptr};
    PyObject* s_pstart{nullptr};
    PyObject* s_pend{nullptr};
    PyObject* s_fw{nullptr};
    PyObject* s_fl{nullptr};
    PyObject* s_fh{nullptr};
    PyObject* s_fstatic{nullptr};
    PyObject* s_x{nullptr};
    PyObject* s_y{nullptr};
};

IdmFastDescrs g_idm_descrs;

inline bool ensure_idm_descrs(PyObject* se2_cls, PyObject* vec2_cls) noexcept {
    if (g_idm_descrs.ready && g_idm_descrs.se2_cls == se2_cls && g_idm_descrs.vec2_cls == vec2_cls) [[likely]] {
        return true;
    }
    ensure_interned_strings();
    if (!g_idm_descrs.s_height) {
        g_idm_descrs.s_height = PyUnicode_InternFromString("_height");
        g_idm_descrs.s_array = PyUnicode_InternFromString("_array");
        g_idm_descrs.s_init_ts = PyUnicode_InternFromString("_initial_time_stamp");
        g_idm_descrs.s_preds = PyUnicode_InternFromString("_predictions");
        g_idm_descrs.s_past_traj = PyUnicode_InternFromString("_past_trajectory");
        g_idm_descrs.s_inst_tok = PyUnicode_InternFromString("instance_token");
        g_idm_descrs.s_tot = PyUnicode_InternFromString("_tracked_object_type");
        g_idm_descrs.s_ang_vel = PyUnicode_InternFromString("_angular_velocity");
        g_idm_descrs.s_ego_sub = PyUnicode_InternFromString("ego");
        g_idm_descrs.s_sl_sub = PyUnicode_InternFromString("stop_line");
        g_idm_descrs.s_state = PyUnicode_InternFromString("_state");
        g_idm_descrs.s_req_upd = PyUnicode_InternFromString("_requires_state_update");
        g_idm_descrs.s_state_exact = PyUnicode_InternFromString("_fast_state_exact");
        g_idm_descrs.s_fast_h = PyUnicode_InternFromString("_fast_pose_h");
        g_idm_descrs.s_fast_get_h = PyUnicode_InternFromString("_fast_get_heading");
        g_idm_descrs.s_vel_attr = PyUnicode_InternFromString("velocity");
        g_idm_descrs.s_prog_attr = PyUnicode_InternFromString("progress");
        g_idm_descrs.s_fast_x = PyUnicode_InternFromString("_fast_pose_x");
        g_idm_descrs.s_fast_y = PyUnicode_InternFromString("_fast_pose_y");
        g_idm_descrs.s_full_ag = PyUnicode_InternFromString("_full_agent_state");
        g_idm_descrs.s_proj_key = PyUnicode_InternFromString("_fast_proj_spec_key");
        g_idm_descrs.s_policy = PyUnicode_InternFromString("_policy");
        g_idm_descrs.s_tv = PyUnicode_InternFromString("_target_velocity");
        g_idm_descrs.s_mg = PyUnicode_InternFromString("_min_gap_to_lead_agent");
        g_idm_descrs.s_ht = PyUnicode_InternFromString("_headway_time");
        g_idm_descrs.s_amax = PyUnicode_InternFromString("_accel_max");
        g_idm_descrs.s_dmax = PyUnicode_InternFromString("_decel_max");
        g_idm_descrs.s_pstart = PyUnicode_InternFromString("_fast_path_start");
        g_idm_descrs.s_pend = PyUnicode_InternFromString("_fast_path_end");
        g_idm_descrs.s_fw = PyUnicode_InternFromString("_fast_width");
        g_idm_descrs.s_fl = PyUnicode_InternFromString("_fast_length");
        g_idm_descrs.s_fh = PyUnicode_InternFromString("_fast_height");
        g_idm_descrs.s_fstatic = PyUnicode_InternFromString("_fast_static_tuple");
        g_idm_descrs.s_x = PyUnicode_InternFromString("x");
        g_idm_descrs.s_y = PyUnicode_InternFromString("y");
    }
    Py_XDECREF(g_idm_descrs.d_se2_x);
    Py_XDECREF(g_idm_descrs.d_se2_y);
    Py_XDECREF(g_idm_descrs.d_se2_h);
    Py_XDECREF(g_idm_descrs.d_v_x);
    Py_XDECREF(g_idm_descrs.d_v_y);
    Py_XDECREF(g_idm_descrs.d_v_a);
    g_idm_descrs.d_se2_x = PyObject_GetAttr(se2_cls, g_idm_descrs.s_x);
    g_idm_descrs.d_se2_y = PyObject_GetAttr(se2_cls, g_idm_descrs.s_y);
    g_idm_descrs.d_se2_h = PyObject_GetAttr(se2_cls, g_geos.str_heading);
    g_idm_descrs.d_v_x = PyObject_GetAttr(vec2_cls, g_geos.str_ux);
    g_idm_descrs.d_v_y = PyObject_GetAttr(vec2_cls, g_geos.str_uy);
    g_idm_descrs.d_v_a = PyObject_GetAttr(vec2_cls, g_idm_descrs.s_array);
    if (!g_idm_descrs.d_se2_x || !g_idm_descrs.d_se2_y || !g_idm_descrs.d_se2_h ||
        !g_idm_descrs.d_v_x || !g_idm_descrs.d_v_y || !g_idm_descrs.d_v_a) {
        g_idm_descrs.ready = false;
        return false;
    }
    g_idm_descrs.set_se2_x = Py_TYPE(g_idm_descrs.d_se2_x)->tp_descr_set;
    g_idm_descrs.set_se2_y = Py_TYPE(g_idm_descrs.d_se2_y)->tp_descr_set;
    g_idm_descrs.set_se2_h = Py_TYPE(g_idm_descrs.d_se2_h)->tp_descr_set;
    g_idm_descrs.set_v_x = Py_TYPE(g_idm_descrs.d_v_x)->tp_descr_set;
    g_idm_descrs.set_v_y = Py_TYPE(g_idm_descrs.d_v_y)->tp_descr_set;
    g_idm_descrs.set_v_a = Py_TYPE(g_idm_descrs.d_v_a)->tp_descr_set;
    g_idm_descrs.se2_cls = se2_cls;
    g_idm_descrs.vec2_cls = vec2_cls;
    g_idm_descrs.ready = true;
    return true;
}

}  // namespace

// Compute exact continuous-time minimal TTC for one frame across a list of TrackedObjects directly in C++!
// Arguments:

// Exact upstream discrete forward-Euler IDM policy step (used in algo_exact mode).
static inline void idm_solve_euler_raw(
    double v0,
    double lead_dist,
    double lead_vel,
    double lead_lr,
    double tv,
    double mg,
    double ht,
    double amax,
    double dmax,
    double dt,
    double& out_dp,
    double& out_v) noexcept {
    const double s_star = mg + v0 * ht + (v0 * (v0 - lead_vel)) / (2.0 * std::sqrt(amax * dmax));
    const double s_alpha = std::max(lead_dist - lead_lr, mg);
    const double r_v = v0 / tv;
    const double r_v2 = r_v * r_v;
    const double r_s = s_star / s_alpha;
    const double v_dot = amax * (1.0 - r_v2 * r_v2 - r_s * r_s);
    const double a_clamped = std::clamp(v_dot, -dmax, amax);
    out_dp = dt * v0;
    out_v = std::max(v0 + dt * a_clamped, 0.0);
}

template <bool MathExact>
static PyObject* py_idm_propagate_agents_batch_impl(PyObject* args) {
    PyObject* expected_exact = MathExact ? Py_True : Py_False;
    PyObject* batch_seq = nullptr;
    double ego_spd = 0.0, ego_ra_h = 0.0, tspan = 0.0;
    Py_ssize_t occ_n = 0;
    PyObject* agents_dict = nullptr;
    PyObject* cls_tuple = nullptr;
    PyObject* id_to_slot = nullptr;
    PyObject* state_tuple = nullptr;
    PyObject* exact_cache_cap = nullptr;

    if (!PyArg_ParseTuple(
            args, "OdddnOOOOO",
            &batch_seq, &ego_spd, &ego_ra_h, &tspan, &occ_n,
            &agents_dict, &cls_tuple, &id_to_slot, &state_tuple, &exact_cache_cap)) {
        return nullptr;
    }
    if (!PyTuple_Check(state_tuple) || PyTuple_GET_SIZE(state_tuple) != 14 ||
        !PyTuple_Check(cls_tuple) || PyTuple_GET_SIZE(cls_tuple) != 4) {
        PyErr_SetString(PyExc_TypeError, "Invalid state_tuple or cls_tuple");
        return nullptr;
    }
    ExactCorridorCache* corr_cache = nullptr;
    if (exact_cache_cap != nullptr && exact_cache_cap != Py_None &&
        PyCapsule_IsValid(exact_cache_cap, kExactCorrCacheName)) {
        corr_cache = static_cast<ExactCorridorCache*>(PyCapsule_GetPointer(exact_cache_cap, kExactCorrCacheName));
    }

    PyObject* fast_batch = PySequence_Fast(batch_seq, "batch must be a sequence");
    if (!fast_batch) return nullptr;
    const Py_ssize_t n_batch = PySequence_Fast_GET_SIZE(fast_batch);
    if (n_batch == 0) {
        Py_DECREF(fast_batch);
        return PyLong_FromSsize_t(0);
    }

    PyObject* agent_cls = PyTuple_GET_ITEM(cls_tuple, 0);
    PyObject* box_cls = PyTuple_GET_ITEM(cls_tuple, 1);
    PyObject* se2_cls = PyTuple_GET_ITEM(cls_tuple, 2);
    PyObject* vec2_cls = PyTuple_GET_ITEM(cls_tuple, 3);
    if (!ensure_idm_descrs(se2_cls, vec2_cls)) {
        Py_DECREF(fast_batch);
        return nullptr;
    }

    constexpr int kWFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer b_buf, k_buf, cx_buf, cy_buf, hx_buf, hy_buf, ux_buf, uy_buf, ehw_buf;
    if (!b_buf.acquire(PyTuple_GET_ITEM(state_tuple, 0), kWFlags) ||
        !k_buf.acquire(PyTuple_GET_ITEM(state_tuple, 1), kWFlags) ||
        !cx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 2), kWFlags) ||
        !cy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 3), kWFlags) ||
        !hx_buf.acquire(PyTuple_GET_ITEM(state_tuple, 4), kWFlags) ||
        !hy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 5), kWFlags) ||
        !ux_buf.acquire(PyTuple_GET_ITEM(state_tuple, 6), kWFlags) ||
        !uy_buf.acquire(PyTuple_GET_ITEM(state_tuple, 7), kWFlags) ||
        !ehw_buf.acquire(PyTuple_GET_ITEM(state_tuple, 9), kWFlags)) {
        Py_DECREF(fast_batch);
        return nullptr;
    }
    auto* b_arr = static_cast<double*>(b_buf.view.buf);
    auto* k_arr = static_cast<uint8_t*>(k_buf.view.buf);
    auto* cx_arr = static_cast<double*>(cx_buf.view.buf);
    auto* cy_arr = static_cast<double*>(cy_buf.view.buf);
    auto* hx_arr = static_cast<double*>(hx_buf.view.buf);
    auto* hy_arr = static_cast<double*>(hy_buf.view.buf);
    auto* ux_arr = static_cast<double*>(ux_buf.view.buf);
    auto* uy_arr = static_cast<double*>(uy_buf.view.buf);
    auto* ehw_arr = static_cast<double*>(ehw_buf.view.buf);

    PyObject* polylines_list = PyTuple_GET_ITEM(state_tuple, 8);
    PyObject* ids_list = PyTuple_GET_ITEM(state_tuple, 10);
    PyObject* geoms_list = PyTuple_GET_ITEM(state_tuple, 11);
    PyObject* lazy_spec_list = PyTuple_GET_ITEM(state_tuple, 12);
    PyObject* geom_map_dict = PyTuple_GET_ITEM(state_tuple, 13);

    auto* se2_tp = reinterpret_cast<PyTypeObject*>(se2_cls);
    auto* box_tp = reinterpret_cast<PyTypeObject*>(box_cls);
    auto* vec_tp = reinterpret_cast<PyTypeObject*>(vec2_cls);
    auto* ag_tp = reinterpret_cast<PyTypeObject*>(agent_cls);

    auto get_attr_f64 = [](PyObject* obj, PyObject* name, double& out) noexcept -> bool {
        PyObject* v = PyObject_GetAttr(obj, name);
        if (!v) return false;
        out = PyFloat_AsDouble(v);
        Py_DECREF(v);
        return !(out == -1.0 && PyErr_Occurred());
    };

    thread_local std::vector<double> tl_pts;
    Py_ssize_t total_lazy_delta = 0;
    PyObject** items = PySequence_Fast_ITEMS(fast_batch);

    for (Py_ssize_t bi = 0; bi < n_batch; ++bi) {
        PyObject* entry = items[bi];
        if (!PyTuple_Check(entry) || PyTuple_GET_SIZE(entry) != 7) {
            PyErr_SetString(PyExc_TypeError, "Each batch item must be a 7-tuple");
            Py_DECREF(fast_batch);
            return nullptr;
        }
        PyObject* token_obj = PyTuple_GET_ITEM(entry, 0);
        PyObject* agent_obj = PyTuple_GET_ITEM(entry, 1);
        PyObject* prog_obj = PyTuple_GET_ITEM(entry, 2);
        PyObject* xy_obj = PyTuple_GET_ITEM(entry, 3);
        PyObject* hu_obj = PyTuple_GET_ITEM(entry, 4);
        PyObject* pre_segs_cap = PyTuple_GET_ITEM(entry, 5);
        PyObject* lazy_tag = PyTuple_GET_ITEM(entry, 6);

        PyObject* slot_obj = PyDict_GetItem(id_to_slot, token_obj);
        if (!slot_obj) {
            PyErr_SetString(PyExc_AssertionError, "Agent's baseline does not intersect the agent itself");
            Py_DECREF(fast_batch);
            return nullptr;
        }
        const Py_ssize_t self_idx = PyLong_AsSsize_t(slot_obj);
        if (self_idx < 0 && PyErr_Occurred()) {
            Py_DECREF(fast_batch);
            return nullptr;
        }

        // Read agent state & policy fields directly via interned strings
        PyObject* st_obj = PyObject_GetAttr(agent_obj, g_idm_descrs.s_state);
        PyObject* pol_obj = PyObject_GetAttr(agent_obj, g_idm_descrs.s_policy);
        PyObject* static_tuple = PyObject_GetAttr(agent_obj, g_idm_descrs.s_fstatic);
        if (!st_obj || !pol_obj || !static_tuple) {
            Py_XDECREF(st_obj); Py_XDECREF(pol_obj); Py_XDECREF(static_tuple);
            Py_DECREF(fast_batch);
            return nullptr;
        }

        double cur_p = 0.0, cur_v = 0.0, cur_h = 0.0, path_lo = 0.0, path_hi = 0.0;
        double tv = 0.0, mg = 0.0, ht = 0.0, amax = 0.0, dmax = 0.0;
        double width = 0.0, length = 0.0, height = 0.0;
        bool ok =
            get_attr_f64(st_obj, g_idm_descrs.s_prog_attr, cur_p) &&
            get_attr_f64(st_obj, g_idm_descrs.s_vel_attr, cur_v) &&
            get_attr_f64(agent_obj, g_idm_descrs.s_pstart, path_lo) &&
            get_attr_f64(agent_obj, g_idm_descrs.s_pend, path_hi) &&
            get_attr_f64(agent_obj, g_idm_descrs.s_fw, width) &&
            get_attr_f64(agent_obj, g_idm_descrs.s_fl, length) &&
            get_attr_f64(agent_obj, g_idm_descrs.s_fh, height) &&
            get_attr_f64(pol_obj, g_idm_descrs.s_tv, tv) &&
            get_attr_f64(pol_obj, g_idm_descrs.s_mg, mg) &&
            get_attr_f64(pol_obj, g_idm_descrs.s_ht, ht) &&
            get_attr_f64(pol_obj, g_idm_descrs.s_amax, amax) &&
            get_attr_f64(pol_obj, g_idm_descrs.s_dmax, dmax);
        Py_DECREF(pol_obj);
        if (ok) {
            PyObject* req = PyObject_GetAttr(agent_obj, g_idm_descrs.s_req_upd);
            if (!req) {
                ok = false;
            } else {
                int needs_upd = PyObject_IsTrue(req);
                Py_DECREF(req);
                if (needs_upd == 0) {
                    PyObject* st_ex = PyObject_GetAttr(agent_obj, g_idm_descrs.s_state_exact);
                    if (!st_ex) {
                        needs_upd = -1;
                    } else {
                        if (st_ex != expected_exact) needs_upd = 1;
                        Py_DECREF(st_ex);
                    }
                }
                if (needs_upd < 0) {
                    ok = false;
                } else {
                    PyObject* oh = needs_upd
                        ? PyObject_CallMethodNoArgs(agent_obj, g_idm_descrs.s_fast_get_h)
                        : PyObject_GetAttr(agent_obj, g_idm_descrs.s_fast_h);
                    if (!oh) {
                        ok = false;
                    } else {
                        cur_h = PyFloat_AsDouble(oh);
                        Py_DECREF(oh);
                        if (cur_h == -1.0 && PyErr_Occurred()) ok = false;
                    }
                }
            }
        }
        if (!ok) {
            Py_DECREF(st_obj); Py_DECREF(static_tuple);
            Py_DECREF(fast_batch);
            return nullptr;
        }

        ScopedBuffer prog_buf, xy_buf, hu_buf;
        if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !hu_buf.acquire(hu_obj)) {
            Py_DECREF(st_obj); Py_DECREF(static_tuple);
            Py_DECREF(fast_batch);
            return nullptr;
        }
        const auto* prog = static_cast<const double*>(prog_buf.view.buf);
        const auto* xy = static_cast<const double*>(xy_buf.view.buf);
        const auto* hu = static_cast<const double*>(hu_buf.view.buf);
        const Py_ssize_t pn = prog_buf.view.shape[0];

        const PrecomputedPathSegments* pre_ptr = nullptr;
        if (pre_segs_cap != nullptr && pre_segs_cap != Py_None &&
            PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
            pre_ptr = static_cast<const PrecomputedPathSegments*>(
                PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
        }

        // 1. Exact corridor query with O(1) ExactCorridorCache hits!
        const double bp_q = std::clamp(cur_p, path_lo, path_hi);
        const ExactCorridorHit hit = corridor_query_nearest_path_exact_raw(
            prog, xy, pn, bp_q, 0.5 * width, occ_n, self_idx,
            b_arr, k_arr, cx_arr, cy_arr, hx_arr, hy_arr, ux_arr, uy_arr, ehw_arr,
            polylines_list, ids_list, geoms_list, pre_ptr, corr_cache, lazy_spec_list);

        double lead_dist = path_hi - cur_p;
        double lead_vel = 0.0;
        double lead_lr = 0.5 * length;

        if (hit.hit) {
            lead_dist = hit.dist;
            lead_lr = 0.0;
            const int is_ego = PySequence_Contains(hit.best_gid, g_idm_descrs.s_ego_sub);
            if (is_ego < 0) {
                Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                return nullptr;
            }
            if (is_ego > 0) {
                lead_vel = ego_spd * std::cos(angle_diff_exact(ego_ra_h, cur_h));
            } else {
                const int is_sl = PySequence_Contains(hit.best_gid, g_idm_descrs.s_sl_sub);
                if (is_sl < 0) {
                    Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                    return nullptr;
                }
                if (is_sl == 0) {
                    PyObject* lead_ag = PyDict_GetItem(agents_dict, hit.best_gid);
                    if (lead_ag != nullptr) {
                        PyObject* lst = PyObject_GetAttr(lead_ag, g_idm_descrs.s_state);
                        double lspd = 0.0, lh = 0.0;
                        bool lok = lst && get_attr_f64(lst, g_idm_descrs.s_vel_attr, lspd);
                        Py_XDECREF(lst);
                        if (lok) {
                            PyObject* lreq = PyObject_GetAttr(lead_ag, g_idm_descrs.s_req_upd);
                            if (!lreq) {
                                lok = false;
                            } else {
                                int lneeds = PyObject_IsTrue(lreq);
                                Py_DECREF(lreq);
                                if (lneeds == 0) {
                                    PyObject* lst_ex = PyObject_GetAttr(lead_ag, g_idm_descrs.s_state_exact);
                                    if (!lst_ex) {
                                        lneeds = -1;
                                    } else {
                                        if (lst_ex != expected_exact) lneeds = 1;
                                        Py_DECREF(lst_ex);
                                    }
                                }
                                if (lneeds < 0) {
                                    lok = false;
                                } else {
                                    PyObject* loh = lneeds
                                        ? PyObject_CallMethodNoArgs(lead_ag, g_idm_descrs.s_fast_get_h)
                                        : PyObject_GetAttr(lead_ag, g_idm_descrs.s_fast_h);
                                    if (!loh) {
                                        lok = false;
                                    } else {
                                        lh = PyFloat_AsDouble(loh);
                                        Py_DECREF(loh);
                                        if (lh == -1.0 && PyErr_Occurred()) lok = false;
                                    }
                                }
                            }
                        }
                        if (!lok) {
                            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                            return nullptr;
                        }
                        lead_vel = lspd * std::cos(angle_diff_exact(lh, cur_h));
                    }
                }
            }
        }

        // 2. IDM policy step (continuous DOPRI5 in math_exact, upstream discrete forward-Euler in algo_exact)
        double dp = 0.0, nv = 0.0;
        if constexpr (MathExact) {
            idm_solve_exact_raw(0.0, cur_v, lead_dist, lead_vel, lead_lr, tv, mg, ht, amax, dmax, tspan, dp, nv);
        } else {
            idm_solve_euler_raw(cur_v, lead_dist, lead_vel, lead_lr, tv, mg, ht, amax, dmax, tspan, dp, nv);
        }
        const double new_p = cur_p + dp;
        const double new_v = nv;
        const double bp = std::clamp(new_p, path_lo, path_hi);
        double px = 0.0, py = 0.0, ph = 0.0;
        exact_interp_pose(prog, xy, hu, pn, bp, px, py, ph);
        const double ch = std::cos(ph);
        const double sh = std::sin(ph);

        // 3. Build Agent via tp_alloc + cached slot descriptors
        PyObject* init_ts = PyTuple_GET_ITEM(static_tuple, 0);
        PyObject* meta = PyTuple_GET_ITEM(static_tuple, 1);
        PyObject* obj_type = PyTuple_GET_ITEM(static_tuple, 2);

        PyObject* pose_obj = se2_tp->tp_alloc(se2_tp, 0);
        PyObject* opx = PyFloat_FromDouble(px);
        PyObject* opy = PyFloat_FromDouble(py);
        PyObject* oph = PyFloat_FromDouble(ph);
        if (!pose_obj || !opx || !opy || !oph) {
            Py_XDECREF(pose_obj); Py_XDECREF(opx); Py_XDECREF(opy); Py_XDECREF(oph);
            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
            return nullptr;
        }
        g_idm_descrs.set_se2_x(g_idm_descrs.d_se2_x, pose_obj, opx);
        g_idm_descrs.set_se2_y(g_idm_descrs.d_se2_y, pose_obj, opy);
        g_idm_descrs.set_se2_h(g_idm_descrs.d_se2_h, pose_obj, oph);

        PyObject* box_obj = box_tp->tp_alloc(box_tp, 0);
        PyObject* ow = PyFloat_FromDouble(width);
        PyObject* ol = PyFloat_FromDouble(length);
        PyObject* oh = PyFloat_FromDouble(height);
        if (!box_obj || !ow || !ol || !oh) {
            Py_XDECREF(box_obj); Py_XDECREF(ow); Py_XDECREF(ol); Py_XDECREF(oh);
            Py_DECREF(pose_obj); Py_DECREF(opx); Py_DECREF(opy); Py_DECREF(oph);
            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
            return nullptr;
        }
        PyObject_GenericSetAttr(box_obj, g_geos.str_center, pose_obj);
        PyObject_GenericSetAttr(box_obj, g_geos.str_length, ol);
        PyObject_GenericSetAttr(box_obj, g_geos.str_width, ow);
        PyObject_GenericSetAttr(box_obj, g_idm_descrs.s_height, oh);
        Py_DECREF(pose_obj); Py_DECREF(ow); Py_DECREF(ol); Py_DECREF(oh);

        PyObject* vel_obj = vec_tp->tp_alloc(vec_tp, 0);
        PyObject* ovx = PyFloat_FromDouble(new_v * ch);
        PyObject* ovy = PyFloat_FromDouble(new_v * sh);
        if (!vel_obj || !ovx || !ovy) {
            Py_XDECREF(vel_obj); Py_XDECREF(ovx); Py_XDECREF(ovy);
            Py_DECREF(box_obj); Py_DECREF(opx); Py_DECREF(opy); Py_DECREF(oph);
            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
            return nullptr;
        }
        g_idm_descrs.set_v_x(g_idm_descrs.d_v_x, vel_obj, ovx);
        g_idm_descrs.set_v_y(g_idm_descrs.d_v_y, vel_obj, ovy);
        g_idm_descrs.set_v_a(g_idm_descrs.d_v_a, vel_obj, Py_None);
        Py_DECREF(ovx); Py_DECREF(ovy);

        PyObject* ag_obj = ag_tp->tp_alloc(ag_tp, 0);
        PyObject* empty_preds = ag_obj ? PyList_New(0) : nullptr;
        if (!ag_obj || !empty_preds) {
            Py_XDECREF(ag_obj); Py_XDECREF(empty_preds);
            Py_DECREF(vel_obj); Py_DECREF(box_obj); Py_DECREF(opx); Py_DECREF(opy); Py_DECREF(oph);
            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
            return nullptr;
        }
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_init_ts, init_ts);
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_preds, empty_preds);
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_past_traj, Py_None);
        PyObject_GenericSetAttr(ag_obj, g_geos.str_metadata, meta);
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_inst_tok, Py_None);
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_tot, obj_type);
        PyObject_GenericSetAttr(ag_obj, g_geos.str_box, box_obj);
        PyObject_GenericSetAttr(ag_obj, g_geos.str_velocity, vel_obj);
        PyObject_GenericSetAttr(ag_obj, g_idm_descrs.s_ang_vel, Py_None);
        Py_DECREF(empty_preds); Py_DECREF(vel_obj); Py_DECREF(box_obj);
        Py_DECREF(static_tuple);

        // 4. Write updated state straight back onto IDMAgent & IDMAgentState (reusing opx/opy/oph!)
        PyObject* onew_p = PyFloat_FromDouble(new_p);
        PyObject* onew_v = PyFloat_FromDouble(new_v);
        if (!onew_p || !onew_v) {
            Py_XDECREF(onew_p); Py_XDECREF(onew_v);
            Py_DECREF(ag_obj); Py_DECREF(opx); Py_DECREF(opy); Py_DECREF(oph);
            Py_DECREF(st_obj); Py_DECREF(fast_batch);
            return nullptr;
        }
        PyObject_SetAttr(st_obj, g_idm_descrs.s_prog_attr, onew_p);
        PyObject_SetAttr(st_obj, g_idm_descrs.s_vel_attr, onew_v);
        Py_DECREF(onew_p); Py_DECREF(onew_v); Py_DECREF(st_obj);

        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_fast_x, opx);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_fast_y, opy);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_fast_h, oph);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_full_ag, ag_obj);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_req_upd, Py_False);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_state_exact, expected_exact);
        PyObject_GenericSetAttr(agent_obj, g_idm_descrs.s_proj_key, Py_None);
        Py_DECREF(opx); Py_DECREF(opy); Py_DECREF(oph); Py_DECREF(ag_obj);

        // 5. Update occupancy slot + build ExactCorridor directly into ExactCorridorCache (ZERO Python allocs!)
        const double hl = 0.5 * length;
        const double hw = 0.5 * width;
        const double sp = std::clamp(new_p - hl, path_lo, path_hi);
        const double ep = std::clamp(new_p + hl + new_v * ht, path_lo, path_hi);
        const double ox = xy[0], oy = xy[1];
        Py_ssize_t pm = 0;
        slice_path_range_rel_tl(prog, xy, pn, sp, ep, ox, oy, tl_pts, pm);

        const double ex = std::fabs(hl * ch) + std::fabs(hw * sh);
        const double ey = std::fabs(hl * sh) + std::fabs(hw * ch);
        double minx = px - ex, maxx = px + ex;
        double miny = py - ey, maxy = py + ey;
        for (Py_ssize_t i = 0; i < pm; ++i) {
            const double x = tl_pts[static_cast<size_t>(2 * i)] + ox;
            const double y = tl_pts[static_cast<size_t>(2 * i + 1)] + oy;
            if (x - hw < minx) minx = x - hw;
            if (x + hw > maxx) maxx = x + hw;
            if (y - hw < miny) miny = y - hw;
            if (y + hw > maxy) maxy = y + hw;
        }

        const double b_px = utm_aabb_pad(minx, maxx);
        const double b_py = utm_aabb_pad(miny, maxy);
        b_arr[4 * self_idx + 0] = minx - b_px;
        b_arr[4 * self_idx + 1] = miny - b_py;
        b_arr[4 * self_idx + 2] = maxx + b_px;
        b_arr[4 * self_idx + 3] = maxy + b_py;
        k_arr[self_idx] = 1;
        cx_arr[self_idx] = px;
        cy_arr[self_idx] = py;
        hx_arr[self_idx] = hl;
        hy_arr[self_idx] = hw;
        ux_arr[self_idx] = ch;
        uy_arr[self_idx] = sh;
        ehw_arr[self_idx] = hw;

        if (corr_cache != nullptr) [[likely]] {
            if (static_cast<size_t>(self_idx) >= corr_cache->slots.size()) {
                corr_cache->slots.resize(static_cast<size_t>(self_idx) + 16);
            }
            auto& slot_c = corr_cache->slots[static_cast<size_t>(self_idx)];
            slot_c.corr.build_rel(tl_pts.data(), pm, ox, oy, hw, false);
            slot_c.has_corr = !slot_c.corr.seg_obbs.empty();
            slot_c.stamp = make_slot_stamp(self_idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
            slot_c.from_poly = false;
            slot_c.valid = true;
        }

        Py_INCREF(Py_None);
        PyList_SetItem(polylines_list, self_idx, Py_None);
        if (PyList_GET_ITEM(geoms_list, self_idx) != Py_None) [[unlikely]] {
            total_lazy_delta += 1;
            Py_INCREF(Py_None);
            PyList_SetItem(geoms_list, self_idx, Py_None);
        }
        if (PyList_GET_ITEM(lazy_spec_list, self_idx) != lazy_tag) [[unlikely]] {
            Py_INCREF(lazy_tag);
            PyList_SetItem(lazy_spec_list, self_idx, lazy_tag);
        }
        PyObject* cur_gm = PyDict_GetItem(geom_map_dict, token_obj);
        if (cur_gm != Py_None) [[unlikely]] {
            PyDict_SetItem(geom_map_dict, token_obj, Py_None);
        }
    }

    Py_DECREF(fast_batch);
    return PyLong_FromSsize_t(total_lazy_delta);
}

PyObject* py_idm_propagate_agents_batch_exact_c(PyObject* /*self*/, PyObject* args) {
    return py_idm_propagate_agents_batch_impl<true>(args);
}

PyObject* py_idm_propagate_agents_batch_algo_c(PyObject* /*self*/, PyObject* args) {
    return py_idm_propagate_agents_batch_impl<false>(args);
}

// Fused end-to-end IDMPlanner step (ZERO STRTreeOccupancyMap, ZERO FastOccupancyIndex,
// ZERO Python dict lookups or attribute fetches inside the 16-step rollout loop!).
template <bool MathExact>
static PyObject* py_idm_planner_plan_impl(PyObject* args) {
    Py_ssize_t n_samples = 0;
    double sample_dt = 0.0;
    long long t0_us = 0;
    double ego_cx0 = 0.0, ego_cy0 = 0.0, ego_h0 = 0.0;
    double ego_w = 0.0, ego_l = 0.0, ego_r = 0.0, ego_v0 = 0.0;
    double tv = 0.0, mg = 0.0, ht = 0.0, amax = 0.0, dmax = 0.0, horizon = 0.0, occ_radius = 0.0;
    PyObject* prog_obj = nullptr;
    PyObject* xy_obj = nullptr;
    PyObject* hu_obj = nullptr;
    double path_lo = 0.0, path_hi = 0.0;
    PyObject* pre_segs_cap = nullptr;
    PyObject* tracked_objs_seq = nullptr;
    PyObject* red_entries_seq = nullptr;
    PyObject* agent_cls = nullptr;
    PyObject* times_obj = nullptr;
    PyObject* linear_obj = nullptr;
    PyObject* hdgs_obj = nullptr;
    PyObject* ctrs_obj = nullptr;
    PyObject* ls_xy_obj = nullptr;
    PyObject* ls_idx_cap = nullptr;

    if (!PyArg_ParseTuple(
            args, "ndLddddddddddddddOOOddOOOOOOOO|OO",
            &n_samples, &sample_dt, &t0_us,
            &ego_cx0, &ego_cy0, &ego_h0, &ego_w, &ego_l, &ego_r, &ego_v0,
            &tv, &mg, &ht, &amax, &dmax, &horizon, &occ_radius,
            &prog_obj, &xy_obj, &hu_obj, &path_lo, &path_hi, &pre_segs_cap,
            &tracked_objs_seq, &red_entries_seq, &agent_cls,
            &times_obj, &linear_obj, &hdgs_obj, &ctrs_obj, &ls_xy_obj, &ls_idx_cap)) {
        return nullptr;
    }
    ensure_interned_strings();

    constexpr int kWFlags = PyBUF_ND | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE;
    ScopedBuffer prog_buf, xy_buf, hu_buf, times_buf, lin_buf, hdgs_buf, ctrs_buf, ls_xy_buf;
    if (!prog_buf.acquire(prog_obj) || !xy_buf.acquire(xy_obj) || !hu_buf.acquire(hu_obj) ||
        !times_buf.acquire(times_obj, kWFlags) || !lin_buf.acquire(linear_obj, kWFlags) ||
        !hdgs_buf.acquire(hdgs_obj, kWFlags) || !ctrs_buf.acquire(ctrs_obj, kWFlags)) {
        return nullptr;
    }

    const auto* prog = static_cast<const double*>(prog_buf.view.buf);
    const auto* xy = static_cast<const double*>(xy_buf.view.buf);
    const auto* hu = static_cast<const double*>(hu_buf.view.buf);
    const Py_ssize_t pn = prog_buf.view.shape[0];
    auto* times_us = static_cast<int64_t*>(times_buf.view.buf);
    auto* lin = static_cast<double*>(lin_buf.view.buf);
    auto* hdgs = static_cast<double*>(hdgs_buf.view.buf);
    auto* ctrs = static_cast<double*>(ctrs_buf.view.buf);

    // 1. Exact local-origin ego projection onto full N-point baseline linestring
    double ego_p = 0.0;
    if (ls_idx_cap != nullptr && ls_idx_cap != Py_None &&
        PyCapsule_IsValid(ls_idx_cap, "nuplan_exact_polyline_index_v1")) {
        auto* idx_ptr = static_cast<ExactPolylineIndex*>(
            PyCapsule_GetPointer(ls_idx_cap, "nuplan_exact_polyline_index_v1"));
        ego_p = exact_polyline_index_project_raw(idx_ptr, ego_cx0, ego_cy0);
    } else {
        std::span<const double> proj_xy_span = xy_buf.as_const_span<double>();
        if (ls_xy_obj != nullptr && ls_xy_obj != Py_None) {
            if (!ls_xy_buf.acquire(ls_xy_obj)) {
                return nullptr;
            }
            if (ls_xy_buf.view.ndim == 2 && ls_xy_buf.view.shape[0] >= 2 && ls_xy_buf.view.shape[1] == 2) {
                proj_xy_span = ls_xy_buf.as_const_span<double>();
            }
        }
        ego_p = polyline_project_point_exact_raw(proj_xy_span, ego_cx0, ego_cy0);
    }

    // 2. Extract in-radius tracked objects ONCE (zero std::string allocs; lazy IsInstance/velocity!)
    struct PlannerObsEntry {
        OBB2D obb;
        std::string_view id;
        PyObject* obj;
        double heading;
        double speed;
        int8_t agent_state;  // -1 = unknown, 0 = static, 1 = agent
    };
    struct PlannerPolyEntry {
        const ExactGeomSet* gs_ptr{nullptr};
        const ExactGeomPathHits* hits_ptr{nullptr};
        std::string_view id;
    };

    thread_local std::vector<PlannerObsEntry> tl_obs;
    thread_local std::vector<PlannerPolyEntry> tl_polys;
    thread_local std::vector<ExactGeomSet> tl_owned_polys;
    thread_local std::vector<size_t> tl_active_obs;
    thread_local std::vector<size_t> tl_active_polys;
    thread_local std::unordered_map<std::string_view, size_t> tl_tok_idx;
    tl_obs.clear();
    tl_polys.clear();
    tl_owned_polys.clear();
    tl_active_obs.clear();
    tl_active_polys.clear();
    tl_tok_idx.clear();

    PyObject* fast_objs = PySequence_Fast(tracked_objs_seq, "tracked_objects must be a sequence");
    if (!fast_objs) return nullptr;
    const Py_ssize_t n_objs = PySequence_Fast_GET_SIZE(fast_objs);
    PyObject** obj_items = PySequence_Fast_ITEMS(fast_objs);
    const double rad_scale_ref = std::max({occ_radius, std::fabs(ego_cx0), std::fabs(ego_cy0), 1.0});
    const double rad_tol = 1e-12 * rad_scale_ref;
    const double rad_lo_fast = occ_radius - rad_tol;
    const double rad_hi_fast = occ_radius + rad_tol;
    auto within_occ_radius_exact = [&](double ox, double oy) noexcept -> bool {
        if (!(occ_radius > 0.0)) return false;
        if (std::isinf(occ_radius)) {
            return std::isfinite(ego_cx0) && std::isfinite(ego_cy0) && std::isfinite(ox) && std::isfinite(oy);
        }
        const double dx0 = ego_cx0 - ox;
        const double dy0 = ego_cy0 - oy;
        if (!std::isfinite(dx0) || !std::isfinite(dy0)) return false;
        if (std::fabs(dx0) > rad_hi_fast || std::fabs(dy0) > rad_hi_fast) [[likely]] return false;
        const double d_approx = std::hypot(dx0, dy0);
        if (d_approx < rad_lo_fast) return true;
        if (d_approx > rad_hi_fast) return false;
        const double m = std::max({std::fabs(dx0), std::fabs(dy0), occ_radius});
        int e = 0;
        if (m > 1e140 || (m > 0.0 && m < 1e-140)) {
            std::frexp(m, &e);
        }
        const double ex_s = e ? std::ldexp(ego_cx0, -e) : ego_cx0;
        const double ey_s = e ? std::ldexp(ego_cy0, -e) : ego_cy0;
        const double ox_s = e ? std::ldexp(ox, -e) : ox;
        const double oy_s = e ? std::ldexp(oy, -e) : oy;
        const double r_s = e ? std::ldexp(occ_radius, -e) : occ_radius;
        const DD dx = dd_two_sum(ex_s, -ox_s);
        const DD dy = dd_two_sum(ey_s, -oy_s);
        const DD d2 = dx * dx + dy * dy;
        const DD r2 = dd_two_prod(r_s, r_s);
        return (d2.hi < r2.hi) || (d2.hi == r2.hi && d2.lo < r2.lo);
    };

    // Keep track_token refs alive so string_view pointers stay valid through rollout
    thread_local std::vector<PyObject*> tl_tok_refs;
    tl_tok_refs.clear();
    auto cleanup_refs = [&]() noexcept {
        for (PyObject* r : tl_tok_refs) Py_DECREF(r);
        tl_tok_refs.clear();
        Py_DECREF(fast_objs);
    };

    for (Py_ssize_t i = 0; i < n_objs; ++i) {
        PyObject* obj = obj_items[i];
        PyObject* box = PyObject_GetAttr(obj, g_geos.str_box);
        if (!box) { cleanup_refs(); return nullptr; }
        double ox = 0.0, oy = 0.0, oh = 0.0, ow = 0.0, ol = 0.0;
        const bool ok_box = read_oriented_box(box, ox, oy, oh, ow, ol);
        Py_DECREF(box);
        if (!ok_box) { cleanup_refs(); return nullptr; }

        if (!within_occ_radius_exact(ox, oy)) [[likely]] {
            continue;
        }
        PyObject* meta = PyObject_GetAttr(obj, g_geos.str_metadata);
        if (!meta) { cleanup_refs(); return nullptr; }
        PyObject* tok = PyObject_GetAttr(meta, g_geos.str_track_token);
        Py_DECREF(meta);
        if (!tok) { cleanup_refs(); return nullptr; }
        if (tok == Py_None) {
            Py_DECREF(tok);
            continue;
        }
        Py_ssize_t tlen = 0;
        const char* tdata = PyUnicode_AsUTF8AndSize(tok, &tlen);
        if (!tdata) { Py_DECREF(tok); cleanup_refs(); return nullptr; }
        tl_tok_refs.push_back(tok);
        const std::string_view tok_sv(tdata, static_cast<size_t>(tlen));

        PlannerObsEntry entry{
            .obb = make_obb(ox, oy, 0.5 * ol, 0.5 * ow, std::cos(oh), std::sin(oh)),
            .id = tok_sv,
            .obj = obj,
            .heading = oh,
            .speed = 0.0,
            .agent_state = -1,
        };
        auto [it, inserted] = tl_tok_idx.emplace(tok_sv, tl_obs.size());
        if (inserted) {
            tl_obs.push_back(entry);
        } else {
            tl_obs[it->second] = entry;
        }
    }

    // 3. Extract red-light lane connector polygons (0..N items; supports cached ExactGeomPathHits capsules)
    PyObject* fast_reds = nullptr;
    if (red_entries_seq != nullptr && red_entries_seq != Py_None) {
        fast_reds = PySequence_Fast(red_entries_seq, "red_entries must be a sequence");
        if (!fast_reds) { cleanup_refs(); return nullptr; }
        const Py_ssize_t n_reds = PySequence_Fast_GET_SIZE(fast_reds);
        PyObject** red_items = PySequence_Fast_ITEMS(fast_reds);
        tl_owned_polys.reserve(static_cast<size_t>(n_reds));
        for (Py_ssize_t i = 0; i < n_reds; ++i) {
            PyObject* pair = red_items[i];
            if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2) continue;
            PyObject* rid = PyTuple_GET_ITEM(pair, 0);
            PyObject* rpoly = PyTuple_GET_ITEM(pair, 1);
            Py_ssize_t rlen = 0;
            const char* rdata = PyUnicode_AsUTF8AndSize(rid, &rlen);
            if (!rdata) { Py_DECREF(fast_reds); cleanup_refs(); return nullptr; }
            if (PyCapsule_IsValid(rpoly, kExactGeomPathHitsName)) {
                const auto* hp = static_cast<const ExactGeomPathHits*>(
                    PyCapsule_GetPointer(rpoly, kExactGeomPathHitsName));
                if (hp != nullptr) {
                    tl_polys.push_back(PlannerPolyEntry{
                        .gs_ptr = &hp->gs,
                        .hits_ptr = hp,
                        .id = std::string_view(rdata, static_cast<size_t>(rlen)),
                    });
                    continue;
                }
            }
            ExactGeomSet gs;
            if (extract_py_geom_exact(rpoly, gs)) {
                tl_owned_polys.push_back(std::move(gs));
                tl_polys.push_back(PlannerPolyEntry{
                    .gs_ptr = &tl_owned_polys.back(),
                    .hits_ptr = nullptr,
                    .id = std::string_view(rdata, static_cast<size_t>(rlen)),
                });
            }
        }
    }

    // 4. Write step 0 state
    PyObject* times_list = PyList_New(n_samples + 1);
    if (!times_list) { Py_XDECREF(fast_reds); cleanup_refs(); return nullptr; }
    times_us[0] = static_cast<int64_t>(t0_us);
    PyObject* t0_int = PyLong_FromLongLong(t0_us);
    if (!t0_int) { Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs(); return nullptr; }
    PyList_SET_ITEM(times_list, 0, t0_int);

    const double bp0 = std::clamp(ego_p, path_lo, path_hi);
    double nx0 = 0.0, ny0 = 0.0, nh0 = 0.0;
    exact_interp_pose(prog, xy, hu, pn, bp0, nx0, ny0, nh0);
    lin[0] = static_cast<double>(t0_us);
    lin[1] = nx0 - ego_r * std::cos(nh0);
    lin[2] = ny0 - ego_r * std::sin(nh0);
    lin[3] = ego_v0;
    lin[4] = lin[5] = lin[6] = lin[7] = 0.0;
    hdgs[0] = nh0;
    ctrs[0] = nx0;
    ctrs[1] = ny0;

    // 5. Resolve precomputed path segment cache ONCE + prefilter observations against full 16-step AABB!
    const double q_hw = 0.5 * ego_w;
    const double ego_hl = 0.5 * ego_l;
    const double abs_tv_h = std::fabs(tv) * horizon;
    bool has_any_obs = (!tl_obs.empty() || !tl_polys.empty());

    thread_local PrecomputedPathSegments tl_pre_segs;
    const PrecomputedPathSegments* active_pre = nullptr;
    if (has_any_obs) {
        const double max_speed_ub = std::max(std::fabs(ego_v0), std::fabs(tv)) + std::fabs(amax) * (static_cast<double>(n_samples) * sample_dt);
        const double p_min_raw = (ego_v0 < 0.0) ? (ego_p + sample_dt * ego_v0) : ego_p;
        const double p_max_raw = ego_p + static_cast<double>(n_samples) * sample_dt * max_speed_ub;
        double p_min_est = std::clamp(p_min_raw, path_lo, path_hi);
        double p_max_est = std::clamp(p_max_raw + abs_tv_h, path_lo, path_hi);
        // trim_path / CorridorSliceView falls back to the full final segment [prog[pn-2], prog[pn-1]]
        // when sp >= path_hi, and to the full first segment [prog[0], prog[1]] when ep <= path_lo.
        if (pn >= 2) {
            if (p_max_est >= path_hi || ego_p >= path_hi || p_max_raw >= path_hi) {
                p_min_est = std::min(p_min_est, prog[pn - 2]);
            }
            if (p_min_raw + abs_tv_h <= path_lo || p_min_est <= path_lo) {
                p_max_est = std::max(p_max_est, prog[1]);
            }
        }
        if (pre_segs_cap != nullptr && pre_segs_cap != Py_None &&
            PyCapsule_IsValid(pre_segs_cap, kPreSegsCapsuleName)) {
            const auto* cap_ptr = static_cast<const PrecomputedPathSegments*>(
                PyCapsule_GetPointer(pre_segs_cap, kPreSegsCapsuleName));
            if (cap_ptr && cap_ptr->win_lo == 0 && cap_ptr->win_hi == pn - 1 && cap_ptr->hw == q_hw) {
                active_pre = cap_ptr;
            }
        }
        if (active_pre == nullptr) {
            tl_pre_segs.build_window(prog, xy, pn, std::max(path_lo, p_min_est - 1.0), std::min(path_hi, p_max_est + 1.0), q_hw);
            active_pre = &tl_pre_segs;
        }
        // Compute conservative envelope AABB covering all possible ego OBBs + query corridors across n_samples steps
        CorridorSliceView full_view;
        const bool ok_env = full_view.build_from_precomputed(*active_pre, prog, xy, pn, p_min_est, p_max_est, q_hw);
        if (ok_env) {
            const OBB2D init_ego_obb = make_obb(ego_cx0, ego_cy0, ego_hl, q_hw, std::cos(ego_h0), std::sin(ego_h0));
            const double pad = std::hypot(ego_hl, q_hw) + 1e-6;
            const double env_px = utm_aabb_pad(init_ego_obb.minx, init_ego_obb.maxx);
            const double env_py = utm_aabb_pad(init_ego_obb.miny, init_ego_obb.maxy);
            const double env_minx = std::min(full_view.minx - pad, init_ego_obb.minx) - env_px;
            const double env_miny = std::min(full_view.miny - pad, init_ego_obb.miny) - env_py;
            const double env_maxx = std::max(full_view.maxx + pad, init_ego_obb.maxx) + env_px;
            const double env_maxy = std::max(full_view.maxy + pad, init_ego_obb.maxy) + env_py;
            for (size_t i = 0; i < tl_obs.size(); ++i) {
                const auto& o = tl_obs[i].obb;
                if (o.maxx >= env_minx && o.minx <= env_maxx && o.maxy >= env_miny && o.miny <= env_maxy) {
                    tl_active_obs.push_back(i);
                }
            }
            for (size_t i = 0; i < tl_polys.size(); ++i) {
                const auto& g = *tl_polys[i].gs_ptr;
                if (g.maxx >= env_minx && g.minx <= env_maxx && g.maxy >= env_miny && g.miny <= env_maxy) {
                    tl_active_polys.push_back(i);
                }
            }
            has_any_obs = (!tl_active_obs.empty() || !tl_active_polys.empty());
        } else {
            for (size_t i = 0; i < tl_obs.size(); ++i) tl_active_obs.push_back(i);
            for (size_t i = 0; i < tl_polys.size(); ++i) tl_active_polys.push_back(i);
        }
    }

    struct CandRef {
        double d_lb;
        size_t idx;
        bool is_poly;
    };
    thread_local std::vector<CandRef> tl_cands;

    double cur_p = ego_p;
    double cur_v = ego_v0;
    double cur_cx = ego_cx0;
    double cur_cy = ego_cy0;
    double cur_h = ego_h0;
    int64_t cur_t_us = static_cast<int64_t>(t0_us);
    bool needs_unwrap = false;
    double prev_h = nh0;

    for (Py_ssize_t step = 0; step < n_samples; ++step) {
        double lead_dist = path_hi - cur_p;
        double lead_vel = 0.0;
        double lead_lr = ego_hl;

        if (has_any_obs) {
            const double sp = std::clamp(cur_p, path_lo, path_hi);
            const double ep = std::clamp(cur_p + abs_tv_h, path_lo, path_hi);
            CorridorSliceView q_view;
            if (!q_view.build_from_precomputed(*active_pre, prog, xy, pn, sp, ep, q_hw)) {
                tl_pre_segs.build_window(prog, xy, pn, path_lo, path_hi, q_hw);
                active_pre = &tl_pre_segs;
                q_view.build_from_precomputed(*active_pre, prog, xy, pn, sp, ep, q_hw);
            }
            const OBB2D cur_ego_obb = make_obb(cur_cx, cur_cy, ego_hl, q_hw, std::cos(cur_h), std::sin(cur_h));
            const double e_px = utm_aabb_pad(cur_ego_obb.minx, cur_ego_obb.maxx);
            const double e_py = utm_aabb_pad(cur_ego_obb.miny, cur_ego_obb.maxy);
            const double q_minx = std::min(q_view.minx, cur_ego_obb.minx - e_px);
            const double q_miny = std::min(q_view.miny, cur_ego_obb.miny - e_py);
            const double q_maxx = std::max(q_view.maxx, cur_ego_obb.maxx + e_px);
            const double q_maxy = std::max(q_view.maxy, cur_ego_obb.maxy + e_py);
            const double ego_b[4] = {
                cur_ego_obb.minx - e_px, cur_ego_obb.miny - e_py,
                cur_ego_obb.maxx + e_px, cur_ego_obb.maxy + e_py
            };

            tl_cands.clear();
            for (const size_t idx : tl_active_obs) {
                const auto& o = tl_obs[idx].obb;
                if (o.maxx < q_minx || o.minx > q_maxx || o.maxy < q_miny || o.miny > q_maxy) [[likely]] {
                    continue;
                }
                const double ob[4] = {o.minx, o.miny, o.maxx, o.maxy};
                tl_cands.push_back(CandRef{.d_lb = aabb_dist(ego_b, ob), .idx = idx, .is_poly = false});
            }
            for (const size_t idx : tl_active_polys) {
                const auto& g = *tl_polys[idx].gs_ptr;
                if (g.maxx < q_minx || g.minx > q_maxx || g.maxy < q_miny || g.miny > q_maxy) continue;
                const double gb[4] = {g.minx, g.miny, g.maxx, g.maxy};
                tl_cands.push_back(CandRef{.d_lb = aabb_dist(ego_b, gb), .idx = idx, .is_poly = true});
            }

            if (!tl_cands.empty()) {
                if (tl_cands.size() > 1) {
                    std::ranges::sort(tl_cands, [](const CandRef& a, const CandRef& b) noexcept {
                        return a.d_lb < b.d_lb;
                    });
                }
                double best_d = std::numeric_limits<double>::infinity();
                bool found = false;
                bool best_is_poly = false;
                size_t best_i = 0;
                std::string_view best_id{};

                for (const auto& c : tl_cands) {
                    if (c.d_lb > best_d) break;
                    double d = std::numeric_limits<double>::infinity();
                    std::string_view cid{};
                    if (!c.is_poly) {
                        const auto& entry = tl_obs[c.idx];
                        d = obb_exact_dist_obb(cur_ego_obb, entry.obb);
                        if (d > best_d) continue;
                        if (!(d == 0.0 || slice_view_intersects_obb(q_view, entry.obb))) continue;
                        cid = entry.id;
                    } else {
                        const auto& entry = tl_polys[c.idx];
                        d = geomset_dist_obb(*entry.gs_ptr, cur_ego_obb, next_ub(best_d));
                        if (d > best_d) continue;
                        if (d > 0.0) {
                            const bool hits =
                                (entry.hits_ptr != nullptr && entry.hits_ptr->pre_ptr == active_pre)
                                    ? geom_path_hits_intersects_slice_view(*entry.hits_ptr, q_view)
                                    : geomset_intersects_slice_view(*entry.gs_ptr, q_view);
                            if (!hits) continue;
                        }
                        cid = entry.id;
                    }
                    if (d < best_d || (d == best_d && (!found || cid < best_id))) {
                        best_d = d;
                        found = true;
                        best_is_poly = c.is_poly;
                        best_i = c.idx;
                        best_id = cid;
                    }
                }
                if (found) {
                    lead_dist = best_d;
                    lead_lr = 0.0;
                    if (!best_is_poly) {
                        auto& win = tl_obs[best_i];
                        if (win.agent_state < 0) {
                            const int is_ag = PyObject_IsInstance(win.obj, agent_cls);
                            if (is_ag < 0) {
                                Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs();
                                return nullptr;
                            }
                            win.agent_state = static_cast<int8_t>(is_ag ? 1 : 0);
                            if (is_ag) {
                                PyObject* vel_obj = PyObject_GetAttr(win.obj, g_geos.str_velocity);
                                if (!vel_obj) { Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs(); return nullptr; }
                                PyObject* ovx = PyObject_GetAttr(vel_obj, g_geos.str_ux);
                                PyObject* ovy = PyObject_GetAttr(vel_obj, g_geos.str_uy);
                                Py_DECREF(vel_obj);
                                if (!ovx || !ovy) {
                                    Py_XDECREF(ovx); Py_XDECREF(ovy);
                                    Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs();
                                    return nullptr;
                                }
                                const double vx = PyFloat_AsDouble(ovx);
                                const double vy = PyFloat_AsDouble(ovy);
                                Py_DECREF(ovx); Py_DECREF(ovy);
                                if (PyErr_Occurred()) {
                                    Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs();
                                    return nullptr;
                                }
                                win.speed = std::hypot(vx, vy);
                            }
                        }
                        if (win.agent_state == 1) {
                            const double rel_h = angle_diff_exact(win.heading, cur_h);
                            lead_vel = win.speed * std::cos(rel_h);
                        }
                    }
                }
            }
        }

        int64_t next_t_us = 0;
        double dp = 0.0, nv = 0.0;
        if constexpr (MathExact) {
            next_t_us = static_cast<int64_t>(t0_us) + static_cast<int64_t>(std::llrint(static_cast<double>(step + 1) * sample_dt * 1e6));
            const double step_dt = static_cast<double>(next_t_us - cur_t_us) * 1e-6;
            idm_solve_exact_raw(0.0, cur_v, lead_dist, lead_vel, lead_lr, tv, mg, ht, amax, dmax, step_dt, dp, nv);
        } else {
            next_t_us = cur_t_us + static_cast<int64_t>(sample_dt * 1e6);
            idm_solve_euler_raw(cur_v, lead_dist, lead_vel, lead_lr, tv, mg, ht, amax, dmax, sample_dt, dp, nv);
        }
        cur_p += dp;
        cur_v = nv;
        cur_t_us = next_t_us;

        const double bp = std::clamp(cur_p, path_lo, path_hi);
        exact_interp_pose(prog, xy, hu, pn, bp, cur_cx, cur_cy, cur_h);

        const Py_ssize_t idx = step + 1;
        times_us[idx] = cur_t_us;
        PyObject* t_int = PyLong_FromLongLong(cur_t_us);
        if (!t_int) { Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs(); return nullptr; }
        PyList_SET_ITEM(times_list, idx, t_int);

        const double ch = std::cos(cur_h);
        const double sh = std::sin(cur_h);
        double* row = lin + idx * 8;
        row[0] = static_cast<double>(cur_t_us);
        row[1] = cur_cx - ego_r * ch;
        row[2] = cur_cy - ego_r * sh;
        row[3] = cur_v;
        row[4] = row[5] = row[6] = row[7] = 0.0;
        hdgs[idx] = cur_h;
        if (std::fabs(cur_h - prev_h) > kPi) {
            needs_unwrap = true;
        }
        prev_h = cur_h;
        ctrs[2 * idx] = cur_cx;
        ctrs[2 * idx + 1] = cur_cy;
    }

    Py_XDECREF(fast_reds);
    cleanup_refs();
    PyObject* res = Py_BuildValue("(OO)", times_list, needs_unwrap ? Py_True : Py_False);
    Py_DECREF(times_list);
    return res;
}

PyObject* py_idm_planner_plan_exact_c(PyObject* /*self*/, PyObject* args) {
    return py_idm_planner_plan_impl<true>(args);
}

PyObject* py_idm_planner_plan_algo_c(PyObject* /*self*/, PyObject* args) {
    return py_idm_planner_plan_impl<false>(args);
}

}  // namespace nuplan_fast
