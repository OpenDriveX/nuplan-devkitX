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
    Py_ssize_t off_se2_x{-1};
    Py_ssize_t off_se2_y{-1};
    Py_ssize_t off_se2_h{-1};
    Py_ssize_t off_v_x{-1};
    Py_ssize_t off_v_y{-1};
    Py_ssize_t off_v_a{-1};
    bool se2_direct{false};
    bool vec_direct{false};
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
    auto probe_off = [](PyObject* d) noexcept -> Py_ssize_t {
#if defined(Py_T_OBJECT_EX)
        if (d != nullptr && Py_TYPE(d) == &PyMemberDescr_Type) {
            const auto* md = reinterpret_cast<const PyMemberDescrObject*>(d);
            if (md->d_member && md->d_member->type == Py_T_OBJECT_EX && md->d_member->flags == 0 && md->d_member->offset > 0) {
                return md->d_member->offset;
            }
        }
#else
        (void)d;
#endif
        return -1;
    };
    g_idm_descrs.off_se2_x = probe_off(g_idm_descrs.d_se2_x);
    g_idm_descrs.off_se2_y = probe_off(g_idm_descrs.d_se2_y);
    g_idm_descrs.off_se2_h = probe_off(g_idm_descrs.d_se2_h);
    g_idm_descrs.off_v_x = probe_off(g_idm_descrs.d_v_x);
    g_idm_descrs.off_v_y = probe_off(g_idm_descrs.d_v_y);
    g_idm_descrs.off_v_a = probe_off(g_idm_descrs.d_v_a);
    g_idm_descrs.se2_direct = (g_idm_descrs.off_se2_x > 0 && g_idm_descrs.off_se2_y > 0 && g_idm_descrs.off_se2_h > 0);
    g_idm_descrs.vec_direct = (g_idm_descrs.off_v_x > 0 && g_idm_descrs.off_v_y > 0 && g_idm_descrs.off_v_a > 0);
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
    const double r_s = s_star / s_alpha;
    const double v_dot = amax * (1.0 - pow_exact(r_v, 4.0) - pow_exact(r_s, 2.0));
    const double a_clamped = std::clamp(v_dot, -dmax, amax);
    out_dp = dt * v0;
    out_v = std::max(v0 + dt * a_clamped, 0.0);
}

// Compute exact conservative GEOS miter multiplier for a polyline (default GEOS mitre_limit = 5.0).
static inline double compute_polyline_miter_mult(const double* pts, Py_ssize_t m) noexcept {
    if (m <= 2) return 1.0;
    double max_mult = 1.0;
    double prev_ux = 0.0, prev_uy = 0.0;
    bool has_prev = false;
    for (Py_ssize_t j = 0; j < m - 1; ++j) {
        const double dx = pts[2 * j + 2] - pts[2 * j];
        const double dy = pts[2 * j + 3] - pts[2 * j + 1];
        const double len = std::hypot(dx, dy);
        if (len <= 1e-12) continue;
        const double ux = dx / len;
        const double uy = dy / len;
        if (has_prev) {
            const double cos_a = std::clamp(prev_ux * ux + prev_uy * uy, -1.0, 1.0);
            const double half_cos2 = 0.5 * (1.0 + cos_a);
            const double mult = (half_cos2 > 1e-6) ? (1.0 / std::sqrt(half_cos2)) : 5.0;
            if (mult > max_mult) {
                max_mult = mult;
                if (max_mult >= 5.0) return 5.0;
            }
        }
        prev_ux = ux;
        prev_uy = uy;
        has_prev = true;
    }
    return (max_mult > 5.0) ? 5.0 : max_mult;
}

// De Boor bit-exact slice_path_up_to into absolute coords (matching fast_path_trim_up_to_xy).
static inline void slice_path_up_to_deboor_abs_tl(
    const double* prog,
    const double* xy,
    Py_ssize_t pn,
    double progress,
    std::vector<double>& out_pts,
    Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_idx = std::upper_bound(prog, prog + pn, progress) - prog;
    if (trim_idx < pn) {
        double sx = 0.0, sy = 0.0;
        de_boor_interp_xy(prog, xy, pn, progress, sx, sy);
        const Py_ssize_t tail_count = pn - trim_idx;
        out_m = tail_count + 1;
        out_pts.resize(static_cast<size_t>(2 * out_m));
        out_pts[0] = sx;
        out_pts[1] = sy;
        std::memcpy(out_pts.data() + 2, xy + 2 * trim_idx, static_cast<size_t>(tail_count) * 2 * sizeof(double));
    } else {
        out_m = 2;
        out_pts.resize(4);
        std::memcpy(out_pts.data(), xy + 2 * (pn - 2), 4 * sizeof(double));
    }
}

// De Boor bit-exact slice_path_range into absolute coords (matching fast_path_trim_xy).
static inline void slice_path_range_deboor_abs_tl(
    const double* prog,
    const double* xy,
    Py_ssize_t pn,
    double start_p,
    double end_p,
    std::vector<double>& out_pts,
    Py_ssize_t& out_m) noexcept {
    const Py_ssize_t trim_front = std::upper_bound(prog, prog + pn, start_p) - prog;
    if (trim_front >= pn) {
        out_m = 2;
        out_pts.resize(4);
        std::memcpy(out_pts.data(), xy + 2 * (pn - 2), 4 * sizeof(double));
        return;
    }
    const Py_ssize_t trim_end = (std::lower_bound(prog, prog + pn, end_p) - prog) - 1;
    if (trim_end < 0) {
        out_m = 2;
        out_pts.resize(4);
        std::memcpy(out_pts.data(), xy, 4 * sizeof(double));
        return;
    }
    double sx = 0.0, sy = 0.0, ex = 0.0, ey = 0.0;
    de_boor_interp_xy(prog, xy, pn, start_p, sx, sy);
    de_boor_interp_xy(prog, xy, pn, end_p, ex, ey);
    const Py_ssize_t mid_count = (trim_end + 1 > trim_front) ? (trim_end + 1 - trim_front) : 0;
    out_m = mid_count + 2;
    out_pts.resize(static_cast<size_t>(2 * out_m));
    out_pts[0] = sx;
    out_pts[1] = sy;
    if (mid_count > 0) {
        std::memcpy(out_pts.data() + 2, xy + 2 * trim_front, static_cast<size_t>(mid_count) * 2 * sizeof(double));
    }
    out_pts[static_cast<size_t>(2 * (out_m - 1))] = ex;
    out_pts[static_cast<size_t>(2 * (out_m - 1) + 1)] = ey;
}

// Exact OrientedBox corners matching make_box_geos(exact_mode=false) bit-for-bit.
static inline bool fill_box_corners_algo(
    double cx, double cy, double h, double width, double length, double out[8]) noexcept {
    constexpr double kHalfPiLocal = 1.57079632679489661923;
    const double hl = 0.5 * length;
    const double hw = 0.5 * width;
    const double ch = std::cos(h);
    const double sh = std::sin(h);
    const double hp = h + kHalfPiLocal;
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
    out[0] = cx + (lat_p_x + lon_p_x); out[1] = cy + (lat_p_y + lon_p_y);
    out[2] = cx + (lat_p_x + lon_n_x); out[3] = cy + (lat_p_y + lon_n_y);
    out[4] = cx + (lat_n_x + lon_n_x); out[5] = cy + (lat_n_y + lon_n_y);
    out[6] = cx + (lat_n_x + lon_p_x); out[7] = cy + (lat_n_y + lon_p_y);
    for (int i = 0; i < 8; ++i) {
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

// Exact GEOS Distance::pointToSegment / LineSegment::closestPoint + Coordinate::distance (std::sqrt!).
static inline double geos_pt_seg_dist_exact(
    double px, double py, double ax, double ay, double bx, double by, double& out_r) noexcept {
    if (ax == bx && ay == by) {
        out_r = 0.0;
        const double dx = px - ax, dy = py - ay;
        return std::sqrt(dx * dx + dy * dy);
    }
    const double abx = bx - ax, aby = by - ay;
    const double len2 = abx * abx + aby * aby;
    const double r = ((px - ax) * abx + (py - ay) * aby) / len2;
    if (r <= 0.0) {
        out_r = 0.0;
        const double dx = px - ax, dy = py - ay;
        return std::sqrt(dx * dx + dy * dy);
    }
    if (r >= 1.0) {
        out_r = 1.0;
        const double dx = px - bx, dy = py - by;
        return std::sqrt(dx * dx + dy * dy);
    }
    out_r = r;
    const double qx = ax + r * abx;
    const double qy = ay + r * aby;
    const double dx = px - qx, dy = py - qy;
    return std::sqrt(dx * dx + dy * dy);
}

// Exact GEOS distance between two disjoint 4-vertex boxes (0-ULP vs GEOSNearestPoints + GEOSDistance).
static inline double geos_box_box_dist_exact(const double a[8], const double b[8]) noexcept {
    double best = std::numeric_limits<double>::infinity();
    double r = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double px = a[2 * i], py = a[2 * i + 1];
        for (int j = 0; j < 4; ++j) {
            const int jn = (j + 1) & 3;
            const double d = geos_pt_seg_dist_exact(px, py, b[2 * j], b[2 * j + 1], b[2 * jn], b[2 * jn + 1], r);
            if (d < best) best = d;
        }
    }
    for (int j = 0; j < 4; ++j) {
        const double px = b[2 * j], py = b[2 * j + 1];
        for (int i = 0; i < 4; ++i) {
            const int in = (i + 1) & 3;
            const double d = geos_pt_seg_dist_exact(px, py, a[2 * i], a[2 * i + 1], a[2 * in], a[2 * in + 1], r);
            if (d < best) best = d;
        }
    }
    return best;
}

// Exact GEOS squared distance for point-to-segment (same formula as geos_pt_seg_dist_exact without sqrt).
static inline double geos_pt_seg_dist2_exact(
    double px, double py, double ax, double ay, double bx, double by) noexcept {
    if (ax == bx && ay == by) {
        const double dx = px - ax, dy = py - ay;
        return dx * dx + dy * dy;
    }
    const double abx = bx - ax, aby = by - ay;
    const double len2 = abx * abx + aby * aby;
    const double r = ((px - ax) * abx + (py - ay) * aby) / len2;
    if (r <= 0.0) {
        const double dx = px - ax, dy = py - ay;
        return dx * dx + dy * dy;
    }
    if (r >= 1.0) {
        const double dx = px - bx, dy = py - by;
        return dx * dx + dy * dy;
    }
    const double qx = ax + r * abx;
    const double qy = ay + r * aby;
    const double dx = px - qx, dy = py - qy;
    return dx * dx + dy * dy;
}

// Exact GEOS distance between a disjoint 4-vertex box and an ExactGeomSet (0-ULP vs GEOSNearestPoints).
static inline double geos_box_geomset_dist_exact(
    const double a[8], const ExactGeomSet& gs, double best_ub = std::numeric_limits<double>::infinity()) noexcept {
    double best_d2 = std::isfinite(best_ub) ? (best_ub * best_ub) : std::numeric_limits<double>::infinity();
    const double ab[4] = {
        std::min({a[0], a[2], a[4], a[6]}),
        std::min({a[1], a[3], a[5], a[7]}),
        std::max({a[0], a[2], a[4], a[6]}),
        std::max({a[1], a[3], a[5], a[7]}),
    };
    auto test_vertex_vs_box = [&](double px, double py) noexcept {
        for (int i = 0; i < 4; ++i) {
            const int in = (i + 1) & 3;
            const double d2 = geos_pt_seg_dist2_exact(px, py, a[2 * i], a[2 * i + 1], a[2 * in], a[2 * in + 1]);
            if (d2 < best_d2) best_d2 = d2;
        }
    };
    auto test_seg = [&](double x0, double y0, double x1, double y1) noexcept {
        for (int i = 0; i < 4; ++i) {
            const double d2 = geos_pt_seg_dist2_exact(a[2 * i], a[2 * i + 1], x0, y0, x1, y1);
            if (d2 < best_d2) best_d2 = d2;
        }
        test_vertex_vs_box(x0, y0);
    };
    auto test_ring = [&](const RingXY& ring, bool closed) noexcept {
        const size_t n = ring.xy.size() / 2;
        if (n == 0) return;
        if (ring.has_bounds && std::isfinite(best_d2)) {
            const double rb[4] = {ring.minx, ring.miny, ring.maxx, ring.maxy};
            const double lb = aabb_dist(ab, rb);
            if (lb * lb >= best_d2) return;
        }
        if (n == 1) {
            test_vertex_vs_box(ring.xy[0], ring.xy[1]);
            return;
        }
        const double* xy = ring.xy.data();
        if (!ring.blocks.empty()) {
            for (const auto& blk : ring.blocks) {
                if (std::isfinite(best_d2)) {
                    const double bb[4] = {blk.minx, blk.miny, blk.maxx, blk.maxy};
                    const double lb = aabb_dist(ab, bb);
                    if (lb * lb >= best_d2) continue;
                }
                for (size_t i = blk.start; i < blk.end; ++i) {
                    const size_t j = (i + 1) % n;
                    test_seg(xy[2 * i], xy[2 * i + 1], xy[2 * j], xy[2 * j + 1]);
                }
            }
            if (!closed) {
                test_vertex_vs_box(xy[2 * (n - 1)], xy[2 * (n - 1) + 1]);
            }
        } else {
            const size_t n_seg = closed ? n : (n - 1);
            for (size_t i = 0; i < n_seg; ++i) {
                const size_t j = (i + 1) % n;
                test_seg(xy[2 * i], xy[2 * i + 1], xy[2 * j], xy[2 * j + 1]);
            }
            if (!closed) {
                test_vertex_vs_box(xy[2 * (n - 1)], xy[2 * (n - 1) + 1]);
            }
        }
    };
    for (const auto& poly : gs.polygons) {
        test_ring(poly.exterior, true);
        for (const auto& hole : poly.holes) {
            test_ring(hole, true);
        }
    }
    for (const auto& ls : gs.linestrings) {
        test_ring(ls, false);
    }
    for (const auto& pt : gs.points) {
        test_vertex_vs_box(pt.first, pt.second);
    }
    return std::isfinite(best_d2) ? std::sqrt(best_d2) : best_ub;
}

// Pure-C++ 0-ULP exact GEOS distance between two disjoint IDM projected footprints when the
// closest point is strictly isolated to self's front flat-cap edge vs cand's rear cap / box.
// Returns false on any ambiguity so the caller transparently falls back to full GEOS.
static inline bool try_fast_geos_corridor_dist_exact(
    const CachedSlotCorridor& self_sc,
    const OBB2D& self_box,
    const double* self_aabb,
    const CachedSlotCorridor& cand_sc,
    const double* cand_aabb,
    double& out_dist) noexcept {
    if (!self_sc.has_fp_spec || !cand_sc.has_fp_spec) return false;
    const size_t sn = self_sc.fp_abs_pts.size() / 2;
    const size_t cn = cand_sc.fp_abs_pts.size() / 2;
    if (sn < 2 || cn < 2) return false;
    const double shw = 0.5 * self_sc.fp_w;
    const double chw = 0.5 * cand_sc.fp_w;
    if (!(shw > 0.0) || !(chw > 0.0)) return false;

    // 1. Last non-degenerate segment of self -> exact GEOS OffsetSegmentGenerator end-cap edge e0 = (e0a, e0b)
    const double* spts = self_sc.fp_abs_pts.data();
    size_t s_seg = sn - 2;
    double sax = 0.0, say = 0.0, sbx = 0.0, sby = 0.0, sL = 0.0;
    while (true) {
        sax = spts[2 * s_seg];     say = spts[2 * s_seg + 1];
        sbx = spts[2 * s_seg + 2]; sby = spts[2 * s_seg + 3];
        const double dx = sbx - sax, dy = sby - say;
        sL = std::sqrt(dx * dx + dy * dy);
        if (sL > 1e-9) break;
        if (s_seg == 0) return false;
        --s_seg;
    }
    const double sux = shw * (sbx - sax) / sL;
    const double suy = shw * (sby - say) / sL;
    const double e0ax = sbx - suy, e0ay = sby + sux;
    const double e0bx = sbx + suy, e0by = sby - sux;
    const double s0ax = sax - suy, s0ay = say + sux;
    const double s0bx = sax + suy, s0by = say - sux;
    const double e0_aabb[4] = {
        std::min(e0ax, e0bx), std::min(e0ay, e0by),
        std::max(e0ax, e0bx), std::max(e0ay, e0by)
    };

    // 2. First non-degenerate segment of cand -> exact GEOS start-cap edge e1 = (e1a, e1b) + box_cand corners
    const double* cpts = cand_sc.fp_abs_pts.data();
    size_t c_seg = 0;
    double cax = 0.0, cay = 0.0, cbx = 0.0, cby = 0.0, cL = 0.0;
    while (true) {
        cax = cpts[2 * c_seg];     cay = cpts[2 * c_seg + 1];
        cbx = cpts[2 * c_seg + 2]; cby = cpts[2 * c_seg + 3];
        const double dx = cbx - cax, dy = cby - cay;
        cL = std::sqrt(dx * dx + dy * dy);
        if (cL > 1e-9) break;
        if (c_seg + 2 >= cn) return false;
        ++c_seg;
    }
    const double cux = chw * (cbx - cax) / cL;
    const double cuy = chw * (cby - cay) / cL;
    const double e1ax = cax - cuy, e1ay = cay + cux;
    const double e1bx = cax + cuy, e1by = cay - cux;
    const double c1ax = cbx - cuy, c1ay = cby + cux;
    const double c1bx = cbx + cuy, c1by = cby - cux;

    double bc[8];
    if (!fill_box_corners_algo(cand_sc.fp_px, cand_sc.fp_py, cand_sc.fp_ph, cand_sc.fp_w, cand_sc.fp_l, bc)) {
        return false;
    }

    // 3. Exact GEOS distance between e0 and {e1, bc edges}
    double best_d = std::numeric_limits<double>::infinity();
    bool best_on_cand_int = false;
    const double cand_edges[5][4] = {
        {e1ax, e1ay, e1bx, e1by},
        {bc[0], bc[1], bc[2], bc[3]},
        {bc[2], bc[3], bc[4], bc[5]},
        {bc[4], bc[5], bc[6], bc[7]},
        {bc[6], bc[7], bc[0], bc[1]},
    };
    double r = 0.0;
    for (int e = 0; e < 5; ++e) {
        const double ax = cand_edges[e][0], ay = cand_edges[e][1];
        const double bx = cand_edges[e][2], by = cand_edges[e][3];
        double d = geos_pt_seg_dist_exact(e0ax, e0ay, ax, ay, bx, by, r);
        if (d < best_d) { best_d = d; best_on_cand_int = (r > 0.0 && r < 1.0); }
        d = geos_pt_seg_dist_exact(e0bx, e0by, ax, ay, bx, by, r);
        if (d < best_d) { best_d = d; best_on_cand_int = (r > 0.0 && r < 1.0); }
        d = geos_pt_seg_dist_exact(ax, ay, e0ax, e0ay, e0bx, e0by, r);
        if (d < best_d) { best_d = d; best_on_cand_int = false; }
        d = geos_pt_seg_dist_exact(bx, by, e0ax, e0ay, e0bx, e0by, r);
        if (d < best_d) { best_d = d; best_on_cand_int = false; }
    }
    if (!(best_d > 1e-3) || !std::isfinite(best_d) || best_on_cand_int) {
        return false;
    }

    // 4. Prove strict isolation so NO other segment, box, or miter join can be within guard = best_d + 1e-3!
    const double guard = best_d + 1e-3;
    const double sbox_aabb[4] = {self_box.minx, self_box.miny, self_box.maxx, self_box.maxy};
    if (aabb_dist(sbox_aabb, cand_aabb) <= guard) {
        return false;
    }
    const OBB2D cand_env_obb = make_obb(
        0.5 * (cand_aabb[0] + cand_aabb[2]), 0.5 * (cand_aabb[1] + cand_aabb[3]),
        0.5 * (cand_aabb[2] - cand_aabb[0]), 0.5 * (cand_aabb[3] - cand_aabb[1]),
        1.0, 0.0);
    const double s_ux_u = (sbx - sax) / sL;
    const double s_uy_u = (sby - say) / sL;
    // Tight miter OBB at P_a (start of self's last segment): extends along u_cur by only shw * tan(theta/2) + 1e-3!
    if (s_seg > 0) {
        double prev_ux = s_ux_u, prev_uy = s_uy_u;
        for (size_t k = s_seg; k > 0; --k) {
            const double pdx = spts[2 * k] - spts[2 * (k - 1)];
            const double pdy = spts[2 * k + 1] - spts[2 * (k - 1) + 1];
            const double pL = std::sqrt(pdx * pdx + pdy * pdy);
            if (pL > 1e-9) { prev_ux = pdx / pL; prev_uy = pdy / pL; break; }
        }
        const double cos_a = std::clamp(prev_ux * s_ux_u + prev_uy * s_uy_u, -1.0, 1.0);
        if (cos_a <= 0.1) return false;
        const double tan_half = std::sqrt((1.0 - cos_a) / (1.0 + cos_a));
        const double miter_j = 1.0 / std::sqrt(0.5 * (1.0 + cos_a));
        const OBB2D pa_obb = make_obb(sax, say, shw * tan_half + 1e-3, shw * miter_j + 1e-3, s_ux_u, s_uy_u);
        if (obb_exact_dist_obb(pa_obb, cand_env_obb) <= guard) {
            return false;
        }
    }
    // All earlier segments of self_sc must be strictly farther than guard (tight miter-padded OBBs)
    if (self_sc.has_corr && self_sc.corr.seg_obbs.size() > 1) {
        const double miter_s = compute_polyline_miter_mult(spts, static_cast<Py_ssize_t>(sn));
        const double pad_s = shw * (miter_s - 1.0) + 1e-3;
        const double sox = self_sc.corr.ox, soy = self_sc.corr.oy;
        const size_t n_so = self_sc.corr.seg_obbs.size();
        for (size_t j = 0; j + 1 < n_so; ++j) {
            const auto& so = self_sc.corr.seg_obbs[j];
            const double sa[4] = {
                so.minx + sox - pad_s, so.miny + soy - pad_s,
                so.maxx + sox + pad_s, so.maxy + soy + pad_s
            };
            if (aabb_dist(sa, cand_aabb) <= guard) {
                const OBB2D so_abs = make_obb(so.cx + sox, so.cy + soy, so.hx + pad_s, so.hy + pad_s, so.ux, so.uy);
                if (obb_exact_dist_obb(so_abs, cand_env_obb) <= guard) return false;
            }
        }
    }
    // Check self's last segment side edges cannot beat e0 at any interior point
    const double s_sides[2][4] = {
        {s0ax, s0ay, e0ax, e0ay},
        {s0bx, s0by, e0bx, e0by},
    };
    for (int s = 0; s < 2; ++s) {
        for (int e = 0; e < 5; ++e) {
            const double ax = cand_edges[e][0], ay = cand_edges[e][1];
            const double bx = cand_edges[e][2], by = cand_edges[e][3];
            double d = geos_pt_seg_dist_exact(ax, ay, s_sides[s][0], s_sides[s][1], s_sides[s][2], s_sides[s][3], r);
            if (d <= best_d + 1e-6 && r < 1.0 - 1e-9) return false;
            d = geos_pt_seg_dist_exact(bx, by, s_sides[s][0], s_sides[s][1], s_sides[s][2], s_sides[s][3], r);
            if (d <= best_d + 1e-6 && r < 1.0 - 1e-9) return false;
        }
    }

    const OBB2D e0_obb = make_obb(sbx, sby, 1e-6, shw, s_ux_u, s_uy_u);
    const double c_ux_u = (cbx - cax) / cL;
    const double c_uy_u = (cby - cay) / cL;
    // Tight miter OBB at Q_b (end of cand's first segment)
    if (c_seg + 2 < cn) {
        double next_ux = c_ux_u, next_uy = c_uy_u;
        for (size_t k = c_seg + 1; k + 1 < cn; ++k) {
            const double ndx = cpts[2 * (k + 1)] - cpts[2 * k];
            const double ndy = cpts[2 * (k + 1) + 1] - cpts[2 * k + 1];
            const double nL = std::sqrt(ndx * ndx + ndy * ndy);
            if (nL > 1e-9) { next_ux = ndx / nL; next_uy = ndy / nL; break; }
        }
        const double cos_a = std::clamp(c_ux_u * next_ux + c_uy_u * next_uy, -1.0, 1.0);
        if (cos_a <= 0.1) return false;
        const double tan_half = std::sqrt((1.0 - cos_a) / (1.0 + cos_a));
        const double miter_j = 1.0 / std::sqrt(0.5 * (1.0 + cos_a));
        const OBB2D qb_obb = make_obb(cbx, cby, chw * tan_half + 1e-3, chw * miter_j + 1e-3, c_ux_u, c_uy_u);
        if (obb_exact_dist_obb(qb_obb, e0_obb) <= guard) {
            return false;
        }
    }
    // All later segments of cand_sc must be strictly farther than guard
    if (cand_sc.has_corr && cand_sc.corr.seg_obbs.size() > 1) {
        const double miter_c = compute_polyline_miter_mult(cpts, static_cast<Py_ssize_t>(cn));
        const double pad_c = chw * (miter_c - 1.0) + 1e-3;
        const double cox = cand_sc.corr.ox, coy = cand_sc.corr.oy;
        const size_t n_co = cand_sc.corr.seg_obbs.size();
        for (size_t j = 1; j < n_co; ++j) {
            const auto& so = cand_sc.corr.seg_obbs[j];
            const double ca[4] = {
                so.minx + cox - pad_c, so.miny + coy - pad_c,
                so.maxx + cox + pad_c, so.maxy + coy + pad_c
            };
            if (aabb_dist(ca, e0_aabb) <= guard) {
                const OBB2D so_abs = make_obb(so.cx + cox, so.cy + coy, so.hx + pad_c, so.hy + pad_c, so.ux, so.uy);
                if (obb_exact_dist_obb(so_abs, e0_obb) <= guard) return false;
            }
        }
    }
    // Check cand's first segment side edges cannot beat {e1, bc} at any interior point
    const double c_sides[2][4] = {
        {e1ax, e1ay, c1ax, c1ay},
        {e1bx, e1by, c1bx, c1by},
    };
    for (int s = 0; s < 2; ++s) {
        double d = geos_pt_seg_dist_exact(e0ax, e0ay, c_sides[s][0], c_sides[s][1], c_sides[s][2], c_sides[s][3], r);
        if (d <= best_d + 1e-6 && r > 1e-9) return false;
        d = geos_pt_seg_dist_exact(e0bx, e0by, c_sides[s][0], c_sides[s][1], c_sides[s][2], c_sides[s][3], r);
        if (d <= best_d + 1e-6 && r > 1e-9) return false;
    }

    (void)self_aabb;
    out_dist = best_d;
    return true;
}

// Lightweight 4-corner AABB polygon for GEOS STRtree envelope queries (100 ns vs 44,000 ns buffer+union).
static inline void* make_aabb_geos(void* ctx, const double b[4]) noexcept {
    void* cs = g_geos.cs_create(ctx, 5, 2);
    if (!cs) return nullptr;
    g_geos.cs_set_xy(ctx, cs, 0, b[0], b[1]);
    g_geos.cs_set_xy(ctx, cs, 1, b[2], b[1]);
    g_geos.cs_set_xy(ctx, cs, 2, b[2], b[3]);
    g_geos.cs_set_xy(ctx, cs, 3, b[0], b[3]);
    g_geos.cs_set_xy(ctx, cs, 4, b[0], b[1]);
    void* lr = g_geos.create_linearring(ctx, cs);
    if (!lr) return nullptr;
    return g_geos.create_polygon(ctx, lr, nullptr, 0);
}

struct ZeroTieItem {
    Py_ssize_t orig_pos{0};
    Py_ssize_t slot_idx{0};
    int64_t oseq{0};
    bool is_zero{false};
};

static int strtree_zero_tie_dist_cb(const void* a, const void* b, double* dist, void* /*userdata*/) noexcept {
    const auto* ia = static_cast<const ZeroTieItem*>(a);
    const auto* ib = static_cast<const ZeroTieItem*>(b);
    // One of (ia, ib) is the query sentinel (orig_pos == -1); return 0.0 for proven-zero hits, 1.0 otherwise.
    const auto* cand = (ia->orig_pos >= 0) ? ia : ib;
    *dist = cand->is_zero ? 0.0 : 1.0;
    return 1;
}

// Fast 0-ULP GEOS STRtree tie-break when best_d == 0.0 using exact envelopes (zero GEOSBuffer/UnaryUnion!).
// Returns winning index into `confirmed`, or -1 if envelopes are too close and full GEOS fallback is needed.
static inline Py_ssize_t try_resolve_zero_tie_aabb(
    void* ctx,
    const double self_env[4],
    const std::vector<ConfirmedHit>& confirmed,
    const std::vector<uint8_t>& confirmed_zero,
    const double* b_arr,
    const uint8_t* k_arr,
    const double* cx_arr,
    const double* cy_arr,
    const double* ux_arr,
    const double* uy_arr,
    const double* ehw_arr,
    const ExactCorridorCache* corr_cache,
    const int64_t* order_seq) noexcept {
    const size_t n = confirmed.size();
    if (n <= 1) return 0;

    auto get_slot_env = [&](Py_ssize_t sidx, double out[4]) noexcept -> bool {
        if (k_arr[sidx] == 1 && corr_cache != nullptr && static_cast<size_t>(sidx) < corr_cache->slots.size()) {
            const auto& sc = corr_cache->slots[static_cast<size_t>(sidx)];
            if (sc.valid && sc.has_fp_env &&
                sc.stamp == make_slot_stamp(sidx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr)) {
                out[0] = sc.fp_env[0]; out[1] = sc.fp_env[1];
                out[2] = sc.fp_env[2]; out[3] = sc.fp_env[3];
                return true;
            }
            return false;
        }
        if (k_arr[sidx] == 0) {
            const double* eb = b_arr + 4 * sidx;
            out[0] = eb[0]; out[1] = eb[1]; out[2] = eb[2]; out[3] = eb[3];
            return true;
        }
        return false;
    };

    thread_local std::vector<std::array<double, 4>> tl_envs;
    tl_envs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (!get_slot_env(confirmed[i].slot_idx, tl_envs[i].data())) {
            return -1;
        }
    }

    // For n <= 10 (single GEOS STRtree leaf node): STRtree sorts the single vertical slice by y_center!
    if (n <= 10) {
        double min_yc = std::numeric_limits<double>::infinity();
        double second_yc = std::numeric_limits<double>::infinity();
        Py_ssize_t win = -1;
        for (size_t i = 0; i < n; ++i) {
            if (!confirmed_zero[i]) continue;
            const double yc = 0.5 * (tl_envs[i][1] + tl_envs[i][3]);
            if (yc < min_yc) {
                second_yc = min_yc;
                min_yc = yc;
                win = static_cast<Py_ssize_t>(i);
            } else if (yc < second_yc) {
                second_yc = yc;
            }
        }
        if (win >= 0 && (second_yc - min_yc) > 1e-9) {
            return win;
        }
        return -1;
    }

    // For n > 10: build lightweight AABB GEOS STRtree directly from exact envelopes (ZERO GEOSBuffer/UnaryUnion!).
    if (!g_geos.strtree_create || !g_geos.strtree_insert || !g_geos.strtree_build ||
        !g_geos.strtree_nearest_generic || !g_geos.strtree_destroy) {
        return -1;
    }

    thread_local std::vector<ZeroTieItem> items;
    items.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const Py_ssize_t sidx = confirmed[i].slot_idx;
        items[i] = ZeroTieItem{
            static_cast<Py_ssize_t>(i),
            sidx,
            order_seq ? order_seq[sidx] : static_cast<int64_t>(sidx),
            confirmed_zero[i] != 0
        };
    }
    std::sort(items.begin(), items.end(), [](const ZeroTieItem& a, const ZeroTieItem& b) noexcept {
        return a.oseq < b.oseq;
    });

    void* tree = g_geos.strtree_create(ctx, 10);
    if (!tree) return -1;
    thread_local std::vector<void*> env_geoms;
    env_geoms.clear();
    env_geoms.reserve(n + 1);
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        void* eg = make_aabb_geos(ctx, tl_envs[static_cast<size_t>(items[i].orig_pos)].data());
        if (!eg) { ok = false; break; }
        env_geoms.push_back(eg);
        g_geos.strtree_insert(ctx, tree, eg, &items[i]);
    }
    void* q_eg = ok ? make_aabb_geos(ctx, self_env) : nullptr;
    if (q_eg) env_geoms.push_back(q_eg);
    Py_ssize_t win = -1;
    if (ok && q_eg && g_geos.strtree_build(ctx, tree)) {
        ZeroTieItem q_item{-1, -1, 0, false};
        const void* best_ptr = g_geos.strtree_nearest_generic(
            ctx, tree, &q_item, q_eg, &strtree_zero_tie_dist_cb, nullptr);
        if (best_ptr) {
            win = static_cast<const ZeroTieItem*>(best_ptr)->orig_pos;
        }
    }
    g_geos.strtree_destroy(ctx, tree);
    for (void* g : env_geoms) g_geos.geom_destroy(ctx, g);
    env_geoms.clear();
    return win;
}

// Resolve exact GEOS STRtree tie-break among confirmed intersecting hits (matching STRTreeOccupancyMap).
static inline Py_ssize_t resolve_geos_strtree_tie(
    void* ctx,
    void* self_g,
    std::vector<ConfirmedHit>& confirmed,
    const int64_t* order_seq) noexcept {
    if (confirmed.empty()) return -1;
    if (confirmed.size() == 1 || !g_geos.strtree_create || !g_geos.strtree_insert ||
        !g_geos.strtree_build || !g_geos.strtree_nearest_generic || !g_geos.strtree_destroy) {
        return 0;
    }
    if (order_seq != nullptr) {
        std::sort(confirmed.begin(), confirmed.end(), [&](const ConfirmedHit& a, const ConfirmedHit& b) noexcept {
            return order_seq[a.slot_idx] < order_seq[b.slot_idx];
        });
    } else {
        std::sort(confirmed.begin(), confirmed.end(), [](const ConfirmedHit& a, const ConfirmedHit& b) noexcept {
            return a.slot_idx < b.slot_idx;
        });
    }
    void* tree = g_geos.strtree_create(ctx, 10);
    if (!tree) return 0;
    for (auto& ch : confirmed) {
        g_geos.strtree_insert(ctx, tree, ch.cand_g, &ch);
    }
    if (!g_geos.strtree_build(ctx, tree)) {
        g_geos.strtree_destroy(ctx, tree);
        return 0;
    }
    ConfirmedHit query_item{};
    query_item.cand_g = self_g;
    const void* best_ptr = g_geos.strtree_nearest_generic(
        ctx, tree, &query_item, self_g, &strtree_confirmed_dist_cb, ctx);
    g_geos.strtree_destroy(ctx, tree);
    if (!best_ptr) return 0;
    const auto* winner = static_cast<const ConfirmedHit*>(best_ptr);
    return static_cast<Py_ssize_t>(winner - confirmed.data());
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
    PyObject* order_seq_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "OdddnOOOOO|O",
            &batch_seq, &ego_spd, &ego_ra_h, &tspan, &occ_n,
            &agents_dict, &cls_tuple, &id_to_slot, &state_tuple, &exact_cache_cap, &order_seq_obj)) {
        return nullptr;
    }
    ScopedBuffer oseq_buf;
    const int64_t* order_seq_ptr = nullptr;
    if (order_seq_obj != nullptr && order_seq_obj != Py_None) {
        if (!oseq_buf.acquire(order_seq_obj)) {
            return nullptr;
        }
        if (oseq_buf.view.ndim == 1 && oseq_buf.view.itemsize == sizeof(int64_t) && oseq_buf.view.shape[0] >= occ_n) {
            order_seq_ptr = static_cast<const int64_t*>(oseq_buf.view.buf);
        }
    }
    if constexpr (!MathExact) {
        ensure_geos_bridge();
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
        if (corr_cache != nullptr && static_cast<size_t>(occ_n) > corr_cache->slots.size()) {
            corr_cache->slots.resize(static_cast<size_t>(occ_n) + 16);
        }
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

    // Pause cyclic GC during tight non-cyclic Agent/OrientedBox/StateSE2/StateVector2D batch allocation
    // to avoid mid-batch Gen-0/1/2 sweeps across live scenario/map objects.
    struct ScopedIdmGcPause {
        bool was_enabled{false};
        ScopedIdmGcPause() noexcept {
#if PY_VERSION_HEX >= 0x030A0000
            was_enabled = (PyGC_IsEnabled() != 0);
            if (was_enabled) {
                (void)PyGC_Disable();
            }
#endif
        }
        ~ScopedIdmGcPause() noexcept {
#if PY_VERSION_HEX >= 0x030A0000
            if (was_enabled) {
                (void)PyGC_Enable();
            }
#endif
        }
    };
    ScopedIdmGcPause gc_pause;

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

        // 1. Corridor nearest query (106-bit ExactCorridor in math_exact; Analytic-Filtered GEOS-Exact 0-ULP in algo_exact)
        const double bp_q = std::clamp(cur_p, path_lo, path_hi);
        ExactCorridorHit hit{};
        if constexpr (MathExact) {
            hit = corridor_query_nearest_path_exact_raw(
                prog, xy, pn, bp_q, 0.5 * width, occ_n, self_idx,
                b_arr, k_arr, cx_arr, cy_arr, hx_arr, hy_arr, ux_arr, uy_arr, ehw_arr,
                polylines_list, ids_list, geoms_list, pre_ptr, corr_cache, lazy_spec_list);
        } else if (g_geos.state == 1) {
            const double q_hw = 0.5 * width;
            CorridorSliceView q_view;
            const bool use_view = (pre_ptr != nullptr && pre_ptr->hw == q_hw &&
                                   q_view.build_tail_flat(*pre_ptr, prog, xy, pn, bp_q, q_hw));
            const bool q_gentle_curve = use_view && slice_view_is_gentle(q_view);
            const bool q_view_geos_unsimplified = use_view && slice_view_geos_unsimplified(q_view);

            thread_local std::vector<double> tl_q_abs;
            Py_ssize_t qm = 0;
            bool has_q_abs = false;
            double miter_mult = 1.0;
            auto ensure_q_abs = [&]() noexcept {
                if (!has_q_abs) {
                    slice_path_up_to_deboor_abs_tl(prog, xy, pn, bp_q, tl_q_abs, qm);
                    miter_mult = compute_polyline_miter_mult(tl_q_abs.data(), qm);
                    has_q_abs = true;
                }
            };
            double qa_minx = 0.0, qa_miny = 0.0, qa_maxx = 0.0, qa_maxy = 0.0;
            if (use_view) {
                const double q_pad_g = (q_gentle_curve && q_view_geos_unsimplified) ? 0.05 : (q_hw * 1.5 + 0.05);
                qa_minx = q_view.minx - q_pad_g;
                qa_miny = q_view.miny - q_pad_g;
                qa_maxx = q_view.maxx + q_pad_g;
                qa_maxy = q_view.maxy + q_pad_g;
            } else {
                ensure_q_abs();
                const double* q_pts = tl_q_abs.data();
                const double q_pad = q_hw * miter_mult + 0.05;
                qa_minx = q_pts[0]; qa_maxx = q_pts[0]; qa_miny = q_pts[1]; qa_maxy = q_pts[1];
                for (Py_ssize_t j = 1; j < qm; ++j) {
                    const double qx = q_pts[2 * j], qy = q_pts[2 * j + 1];
                    if (qx < qa_minx) qa_minx = qx;
                    if (qx > qa_maxx) qa_maxx = qx;
                    if (qy < qa_miny) qa_miny = qy;
                    if (qy > qa_maxy) qa_maxy = qy;
                }
                qa_minx -= q_pad; qa_miny -= q_pad; qa_maxx += q_pad; qa_maxy += q_pad;
            }

            const double* self_aabb = b_arr + 4 * self_idx;
            struct AlgoCand { double d_lb; int64_t oseq; Py_ssize_t idx; };
            thread_local std::vector<AlgoCand> algo_cands;
            algo_cands.clear();
            for (Py_ssize_t i = 0; i < occ_n; ++i) {
                if (i == self_idx) continue;
                const double* eb = b_arr + 4 * i;
                if (eb[2] < qa_minx || eb[0] > qa_maxx || eb[3] < qa_miny || eb[1] > qa_maxy) [[likely]] {
                    continue;
                }
                const double raw_d = aabb_dist(self_aabb, eb);
                const double d_lb = raw_d > 1e-3 ? (raw_d - 1e-3) : 0.0;
                algo_cands.push_back(AlgoCand{d_lb, order_seq_ptr ? order_seq_ptr[i] : static_cast<int64_t>(i), i});
            }

            if (!algo_cands.empty()) {
                if (algo_cands.size() > 1) {
                    std::ranges::sort(algo_cands, [](const AlgoCand& a, const AlgoCand& b) noexcept {
                        if (a.d_lb != b.d_lb) return a.d_lb < b.d_lb;
                        return a.oseq < b.oseq;
                    });
                }
                const double q_hw_in = (q_hw > 2e-4) ? (q_hw - 1e-4) : 0.0;

                // Lazy shrunk flat-cap segment OBBs (only built if GEOS fallback path is entered AND flat endcaps are safe)
                thread_local std::vector<OBB2D> tl_flat_seg_in;
                bool built_flat_in = false;
                bool q_flat_endcap_safe = false;
                auto ensure_flat_in = [&]() noexcept {
                    if (built_flat_in) return;
                    built_flat_in = true;
                    ensure_q_abs();
                    tl_flat_seg_in.clear();
                    const double* q_pts = tl_q_abs.data();
                    q_flat_endcap_safe = polyline_endcap_safe(q_pts, qm, q_hw);
                    if (q_flat_endcap_safe && q_hw_in > 0.0 && qm >= 2) {
                        tl_flat_seg_in.reserve(static_cast<size_t>(qm - 1));
                        for (Py_ssize_t j = 0; j < qm - 1; ++j) {
                            const double ax = q_pts[2 * j], ay = q_pts[2 * j + 1];
                            const double bx = q_pts[2 * j + 2], by = q_pts[2 * j + 3];
                            const double sdx = bx - ax, sdy = by - ay;
                            const double slen = std::hypot(sdx, sdy);
                            if (slen <= 4e-4) continue;
                            tl_flat_seg_in.push_back(make_obb(
                                0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * slen - 1e-4, q_hw_in, sdx / slen, sdy / slen));
                        }
                    }
                };
                auto obb_definite_in_flat = [&](const OBB2D& inner_obb) noexcept -> bool {
                    ensure_flat_in();
                    if (!q_flat_endcap_safe) return false;
                    for (const auto& seg_in : tl_flat_seg_in) {
                        if (seg_in.maxx < inner_obb.minx || seg_in.minx > inner_obb.maxx ||
                            seg_in.maxy < inner_obb.miny || seg_in.miny > inner_obb.maxy) [[likely]] {
                            continue;
                        }
                        if (obb_intersects_obb_slack(seg_in, inner_obb, -1e-6)) return true;
                    }
                    return false;
                };

                // Helper: resolve raw GEOS geometry for a slot purely in C++ via CachedSlotCorridor::geos_fp
                // (ZERO Python agent.projected_footprint calls!), falling back to materialize_slot_geos when needed.
                void* ctx = g_geos.py_init_ctx();
                auto resolve_slot_geos_fast = [&](Py_ssize_t sidx, PyObject*& out_py, void*& out_g) noexcept -> bool {
                    out_py = nullptr;
                    out_g = nullptr;
                    PyObject* existing_py = PyList_GET_ITEM(geoms_list, sidx);
                    if (existing_py != Py_None) {
                        out_py = existing_py;
                        return g_geos.py_get_geom(existing_py, &out_g) && out_g != nullptr;
                    }
                    if (corr_cache != nullptr && static_cast<size_t>(sidx) < corr_cache->slots.size()) {
                        auto& sc = corr_cache->slots[static_cast<size_t>(sidx)];
                        if (sc.valid && sc.has_fp_spec &&
                            sc.stamp == make_slot_stamp(sidx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr)) {
                            if (sc.geos_fp == nullptr && sc.fp_abs_pts.size() >= 4) {
                                sc.geos_fp = make_idm_footprint_geos(
                                    ctx, sc.fp_abs_pts.data(), static_cast<Py_ssize_t>(sc.fp_abs_pts.size() / 2),
                                    0.5 * sc.fp_w, sc.fp_px, sc.fp_py, sc.fp_ph, sc.fp_w, sc.fp_l, 2, false);
                            }
                            if (sc.geos_fp != nullptr) {
                                out_g = sc.geos_fp;
                                return true;
                            }
                        }
                    }
                    out_py = materialize_slot_geos(
                        ctx, sidx, ids_list, geoms_list, lazy_spec_list, geom_map_dict, total_lazy_delta, false);
                    if (!out_py) return false;
                    return g_geos.py_get_geom(out_py, &out_g) && out_g != nullptr;
                };

                // Self shrunk inner box & corridor for zero-GEOS d == 0.0 overlap proof
                const double s_hx = hx_arr[self_idx], s_hy = hy_arr[self_idx];
                const bool self_has_in = (k_arr[self_idx] <= 1 && s_hx > 2e-4 && s_hy > 2e-4);
                const OBB2D self_box_full = make_obb(cx_arr[self_idx], cy_arr[self_idx], s_hx, s_hy, ux_arr[self_idx], uy_arr[self_idx]);
                const OBB2D self_box_in = self_has_in
                    ? make_obb(cx_arr[self_idx], cy_arr[self_idx], s_hx - 1e-4, s_hy - 1e-4, ux_arr[self_idx], uy_arr[self_idx])
                    : OBB2D{};
                const ExactCorridor* self_corr_p = nullptr;
                const CachedSlotCorridor* self_sc_ptr = nullptr;
                thread_local ExactCorridor self_corr_tmp;
                if (k_arr[self_idx] == 1) {
                    self_corr_p = resolve_slot_corridor(
                        self_idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                        polylines_list, corr_cache, self_corr_tmp, lazy_spec_list);
                    if (corr_cache != nullptr && static_cast<size_t>(self_idx) < corr_cache->slots.size()) {
                        const auto& sc = corr_cache->slots[static_cast<size_t>(self_idx)];
                        if (sc.valid && sc.has_fp_spec &&
                            sc.stamp == make_slot_stamp(self_idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr)) {
                            self_sc_ptr = &sc;
                        }
                    }
                }

                const bool self_corr_endcap_safe = (self_corr_p == nullptr) || corridor_endcap_safe(*self_corr_p);
                const bool q_view_endcap_safe = use_view && slice_view_endcap_safe(q_view);

                // Helper: prove strict interior overlap between self_fp and cand_fp (implies GEOSDistance == 0.0).
                // Note: ExactCorridor::seg_obbs are stored relative to (corr->ox, corr->oy), and are only
                // guaranteed subsets of the flat-capped GEOS buffer when corridor_endcap_safe() holds!
                auto prove_strict_overlap_zero = [&](Py_ssize_t idx, const OBB2D& cand_box_in, const ExactCorridor* cand_cptr, bool cand_corr_endcap_safe) noexcept -> bool {
                    if (self_has_in && obb_intersects_obb_slack(self_box_in, cand_box_in, -1e-6)) {
                        return true;
                    }
                    if (self_corr_p != nullptr && self_corr_endcap_safe && !self_corr_p->seg_obbs.empty()) {
                        const double sox = self_corr_p->ox, soy = self_corr_p->oy;
                        for (const auto& so : self_corr_p->seg_obbs) {
                            if (so.hx > 2e-4 && so.hy > 2e-4) {
                                const OBB2D so_in = make_obb(so.cx + sox, so.cy + soy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                                if (obb_intersects_obb_slack(so_in, cand_box_in, -1e-6)) return true;
                            }
                        }
                    }
                    if (self_has_in && cand_cptr != nullptr && cand_corr_endcap_safe && !cand_cptr->seg_obbs.empty()) {
                        const double cox = cand_cptr->ox, coy = cand_cptr->oy;
                        for (const auto& so : cand_cptr->seg_obbs) {
                            if (so.hx > 2e-4 && so.hy > 2e-4) {
                                const OBB2D so_in = make_obb(so.cx + cox, so.cy + coy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                                if (obb_intersects_obb_slack(so_in, self_box_in, -1e-6)) return true;
                            }
                        }
                    }
                    if (self_corr_p != nullptr && self_corr_endcap_safe &&
                        cand_cptr != nullptr && cand_corr_endcap_safe &&
                        !self_corr_p->seg_obbs.empty() && !cand_cptr->seg_obbs.empty()) {
                        const double sox = self_corr_p->ox, soy = self_corr_p->oy;
                        const double cox = cand_cptr->ox, coy = cand_cptr->oy;
                        for (const auto& sa : self_corr_p->seg_obbs) {
                            if (sa.hx <= 2e-4 || sa.hy <= 2e-4) continue;
                            const OBB2D sa_in = make_obb(sa.cx + sox, sa.cy + soy, sa.hx - 1e-4, sa.hy - 1e-4, sa.ux, sa.uy);
                            for (const auto& sb : cand_cptr->seg_obbs) {
                                if (sb.hx <= 2e-4 || sb.hy <= 2e-4) continue;
                                if (sb.maxx + cox < sa_in.minx || sb.minx + cox > sa_in.maxx ||
                                    sb.maxy + coy < sa_in.miny || sb.miny + coy > sa_in.maxy) continue;
                                const OBB2D sb_in = make_obb(sb.cx + cox, sb.cy + coy, sb.hx - 1e-4, sb.hy - 1e-4, sb.ux, sb.uy);
                                if (obb_intersects_obb_slack(sa_in, sb_in, -1e-6)) return true;
                            }
                        }
                    }
                    (void)idx;
                    return false;
                };

                void* q_buf_g = nullptr;
                void* self_g = nullptr;
                PyObject* self_py = nullptr;
                double best_d = std::numeric_limits<double>::infinity();
                bool has_hit = false;
                bool has_tie = false;
                Py_ssize_t best_idx_g = -1;
                PyObject* best_gid_g = nullptr;
                void* best_cand_g = nullptr;
                thread_local std::vector<ConfirmedHit> confirmed;
                thread_local std::vector<uint8_t> confirmed_zero;
                confirmed.clear();
                confirmed_zero.clear();
                thread_local ExactCorridor cand_corr_tmp;
                thread_local ExactGeomSet cand_gs_tmp;
                const bool self_local_gentle = q_gentle_curve ||
                    (use_view && slice_view_local_gentle(q_view, self_aabb[0], self_aabb[1], self_aabb[2], self_aabb[3], 1e-3));

                auto cleanup_geos_q = [&]() noexcept {
                    if (q_buf_g) {
                        g_geos.geom_destroy(ctx, q_buf_g);
                        q_buf_g = nullptr;
                    }
                };

                const size_t n_ac = algo_cands.size();
                for (size_t ci = 0; ci < n_ac; ++ci) {
                    const auto& c = algo_cands[ci];
                    if (has_hit && !has_tie && c.d_lb > best_d) {
                        break;
                    }
                    const Py_ssize_t idx = c.idx;
                    PyObject* gid = PyList_GET_ITEM(ids_list, idx);
                    const int in_tok = PyUnicode_Contains(token_obj, gid);
                    if (in_tok < 0) {
                        cleanup_geos_q();
                        Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                        return nullptr;
                    }
                    if (in_tok) continue;

                    const uint8_t kind = k_arr[idx];
                    const double* cb = b_arr + 4 * idx;
                    const bool local_gentle = q_gentle_curve ||
                        (use_view && slice_view_local_gentle(q_view, cb[0], cb[1], cb[2], cb[3], 1e-3));

                    // Pure-C++ float64 analytic fast path for boxes & near-straight corridors (ZERO GEOS!).
                    // Curved corridors (cos < 0.9999) fall through to exact GEOS so quad_segs=16 round-join
                    // chord discretization matches upstream Shapely/GEOS identically.
                    const bool self_corr_straight =
                        (k_arr[self_idx] == 0) || (self_corr_p != nullptr && self_corr_endcap_safe && corridor_is_straight(*self_corr_p));
                    if (local_gentle && self_local_gentle && q_view_endcap_safe && (kind == 0 || kind == 1) && self_corr_straight) [[likely]] {
                        const ExactCorridor* cand_cptr_a = nullptr;
                        if (kind == 1) {
                            cand_cptr_a = resolve_slot_corridor(
                                idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                                polylines_list, corr_cache, cand_corr_tmp, lazy_spec_list);
                        }
                        if (kind == 0 || (cand_cptr_a != nullptr && corridor_is_straight(*cand_cptr_a) && corridor_endcap_safe(*cand_cptr_a))) [[likely]] {
                            const OBB2D cand_box_full = make_obb(
                                cx_arr[idx], cy_arr[idx], hx_arr[idx], hy_arr[idx], ux_arr[idx], uy_arr[idx]);
                            const bool q_hits =
                                slice_view_intersects_obb(q_view, cand_box_full) ||
                                (cand_cptr_a != nullptr && slice_view_intersects_corridor(q_view, *cand_cptr_a));
                            if (!q_hits) continue;

                            if (has_hit && has_tie && best_d == 0.0 && c.d_lb > 0.0) {
                                confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                                confirmed_zero.push_back(0);
                                continue;
                            }

                            const double d_ub = (has_hit && !has_tie)
                                ? next_ub(best_d)
                                : std::numeric_limits<double>::infinity();
                            double d_anal = obb_exact_dist_obb(self_box_full, cand_box_full);
                            if (d_anal > 0.0 && kind == 0 && k_arr[self_idx] == 0) {
                                // Use 0-ULP GEOS-identical float64 corner-box distance for disjoint box-vs-box!
                                double sc[8], cc[8];
                                if (fill_box_corners_algo(
                                        cx_arr[self_idx], cy_arr[self_idx], std::atan2(uy_arr[self_idx], ux_arr[self_idx]),
                                        2.0 * hy_arr[self_idx], 2.0 * hx_arr[self_idx], sc) &&
                                    fill_box_corners_algo(
                                        cx_arr[idx], cy_arr[idx], std::atan2(uy_arr[idx], ux_arr[idx]),
                                        2.0 * hy_arr[idx], 2.0 * hx_arr[idx], cc)) {
                                    d_anal = geos_box_box_dist_exact(sc, cc);
                                }
                            }
                            if (d_anal > 0.0) {
                                const double ub1 = std::min(d_ub, d_anal);
                                if (self_corr_p != nullptr) {
                                    const double d2 = corridor_exact_dist_obb(*self_corr_p, cand_box_full, ub1);
                                    if (d2 < d_anal) d_anal = d2;
                                }
                                if (d_anal > 0.0 && cand_cptr_a != nullptr) {
                                    const double ub2 = std::min(d_ub, d_anal);
                                    const double d3 = corridor_exact_dist_obb(*cand_cptr_a, self_box_full, ub2);
                                    if (d3 < d_anal) d_anal = d3;
                                    if (d_anal > 0.0 && self_corr_p != nullptr) {
                                        const double ub3 = std::min(d_ub, d_anal);
                                        const double d4 = corridor_exact_dist_corridor(*self_corr_p, *cand_cptr_a, ub3);
                                        if (d4 < d_anal) d_anal = d4;
                                    }
                                }
                            }
                            if (d_anal == 0.0 && !has_hit) {
                                bool tie_possible = false;
                                for (size_t cj = ci + 1; cj < n_ac && algo_cands[cj].d_lb <= 0.0; ++cj) {
                                    const Py_ssize_t jidx = algo_cands[cj].idx;
                                    PyObject* jgid = PyList_GET_ITEM(ids_list, jidx);
                                    if (PyUnicode_Contains(token_obj, jgid) != 0) continue;
                                    const uint8_t jkind = k_arr[jidx];
                                    const double* jcb = b_arr + 4 * jidx;
                                    const bool j_gentle = q_gentle_curve ||
                                        slice_view_local_gentle(q_view, jcb[0], jcb[1], jcb[2], jcb[3], 1e-3);
                                    if (j_gentle && (jkind == 0 || jkind == 1)) {
                                        const OBB2D jbox = make_obb(
                                            cx_arr[jidx], cy_arr[jidx], hx_arr[jidx], hy_arr[jidx],
                                            ux_arr[jidx], uy_arr[jidx]);
                                        bool jhit = slice_view_intersects_obb(q_view, jbox);
                                        if (!jhit && jkind == 1) {
                                            thread_local ExactCorridor jcorr_tmp;
                                            const ExactCorridor* jcptr = resolve_slot_corridor(
                                                jidx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                                                polylines_list, corr_cache, jcorr_tmp, lazy_spec_list);
                                            jhit = (jcptr != nullptr && corridor_geos_unsimplified(*jcptr))
                                                ? slice_view_intersects_corridor(q_view, *jcptr)
                                                : true;
                                        }
                                        if (!jhit) continue;
                                    }
                                    tie_possible = true;
                                    break;
                                }
                                if (!tie_possible) {
                                    best_d = 0.0;
                                    best_idx_g = idx;
                                    best_gid_g = gid;
                                    best_cand_g = nullptr;
                                    has_hit = true;
                                    has_tie = false;
                                    break;
                                }
                            }
                            confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                            confirmed_zero.push_back(d_anal == 0.0 ? 1 : 0);
                            if (!has_hit || d_anal < best_d) {
                                best_d = d_anal;
                                best_idx_g = idx;
                                best_gid_g = gid;
                                best_cand_g = nullptr;
                                has_hit = true;
                                has_tie = false;
                            } else if (d_anal == best_d) {
                                has_tie = true;
                            }
                            continue;
                        }
                    }

                    // Analytic pre-rejection & locally-gentle fast path for stop-line polygons (kind == 2) BEFORE GEOS!
                    if (kind == 2 && use_view) {
                        const ExactGeomSet* cand_gs_p = resolve_slot_geomset(
                            idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                            geoms_list, lazy_spec_list, corr_cache, cand_gs_tmp);
                        if (cand_gs_p != nullptr) {
                            const bool q_hits = geomset_intersects_slice_view(*cand_gs_p, q_view);
                            if (!q_hits) {
                                if (q_view_geos_unsimplified &&
                                    (local_gentle || geomset_dist_slice_view(*cand_gs_p, q_view, 1e-4) >= 1e-4)) {
                                    continue;
                                }
                            } else if (local_gentle && self_local_gentle && q_view_endcap_safe &&
                                       (k_arr[self_idx] == 0 || (self_corr_p != nullptr && self_corr_endcap_safe))) {
                                if (has_hit && has_tie && best_d == 0.0 && c.d_lb > 0.0) {
                                    confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                                    confirmed_zero.push_back(0);
                                    continue;
                                }
                                const double d_ub = (has_hit && !has_tie)
                                    ? next_ub(best_d)
                                    : std::numeric_limits<double>::infinity();
                                double d_anal = geomset_dist_obb(*cand_gs_p, self_box_full, d_ub);
                                if (d_anal > 0.0 && self_corr_p != nullptr) {
                                    const double ub1 = std::min(d_ub, d_anal);
                                    const double d2 = geomset_dist_corridor(*cand_gs_p, *self_corr_p, ub1);
                                    if (d2 < d_anal) d_anal = d2;
                                }
                                if (d_anal > 1e-4 && !(has_hit && std::fabs(d_anal - best_d) <= 1e-4)) {
                                    confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                                    confirmed_zero.push_back(0);
                                    if (!has_hit || d_anal < best_d) {
                                        best_d = d_anal;
                                        best_idx_g = idx;
                                        best_gid_g = gid;
                                        best_cand_g = nullptr;
                                        has_hit = true;
                                        has_tie = false;
                                    } else if (d_anal == best_d) {
                                        has_tie = true;
                                    }
                                    continue;
                                }
                            }
                        }
                    }

                    ensure_q_abs();
                    const double* q_pts = tl_q_abs.data();
                    const double pad_extra = q_hw * (miter_mult - 1.0) + 1e-4;
                    int fast_inter = -1;  // -1=unknown, 0=definite-OUT, 1=definite-IN
                    const ExactCorridor* cand_cptr = nullptr;
                    bool cand_corr_endcap_safe = true;
                    OBB2D box_in{};
                    bool has_in = false;
                    if (kind == 0 || kind == 1) {
                        const double hxi = hx_arr[idx], hyi = hy_arr[idx];
                        has_in = (hxi > 2e-4 && hyi > 2e-4);
                        if (has_in) {
                            box_in = make_obb(cx_arr[idx], cy_arr[idx], hxi - 1e-4, hyi - 1e-4, ux_arr[idx], uy_arr[idx]);
                            if (obb_definite_in_flat(box_in)) {
                                fast_inter = 1;
                            }
                        }
                        if (kind == 1) {
                            cand_cptr = resolve_slot_corridor(
                                idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                                polylines_list, corr_cache, cand_corr_tmp, lazy_spec_list);
                            cand_corr_endcap_safe = (cand_cptr != nullptr) && corridor_endcap_safe(*cand_cptr);
                            if (fast_inter < 0 && cand_cptr != nullptr && cand_corr_endcap_safe) {
                                const double cox = cand_cptr->ox, coy = cand_cptr->oy;
                                for (const auto& so : cand_cptr->seg_obbs) {
                                    if (so.hx > 2e-4 && so.hy > 2e-4) {
                                        const OBB2D so_in = make_obb(so.cx + cox, so.cy + coy, so.hx - 1e-4, so.hy - 1e-4, so.ux, so.uy);
                                        if (obb_definite_in_flat(so_in)) {
                                            fast_inter = 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (fast_inter < 0 && use_view && q_view_geos_unsimplified &&
                            (kind == 0 || (cand_cptr != nullptr && corridor_geos_unsimplified(*cand_cptr)))) {
                            const OBB2D box_out = make_obb(cx_arr[idx], cy_arr[idx], hxi + pad_extra, hyi + pad_extra, ux_arr[idx], uy_arr[idx]);
                            bool near_hit = slice_view_intersects_obb(q_view, box_out);
                            if (!near_hit && kind == 1) {
                                if (cand_cptr != nullptr) {
                                    near_hit = slice_view_intersects_corridor(q_view, *cand_cptr);
                                    if (!near_hit) {
                                        const double tol_cc = pad_extra + 0.02;
                                        const double cox = cand_cptr->ox, coy = cand_cptr->oy;
                                        for (const auto& so : cand_cptr->seg_obbs) {
                                            const OBB2D so_inf = make_obb(so.cx + cox, so.cy + coy, so.hx + tol_cc, so.hy + tol_cc, so.ux, so.uy);
                                            if (slice_view_intersects_obb(q_view, so_inf)) {
                                                near_hit = true;
                                                break;
                                            }
                                        }
                                    }
                                } else {
                                    near_hit = true;
                                }
                            }
                            if (!near_hit) {
                                fast_inter = 0;
                            }
                        }
                    }
                    if (fast_inter == 0) continue;

                    // ZERO-GEOS fast path when strictly overlapping (d == 0.0)!
                    if (fast_inter == 1 && has_in && (!has_hit || best_d == 0.0) &&
                        prove_strict_overlap_zero(idx, box_in, cand_cptr, cand_corr_endcap_safe)) {
                        if (!has_hit) {
                            bool tie_possible = false;
                            for (size_t cj = ci + 1; cj < n_ac && algo_cands[cj].d_lb <= 0.0; ++cj) {
                                const Py_ssize_t jidx = algo_cands[cj].idx;
                                PyObject* jgid = PyList_GET_ITEM(ids_list, jidx);
                                if (PyUnicode_Contains(token_obj, jgid) != 0) continue;
                                const uint8_t jkind = k_arr[jidx];
                                if ((jkind == 0 || jkind == 1) && use_view) {
                                    const OBB2D jbox_out = make_obb(
                                        cx_arr[jidx], cy_arr[jidx], hx_arr[jidx] + pad_extra, hy_arr[jidx] + pad_extra,
                                        ux_arr[jidx], uy_arr[jidx]);
                                    bool jnear = slice_view_intersects_obb(q_view, jbox_out);
                                    if (!jnear && jkind == 1) {
                                        thread_local ExactCorridor jcorr_tmp;
                                        const ExactCorridor* jcptr = resolve_slot_corridor(
                                            jidx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                                            polylines_list, corr_cache, jcorr_tmp, lazy_spec_list);
                                        if (jcptr != nullptr) {
                                            jnear = slice_view_intersects_corridor(q_view, *jcptr);
                                            if (!jnear) {
                                                const double tol_cc = pad_extra + 0.02;
                                                const double jox = jcptr->ox, joy = jcptr->oy;
                                                for (const auto& so : jcptr->seg_obbs) {
                                                    const OBB2D so_inf = make_obb(so.cx + jox, so.cy + joy, so.hx + tol_cc, so.hy + tol_cc, so.ux, so.uy);
                                                    if (slice_view_intersects_obb(q_view, so_inf)) { jnear = true; break; }
                                                }
                                            }
                                        } else {
                                            jnear = true;
                                        }
                                    }
                                    if (!jnear) continue;
                                }
                                tie_possible = true;
                                break;
                            }
                            if (!tie_possible) {
                                best_d = 0.0;
                                best_idx_g = idx;
                                best_gid_g = gid;
                                best_cand_g = nullptr;
                                has_hit = true;
                                has_tie = false;
                                break;
                            }
                        }
                        confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                        confirmed_zero.push_back(1);
                        if (!has_hit) {
                            best_d = 0.0;
                            best_idx_g = idx;
                            best_gid_g = gid;
                            best_cand_g = nullptr;
                            has_hit = true;
                            has_tie = false;
                        } else {
                            has_tie = true;
                        }
                        continue;
                    }

                    // When already tied at d == 0.0 and c.d_lb > 0.0, this candidate CANNOT tie d == 0.0!
                    // Only record its membership in `confirmed` (ZERO GEOS when fast_inter == 1!).
                    if (has_hit && has_tie && best_d == 0.0 && c.d_lb > 0.0) {
                        if (fast_inter == 1) {
                            confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                            confirmed_zero.push_back(0);
                            continue;
                        }
                        PyObject* cand_py_t = nullptr;
                        void* cand_g_t = nullptr;
                        if (!resolve_slot_geos_fast(idx, cand_py_t, cand_g_t)) {
                            cleanup_geos_q();
                            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
                            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                            return nullptr;
                        }
                        if (!q_buf_g) {
                            q_buf_g = make_buffer_geos(ctx, q_pts, qm, q_hw, 2);
                            if (!q_buf_g) {
                                PyErr_SetString(PyExc_RuntimeError, "GEOS q_buf creation failed");
                                Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                                return nullptr;
                            }
                        }
                        const char inter = g_geos.intersects(ctx, cand_g_t, q_buf_g);
                        if (inter == 2) {
                            cleanup_geos_q();
                            PyErr_SetString(PyExc_RuntimeError, "GEOS intersects error");
                            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                            return nullptr;
                        }
                        if (inter != 0) {
                            confirmed.push_back(ConfirmedHit{idx, gid, cand_py_t, cand_g_t});
                            confirmed_zero.push_back(0);
                        }
                        continue;
                    }

                    // ZERO-GEOS 0-ULP exact distance for disjoint car-following corridors (skips GEOSBuffer + GEOSUnaryUnion!)
                    if (fast_inter == 1 && self_sc_ptr != nullptr && kind == 1 &&
                        corr_cache != nullptr && static_cast<size_t>(idx) < corr_cache->slots.size()) {
                        const auto& csc = corr_cache->slots[static_cast<size_t>(idx)];
                        if (csc.valid && csc.has_fp_spec &&
                            csc.stamp == make_slot_stamp(idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr)) {
                            double d_fast = 0.0;
                            if (try_fast_geos_corridor_dist_exact(*self_sc_ptr, self_box_full, self_aabb, csc, b_arr + 4 * idx, d_fast)) {
                                confirmed.push_back(ConfirmedHit{idx, gid, nullptr, nullptr});
                                confirmed_zero.push_back(0);
                                if (!has_hit || d_fast < best_d) {
                                    best_d = d_fast;
                                    best_idx_g = idx;
                                    best_gid_g = gid;
                                    best_cand_g = nullptr;
                                    has_hit = true;
                                    has_tie = false;
                                } else if (d_fast == best_d) {
                                    has_tie = true;
                                }
                                continue;
                            }
                        }
                    }

                    PyObject* cand_py = nullptr;
                    void* cand_g = nullptr;
                    if (!resolve_slot_geos_fast(idx, cand_py, cand_g)) {
                        cleanup_geos_q();
                        if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Candidate slot is not a GEOS geometry");
                        Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                        return nullptr;
                    }

                    if (fast_inter < 0) {
                        if (!q_buf_g) {
                            q_buf_g = make_buffer_geos(ctx, q_pts, qm, q_hw, 2);
                            if (!q_buf_g) {
                                PyErr_SetString(PyExc_RuntimeError, "GEOS q_buf creation failed");
                                Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                                return nullptr;
                            }
                        }
                        const char inter = g_geos.intersects(ctx, cand_g, q_buf_g);
                        if (inter == 2) {
                            cleanup_geos_q();
                            PyErr_SetString(PyExc_RuntimeError, "GEOS intersects error");
                            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                            return nullptr;
                        }
                        if (inter == 0) continue;
                    }

                    if (!self_g) {
                        if (!resolve_slot_geos_fast(self_idx, self_py, self_g)) {
                            cleanup_geos_q();
                            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "Self slot is not a GEOS geometry");
                            Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                            return nullptr;
                        }
                    }

                    double d_g = 0.0;
                    if (!g_geos.distance(ctx, self_g, cand_g, &d_g)) {
                        cleanup_geos_q();
                        PyErr_SetString(PyExc_RuntimeError, "GEOS distance error");
                        Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                        return nullptr;
                    }
                    confirmed.push_back(ConfirmedHit{idx, gid, cand_py, cand_g});
                    confirmed_zero.push_back(d_g == 0.0 ? 1 : 0);
                    if (!has_hit || d_g < best_d) {
                        best_d = d_g;
                        best_idx_g = idx;
                        best_gid_g = gid;
                        best_cand_g = cand_g;
                        has_hit = true;
                        has_tie = false;
                    } else if (d_g == best_d) {
                        has_tie = true;
                    }
                }

                cleanup_geos_q();
                if (has_hit) {
                    if (has_tie && confirmed.size() > 1) {
                        Py_ssize_t fast_win = -1;
                        if (best_d == 0.0 && (self_sc_ptr != nullptr && self_sc_ptr->has_fp_env)) {
                            fast_win = try_resolve_zero_tie_aabb(
                                ctx, self_sc_ptr->fp_env, confirmed, confirmed_zero,
                                b_arr, k_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr,
                                corr_cache, order_seq_ptr);
                        }
                        if (fast_win >= 0 && static_cast<size_t>(fast_win) < confirmed.size()) {
                            best_idx_g = confirmed[static_cast<size_t>(fast_win)].slot_idx;
                            best_gid_g = confirmed[static_cast<size_t>(fast_win)].gid;
                            best_cand_g = nullptr;
                        } else {
                            bool tie_geos_ok = true;
                            if (!self_g) {
                                tie_geos_ok = resolve_slot_geos_fast(self_idx, self_py, self_g);
                            }
                            for (auto& ch : confirmed) {
                                if (ch.cand_g == nullptr) {
                                    if (!resolve_slot_geos_fast(ch.slot_idx, ch.geom_py, ch.cand_g)) {
                                        tie_geos_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (tie_geos_ok && self_g != nullptr) {
                                const Py_ssize_t win_pos = resolve_geos_strtree_tie(ctx, self_g, confirmed, order_seq_ptr);
                                if (win_pos >= 0 && static_cast<size_t>(win_pos) < confirmed.size()) {
                                    best_idx_g = confirmed[static_cast<size_t>(win_pos)].slot_idx;
                                    best_gid_g = confirmed[static_cast<size_t>(win_pos)].gid;
                                    best_cand_g = confirmed[static_cast<size_t>(win_pos)].cand_g;
                                }
                            }
                        }
                    }
                    double nd = best_d;
                    if (best_cand_g != nullptr && self_g != nullptr) {
                        geos_nearest_dist_raw(ctx, self_g, best_cand_g, nd);
                    }
                    hit.hit = true;
                    hit.best_idx = best_idx_g;
                    hit.best_gid = best_gid_g;
                    hit.dist = nd;
                }
            }
        } else {
            hit = corridor_query_nearest_path_exact_raw(
                prog, xy, pn, bp_q, 0.5 * width, occ_n, self_idx,
                b_arr, k_arr, cx_arr, cy_arr, hx_arr, hy_arr, ux_arr, uy_arr, ehw_arr,
                polylines_list, ids_list, geoms_list, pre_ptr, corr_cache, lazy_spec_list);
        }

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
                if constexpr (MathExact) {
                    lead_vel = ego_spd * std::cos(angle_diff_exact(ego_ra_h, cur_h));
                } else {
                    lead_vel = ego_spd * std::cos(principal_value_f64(ego_ra_h - cur_h));
                }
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
                        if constexpr (MathExact) {
                            lead_vel = lspd * std::cos(angle_diff_exact(lh, cur_h));
                        } else {
                            lead_vel = lspd * std::cos(principal_value_f64(lh - cur_h));
                        }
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
        if constexpr (MathExact) {
            exact_interp_pose(prog, xy, hu, pn, bp, px, py, ph);
        } else {
            if (!de_boor_interp_pose_raw(prog, xy, hu, pn, bp, px, py, ph)) [[unlikely]] {
                PyErr_SetString(PyExc_AssertionError, "angle is not finite");
                Py_DECREF(st_obj); Py_DECREF(static_tuple); Py_DECREF(fast_batch);
                return nullptr;
            }
        }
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
        if (g_idm_descrs.se2_direct) [[likely]] {
            Py_INCREF(opx); Py_INCREF(opy); Py_INCREF(oph);
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose_obj) + g_idm_descrs.off_se2_x) = opx;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose_obj) + g_idm_descrs.off_se2_y) = opy;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose_obj) + g_idm_descrs.off_se2_h) = oph;
        } else {
            g_idm_descrs.set_se2_x(g_idm_descrs.d_se2_x, pose_obj, opx);
            g_idm_descrs.set_se2_y(g_idm_descrs.d_se2_y, pose_obj, opy);
            g_idm_descrs.set_se2_h(g_idm_descrs.d_se2_h, pose_obj, oph);
        }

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
        if (g_idm_descrs.vec_direct) [[likely]] {
            Py_INCREF(Py_None);
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vel_obj) + g_idm_descrs.off_v_x) = ovx;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vel_obj) + g_idm_descrs.off_v_y) = ovy;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vel_obj) + g_idm_descrs.off_v_a) = Py_None;
        } else {
            g_idm_descrs.set_v_x(g_idm_descrs.d_v_x, vel_obj, ovx);
            g_idm_descrs.set_v_y(g_idm_descrs.d_v_y, vel_obj, ovy);
            g_idm_descrs.set_v_a(g_idm_descrs.d_v_a, vel_obj, Py_None);
            Py_DECREF(ovx); Py_DECREF(ovy);
        }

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
        thread_local std::vector<double> tl_abs_upd;
        if constexpr (MathExact) {
            slice_path_range_rel_tl(prog, xy, pn, sp, ep, ox, oy, tl_pts, pm);
        } else {
            slice_path_range_deboor_abs_tl(prog, xy, pn, sp, ep, tl_abs_upd, pm);
            tl_pts.resize(static_cast<size_t>(2 * pm));
            for (Py_ssize_t i = 0; i < pm; ++i) {
                tl_pts[static_cast<size_t>(2 * i)] = tl_abs_upd[static_cast<size_t>(2 * i)] - ox;
                tl_pts[static_cast<size_t>(2 * i + 1)] = tl_abs_upd[static_cast<size_t>(2 * i + 1)] - oy;
            }
        }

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
            slot_c.clear_geos();
            slot_c.corr.build_rel(tl_pts.data(), pm, ox, oy, hw, false);
            slot_c.has_corr = !slot_c.corr.seg_obbs.empty();
            slot_c.stamp = make_slot_stamp(self_idx, b_arr, cx_arr, cy_arr, ux_arr, uy_arr, ehw_arr);
            slot_c.from_poly = false;
            if constexpr (!MathExact) {
                slot_c.fp_abs_pts = tl_abs_upd;
                slot_c.fp_px = px;
                slot_c.fp_py = py;
                slot_c.fp_ph = ph;
                slot_c.fp_w = width;
                slot_c.fp_l = length;
                slot_c.has_fp_spec = true;
                // Compute flat-cap + box envelope directly from ExactCorridor AABB + rotated box AABB (O(1)!)
                const double bx0 = px - ex, bx1 = px + ex;
                const double by0 = py - ey, by1 = py + ey;
                if (slot_c.has_corr) {
                    slot_c.fp_env[0] = std::min(bx0, slot_c.corr.ox + slot_c.corr.loc_minx);
                    slot_c.fp_env[1] = std::min(by0, slot_c.corr.oy + slot_c.corr.loc_miny);
                    slot_c.fp_env[2] = std::max(bx1, slot_c.corr.ox + slot_c.corr.loc_maxx);
                    slot_c.fp_env[3] = std::max(by1, slot_c.corr.oy + slot_c.corr.loc_maxy);
                } else {
                    slot_c.fp_env[0] = bx0; slot_c.fp_env[1] = by0;
                    slot_c.fp_env[2] = bx1; slot_c.fp_env[3] = by1;
                }
                slot_c.has_fp_env = true;
            } else {
                slot_c.has_fp_spec = false;
                slot_c.has_fp_env = false;
            }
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
    PyObject* ls_geom_obj = nullptr;

    if (!PyArg_ParseTuple(
            args, "ndLddddddddddddddOOOddOOOOOOOO|OOO",
            &n_samples, &sample_dt, &t0_us,
            &ego_cx0, &ego_cy0, &ego_h0, &ego_w, &ego_l, &ego_r, &ego_v0,
            &tv, &mg, &ht, &amax, &dmax, &horizon, &occ_radius,
            &prog_obj, &xy_obj, &hu_obj, &path_lo, &path_hi, &pre_segs_cap,
            &tracked_objs_seq, &red_entries_seq, &agent_cls,
            &times_obj, &linear_obj, &hdgs_obj, &ctrs_obj, &ls_xy_obj, &ls_idx_cap, &ls_geom_obj)) {
        return nullptr;
    }
    ensure_interned_strings();
    if constexpr (!MathExact) {
        ensure_geos_bridge();
    }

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

    // 1. Ego projection onto full N-point baseline linestring (106-bit DD in math_exact; fast C++ float64 in algo_exact)
    double ego_p = 0.0;
    bool projected_geos = false;
    if constexpr (!MathExact) {
        std::span<const double> proj_xy_span = xy_buf.as_const_span<double>();
        if (ls_xy_obj != nullptr && ls_xy_obj != Py_None) {
            if (!ls_xy_buf.acquire(ls_xy_obj)) {
                return nullptr;
            }
            if (ls_xy_buf.view.ndim == 2 && ls_xy_buf.view.shape[0] >= 2 && ls_xy_buf.view.shape[1] == 2) {
                proj_xy_span = ls_xy_buf.as_const_span<double>();
            }
        }
        const Py_ssize_t n_ls = static_cast<Py_ssize_t>(proj_xy_span.size() / 2);
        if (n_ls >= 2) {
            const double* lxy = proj_xy_span.data();
            const bool use_prog = (lxy == xy && n_ls == pn);
            double best_d2 = std::numeric_limits<double>::infinity();
            Py_ssize_t best_i = 0;
            double best_t = 0.0;
            for (Py_ssize_t i = 0; i < n_ls - 1; ++i) {
                const double ax = lxy[2 * i], ay = lxy[2 * i + 1];
                const double bx = lxy[2 * i + 2], by = lxy[2 * i + 3];
                const double dx = bx - ax, dy = by - ay;
                const double l2 = dx * dx + dy * dy;
                double t = 0.0;
                if (l2 > 0.0) {
                    t = ((ego_cx0 - ax) * dx + (ego_cy0 - ay) * dy) / l2;
                    if (t < 0.0) t = 0.0;
                    else if (t > 1.0) t = 1.0;
                }
                const double px = ax + t * dx - ego_cx0;
                const double py = ay + t * dy - ego_cy0;
                const double d2 = px * px + py * py;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_i = i;
                    best_t = t;
                }
            }
            if (use_prog) {
                ego_p = prog[best_i] + best_t * (prog[best_i + 1] - prog[best_i]);
            } else {
                double cum_s = 0.0;
                for (Py_ssize_t i = 0; i < best_i; ++i) {
                    const double dx = lxy[2 * i + 2] - lxy[2 * i];
                    const double dy = lxy[2 * i + 3] - lxy[2 * i + 1];
                    cum_s += std::sqrt(dx * dx + dy * dy);
                }
                const double dx = lxy[2 * best_i + 2] - lxy[2 * best_i];
                const double dy = lxy[2 * best_i + 3] - lxy[2 * best_i + 1];
                ego_p = cum_s + best_t * std::sqrt(dx * dx + dy * dy);
            }
            projected_geos = true;
        }
    }
    if (!projected_geos) {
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
    }

    // 2. Extract in-radius tracked objects ONCE (zero std::string allocs; lazy IsInstance/velocity/GEOS box!)
    struct PlannerObsEntry {
        OBB2D obb;
        std::string_view id;
        PyObject* obj;
        double cx;
        double cy;
        double heading;
        double width;
        double length;
        double speed;
        void* geos_box;
        int8_t agent_state;  // -1 = unknown, 0 = static, 1 = agent
    };
    struct PlannerPolyEntry {
        const ExactGeomSet* gs_ptr{nullptr};
        const ExactGeomPathHits* hits_ptr{nullptr};
        PyObject* raw_poly_py{nullptr};
        void* geos_poly{nullptr};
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
    void* geos_ctx = (!MathExact && g_geos.state == 1) ? g_geos.py_init_ctx() : nullptr;
    auto cleanup_refs = [&]() noexcept {
        if constexpr (!MathExact) {
            if (geos_ctx != nullptr) {
                for (auto& e : tl_obs) {
                    if (e.geos_box != nullptr) {
                        g_geos.geom_destroy(geos_ctx, e.geos_box);
                        e.geos_box = nullptr;
                    }
                }
            }
        }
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

        bool in_rad = false;
        if constexpr (MathExact) {
            in_rad = within_occ_radius_exact(ox, oy);
        } else {
            const double dx0 = ego_cx0 - ox;
            const double dy0 = ego_cy0 - oy;
            in_rad = (std::fabs(dx0) < occ_radius && std::fabs(dy0) < occ_radius &&
                      (dx0 * dx0 + dy0 * dy0) < occ_radius * occ_radius);
        }
        if (!in_rad) [[likely]] {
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
            .cx = ox,
            .cy = oy,
            .heading = oh,
            .width = ow,
            .length = ol,
            .speed = 0.0,
            .geos_box = nullptr,
            .agent_state = -1,
        };
        auto [it, inserted] = tl_tok_idx.emplace(tok_sv, tl_obs.size());
        if (inserted) {
            tl_obs.push_back(entry);
        } else {
            if constexpr (!MathExact) {
                if (geos_ctx && tl_obs[it->second].geos_box) {
                    g_geos.geom_destroy(geos_ctx, tl_obs[it->second].geos_box);
                }
            }
            tl_obs[it->second] = entry;
        }
    }

    // 3. Extract red-light lane connector polygons (0..N items; supports 2-tuples or 3-tuples (rid, poly, hcap))
    PyObject* fast_reds = nullptr;
    if (red_entries_seq != nullptr && red_entries_seq != Py_None) {
        fast_reds = PySequence_Fast(red_entries_seq, "red_entries must be a sequence");
        if (!fast_reds) { cleanup_refs(); return nullptr; }
        const Py_ssize_t n_reds = PySequence_Fast_GET_SIZE(fast_reds);
        PyObject** red_items = PySequence_Fast_ITEMS(fast_reds);
        tl_owned_polys.reserve(static_cast<size_t>(n_reds));
        for (Py_ssize_t i = 0; i < n_reds; ++i) {
            PyObject* pair = red_items[i];
            if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) < 2) continue;
            PyObject* rid = PyTuple_GET_ITEM(pair, 0);
            PyObject* rpoly = PyTuple_GET_ITEM(pair, 1);
            PyObject* rhits_opt = (PyTuple_GET_SIZE(pair) >= 3) ? PyTuple_GET_ITEM(pair, 2) : nullptr;
            Py_ssize_t rlen = 0;
            const char* rdata = PyUnicode_AsUTF8AndSize(rid, &rlen);
            if (!rdata) { Py_DECREF(fast_reds); cleanup_refs(); return nullptr; }
            void* raw_g = nullptr;
            if constexpr (!MathExact) {
                if (geos_ctx != nullptr && rpoly != nullptr && !PyCapsule_CheckExact(rpoly)) {
                    g_geos.py_get_geom(rpoly, &raw_g);
                }
            }
            PyObject* cap_src = (rhits_opt != nullptr && rhits_opt != Py_None) ? rhits_opt : rpoly;
            if (PyCapsule_IsValid(cap_src, kExactGeomPathHitsName)) {
                const auto* hp = static_cast<const ExactGeomPathHits*>(
                    PyCapsule_GetPointer(cap_src, kExactGeomPathHitsName));
                if (hp != nullptr) {
                    tl_polys.push_back(PlannerPolyEntry{
                        .gs_ptr = &hp->gs,
                        .hits_ptr = hp,
                        .raw_poly_py = (!PyCapsule_CheckExact(rpoly)) ? rpoly : nullptr,
                        .geos_poly = raw_g,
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
                    .raw_poly_py = rpoly,
                    .geos_poly = raw_g,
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
    if constexpr (MathExact) {
        exact_interp_pose(prog, xy, hu, pn, bp0, nx0, ny0, nh0);
        lin[1] = nx0 - ego_r * std::cos(nh0);
        lin[2] = ny0 - ego_r * std::sin(nh0);
    } else {
        if (!de_boor_interp_pose_raw(prog, xy, hu, pn, bp0, nx0, ny0, nh0)) [[unlikely]] {
            Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs();
            PyErr_SetString(PyExc_AssertionError, "angle is not finite");
            return nullptr;
        }
        lin[1] = nx0 + (-ego_r) * std::cos(nh0);
        lin[2] = ny0 + (-ego_r) * std::sin(nh0);
    }
    lin[0] = static_cast<double>(t0_us);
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
            const double pad = std::hypot(ego_hl, q_hw) + (MathExact ? 1e-6 : (q_hw * 4.0 + 0.05));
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
            thread_local std::vector<double> tl_q_abs_p;
            Py_ssize_t qm_p = 0;
            bool has_q_abs_p = false;
            double seg_pad_p = 0.0;
            double aabb_pad_p = 0.0;
            bool p_gentle_curve = false;
            if constexpr (!MathExact) {
                if (geos_ctx != nullptr) {
                    p_gentle_curve = slice_view_is_gentle(q_view);
                    aabb_pad_p = p_gentle_curve ? 1e-3 : 0.05;
                }
            }
            const double q_minx = std::min(q_view.minx - aabb_pad_p, cur_ego_obb.minx - e_px);
            const double q_miny = std::min(q_view.miny - aabb_pad_p, cur_ego_obb.miny - e_py);
            const double q_maxx = std::max(q_view.maxx + aabb_pad_p, cur_ego_obb.maxx + e_px);
            const double q_maxy = std::max(q_view.maxy + aabb_pad_p, cur_ego_obb.maxy + e_py);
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
                const double raw_lb = aabb_dist(ego_b, ob);
                const double d_lb = (!MathExact && raw_lb > 1e-3) ? (raw_lb - 1e-3) : (MathExact ? raw_lb : 0.0);
                tl_cands.push_back(CandRef{.d_lb = d_lb, .idx = idx, .is_poly = false});
            }
            for (const size_t idx : tl_active_polys) {
                const auto& g = *tl_polys[idx].gs_ptr;
                if (g.maxx < q_minx || g.minx > q_maxx || g.maxy < q_miny || g.miny > q_maxy) continue;
                const double gb[4] = {g.minx, g.miny, g.maxx, g.maxy};
                const double raw_lb = aabb_dist(ego_b, gb);
                const double d_lb = (!MathExact && raw_lb > 1e-3) ? (raw_lb - 1e-3) : (MathExact ? raw_lb : 0.0);
                tl_cands.push_back(CandRef{.d_lb = d_lb, .idx = idx, .is_poly = true});
            }

            if (!tl_cands.empty()) {
                if (tl_cands.size() > 1) {
                    std::ranges::sort(tl_cands, [](const CandRef& a, const CandRef& b) noexcept {
                        if (a.d_lb != b.d_lb) return a.d_lb < b.d_lb;
                        if (a.is_poly != b.is_poly) return !a.is_poly;
                        return a.idx < b.idx;
                    });
                }
                double best_d = std::numeric_limits<double>::infinity();
                bool found = false;
                bool best_is_poly = false;
                size_t best_i = 0;
                std::string_view best_id{};

                if constexpr (MathExact) {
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
                } else if (geos_ctx != nullptr) {
                    void* ego_g = nullptr;
                    void* q_poly_g = nullptr;
                    void* best_cand_g = nullptr;
                    bool has_tie = false;
                    thread_local std::vector<ConfirmedHit> p_confirmed;
                    thread_local std::vector<std::pair<bool, size_t>> p_conf_meta;
                    p_confirmed.clear();
                    p_conf_meta.clear();

                    const double q_hw_in = (q_hw > 2e-4) ? (q_hw - 1e-4) : 0.0;
                    const bool has_ego_in = (ego_hl > 2e-4 && q_hw > 2e-4);
                    const OBB2D ego_in = has_ego_in
                        ? make_obb(cur_cx, cur_cy, ego_hl - 1e-4, q_hw - 1e-4, std::cos(cur_h), std::sin(cur_h))
                        : OBB2D{};

                    auto ensure_q_abs_p = [&]() noexcept {
                        if (!has_q_abs_p) {
                            slice_path_range_deboor_abs_tl(prog, xy, pn, sp, ep, tl_q_abs_p, qm_p);
                            const double miter_p = compute_polyline_miter_mult(tl_q_abs_p.data(), qm_p);
                            seg_pad_p = q_hw * (miter_p - 1.0) + 1e-4;
                            has_q_abs_p = true;
                        }
                    };

                    // Lazy endpoint square OBBs for sharp-curve GEOS cap_style=square (only built if needed!)
                    bool built_ep_sq = false;
                    bool has_ep_sq = false;
                    OBB2D ep0_sq{}, ep1_sq{};
                    auto ensure_ep_sq = [&]() noexcept {
                        if (built_ep_sq) return;
                        built_ep_sq = true;
                        ensure_q_abs_p();
                        const double* qp_abs = tl_q_abs_p.data();
                        if (qm_p >= 2) {
                            double u0x = 1.0, u0y = 0.0, u1x = 1.0, u1y = 0.0;
                            for (Py_ssize_t j = 0; j < qm_p - 1; ++j) {
                                const double dx = qp_abs[2 * j + 2] - qp_abs[2 * j];
                                const double dy = qp_abs[2 * j + 3] - qp_abs[2 * j + 1];
                                const double len = std::hypot(dx, dy);
                                if (len > 1e-12) { u0x = dx / len; u0y = dy / len; has_ep_sq = true; break; }
                            }
                            for (Py_ssize_t j = qm_p - 2; j >= 0; --j) {
                                const double dx = qp_abs[2 * j + 2] - qp_abs[2 * j];
                                const double dy = qp_abs[2 * j + 3] - qp_abs[2 * j + 1];
                                const double len = std::hypot(dx, dy);
                                if (len > 1e-12) { u1x = dx / len; u1y = dy / len; break; }
                            }
                            if (has_ep_sq) {
                                const double sq_h = q_hw + 1e-4;
                                ep0_sq = make_obb(qp_abs[0], qp_abs[1], sq_h, sq_h, u0x, u0y);
                                ep1_sq = make_obb(qp_abs[2 * (qm_p - 1)], qp_abs[2 * (qm_p - 1) + 1], sq_h, sq_h, u1x, u1y);
                            }
                        }
                    };

                    // Lazy shrunk square-cap segment OBBs (only built if sharp-curve GEOS path runs)
                    thread_local std::vector<OBB2D> tl_sq_seg_in;
                    bool built_sq_in = false;
                    auto ensure_sq_in = [&]() noexcept {
                        if (built_sq_in) return;
                        built_sq_in = true;
                        ensure_q_abs_p();
                        tl_sq_seg_in.clear();
                        const double* qp_abs = tl_q_abs_p.data();
                        if (q_hw_in > 0.0 && qm_p >= 2) {
                            tl_sq_seg_in.reserve(static_cast<size_t>(qm_p - 1));
                            for (Py_ssize_t j = 0; j < qm_p - 1; ++j) {
                                const double ax = qp_abs[2 * j], ay = qp_abs[2 * j + 1];
                                const double bx = qp_abs[2 * j + 2], by = qp_abs[2 * j + 3];
                                const double sdx = bx - ax, sdy = by - ay;
                                const double slen = std::hypot(sdx, sdy);
                                if (slen <= 1e-9) continue;
                                tl_sq_seg_in.push_back(make_obb(
                                    0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * slen, q_hw_in, sdx / slen, sdy / slen));
                            }
                        }
                    };
                    auto obb_definite_in_square = [&](const OBB2D& inner_obb) noexcept -> bool {
                        if (has_ego_in && obb_intersects_obb_slack(ego_in, inner_obb, -1e-6)) return true;
                        ensure_sq_in();
                        for (const auto& seg_in : tl_sq_seg_in) {
                            if (seg_in.maxx < inner_obb.minx || seg_in.minx > inner_obb.maxx ||
                                seg_in.maxy < inner_obb.miny || seg_in.miny > inner_obb.maxy) [[likely]] {
                                continue;
                            }
                            if (obb_intersects_obb_slack(seg_in, inner_obb, -1e-6)) return true;
                        }
                        return false;
                    };

                    auto get_obs_geos = [&](PlannerObsEntry& e) noexcept -> void* {
                        if (!e.geos_box) {
                            e.geos_box = make_box_geos(geos_ctx, e.cx, e.cy, e.heading, e.width, e.length, false);
                        }
                        return e.geos_box;
                    };

                    double ego_corners[8];
                    bool has_ego_corners_init = false;
                    bool has_ego_corners = false;
                    auto ensure_ego_corners = [&]() noexcept -> bool {
                        if (!has_ego_corners_init) {
                            has_ego_corners_init = true;
                            has_ego_corners = fill_box_corners_algo(cur_cx, cur_cy, cur_h, ego_w, ego_l, ego_corners);
                        }
                        return has_ego_corners;
                    };
                    thread_local std::vector<uint8_t> p_conf_zero;
                    p_conf_zero.clear();

                    const bool p_view_geos_unsimplified = slice_view_geos_unsimplified(q_view);
                    const bool p_view_endcap_safe = slice_view_endcap_safe(q_view);
                    for (const auto& c : tl_cands) {
                        if (found && !has_tie && c.d_lb > best_d) break;
                        void* cand_g = nullptr;
                        int fast_inter = -1;  // -1=unknown, 0=definite-OUT, 1=definite-IN
                        if (!c.is_poly) {
                            auto& entry = tl_obs[c.idx];
                            const bool local_gentle = p_view_endcap_safe && (p_gentle_curve ||
                                slice_view_local_gentle(q_view, entry.obb.minx, entry.obb.miny, entry.obb.maxx, entry.obb.maxy, 1e-3));
                            // Pure-C++ analytic fast path for locally gentle curves (ZERO GEOSBuffer/UnaryUnion/Distance!)
                            if (local_gentle) [[likely]] {
                                if (found && has_tie && best_d == 0.0 && c.d_lb > 0.0) {
                                    if (slice_view_intersects_obb(q_view, entry.obb)) {
                                        p_confirmed.push_back(ConfirmedHit{static_cast<Py_ssize_t>(c.idx), nullptr, nullptr, nullptr});
                                        p_conf_meta.emplace_back(false, c.idx);
                                        p_conf_zero.push_back(0);
                                    }
                                    continue;
                                }
                                double d_anal = obb_exact_dist_obb(cur_ego_obb, entry.obb);
                                if (found && !has_tie && d_anal > best_d + 1e-3) continue;
                                const bool hits = (d_anal == 0.0) || slice_view_intersects_obb(q_view, entry.obb);
                                if (!hits) continue;
                                if (d_anal > 0.0 && ensure_ego_corners()) {
                                    double obs_corners[8];
                                    if (fill_box_corners_algo(entry.cx, entry.cy, entry.heading, entry.width, entry.length, obs_corners)) {
                                        d_anal = geos_box_box_dist_exact(ego_corners, obs_corners);
                                    }
                                }
                                const Py_ssize_t orig_ord = static_cast<Py_ssize_t>(c.idx);
                                p_confirmed.push_back(ConfirmedHit{orig_ord, nullptr, nullptr, nullptr});
                                p_conf_meta.emplace_back(false, c.idx);
                                p_conf_zero.push_back(d_anal == 0.0 ? 1 : 0);
                                if (!found || d_anal < best_d) {
                                    best_d = d_anal;
                                    found = true;
                                    best_is_poly = false;
                                    best_i = c.idx;
                                    best_cand_g = nullptr;
                                    has_tie = false;
                                } else if (d_anal == best_d) {
                                    has_tie = true;
                                }
                                continue;
                            }
                            const double d_anal = obb_exact_dist_obb(cur_ego_obb, entry.obb);
                            if (found && !has_tie && d_anal > best_d + 1e-3) continue;
                            const double hxi = 0.5 * entry.length, hyi = 0.5 * entry.width;
                            OBB2D box_in{};
                            bool has_box_in = false;
                            if (hxi > 2e-4 && hyi > 2e-4) {
                                has_box_in = true;
                                box_in = make_obb(entry.cx, entry.cy, hxi - 1e-4, hyi - 1e-4, entry.obb.ux, entry.obb.uy);
                                if (obb_definite_in_square(box_in)) {
                                    fast_inter = 1;
                                }
                            }
                            if (fast_inter < 0 && d_anal > 1e-4 && p_view_geos_unsimplified) {
                                ensure_ep_sq();
                                const OBB2D box_out = make_obb(entry.cx, entry.cy, hxi + seg_pad_p, hyi + seg_pad_p, entry.obb.ux, entry.obb.uy);
                                if (!slice_view_intersects_obb(q_view, box_out) &&
                                    !(has_ep_sq && (obb_intersects_obb_slack(ep0_sq, entry.obb, 1e-6) ||
                                                    obb_intersects_obb_slack(ep1_sq, entry.obb, 1e-6)))) {
                                    fast_inter = 0;
                                }
                            }
                            if (fast_inter == 0) continue;
                            // ZERO-GEOS 0-ULP fast path for box-vs-box when strictly overlapping or strictly disjoint!
                            if (fast_inter == 1) {
                                double d_exact_box = -1.0;
                                if (has_ego_in && has_box_in && obb_intersects_obb_slack(ego_in, box_in, -1e-6)) {
                                    d_exact_box = 0.0;
                                } else if (d_anal > 1e-3 && ensure_ego_corners()) {
                                    double obs_corners[8];
                                    if (fill_box_corners_algo(entry.cx, entry.cy, entry.heading, entry.width, entry.length, obs_corners)) {
                                        d_exact_box = geos_box_box_dist_exact(ego_corners, obs_corners);
                                    }
                                }
                                if (d_exact_box >= 0.0) {
                                    const Py_ssize_t orig_ord = static_cast<Py_ssize_t>(c.idx);
                                    p_confirmed.push_back(ConfirmedHit{orig_ord, nullptr, nullptr, nullptr});
                                    p_conf_meta.emplace_back(false, c.idx);
                                    p_conf_zero.push_back(d_exact_box == 0.0 ? 1 : 0);
                                    if (!found || d_exact_box < best_d) {
                                        best_d = d_exact_box;
                                        found = true;
                                        best_is_poly = false;
                                        best_i = c.idx;
                                        best_cand_g = nullptr;
                                        has_tie = false;
                                    } else if (d_exact_box == best_d) {
                                        has_tie = true;
                                    }
                                    continue;
                                }
                            }
                            cand_g = get_obs_geos(entry);
                        } else {
                            const auto& entry = tl_polys[c.idx];
                            const auto& gs = *entry.gs_ptr;
                            const bool local_gentle = p_view_endcap_safe && (p_gentle_curve ||
                                slice_view_local_gentle(q_view, gs.minx, gs.miny, gs.maxx, gs.maxy, 1e-3));
                            // Fast disjoint path: c.d_lb > 1e-4 proves ego_box and gs are strictly separated (>1.1mm)!
                            // Check hits FIRST (~5 ns) before any distance work, and use float64 0-ULP GEOS distance!
                            if (c.d_lb > 1e-4) [[likely]] {
                                const bool hits = (entry.hits_ptr != nullptr && entry.hits_ptr->pre_ptr == active_pre)
                                    ? geom_path_hits_intersects_slice_view(*entry.hits_ptr, q_view)
                                    : geomset_intersects_slice_view(gs, q_view);
                                if (!hits) {
                                    if (p_view_geos_unsimplified &&
                                        (local_gentle || geomset_dist_slice_view(gs, q_view, 1e-4) >= 1e-4)) {
                                        continue;
                                    }
                                } else if (local_gentle && ensure_ego_corners()) {
                                    const double ub = (found && !has_tie)
                                        ? (best_d + 1e-3)
                                        : std::numeric_limits<double>::infinity();
                                    const double d_exact = geos_box_geomset_dist_exact(ego_corners, gs, ub);
                                    if (found && !has_tie && d_exact >= best_d + 1e-3) continue;
                                    if (!(found && std::fabs(d_exact - best_d) <= 1e-4)) {
                                        const Py_ssize_t orig_ord = static_cast<Py_ssize_t>(tl_obs.size() + c.idx);
                                        p_confirmed.push_back(ConfirmedHit{orig_ord, nullptr, nullptr, entry.geos_poly});
                                        p_conf_meta.emplace_back(true, c.idx);
                                        p_conf_zero.push_back(0);
                                        if (!found || d_exact < best_d) {
                                            best_d = d_exact;
                                            found = true;
                                            best_is_poly = true;
                                            best_i = c.idx;
                                            best_cand_g = nullptr;  // Already 0-ULP GEOS-exact!
                                            has_tie = false;
                                        } else if (d_exact == best_d) {
                                            has_tie = true;
                                        }
                                        continue;
                                    }
                                }
                                cand_g = entry.geos_poly;
                            } else {
                                const double d_anal = geomset_dist_obb(
                                    gs, cur_ego_obb, (found && !has_tie) ? (best_d + 1e-3) : std::numeric_limits<double>::infinity());
                                if (found && !has_tie && d_anal > best_d + 1e-3) continue;
                                const bool hits = (d_anal == 0.0) ||
                                    ((entry.hits_ptr != nullptr && entry.hits_ptr->pre_ptr == active_pre)
                                        ? geom_path_hits_intersects_slice_view(*entry.hits_ptr, q_view)
                                        : geomset_intersects_slice_view(gs, q_view));
                                if (!hits) {
                                    if (d_anal > 1e-4 && p_view_geos_unsimplified) {
                                        if (local_gentle || geomset_dist_slice_view(gs, q_view, 1e-4) >= 1e-4) {
                                            continue;
                                        }
                                    }
                                } else if (local_gentle && d_anal > 1e-4 &&
                                           !(found && std::fabs(d_anal - best_d) <= 1e-4)) {
                                    const double d_exact = ensure_ego_corners()
                                        ? geos_box_geomset_dist_exact(ego_corners, gs)
                                        : d_anal;
                                    const Py_ssize_t orig_ord = static_cast<Py_ssize_t>(tl_obs.size() + c.idx);
                                    p_confirmed.push_back(ConfirmedHit{orig_ord, nullptr, nullptr, entry.geos_poly});
                                    p_conf_meta.emplace_back(true, c.idx);
                                    p_conf_zero.push_back(0);
                                    if (!found || d_exact < best_d) {
                                        best_d = d_exact;
                                        found = true;
                                        best_is_poly = true;
                                        best_i = c.idx;
                                        best_cand_g = nullptr;
                                        has_tie = false;
                                    } else if (d_exact == best_d) {
                                        has_tie = true;
                                    }
                                    continue;
                                }
                                cand_g = entry.geos_poly;
                                if (cand_g != nullptr && d_anal <= 1e-4) {
                                    if (!ego_g) {
                                        ego_g = make_box_geos(geos_ctx, cur_cx, cur_cy, cur_h, ego_w, ego_l, false);
                                    }
                                    if (ego_g != nullptr && g_geos.intersects(geos_ctx, cand_g, ego_g) == 1) {
                                        fast_inter = 1;
                                    }
                                }
                            }
                        }
                        if (!cand_g) continue;

                        if (fast_inter < 0) {
                            if (!q_poly_g) {
                                ensure_q_abs_p();
                                q_poly_g = make_idm_footprint_geos(
                                    geos_ctx, tl_q_abs_p.data(), qm_p, q_hw, cur_cx, cur_cy, cur_h, ego_w, ego_l, 3, false);
                            }
                            if (!q_poly_g || g_geos.intersects(geos_ctx, cand_g, q_poly_g) != 1) {
                                continue;
                            }
                        }

                        if (!ego_g) {
                            ego_g = make_box_geos(geos_ctx, cur_cx, cur_cy, cur_h, ego_w, ego_l, false);
                            if (!ego_g) continue;
                        }
                        double d_g = 0.0;
                        if (!g_geos.distance(geos_ctx, ego_g, cand_g, &d_g)) continue;

                        const Py_ssize_t orig_ord = c.is_poly
                            ? static_cast<Py_ssize_t>(tl_obs.size() + c.idx)
                            : static_cast<Py_ssize_t>(c.idx);
                        p_confirmed.push_back(ConfirmedHit{orig_ord, nullptr, nullptr, cand_g});
                        p_conf_meta.emplace_back(c.is_poly, c.idx);
                        p_conf_zero.push_back(d_g == 0.0 ? 1 : 0);
                        if (!found || d_g < best_d) {
                            best_d = d_g;
                            found = true;
                            best_is_poly = c.is_poly;
                            best_i = c.idx;
                            best_cand_g = cand_g;
                            has_tie = false;
                        } else if (d_g == best_d) {
                            has_tie = true;
                        }
                    }

                    if (found) {
                        if (has_tie && p_confirmed.size() > 1) {
                            bool resolved_fast_tie = false;
                            if (best_d == 0.0) {
                                bool all_boxes = true;
                                for (size_t k = 0; k < p_confirmed.size(); ++k) {
                                    if (p_conf_meta[k].first) { all_boxes = false; break; }
                                }
                                if (all_boxes && p_confirmed.size() <= 10) {
                                    // Single GEOS STRtree leaf (n<=10): sorted by y_center of box AABB!
                                    double min_yc = std::numeric_limits<double>::infinity();
                                    size_t win_k = 0;
                                    bool any_z = false;
                                    for (size_t k = 0; k < p_confirmed.size(); ++k) {
                                        if (!p_conf_zero[k]) continue;
                                        const auto& e = tl_obs[p_conf_meta[k].second];
                                        const double yc = 0.5 * (e.obb.miny + e.obb.maxy);
                                        if (!any_z || yc < min_yc) {
                                            min_yc = yc;
                                            win_k = k;
                                            any_z = true;
                                        }
                                    }
                                    if (any_z) {
                                        best_is_poly = false;
                                        best_i = p_conf_meta[win_k].second;
                                        best_cand_g = nullptr;
                                        resolved_fast_tie = true;
                                    }
                                } else if (all_boxes && g_geos.strtree_create && g_geos.strtree_insert &&
                                           g_geos.strtree_build && g_geos.strtree_nearest_generic && g_geos.strtree_destroy) {
                                    // n > 10 box tie: exact AABB STRtree (ZERO make_box_geos / GEOSDistance calls!)
                                    const size_t nc = p_confirmed.size();
                                    thread_local std::vector<ZeroTieItem> p_items;
                                    p_items.resize(nc);
                                    for (size_t k = 0; k < nc; ++k) {
                                        p_items[k] = ZeroTieItem{
                                            static_cast<Py_ssize_t>(k),
                                            p_confirmed[k].slot_idx,
                                            static_cast<int64_t>(p_confirmed[k].slot_idx),
                                            p_conf_zero[k] != 0
                                        };
                                    }
                                    std::sort(p_items.begin(), p_items.end(), [](const ZeroTieItem& a, const ZeroTieItem& b) noexcept {
                                        return a.oseq < b.oseq;
                                    });
                                    void* tree = g_geos.strtree_create(geos_ctx, 10);
                                    if (tree) {
                                        thread_local std::vector<void*> p_env_g;
                                        p_env_g.clear();
                                        p_env_g.reserve(nc + 1);
                                        bool ok_t = true;
                                        for (size_t k = 0; k < nc; ++k) {
                                            const auto& e = tl_obs[p_conf_meta[static_cast<size_t>(p_items[k].orig_pos)].second];
                                            const double eb[4] = {e.obb.minx, e.obb.miny, e.obb.maxx, e.obb.maxy};
                                            void* eg = make_aabb_geos(geos_ctx, eb);
                                            if (!eg) { ok_t = false; break; }
                                            p_env_g.push_back(eg);
                                            g_geos.strtree_insert(geos_ctx, tree, eg, &p_items[k]);
                                        }
                                        const double qb[4] = {cur_ego_obb.minx, cur_ego_obb.miny, cur_ego_obb.maxx, cur_ego_obb.maxy};
                                        void* q_eg = ok_t ? make_aabb_geos(geos_ctx, qb) : nullptr;
                                        if (q_eg) p_env_g.push_back(q_eg);
                                        if (ok_t && q_eg && g_geos.strtree_build(geos_ctx, tree)) {
                                            ZeroTieItem q_item{-1, -1, 0, false};
                                            const void* best_ptr = g_geos.strtree_nearest_generic(
                                                geos_ctx, tree, &q_item, q_eg, &strtree_zero_tie_dist_cb, nullptr);
                                            if (best_ptr) {
                                                const size_t wk = static_cast<size_t>(static_cast<const ZeroTieItem*>(best_ptr)->orig_pos);
                                                best_is_poly = false;
                                                best_i = p_conf_meta[wk].second;
                                                best_cand_g = nullptr;
                                                resolved_fast_tie = true;
                                            }
                                        }
                                        g_geos.strtree_destroy(geos_ctx, tree);
                                        for (void* g : p_env_g) g_geos.geom_destroy(geos_ctx, g);
                                        p_env_g.clear();
                                    }
                                }
                            }
                            if (!resolved_fast_tie) {
                                if (!ego_g) {
                                    ego_g = make_box_geos(geos_ctx, cur_cx, cur_cy, cur_h, ego_w, ego_l, false);
                                }
                                for (size_t k = 0; k < p_confirmed.size(); ++k) {
                                    if (p_confirmed[k].cand_g == nullptr && !p_conf_meta[k].first) {
                                        p_confirmed[k].cand_g = get_obs_geos(tl_obs[p_conf_meta[k].second]);
                                    }
                                }
                                std::vector<size_t> perm(p_confirmed.size());
                                std::iota(perm.begin(), perm.end(), 0);
                                std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) noexcept {
                                    return p_confirmed[a].slot_idx < p_confirmed[b].slot_idx;
                                });
                                std::vector<ConfirmedHit> sorted_conf;
                                sorted_conf.reserve(p_confirmed.size());
                                for (size_t k = 0; k < perm.size(); ++k) {
                                    ConfirmedHit ch = p_confirmed[perm[k]];
                                    ch.slot_idx = static_cast<Py_ssize_t>(k);
                                    sorted_conf.push_back(ch);
                                }
                                const Py_ssize_t w = resolve_geos_strtree_tie(geos_ctx, ego_g, sorted_conf, nullptr);
                                if (w >= 0 && static_cast<size_t>(w) < perm.size()) {
                                    const size_t orig_k = perm[static_cast<size_t>(w)];
                                    best_is_poly = p_conf_meta[orig_k].first;
                                    best_i = p_conf_meta[orig_k].second;
                                    best_cand_g = p_confirmed[orig_k].cand_g;
                                }
                            }
                        }
                        double nd = best_d;
                        if (ego_g != nullptr && best_cand_g != nullptr) {
                            geos_nearest_dist_raw(geos_ctx, ego_g, best_cand_g, nd);
                        } else if (!best_is_poly && best_d > 1e-3 && ensure_ego_corners()) {
                            // Refine single winning disjoint box distance to 0-ULP GEOS parity (~20 ns)
                            const auto& win_e = tl_obs[best_i];
                            double obs_corners[8];
                            if (fill_box_corners_algo(win_e.cx, win_e.cy, win_e.heading, win_e.width, win_e.length, obs_corners)) {
                                nd = geos_box_box_dist_exact(ego_corners, obs_corners);
                            }
                        }
                        best_d = nd;
                    }
                    if (q_poly_g) g_geos.geom_destroy(geos_ctx, q_poly_g);
                    if (ego_g) g_geos.geom_destroy(geos_ctx, ego_g);
                } else {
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
                            const double rel_h = MathExact
                                ? angle_diff_exact(win.heading, cur_h)
                                : principal_value_f64(win.heading - cur_h);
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
        if constexpr (MathExact) {
            exact_interp_pose(prog, xy, hu, pn, bp, cur_cx, cur_cy, cur_h);
        } else {
            if (!de_boor_interp_pose_raw(prog, xy, hu, pn, bp, cur_cx, cur_cy, cur_h)) [[unlikely]] {
                Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs();
                PyErr_SetString(PyExc_AssertionError, "angle is not finite");
                return nullptr;
            }
        }

        const Py_ssize_t idx = step + 1;
        times_us[idx] = cur_t_us;
        PyObject* t_int = PyLong_FromLongLong(cur_t_us);
        if (!t_int) { Py_DECREF(times_list); Py_XDECREF(fast_reds); cleanup_refs(); return nullptr; }
        PyList_SET_ITEM(times_list, idx, t_int);

        const double ch = std::cos(cur_h);
        const double sh = std::sin(cur_h);
        double* row = lin + idx * 8;
        row[0] = static_cast<double>(cur_t_us);
        if constexpr (MathExact) {
            row[1] = cur_cx - ego_r * ch;
            row[2] = cur_cy - ego_r * sh;
        } else {
            row[1] = cur_cx + (-ego_r) * ch;
            row[2] = cur_cy + (-ego_r) * sh;
        }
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
