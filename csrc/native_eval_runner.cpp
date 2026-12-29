// Pure GIL-free C++20 parallel batch runner for nuPlan closed-loop evaluation:
//   Stage 1: Parallel unique-city NativeCityMap preload
//   Stage 2: DB-grouped dynamic work-stealing thread pool (load DB -> sim -> all 15 metrics)
//   Stage 3: Zero-copy columnar NumPy/offset buffers for direct PyArrow Table construction

#include "native_eval.hpp"
#include "native_eval_py_helpers.hpp"
#include "geos_bridge.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;

namespace nuplan_fast {

namespace {

template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_numpy_1d(std::vector<T>&& vec) {
    auto* heap_vec = new std::vector<T>(std::move(vec));
    nb::capsule owner(heap_vec, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    const size_t n = heap_vec->size();
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap_vec->data(), {n}, owner);
}

inline double wall_time_seconds() noexcept {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

// Pack a per-scenario vector<double> into (int32 offsets [N+1], float64 flat_vals, bool null_mask [N])
// matching pyarrow.ListArray.from_arrays(offsets, values, mask=null_mask).
template <typename Getter>
nb::tuple pack_f64_list_col(const std::vector<NativeScenarioMetricsOut>& results, Getter&& get_vec, bool nullable) {
    const size_t n = results.size();
    std::vector<int32_t> offsets(n + 1, 0);
    std::vector<uint8_t> null_mask;
    if (nullable) null_mask.assign(n, 0);

    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& [present, vec] = get_vec(results[i]);
        offsets[i] = static_cast<int32_t>(total);
        if (present) {
            total += vec.size();
        } else if (nullable) {
            null_mask[i] = 1;
        }
    }
    offsets[n] = static_cast<int32_t>(total);

    std::vector<double> flat;
    flat.reserve(total);
    for (size_t i = 0; i < n; ++i) {
        const auto& [present, vec] = get_vec(results[i]);
        if (present && !vec.empty()) {
            flat.insert(flat.end(), vec.begin(), vec.end());
        }
    }
    if (nullable) {
        return nb::make_tuple(
            vec_to_numpy_1d(std::move(offsets)),
            vec_to_numpy_1d(std::move(flat)),
            vec_to_numpy_1d(std::move(null_mask)));
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(offsets)),
        vec_to_numpy_1d(std::move(flat)),
        nb::none());
}

nb::tuple pack_i64_list_col(
    const std::vector<NativeScenarioMetricsOut>& results,
    const std::vector<uint8_t>* present_mask = nullptr) {
    const size_t n = results.size();
    std::vector<int32_t> offsets(n + 1, 0);
    std::vector<uint8_t> null_mask;
    if (present_mask) null_mask.assign(n, 0);

    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        const bool present = (!present_mask) || ((*present_mask)[i] != 0);
        offsets[i] = static_cast<int32_t>(total);
        if (present) {
            total += results[i].timestamps.size();
        } else if (present_mask) {
            null_mask[i] = 1;
        }
    }
    offsets[n] = static_cast<int32_t>(total);

    std::vector<int64_t> flat;
    flat.reserve(total);
    for (size_t i = 0; i < n; ++i) {
        const bool present = (!present_mask) || ((*present_mask)[i] != 0);
        if (present && !results[i].timestamps.empty()) {
            flat.insert(flat.end(), results[i].timestamps.begin(), results[i].timestamps.end());
        }
    }
    if (present_mask) {
        return nb::make_tuple(
            vec_to_numpy_1d(std::move(offsets)),
            vec_to_numpy_1d(std::move(flat)),
            vec_to_numpy_1d(std::move(null_mask)));
    }
    return nb::make_tuple(
        vec_to_numpy_1d(std::move(offsets)),
        vec_to_numpy_1d(std::move(flat)),
        nb::none());
}

nb::dict pack_within_bound_cols(
    const std::vector<NativeScenarioMetricsOut>& results,
    const WithinBoundOut NativeScenarioMetricsOut::*member) {
    const size_t n = results.size();
    std::vector<double> mx(n), mn(n), avg(n), p90(n);
    std::vector<uint8_t> wb(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& w = results[i].*member;
        mx[i] = w.max_val;
        mn[i] = w.min_val;
        avg[i] = w.mean_val;
        p90[i] = w.p90_val;
        wb[i] = w.within_bound ? 1U : 0U;
    }
    nb::dict d;
    d["max"] = vec_to_numpy_1d(std::move(mx));
    d["min"] = vec_to_numpy_1d(std::move(mn));
    d["mean"] = vec_to_numpy_1d(std::move(avg));
    d["p90"] = vec_to_numpy_1d(std::move(p90));
    d["wb"] = vec_to_numpy_1d(std::move(wb));
    d["ts"] = pack_f64_list_col(
        results,
        [member](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
            return {true, (r.*member).ts_values};
        },
        false);
    return d;
}

}  // namespace

void parse_native_scenario_spec_py(nb::tuple t, uint32_t orig_index, NativeScenarioSpec& s) {
    s.orig_index = orig_index;
    s.log_file = nb::cast<std::string>(t[0]);
    s.log_name = nb::cast<std::string>(t[1]);
    s.scenario_token = nb::cast<std::string>(t[2]);
    s.scenario_type = nb::cast<std::string>(t[3]);
    s.gpkg_path = nb::cast<std::string>(t[4]);
    s.planner_name = nb::cast<std::string>(t[5]);
    s.initial_lidar_timestamp = nb::cast<int64_t>(t[6]);
    s.has_extraction_info = nb::cast<bool>(t[7]);
    s.scenario_duration = nb::cast<double>(t[8]);
    s.extraction_offset = nb::cast<double>(t[9]);
    s.subsample_ratio = nb::cast<double>(t[10]);

    nb::tuple vp = nb::cast<nb::tuple>(t[11]);
    s.vehicle.width = nb::cast<double>(vp[0]);
    s.vehicle.length = nb::cast<double>(vp[1]);
    s.vehicle.height = nb::cast<double>(vp[2]);
    s.vehicle.wheel_base = nb::cast<double>(vp[3]);
    s.vehicle.rear_axle_to_center = nb::cast<double>(vp[4]);
    s.vehicle.cog_position_from_rear_axle = nb::cast<double>(vp[5]);
    s.vehicle.front_length = nb::cast<double>(vp[6]);
    s.vehicle.rear_length = nb::cast<double>(vp[7]);

    nb::tuple pl = nb::cast<nb::tuple>(t[12]);
    if (nb::len(pl) >= 8) {
        s.planner.target_velocity = nb::cast<double>(pl[0]);
        s.planner.min_gap_to_lead_agent = nb::cast<double>(pl[1]);
        s.planner.headway_time = nb::cast<double>(pl[2]);
        s.planner.accel_max = nb::cast<double>(pl[3]);
        s.planner.decel_max = nb::cast<double>(pl[4]);
        s.planner.planned_trajectory_samples = nb::cast<int>(pl[5]);
        s.planner.planned_trajectory_sample_interval = nb::cast<double>(pl[6]);
        s.planner.occupancy_map_radius = nb::cast<double>(pl[7]);
    }

    nb::tuple ct = nb::cast<nb::tuple>(t[13]);
    s.controller.q_lon = nb::cast<double>(ct[0]);
    s.controller.r_lon = nb::cast<double>(ct[1]);
    s.controller.q_lat[0] = nb::cast<double>(ct[2]);
    s.controller.q_lat[1] = nb::cast<double>(ct[3]);
    s.controller.q_lat[2] = nb::cast<double>(ct[4]);
    s.controller.r_lat = nb::cast<double>(ct[5]);
    s.controller.discretization_time = nb::cast<double>(ct[6]);
    s.controller.tracking_horizon = nb::cast<int>(ct[7]);
    s.controller.jerk_penalty = nb::cast<double>(ct[8]);
    s.controller.curvature_rate_penalty = nb::cast<double>(ct[9]);
    s.controller.initial_curvature_penalty = nb::cast<double>(ct[10]);
    s.controller.stopping_proportional_gain = nb::cast<double>(ct[11]);
    s.controller.stopping_velocity = nb::cast<double>(ct[12]);
    s.controller.max_steering_angle = nb::cast<double>(ct[13]);
    s.controller.accel_time_constant = nb::cast<double>(ct[14]);
    s.controller.steering_angle_time_constant = nb::cast<double>(ct[15]);

    nb::tuple ia = nb::cast<nb::tuple>(t[14]);
    s.idm_agents.enabled = nb::cast<bool>(ia[0]);
    if (s.idm_agents.enabled) {
        s.idm_agents.target_velocity = nb::cast<double>(ia[1]);
        s.idm_agents.min_gap_to_lead_agent = nb::cast<double>(ia[2]);
        s.idm_agents.headway_time = nb::cast<double>(ia[3]);
        s.idm_agents.accel_max = nb::cast<double>(ia[4]);
        s.idm_agents.decel_max = nb::cast<double>(ia[5]);
        s.idm_agents.minimum_path_length = nb::cast<double>(ia[6]);
        s.idm_agents.radius = nb::cast<double>(ia[7]);
        nb::list ol_types = nb::cast<nb::list>(ia[8]);
        s.idm_agents.open_loop_types_order.reserve(nb::len(ol_types));
        for (size_t oi = 0; oi < nb::len(ol_types); ++oi) {
            const int code = nb::cast<int>(ol_types[oi]);
            s.idm_agents.open_loop_types_order.push_back(static_cast<NativeObjType>(code));
        }
    }
    s.history_buffer_size = (nb::len(t) >= 16) ? nb::cast<int>(t[15]) : 0;
}

NativeMetricsConfig parse_native_metrics_config_py(nb::dict mcfg_dict) {
    NativeMetricsConfig mcfg{};
    mcfg.compute_metrics = nb::cast<bool>(mcfg_dict["compute_metrics"]);
    if (mcfg.compute_metrics) {
        mcfg.max_abs_mag_jerk = nb::cast<double>(mcfg_dict["max_abs_mag_jerk"]);
        mcfg.max_abs_lat_accel = nb::cast<double>(mcfg_dict["max_abs_lat_accel"]);
        mcfg.min_lon_accel = nb::cast<double>(mcfg_dict["min_lon_accel"]);
        mcfg.max_lon_accel = nb::cast<double>(mcfg_dict["max_lon_accel"]);
        mcfg.max_abs_lon_jerk = nb::cast<double>(mcfg_dict["max_abs_lon_jerk"]);
        mcfg.max_abs_yaw_accel = nb::cast<double>(mcfg_dict["max_abs_yaw_accel"]);
        mcfg.max_abs_yaw_rate = nb::cast<double>(mcfg_dict["max_abs_yaw_rate"]);
        mcfg.lane_change_max_fail_rate = nb::cast<double>(mcfg_dict["lane_change_max_fail_rate"]);
        mcfg.progress_score_threshold = nb::cast<double>(mcfg_dict["progress_score_threshold"]);
        mcfg.min_progress_threshold = nb::cast<double>(mcfg_dict["min_progress_threshold"]);
        mcfg.drivable_max_violation_threshold = nb::cast<double>(mcfg_dict["drivable_max_violation_threshold"]);
        mcfg.coll_max_vru = nb::cast<int>(mcfg_dict["coll_max_vru"]);
        mcfg.coll_max_vehicle = nb::cast<int>(mcfg_dict["coll_max_vehicle"]);
        mcfg.coll_max_object = nb::cast<int>(mcfg_dict["coll_max_object"]);
        mcfg.ttc_time_step_size = nb::cast<double>(mcfg_dict["ttc_time_step_size"]);
        mcfg.ttc_time_horizon = nb::cast<double>(mcfg_dict["ttc_time_horizon"]);
        mcfg.ttc_least_min_ttc = nb::cast<double>(mcfg_dict["ttc_least_min_ttc"]);
        mcfg.speed_max_violation_threshold = nb::cast<int>(mcfg_dict["speed_max_violation_threshold"]);
        mcfg.speed_max_overspeed_threshold = nb::cast<double>(mcfg_dict["speed_max_overspeed_threshold"]);
        mcfg.dd_compliance_threshold = nb::cast<double>(mcfg_dict["dd_compliance_threshold"]);
        mcfg.dd_violation_threshold = nb::cast<double>(mcfg_dict["dd_violation_threshold"]);
        mcfg.dd_time_horizon = nb::cast<double>(mcfg_dict["dd_time_horizon"]);
        if (mcfg_dict.contains("compute_mean_speed")) {
            mcfg.compute_mean_speed = nb::cast<bool>(mcfg_dict["compute_mean_speed"]);
        }
        if (mcfg_dict.contains("compute_l2_error")) {
            mcfg.compute_l2_error = nb::cast<bool>(mcfg_dict["compute_l2_error"]);
        }
        if (mcfg_dict.contains("l2_discount_factor")) {
            mcfg.l2_discount_factor = nb::cast<double>(mcfg_dict["l2_discount_factor"]);
        }
        if (mcfg_dict.contains("compute_l2_error_with_yaw")) {
            mcfg.compute_l2_error_with_yaw = nb::cast<bool>(mcfg_dict["compute_l2_error_with_yaw"]);
        }
        if (mcfg_dict.contains("l2_yaw_discount_factor")) {
            mcfg.l2_yaw_discount_factor = nb::cast<double>(mcfg_dict["l2_yaw_discount_factor"]);
        }
        if (mcfg_dict.contains("l2_yaw_heading_weight")) {
            mcfg.l2_yaw_heading_weight = nb::cast<double>(mcfg_dict["l2_yaw_heading_weight"]);
        }
    }
    return mcfg;
}

nb::dict run_native_eval_batch_py(
    nb::list specs_list,
    nb::dict mcfg_dict,
    bool math_exact,
    int num_threads) {
    // Initialize GEOS bridge on main Python thread before releasing GIL
    (void)ensure_geos_bridge();

    const size_t n_specs = nb::len(specs_list);
    std::vector<NativeScenarioSpec> specs(n_specs);
    for (size_t i = 0; i < n_specs; ++i) {
        parse_native_scenario_spec_py(nb::cast<nb::tuple>(specs_list[i]), static_cast<uint32_t>(i), specs[i]);
    }
    const NativeMetricsConfig mcfg = parse_native_metrics_config_py(mcfg_dict);

    const int n_thr = std::max(1, num_threads);
    std::vector<NativeScenarioMetricsOut> results(n_specs);
    bool all_maps_ok = true;
    std::string map_err;

    const char* prof_env = std::getenv("NUPLAN_FAST_PROFILE");
    const bool do_prof = (prof_env != nullptr && prof_env[0] == '1');
    const double t_batch_start = do_prof ? wall_time_seconds() : 0.0;
    double t_after_maps = t_batch_start;
    double t_after_exec = t_batch_start;
    std::atomic<uint64_t> db_us_total{0};
    std::atomic<uint64_t> sim_us_total{0};
    std::atomic<uint64_t> met_us_total{0};
    std::mutex prof_mtx;
    double max_scen_ms = 0.0;
    std::string max_scen_tok;

    {
        nb::gil_scoped_release release;

        // Stage 1: Deduplicate unique GPKG paths and preload all NativeCityMaps in parallel!
        std::vector<std::string> unique_gpkgs;
        std::unordered_map<std::string, size_t> gpkg_to_id;
        std::vector<size_t> spec_map_id(n_specs, 0);
        for (size_t i = 0; i < n_specs; ++i) {
            auto it = gpkg_to_id.find(specs[i].gpkg_path);
            if (it == gpkg_to_id.end()) {
                const size_t mid = unique_gpkgs.size();
                gpkg_to_id[specs[i].gpkg_path] = mid;
                unique_gpkgs.push_back(specs[i].gpkg_path);
                spec_map_id[i] = mid;
            } else {
                spec_map_id[i] = it->second;
            }
        }

        const size_t n_maps = unique_gpkgs.size();
        std::vector<std::shared_ptr<const NativeCityMap>> maps(n_maps);
        if (n_maps == 1) {
            maps[0] = get_or_load_native_city_map(unique_gpkgs[0], n_thr);
        } else if (n_maps > 1) {
            // Allocate threads proportionally to GPKG file size so huge maps (e.g. Las Vegas)
            // receive proportional parallelism instead of stalling behind smaller cities.
            std::vector<uint64_t> sizes(n_maps, 1);
            uint64_t total_sz = 0;
            for (size_t mi = 0; mi < n_maps; ++mi) {
                std::error_code ec;
                const auto fsz = std::filesystem::file_size(unique_gpkgs[mi], ec);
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
            std::vector<std::thread> map_threads;
            map_threads.reserve(n_maps);
            for (size_t mi = 0; mi < n_maps; ++mi) {
                const int mt = map_thrs[mi];
                map_threads.emplace_back([&, mi, mt]() {
                    maps[mi] = get_or_load_native_city_map(unique_gpkgs[mi], mt);
                });
            }
            for (auto& th : map_threads) th.join();
        }
        for (size_t mi = 0; mi < n_maps; ++mi) {
            if (!maps[mi]) {
                all_maps_ok = false;
                map_err = "Failed to load NativeCityMap: " + unique_gpkgs[mi];
                break;
            }
        }
        if (do_prof) t_after_maps = wall_time_seconds();

        if (all_maps_ok && n_specs > 0) {
            // Stage 2: Group specs by log_file, sorted largest-group-first (LPT scheduling!)
            struct DbGroup {
                std::string log_file;
                std::vector<size_t> spec_indices;
            };
            std::vector<DbGroup> groups;
            std::unordered_map<std::string, size_t> db_to_gid;
            for (size_t i = 0; i < n_specs; ++i) {
                auto it = db_to_gid.find(specs[i].log_file);
                if (it == db_to_gid.end()) {
                    db_to_gid[specs[i].log_file] = groups.size();
                    groups.push_back(DbGroup{specs[i].log_file, {i}});
                } else {
                    groups[it->second].spec_indices.push_back(i);
                }
            }
            std::sort(groups.begin(), groups.end(), [](const DbGroup& a, const DbGroup& b) noexcept {
                return a.spec_indices.size() > b.spec_indices.size();
            });

            auto run_one_scen = [&](size_t si, const NativeDbScenarioData& db_data) {
                auto& out = results[si];
                out.orig_index = static_cast<uint32_t>(si);
                const double t0 = wall_time_seconds();
                NativeSimHistory hist{};
                std::string sim_err;
                const auto& cmap = *maps[spec_map_id[si]];
                if (!run_native_simulation_single(specs[si], db_data, cmap, math_exact, hist, sim_err)) {
                    out.success = false;
                    out.error_msg = sim_err.empty() ? "Simulation failed" : sim_err;
                    out.start_time = t0;
                    out.end_time = wall_time_seconds();
                    return;
                }
                const double t1 = do_prof ? wall_time_seconds() : 0.0;
                if (mcfg.compute_metrics) {
                    if (!compute_native_metrics_single(specs[si], db_data, hist, cmap, mcfg, math_exact, out)) {
                        out.success = false;
                        out.start_time = t0;
                        out.end_time = wall_time_seconds();
                        return;
                    }
                } else {
                    out.success = true;
                }
                const double t2 = wall_time_seconds();
                out.start_time = t0;
                out.end_time = t2;
                if (do_prof) {
                    sim_us_total.fetch_add(static_cast<uint64_t>((t1 - t0) * 1e6), std::memory_order_relaxed);
                    met_us_total.fetch_add(static_cast<uint64_t>((t2 - t1) * 1e6), std::memory_order_relaxed);
                    const double ms = (t2 - t0) * 1e3;
                    if (ms > max_scen_ms) {
                        std::lock_guard<std::mutex> lk(prof_mtx);
                        if (ms > max_scen_ms) {
                            max_scen_ms = ms;
                            max_scen_tok = specs[si].scenario_token;
                        }
                    }
                }
            };

            // Unified work-stealing DB-loader + scenario-queue thread pool:
            //  - Every .db file is opened & scanned ONCE (zero redundant I/O).
            //  - Multi-scenario DBs fan out individual scenarios to ready_q immediately
            //    so giant DBs utilize ALL cores with ZERO straggler tail.
            //  - Threads prefer draining ready_q before loading new DBs -> bounded peak RAM,
            //    and each NativeDbScenarioData is destroyed the instant its scenario finishes.
            //  - Single-scenario DBs run inline with zero queue re-entry.
            const size_t n_groups = groups.size();
            const size_t workers = std::min<size_t>(static_cast<size_t>(n_thr), n_specs);
            struct ReadyScen {
                size_t si;
                NativeDbScenarioData data;
            };
            std::mutex q_mtx;
            std::condition_variable q_cv;
            std::deque<ReadyScen> ready_q;
            size_t next_gid = 0;
            size_t active_loaders = 0;

            auto worker_fn = [&]() {
                while (true) {
                    bool have_scen = false;
                    ReadyScen task{};
                    size_t claim_gid = n_groups;
                    {
                        std::unique_lock<std::mutex> lk(q_mtx);
                        while (true) {
                            if (!ready_q.empty()) {
                                task = std::move(ready_q.front());
                                ready_q.pop_front();
                                have_scen = true;
                                break;
                            }
                            if (next_gid < n_groups) {
                                claim_gid = next_gid++;
                                ++active_loaders;
                                break;
                            }
                            if (active_loaders == 0) {
                                return;
                            }
                            q_cv.wait(lk);
                        }
                    }

                    if (have_scen) {
                        run_one_scen(task.si, task.data);
                        continue;
                    }

                    const auto& grp = groups[claim_gid];
                    std::vector<const NativeScenarioSpec*> ptrs;
                    ptrs.reserve(grp.spec_indices.size());
                    for (size_t si : grp.spec_indices) ptrs.push_back(&specs[si]);
                    std::vector<NativeDbScenarioData> db_vec;
                    std::string db_err;
                    const double td0 = do_prof ? wall_time_seconds() : 0.0;
                    const bool ok = load_native_db_group(grp.log_file, ptrs, math_exact, db_vec, db_err);
                    if (do_prof) {
                        db_us_total.fetch_add(
                            static_cast<uint64_t>((wall_time_seconds() - td0) * 1e6), std::memory_order_relaxed);
                    }

                    if (!ok) {
                        const double now = wall_time_seconds();
                        for (size_t si : grp.spec_indices) {
                            results[si].orig_index = static_cast<uint32_t>(si);
                            results[si].success = false;
                            results[si].error_msg = db_err.empty() ? "DB load failed" : db_err;
                            results[si].start_time = now;
                            results[si].end_time = now;
                        }
                        {
                            std::lock_guard<std::mutex> lk(q_mtx);
                            --active_loaders;
                        }
                        q_cv.notify_all();
                        continue;
                    }

                    const size_t m = grp.spec_indices.size();
                    if (m > 1) {
                        {
                            std::lock_guard<std::mutex> lk(q_mtx);
                            for (size_t j = 1; j < m; ++j) {
                                ready_q.push_back(ReadyScen{grp.spec_indices[j], std::move(db_vec[j])});
                            }
                            --active_loaders;
                        }
                        q_cv.notify_all();
                    } else {
                        {
                            std::lock_guard<std::mutex> lk(q_mtx);
                            --active_loaders;
                        }
                        if (next_gid >= n_groups) q_cv.notify_all();
                    }
                    if (m >= 1) {
                        run_one_scen(grp.spec_indices[0], db_vec[0]);
                    }
                }
            };

            if (workers <= 1) {
                worker_fn();
            } else {
                std::vector<std::thread> threads;
                threads.reserve(workers);
                for (size_t w = 0; w < workers; ++w) threads.emplace_back(worker_fn);
                for (auto& th : threads) th.join();
            }
        }
        if (do_prof) t_after_exec = wall_time_seconds();
    }

    if (!all_maps_ok) {
        nb::dict err_out;
        err_out["ok"] = false;
        err_out["error"] = map_err;
        return err_out;
    }

    // Stage 3: Pack per-scenario RunnerReport fields + columnar NumPy metric arrays!
    nb::dict out;
    out["ok"] = true;

    bool all_ok = true;
    nb::list reports;
    for (size_t i = 0; i < n_specs; ++i) {
        const auto& r = results[i];
        if (!r.success) all_ok = false;
        reports.append(nb::make_tuple(r.success, r.error_msg, r.start_time, r.end_time));
    }
    out["reports"] = reports;
    out["all_succeeded"] = all_ok;

    if (!mcfg.compute_metrics || !all_ok || n_specs == 0) {
        out["metrics"] = nb::none();
        return out;
    }

    out["metrics"] = pack_native_metrics_dict_py(results, mcfg);
    if (do_prof) {
        const double t_end = wall_time_seconds();
        std::fprintf(
            stderr,
            "[native_eval_profile] n=%zu thr=%d map=%.1fms exec_wall=%.1fms pack=%.1fms | "
            "cpu_sum: db=%.1fms sim=%.1fms met=%.1fms | max_scen=%.1fms (%s)\n",
            n_specs,
            n_thr,
            (t_after_maps - t_batch_start) * 1e3,
            (t_after_exec - t_after_maps) * 1e3,
            (t_end - t_after_exec) * 1e3,
            static_cast<double>(db_us_total.load()) * 1e-3,
            static_cast<double>(sim_us_total.load()) * 1e-3,
            static_cast<double>(met_us_total.load()) * 1e-3,
            max_scen_ms,
            max_scen_tok.c_str());
    }
    return out;
}

nb::dict pack_native_metrics_dict_py(
    const std::vector<NativeScenarioMetricsOut>& results,
    const NativeMetricsConfig& mcfg) {
    const size_t n_specs = results.size();
    nb::dict m;
    // Shared timestamps list array
    m["timestamps_ts"] = pack_i64_list_col(results, nullptr);

    // 1. ego_lane_change
    {
        std::vector<int64_t> cnt(n_specs);
        std::vector<double> mx(n_specs, std::numeric_limits<double>::quiet_NaN());
        std::vector<double> avg(n_specs, std::numeric_limits<double>::quiet_NaN());
        std::vector<double> fr(n_specs, std::numeric_limits<double>::quiet_NaN());
        std::vector<uint8_t> bt(n_specs);
        std::vector<uint8_t> has_lc(n_specs, 0);
        for (size_t i = 0; i < n_specs; ++i) {
            cnt[i] = results[i].lc_count;
            bt[i] = results[i].lc_below_thresh ? 1U : 0U;
            if (results[i].lc_count > 0) {
                has_lc[i] = 1U;
                mx[i] = results[i].lc_max_dur;
                avg[i] = results[i].lc_avg_dur;
                fr[i] = results[i].lc_fail_ratio;
            }
        }
        nb::dict d;
        d["count"] = vec_to_numpy_1d(std::move(cnt));
        d["max_dur"] = vec_to_numpy_1d(std::move(mx));
        d["avg_dur"] = vec_to_numpy_1d(std::move(avg));
        d["fail_ratio"] = vec_to_numpy_1d(std::move(fr));
        d["below_thresh"] = vec_to_numpy_1d(std::move(bt));
        d["has_lc"] = vec_to_numpy_1d(std::move(has_lc));
        m["ego_lane_change"] = d;
    }

    // 2..7. 6 comfort within-bound metrics
    m["ego_jerk"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_jerk);
    m["ego_lat_acceleration"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_lat_accel);
    m["ego_lon_acceleration"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_lon_accel);
    m["ego_lon_jerk"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_lon_jerk);
    m["ego_yaw_acceleration"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_yaw_accel);
    m["ego_yaw_rate"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::ego_yaw_rate);

    // 8. ego_progress_along_expert_route
    {
        std::vector<uint8_t> has_r(n_specs, 0);
        std::vector<double> exp_tot(n_specs), ego_tot(n_specs, std::numeric_limits<double>::quiet_NaN()), ratio(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            has_r[i] = results[i].prog_has_route ? 1U : 0U;
            exp_tot[i] = results[i].prog_expert_total;
            if (results[i].prog_has_route) ego_tot[i] = results[i].prog_ego_total;
            ratio[i] = results[i].prog_ratio;
        }
        nb::dict d;
        d["timestamps_ts"] = pack_i64_list_col(results, &has_r);
        d["ts"] = pack_f64_list_col(
            results,
            [](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
                return {r.prog_has_route, r.prog_ts_values};
            },
            true);
        d["has_route"] = vec_to_numpy_1d(std::move(has_r));
        d["expert_total"] = vec_to_numpy_1d(std::move(exp_tot));
        d["ego_total"] = vec_to_numpy_1d(std::move(ego_tot));
        d["ratio"] = vec_to_numpy_1d(std::move(ratio));
        m["ego_progress_along_expert_route"] = d;
    }

    // 9. drivable_area_compliance + corners_in_drivable_area
    {
        std::vector<double> score(n_specs), corners_all(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            score[i] = results[i].driv_score;
            corners_all[i] = results[i].driv_corners_all;
        }
        nb::dict d;
        d["score"] = vec_to_numpy_1d(std::move(score));
        d["corners_all"] = vec_to_numpy_1d(std::move(corners_all));
        d["corners_ts"] = pack_f64_list_col(
            results,
            [](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
                return {true, r.driv_corners_ts};
            },
            false);
        m["drivable_area_compliance"] = d;
    }

    // 10. no_ego_at_fault_collisions
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<uint8_t> no_af(n_specs);
        std::vector<int64_t> tot(n_specs), vru(n_specs), veh(n_specs), obj(n_specs);
        std::vector<double> score(n_specs);
        std::vector<double> vru_mx(n_specs, qnan), vru_mn(n_specs, qnan), vru_av(n_specs, qnan);
        std::vector<double> veh_mx(n_specs, qnan), veh_mn(n_specs, qnan), veh_av(n_specs, qnan);
        std::vector<double> obj_mx(n_specs, qnan), obj_mn(n_specs, qnan), obj_av(n_specs, qnan);
        for (size_t i = 0; i < n_specs; ++i) {
            const auto& r = results[i];
            no_af[i] = r.coll_no_at_fault ? 1U : 0U;
            tot[i] = r.coll_total;
            vru[i] = r.coll_vru;
            veh[i] = r.coll_veh;
            obj[i] = r.coll_obj;
            score[i] = r.coll_score;
            if (r.coll_vru > 0) { vru_mx[i] = r.coll_vru_max; vru_mn[i] = r.coll_vru_min; vru_av[i] = r.coll_vru_mean; }
            if (r.coll_veh > 0) { veh_mx[i] = r.coll_veh_max; veh_mn[i] = r.coll_veh_min; veh_av[i] = r.coll_veh_mean; }
            if (r.coll_obj > 0) { obj_mx[i] = r.coll_obj_max; obj_mn[i] = r.coll_obj_min; obj_av[i] = r.coll_obj_mean; }
        }
        nb::dict d;
        d["no_at_fault"] = vec_to_numpy_1d(std::move(no_af));
        d["total"] = vec_to_numpy_1d(std::move(tot));
        d["vru"] = vec_to_numpy_1d(std::move(vru));
        d["veh"] = vec_to_numpy_1d(std::move(veh));
        d["obj"] = vec_to_numpy_1d(std::move(obj));
        d["score"] = vec_to_numpy_1d(std::move(score));
        d["vru_max"] = vec_to_numpy_1d(std::move(vru_mx));
        d["vru_min"] = vec_to_numpy_1d(std::move(vru_mn));
        d["vru_mean"] = vec_to_numpy_1d(std::move(vru_av));
        d["veh_max"] = vec_to_numpy_1d(std::move(veh_mx));
        d["veh_min"] = vec_to_numpy_1d(std::move(veh_mn));
        d["veh_mean"] = vec_to_numpy_1d(std::move(veh_av));
        d["obj_max"] = vec_to_numpy_1d(std::move(obj_mx));
        d["obj_min"] = vec_to_numpy_1d(std::move(obj_mn));
        d["obj_mean"] = vec_to_numpy_1d(std::move(obj_av));
        m["no_ego_at_fault_collisions"] = d;
    }

    // 11. time_to_collision_within_bound
    {
        std::vector<double> mn(n_specs), sc(n_specs);
        std::vector<uint8_t> wb(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            mn[i] = results[i].ttc_min;
            wb[i] = results[i].ttc_within_bound ? 1U : 0U;
            sc[i] = results[i].ttc_score;
        }
        nb::dict d;
        d["min"] = vec_to_numpy_1d(std::move(mn));
        d["wb"] = vec_to_numpy_1d(std::move(wb));
        d["score"] = vec_to_numpy_1d(std::move(sc));
        d["ts"] = pack_f64_list_col(
            results,
            [](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
                return {true, r.ttc_ts_values};
            },
            false);
        m["time_to_collision_within_bound"] = d;
    }

    // 12. speed_limit_compliance
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<int64_t> n_viol(n_specs);
        std::vector<double> mx(n_specs, qnan), mn(n_specs, qnan), avg(n_specs, qnan), sc(n_specs);
        std::vector<uint8_t> comp(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            const auto& r = results[i];
            n_viol[i] = r.spd_n_viol;
            comp[i] = r.spd_compliant ? 1U : 0U;
            sc[i] = r.spd_score;
            if (r.spd_n_viol > 0) {
                mx[i] = r.spd_max_viol;
                mn[i] = r.spd_min_viol;
                avg[i] = r.spd_mean_viol;
            }
        }
        nb::dict d;
        d["n_viol"] = vec_to_numpy_1d(std::move(n_viol));
        d["max_viol"] = vec_to_numpy_1d(std::move(mx));
        d["min_viol"] = vec_to_numpy_1d(std::move(mn));
        d["mean_viol"] = vec_to_numpy_1d(std::move(avg));
        d["compliant"] = vec_to_numpy_1d(std::move(comp));
        d["score"] = vec_to_numpy_1d(std::move(sc));
        d["ts"] = pack_f64_list_col(
            results,
            [](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
                return {true, r.spd_ts_values};
            },
            false);
        m["speed_limit_compliance"] = d;
    }

    // 13. ego_is_comfortable
    {
        std::vector<uint8_t> val(n_specs);
        std::vector<double> sc(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            val[i] = results[i].comfortable ? 1U : 0U;
            sc[i] = results[i].comfortable_score;
        }
        nb::dict d;
        d["val"] = vec_to_numpy_1d(std::move(val));
        d["score"] = vec_to_numpy_1d(std::move(sc));
        m["ego_is_comfortable"] = d;
    }

    // 14. ego_is_making_progress
    {
        std::vector<uint8_t> val(n_specs);
        std::vector<double> sc(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            val[i] = results[i].making_progress ? 1U : 0U;
            sc[i] = results[i].making_progress_score;
        }
        nb::dict d;
        d["val"] = vec_to_numpy_1d(std::move(val));
        d["score"] = vec_to_numpy_1d(std::move(sc));
        m["ego_is_making_progress"] = d;
    }

    // 15. driving_direction_compliance
    {
        std::vector<double> sc(n_specs), min_p(n_specs);
        for (size_t i = 0; i < n_specs; ++i) {
            sc[i] = results[i].dd_score;
            min_p[i] = results[i].dd_min_progress;
        }
        nb::dict d;
        d["score"] = vec_to_numpy_1d(std::move(sc));
        d["min_progress"] = vec_to_numpy_1d(std::move(min_p));
        d["ts"] = pack_f64_list_col(
            results,
            [](const NativeScenarioMetricsOut& r) -> std::pair<bool, const std::vector<double>&> {
                return {true, r.dd_ts_values};
            },
            false);
        m["driving_direction_compliance"] = d;
    }

    // 16..18. Optional stock common_metrics
    if (mcfg.compute_mean_speed) {
        std::vector<double> ms(n_specs);
        for (size_t i = 0; i < n_specs; ++i) ms[i] = results[i].mean_speed_val;
        nb::dict d;
        d["val"] = vec_to_numpy_1d(std::move(ms));
        m["ego_mean_speed"] = d;
    }
    if (mcfg.compute_l2_error) {
        m["ego_expert_L2_error"] = pack_within_bound_cols(results, &NativeScenarioMetricsOut::expert_l2_error);
    }
    if (mcfg.compute_l2_error_with_yaw) {
        m["ego_expert_L2_error_with_yaw"] =
            pack_within_bound_cols(results, &NativeScenarioMetricsOut::expert_l2_error_with_yaw);
    }

    return m;
}

}  // namespace nuplan_fast
