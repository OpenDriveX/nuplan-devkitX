#pragma once
// Shared C++20 data structures and entrypoints for the GIL-free Native Evaluation Engine
// (DB loading + closed-loop NR/R simulation + all 15 closed-loop metrics).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "native_map.hpp"

namespace nuplan_fast {

// Matches nuplan.common.actor_state.tracked_objects_types.TrackedObjectType integer values
enum class NativeObjType : uint8_t {
    VEHICLE = 0,
    PEDESTRIAN = 1,
    BICYCLE = 2,
    TRAFFIC_CONE = 3,
    BARRIER = 4,
    CZONE_SIGN = 5,
    GENERIC_OBJECT = 6,
    EGO = 7,
};

[[nodiscard]] inline bool is_agent_obj_type(NativeObjType t) noexcept {
    return t == NativeObjType::VEHICLE || t == NativeObjType::PEDESTRIAN || t == NativeObjType::BICYCLE;
}

enum class NativeTlStatus : uint8_t {
    GREEN = 0,
    YELLOW = 1,
    RED = 2,
    UNKNOWN = 3,
};

struct NativeVehicleParams {
    double width{2.297};
    double length{5.176};
    double height{1.777};
    double wheel_base{3.089};
    double rear_axle_to_center{1.461};
    double cog_position_from_rear_axle{1.67};
    double front_length{4.049};
    double rear_length{1.127};
};

// Full kinematic & dynamic EgoState (matches nuplan EgoState + CarFootprint + DynamicCarState to 0 ULP)
struct NativeEgoState {
    int64_t time_us{0};
    double ra_x{0.0};
    double ra_y{0.0};
    double ra_h{0.0};
    double cx{0.0};
    double cy{0.0};
    double vx_ra{0.0};
    double vy_ra{0.0};
    double ax_ra{0.0};
    double ay_ra{0.0};
    double tire_sa{0.0};
    double tire_sr{0.0};
    double ang_vel{0.0};
    double ang_acc{0.0};

    [[nodiscard]] inline double speed() const noexcept {
        return (vy_ra == 0.0) ? std::fabs(vx_ra) : std::hypot(vx_ra, vy_ra);
    }

    [[nodiscard]] inline double accel_mag() const noexcept {
        return (ay_ra == 0.0) ? std::fabs(ax_ra) : std::hypot(ax_ra, ay_ra);
    }

    [[nodiscard]] inline double center_ax(double r) const noexcept {
        return (ax_ra + r * (ang_vel * ang_vel)) + r * ang_acc;
    }

    [[nodiscard]] inline double center_ay() const noexcept {
        return ay_ra;
    }
};

// Compact 16-byte track token + oriented box + velocity (zero heap allocation!)
struct NativeBoxObj {
    uint64_t track_lo{0};
    uint64_t track_hi{0};
    double cx{0.0};
    double cy{0.0};
    double yaw{0.0};
    double width{0.0};
    double length{0.0};
    double height{0.0};
    double vx{0.0};
    double vy{0.0};
    NativeObjType type{NativeObjType::GENERIC_OBJECT};
    bool is_agent{false};

    [[nodiscard]] inline double speed() const noexcept {
        if (!is_agent) return 0.0;
        return (vy == 0.0) ? std::fabs(vx) : std::hypot(vx, vy);
    }
};

struct NativeTlEntry {
    int64_t lc_fid{0};
    NativeTlStatus status{NativeTlStatus::UNKNOWN};
};

// All DB data needed to simulate & evaluate ONE NuPlanScenario
struct NativeDbScenarioData {
    std::vector<int64_t> timestamps;      // [N] lidar_pc timestamps (us)
    std::vector<NativeEgoState> expert;   // [N] expert EgoStates
    std::vector<int64_t> route_rb_fids;   // scene.roadblock_ids
    bool has_mission_goal{false};
    double goal_x{0.0};
    double goal_y{0.0};
    double goal_h{0.0};

    // CSR per-frame traffic light statuses (len = N + 1)
    std::vector<uint32_t> tl_offsets;
    std::vector<NativeTlEntry> tl_entries;

    // CSR per-frame tracked objects in exact SQLite row order (len = N + 1)
    std::vector<uint32_t> obj_offsets;
    std::vector<NativeBoxObj> objs;
};

struct NativePlannerConfig {
    double target_velocity{10.0};
    double min_gap_to_lead_agent{1.0};
    double headway_time{1.5};
    double accel_max{1.0};
    double decel_max{2.0};
    int planned_trajectory_samples{16};
    double planned_trajectory_sample_interval{0.5};
    double occupancy_map_radius{40.0};
};

struct NativeControllerConfig {
    double q_lon{10.0};
    double r_lon{1.0};
    double q_lat[3]{1.0, 10.0, 0.0};
    double r_lat{1.0};
    double discretization_time{0.1};
    int tracking_horizon{10};
    double jerk_penalty{1e-4};
    double curvature_rate_penalty{1e-2};
    double initial_curvature_penalty{1e-10};
    double stopping_proportional_gain{0.5};
    double stopping_velocity{0.2};
    double max_steering_angle{1.0471975511965976};  // pi / 3
    double accel_time_constant{0.2};
    double steering_angle_time_constant{0.05};
};

struct NativeIdmAgentsConfig {
    bool enabled{false};
    double target_velocity{10.0};
    double min_gap_to_lead_agent{1.0};
    double headway_time{1.5};
    double accel_max{1.0};
    double decel_max{2.0};
    double minimum_path_length{20.0};
    double radius{100.0};
    uint32_t open_loop_type_mask{0};
    std::vector<NativeObjType> open_loop_types_order;
};

// Configurable thresholds/names for all 15 closed-loop metrics (populated from Python MetricsEngine)
struct NativeMetricsConfig {
    bool compute_metrics{true};
    // Comfort / WithinBound thresholds
    double max_abs_mag_jerk{8.37};
    double max_abs_lat_accel{4.89};
    double min_lon_accel{-4.05};
    double max_lon_accel{2.40};
    double max_abs_lon_jerk{4.13};
    double max_abs_yaw_accel{1.93};
    double max_abs_yaw_rate{0.95};
    // Route / lane change / progress
    double lane_change_max_fail_rate{0.3};
    double progress_score_threshold{2.0};
    double min_progress_threshold{0.2};
    // Drivable area
    double drivable_max_violation_threshold{0.3};
    // Collisions
    int coll_max_vru{0};
    int coll_max_vehicle{0};
    int coll_max_object{1};
    // TTC
    double ttc_time_step_size{0.1};
    double ttc_time_horizon{1.0};
    double ttc_least_min_ttc{0.95};
    // Speed limit
    int speed_max_violation_threshold{0};
    double speed_max_overspeed_threshold{2.23};
    // Driving direction
    double dd_compliance_threshold{2.0};
    double dd_violation_threshold{6.0};
    double dd_time_horizon{1.0};
};

struct NativeScenarioSpec {
    uint32_t orig_index{0};
    std::string log_file;
    std::string log_name;
    std::string scenario_token;
    std::string scenario_type;
    std::string gpkg_path;
    std::string planner_name;
    int64_t initial_lidar_timestamp{0};
    bool has_extraction_info{true};
    double scenario_duration{15.0};
    double extraction_offset{-2.0};
    double subsample_ratio{0.5};
    NativeVehicleParams vehicle{};
    NativePlannerConfig planner{};
    NativeControllerConfig controller{};
    NativeIdmAgentsConfig idm_agents{};
};

// Recorded closed-loop simulation history (zero Python objects!)
struct NativeSimHistory {
    std::vector<NativeEgoState> ego_states;  // [N] simulated ego states
    // When IDMAgents (R mode) is active, simulated observations per step are stored here (CSR, len=N+1).
    // When TracksObservation (NR mode) is active, obs_from_db == true and metrics read directly from db.objs!
    bool obs_from_db{true};
    std::vector<uint32_t> sim_obj_offsets;
    std::vector<NativeBoxObj> sim_objs;
};

// Compact output of all 15 closed-loop metrics for ONE scenario (16 metric rows incl. corners_in_drivable_area)
struct WithinBoundOut {
    double max_val{0.0};
    double min_val{0.0};
    double mean_val{0.0};
    double p90_val{0.0};
    bool within_bound{true};
    std::vector<double> ts_values;
};

struct NativeScenarioMetricsOut {
    uint32_t orig_index{0};
    bool success{false};
    std::string error_msg;
    double start_time{0.0};
    double end_time{0.0};

    // Shared timestamps [N]
    std::vector<int64_t> timestamps;

    // 1. ego_lane_change
    int64_t lc_count{0};
    double lc_max_dur{0.0};
    double lc_avg_dur{0.0};
    double lc_fail_ratio{0.0};
    bool lc_below_thresh{true};

    // 2..7. 6 comfort within-bound metrics
    WithinBoundOut ego_jerk{};
    WithinBoundOut ego_lat_accel{};
    WithinBoundOut ego_lon_accel{};
    WithinBoundOut ego_lon_jerk{};
    WithinBoundOut ego_yaw_accel{};
    WithinBoundOut ego_yaw_rate{};

    // 8. ego_progress_along_expert_route
    bool prog_has_route{false};
    double prog_expert_total{0.0};
    double prog_ego_total{0.0};
    double prog_ratio{1.0};
    std::vector<double> prog_ts_values;

    // 9. drivable_area_compliance (+ corners_in_drivable_area)
    double driv_score{1.0};
    double driv_corners_all{1.0};
    std::vector<double> driv_corners_ts;

    // 10. no_ego_at_fault_collisions
    bool coll_no_at_fault{true};
    int64_t coll_total{0};
    int64_t coll_vru{0};
    int64_t coll_veh{0};
    int64_t coll_obj{0};
    double coll_vru_max{0.0}, coll_vru_min{0.0}, coll_vru_mean{0.0};
    double coll_veh_max{0.0}, coll_veh_min{0.0}, coll_veh_mean{0.0};
    double coll_obj_max{0.0}, coll_obj_min{0.0}, coll_obj_mean{0.0};
    double coll_score{1.0};

    // 11. time_to_collision_within_bound
    double ttc_min{0.0};
    bool ttc_within_bound{true};
    double ttc_score{1.0};
    std::vector<double> ttc_ts_values;

    // 12. speed_limit_compliance
    int64_t spd_n_viol{0};
    double spd_max_viol{0.0};
    double spd_min_viol{0.0};
    double spd_mean_viol{0.0};
    bool spd_compliant{true};
    double spd_score{1.0};
    std::vector<double> spd_ts_values;

    // 13. ego_is_comfortable
    bool comfortable{true};
    double comfortable_score{1.0};

    // 14. ego_is_making_progress
    bool making_progress{true};
    double making_progress_score{1.0};

    // 15. driving_direction_compliance
    double dd_score{1.0};
    double dd_min_progress{0.0};
    std::vector<double> dd_ts_values;
};

// ---------------------------------------------------------------------------
// Component entrypoints (pure GIL-free C++20)
// ---------------------------------------------------------------------------
// Load a group of scenarios sharing the same SQLite .db file in one mmap pass (with sqlite3 fallback).
bool load_native_db_group(
    const std::string& log_file,
    const std::vector<const NativeScenarioSpec*>& specs,
    bool math_exact,
    std::vector<NativeDbScenarioData>& out_data,
    std::string& err_out);

// Run 1 closed-loop simulation (NR or R) in pure C++20.
bool run_native_simulation_single(
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeCityMap& cmap,
    bool math_exact,
    NativeSimHistory& out_hist,
    std::string& err_out);

// Compute all 15 closed-loop metrics on a simulated history + NativeCityMap in pure C++20.
bool compute_native_metrics_single(
    const NativeScenarioSpec& spec,
    const NativeDbScenarioData& db,
    const NativeSimHistory& hist,
    const NativeCityMap& cmap,
    const NativeMetricsConfig& mcfg,
    bool math_exact,
    NativeScenarioMetricsOut& out);

}  // namespace nuplan_fast
