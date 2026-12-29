#pragma once
// C++20 GIL-free ML feature extractors (VectorSetMap, VectorMap, Agents, GenericAgents, Raster)
// and NativeCityMap direct query bindings for custom model / custom planner evaluation.

#include "native_eval.hpp"
#include "native_map.hpp"

#include <nanobind/nanobind.h>

#include <cstdint>
#include <vector>

namespace nuplan_fast {

struct RawObsFrameView {
    const NativeBoxObj* objs{nullptr};
    size_t count{0};
};

// Zero-copy C++20 Agents / GenericAgents feature extractor directly from NativeBoxObj frame views.
// Computes ego-relative pose and velocity transforms in float64 (eliminating upstream float32 UTM truncation).
nanobind::tuple extract_agents_features_from_views_py(
    const double* ego_f64,        // [T, 7]: x, y, h, vx, vy, ax, ay
    const int64_t* timestamps_us, // [T]
    size_t n_frames,
    const std::vector<RawObsFrameView>& frames,
    const std::vector<uint8_t>& want_types,
    bool generic_mode,
    bool math_exact);

// Zero-copy C++20 Raster agent box quad generator (int32[K, 4, 2] shifted pixels) directly from NativeBoxObj.
nanobind::object extract_raster_agents_quads_from_view_py(
    double ego_ra_x,
    double ego_ra_y,
    double ego_ra_h,
    double xmin,
    double xmax,
    double ymin,
    double ymax,
    int width,
    int height,
    int bit_shift,
    const NativeBoxObj* objs,
    size_t n_objs);

// Direct GIL-free C++20 4-channel RasterFeatureBuilder renderer (ego, agents, roadmap, baseline)
// directly from NativeCityMap + NativeBoxObj view (float64 transforms, fused vertical flip).
nanobind::object render_raster_from_view_py(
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
    int ego_rear_px,
    const NativeBoxObj* objs,
    size_t n_objs,
    int num_threads);

void register_native_features(nanobind::module_& m);

}  // namespace nuplan_fast
