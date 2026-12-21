#pragma once
// Immutable, thread-safe C++20 NativeCityMap loaded directly from a nuPlan .gpkg file.
//
// Features:
// - Reads GPKG vector layers via MmapSqliteDb (zero-copy mmap B-tree) with bundled sqlite3 fallback.
// - Decodes GeoPackage StandardBinary WKB (Polygon, MultiPolygon, LineString, 2D/Z/M/ZM, LE/BE).
// - Reprojects WGS84 (EPSG:4326) -> UTM (EPSG:326xx / EPSG:327xx) using exact Karney (2011)
//   6th-order Transverse Mercator (matching PROJ/pyproj to ~1e-10 m across all 4 nuPlan cities).
// - Builds flat cache-friendly BVH spatial indices for Lanes, LaneConnectors, Roadblocks,
//   RoadblockConnectors, DrivableArea (4 sublayers), Intersections, and StopLines.
// - Immutable after construction -> shared read-only across all worker threads with ZERO locks!

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nuplan_fast {

// ---------------------------------------------------------------------------
// Compact immutable geometry primitives (UTM meters, float64)
// ---------------------------------------------------------------------------
struct NativeBBox {
    double minx{1e300};
    double miny{1e300};
    double maxx{-1e300};
    double maxy{-1e300};

    [[nodiscard]] inline bool contains_pt(double x, double y) const noexcept {
        return x >= minx && x <= maxx && y >= miny && y <= maxy;
    }

    [[nodiscard]] inline bool overlaps(const NativeBBox& o) const noexcept {
        return maxx >= o.minx && minx <= o.maxx && maxy >= o.miny && miny <= o.maxy;
    }

    [[nodiscard]] inline double dist_sq_to_pt(double x, double y) const noexcept {
        double dx = 0.0;
        if (x < minx) dx = minx - x;
        else if (x > maxx) dx = x - maxx;
        double dy = 0.0;
        if (y < miny) dy = miny - y;
        else if (y > maxy) dy = y - maxy;
        return dx * dx + dy * dy;
    }

    inline void expand(double x, double y) noexcept {
        if (x < minx) minx = x;
        if (y < miny) miny = y;
        if (x > maxx) maxx = x;
        if (y > maxy) maxy = y;
    }

    inline void expand(const NativeBBox& o) noexcept {
        if (o.minx < minx) minx = o.minx;
        if (o.miny < miny) miny = o.miny;
        if (o.maxx > maxx) maxx = o.maxx;
        if (o.maxy > maxy) maxy = o.maxy;
    }
};

// Flat ring/polygon storage: all vertices live in NativeCityMap::poly_xy (interleaved x,y).
// Each ring is [pt_start, pt_end) in poly_xy (pair indices, closed ring: first == last).
// Each simple polygon part is [ring_start, ring_end) where ring_start is exterior and rest are holes.
// A MultiPolygon has [part_start, part_end) simple polygon parts.
struct NativeRing {
    uint32_t pt_start{0};
    uint32_t pt_count{0};
    NativeBBox bbox{};
};

struct NativePolyPart {
    uint32_t ring_start{0};
    uint32_t ring_count{0};
    NativeBBox bbox{};
};

struct NativePolygonRef {
    uint32_t part_start{0};
    uint32_t part_count{0};
    NativeBBox bbox{};
};

// Baseline polyline: vertices live in NativeCityMap::line_xy / line_cum_s / line_headings.
struct NativeBaseline {
    int64_t fid{0};
    uint32_t pt_start{0};
    uint32_t pt_count{0};
    double total_length{0.0};
    NativeBBox bbox{};
};

// Flat binary BVH node for fast O(log N) point-in-polygon and nearest-polygon queries.
struct NativeBvhNode {
    NativeBBox bbox{};
    int32_t left{-1};   // >= 0: child node index; < 0: leaf
    int32_t right{-1};  // if leaf: item_start = -(left + 1), item_count = right
};

struct NativeBvh {
    std::vector<NativeBvhNode> nodes;
    std::vector<uint32_t> items;  // indices into the target array (e.g. lane_idx)

    void build(const std::vector<NativeBBox>& item_bboxes);

    template <typename Fn>
    void query_point(double x, double y, Fn&& fn) const noexcept {
        if (nodes.empty()) return;
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const auto& n = nodes[static_cast<size_t>(stack[--sp])];
            if (!n.bbox.contains_pt(x, y)) continue;
            if (n.left < 0) {
                const uint32_t start = static_cast<uint32_t>(-(n.left + 1));
                const uint32_t count = static_cast<uint32_t>(n.right);
                for (uint32_t i = 0; i < count; ++i) {
                    if (!fn(items[start + i])) return;
                }
            } else {
                stack[sp++] = n.right;
                stack[sp++] = n.left;
            }
        }
    }

    template <typename Fn>
    void query_bbox(const NativeBBox& qb, Fn&& fn) const noexcept {
        if (nodes.empty()) return;
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const auto& n = nodes[static_cast<size_t>(stack[--sp])];
            if (!n.bbox.overlaps(qb)) continue;
            if (n.left < 0) {
                const uint32_t start = static_cast<uint32_t>(-(n.left + 1));
                const uint32_t count = static_cast<uint32_t>(n.right);
                for (uint32_t i = 0; i < count; ++i) {
                    if (!fn(items[start + i])) return;
                }
            } else {
                stack[sp++] = n.right;
                stack[sp++] = n.left;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Map semantic objects (compact flat structs, sorted by fid ASC matching GPKG)
// ---------------------------------------------------------------------------
// Unified graph edge id encoding:
//   is_lane = (edge_id < n_lanes)
//   if lane: idx = edge_id
//   if lane_connector: lc_idx = edge_id - n_lanes
struct NativeLane {
    int64_t fid{0};
    int64_t roadblock_fid{0};
    int32_t roadblock_idx{-1};
    int32_t lane_index{0};
    int32_t baseline_idx{-1};
    double speed_limit_mps{0.0};
    bool has_speed_limit{false};
    NativePolygonRef poly{};
    // Adjacency in exact GPKG ORDER BY fid ASC order
    uint32_t out_lc_start{0};
    uint32_t out_lc_count{0};
    uint32_t in_lc_start{0};
    uint32_t in_lc_count{0};
};

struct NativeLaneConnector {
    int64_t fid{0};
    int64_t rbc_fid{0};
    int64_t poly_rowid{INT64_MAX};  // gen_lane_connectors_scaled_width_polygons rowid order
    int32_t rbc_idx{-1};
    int32_t in_lane_idx{-1};   // exit_lane_fid (lane exiting INTO this LC -> LC.incoming_edges)
    int32_t out_lane_idx{-1};  // entry_lane_fid (lane this LC enters -> LC.outgoing_edges)
    int32_t baseline_idx{-1};
    double speed_limit_mps{0.0};
    bool has_speed_limit{false};
    bool has_traffic_lights{false};
    NativePolygonRef poly{};   // from gen_lane_connectors_scaled_width_polygons!
    // Resolved stop lines (exact match to NuPlanLaneConnector.stop_lines!)
    uint32_t sl_start{0};
    uint32_t sl_count{0};
};

struct NativeRoadblock {
    int64_t fid{0};
    bool is_connector{false};  // false = lane_groups_polygons, true = lane_group_connectors
    NativePolygonRef poly{};
    uint32_t edge_start{0};    // indices into rb_interior_edges (unified edge_id)
    uint32_t edge_count{0};
};

struct NativeStopLine {
    int64_t fid{0};
    NativePolygonRef poly{};
};

// ---------------------------------------------------------------------------
// Immutable read-only City Map
// ---------------------------------------------------------------------------
class NativeCityMap {
public:
    std::string gpkg_path;
    int utm_zone{0};
    bool utm_north{true};

    // Flat geometry arenas
    std::vector<double> poly_xy;       // [2 * pt]
    std::vector<NativeRing> rings;
    std::vector<NativePolyPart> parts;

    std::vector<double> line_xy;       // [2 * pt]
    std::vector<double> line_cum_s;    // [pt]
    std::vector<double> line_headings; // [pt]
    std::vector<NativeBaseline> baselines;

    // Semantic entities (sorted by fid ASC)
    std::vector<NativeLane> lanes;
    std::vector<NativeLaneConnector> lane_connectors;
    std::vector<NativeRoadblock> roadblocks;           // [0..n_rb) = ROADBLOCK, [n_rb..total) = ROADBLOCK_CONNECTOR
    uint32_t num_roadblocks{0};
    std::vector<NativeStopLine> stop_lines;
    std::vector<NativePolygonRef> drivable_polys;      // road_segments + intersections + generic_drivable + carpark
    std::vector<NativePolygonRef> intersection_polys;  // intersections only

    // Flat adjacency pools
    std::vector<uint32_t> lane_out_lcs;      // lc indices
    std::vector<uint32_t> lane_in_lcs;       // lc indices
    std::vector<uint32_t> rb_interior_edges; // unified edge_ids (0..n_lanes-1 = lane, n_lanes+ = lc)
    std::vector<uint32_t> lc_stop_lines;     // indices into stop_lines

    // Fast FID -> index lookup tables
    std::unordered_map<int64_t, uint32_t> lane_fid_to_idx;
    std::unordered_map<int64_t, uint32_t> lc_fid_to_idx;
    std::unordered_map<int64_t, uint32_t> rb_fid_to_idx;
    std::unordered_map<int64_t, uint32_t> rbc_fid_to_idx;
    std::unordered_map<int64_t, uint32_t> sl_fid_to_idx;

    // Spatial BVHs
    NativeBvh lane_bvh;
    NativeBvh lc_bvh;
    NativeBvh drivable_bvh;
    NativeBvh intersection_bvh;

    // Load map from GPKG file using optional parallel threads for WKB + UTM projection.
    [[nodiscard]] bool load_from_gpkg(const std::string& path, int num_threads = 1);

    // Exact WGS84 -> UTM projection (Karney 2011 6th-order, matching PROJ/pyproj to ~1e-10 m)
    static void wgs84_to_utm(double lon_deg, double lat_deg, int zone, bool north, double& out_e, double& out_n) noexcept;
    static bool parse_utm_epsg(std::string_view crs_str, int& zone, bool& north) noexcept;

    // Exact geometry predicates (matching Shapely/GEOS semantics: strictly interior contains!)
    [[nodiscard]] bool ring_contains_strict(const NativeRing& r, double x, double y, bool& on_boundary) const noexcept;
    [[nodiscard]] bool poly_contains_point(const NativePolygonRef& pref, double x, double y) const noexcept;
    [[nodiscard]] double poly_distance_to_point(const NativePolygonRef& pref, double x, double y, double ub = 1e300) const noexcept;
    [[nodiscard]] bool poly_intersects_linestring(const NativePolygonRef& pref, const NativeBaseline& bl) const noexcept;
    [[nodiscard]] bool poly_intersects_obb(
        const NativePolygonRef& pref, double cx, double cy, double hx, double hy, double ux, double uy) const noexcept;
    [[nodiscard]] double poly_distance_to_obb(
        const NativePolygonRef& pref, double cx, double cy, double hx, double hy, double ux, double uy,
        double max_dist = 1e300) const noexcept;

    // Map queries matching NuPlanMap semantics 100%
    [[nodiscard]] bool is_in_drivable_area(double x, double y) const noexcept;
    [[nodiscard]] bool is_in_intersection(double x, double y) const noexcept;
    [[nodiscard]] bool is_in_lanes(double x, double y) const noexcept;
    [[nodiscard]] int32_t get_one_lane_at(double x, double y) const noexcept;
    void get_all_lanes_at(double x, double y, std::vector<uint32_t>& out) const;
    void get_all_lcs_at(double x, double y, std::vector<uint32_t>& out) const;
    [[nodiscard]] double distance_to_nearest_drivable(double x, double y) const noexcept;

    // Unified edge helpers (edge_id < lanes.size() -> Lane, else LaneConnector)
    [[nodiscard]] inline bool is_lane_edge(uint32_t eid) const noexcept { return eid < lanes.size(); }
    [[nodiscard]] inline int64_t edge_fid(uint32_t eid) const noexcept {
        return (eid < lanes.size()) ? lanes[eid].fid : lane_connectors[eid - lanes.size()].fid;
    }
    [[nodiscard]] inline int32_t edge_rb_idx(uint32_t eid) const noexcept {
        return (eid < lanes.size()) ? lanes[eid].roadblock_idx : lane_connectors[eid - lanes.size()].rbc_idx;
    }
    [[nodiscard]] inline int64_t edge_rb_fid(uint32_t eid) const noexcept {
        return (eid < lanes.size()) ? lanes[eid].roadblock_fid : lane_connectors[eid - lanes.size()].rbc_fid;
    }
    [[nodiscard]] inline int32_t edge_baseline_idx(uint32_t eid) const noexcept {
        return (eid < lanes.size()) ? lanes[eid].baseline_idx : lane_connectors[eid - lanes.size()].baseline_idx;
    }
    [[nodiscard]] inline const NativePolygonRef& edge_poly(uint32_t eid) const noexcept {
        return (eid < lanes.size()) ? lanes[eid].poly : lane_connectors[eid - lanes.size()].poly;
    }
    [[nodiscard]] inline bool edge_contains_point(uint32_t eid, double x, double y) const noexcept {
        return poly_contains_point(edge_poly(eid), x, y);
    }

    // Baseline path queries (matching NuPlanPolylineMapObject & route_extractor!)
    [[nodiscard]] double baseline_project_point(int32_t bl_idx, double x, double y, bool math_exact = false) const noexcept;
    void baseline_interpolate(int32_t bl_idx, double s, double& out_x, double& out_y) const noexcept;
    void baseline_nearest_pose(int32_t bl_idx, double x, double y, double& out_x, double& out_y, double& out_h, double& out_s) const noexcept;
    [[nodiscard]] double baseline_curvature_at(int32_t bl_idx, double s, double dist_curv = 2.0) const noexcept;
};

// Process-wide file-identity-validated cache of loaded NativeCityMaps (shared read-only across threads)
[[nodiscard]] std::shared_ptr<const NativeCityMap> get_or_load_native_city_map(
    const std::string& gpkg_path, int num_threads = 1);
void clear_native_city_map_cache();

}  // namespace nuplan_fast
