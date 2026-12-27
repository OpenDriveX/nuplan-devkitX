// Immutable, thread-safe C++20 NativeCityMap implementation (GPKG mmap + WKB + Karney UTM + BVH).
#include "native_map.hpp"
#include "sqlite_mmap_reader.hpp"
#include "sqlite3.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

namespace nuplan_fast {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDeg2Rad = kPi / 180.0;

// ---------------------------------------------------------------------------
// File identity for safe read-only process-wide cache invalidation
// ---------------------------------------------------------------------------
struct MapFileIdent {
    uint64_t dev{0};
    uint64_t ino{0};
    int64_t size{0};
    int64_t mtime_sec{0};
    int64_t mtime_nsec{0};
    bool has_sidecar{false};

    bool operator==(const MapFileIdent&) const = default;
};

[[nodiscard]] bool stat_map_ident(const std::string& path, MapFileIdent& out) noexcept {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return false;
    out.dev = static_cast<uint64_t>(st.st_dev);
    out.ino = static_cast<uint64_t>(st.st_ino);
    out.size = static_cast<int64_t>(st.st_size);
#if defined(__APPLE__)
    out.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    out.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#elif defined(_WIN32)
    out.mtime_sec = static_cast<int64_t>(st.st_mtime);
    out.mtime_nsec = 0;
#else
    out.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    out.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    struct stat sc{};
    std::string wp = path + "-wal";
    std::string jp = path + "-journal";
    out.has_sidecar = (stat(wp.c_str(), &sc) == 0) || (stat(jp.c_str(), &sc) == 0);
    return true;
}

// ---------------------------------------------------------------------------
// GeoPackage StandardBinary WKB decoder (LE/BE, 2D/Z/M/ZM, Line/Poly/MultiPoly)
// ---------------------------------------------------------------------------
struct DecodedRing {
    std::vector<double> xy;  // interleaved x, y (projected UTM)
    NativeBBox bbox{};
};

struct DecodedPolyPart {
    std::vector<DecodedRing> rings;  // [0]=exterior, [1..]=holes
    NativeBBox bbox{};
};

struct DecodedPolygon {
    std::vector<DecodedPolyPart> parts;
    NativeBBox bbox{};
};

struct DecodedLine {
    std::vector<double> xy;
    NativeBBox bbox{};
};

inline uint32_t read_u32_order(const uint8_t* p, bool le) noexcept {
    if (le) {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline double read_f64_order(const uint8_t* p, bool le) noexcept {
    uint64_t u = 0;
    if (le) {
        std::memcpy(&u, p, 8);
        if constexpr (std::endian::native == std::endian::big) {
            u = ((u & 0xFFULL) << 56) | ((u & 0xFF00ULL) << 40) | ((u & 0xFF0000ULL) << 24) |
                ((u & 0xFF000000ULL) << 8) | ((u >> 8) & 0xFF000000ULL) | ((u >> 24) & 0xFF0000ULL) |
                ((u >> 40) & 0xFF00ULL) | ((u >> 56) & 0xFFULL);
        }
    } else {
        u = (static_cast<uint64_t>(p[0]) << 56) | (static_cast<uint64_t>(p[1]) << 48) |
            (static_cast<uint64_t>(p[2]) << 40) | (static_cast<uint64_t>(p[3]) << 32) |
            (static_cast<uint64_t>(p[4]) << 24) | (static_cast<uint64_t>(p[5]) << 16) |
            (static_cast<uint64_t>(p[6]) << 8) | static_cast<uint64_t>(p[7]);
    }
    return std::bit_cast<double>(u);
}

inline bool strip_gpkg_header(const uint8_t*& p, const uint8_t* end) noexcept {
    static constexpr uint32_t kEnvSizes[5] = {0, 32, 48, 48, 64};
    if (!p || end - p < 8) return false;
    if (p[0] != 0x47 || p[1] != 0x50) return false;  // 'GP'
    const uint8_t flags = p[3];
    const uint8_t env_ind = (flags >> 1) & 0x07U;
    if (env_ind > 4) return false;
    const uint32_t off = 8U + kEnvSizes[env_ind];
    if (p + off >= end) return false;
    p += off;
    return true;
}

inline bool parse_wkb_header(
    const uint8_t*& p, const uint8_t* end, bool& le, uint32_t& base_type, uint32_t& coord_stride) noexcept {
    if (end - p < 5) return false;
    const uint8_t bo = *p++;
    if (bo != 0 && bo != 1) return false;
    le = (bo == 1);
    uint32_t wt = read_u32_order(p, le);
    p += 4;
    bool has_z = false, has_m = false;
    if (wt & 0x80000000U) {
        has_z = true;
        wt &= ~0x80000000U;
    }
    if (wt & 0x40000000U) {
        has_m = true;
        wt &= ~0x40000000U;
    }
    if (wt & 0x20000000U) {
        wt &= ~0x20000000U;
        if (end - p < 4) return false;
        p += 4;  // skip EWKB SRID
    }
    if (wt >= 3000U) {
        has_z = true;
        has_m = true;
        wt -= 3000U;
    } else if (wt >= 2000U) {
        has_m = true;
        wt -= 2000U;
    } else if (wt >= 1000U) {
        has_z = true;
        wt -= 1000U;
    }
    base_type = wt;
    coord_stride = 2U + (has_z ? 1U : 0U) + (has_m ? 1U : 0U);
    return true;
}

inline bool decode_wkb_polygon_part(
    const uint8_t*& p,
    const uint8_t* end,
    bool le,
    uint32_t stride,
    const CityUtmProjector& proj,
    DecodedPolyPart& out) {
    if (end - p < 4) return false;
    const uint32_t n_rings = read_u32_order(p, le);
    p += 4;
    if (n_rings == 0 || n_rings > 65536U) return false;
    out.rings.resize(n_rings);
    const size_t pt_bytes = static_cast<size_t>(stride) * 8U;
    for (uint32_t ri = 0; ri < n_rings; ++ri) {
        if (end - p < 4) return false;
        const uint32_t n_pts = read_u32_order(p, le);
        p += 4;
        if (n_pts < 4 || static_cast<size_t>(n_pts) * pt_bytes > static_cast<size_t>(end - p)) return false;
        auto& ring = out.rings[ri];
        ring.xy.resize(static_cast<size_t>(n_pts) * 2U);
        NativeBBox rb{};
        for (uint32_t k = 0; k < n_pts; ++k) {
            const double lon = read_f64_order(p, le);
            const double lat = read_f64_order(p + 8, le);
            p += pt_bytes;
            double ex = 0.0, ny = 0.0;
            proj.project(lon, lat, ex, ny);
            ring.xy[2 * k] = ex;
            ring.xy[2 * k + 1] = ny;
            rb.expand(ex, ny);
        }
        ring.bbox = rb;
        if (ri == 0) out.bbox = rb;
    }
    return true;
}

bool decode_gpkg_polygon(
    const uint8_t* blob, size_t len, const CityUtmProjector& proj, DecodedPolygon& out) {
    out.parts.clear();
    out.bbox = NativeBBox{};
    const uint8_t* p = blob;
    const uint8_t* end = blob + len;
    if (!strip_gpkg_header(p, end)) return false;
    bool le = true;
    uint32_t btype = 0, stride = 2;
    if (!parse_wkb_header(p, end, le, btype, stride)) return false;
    if (btype == 3U) {
        // Polygon
        out.parts.resize(1);
        if (!decode_wkb_polygon_part(p, end, le, stride, proj, out.parts[0])) return false;
        out.bbox = out.parts[0].bbox;
        return true;
    }
    if (btype == 6U) {
        // MultiPolygon
        if (end - p < 4) return false;
        const uint32_t n_parts = read_u32_order(p, le);
        p += 4;
        if (n_parts == 0 || n_parts > 65536U) return false;
        out.parts.resize(n_parts);
        for (uint32_t pi = 0; pi < n_parts; ++pi) {
            bool ple = true;
            uint32_t pbtype = 0, pstride = 2;
            if (!parse_wkb_header(p, end, ple, pbtype, pstride) || pbtype != 3U) return false;
            if (!decode_wkb_polygon_part(p, end, ple, pstride, proj, out.parts[pi])) return false;
            out.bbox.expand(out.parts[pi].bbox);
        }
        return true;
    }
    return false;
}

bool decode_gpkg_linestring(
    const uint8_t* blob, size_t len, const CityUtmProjector& proj, DecodedLine& out) {
    out.xy.clear();
    out.bbox = NativeBBox{};
    const uint8_t* p = blob;
    const uint8_t* end = blob + len;
    if (!strip_gpkg_header(p, end)) return false;
    bool le = true;
    uint32_t btype = 0, stride = 2;
    if (!parse_wkb_header(p, end, le, btype, stride)) return false;
    if (btype == 5U) {
        // MultiLineString -> take first linestring if single-part
        if (end - p < 4) return false;
        const uint32_t n_parts = read_u32_order(p, le);
        p += 4;
        if (n_parts != 1U) return false;
        if (!parse_wkb_header(p, end, le, btype, stride)) return false;
    }
    if (btype != 2U) return false;
    if (end - p < 4) return false;
    const uint32_t n_pts = read_u32_order(p, le);
    p += 4;
    const size_t pt_bytes = static_cast<size_t>(stride) * 8U;
    if (n_pts < 2 || static_cast<size_t>(n_pts) * pt_bytes > static_cast<size_t>(end - p)) return false;
    out.xy.resize(static_cast<size_t>(n_pts) * 2U);
    NativeBBox lb{};
    for (uint32_t k = 0; k < n_pts; ++k) {
        const double lon = read_f64_order(p, le);
        const double lat = read_f64_order(p + 8, le);
        p += pt_bytes;
        double ex = 0.0, ny = 0.0;
        proj.project(lon, lat, ex, ny);
        out.xy[2 * k] = ex;
        out.xy[2 * k + 1] = ny;
        lb.expand(ex, ny);
    }
    out.bbox = lb;
    return true;
}

// ---------------------------------------------------------------------------
// Low-level 2D geometry helpers
// ---------------------------------------------------------------------------
inline double pt_seg_dist_sq(double px, double py, double ax, double ay, double bx, double by) noexcept {
    const double dx = bx - ax;
    const double dy = by - ay;
    const double l2 = dx * dx + dy * dy;
    double t = 0.0;
    if (l2 > 0.0) {
        t = ((px - ax) * dx + (py - ay) * dy) / l2;
        if (t < 0.0) t = 0.0;
        else if (t > 1.0) t = 1.0;
    }
    const double rx = ax + t * dx - px;
    const double ry = ay + t * dy - py;
    return rx * rx + ry * ry;
}

inline int orient2d_sign(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
    const double v = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (v > 0.0) return 1;
    if (v < 0.0) return -1;
    return 0;
}

inline bool on_segment_bbox(double px, double py, double ax, double ay, double bx, double by) noexcept {
    return px >= std::min(ax, bx) && px <= std::max(ax, bx) &&
           py >= std::min(ay, by) && py <= std::max(ay, by);
}

inline bool segs_intersect_2d(
    double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) noexcept {
    if (std::max(ax, bx) < std::min(cx, dx) || std::max(cx, dx) < std::min(ax, bx) ||
        std::max(ay, by) < std::min(cy, dy) || std::max(cy, dy) < std::min(ay, by)) {
        return false;
    }
    const int o1 = orient2d_sign(ax, ay, bx, by, cx, cy);
    const int o2 = orient2d_sign(ax, ay, bx, by, dx, dy);
    const int o3 = orient2d_sign(cx, cy, dx, dy, ax, ay);
    const int o4 = orient2d_sign(cx, cy, dx, dy, bx, by);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && on_segment_bbox(cx, cy, ax, ay, bx, by)) return true;
    if (o2 == 0 && on_segment_bbox(dx, dy, ax, ay, bx, by)) return true;
    if (o3 == 0 && on_segment_bbox(ax, ay, cx, cy, dx, dy)) return true;
    if (o4 == 0 && on_segment_bbox(bx, by, cx, cy, dx, dy)) return true;
    return false;
}

inline double seg_seg_dist_sq(
    double ax, double ay, double bx, double by, double cx, double cy, double dx, double dy) noexcept {
    if (segs_intersect_2d(ax, ay, bx, by, cx, cy, dx, dy)) return 0.0;
    double d2 = pt_seg_dist_sq(ax, ay, cx, cy, dx, dy);
    d2 = std::min(d2, pt_seg_dist_sq(bx, by, cx, cy, dx, dy));
    d2 = std::min(d2, pt_seg_dist_sq(cx, cy, ax, ay, bx, by));
    d2 = std::min(d2, pt_seg_dist_sq(dx, dy, ax, ay, bx, by));
    return d2;
}

// Parse int64 from SqliteCellVal (handles Int, Float, or Text digits)
inline bool cell_to_i64(const SqliteCellVal& c, int64_t& out) noexcept {
    if (c.kind == SqliteCellVal::Kind::Int) {
        out = c.i;
        return true;
    }
    if (c.kind == SqliteCellVal::Kind::Float) {
        if (std::isfinite(c.d)) {
            out = static_cast<int64_t>(c.d);
            return true;
        }
        return false;
    }
    if (c.kind == SqliteCellVal::Kind::Text && c.len > 0) {
        int64_t v = 0;
        bool neg = false;
        size_t idx = 0;
        const char* s = reinterpret_cast<const char*>(c.ptr);
        while (idx < c.len && s[idx] == ' ') ++idx;
        if (idx < c.len && s[idx] == '-') {
            neg = true;
            ++idx;
        }
        if (idx >= c.len || s[idx] < '0' || s[idx] > '9') return false;
        while (idx < c.len && s[idx] >= '0' && s[idx] <= '9') {
            v = v * 10 + (s[idx] - '0');
            ++idx;
        }
        out = neg ? -v : v;
        return true;
    }
    return false;
}

inline bool cell_to_f64_opt(const SqliteCellVal& c, double& out) noexcept {
    if (c.kind == SqliteCellVal::Kind::Float) {
        if (std::isfinite(c.d)) {
            out = c.d;
            return true;
        }
        return false;
    }
    if (c.kind == SqliteCellVal::Kind::Int) {
        out = static_cast<double>(c.i);
        return true;
    }
    return false;
}

inline void parse_csv_i64(std::string_view sv, std::vector<int64_t>& out) {
    out.clear();
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        while (i < n && (sv[i] == ' ' || sv[i] == ',')) ++i;
        if (i >= n) break;
        bool neg = false;
        if (sv[i] == '-') {
            neg = true;
            ++i;
        }
        int64_t v = 0;
        bool any = false;
        while (i < n && sv[i] >= '0' && sv[i] <= '9') {
            v = v * 10 + (sv[i] - '0');
            any = true;
            ++i;
        }
        if (any) out.push_back(neg ? -v : v);
        while (i < n && sv[i] != ',') ++i;
    }
}

// Parallel work helper over [0, count)
template <typename Fn>
void parallel_for_range(size_t count, int num_threads, Fn&& fn) {
    if (count == 0) return;
    const size_t nt = std::min(count, static_cast<size_t>(std::max(1, num_threads)));
    if (nt <= 1 || count < 64) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    std::atomic<size_t> next{0};
    constexpr size_t kGrain = 32;
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        threads.emplace_back([&]() {
            while (true) {
                const size_t lo = next.fetch_add(kGrain, std::memory_order_relaxed);
                if (lo >= count) break;
                const size_t hi = std::min(count, lo + kGrain);
                for (size_t i = lo; i < hi; ++i) fn(i);
            }
        });
    }
    for (auto& th : threads) th.join();
}

}  // namespace

// ---------------------------------------------------------------------------
// NativeBvh median-split builder
// ---------------------------------------------------------------------------
void NativeBvh::build(const std::vector<NativeBBox>& item_bboxes) {
    nodes.clear();
    items.clear();
    const uint32_t n = static_cast<uint32_t>(item_bboxes.size());
    if (n == 0) return;
    items.resize(n);
    for (uint32_t i = 0; i < n; ++i) items[i] = i;
    nodes.reserve(n);

    auto build_rec = [&](auto&& self, uint32_t start, uint32_t count) -> int32_t {
        const int32_t node_idx = static_cast<int32_t>(nodes.size());
        nodes.push_back(NativeBvhNode{});
        NativeBBox bb{};
        NativeBBox cbb{};
        for (uint32_t i = 0; i < count; ++i) {
            const auto& b = item_bboxes[items[start + i]];
            bb.expand(b);
            cbb.expand(0.5 * (b.minx + b.maxx), 0.5 * (b.miny + b.maxy));
        }
        nodes[static_cast<size_t>(node_idx)].bbox = bb;
        constexpr uint32_t kLeafMax = 8;
        if (count <= kLeafMax) {
            nodes[static_cast<size_t>(node_idx)].left = -static_cast<int32_t>(start) - 1;
            nodes[static_cast<size_t>(node_idx)].right = static_cast<int32_t>(count);
            return node_idx;
        }
        const bool split_x = (cbb.maxx - cbb.minx) >= (cbb.maxy - cbb.miny);
        const uint32_t mid = count / 2;
        std::nth_element(
            items.begin() + start,
            items.begin() + start + mid,
            items.begin() + start + count,
            [&](uint32_t a, uint32_t b) noexcept {
                const auto& ba = item_bboxes[a];
                const auto& bb2 = item_bboxes[b];
                const double ka = split_x ? (ba.minx + ba.maxx) : (ba.miny + ba.maxy);
                const double kb = split_x ? (bb2.minx + bb2.maxx) : (bb2.miny + bb2.maxy);
                return !std::isnan(ka) && (std::isnan(kb) || ka < kb);
            });
        const int32_t lc = self(self, start, mid);
        const int32_t rc = self(self, start + mid, count - mid);
        nodes[static_cast<size_t>(node_idx)].left = lc;
        nodes[static_cast<size_t>(node_idx)].right = rc;
        return node_idx;
    };
    (void)build_rec(build_rec, 0, n);
}

// ---------------------------------------------------------------------------
// Exact Karney (2011) WGS84 -> UTM Transverse Mercator (matching PROJ/pyproj!)
// ---------------------------------------------------------------------------
bool NativeCityMap::parse_utm_epsg(std::string_view crs_str, int& zone, bool& north) noexcept {
    // Accepts "EPSG:32611", "epsg:32718", "32648", etc.
    while (!crs_str.empty() && crs_str.front() == ' ') crs_str.remove_prefix(1);
    while (!crs_str.empty() && crs_str.back() == ' ') crs_str.remove_suffix(1);
    if (crs_str.size() >= 5 &&
        (crs_str[0] == 'E' || crs_str[0] == 'e') &&
        (crs_str[1] == 'P' || crs_str[1] == 'p') &&
        (crs_str[2] == 'S' || crs_str[2] == 's') &&
        (crs_str[3] == 'G' || crs_str[3] == 'g') &&
        crs_str[4] == ':') {
        crs_str.remove_prefix(5);
    }
    if (crs_str.size() != 5) return false;
    int code = 0;
    for (char c : crs_str) {
        if (c < '0' || c > '9') return false;
        code = code * 10 + (c - '0');
    }
    if (code >= 32601 && code <= 32660) {
        zone = code - 32600;
        north = true;
        return true;
    }
    if (code >= 32701 && code <= 32760) {
        zone = code - 32700;
        north = false;
        return true;
    }
    return false;
}

void NativeCityMap::wgs84_to_utm(
    double lon_deg, double lat_deg, int zone, bool north, double& out_e, double& out_n) noexcept {
    // WGS84 ellipsoid parameters & precomputed 6th-order Karney/Krueger constants
    constexpr double a = 6378137.0;
    constexpr double f = 1.0 / 298.257223563;
    constexpr double n = f / (2.0 - f);
    constexpr double n2 = n * n;
    constexpr double n3 = n2 * n;
    constexpr double n4 = n2 * n2;
    constexpr double n5 = n4 * n;
    constexpr double n6 = n3 * n3;
    // e = sqrt(f * (2 - f))
    constexpr double e2 = f * (2.0 - f);
    const double e = std::sqrt(e2);
    constexpr double k0 = 0.9996;
    constexpr double A = (a / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    constexpr double k0A = k0 * A;

    constexpr double a1 = n * 0.5 - n2 * (2.0 / 3.0) + n3 * (5.0 / 16.0) + n4 * (41.0 / 180.0) -
                          n5 * (127.0 / 288.0) + n6 * (7891.0 / 37800.0);
    constexpr double a2 = n2 * (13.0 / 48.0) - n3 * (3.0 / 5.0) + n4 * (557.0 / 1440.0) +
                          n5 * (281.0 / 630.0) - n6 * (1983433.0 / 1935360.0);
    constexpr double a3 = n3 * (61.0 / 240.0) - n4 * (103.0 / 140.0) + n5 * (15061.0 / 26880.0) +
                          n6 * (167603.0 / 181440.0);
    constexpr double a4 = n4 * (49561.0 / 161280.0) - n5 * (179.0 / 168.0) + n6 * (6601661.0 / 7257600.0);
    constexpr double a5 = n5 * (34729.0 / 80640.0) - n6 * (3418889.0 / 1995840.0);
    constexpr double a6 = n6 * (212378941.0 / 319334400.0);

    const double lon0_deg = static_cast<double>(zone * 6 - 183);
    double dlon_deg = lon_deg - lon0_deg;
    if (dlon_deg > 180.0) dlon_deg -= 360.0;
    else if (dlon_deg < -180.0) dlon_deg += 360.0;
    const double dlam = dlon_deg * kDeg2Rad;
    const double phi = lat_deg * kDeg2Rad;

    const double sin_phi = std::sin(phi);
    const double cos_phi = std::cos(phi);
    const double tau = sin_phi / cos_phi;
    const double sigma = std::sinh(e * std::atanh(e * sin_phi));
    const double tau_p = tau * std::hypot(1.0, sigma) - sigma * std::hypot(1.0, tau);

    const double sin_dlam = std::sin(dlam);
    const double cos_dlam = std::cos(dlam);
    const double xi_p = std::atan2(tau_p, cos_dlam);
    const double eta_p = std::asinh(sin_dlam / std::hypot(tau_p, cos_dlam));

    // Complex Clenshaw summation for sum_{j=1}^6 a_j * sin(2 j (xi' + i eta'))
    const double sin_2xi = std::sin(2.0 * xi_p);
    const double cos_2xi = std::cos(2.0 * xi_p);
    const double sinh_2eta = std::sinh(2.0 * eta_p);
    const double cosh_2eta = std::cosh(2.0 * eta_p);

    const double r = 2.0 * cos_2xi * cosh_2eta;
    const double im = -2.0 * sin_2xi * sinh_2eta;

    double hr1 = 0.0, hi1 = 0.0, hr2 = 0.0, hi2 = 0.0;
    const double c[6] = {a1, a2, a3, a4, a5, a6};
    for (int j = 5; j >= 0; --j) {
        const double hr = c[j] + r * hr1 - im * hi1 - hr2;
        const double hi = r * hi1 + im * hr1 - hi2;
        hr2 = hr1;
        hi2 = hi1;
        hr1 = hr;
        hi1 = hi;
    }
    // Multiply by sin(2*(xi' + i eta')) = sin(2 xi') cosh(2 eta') + i cos(2 xi') sinh(2 eta')
    const double sr = sin_2xi * cosh_2eta;
    const double si = cos_2xi * sinh_2eta;
    const double xi = xi_p + (sr * hr1 - si * hi1);
    const double eta = eta_p + (sr * hi1 + si * hr1);

    out_e = 500000.0 + k0A * eta;
    out_n = (north ? 0.0 : 10000000.0) + k0A * xi;
}

void CityUtmProjector::init_for_bounds(
    double min_lon, double max_lon, double min_lat, double max_lat, int zone, bool north) noexcept {
    utm_zone = zone;
    utm_north = north;
    valid = false;
    if (!std::isfinite(min_lon) || !std::isfinite(max_lon) || !std::isfinite(min_lat) || !std::isfinite(max_lat)) {
        return;
    }
    if (min_lon < -180.0 || max_lon > 180.0 || min_lat < -80.0 || max_lat > 84.0) return;
    if (max_lon < min_lon || max_lat < min_lat) return;
    const double dlon = max_lon - min_lon;
    const double dlat = max_lat - min_lat;
    if (dlon > 5.0 || dlat > 5.0) return;

    const double pad_lon = std::max(0.002, dlon * 0.02);
    const double pad_lat = std::max(0.002, dlat * 0.02);
    lon_min = std::max(-180.0, min_lon - pad_lon);
    lon_max = std::min(180.0, max_lon + pad_lon);
    lat_min = std::max(-80.0, min_lat - pad_lat);
    lat_max = std::min(84.0, max_lat + pad_lat);
    lon_c = 0.5 * (lon_min + lon_max);
    lat_c = 0.5 * (lat_min + lat_max);
    const double hl = 0.5 * (lon_max - lon_min);
    const double hb = 0.5 * (lat_max - lat_min);
    if (hl <= 0.0 || hb <= 0.0) return;
    inv_half_lon = 1.0 / hl;
    inv_half_lat = 1.0 / hb;

    // 1. Sample Karney UTM on kN x kN Chebyshev-Gauss nodes
    double nodes[kN];
    double Tval[kN][kN];  // Tval[p][k] = T_p(nodes[k])
    for (int k = 0; k < kN; ++k) {
        const double theta = kPi * (static_cast<double>(k) + 0.5) / static_cast<double>(kN);
        nodes[k] = std::cos(theta);
        for (int p = 0; p < kN; ++p) {
            Tval[p][k] = std::cos(static_cast<double>(p) * theta);
        }
    }
    double fe[kN][kN]{};
    double fn[kN][kN]{};
    for (int kx = 0; kx < kN; ++kx) {
        const double lon = lon_c + hl * nodes[kx];
        for (int ky = 0; ky < kN; ++ky) {
            const double lat = lat_c + hb * nodes[ky];
            NativeCityMap::wgs84_to_utm(lon, lat, zone, north, fe[kx][ky], fn[kx][ky]);
        }
    }

    // 2. 2D Discrete Chebyshev Transform
    double te[kN][kN]{};
    double tn[kN][kN]{};
    constexpr double kInvN = 2.0 / static_cast<double>(kN);
    for (int p = 0; p < kN; ++p) {
        const double sp = (p == 0) ? (0.5 * kInvN) : kInvN;
        for (int q = 0; q < kN; ++q) {
            const double sq = (q == 0) ? (0.5 * kInvN) : kInvN;
            double se = 0.0, sn = 0.0;
            for (int kx = 0; kx < kN; ++kx) {
                const double tx = Tval[p][kx];
                for (int ky = 0; ky < kN; ++ky) {
                    const double w = tx * Tval[q][ky];
                    se += w * fe[kx][ky];
                    sn += w * fn[kx][ky];
                }
            }
            te[p][q] = se * sp * sq;
            tn[p][q] = sn * sp * sq;
        }
    }

    // 3. Convert Chebyshev basis T_p(u) * T_q(v) to exact monomial basis u^i * v^j
    static constexpr double kChebMono[kN][kN] = {
        {1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
        {-1.0, 0.0, 2.0, 0.0, 0.0, 0.0},
        {0.0, -3.0, 0.0, 4.0, 0.0, 0.0},
        {1.0, 0.0, -8.0, 0.0, 8.0, 0.0},
        {0.0, 5.0, 0.0, -20.0, 0.0, 16.0},
    };
    for (int i = 0; i < kN; ++i) {
        for (int j = 0; j < kN; ++j) {
            ce[i][j] = 0.0;
            cn[i][j] = 0.0;
        }
    }
    for (int p = 0; p < kN; ++p) {
        for (int q = 0; q < kN; ++q) {
            const double e_pq = te[p][q];
            const double n_pq = tn[p][q];
            for (int i = 0; i <= p; ++i) {
                const double ci = kChebMono[p][i];
                if (ci == 0.0) continue;
                for (int j = 0; j <= q; ++j) {
                    const double cj = kChebMono[q][j];
                    if (cj == 0.0) continue;
                    const double m = ci * cj;
                    ce[i][j] += e_pq * m;
                    cn[i][j] += n_pq * m;
                }
            }
        }
    }

    // 4. Self-verify on an 11x11 uniform grid including corners against exact Karney (< 1e-10 m)!
    valid = true;
    double max_err = 0.0;
    for (int ix = 0; ix <= 10; ++ix) {
        const double lon = lon_min + (lon_max - lon_min) * (static_cast<double>(ix) / 10.0);
        for (int iy = 0; iy <= 10; ++iy) {
            const double lat = lat_min + (lat_max - lat_min) * (static_cast<double>(iy) / 10.0);
            double pe = 0.0, pn = 0.0, ke = 0.0, kn = 0.0;
            project(lon, lat, pe, pn);
            NativeCityMap::wgs84_to_utm(lon, lat, zone, north, ke, kn);
            max_err = std::max(max_err, std::max(std::fabs(pe - ke), std::fabs(pn - kn)));
        }
    }
    if (!(max_err < 1e-10)) {
        valid = false;
    }
}

// ---------------------------------------------------------------------------
// Load entire city map from GPKG via MmapSqliteDb (parallel WKB + UTM!)
// ---------------------------------------------------------------------------
bool NativeCityMap::load_from_gpkg(const std::string& path, int num_threads) {
    gpkg_path = path;
    MapFileIdent id0{};
    if (!stat_map_ident(path, id0) || id0.has_sidecar) {
        return false;
    }
    gpkg_dev_ = id0.dev;
    gpkg_ino_ = id0.ino;
    gpkg_size_ = id0.size;
    gpkg_mtime_sec_ = id0.mtime_sec;
    gpkg_mtime_nsec_ = id0.mtime_nsec;
    has_gpkg_ident_ = true;
    MmapSqliteDb mdb;
    if (!mdb.open(path.c_str())) {
        return false;
    }

    // 1. Read projectedCoordSystem from `meta` table
    std::string proj_str;
    {
        const auto* t_meta = mdb.find_table("meta");
        if (!t_meta) return false;
        const int c_k = t_meta->find_col("key");
        const int c_v = t_meta->find_col("value");
        if (c_k < 0 || c_v < 0) return false;
        const int max_c = std::max(c_k, c_v);
        if (!mdb.scan_table(
                t_meta->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= max_c) return true;
                    if (cols[c_k].kind == SqliteCellVal::Kind::Text &&
                        cols[c_k].sv() == "projectedCoordSystem" &&
                        cols[c_v].kind == SqliteCellVal::Kind::Text) {
                        proj_str.assign(cols[c_v].sv());
                        return false;
                    }
                    return true;
                },
                max_c)) {
            return false;
        }
    }
    if (!parse_utm_epsg(proj_str, utm_zone, utm_north)) {
        return false;
    }

    // Initialize self-verified city-patch UTM projector from EPSG:4326 vector layer bounds in gpkg_contents
    utm_proj.utm_zone = utm_zone;
    utm_proj.utm_north = utm_north;
    utm_proj.valid = false;
    {
        const auto* t_cnt = mdb.find_table("gpkg_contents");
        if (t_cnt) {
            const int c_srs = t_cnt->find_col("srs_id");
            const int c_minx = t_cnt->find_col("min_x");
            const int c_miny = t_cnt->find_col("min_y");
            const int c_maxx = t_cnt->find_col("max_x");
            const int c_maxy = t_cnt->find_col("max_y");
            if (c_srs >= 0 && c_minx >= 0 && c_miny >= 0 && c_maxx >= 0 && c_maxy >= 0) {
                const int mc = std::max({c_srs, c_minx, c_miny, c_maxx, c_maxy});
                double gminx = 1e300, gminy = 1e300, gmaxx = -1e300, gmaxy = -1e300;
                bool any_4326 = false;
                (void)mdb.scan_table(
                    t_cnt->rootpage,
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= mc) return true;
                        int64_t srs = 0;
                        if (!cell_to_i64(cols[c_srs], srs) || srs != 4326) return true;
                        double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
                        if (cell_to_f64_opt(cols[c_minx], x0) && cell_to_f64_opt(cols[c_miny], y0) &&
                            cell_to_f64_opt(cols[c_maxx], x1) && cell_to_f64_opt(cols[c_maxy], y1) &&
                            x0 >= -180.0 && x1 <= 180.0 && y0 >= -80.0 && y1 <= 84.0 && x0 <= x1 && y0 <= y1) {
                            gminx = std::min(gminx, x0);
                            gminy = std::min(gminy, y0);
                            gmaxx = std::max(gmaxx, x1);
                            gmaxy = std::max(gmaxy, y1);
                            any_4326 = true;
                        }
                        return true;
                    },
                    mc);
                if (any_4326) {
                    utm_proj.init_for_bounds(gminx, gmaxx, gminy, gmaxy, utm_zone, utm_north);
                }
            }
        }
    }

    // Verify all vector layers we depend on are EPSG:4326 (WGS84 lon/lat)
    {
        static constexpr std::array<std::string_view, 10> kRequiredSrsTables = {
            "baseline_paths",
            "lanes_polygons",
            "gen_lane_connectors_scaled_width_polygons",
            "lane_groups_polygons",
            "lane_group_connectors",
            "stop_polygons",
            "intersections",
            "road_segments",
            "generic_drivable_areas",
            "carpark_areas",
        };
        const auto* t_gc = mdb.find_table("gpkg_geometry_columns");
        if (!t_gc) return false;
        const int c_tn = t_gc->find_col("table_name");
        const int c_srs = t_gc->find_col("srs_id");
        if (c_tn < 0 || c_srs < 0) return false;
        const int max_c = std::max(c_tn, c_srs);
        bool bad_srs = false;
        if (!mdb.scan_table(
                t_gc->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= max_c) return true;
                    if (cols[c_tn].kind != SqliteCellVal::Kind::Text) return true;
                    const std::string_view tname = cols[c_tn].sv();
                    bool relevant = false;
                    for (std::string_view k : kRequiredSrsTables) {
                        if (tname == k) {
                            relevant = true;
                            break;
                        }
                    }
                    if (relevant && cols[c_srs].kind == SqliteCellVal::Kind::Int && cols[c_srs].i != 4326) {
                        bad_srs = true;
                        return false;
                    }
                    return true;
                },
                max_c) ||
            bad_srs) {
            return false;
        }
    }

    // Helper: append decoded polygon into flat arenas
    auto commit_poly = [&](const DecodedPolygon& dp) -> NativePolygonRef {
        NativePolygonRef ref{};
        ref.part_start = static_cast<uint32_t>(parts.size());
        ref.part_count = static_cast<uint32_t>(dp.parts.size());
        ref.bbox = dp.bbox;
        for (const auto& pt : dp.parts) {
            NativePolyPart np{};
            np.ring_start = static_cast<uint32_t>(rings.size());
            np.ring_count = static_cast<uint32_t>(pt.rings.size());
            np.bbox = pt.bbox;
            for (const auto& r : pt.rings) {
                NativeRing nr{};
                nr.pt_start = static_cast<uint32_t>(poly_xy.size() / 2);
                nr.pt_count = static_cast<uint32_t>(r.xy.size() / 2);
                nr.bbox = r.bbox;
                poly_xy.insert(poly_xy.end(), r.xy.begin(), r.xy.end());
                rings.push_back(nr);
            }
            parts.push_back(np);
        }
        return ref;
    };

    // Helper: resolve fid from INTEGER PRIMARY KEY rowid alias or explicit col
    auto get_fid = [](const SqliteTableSchema* tbl, int c_fid, int64_t rowid, const SqliteCellVal* cols, int ncols, int64_t& out) -> bool {
        if (c_fid == tbl->rowid_alias_col && (c_fid >= ncols || cols[c_fid].kind == SqliteCellVal::Kind::Null)) {
            out = rowid;
            return true;
        }
        if (c_fid >= 0 && c_fid < ncols && cell_to_i64(cols[c_fid], out)) return true;
        out = rowid;
        return true;
    };

    // Collect raw WKB slices (zero-copy into mmap when inline; copied into overflow_arena when
    // cell spans SQLite overflow pages so pointers never dangle after scan_table moves on!).
    std::vector<uint8_t> overflow_arena;
    const uint8_t* const mmap_base = mdb.data();
    const uintptr_t mmap_lo = reinterpret_cast<uintptr_t>(mmap_base);
    const uintptr_t mmap_hi = mmap_lo + mdb.file_size();

    struct RawBlobSlice {
        bool in_arena{false};
        size_t off{0};
        size_t len{0};
    };
    auto capture_blob = [&](const uint8_t* ptr, size_t len) -> RawBlobSlice {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if (addr >= mmap_lo && addr + len <= mmap_hi) {
            return RawBlobSlice{false, static_cast<size_t>(addr - mmap_lo), len};
        }
        const size_t off = overflow_arena.size();
        overflow_arena.insert(overflow_arena.end(), ptr, ptr + len);
        return RawBlobSlice{true, off, len};
    };
    auto resolve_blob = [&](const RawBlobSlice& s) noexcept -> const uint8_t* {
        return s.in_arena ? (overflow_arena.data() + s.off) : (mmap_base + s.off);
    };

    struct RawLineJob {
        int64_t fid{0};
        int64_t lane_fid{-1};
        int64_t lc_fid{-1};
        RawBlobSlice blob{};
    };

    std::vector<RawBlobSlice> all_poly_jobs;
    std::vector<RawLineJob> line_jobs;

    // 2. Scan baseline_paths
    {
        const auto* tbl = mdb.find_table("baseline_paths");
        if (!tbl) return false;
        const int c_fid = tbl->find_col("fid");
        const int c_geom = tbl->find_col("geom");
        const int c_lf = tbl->find_col("lane_fid");
        const int c_lcf = tbl->find_col("lane_connector_fid");
        if (c_fid < 0 || c_geom < 0 || c_lf < 0 || c_lcf < 0) return false;
        const int max_c = std::max({c_fid, c_geom, c_lf, c_lcf});
        line_jobs.reserve(6000);
        if (!mdb.scan_table(
                tbl->rootpage,
                [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                    RawLineJob j{};
                    get_fid(tbl, c_fid, rid, cols, ncols, j.fid);
                    if (c_lf < ncols) (void)cell_to_i64(cols[c_lf], j.lane_fid);
                    if (c_lcf < ncols) (void)cell_to_i64(cols[c_lcf], j.lc_fid);
                    j.blob = capture_blob(cols[c_geom].ptr, cols[c_geom].len);
                    line_jobs.push_back(j);
                    return true;
                },
                max_c)) {
            return false;
        }
    }

    // 3. Scan lanes_polygons
    struct RawLaneRow {
        int64_t fid{0};
        int64_t gpkg_rowid{0};
        int64_t rb_fid{0};
        int64_t left_bnd_fid{-1};
        int64_t right_bnd_fid{-1};
        int32_t lane_idx{0};
        double speed_lim{0.0};
        bool has_speed_lim{false};
        uint32_t poly_job_idx{0};
    };
    std::vector<RawLaneRow> raw_lanes;
    {
        const auto* tbl = mdb.find_table("lanes_polygons");
        if (!tbl) return false;
        const int c_fid = tbl->find_col("fid");
        const int c_geom = tbl->find_col("geom");
        const int c_lg = tbl->find_col("lane_group_fid");
        const int c_li = tbl->find_col("lane_index");
        const int c_sl = tbl->find_col("speed_limit_mps");
        const int c_lb = tbl->find_col("left_boundary_fid");
        const int c_rb = tbl->find_col("right_boundary_fid");
        if (c_fid < 0 || c_geom < 0 || c_lg < 0) return false;
        const int max_c = std::max({c_fid, c_geom, c_lg, c_li, c_sl, c_lb, c_rb});
        raw_lanes.reserve(3000);
        if (!mdb.scan_table(
                tbl->rootpage,
                [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                    RawLaneRow r{};
                    r.gpkg_rowid = rid;
                    get_fid(tbl, c_fid, rid, cols, ncols, r.fid);
                    if (c_lg < ncols) (void)cell_to_i64(cols[c_lg], r.rb_fid);
                    if (c_li >= 0 && c_li < ncols) {
                        int64_t lv = 0;
                        if (cell_to_i64(cols[c_li], lv)) r.lane_idx = static_cast<int32_t>(lv);
                    }
                    if (c_sl >= 0 && c_sl < ncols) {
                        r.has_speed_lim = cell_to_f64_opt(cols[c_sl], r.speed_lim);
                    }
                    if (c_lb >= 0 && c_lb < ncols) (void)cell_to_i64(cols[c_lb], r.left_bnd_fid);
                    if (c_rb >= 0 && c_rb < ncols) (void)cell_to_i64(cols[c_rb], r.right_bnd_fid);
                    r.poly_job_idx = static_cast<uint32_t>(all_poly_jobs.size());
                    all_poly_jobs.push_back(capture_blob(cols[c_geom].ptr, cols[c_geom].len));
                    raw_lanes.push_back(r);
                    return true;
                },
                max_c)) {
            return false;
        }
    }
    std::sort(raw_lanes.begin(), raw_lanes.end(), [](const RawLaneRow& a, const RawLaneRow& b) noexcept {
        return a.fid < b.fid;
    });

    // 4. Scan lane_connectors + gen_lane_connectors_scaled_width_polygons
    struct RawLcRow {
        int64_t fid{0};
        int64_t gpkg_rowid{0};
        int64_t rbc_fid{0};
        int64_t exit_lane_fid{-1};   // incoming lane
        int64_t entry_lane_fid{-1};  // outgoing lane
        int64_t intersection_fid{-1};
        int64_t left_bnd_fid{-1};
        int64_t right_bnd_fid{-1};
        double speed_lim{0.0};
        bool has_speed_lim{false};
        bool has_tl{false};
        std::string sl_fids_str;
        uint32_t poly_job_idx{UINT32_MAX};
        int64_t poly_rowid{INT64_MAX};
    };
    std::vector<RawLcRow> raw_lcs;
    {
        const auto* tbl = mdb.find_table("lane_connectors");
        if (!tbl) return false;
        const int c_fid = tbl->find_col("fid");
        const int c_rbc = tbl->find_col("lane_group_connector_fid");
        const int c_exit = tbl->find_col("exit_lane_fid");
        const int c_entry = tbl->find_col("entry_lane_fid");
        const int c_tl = tbl->find_col("traffic_light_stop_line_fids");
        const int c_sl = tbl->find_col("speed_limit_mps");
        const int c_inter = tbl->find_col("intersection_fid");
        if (c_fid < 0 || c_rbc < 0 || c_exit < 0 || c_entry < 0) return false;
        const int max_c = std::max({c_fid, c_rbc, c_exit, c_entry, c_tl, c_sl, c_inter});
        raw_lcs.reserve(3500);
        if (!mdb.scan_table(
                tbl->rootpage,
                [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                    RawLcRow r{};
                    r.gpkg_rowid = rid;
                    get_fid(tbl, c_fid, rid, cols, ncols, r.fid);
                    if (c_rbc < ncols) (void)cell_to_i64(cols[c_rbc], r.rbc_fid);
                    if (c_exit < ncols) (void)cell_to_i64(cols[c_exit], r.exit_lane_fid);
                    if (c_entry < ncols) (void)cell_to_i64(cols[c_entry], r.entry_lane_fid);
                    if (c_inter >= 0 && c_inter < ncols) (void)cell_to_i64(cols[c_inter], r.intersection_fid);
                    if (c_sl >= 0 && c_sl < ncols) {
                        r.has_speed_lim = cell_to_f64_opt(cols[c_sl], r.speed_lim);
                    }
                    if (c_tl >= 0 && c_tl < ncols && cols[c_tl].kind == SqliteCellVal::Kind::Text &&
                        cols[c_tl].len > 0) {
                        r.has_tl = true;
                        r.sl_fids_str.assign(cols[c_tl].sv());
                    }
                    raw_lcs.push_back(std::move(r));
                    return true;
                },
                max_c)) {
            return false;
        }
    }
    std::sort(raw_lcs.begin(), raw_lcs.end(), [](const RawLcRow& a, const RawLcRow& b) noexcept {
        return a.fid < b.fid;
    });
    std::unordered_map<int64_t, uint32_t> raw_lc_map;
    raw_lc_map.reserve(raw_lcs.size() * 2 + 1);
    for (uint32_t i = 0; i < raw_lcs.size(); ++i) raw_lc_map[raw_lcs[i].fid] = i;

    {
        const auto* tbl = mdb.find_table("gen_lane_connectors_scaled_width_polygons");
        if (!tbl) return false;
        const int c_geom = tbl->find_col("geom");
        const int c_lcf = tbl->find_col("lane_connector_fid");
        const int c_lb = tbl->find_col("left_boundary_fid");
        const int c_rb = tbl->find_col("right_boundary_fid");
        if (c_geom < 0 || c_lcf < 0) return false;
        const int max_c = std::max({c_geom, c_lcf, c_lb, c_rb});
        if (!mdb.scan_table(
                tbl->rootpage,
                [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= std::max(c_geom, c_lcf) || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                    int64_t lcf = -1;
                    if (!cell_to_i64(cols[c_lcf], lcf)) return true;
                    auto it = raw_lc_map.find(lcf);
                    if (it != raw_lc_map.end()) {
                        raw_lcs[it->second].poly_job_idx = static_cast<uint32_t>(all_poly_jobs.size());
                        raw_lcs[it->second].poly_rowid = rid;
                        if (c_lb >= 0 && c_lb < ncols) (void)cell_to_i64(cols[c_lb], raw_lcs[it->second].left_bnd_fid);
                        if (c_rb >= 0 && c_rb < ncols) (void)cell_to_i64(cols[c_rb], raw_lcs[it->second].right_bnd_fid);
                        all_poly_jobs.push_back(capture_blob(cols[c_geom].ptr, cols[c_geom].len));
                    }
                    return true;
                },
                max_c)) {
            return false;
        }
    }

    // 5. Scan roadblocks (lane_groups_polygons) & roadblock connectors (lane_group_connectors)
    struct RawRbRow {
        int64_t fid{0};
        int64_t gpkg_rowid{0};
        int64_t from_rb_fid{-1};
        int64_t to_rb_fid{-1};
        int64_t intersection_fid{-1};
        int32_t extra_type{-1};
        uint32_t poly_job_idx{0};
    };
    auto scan_fid_poly_table = [&](const char* tname, std::vector<RawRbRow>& out_rows) -> bool {
        const auto* tbl = mdb.find_table(tname);
        if (!tbl) return false;
        const int c_fid = tbl->find_col("fid");
        const int c_geom = tbl->find_col("geom");
        const int c_from = tbl->find_col("from_lane_group_fid");
        const int c_to = tbl->find_col("to_lane_group_fid");
        const int c_inter = tbl->find_col("intersection_fid");
        const int c_stype = tbl->find_col("stop_polygon_type_fid");
        if (c_fid < 0 || c_geom < 0) return false;
        const int max_c = std::max({c_fid, c_geom, c_from, c_to, c_inter, c_stype});
        if (!mdb.scan_table(
                tbl->rootpage,
                [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                    RawRbRow r{};
                    r.gpkg_rowid = rid;
                    get_fid(tbl, c_fid, rid, cols, ncols, r.fid);
                    if (c_from >= 0 && c_from < ncols) (void)cell_to_i64(cols[c_from], r.from_rb_fid);
                    if (c_to >= 0 && c_to < ncols) (void)cell_to_i64(cols[c_to], r.to_rb_fid);
                    if (c_inter >= 0 && c_inter < ncols) (void)cell_to_i64(cols[c_inter], r.intersection_fid);
                    if (c_stype >= 0 && c_stype < ncols) {
                        int64_t stv = -1;
                        if (cell_to_i64(cols[c_stype], stv)) r.extra_type = static_cast<int32_t>(stv);
                    }
                    r.poly_job_idx = static_cast<uint32_t>(all_poly_jobs.size());
                    all_poly_jobs.push_back(capture_blob(cols[c_geom].ptr, cols[c_geom].len));
                    out_rows.push_back(r);
                    return true;
                },
                max_c)) {
            return false;
        }
        std::sort(out_rows.begin(), out_rows.end(), [](const RawRbRow& a, const RawRbRow& b) noexcept {
            return a.fid < b.fid;
        });
        return true;
    };

    std::vector<RawRbRow> raw_rbs, raw_rbcs, raw_stops, raw_intersections, raw_drivable;
    if (!scan_fid_poly_table("lane_groups_polygons", raw_rbs)) return false;
    if (!scan_fid_poly_table("lane_group_connectors", raw_rbcs)) return false;
    if (!scan_fid_poly_table("stop_polygons", raw_stops)) return false;
    if (!scan_fid_poly_table("intersections", raw_intersections)) return false;

    // Drivable area = union of road_segments, intersections, generic_drivable_areas, carpark_areas
    // Match NuPlanMap._initialize_drivable_area concatenation order and real GPKG fids!
    raw_drivable.reserve(raw_intersections.size() + 1024);
    auto append_drivable_sub = [&](const char* sub) -> bool {
        const auto* tbl = mdb.find_table(sub);
        if (!tbl) return true;
        const int c_fid = tbl->find_col("fid");
        const int c_geom = tbl->find_col("geom");
        if (c_geom < 0) return true;
        const int max_c = std::max(c_fid, c_geom);
        return mdb.scan_table(
            tbl->rootpage,
            [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                RawRbRow r{};
                r.gpkg_rowid = rid;
                get_fid(tbl, c_fid, rid, cols, ncols, r.fid);
                r.poly_job_idx = static_cast<uint32_t>(all_poly_jobs.size());
                all_poly_jobs.push_back(capture_blob(cols[c_geom].ptr, cols[c_geom].len));
                raw_drivable.push_back(r);
                return true;
            },
            max_c);
    };
    if (!append_drivable_sub("road_segments")) return false;
    // Reuse raw_intersections poly_job_idx directly (in GPKG rowid order for tie consistency)!
    {
        std::vector<size_t> inter_ord(raw_intersections.size());
        for (size_t i = 0; i < raw_intersections.size(); ++i) inter_ord[i] = i;
        std::sort(inter_ord.begin(), inter_ord.end(), [&](size_t a, size_t b) noexcept {
            return raw_intersections[a].gpkg_rowid < raw_intersections[b].gpkg_rowid;
        });
        for (size_t i : inter_ord) raw_drivable.push_back(raw_intersections[i]);
    }
    if (!append_drivable_sub("generic_drivable_areas")) return false;
    if (!append_drivable_sub("carpark_areas")) return false;

    // 6. Parallel WKB decode + verified CityUtmProjector (Karney fallback) for ALL polygons & polylines!
    std::vector<DecodedPolygon> dec_polys(all_poly_jobs.size());
    std::vector<DecodedLine> dec_lines(line_jobs.size());
    std::atomic<uint8_t> decode_err{0};

    const size_t total_jobs = all_poly_jobs.size() + line_jobs.size();
    const size_t n_pjobs = all_poly_jobs.size();
    parallel_for_range(total_jobs, num_threads, [&](size_t idx) {
        if (decode_err.load(std::memory_order_relaxed)) return;
        if (idx < n_pjobs) {
            const auto& sl = all_poly_jobs[idx];
            if (!decode_gpkg_polygon(resolve_blob(sl), sl.len, utm_proj, dec_polys[idx])) {
                decode_err.store(1, std::memory_order_relaxed);
            }
        } else {
            const size_t li = idx - n_pjobs;
            const auto& sl = line_jobs[li].blob;
            if (!decode_gpkg_linestring(resolve_blob(sl), sl.len, utm_proj, dec_lines[li])) {
                decode_err.store(1, std::memory_order_relaxed);
            }
        }
    });
    if (decode_err.load() != 0) {
        return false;
    }

    // 7. Flatten decoded polylines into baseline arena (with cumulative arc length & headings)
    baselines.reserve(line_jobs.size());
    std::unordered_map<int64_t, int32_t> lane_to_bl, lc_to_bl;
    lane_to_bl.reserve(raw_lanes.size() * 2 + 1);
    lc_to_bl.reserve(raw_lcs.size() * 2 + 1);
    for (size_t i = 0; i < line_jobs.size(); ++i) {
        const auto& dl = dec_lines[i];
        const uint32_t np = static_cast<uint32_t>(dl.xy.size() / 2);
        if (np < 2) continue;
        NativeBaseline bl{};
        bl.fid = line_jobs[i].fid;
        bl.pt_start = static_cast<uint32_t>(line_xy.size() / 2);
        bl.pt_count = np;
        bl.bbox = dl.bbox;
        line_xy.insert(line_xy.end(), dl.xy.begin(), dl.xy.end());
        double cum = 0.0;
        line_cum_s.push_back(0.0);
        for (uint32_t k = 0; k + 1 < np; ++k) {
            const double dx = dl.xy[2 * (k + 1)] - dl.xy[2 * k];
            const double dy = dl.xy[2 * (k + 1) + 1] - dl.xy[2 * k + 1];
            cum += std::hypot(dx, dy);
            line_cum_s.push_back(cum);
            line_headings.push_back(std::atan2(dy, dx));
        }
        line_headings.push_back(line_headings.back());  // duplicate last heading (matches extract_discrete_polyline!)
        bl.total_length = cum;
        const int32_t bidx = static_cast<int32_t>(baselines.size());
        baselines.push_back(bl);
        if (line_jobs[i].lane_fid >= 0) lane_to_bl[line_jobs[i].lane_fid] = bidx;
        if (line_jobs[i].lc_fid >= 0) lc_to_bl[line_jobs[i].lc_fid] = bidx;
    }

    // 8. Commit polygons & populate semantic entities + FID maps
    std::vector<NativePolygonRef> committed_refs(all_poly_jobs.size());
    for (size_t i = 0; i < all_poly_jobs.size(); ++i) {
        committed_refs[i] = commit_poly(dec_polys[i]);
    }

    // Roadblocks + Roadblock connectors
    num_roadblocks = static_cast<uint32_t>(raw_rbs.size());
    roadblocks.resize(raw_rbs.size() + raw_rbcs.size());
    rb_fid_to_idx.reserve(raw_rbs.size() * 2 + 1);
    rbc_fid_to_idx.reserve(raw_rbcs.size() * 2 + 1);
    for (uint32_t i = 0; i < raw_rbs.size(); ++i) {
        roadblocks[i].fid = raw_rbs[i].fid;
        roadblocks[i].gpkg_rowid = raw_rbs[i].gpkg_rowid;
        roadblocks[i].is_connector = false;
        roadblocks[i].poly = committed_refs[raw_rbs[i].poly_job_idx];
        rb_fid_to_idx[raw_rbs[i].fid] = i;
    }
    for (uint32_t i = 0; i < raw_rbcs.size(); ++i) {
        const uint32_t ri = num_roadblocks + i;
        roadblocks[ri].fid = raw_rbcs[i].fid;
        roadblocks[ri].gpkg_rowid = raw_rbcs[i].gpkg_rowid;
        roadblocks[ri].from_rb_fid = raw_rbcs[i].from_rb_fid;
        roadblocks[ri].to_rb_fid = raw_rbcs[i].to_rb_fid;
        roadblocks[ri].intersection_fid = raw_rbcs[i].intersection_fid;
        roadblocks[ri].is_connector = true;
        roadblocks[ri].poly = committed_refs[raw_rbcs[i].poly_job_idx];
        rbc_fid_to_idx[raw_rbcs[i].fid] = ri;
    }
    // Build roadblock <-> roadblock_connector incoming/outgoing adjacency in GPKG rowid order
    {
        std::vector<std::vector<uint32_t>> tmp_rb_in(roadblocks.size());
        std::vector<std::vector<uint32_t>> tmp_rb_out(roadblocks.size());
        // Process roadblock connectors in gpkg_rowid order so RB.incoming_edges / RB.outgoing_edges match GeoDataFrame order
        std::vector<uint32_t> rbc_order(raw_rbcs.size());
        for (uint32_t i = 0; i < raw_rbcs.size(); ++i) rbc_order[i] = num_roadblocks + i;
        std::sort(rbc_order.begin(), rbc_order.end(), [&](uint32_t a, uint32_t b) noexcept {
            return roadblocks[a].gpkg_rowid < roadblocks[b].gpkg_rowid;
        });
        for (uint32_t ri : rbc_order) {
            auto from_it = rb_fid_to_idx.find(roadblocks[ri].from_rb_fid);
            if (from_it != rb_fid_to_idx.end()) {
                tmp_rb_out[from_it->second].push_back(ri);
                tmp_rb_in[ri].push_back(from_it->second);
            }
            auto to_it = rb_fid_to_idx.find(roadblocks[ri].to_rb_fid);
            if (to_it != rb_fid_to_idx.end()) {
                tmp_rb_in[to_it->second].push_back(ri);
                tmp_rb_out[ri].push_back(to_it->second);
            }
        }
        for (uint32_t ri = 0; ri < roadblocks.size(); ++ri) {
            roadblocks[ri].in_rb_start = static_cast<uint32_t>(rb_in_edges.size());
            roadblocks[ri].in_rb_count = static_cast<uint32_t>(tmp_rb_in[ri].size());
            rb_in_edges.insert(rb_in_edges.end(), tmp_rb_in[ri].begin(), tmp_rb_in[ri].end());

            roadblocks[ri].out_rb_start = static_cast<uint32_t>(rb_out_edges.size());
            roadblocks[ri].out_rb_count = static_cast<uint32_t>(tmp_rb_out[ri].size());
            rb_out_edges.insert(rb_out_edges.end(), tmp_rb_out[ri].begin(), tmp_rb_out[ri].end());
        }
    }

    // Lanes
    lanes.resize(raw_lanes.size());
    lane_fid_to_idx.reserve(raw_lanes.size() * 2 + 1);
    std::vector<NativeBBox> lane_bboxes(raw_lanes.size());
    for (uint32_t i = 0; i < raw_lanes.size(); ++i) {
        auto& ln = lanes[i];
        ln.fid = raw_lanes[i].fid;
        ln.gpkg_rowid = raw_lanes[i].gpkg_rowid;
        ln.roadblock_fid = raw_lanes[i].rb_fid;
        ln.left_boundary_fid = raw_lanes[i].left_bnd_fid;
        ln.right_boundary_fid = raw_lanes[i].right_bnd_fid;
        auto rbit = rb_fid_to_idx.find(ln.roadblock_fid);
        ln.roadblock_idx = (rbit != rb_fid_to_idx.end()) ? static_cast<int32_t>(rbit->second) : -1;
        ln.lane_index = raw_lanes[i].lane_idx;
        auto blit = lane_to_bl.find(ln.fid);
        ln.baseline_idx = (blit != lane_to_bl.end()) ? blit->second : -1;
        ln.speed_limit_mps = raw_lanes[i].speed_lim;
        ln.has_speed_limit = raw_lanes[i].has_speed_lim;
        ln.poly = committed_refs[raw_lanes[i].poly_job_idx];
        lane_bboxes[i] = ln.poly.bbox;
        lane_fid_to_idx[ln.fid] = i;
    }

    // Stop lines
    stop_lines.resize(raw_stops.size());
    sl_fid_to_idx.reserve(raw_stops.size() * 2 + 1);
    for (uint32_t i = 0; i < raw_stops.size(); ++i) {
        stop_lines[i].fid = raw_stops[i].fid;
        stop_lines[i].gpkg_rowid = raw_stops[i].gpkg_rowid;
        stop_lines[i].stop_line_type_fid = raw_stops[i].extra_type;
        stop_lines[i].poly = committed_refs[raw_stops[i].poly_job_idx];
        sl_fid_to_idx[raw_stops[i].fid] = i;
    }

    // Lane connectors
    lane_connectors.resize(raw_lcs.size());
    lc_fid_to_idx.reserve(raw_lcs.size() * 2 + 1);
    std::vector<NativeBBox> lc_bboxes(raw_lcs.size());
    std::vector<std::vector<uint32_t>> tmp_lane_out(lanes.size());
    std::vector<std::vector<uint32_t>> tmp_lane_in(lanes.size());
    std::vector<int64_t> parsed_sl_fids;
    for (uint32_t i = 0; i < raw_lcs.size(); ++i) {
        auto& lc = lane_connectors[i];
        const auto& r = raw_lcs[i];
        lc.fid = r.fid;
        lc.gpkg_rowid = r.gpkg_rowid;
        lc.rbc_fid = r.rbc_fid;
        lc.poly_rowid = r.poly_rowid;
        lc.left_boundary_fid = r.left_bnd_fid;
        lc.right_boundary_fid = r.right_bnd_fid;
        lc.intersection_fid = r.intersection_fid;
        auto rbc_it = rbc_fid_to_idx.find(lc.rbc_fid);
        lc.rbc_idx = (rbc_it != rbc_fid_to_idx.end()) ? static_cast<int32_t>(rbc_it->second) : -1;
        auto ex_it = lane_fid_to_idx.find(r.exit_lane_fid);
        lc.in_lane_idx = (ex_it != lane_fid_to_idx.end()) ? static_cast<int32_t>(ex_it->second) : -1;
        auto en_it = lane_fid_to_idx.find(r.entry_lane_fid);
        lc.out_lane_idx = (en_it != lane_fid_to_idx.end()) ? static_cast<int32_t>(en_it->second) : -1;
        if (lc.in_lane_idx >= 0) tmp_lane_out[static_cast<size_t>(lc.in_lane_idx)].push_back(i);
        if (lc.out_lane_idx >= 0) tmp_lane_in[static_cast<size_t>(lc.out_lane_idx)].push_back(i);
        auto blit = lc_to_bl.find(lc.fid);
        lc.baseline_idx = (blit != lc_to_bl.end()) ? blit->second : -1;
        lc.speed_limit_mps = r.speed_lim;
        lc.has_speed_limit = r.has_speed_lim;
        lc.has_traffic_lights = r.has_tl;
        if (r.poly_job_idx != UINT32_MAX) {
            lc.poly = committed_refs[r.poly_job_idx];
            lc_bboxes[i] = lc.poly.bbox;
        }
        lc_fid_to_idx[lc.fid] = i;

        // Resolve exact NuPlanLaneConnector.stop_lines (intersect baseline, else closest to baseline[0])
        if (r.has_tl) {
            parse_csv_i64(r.sl_fids_str, parsed_sl_fids);
            std::vector<uint32_t> cand_sls;
            for (int64_t sfid : parsed_sl_fids) {
                auto sit = sl_fid_to_idx.find(sfid);
                if (sit != sl_fid_to_idx.end()) cand_sls.push_back(sit->second);
            }
            if (!cand_sls.empty()) {
                lc.sl_start = static_cast<uint32_t>(lc_stop_lines.size());
                if (lc.baseline_idx >= 0) {
                    const auto& bl = baselines[static_cast<size_t>(lc.baseline_idx)];
                    for (uint32_t sidx : cand_sls) {
                        if (poly_intersects_linestring(stop_lines[sidx].poly, bl)) {
                            lc_stop_lines.push_back(sidx);
                        }
                    }
                    if (lc_stop_lines.size() == lc.sl_start) {
                        const double sx = line_xy[2 * bl.pt_start];
                        const double sy = line_xy[2 * bl.pt_start + 1];
                        double best_d = 1e300;
                        uint32_t best_s = cand_sls[0];
                        for (uint32_t sidx : cand_sls) {
                            const double d = poly_distance_to_point(stop_lines[sidx].poly, sx, sy, best_d);
                            if (d < best_d) {
                                best_d = d;
                                best_s = sidx;
                            }
                        }
                        lc_stop_lines.push_back(best_s);
                    }
                } else {
                    for (uint32_t sidx : cand_sls) lc_stop_lines.push_back(sidx);
                }
                lc.sl_count = static_cast<uint32_t>(lc_stop_lines.size()) - lc.sl_start;
            }
        }
    }

    // Flatten lane outgoing/incoming LC adjacency lists (already in LC fid ASC order!)
    for (uint32_t i = 0; i < lanes.size(); ++i) {
        lanes[i].out_lc_start = static_cast<uint32_t>(lane_out_lcs.size());
        lanes[i].out_lc_count = static_cast<uint32_t>(tmp_lane_out[i].size());
        lane_out_lcs.insert(lane_out_lcs.end(), tmp_lane_out[i].begin(), tmp_lane_out[i].end());

        lanes[i].in_lc_start = static_cast<uint32_t>(lane_in_lcs.size());
        lanes[i].in_lc_count = static_cast<uint32_t>(tmp_lane_in[i].size());
        lane_in_lcs.insert(lane_in_lcs.end(), tmp_lane_in[i].begin(), tmp_lane_in[i].end());
    }

    // Flatten roadblock & roadblock-connector interior edges (in exact lane/lc fid ASC order!)
    std::vector<std::vector<uint32_t>> tmp_rb_edges(roadblocks.size());
    for (uint32_t i = 0; i < lanes.size(); ++i) {
        if (lanes[i].roadblock_idx >= 0) {
            tmp_rb_edges[static_cast<size_t>(lanes[i].roadblock_idx)].push_back(i);
        }
    }
    const uint32_t n_lanes_u32 = static_cast<uint32_t>(lanes.size());
    for (uint32_t i = 0; i < lane_connectors.size(); ++i) {
        if (lane_connectors[i].rbc_idx >= 0) {
            tmp_rb_edges[static_cast<size_t>(lane_connectors[i].rbc_idx)].push_back(n_lanes_u32 + i);
        }
    }
    for (uint32_t ri = 0; ri < roadblocks.size(); ++ri) {
        roadblocks[ri].edge_start = static_cast<uint32_t>(rb_interior_edges.size());
        roadblocks[ri].edge_count = static_cast<uint32_t>(tmp_rb_edges[ri].size());
        rb_interior_edges.insert(rb_interior_edges.end(), tmp_rb_edges[ri].begin(), tmp_rb_edges[ri].end());
    }

    // Intersections & Drivable Area polygon tables
    intersection_polys.resize(raw_intersections.size());
    intersection_fids.resize(raw_intersections.size());
    intersection_rowids.resize(raw_intersections.size());
    inter_fid_to_idx.reserve(raw_intersections.size() * 2 + 1);
    std::vector<NativeBBox> inter_bboxes(raw_intersections.size());
    for (size_t i = 0; i < raw_intersections.size(); ++i) {
        intersection_polys[i] = committed_refs[raw_intersections[i].poly_job_idx];
        intersection_fids[i] = raw_intersections[i].fid;
        intersection_rowids[i] = raw_intersections[i].gpkg_rowid;
        inter_fid_to_idx[raw_intersections[i].fid] = static_cast<uint32_t>(i);
        inter_bboxes[i] = intersection_polys[i].bbox;
    }
    drivable_polys.resize(raw_drivable.size());
    drivable_fids.resize(raw_drivable.size());
    std::vector<NativeBBox> driv_bboxes(raw_drivable.size());
    for (size_t i = 0; i < raw_drivable.size(); ++i) {
        drivable_polys[i] = committed_refs[raw_drivable[i].poly_job_idx];
        drivable_fids[i] = raw_drivable[i].fid;
        driv_bboxes[i] = drivable_polys[i].bbox;
    }

    // 9. Build flat BVHs
    lane_bvh.build(lane_bboxes);
    lc_bvh.build(lc_bboxes);
    intersection_bvh.build(inter_bboxes);
    drivable_bvh.build(driv_bboxes);

    return true;
}

// ---------------------------------------------------------------------------
// Thread-safe lazy loader for feature layers (boundaries, lc_geoms, crosswalks,
// walkways, carpark_areas, and extra BVHs).
// ---------------------------------------------------------------------------
std::shared_ptr<const NativeFeatureLayers> NativeCityMap::ensure_feature_layers(int num_threads) const {
    if (feature_layers_ready_.load(std::memory_order_acquire)) {
        return feature_layers_;
    }
    std::lock_guard<std::mutex> lk(feature_layers_mu_);
    if (feature_layers_ready_.load(std::memory_order_relaxed)) {
        return feature_layers_;
    }
    // Verify file identity still matches load_from_gpkg() (closes TOCTOU file replacement window).
    if (has_gpkg_ident_) {
        MapFileIdent cur_id{};
        if (!stat_map_ident(gpkg_path, cur_id) || cur_id.has_sidecar ||
            cur_id.dev != gpkg_dev_ || cur_id.ino != gpkg_ino_ || cur_id.size != gpkg_size_ ||
            cur_id.mtime_sec != gpkg_mtime_sec_ || cur_id.mtime_nsec != gpkg_mtime_nsec_) {
            return nullptr;
        }
    }
    MmapSqliteDb mdb;
    if (!mdb.open(gpkg_path.c_str())) {
        return nullptr;
    }
    // Verify EPSG:4326 SRS for all feature layers loaded here (boundaries, lane_connectors,
    // crosswalks, walkways, carpark_areas) so projected-CRS tables are never double-projected.
    {
        static constexpr std::array<std::string_view, 5> kFeatureSrsTables = {
            "boundaries",
            "lane_connectors",
            "crosswalks",
            "walkways",
            "carpark_areas",
        };
        const auto* t_gc = mdb.find_table("gpkg_geometry_columns");
        if (!t_gc) return nullptr;
        const int c_tn = t_gc->find_col("table_name");
        const int c_srs = t_gc->find_col("srs_id");
        if (c_tn < 0 || c_srs < 0) return nullptr;
        const int max_c = std::max(c_tn, c_srs);
        bool bad_srs = false;
        if (!mdb.scan_table(
                t_gc->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= max_c || cols[c_tn].kind != SqliteCellVal::Kind::Text) return true;
                    const std::string_view tname = cols[c_tn].sv();
                    bool relevant = false;
                    for (std::string_view k : kFeatureSrsTables) {
                        if (tname == k) {
                            relevant = true;
                            break;
                        }
                    }
                    if (!relevant) return true;
                    int64_t srs = 0;
                    if (!cell_to_i64(cols[c_srs], srs) || srs != 4326) {
                        bad_srs = true;
                        return false;
                    }
                    return true;
                },
                max_c) ||
            bad_srs) {
            return nullptr;
        }
    }
    auto fl = std::make_shared<NativeFeatureLayers>();

        // Zero-copy mmap / overflow-arena blob capture
        std::vector<uint8_t> overflow_arena;
        const uint8_t* const mmap_base = mdb.data();
        const uintptr_t mmap_lo = reinterpret_cast<uintptr_t>(mmap_base);
        const uintptr_t mmap_hi = mmap_lo + mdb.file_size();
        struct RawSlice {
            bool in_arena{false};
            size_t off{0};
            size_t len{0};
        };
        auto capture_blob = [&](const uint8_t* ptr, size_t len) -> RawSlice {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
            if (addr >= mmap_lo && addr + len <= mmap_hi) {
                return RawSlice{false, static_cast<size_t>(addr - mmap_lo), len};
            }
            const size_t off = overflow_arena.size();
            overflow_arena.insert(overflow_arena.end(), ptr, ptr + len);
            return RawSlice{true, off, len};
        };
        auto resolve_blob = [&](const RawSlice& s) noexcept -> const uint8_t* {
            return s.in_arena ? (overflow_arena.data() + s.off) : (mmap_base + s.off);
        };
        auto get_fid = [](const SqliteTableSchema* tbl, int c_fid, int64_t rowid,
                          const SqliteCellVal* cols, int ncols, int64_t& out) {
            if (c_fid == tbl->rowid_alias_col && (c_fid >= ncols || cols[c_fid].kind == SqliteCellVal::Kind::Null)) {
                out = rowid;
                return;
            }
            if (c_fid >= 0 && c_fid < ncols && cell_to_i64(cols[c_fid], out)) return;
            out = rowid;
        };

        struct RawFeatLine {
            int64_t fid{0};
            uint8_t kind{0};  // 0 = boundary, 1 = lc_geom
            RawSlice blob{};
        };
        struct RawFeatPoly {
            int64_t fid{0};
            int64_t gpkg_rowid{0};
            uint8_t kind{0};  // 0 = crosswalk, 1 = walkway, 2 = carpark
            RawSlice blob{};
        };
        std::vector<RawFeatLine> line_jobs;
        std::vector<RawFeatPoly> poly_jobs;
        line_jobs.reserve(16000);
        poly_jobs.reserve(1024);

        // 1. Scan boundaries
        if (const auto* tbl = mdb.find_table("boundaries")) {
            const int c_fid = tbl->find_col("fid");
            const int c_geom = tbl->find_col("geom");
            if (c_fid >= 0 && c_geom >= 0) {
                const int mc = std::max(c_fid, c_geom);
                (void)mdb.scan_table(
                    tbl->rootpage,
                    [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                        RawFeatLine j{};
                        get_fid(tbl, c_fid, rid, cols, ncols, j.fid);
                        j.kind = 0;
                        j.blob = capture_blob(cols[c_geom].ptr, cols[c_geom].len);
                        line_jobs.push_back(j);
                        return true;
                    },
                    mc);
            }
        }

        // 2. Scan lane_connectors.geom (LineStrings used by NuPlanMap.get_proximal_map_objects!)
        if (const auto* tbl = mdb.find_table("lane_connectors")) {
            const int c_fid = tbl->find_col("fid");
            const int c_geom = tbl->find_col("geom");
            if (c_fid >= 0 && c_geom >= 0) {
                const int mc = std::max(c_fid, c_geom);
                (void)mdb.scan_table(
                    tbl->rootpage,
                    [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                        RawFeatLine j{};
                        get_fid(tbl, c_fid, rid, cols, ncols, j.fid);
                        j.kind = 1;
                        j.blob = capture_blob(cols[c_geom].ptr, cols[c_geom].len);
                        line_jobs.push_back(j);
                        return true;
                    },
                    mc);
            }
        }

        // 3. Scan crosswalks, walkways, carpark_areas
        const char* poly_tables[3] = {"crosswalks", "walkways", "carpark_areas"};
        for (uint8_t k = 0; k < 3; ++k) {
            if (const auto* tbl = mdb.find_table(poly_tables[k])) {
                const int c_fid = tbl->find_col("fid");
                const int c_geom = tbl->find_col("geom");
                if (c_fid >= 0 && c_geom >= 0) {
                    const int mc = std::max(c_fid, c_geom);
                    (void)mdb.scan_table(
                        tbl->rootpage,
                        [&](int64_t rid, const SqliteCellVal* cols, int ncols) -> bool {
                            if (ncols <= c_geom || cols[c_geom].kind != SqliteCellVal::Kind::Blob) return true;
                            RawFeatPoly j{};
                            j.gpkg_rowid = rid;
                            get_fid(tbl, c_fid, rid, cols, ncols, j.fid);
                            j.kind = k;
                            j.blob = capture_blob(cols[c_geom].ptr, cols[c_geom].len);
                            poly_jobs.push_back(j);
                            return true;
                        },
                        mc);
                }
            }
        }

        // 4. Parallel WKB decode + verified CityUtmProjector + polyline arc-length/headings!
        struct DecodedFeatLine {
            DecodedLine dl;
            std::vector<double> cum_s;
            std::vector<double> headings;
            double total_len{0.0};
        };
        std::vector<DecodedFeatLine> dec_lines(line_jobs.size());
        std::vector<uint8_t> line_ok(line_jobs.size(), 0);
        std::vector<DecodedPolygon> dec_polys(poly_jobs.size());
        std::vector<uint8_t> poly_ok(poly_jobs.size(), 0);
        const size_t n_lj = line_jobs.size();
        const size_t total_j = n_lj + poly_jobs.size();
        parallel_for_range(total_j, num_threads, [&](size_t idx) {
            if (idx < n_lj) {
                const auto& sl = line_jobs[idx].blob;
                auto& fline = dec_lines[idx];
                if (decode_gpkg_linestring(resolve_blob(sl), sl.len, utm_proj, fline.dl)) {
                    const uint32_t np = static_cast<uint32_t>(fline.dl.xy.size() / 2);
                    if (np >= 2) {
                        fline.cum_s.resize(np);
                        fline.headings.resize(np);
                        double cum = 0.0;
                        fline.cum_s[0] = 0.0;
                        for (uint32_t k = 0; k + 1 < np; ++k) {
                            const double dx = fline.dl.xy[2 * (k + 1)] - fline.dl.xy[2 * k];
                            const double dy = fline.dl.xy[2 * (k + 1) + 1] - fline.dl.xy[2 * k + 1];
                            cum += std::hypot(dx, dy);
                            fline.cum_s[k + 1] = cum;
                            fline.headings[k] = std::atan2(dy, dx);
                        }
                        fline.headings[np - 1] = fline.headings[np - 2];
                        fline.total_len = cum;
                    }
                    line_ok[idx] = 1;
                }
            } else {
                const size_t pi = idx - n_lj;
                const auto& sl = poly_jobs[pi].blob;
                if (decode_gpkg_polygon(resolve_blob(sl), sl.len, utm_proj, dec_polys[pi])) {
                    poly_ok[pi] = 1;
                }
            }
        });

        // 5. Commit boundaries and lc_geoms (pre-reserved to avoid arena reallocations)
        size_t total_line_pts = 0;
        size_t n_bnds = 0;
        for (size_t i = 0; i < n_lj; ++i) {
            if (!line_ok[i]) continue;
            const size_t np = dec_lines[i].dl.xy.size() / 2;
            if (np < 2) continue;
            total_line_pts += np;
            if (line_jobs[i].kind == 0) ++n_bnds;
        }
        fl->line_xy.reserve(total_line_pts * 2U);
        fl->line_cum_s.reserve(total_line_pts);
        fl->line_headings.reserve(total_line_pts);
        fl->lc_geoms.resize(lane_connectors.size());
        fl->boundaries.reserve(n_bnds);
        fl->boundary_fid_to_idx.reserve(n_bnds * 2 + 1);
        auto append_line = [&](const DecodedFeatLine& fline, int64_t fid) -> NativeBaseline {
            NativeBaseline bl{};
            const uint32_t np = static_cast<uint32_t>(fline.dl.xy.size() / 2);
            if (np < 2) return bl;
            bl.fid = fid;
            bl.pt_start = static_cast<uint32_t>(fl->line_xy.size() / 2);
            bl.pt_count = np;
            bl.bbox = fline.dl.bbox;
            bl.total_length = fline.total_len;
            fl->line_xy.insert(fl->line_xy.end(), fline.dl.xy.begin(), fline.dl.xy.end());
            fl->line_cum_s.insert(fl->line_cum_s.end(), fline.cum_s.begin(), fline.cum_s.end());
            fl->line_headings.insert(fl->line_headings.end(), fline.headings.begin(), fline.headings.end());
            return bl;
        };
        for (size_t i = 0; i < n_lj; ++i) {
            if (!line_ok[i]) continue;
            const auto& job = line_jobs[i];
            if (job.kind == 0) {
                NativeBaseline bl = append_line(dec_lines[i], job.fid);
                if (bl.pt_count >= 2) {
                    const uint32_t bidx = static_cast<uint32_t>(fl->boundaries.size());
                    fl->boundaries.push_back(bl);
                    fl->boundary_fid_to_idx[job.fid] = bidx;
                }
            } else {
                auto lcit = lc_fid_to_idx.find(job.fid);
                if (lcit != lc_fid_to_idx.end()) {
                    fl->lc_geoms[lcit->second] = append_line(dec_lines[i], job.fid);
                }
            }
        }

        // Resolve O(1) boundary indices for every lane & lane_connector
        fl->lane_left_bnd_idx.assign(lanes.size(), -1);
        fl->lane_right_bnd_idx.assign(lanes.size(), -1);
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto itl = fl->boundary_fid_to_idx.find(lanes[i].left_boundary_fid);
            if (itl != fl->boundary_fid_to_idx.end()) fl->lane_left_bnd_idx[i] = static_cast<int32_t>(itl->second);
            auto itr = fl->boundary_fid_to_idx.find(lanes[i].right_boundary_fid);
            if (itr != fl->boundary_fid_to_idx.end()) fl->lane_right_bnd_idx[i] = static_cast<int32_t>(itr->second);
        }
        fl->lc_left_bnd_idx.assign(lane_connectors.size(), -1);
        fl->lc_right_bnd_idx.assign(lane_connectors.size(), -1);
        for (size_t i = 0; i < lane_connectors.size(); ++i) {
            auto itl = fl->boundary_fid_to_idx.find(lane_connectors[i].left_boundary_fid);
            if (itl != fl->boundary_fid_to_idx.end()) fl->lc_left_bnd_idx[i] = static_cast<int32_t>(itl->second);
            auto itr = fl->boundary_fid_to_idx.find(lane_connectors[i].right_boundary_fid);
            if (itr != fl->boundary_fid_to_idx.end()) fl->lc_right_bnd_idx[i] = static_cast<int32_t>(itr->second);
        }

        // 6. Commit polygons for crosswalks, walkways, carpark_areas (pre-reserved)
        size_t total_parts = 0, total_rings = 0, total_poly_xy = 0;
        size_t cnt_kind[3] = {0, 0, 0};
        for (size_t i = 0; i < poly_jobs.size(); ++i) {
            if (!poly_ok[i]) continue;
            ++cnt_kind[poly_jobs[i].kind];
            total_parts += dec_polys[i].parts.size();
            for (const auto& pt : dec_polys[i].parts) {
                total_rings += pt.rings.size();
                for (const auto& r : pt.rings) total_poly_xy += r.xy.size();
            }
        }
        fl->parts.reserve(total_parts);
        fl->rings.reserve(total_rings);
        fl->poly_xy.reserve(total_poly_xy);
        fl->crosswalks.reserve(cnt_kind[0]);
        fl->cw_fid_to_idx.reserve(cnt_kind[0] * 2 + 1);
        fl->walkways.reserve(cnt_kind[1]);
        fl->wk_fid_to_idx.reserve(cnt_kind[1] * 2 + 1);
        fl->carpark_areas.reserve(cnt_kind[2]);
        fl->cp_fid_to_idx.reserve(cnt_kind[2] * 2 + 1);
        auto commit_fl_poly = [&](const DecodedPolygon& dp) -> NativePolygonRef {
            NativePolygonRef ref{};
            ref.part_start = static_cast<uint32_t>(fl->parts.size());
            ref.part_count = static_cast<uint32_t>(dp.parts.size());
            ref.bbox = dp.bbox;
            for (const auto& pt : dp.parts) {
                NativePolyPart np{};
                np.ring_start = static_cast<uint32_t>(fl->rings.size());
                np.ring_count = static_cast<uint32_t>(pt.rings.size());
                np.bbox = pt.bbox;
                for (const auto& r : pt.rings) {
                    NativeRing nr{};
                    nr.pt_start = static_cast<uint32_t>(fl->poly_xy.size() / 2);
                    nr.pt_count = static_cast<uint32_t>(r.xy.size() / 2);
                    nr.bbox = r.bbox;
                    fl->poly_xy.insert(fl->poly_xy.end(), r.xy.begin(), r.xy.end());
                    fl->rings.push_back(nr);
                }
                fl->parts.push_back(np);
            }
            return ref;
        };
        for (size_t i = 0; i < poly_jobs.size(); ++i) {
            if (!poly_ok[i]) continue;
            NativeNamedPoly np{};
            np.fid = poly_jobs[i].fid;
            np.gpkg_rowid = poly_jobs[i].gpkg_rowid;
            np.poly = commit_fl_poly(dec_polys[i]);
            if (poly_jobs[i].kind == 0) {
                fl->cw_fid_to_idx[np.fid] = static_cast<uint32_t>(fl->crosswalks.size());
                fl->crosswalks.push_back(np);
            } else if (poly_jobs[i].kind == 1) {
                fl->wk_fid_to_idx[np.fid] = static_cast<uint32_t>(fl->walkways.size());
                fl->walkways.push_back(np);
            } else {
                fl->cp_fid_to_idx[np.fid] = static_cast<uint32_t>(fl->carpark_areas.size());
                fl->carpark_areas.push_back(np);
            }
        }

        // 7. Build spatial BVHs for all 7 extra layers in parallel (all threads joined before return -> fork-safe!)
        auto build_bvh_job = [&](size_t jid) {
            if (jid == 0) {
                std::vector<NativeBBox> bb(fl->lc_geoms.size());
                for (size_t i = 0; i < fl->lc_geoms.size(); ++i) {
                    bb[i] = (fl->lc_geoms[i].pt_count >= 2) ? fl->lc_geoms[i].bbox : lane_connectors[i].poly.bbox;
                }
                fl->lc_geom_bvh.build(bb);
            } else if (jid == 1) {
                std::vector<NativeBBox> bb(num_roadblocks);
                for (uint32_t i = 0; i < num_roadblocks; ++i) bb[i] = roadblocks[i].poly.bbox;
                fl->rb_bvh.build(bb);
            } else if (jid == 2) {
                const size_t n_rbc = roadblocks.size() - num_roadblocks;
                std::vector<NativeBBox> bb(n_rbc);
                for (size_t i = 0; i < n_rbc; ++i) bb[i] = roadblocks[num_roadblocks + i].poly.bbox;
                fl->rbc_bvh.build(bb);
            } else if (jid == 3) {
                std::vector<NativeBBox> bb(stop_lines.size());
                for (size_t i = 0; i < stop_lines.size(); ++i) bb[i] = stop_lines[i].poly.bbox;
                fl->sl_bvh.build(bb);
            } else if (jid == 4) {
                std::vector<NativeBBox> bb(fl->crosswalks.size());
                for (size_t i = 0; i < fl->crosswalks.size(); ++i) bb[i] = fl->crosswalks[i].poly.bbox;
                fl->cw_bvh.build(bb);
            } else if (jid == 5) {
                std::vector<NativeBBox> bb(fl->walkways.size());
                for (size_t i = 0; i < fl->walkways.size(); ++i) bb[i] = fl->walkways[i].poly.bbox;
                fl->wk_bvh.build(bb);
            } else if (jid == 6) {
                std::vector<NativeBBox> bb(fl->carpark_areas.size());
                for (size_t i = 0; i < fl->carpark_areas.size(); ++i) bb[i] = fl->carpark_areas[i].poly.bbox;
                fl->cp_bvh.build(bb);
            }
        };
        if (num_threads <= 1) {
            for (size_t j = 0; j < 7; ++j) build_bvh_job(j);
        } else {
            const int nt = std::min(num_threads, 7);
            std::atomic<size_t> next_j{0};
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                ths.emplace_back([&]() {
                    for (;;) {
                        const size_t j = next_j.fetch_add(1, std::memory_order_relaxed);
                        if (j >= 7) break;
                        build_bvh_job(j);
                    }
                });
            }
            for (auto& th : ths) th.join();
        }

        feature_layers_ = std::move(fl);
        feature_layers_ready_.store(true, std::memory_order_release);
    return feature_layers_;
}

// ---------------------------------------------------------------------------
// Exact Geometry Predicates (arena-parameterized + NativeCityMap wrappers)
// ---------------------------------------------------------------------------
namespace {
inline bool seg_intersects_box_2d(
    double x0, double y0, double x1, double y1,
    double minx, double miny, double maxx, double maxy) noexcept {
    if (std::max(x0, x1) < minx || std::min(x0, x1) > maxx ||
        std::max(y0, y1) < miny || std::min(y0, y1) > maxy) {
        return false;
    }
    if ((x0 >= minx && x0 <= maxx && y0 >= miny && y0 <= maxy) ||
        (x1 >= minx && x1 <= maxx && y1 >= miny && y1 <= maxy)) {
        return true;
    }
    double t0 = 0.0, t1 = 1.0;
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    if (dx == 0.0) {
        if (x0 < minx || x0 > maxx) return false;
    } else {
        const double inv = 1.0 / dx;
        double ta = (minx - x0) * inv;
        double tb = (maxx - x0) * inv;
        if (ta > tb) std::swap(ta, tb);
        if (ta > t0) t0 = ta;
        if (tb < t1) t1 = tb;
        if (t0 > t1) return false;
    }
    if (dy == 0.0) {
        if (y0 < miny || y0 > maxy) return false;
    } else {
        const double inv = 1.0 / dy;
        double ta = (miny - y0) * inv;
        double tb = (maxy - y0) * inv;
        if (ta > tb) std::swap(ta, tb);
        if (ta > t0) t0 = ta;
        if (tb < t1) t1 = tb;
        if (t0 > t1) return false;
    }
    return t0 <= t1;
}

inline bool poly_covers_point_v(
    const PolyArenaView& av, const NativePolygonRef& pref, double x, double y) noexcept {
    if (pref.part_count == 0 || !pref.bbox.contains_pt(x, y)) return false;
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = av.parts[pref.part_start + pi];
        if (part.ring_count == 0 || !part.bbox.contains_pt(x, y)) continue;
        bool on_b = false;
        const bool in_ext = NativeCityMap::ring_contains_strict_v(av, av.rings[part.ring_start], x, y, on_b);
        if (on_b) return true;
        if (!in_ext) continue;
        bool strictly_in_hole = false;
        for (uint32_t ri = 1; ri < part.ring_count; ++ri) {
            bool hb = false;
            if (NativeCityMap::ring_contains_strict_v(av, av.rings[part.ring_start + ri], x, y, hb)) {
                strictly_in_hole = true;
                break;
            }
            if (hb) return true;
        }
        if (!strictly_in_hole) return true;
    }
    return false;
}
}  // namespace

bool NativeCityMap::ring_contains_strict_v(
    const PolyArenaView& av, const NativeRing& r, double x, double y, bool& on_boundary) noexcept {
    on_boundary = false;
    if (!r.bbox.contains_pt(x, y) || r.pt_count < 4) return false;
    const double* xy = av.poly_xy + static_cast<size_t>(r.pt_start) * 2U;
    const uint32_t n_seg = r.pt_count - 1U;
    bool inside = false;
    for (uint32_t i = 0; i < n_seg; ++i) {
        const double x1 = xy[2 * i], y1 = xy[2 * i + 1];
        const double x2 = xy[2 * i + 2], y2 = xy[2 * i + 3];
        if ((x >= std::min(x1, x2) && x <= std::max(x1, x2)) &&
            (y >= std::min(y1, y2) && y <= std::max(y1, y2))) {
            const double cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
            if (cross == 0.0) {
                on_boundary = true;
                return false;
            }
        }
        if ((y1 > y) != (y2 > y)) {
            const double x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1);
            if (x == x_int) {
                on_boundary = true;
                return false;
            }
            if (x < x_int) {
                inside = !inside;
            }
        }
    }
    return inside;
}

bool NativeCityMap::poly_contains_point_v(
    const PolyArenaView& av, const NativePolygonRef& pref, double x, double y) noexcept {
    if (pref.part_count == 0 || !pref.bbox.contains_pt(x, y)) return false;
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = av.parts[pref.part_start + pi];
        if (part.ring_count == 0 || !part.bbox.contains_pt(x, y)) continue;
        bool on_b = false;
        if (!ring_contains_strict_v(av, av.rings[part.ring_start], x, y, on_b)) {
            continue;
        }
        bool in_hole = false;
        for (uint32_t ri = 1; ri < part.ring_count; ++ri) {
            bool hole_b = false;
            if (ring_contains_strict_v(av, av.rings[part.ring_start + ri], x, y, hole_b) || hole_b) {
                in_hole = true;
                break;
            }
        }
        if (!in_hole) return true;
    }
    return false;
}

double NativeCityMap::poly_distance_to_point_v(
    const PolyArenaView& av, const NativePolygonRef& pref, double x, double y, double ub) noexcept {
    if (pref.part_count == 0) return std::numeric_limits<double>::infinity();
    const double ub_sq = (ub < 1e150) ? (ub * ub) : std::numeric_limits<double>::infinity();
    if (pref.bbox.dist_sq_to_pt(x, y) >= ub_sq) return ub;

    double best_sq = ub_sq;
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = av.parts[pref.part_start + pi];
        if (part.ring_count == 0) continue;
        if (part.bbox.dist_sq_to_pt(x, y) >= best_sq) continue;
        if (part.bbox.contains_pt(x, y)) {
            bool on_b = false;
            const bool in_ext = ring_contains_strict_v(av, av.rings[part.ring_start], x, y, on_b);
            if (on_b) return 0.0;
            if (in_ext) {
                bool in_hole = false;
                for (uint32_t ri = 1; ri < part.ring_count; ++ri) {
                    bool hb = false;
                    if (ring_contains_strict_v(av, av.rings[part.ring_start + ri], x, y, hb)) {
                        in_hole = true;
                        break;
                    }
                    if (hb) return 0.0;
                }
                if (!in_hole) return 0.0;
            }
        }
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = av.rings[part.ring_start + ri];
            if (ring.bbox.dist_sq_to_pt(x, y) >= best_sq) continue;
            const double* xy = av.poly_xy + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t n_seg = ring.pt_count - 1U;
            for (uint32_t i = 0; i < n_seg; ++i) {
                const double d2 = pt_seg_dist_sq(x, y, xy[2 * i], xy[2 * i + 1], xy[2 * i + 2], xy[2 * i + 3]);
                if (d2 < best_sq) {
                    best_sq = d2;
                    if (best_sq == 0.0) return 0.0;
                }
            }
        }
    }
    return std::sqrt(best_sq);
}

bool NativeCityMap::poly_intersects_box_v(
    const PolyArenaView& av, const NativePolygonRef& pref,
    double minx, double miny, double maxx, double maxy) noexcept {
    if (pref.part_count == 0) return false;
    const NativeBBox qb{minx, miny, maxx, maxy};
    if (!pref.bbox.overlaps(qb)) return false;
    // Fast check: any of the 4 box corners covered by polygon
    if (poly_covers_point_v(av, pref, minx, miny) || poly_covers_point_v(av, pref, maxx, miny) ||
        poly_covers_point_v(av, pref, maxx, maxy) || poly_covers_point_v(av, pref, minx, maxy)) {
        return true;
    }
    // Check if any ring segment intersects (or has a vertex inside) the closed box
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = av.parts[pref.part_start + pi];
        if (!part.bbox.overlaps(qb)) continue;
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = av.rings[part.ring_start + ri];
            if (!ring.bbox.overlaps(qb) || ring.pt_count < 2) continue;
            const double* xy = av.poly_xy + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t n_seg = ring.pt_count - 1U;
            for (uint32_t i = 0; i < n_seg; ++i) {
                if (seg_intersects_box_2d(
                        xy[2 * i], xy[2 * i + 1], xy[2 * i + 2], xy[2 * i + 3], minx, miny, maxx, maxy)) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool NativeCityMap::line_intersects_box(
    const double* xy, uint32_t pt_count, const NativeBBox& bbox,
    double minx, double miny, double maxx, double maxy) noexcept {
    if (pt_count < 2) return false;
    if (!bbox.overlaps(NativeBBox{minx, miny, maxx, maxy})) return false;
    for (uint32_t i = 0; i + 1 < pt_count; ++i) {
        if (seg_intersects_box_2d(
                xy[2 * i], xy[2 * i + 1], xy[2 * i + 2], xy[2 * i + 3], minx, miny, maxx, maxy)) {
            return true;
        }
    }
    return false;
}

double NativeCityMap::line_distance_to_point(
    const double* xy, uint32_t pt_count, const NativeBBox& bbox,
    double x, double y, double ub) noexcept {
    if (pt_count < 2) return std::numeric_limits<double>::infinity();
    const double ub_sq = (ub < 1e150) ? (ub * ub) : std::numeric_limits<double>::infinity();
    if (bbox.dist_sq_to_pt(x, y) >= ub_sq) return ub;
    double best_sq = ub_sq;
    for (uint32_t i = 0; i + 1 < pt_count; ++i) {
        const double d2 = pt_seg_dist_sq(x, y, xy[2 * i], xy[2 * i + 1], xy[2 * i + 2], xy[2 * i + 3]);
        if (d2 < best_sq) {
            best_sq = d2;
            if (best_sq == 0.0) return 0.0;
        }
    }
    return std::sqrt(best_sq);
}

bool NativeCityMap::ring_contains_strict(const NativeRing& r, double x, double y, bool& on_boundary) const noexcept {
    return ring_contains_strict_v(arena_view(), r, x, y, on_boundary);
}

bool NativeCityMap::poly_contains_point(const NativePolygonRef& pref, double x, double y) const noexcept {
    return poly_contains_point_v(arena_view(), pref, x, y);
}

double NativeCityMap::poly_distance_to_point(
    const NativePolygonRef& pref, double x, double y, double ub) const noexcept {
    return poly_distance_to_point_v(arena_view(), pref, x, y, ub);
}

bool NativeCityMap::poly_intersects_box(
    const NativePolygonRef& pref, double minx, double miny, double maxx, double maxy) const noexcept {
    return poly_intersects_box_v(arena_view(), pref, minx, miny, maxx, maxy);
}

bool NativeCityMap::poly_intersects_linestring(const NativePolygonRef& pref, const NativeBaseline& bl) const noexcept {
    if (pref.part_count == 0 || bl.pt_count < 2 || !pref.bbox.overlaps(bl.bbox)) return false;
    const double* lxy = line_xy.data() + static_cast<size_t>(bl.pt_start) * 2U;
    // 1. Check if any vertex lies inside or on boundary of polygon
    for (uint32_t k = 0; k < bl.pt_count; ++k) {
        const double px = lxy[2 * k], py = lxy[2 * k + 1];
        if (!pref.bbox.contains_pt(px, py)) continue;
        if (poly_distance_to_point(pref, px, py, 1e-12) == 0.0) return true;
    }
    // 2. Check segment-segment intersections
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = parts[pref.part_start + pi];
        if (!part.bbox.overlaps(bl.bbox)) continue;
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = rings[part.ring_start + ri];
            if (!ring.bbox.overlaps(bl.bbox)) continue;
            const double* rxy = poly_xy.data() + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t rsegs = ring.pt_count - 1U;
            for (uint32_t k = 0; k + 1 < bl.pt_count; ++k) {
                const double ax = lxy[2 * k], ay = lxy[2 * k + 1];
                const double bx = lxy[2 * k + 2], by = lxy[2 * k + 3];
                if (std::max(ax, bx) < ring.bbox.minx || std::min(ax, bx) > ring.bbox.maxx ||
                    std::max(ay, by) < ring.bbox.miny || std::min(ay, by) > ring.bbox.maxy) {
                    continue;
                }
                for (uint32_t s = 0; s < rsegs; ++s) {
                    if (segs_intersect_2d(
                            ax, ay, bx, by, rxy[2 * s], rxy[2 * s + 1], rxy[2 * s + 2], rxy[2 * s + 3])) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool NativeCityMap::poly_intersects_obb(
    const NativePolygonRef& pref, double cx, double cy, double hx, double hy, double ux, double uy) const noexcept {
    if (pref.part_count == 0) return false;
    const double vx = -uy, vy = ux;
    const double c[4][2] = {
        {cx + hx * ux + hy * vx, cy + hx * uy + hy * vy},
        {cx - hx * ux + hy * vx, cy - hx * uy + hy * vy},
        {cx - hx * ux - hy * vx, cy - hx * uy - hy * vy},
        {cx + hx * ux - hy * vx, cy + hx * uy - hy * vy},
    };
    const double ob_minx = std::min({c[0][0], c[1][0], c[2][0], c[3][0]});
    const double ob_maxx = std::max({c[0][0], c[1][0], c[2][0], c[3][0]});
    const double ob_miny = std::min({c[0][1], c[1][1], c[2][1], c[3][1]});
    const double ob_maxy = std::max({c[0][1], c[1][1], c[2][1], c[3][1]});
    if (ob_maxx < pref.bbox.minx || ob_minx > pref.bbox.maxx ||
        ob_maxy < pref.bbox.miny || ob_miny > pref.bbox.maxy) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (poly_contains_point(pref, c[i][0], c[i][1])) return true;
    }
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = parts[pref.part_start + pi];
        if (ob_maxx < part.bbox.minx || ob_minx > part.bbox.maxx ||
            ob_maxy < part.bbox.miny || ob_miny > part.bbox.maxy) {
            continue;
        }
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = rings[part.ring_start + ri];
            if (ob_maxx < ring.bbox.minx || ob_minx > ring.bbox.maxx ||
                ob_maxy < ring.bbox.miny || ob_miny > ring.bbox.maxy) {
                continue;
            }
            const double* rxy = poly_xy.data() + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t rsegs = ring.pt_count - 1U;
            for (uint32_t s = 0; s < rsegs; ++s) {
                const double sx0 = rxy[2 * s], sy0 = rxy[2 * s + 1];
                const double sx1 = rxy[2 * s + 2], sy1 = rxy[2 * s + 3];
                if (std::max(sx0, sx1) < ob_minx || std::min(sx0, sx1) > ob_maxx ||
                    std::max(sy0, sy1) < ob_miny || std::min(sy0, sy1) > ob_maxy) {
                    continue;
                }
                const double d0x = sx0 - cx, d0y = sy0 - cy;
                const double u0 = d0x * ux + d0y * uy;
                const double v0 = d0x * vx + d0y * vy;
                if (std::fabs(u0) <= hx && std::fabs(v0) <= hy) return true;
                const double d1x = sx1 - cx, d1y = sy1 - cy;
                const double u1 = d1x * ux + d1y * uy;
                const double v1 = d1x * vx + d1y * vy;
                if (std::fabs(u1) <= hx && std::fabs(v1) <= hy) return true;
                if (std::max(u0, u1) < -hx || std::min(u0, u1) > hx ||
                    std::max(v0, v1) < -hy || std::min(v0, v1) > hy) {
                    continue;
                }
                // Liang-Barsky clip in OBB local frame; exact global fallback only on 1e-12 grazing!
                double t0 = 0.0, t1 = 1.0;
                const double du = u1 - u0, dv = v1 - v0;
                bool ok = true;
                if (du == 0.0) {
                    if (u0 < -hx || u0 > hx) ok = false;
                } else {
                    const double inv = 1.0 / du;
                    double ta = (-hx - u0) * inv;
                    double tb = (hx - u0) * inv;
                    if (ta > tb) std::swap(ta, tb);
                    if (ta > t0) t0 = ta;
                    if (tb < t1) t1 = tb;
                }
                if (ok) {
                    if (dv == 0.0) {
                        if (v0 < -hy || v0 > hy) ok = false;
                    } else {
                        const double inv = 1.0 / dv;
                        double ta = (-hy - v0) * inv;
                        double tb = (hy - v0) * inv;
                        if (ta > tb) std::swap(ta, tb);
                        if (ta > t0) t0 = ta;
                        if (tb < t1) t1 = tb;
                    }
                }
                if (!ok || t0 > t1 + 1e-12) continue;
                if (t0 < t1 - 1e-12) return true;
                for (int e = 0; e < 4; ++e) {
                    const int e2 = (e + 1) & 3;
                    if (seg_seg_dist_sq(c[e][0], c[e][1], c[e2][0], c[e2][1], sx0, sy0, sx1, sy1) == 0.0) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

double NativeCityMap::poly_distance_to_obb(
    const NativePolygonRef& pref, double cx, double cy, double hx, double hy, double ux, double uy,
    double max_dist) const noexcept {
    if (pref.part_count == 0) return std::numeric_limits<double>::infinity();
    const double vx = -uy, vy = ux;
    const double c[4][2] = {
        {cx + hx * ux + hy * vx, cy + hx * uy + hy * vy},
        {cx - hx * ux + hy * vx, cy - hx * uy + hy * vy},
        {cx - hx * ux - hy * vx, cy - hx * uy - hy * vy},
        {cx + hx * ux - hy * vx, cy + hx * uy - hy * vy},
    };
    const double ob_minx = std::min({c[0][0], c[1][0], c[2][0], c[3][0]});
    const double ob_maxx = std::max({c[0][0], c[1][0], c[2][0], c[3][0]});
    const double ob_miny = std::min({c[0][1], c[1][1], c[2][1], c[3][1]});
    const double ob_maxy = std::max({c[0][1], c[1][1], c[2][1], c[3][1]});
    auto bbox_dist_sq = [&](const NativeBBox& b) noexcept -> double {
        double dx = 0.0;
        if (ob_maxx < b.minx) dx = b.minx - ob_maxx;
        else if (b.maxx < ob_minx) dx = ob_minx - b.maxx;
        double dy = 0.0;
        if (ob_maxy < b.miny) dy = b.miny - ob_maxy;
        else if (b.maxy < ob_miny) dy = ob_miny - b.maxy;
        return dx * dx + dy * dy;
    };
    if (max_dist <= 0.0) {
        return poly_intersects_obb(pref, cx, cy, hx, hy, ux, uy) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    double best_sq = (max_dist < 1e150) ? (max_dist * max_dist) : std::numeric_limits<double>::infinity();
    if (bbox_dist_sq(pref.bbox) > best_sq) return std::numeric_limits<double>::infinity();
    // Check if any OBB corner is inside polygon (only when OBB overlaps pref.bbox!)
    if (ob_maxx >= pref.bbox.minx && ob_minx <= pref.bbox.maxx &&
        ob_maxy >= pref.bbox.miny && ob_miny <= pref.bbox.maxy) {
        for (int i = 0; i < 4; ++i) {
            if (poly_contains_point(pref, c[i][0], c[i][1])) return 0.0;
        }
    }
    // Local-frame helper: squared distance from segment (u0,v0)-(u1,v1) to axis-aligned box [-hx, hx] x [-hy, hy]
    auto local_seg_to_aabb_sq = [&](double u0, double v0, double u1, double v1, double cur_best_sq) noexcept -> double {
        const double umin = std::min(u0, u1), umax = std::max(u0, u1);
        const double vmin = std::min(v0, v1), vmax = std::max(v0, v1);
        const double du_lb = (umax < -hx) ? (-hx - umax) : ((umin > hx) ? (umin - hx) : 0.0);
        const double dv_lb = (vmax < -hy) ? (-hy - vmax) : ((vmin > hy) ? (vmin - hy) : 0.0);
        if (du_lb * du_lb + dv_lb * dv_lb >= cur_best_sq) return cur_best_sq;
        double d2 = cur_best_sq;
        // Endpoint-to-box distances tighten d2 immediately!
        auto pt_box_sq = [&](double u, double v) noexcept -> double {
            const double du = (u < -hx) ? (-hx - u) : ((u > hx) ? (u - hx) : 0.0);
            const double dv = (v < -hy) ? (-hy - v) : ((v > hy) ? (v - hy) : 0.0);
            return du * du + dv * dv;
        };
        const double e0 = pt_box_sq(u0, v0);
        if (e0 < d2) { d2 = e0; if (d2 == 0.0) return 0.0; }
        const double e1 = pt_box_sq(u1, v1);
        if (e1 < d2) { d2 = e1; if (d2 == 0.0) return 0.0; }
        // Closest point on segment to each facing box corner / edge!
        const double su = u1 - u0, sv = v1 - v0;
        const double slen2 = su * su + sv * sv;
        if (slen2 == 0.0) return d2;
        const double inv_s2 = 1.0 / slen2;
        // Check interior crossing of box when local AABBs overlap
        if (du_lb == 0.0 && dv_lb == 0.0) {
            double t0 = 0.0, t1 = 1.0;
            bool ok = true;
            if (su == 0.0) {
                if (u0 < -hx || u0 > hx) ok = false;
            } else {
                const double inv = 1.0 / su;
                double ta = (-hx - u0) * inv, tb = (hx - u0) * inv;
                if (ta > tb) std::swap(ta, tb);
                if (ta > t0) t0 = ta;
                if (tb < t1) t1 = tb;
            }
            if (ok) {
                if (sv == 0.0) {
                    if (v0 < -hy || v0 > hy) ok = false;
                } else {
                    const double inv = 1.0 / sv;
                    double ta = (-hy - v0) * inv, tb = (hy - v0) * inv;
                    if (ta > tb) std::swap(ta, tb);
                    if (ta > t0) t0 = ta;
                    if (tb < t1) t1 = tb;
                }
            }
            if (ok && t0 <= t1) return 0.0;
        }
        // Only box corners facing the segment can be closest interior points on the segment
        auto check_corner = [&](double cu, double cv) noexcept {
            const double t = std::clamp(((cu - u0) * su + (cv - v0) * sv) * inv_s2, 0.0, 1.0);
            const double rx = (u0 + t * su) - cu;
            const double ry = (v0 + t * sv) - cv;
            const double cd2 = rx * rx + ry * ry;
            if (cd2 < d2) d2 = cd2;
        };
        if (umax > -hx && vmax > -hy) check_corner(hx, hy);
        if (umin < hx && vmax > -hy) check_corner(-hx, hy);
        if (umin < hx && vmin < hy) check_corner(-hx, -hy);
        if (umax > -hx && vmin < hy) check_corner(hx, -hy);
        return d2;
    };
    for (uint32_t pi = 0; pi < pref.part_count; ++pi) {
        const auto& part = parts[pref.part_start + pi];
        if (bbox_dist_sq(part.bbox) >= best_sq) continue;
        for (uint32_t ri = 0; ri < part.ring_count; ++ri) {
            const auto& ring = rings[part.ring_start + ri];
            if (bbox_dist_sq(ring.bbox) >= best_sq) continue;
            const double* rxy = poly_xy.data() + static_cast<size_t>(ring.pt_start) * 2U;
            const uint32_t rsegs = ring.pt_count - 1U;
            if (rsegs == 0) continue;
            double pu = (rxy[0] - cx) * ux + (rxy[1] - cy) * uy;
            double pv = (rxy[0] - cx) * vx + (rxy[1] - cy) * vy;
            for (uint32_t s = 0; s < rsegs; ++s) {
                const double nu = (rxy[2 * s + 2] - cx) * ux + (rxy[2 * s + 3] - cy) * uy;
                const double nv = (rxy[2 * s + 2] - cx) * vx + (rxy[2 * s + 3] - cy) * vy;
                const double d2 = local_seg_to_aabb_sq(pu, pv, nu, nv, best_sq);
                if (d2 < best_sq) {
                    best_sq = d2;
                    if (best_sq == 0.0) return 0.0;
                }
                pu = nu;
                pv = nv;
            }
        }
    }
    return std::sqrt(best_sq);
}

// ---------------------------------------------------------------------------
// High-level NuPlanMap spatial queries
// ---------------------------------------------------------------------------
bool NativeCityMap::is_in_drivable_area(double x, double y) const noexcept {
    bool hit = false;
    drivable_bvh.query_point(x, y, [&](uint32_t idx) noexcept -> bool {
        if (poly_contains_point(drivable_polys[idx], x, y)) {
            hit = true;
            return false;
        }
        return true;
    });
    return hit;
}

bool NativeCityMap::is_in_intersection(double x, double y) const noexcept {
    bool hit = false;
    intersection_bvh.query_point(x, y, [&](uint32_t idx) noexcept -> bool {
        if (poly_contains_point(intersection_polys[idx], x, y)) {
            hit = true;
            return false;
        }
        return true;
    });
    return hit;
}

bool NativeCityMap::is_in_lanes(double x, double y) const noexcept {
    bool hit = false;
    lane_bvh.query_point(x, y, [&](uint32_t idx) noexcept -> bool {
        if (poly_contains_point(lanes[idx].poly, x, y)) {
            hit = true;
            return false;
        }
        return true;
    });
    return hit;
}

int32_t NativeCityMap::get_one_lane_at(double x, double y) const noexcept {
    int32_t best = -1;
    lane_bvh.query_point(x, y, [&](uint32_t idx) noexcept -> bool {
        if (best >= 0 && static_cast<int32_t>(idx) >= best) return true;
        if (poly_contains_point(lanes[idx].poly, x, y)) {
            best = static_cast<int32_t>(idx);
        }
        return true;
    });
    return best;
}

void NativeCityMap::get_all_lanes_at(double x, double y, std::vector<uint32_t>& out) const {
    out.clear();
    lane_bvh.query_point(x, y, [&](uint32_t idx) -> bool {
        if (poly_contains_point(lanes[idx].poly, x, y)) {
            out.push_back(idx);
        }
        return true;
    });
    if (out.size() > 1) std::sort(out.begin(), out.end());
}

void NativeCityMap::get_all_lcs_at(double x, double y, std::vector<uint32_t>& out) const {
    out.clear();
    lc_bvh.query_point(x, y, [&](uint32_t idx) -> bool {
        if (poly_contains_point(lane_connectors[idx].poly, x, y)) {
            out.push_back(idx);
        }
        return true;
    });
    if (out.size() > 1) {
        std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) noexcept {
            const int64_t ra = lane_connectors[a].poly_rowid;
            const int64_t rb = lane_connectors[b].poly_rowid;
            return (ra != rb) ? (ra < rb) : (a < b);
        });
    }
}

double NativeCityMap::distance_to_nearest_drivable(double x, double y) const noexcept {
    if (drivable_bvh.nodes.empty() || !std::isfinite(x) || !std::isfinite(y)) {
        return std::numeric_limits<double>::infinity();
    }
    double best_d = std::numeric_limits<double>::infinity();
    double best_sq = std::numeric_limits<double>::infinity();
    // Branch-and-bound traversal ordered by closer child bbox first
    struct Entry {
        int32_t node;
        double d2;
    };
    Entry stack[128];
    int sp = 0;
    stack[sp++] = {0, drivable_bvh.nodes[0].bbox.dist_sq_to_pt(x, y)};
    while (sp > 0) {
        const Entry e = stack[--sp];
        if (e.d2 >= best_sq) continue;
        const auto& n = drivable_bvh.nodes[static_cast<size_t>(e.node)];
        if (n.left < 0) {
            const uint32_t start = static_cast<uint32_t>(-(n.left + 1));
            const uint32_t count = static_cast<uint32_t>(n.right);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t idx = drivable_bvh.items[start + i];
                const double d = poly_distance_to_point(drivable_polys[idx], x, y, best_d);
                if (d < best_d) {
                    best_d = d;
                    best_sq = d * d;
                    if (best_d == 0.0) return 0.0;
                }
            }
        } else {
            const double dl = drivable_bvh.nodes[static_cast<size_t>(n.left)].bbox.dist_sq_to_pt(x, y);
            const double dr = drivable_bvh.nodes[static_cast<size_t>(n.right)].bbox.dist_sq_to_pt(x, y);
            if (dl < dr) {
                if (dr < best_sq) stack[sp++] = {n.right, dr};
                if (dl < best_sq) stack[sp++] = {n.left, dl};
            } else {
                if (dl < best_sq) stack[sp++] = {n.left, dl};
                if (dr < best_sq) stack[sp++] = {n.right, dr};
            }
        }
    }
    return best_d;
}

// ---------------------------------------------------------------------------
// Generic Polyline Queries (shared by baselines AND boundaries)
// ---------------------------------------------------------------------------
double NativeCityMap::polyline_project_point_v(
    const NativeBaseline& bl, const double* line_xy_base, const double* line_cum_s_base,
    double x, double y) noexcept {
    if (bl.pt_count < 2) return 0.0;
    const double* xy = line_xy_base + static_cast<size_t>(bl.pt_start) * 2U;
    const double* cs = line_cum_s_base + bl.pt_start;
    const uint32_t n_seg = bl.pt_count - 1U;
    double best_d2 = std::numeric_limits<double>::infinity();
    uint32_t best_i = 0;
    double best_t = 0.0;
    for (uint32_t i = 0; i < n_seg; ++i) {
        const double ax = xy[2 * i], ay = xy[2 * i + 1];
        const double bx = xy[2 * i + 2], by = xy[2 * i + 3];
        const double dx = bx - ax, dy = by - ay;
        const double l2 = dx * dx + dy * dy;
        double t = 0.0;
        if (l2 > 0.0) {
            t = ((x - ax) * dx + (y - ay) * dy) / l2;
            if (t < 0.0) t = 0.0;
            else if (t > 1.0) t = 1.0;
        }
        const double rx = ax + t * dx - x;
        const double ry = ay + t * dy - y;
        const double d2 = rx * rx + ry * ry;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_i = i;
            best_t = t;
        }
    }
    return cs[best_i] + best_t * (cs[best_i + 1] - cs[best_i]);
}

void NativeCityMap::polyline_interpolate_v(
    const NativeBaseline& bl, const double* line_xy_base, const double* line_cum_s_base,
    double s, double& out_x, double& out_y) noexcept {
    if (bl.pt_count == 0) {
        out_x = 0.0;
        out_y = 0.0;
        return;
    }
    const double* xy = line_xy_base + static_cast<size_t>(bl.pt_start) * 2U;
    const double* cs = line_cum_s_base + bl.pt_start;
    if (s <= 0.0 || bl.pt_count == 1) {
        out_x = xy[0];
        out_y = xy[1];
        return;
    }
    if (s >= bl.total_length) {
        out_x = xy[2 * (bl.pt_count - 1)];
        out_y = xy[2 * (bl.pt_count - 1) + 1];
        return;
    }
    const double* it = std::upper_bound(cs, cs + bl.pt_count, s);
    uint32_t idx = (it > cs) ? static_cast<uint32_t>(it - cs - 1) : 0U;
    if (idx + 1 >= bl.pt_count) idx = bl.pt_count - 2;
    const double seg_len = cs[idx + 1] - cs[idx];
    const double t = (seg_len > 0.0) ? std::clamp((s - cs[idx]) / seg_len, 0.0, 1.0) : 0.0;
    out_x = xy[2 * idx] + t * (xy[2 * idx + 2] - xy[2 * idx]);
    out_y = xy[2 * idx + 1] + t * (xy[2 * idx + 3] - xy[2 * idx + 1]);
}

void NativeCityMap::polyline_nearest_pose_v(
    const NativeBaseline& bl, const double* line_xy_base, const double* line_cum_s_base,
    double x, double y, double& out_x, double& out_y, double& out_h, double& out_s) noexcept {
    const double s = polyline_project_point_v(bl, line_xy_base, line_cum_s_base, x, y);
    out_s = s;
    polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s, out_x, out_y);
    constexpr double kDh = 0.5;
    double x2 = 0.0, y2 = 0.0;
    polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s + kDh, x2, y2);
    if (x2 == out_x && y2 == out_y) {
        polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s - kDh, x2, y2);
        out_h = std::atan2(out_y - y2, out_x - x2);
    } else {
        out_h = std::atan2(y2 - out_y, x2 - out_x);
    }
}

double NativeCityMap::polyline_curvature_at_v(
    const NativeBaseline& bl, const double* line_xy_base, const double* line_cum_s_base,
    double s, double dist_curv) noexcept {
    const double L = bl.total_length;
    double s1 = 0.0, s2 = 0.0, s3 = 0.0;
    if (L < 2.0 * dist_curv) {
        s1 = 0.0;
        s2 = 0.5 * L;
        s3 = L;
    } else if (s - dist_curv < 0.0) {
        s1 = 0.0;
        s2 = dist_curv;
        s3 = 2.0 * dist_curv;
    } else if (s + dist_curv > L) {
        s1 = L - 2.0 * dist_curv;
        s2 = L - dist_curv;
        s3 = L;
    } else {
        s1 = s - dist_curv;
        s2 = s;
        s3 = s + dist_curv;
    }
    double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0, x3 = 0.0, y3 = 0.0;
    polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s1, x1, y1);
    polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s2, x2, y2);
    polyline_interpolate_v(bl, line_xy_base, line_cum_s_base, s3, x3, y3);
    const double a = std::hypot(x1 - x2, y1 - y2);
    const double b = std::hypot(x2 - x3, y2 - y3);
    const double c = std::hypot(x3 - x1, y3 - y1);
    const double surface_2 = (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c));
    if (surface_2 < 1e-6) return 0.0;
    const double k = std::sqrt(surface_2) / 4.0;
    const double den = a * b * c;
    const double curv = (std::fabs(den) > 1e-8) ? (4.0 * k / den) : 0.0;
    const double cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);
    const double pos = (cross > 0.0) ? 1.0 : ((cross < 0.0) ? -1.0 : 0.0);
    return pos * curv;
}

// ---------------------------------------------------------------------------
// Baseline Path Queries
// ---------------------------------------------------------------------------
double NativeCityMap::baseline_project_point(int32_t bl_idx, double x, double y, bool /*math_exact*/) const noexcept {
    if (bl_idx < 0 || static_cast<size_t>(bl_idx) >= baselines.size()) return 0.0;
    return polyline_project_point_v(baselines[static_cast<size_t>(bl_idx)], line_xy.data(), line_cum_s.data(), x, y);
}

void NativeCityMap::baseline_interpolate(int32_t bl_idx, double s, double& out_x, double& out_y) const noexcept {
    if (bl_idx < 0 || static_cast<size_t>(bl_idx) >= baselines.size()) {
        out_x = 0.0;
        out_y = 0.0;
        return;
    }
    polyline_interpolate_v(baselines[static_cast<size_t>(bl_idx)], line_xy.data(), line_cum_s.data(), s, out_x, out_y);
}

void NativeCityMap::baseline_nearest_pose(
    int32_t bl_idx, double x, double y, double& out_x, double& out_y, double& out_h, double& out_s) const noexcept {
    if (bl_idx < 0 || static_cast<size_t>(bl_idx) >= baselines.size()) {
        out_x = 0.0;
        out_y = 0.0;
        out_h = 0.0;
        out_s = 0.0;
        return;
    }
    polyline_nearest_pose_v(
        baselines[static_cast<size_t>(bl_idx)], line_xy.data(), line_cum_s.data(), x, y, out_x, out_y, out_h, out_s);
}

double NativeCityMap::baseline_curvature_at(int32_t bl_idx, double s, double dist_curv) const noexcept {
    if (bl_idx < 0 || static_cast<size_t>(bl_idx) >= baselines.size()) return 0.0;
    return polyline_curvature_at_v(
        baselines[static_cast<size_t>(bl_idx)], line_xy.data(), line_cum_s.data(), s, dist_curv);
}

// ---------------------------------------------------------------------------
// Process-wide file-identity-validated NativeCityMap cache
// ---------------------------------------------------------------------------
namespace {
struct CachedCityMapEntry {
    MapFileIdent ident{};
    std::shared_ptr<const NativeCityMap> map;
};
struct NativeMapCacheState {
    std::mutex mu;
    std::unordered_map<std::string, CachedCityMapEntry> entries;
};
NativeMapCacheState& native_map_cache_state() {
    // Intentionally immortal process-lifetime cache: avoids static destruction order
    // hazards and ~170ms of redundant heap free() teardown on short-lived CLI exits.
    // Explicit clear_native_city_map_cache() still releases all cached maps immediately.
    static auto* state = new NativeMapCacheState();
    return *state;
}
}  // namespace

std::shared_ptr<const NativeCityMap> get_or_load_native_city_map(const std::string& gpkg_path, int num_threads) {
    MapFileIdent cur_id{};
    if (!stat_map_ident(gpkg_path, cur_id) || cur_id.has_sidecar) {
        return nullptr;
    }
    auto& state = native_map_cache_state();
    {
        std::lock_guard<std::mutex> lk(state.mu);
        auto it = state.entries.find(gpkg_path);
        if (it != state.entries.end() && it->second.ident == cur_id && it->second.map != nullptr) {
            return it->second.map;
        }
    }
    auto fresh = std::make_shared<NativeCityMap>();
    if (!fresh->load_from_gpkg(gpkg_path, num_threads)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(state.mu);
    state.entries[gpkg_path] = CachedCityMapEntry{cur_id, fresh};
    return fresh;
}

void clear_native_city_map_cache() {
    auto& state = native_map_cache_state();
    std::lock_guard<std::mutex> lk(state.mu);
    state.entries.clear();
}

}  // namespace nuplan_fast
