// GIL-free C++20 DB-grouped loader for NuPlanScenario (MmapSqliteDb fast path + bundled sqlite3 fallback).
#include "native_eval.hpp"
#include "exact_geom.hpp"
#include "sqlite_mmap_reader.hpp"
#include "sqlite3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nuplan_fast {

namespace {

inline bool hex_to_token16(std::string_view hex, Token16& out) noexcept {
    if (hex.empty() || (hex.size() & 1U) != 0 || hex.size() > 32) return false;
    const uint32_t nb = static_cast<uint32_t>(hex.size() / 2);
    uint8_t bytes[16]{};
    auto hv = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (uint32_t i = 0; i < nb; ++i) {
        const int hi = hv(hex[2 * i]);
        const int lo = hv(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    out = Token16::from_bytes(bytes, nb);
    return true;
}

inline bool parse_category_type(std::string_view name, NativeObjType& out) noexcept {
    if (name == "vehicle") {
        out = NativeObjType::VEHICLE;
        return true;
    }
    if (name == "pedestrian") {
        out = NativeObjType::PEDESTRIAN;
        return true;
    }
    if (name == "bicycle") {
        out = NativeObjType::BICYCLE;
        return true;
    }
    if (name == "traffic_cone") {
        out = NativeObjType::TRAFFIC_CONE;
        return true;
    }
    if (name == "barrier") {
        out = NativeObjType::BARRIER;
        return true;
    }
    if (name == "czone_sign") {
        out = NativeObjType::CZONE_SIGN;
        return true;
    }
    if (name == "generic_object") {
        out = NativeObjType::GENERIC_OBJECT;
        return true;
    }
    return false;
}

inline NativeTlStatus parse_tl_status(std::string_view sv) noexcept {
    if (sv == "green" || sv == "GREEN") return NativeTlStatus::GREEN;
    if (sv == "yellow" || sv == "YELLOW") return NativeTlStatus::YELLOW;
    if (sv == "red" || sv == "RED") return NativeTlStatus::RED;
    return NativeTlStatus::UNKNOWN;
}

inline double cell_f64(const SqliteCellVal& c) noexcept {
    if (c.kind == SqliteCellVal::Kind::Float) return c.d;
    if (c.kind == SqliteCellVal::Kind::Int) return static_cast<double>(c.i);
    return 0.0;
}

inline int64_t cell_i64(const SqliteCellVal& c) noexcept {
    if (c.kind == SqliteCellVal::Kind::Int) return c.i;
    if (c.kind == SqliteCellVal::Kind::Float) {
        if (!std::isfinite(c.d)) return 0;
        if (c.d >= 9223372036854775808.0) return std::numeric_limits<int64_t>::max();
        if (c.d <= -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
        return static_cast<int64_t>(c.d);
    }
    if (c.kind == SqliteCellVal::Kind::Text && c.len > 0) {
        // Match sqlite3_column_int64 TEXT->INTEGER conversion: skip leading ASCII whitespace,
        // optional '+'/'-', parse leading decimal digits up to first non-digit (including '.'),
        // clamping cleanly on overflow without signed-overflow UB.
        const char* s = reinterpret_cast<const char*>(c.ptr);
        size_t i = 0;
        while (i < c.len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r' || s[i] == '\v' || s[i] == '\f')) {
            ++i;
        }
        bool neg = false;
        if (i < c.len && (s[i] == '+' || s[i] == '-')) {
            neg = (s[i] == '-');
            ++i;
        }
        uint64_t acc = 0;
        const uint64_t limit = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
                                   : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        bool overflow = false;
        while (i < c.len && s[i] >= '0' && s[i] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s[i] - '0');
            if (acc > (limit - d) / 10ULL) {
                overflow = true;
                break;
            }
            acc = acc * 10ULL + d;
            ++i;
        }
        if (overflow) {
            return neg ? std::numeric_limits<int64_t>::min() : std::numeric_limits<int64_t>::max();
        }
        if (neg) {
            if (acc == limit) return std::numeric_limits<int64_t>::min();
            return -static_cast<int64_t>(acc);
        }
        return static_cast<int64_t>(acc);
    }
    return 0;
}

// Match nuplan.common.geometry.quaternion.Quaternion.yaw_pitch_roll[0] (algo_exact)
// vs exact_quaternion_yaw (math_exact) to 0 ULP!
inline double compute_ego_yaw(double qw, double qx, double qy, double qz, bool math_exact) noexcept {
    if (math_exact) {
        const double m = std::max({std::fabs(qw), std::fabs(qx), std::fabs(qy), std::fabs(qz)});
        if (m == 0.0) return 0.0;
        if (!std::isfinite(m)) {
            return std::atan2(2.0 * (qw * qz + qx * qy), (qw * qw + qx * qx) - (qy * qy + qz * qz));
        }
        if (m > 1e150 || m < 1e-150) {
            int exp = 0;
            (void)std::frexp(m, &exp);
            qw = std::ldexp(qw, -exp);
            qx = std::ldexp(qx, -exp);
            qy = std::ldexp(qy, -exp);
            qz = std::ldexp(qz, -exp);
        }
        const DD num = DD(2.0) * (dd_two_prod(qw, qz) + dd_two_prod(qx, qy));
        const DD den = (dd_two_prod(qw, qw) + dd_two_prod(qx, qx)) - (dd_two_prod(qy, qy) + dd_two_prod(qz, qz));
        return std::atan2(num.hi, den.hi);
    }
    const double m = std::max({std::fabs(qw), std::fabs(qx), std::fabs(qy), std::fabs(qz)});
    if (std::isfinite(m) && (m > 1e150 || (m > 0.0 && m < 1e-150))) [[unlikely]] {
        int exp = 0;
        (void)std::frexp(m, &exp);
        qw = std::ldexp(qw, -exp);
        qx = std::ldexp(qx, -exp);
        qy = std::ldexp(qy, -exp);
        qz = std::ldexp(qz, -exp);
    }
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n > 0.0) {
        qw /= n;
        qx /= n;
        qy /= n;
        qz /= n;
    }
    return std::atan2(2.0 * (qw * qz - qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
}

inline NativeEgoState make_ego_from_pose(
    int64_t ts_us,
    double x,
    double y,
    double qw,
    double qx,
    double qy,
    double qz,
    double vx,
    double vy,
    double ax,
    double ay,
    double r_to_center,
    bool math_exact) noexcept {
    NativeEgoState e{};
    e.time_us = ts_us;
    const double yaw = compute_ego_yaw(qw, qx, qy, qz, math_exact);
    e.ra_h = yaw;
    const double ch = std::cos(yaw);
    const double sh = std::sin(yaw);
    e.cx = x + r_to_center * ch;
    e.cy = y + r_to_center * sh;
    if (math_exact) {
        e.ra_x = x;
        e.ra_y = y;
    } else {
        // Match CarFootprint.rear_axle round-trip (`translate_longitudinally(center, -r)`)
        e.ra_x = e.cx + (-r_to_center) * ch;
        e.ra_y = e.cy + (-r_to_center) * sh;
    }
    e.vx_ra = vx;
    e.vy_ra = vy;
    e.ax_ra = ax;
    e.ay_ra = ay;
    e.tire_sa = 0.0;
    e.tire_sr = 0.0;
    e.ang_vel = 0.0;
    e.ang_acc = 0.0;
    return e;
}

inline void parse_space_i64_list(std::string_view sv, std::vector<int64_t>& out) {
    out.clear();
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        while (i < n && sv[i] == ' ') ++i;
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
        while (i < n && sv[i] != ' ') ++i;
    }
}

struct RawEgoPoseRow {
    double x{0.0}, y{0.0};
    double qw{1.0}, qx{0.0}, qy{0.0}, qz{0.0};
    double vx{0.0}, vy{0.0};
    double ax{0.0}, ay{0.0};
    bool valid{false};
};

// Exact match to nuplan.planning.scenario_builder.scenario_utils.sample_indices_with_time_horizon
// followed by SimulationHistoryBuffer(maxlen=buf_sz).append(frame_0).
inline bool compute_past_lp_indices(
    uint32_t anchor_idx,
    const NativeScenarioSpec& sp,
    std::vector<uint32_t>& out_past) {
    out_past.clear();
    if (sp.history_buffer_size <= 1) return true;
    const int buf_sz = sp.history_buffer_size;
    const double db_interval = sp.has_extraction_info ? (0.05 / sp.subsample_ratio) : 0.05;
    const double buf_dur = static_cast<double>(buf_sz) * db_interval;
    if (buf_dur < 0.05) return false;
    const int num_intervals = static_cast<int>(buf_dur / 0.05) + 1;
    const int step_size = num_intervals / buf_sz;
    if (step_size <= 0) return false;
    if (anchor_idx < static_cast<uint32_t>(step_size)) return false;
    const int max_k = std::min(buf_sz - 1, static_cast<int>(anchor_idx / static_cast<uint32_t>(step_size)));
    out_past.reserve(static_cast<size_t>(max_k));
    for (int k = max_k; k >= 1; --k) {
        out_past.push_back(anchor_idx - static_cast<uint32_t>(k * step_size));
    }
    return true;
}

struct RawSceneRow {
    std::string roadblock_ids;
    Token16 goal_ep_tok{};
    bool has_goal{false};
};

struct RawLidarPcEntry {
    Token16 token{};
    Token16 ego_pose_token{};
    Token16 scene_token{};
    int64_t timestamp{0};
};

// ---------------------------------------------------------------------------
// Fast Path: MmapSqliteDb zero-copy B-tree loader
// ---------------------------------------------------------------------------
bool load_native_db_group_mmap(
    const std::string& log_file,
    const std::vector<const NativeScenarioSpec*>& specs,
    bool math_exact,
    std::vector<NativeDbScenarioData>& out_data) {
    const char* penv = std::getenv("NUPLAN_FAST_PROFILE");
    const bool prof2 = (penv != nullptr && penv[0] == '2');
    auto now_ms = []() noexcept -> double {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const double t0 = prof2 ? now_ms() : 0.0;
    MmapSqliteDb mdb;
    // Use pread + thread-local direct-mapped page cache to avoid Linux mmap_lock & 48-core TLB shootdowns!
    if (!mdb.open(log_file.c_str(), /*skip_sidecar_check=*/false, /*use_pread=*/true)) {
        return false;
    }
    const double t_open = prof2 ? now_ms() : 0.0;

    const auto* t_lidar = mdb.find_table("lidar");
    const auto* t_lp = mdb.find_table("lidar_pc");
    const auto* t_ep = mdb.find_table("ego_pose");
    const auto* t_scene = mdb.find_table("scene");
    const auto* t_cat = mdb.find_table("category");
    const auto* t_track = mdb.find_table("track");
    const auto* t_box = mdb.find_table("lidar_box");
    const auto* t_tl = mdb.find_table("traffic_light_status");
    if (!t_lidar || !t_lp || !t_ep || !t_scene || !t_cat || !t_track || !t_box || !t_tl) {
        return false;
    }
    // Tables with DEFAULT or GENERATED columns (e.g., ALTER TABLE ADD COLUMN ... DEFAULT ...)
    // require SQLite3 record evaluation so older short rows receive their non-NULL defaults.
    if (t_lidar->has_defaults_or_generated || t_lp->has_defaults_or_generated ||
        t_ep->has_defaults_or_generated || t_scene->has_defaults_or_generated ||
        t_cat->has_defaults_or_generated || t_track->has_defaults_or_generated ||
        t_box->has_defaults_or_generated || t_tl->has_defaults_or_generated) {
        return false;
    }

    // 1. Find MergedPointCloud lidar token
    Token16 merged_lidar_tok{};
    bool found_lidar = false;
    {
        const int c_tok = t_lidar->find_col("token");
        const int c_ch = t_lidar->find_col("channel");
        if (c_tok < 0 || c_ch < 0) return false;
        const int mc = std::max(c_tok, c_ch);
        if (!mdb.scan_table(
                t_lidar->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= mc) return true;
                    if (cols[c_ch].kind == SqliteCellVal::Kind::Text &&
                        cols[c_ch].sv() == "MergedPointCloud" &&
                        cols[c_tok].kind == SqliteCellVal::Kind::Blob &&
                        Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, merged_lidar_tok)) {
                        found_lidar = true;
                        return false;
                    }
                    return true;
                },
                mc)) {
            return false;
        }
    }
    if (!found_lidar) return false;

    // 2. Fetch lidar_pc timeline for MergedPointCloud:
    //    Fast O(K) linked-list walk via sqlite_autoindex_lidar_pc_1 + prev_token/next_token when n_specs <= 8
    //    (with O(1) rowid±1 adjacency check), falling back seamlessly to full scan on any edge case!
    std::vector<RawLidarPcEntry> lp_rows;
    Token16Map<uint32_t> lp_tok_to_idx;
    {
        const int c_tok = t_lp->find_col("token");
        const int c_prev = t_lp->find_col("prev_token");
        const int c_next = t_lp->find_col("next_token");
        const int c_ltok = t_lp->find_col("lidar_token");
        const int c_ep = t_lp->find_col("ego_pose_token");
        const int c_sc = t_lp->find_col("scene_token");
        const int c_ts = t_lp->find_col("timestamp");
        if (c_tok < 0 || c_ltok < 0 || c_ep < 0 || c_sc < 0 || c_ts < 0) return false;
        const int mc_scan = std::max({c_tok, c_ltok, c_ep, c_sc, c_ts});
        const uint32_t lp_idx_root = mdb.find_single_col_index_root("lidar_pc", "token", /*accept_autoindex_1=*/true);

        bool lp_fast_ok = false;
        if (lp_idx_root != 0 && c_prev >= 0 && c_next >= 0 && specs.size() <= 24) {
            const int mc_chain = std::max({mc_scan, c_prev, c_next});
            lp_fast_ok = true;
            Token16Map<uint8_t> seen_lp;
            seen_lp.reserve(specs.size() * 512U + 64U);
            lp_rows.reserve(specs.size() * 400U + 32U);
            std::vector<int64_t> tmp_rids;

            struct LpChainRow {
                RawLidarPcEntry entry{};
                Token16 prev_tok{};
                Token16 next_tok{};
                bool has_prev{false};
                bool has_next{false};
                bool valid{false};
            };

            auto decode_lp_row = [&](const SqliteCellVal* cols, int ncols, LpChainRow& out) -> bool {
                out.valid = false;
                if (ncols <= mc_chain || cols[c_ltok].kind != SqliteCellVal::Kind::Blob ||
                    cols[c_tok].kind != SqliteCellVal::Kind::Blob ||
                    cols[c_ep].kind != SqliteCellVal::Kind::Blob) {
                    return false;
                }
                Token16 ltok{};
                if (!Token16::try_from_blob(cols[c_ltok].ptr, cols[c_ltok].len, ltok) ||
                    !(ltok == merged_lidar_tok)) {
                    return false;
                }
                if (!Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, out.entry.token)) return false;
                if (!Token16::try_from_blob(cols[c_ep].ptr, cols[c_ep].len, out.entry.ego_pose_token)) return false;
                if (cols[c_sc].kind == SqliteCellVal::Kind::Blob) {
                    (void)Token16::try_from_blob(cols[c_sc].ptr, cols[c_sc].len, out.entry.scene_token);
                }
                out.entry.timestamp = cell_i64(cols[c_ts]);
                out.has_prev = (cols[c_prev].kind == SqliteCellVal::Kind::Blob &&
                                Token16::try_from_blob(cols[c_prev].ptr, cols[c_prev].len, out.prev_tok));
                out.has_next = (cols[c_next].kind == SqliteCellVal::Kind::Blob &&
                                Token16::try_from_blob(cols[c_next].ptr, cols[c_next].len, out.next_tok));
                out.valid = true;
                return true;
            };

            auto fetch_lp_by_tok = [&](const Token16& want_tok, int64_t hint_rid, int64_t& out_rid, LpChainRow& out) -> bool {
                // O(1) hint check at adjacent rowid before touching index B-tree!
                if (hint_rid > 0) {
                    bool found = false;
                    LpChainRow cand{};
                    if (mdb.lookup_table_rowid(
                            t_lp->rootpage, hint_rid, found,
                            [&](int64_t, const SqliteCellVal* cols, int ncols) { (void)decode_lp_row(cols, ncols, cand); },
                            mc_chain) &&
                        found && cand.valid && cand.entry.token == want_tok) {
                        out_rid = hint_rid;
                        out = cand;
                        return true;
                    }
                }
                uint8_t key16[16];
                const uint32_t klen = want_tok.to_bytes(key16);
                tmp_rids.clear();
                if (!mdb.search_blob_index_equal(lp_idx_root, key16, klen, tmp_rids) || tmp_rids.empty()) {
                    return false;
                }
                bool found = false;
                LpChainRow cand{};
                if (!mdb.lookup_table_rowid(
                        t_lp->rootpage, tmp_rids[0], found,
                        [&](int64_t, const SqliteCellVal* cols, int ncols) { (void)decode_lp_row(cols, ncols, cand); },
                        mc_chain) ||
                    !found || !cand.valid || !(cand.entry.token == want_tok)) {
                    return false;
                }
                out_rid = tmp_rids[0];
                out = cand;
                return true;
            };

            auto record_lp = [&](const RawLidarPcEntry& e) {
                if (!seen_lp.find(e.token)) {
                    seen_lp.insert(e.token, 1U);
                    lp_rows.push_back(e);
                }
            };

            for (size_t si = 0; si < specs.size() && lp_fast_ok; ++si) {
                const NativeScenarioSpec& sp = *specs[si];
                Token16 init_tok{};
                if (!hex_to_token16(sp.scenario_token, init_tok)) {
                    lp_fast_ok = false;
                    break;
                }
                int64_t init_rid = -1;
                LpChainRow init_row{};
                if (!fetch_lp_by_tok(init_tok, -1, init_rid, init_row)) {
                    lp_fast_ok = false;
                    break;
                }
                record_lp(init_row.entry);
                int extra_past_hops = 0;
                if (sp.history_buffer_size > 0) {
                    const double db_interval = sp.has_extraction_info ? (0.05 / sp.subsample_ratio) : 0.05;
                    const double buf_dur = static_cast<double>(sp.history_buffer_size) * db_interval;
                    const int num_intervals = static_cast<int>(buf_dur / 0.05) + 1;
                    const int step_size = std::max(1, num_intervals / sp.history_buffer_size);
                    extra_past_hops = (sp.history_buffer_size - 1) * step_size + 2;
                }
                if (!sp.has_extraction_info) {
                    if (extra_past_hops > 0) {
                        int64_t cur_rid = init_rid;
                        LpChainRow cur = init_row;
                        int hops = 0;
                        while (hops < extra_past_hops && cur.has_prev) {
                            ++hops;
                            int64_t prev_rid = -1;
                            LpChainRow prev_r{};
                            if (!fetch_lp_by_tok(cur.prev_tok, cur_rid - 1, prev_rid, prev_r) ||
                                prev_r.entry.timestamp >= cur.entry.timestamp) {
                                lp_fast_ok = false;
                                break;
                            }
                            record_lp(prev_r.entry);
                            cur_rid = prev_rid;
                            cur = prev_r;
                        }
                        if (lp_fast_ok && hops < extra_past_hops) {
                            // Broken or short prev_token chain: fall back to full lidar_pc scan.
                            lp_fast_ok = false;
                            break;
                        }
                    }
                    continue;
                }

                const int64_t start_ts = static_cast<int64_t>(
                    static_cast<double>(sp.initial_lidar_timestamp) + sp.extraction_offset * 1e6);
                const int64_t end_ts = static_cast<int64_t>(
                    static_cast<double>(start_ts) + sp.scenario_duration * 1e6);

                // Walk backward via prev_token until timestamp < start_ts, plus extra_past_hops for history buffer.
                {
                    int64_t cur_rid = init_rid;
                    LpChainRow cur = init_row;
                    int hops = 0;
                    int past_rem = extra_past_hops;
                    while (cur.has_prev && (cur.entry.timestamp >= start_ts || past_rem > 0)) {
                        if (++hops > 4096) {
                            lp_fast_ok = false;
                            break;
                        }
                        const bool already_before = (cur.entry.timestamp < start_ts);
                        int64_t prev_rid = -1;
                        LpChainRow prev_r{};
                        if (!fetch_lp_by_tok(cur.prev_tok, cur_rid - 1, prev_rid, prev_r) ||
                            prev_r.entry.timestamp >= cur.entry.timestamp) {
                            lp_fast_ok = false;
                            break;
                        }
                        record_lp(prev_r.entry);
                        if (already_before && past_rem > 0) --past_rem;
                        cur_rid = prev_rid;
                        cur = prev_r;
                    }
                    if (lp_fast_ok && (cur.entry.timestamp >= start_ts || past_rem > 0)) {
                        // prev_token chain ended before covering past window: fall back to full scan.
                        lp_fast_ok = false;
                    }
                }
                if (!lp_fast_ok) break;
                // Walk forward via next_token until timestamp > end_ts (safety cap 4096 hops)
                {
                    int64_t cur_rid = init_rid;
                    LpChainRow cur = init_row;
                    int hops = 0;
                    while (cur.entry.timestamp <= end_ts && cur.has_next) {
                        if (++hops > 4096) {
                            lp_fast_ok = false;
                            break;
                        }
                        int64_t next_rid = -1;
                        LpChainRow next_r{};
                        if (!fetch_lp_by_tok(cur.next_tok, cur_rid + 1, next_rid, next_r) ||
                            next_r.entry.timestamp <= cur.entry.timestamp) {
                            lp_fast_ok = false;
                            break;
                        }
                        record_lp(next_r.entry);
                        cur_rid = next_rid;
                        cur = next_r;
                    }
                    if (lp_fast_ok && cur.entry.timestamp <= end_ts) {
                        // next_token chain ended before covering future window: fall back to full scan.
                        lp_fast_ok = false;
                    }
                }
            }
            if (!lp_fast_ok) {
                lp_rows.clear();
            }
        }

        if (!lp_fast_ok) {
            lp_rows.reserve(4096);
            if (!mdb.scan_table(
                    t_lp->rootpage,
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= mc_scan) return true;
                        if (cols[c_ltok].kind != SqliteCellVal::Kind::Blob) return true;
                        Token16 ltok{};
                        if (!Token16::try_from_blob(cols[c_ltok].ptr, cols[c_ltok].len, ltok)) return true;
                        if (!(ltok == merged_lidar_tok)) return true;
                        RawLidarPcEntry e{};
                        if (cols[c_tok].kind != SqliteCellVal::Kind::Blob ||
                            !Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, e.token)) return true;
                        if (cols[c_ep].kind != SqliteCellVal::Kind::Blob ||
                            !Token16::try_from_blob(cols[c_ep].ptr, cols[c_ep].len, e.ego_pose_token)) return true;
                        if (cols[c_sc].kind == SqliteCellVal::Kind::Blob) {
                            (void)Token16::try_from_blob(cols[c_sc].ptr, cols[c_sc].len, e.scene_token);
                        }
                        e.timestamp = cell_i64(cols[c_ts]);
                        lp_rows.push_back(e);
                        return true;
                    },
                    mc_scan)) {
                return false;
            }
        }
    }
    std::sort(lp_rows.begin(), lp_rows.end(), [](const RawLidarPcEntry& a, const RawLidarPcEntry& b) noexcept {
        return a.timestamp < b.timestamp;
    });

    // Build token -> lp_rows index map for anchor token lookup
    lp_tok_to_idx.reserve(lp_rows.size());
    for (uint32_t i = 0; i < lp_rows.size(); ++i) {
        lp_tok_to_idx.insert(lp_rows[i].token, i);
    }

    // 3. Determine exact frame indices for every scenario in this DB group
    const size_t n_specs = specs.size();
    std::vector<std::vector<uint32_t>> scen_lp_indices(n_specs);
    std::vector<std::vector<uint32_t>> scen_past_lp_indices(n_specs);
    std::vector<Token16> scen_scene_toks(n_specs);
    Token16Map<uint32_t> needed_lp_to_uid;
    std::vector<Token16> needed_lp_toks;
    Token16Map<uint32_t> needed_ep_to_uid;
    std::vector<Token16> needed_ep_toks;
    Token16Map<uint32_t> needed_sc_to_uid;
    std::vector<Token16> needed_sc_toks;

    auto intern_ep = [&](const Token16& tok) -> uint32_t {
        if (const uint32_t* p = needed_ep_to_uid.find(tok)) return *p;
        const uint32_t id = static_cast<uint32_t>(needed_ep_toks.size());
        needed_ep_toks.push_back(tok);
        needed_ep_to_uid.insert(tok, id);
        return id;
    };

    for (size_t si = 0; si < n_specs; ++si) {
        const NativeScenarioSpec& sp = *specs[si];
        Token16 init_tok{};
        if (!hex_to_token16(sp.scenario_token, init_tok)) return false;
        const uint32_t* init_idx_p = lp_tok_to_idx.find(init_tok);
        if (!init_idx_p) return false;
        scen_scene_toks[si] = lp_rows[*init_idx_p].scene_token;
        if (!needed_sc_to_uid.find(scen_scene_toks[si])) {
            const uint32_t id = static_cast<uint32_t>(needed_sc_toks.size());
            needed_sc_toks.push_back(scen_scene_toks[si]);
            needed_sc_to_uid.insert(scen_scene_toks[si], id);
        }

        auto& frames = scen_lp_indices[si];
        if (!sp.has_extraction_info) {
            frames.push_back(*init_idx_p);
        } else {
            const int64_t start_ts = static_cast<int64_t>(
                static_cast<double>(sp.initial_lidar_timestamp) + sp.extraction_offset * 1e6);
            const int64_t end_ts = static_cast<int64_t>(
                static_cast<double>(start_ts) + sp.scenario_duration * 1e6);
            const int step = std::max(1, static_cast<int>(1.0 / sp.subsample_ratio));
            auto it_lo = std::lower_bound(
                lp_rows.begin(), lp_rows.end(), start_ts,
                [](const RawLidarPcEntry& e, int64_t ts) noexcept { return e.timestamp < ts; });
            auto it_hi = std::upper_bound(
                it_lo, lp_rows.end(), end_ts,
                [](int64_t ts, const RawLidarPcEntry& e) noexcept { return ts < e.timestamp; });
            const size_t lo_i = static_cast<size_t>(it_lo - lp_rows.begin());
            const size_t hi_i = static_cast<size_t>(it_hi - lp_rows.begin());
            frames.reserve((hi_i - lo_i) / static_cast<size_t>(step) + 1);
            for (size_t idx = lo_i; idx < hi_i; idx += static_cast<size_t>(step)) {
                frames.push_back(static_cast<uint32_t>(idx));
            }
        }
        if (frames.empty()) return false;
        if (!compute_past_lp_indices(frames[0], sp, scen_past_lp_indices[si])) {
            // Isolate per-scenario insufficient-history edge case so healthy sibling scenarios in the same DB still run natively.
            frames.clear();
            scen_past_lp_indices[si].clear();
            continue;
        }
        auto intern_lp_and_ep = [&](uint32_t lpi) {
            const auto& r = lp_rows[lpi];
            if (!needed_lp_to_uid.find(r.token)) {
                const uint32_t uid = static_cast<uint32_t>(needed_lp_toks.size());
                needed_lp_toks.push_back(r.token);
                needed_lp_to_uid.insert(r.token, uid);
            }
            (void)intern_ep(r.ego_pose_token);
        };
        for (uint32_t lpi : scen_past_lp_indices[si]) intern_lp_and_ep(lpi);
        for (uint32_t lpi : frames) intern_lp_and_ep(lpi);
    }

    // 4. Scan `scene` table (tiny: ~20-100 rows) to get roadblock_ids + goal_ego_pose_token
    std::vector<RawSceneRow> scene_rows(needed_sc_toks.size());
    {
        const int c_tok = t_scene->find_col("token");
        const int c_rbs = t_scene->find_col("roadblock_ids");
        const int c_goal = t_scene->find_col("goal_ego_pose_token");
        if (c_tok < 0 || c_rbs < 0 || c_goal < 0) return false;
        const int mc = std::max({c_tok, c_rbs, c_goal});
        if (!mdb.scan_table(
                t_scene->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= c_tok || cols[c_tok].kind != SqliteCellVal::Kind::Blob) {
                        return true;
                    }
                    Token16 stok{};
                    if (!Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, stok)) return true;
                    const uint32_t* uid = needed_sc_to_uid.find(stok);
                    if (!uid) return true;
                    auto& sr = scene_rows[*uid];
                    if (c_rbs < ncols && cols[c_rbs].kind == SqliteCellVal::Kind::Text) {
                        sr.roadblock_ids.assign(cols[c_rbs].sv());
                    }
                    if (c_goal < ncols && cols[c_goal].kind == SqliteCellVal::Kind::Blob &&
                        Token16::try_from_blob(cols[c_goal].ptr, cols[c_goal].len, sr.goal_ep_tok)) {
                        sr.has_goal = true;
                        (void)intern_ep(sr.goal_ep_tok);
                    }
                    return true;
                },
                mc)) {
            return false;
        }
    }

    const double t_lp_done = prof2 ? now_ms() : 0.0;

    // 5. Fetch needed `ego_pose` rows via batched sorted index lookup (O(K log N)) or single scan fallback
    std::vector<RawEgoPoseRow> ep_rows(needed_ep_toks.size());
    {
        const int c_tok = t_ep->find_col("token");
        const int c_x = t_ep->find_col("x");
        const int c_y = t_ep->find_col("y");
        const int c_qw = t_ep->find_col("qw");
        const int c_qx = t_ep->find_col("qx");
        const int c_qy = t_ep->find_col("qy");
        const int c_qz = t_ep->find_col("qz");
        const int c_vx = t_ep->find_col("vx");
        const int c_vy = t_ep->find_col("vy");
        const int c_ax = t_ep->find_col("acceleration_x");
        const int c_ay = t_ep->find_col("acceleration_y");
        if (c_tok < 0 || c_x < 0 || c_y < 0 || c_qw < 0 || c_qx < 0 || c_qy < 0 || c_qz < 0 ||
            c_vx < 0 || c_vy < 0 || c_ax < 0 || c_ay < 0) {
            return false;
        }
        const int mc = std::max({c_tok, c_x, c_y, c_qw, c_qx, c_qy, c_qz, c_vx, c_vy, c_ax, c_ay});
        const uint32_t ep_idx_root = mdb.find_single_col_index_root("ego_pose", "token", /*accept_autoindex_1=*/true);
        auto fill_ep = [&](uint32_t uid, const SqliteCellVal* cols, int ncols) {
            if (ncols <= mc) return;
            auto& r = ep_rows[uid];
            r.x = cell_f64(cols[c_x]);
            r.y = cell_f64(cols[c_y]);
            r.qw = cell_f64(cols[c_qw]);
            r.qx = cell_f64(cols[c_qx]);
            r.qy = cell_f64(cols[c_qy]);
            r.qz = cell_f64(cols[c_qz]);
            r.vx = cell_f64(cols[c_vx]);
            r.vy = cell_f64(cols[c_vy]);
            r.ax = cell_f64(cols[c_ax]);
            r.ay = cell_f64(cols[c_ay]);
            r.valid = true;
        };
        if (ep_idx_root != 0 && needed_ep_toks.size() < 4096U) {
            std::vector<std::pair<Token16, uint32_t>> ep_keys;
            ep_keys.reserve(needed_ep_toks.size());
            for (uint32_t uid = 0; uid < needed_ep_toks.size(); ++uid) {
                ep_keys.emplace_back(needed_ep_toks[uid], uid);
            }
            std::sort(ep_keys.begin(), ep_keys.end(), [](const auto& a, const auto& b) noexcept {
                return a.first.compare_bytes(b.first) < 0;
            });
            std::vector<std::pair<int64_t, uint32_t>> ep_jobs;
            ep_jobs.reserve(needed_ep_toks.size());
            if (!mdb.lookup_index_blobs_batch(
                    ep_idx_root, ep_keys.data(), ep_keys.size(),
                    [&](int64_t rid, uint32_t uid) { ep_jobs.emplace_back(rid, uid); })) {
                return false;
            }
            std::sort(ep_jobs.begin(), ep_jobs.end(), [](const auto& a, const auto& b) noexcept {
                return a.first < b.first;
            });
            if (!mdb.lookup_table_rowids_batch(
                    t_ep->rootpage, ep_jobs.data(), ep_jobs.size(),
                    [&](int64_t, uint32_t uid, const SqliteCellVal* cols, int ncols) { fill_ep(uid, cols, ncols); },
                    mc)) {
                return false;
            }
        } else {
            if (!mdb.scan_table(
                    t_ep->rootpage,
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= mc || cols[c_tok].kind != SqliteCellVal::Kind::Blob) {
                            return true;
                        }
                        Token16 etok{};
                        if (!Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, etok)) return true;
                        const uint32_t* uid = needed_ep_to_uid.find(etok);
                        if (uid) fill_ep(*uid, cols, ncols);
                        return true;
                    },
                    mc)) {
                return false;
            }
        }
    }
    const double t_ep_done = prof2 ? now_ms() : 0.0;

    // 6. Scan `category` (~10 rows) and `track` -> track_to_type map
    Token16Map<int8_t> cat_to_type;
    {
        const int c_tok = t_cat->find_col("token");
        const int c_name = t_cat->find_col("name");
        if (c_tok < 0 || c_name < 0) return false;
        const int mc = std::max(c_tok, c_name);
        if (!mdb.scan_table(
                t_cat->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= mc) return true;
                    if (cols[c_tok].kind == SqliteCellVal::Kind::Blob &&
                        cols[c_name].kind == SqliteCellVal::Kind::Text) {
                        Token16 ctok{};
                        NativeObjType ot{};
                        if (Token16::try_from_blob(cols[c_tok].ptr, cols[c_tok].len, ctok) &&
                            parse_category_type(cols[c_name].sv(), ot)) {
                            cat_to_type.insert(ctok, static_cast<int8_t>(ot));
                        }
                    }
                    return true;
                },
                mc)) {
            return false;
        }
    }
    const uint32_t box_idx_root = mdb.find_single_col_index_root("lidar_box", "lidar_pc_token", false);
    const uint32_t track_idx_root = mdb.find_single_col_index_root("track", "token", /*accept_autoindex_1=*/true);
    const int c_track_tok = t_track->find_col("token");
    const int c_track_cat = t_track->find_col("category_token");
    if (c_track_tok < 0 || c_track_cat < 0) return false;
    const int mc_track = std::max(c_track_tok, c_track_cat);
    const bool lazy_track_lookup = (box_idx_root != 0 && track_idx_root != 0 && n_specs <= 6);

    Token16Map<int8_t> track_to_type;
    if (!lazy_track_lookup) {
        if (!mdb.scan_table(
                t_track->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= mc_track) return true;
                    if (cols[c_track_tok].kind == SqliteCellVal::Kind::Blob &&
                        cols[c_track_cat].kind == SqliteCellVal::Kind::Blob) {
                        Token16 ttok{}, ctok{};
                        if (Token16::try_from_blob(cols[c_track_tok].ptr, cols[c_track_tok].len, ttok) &&
                            Token16::try_from_blob(cols[c_track_cat].ptr, cols[c_track_cat].len, ctok)) {
                            const int8_t* ot = cat_to_type.find(ctok);
                            if (ot) {
                                track_to_type.insert(ttok, *ot);
                            }
                        }
                    }
                    return true;
                },
                mc_track)) {
            return false;
        }
    }

    // 7. Fetch `traffic_light_status` for needed_lp_toks
    const size_t n_ulp = needed_lp_toks.size();
    std::vector<std::vector<NativeTlEntry>> tl_by_ulp(n_ulp);
    {
        const int c_lp = t_tl->find_col("lidar_pc_token");
        const int c_lc = t_tl->find_col("lane_connector_id");
        const int c_st = t_tl->find_col("status");
        if (c_lp < 0 || c_lc < 0 || c_st < 0) return false;
        const int mc = std::max({c_lp, c_lc, c_st});
        const uint32_t tl_idx_root = mdb.find_single_col_index_root("traffic_light_status", "lidar_pc_token", false);
        if (tl_idx_root != 0) {
            std::vector<int64_t> rids;
            for (uint32_t uid = 0; uid < n_ulp; ++uid) {
                uint8_t key16[16];
                const uint32_t klen = needed_lp_toks[uid].to_bytes(key16);
                rids.clear();
                if (!mdb.search_blob_index_equal(tl_idx_root, key16, klen, rids)) return false;
                auto& dst = tl_by_ulp[uid];
                dst.reserve(rids.size());
                for (int64_t rid : rids) {
                    bool found = false;
                    if (!mdb.lookup_table_rowid(
                            t_tl->rootpage, rid, found,
                            [&](int64_t, const SqliteCellVal* cols, int ncols) {
                                if (ncols <= mc) return;
                                NativeTlEntry te{};
                                te.lc_fid = cell_i64(cols[c_lc]);
                                te.status = (cols[c_st].kind == SqliteCellVal::Kind::Text)
                                                ? parse_tl_status(cols[c_st].sv())
                                                : NativeTlStatus::UNKNOWN;
                                dst.push_back(te);
                            },
                            mc)) {
                        return false;
                    }
                }
            }
        } else {
            // Fast early-reject scan with 1-entry prev_lptok cache (~95% of consecutive TL rows share lidar_pc_token!).
            // Visits 100% of rows with zero monotonicity assumptions!
            Token16 prev_tok{};
            bool has_prev_tok = false;
            int64_t prev_uid = -1;
            uint32_t cur_uid = 0;
            if (!mdb.scan_table_filter_blob_col(
                    t_tl->rootpage,
                    c_lp,
                    mc,
                    [&](const uint8_t* ptr, uint32_t len) noexcept -> bool {
                        Token16 lptok{};
                        if (!Token16::try_from_blob(ptr, len, lptok)) return false;
                        if (has_prev_tok && lptok == prev_tok) [[likely]] {
                            if (prev_uid < 0) return false;
                            cur_uid = static_cast<uint32_t>(prev_uid);
                            return true;
                        }
                        prev_tok = lptok;
                        has_prev_tok = true;
                        const uint32_t* uid = needed_lp_to_uid.find(lptok);
                        if (!uid) {
                            prev_uid = -1;
                            return false;
                        }
                        prev_uid = static_cast<int64_t>(*uid);
                        cur_uid = *uid;
                        return true;
                    },
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= mc) return true;
                        NativeTlEntry te{};
                        te.lc_fid = cell_i64(cols[c_lc]);
                        te.status = (cols[c_st].kind == SqliteCellVal::Kind::Text)
                                        ? parse_tl_status(cols[c_st].sv())
                                        : NativeTlStatus::UNKNOWN;
                        tl_by_ulp[cur_uid].push_back(te);
                        return true;
                    })) {
                return false;
            }
        }
    }
    const double t_tl_done = prof2 ? now_ms() : 0.0;

    // 8. Fetch `lidar_box` for needed_lp_toks via batched sorted index lookup (leaf-cached!) or single scan fallback
    std::vector<std::vector<NativeBoxObj>> boxes_by_ulp(n_ulp);
    double t_box_idx_done = t_tl_done;
    {
        const int c_btok = t_box->find_col("token");
        const int c_lp = t_box->find_col("lidar_pc_token");
        const int c_tr = t_box->find_col("track_token");
        const int c_x = t_box->find_col("x");
        const int c_y = t_box->find_col("y");
        const int c_yaw = t_box->find_col("yaw");
        const int c_w = t_box->find_col("width");
        const int c_l = t_box->find_col("length");
        const int c_h = t_box->find_col("height");
        const int c_vx = t_box->find_col("vx");
        const int c_vy = t_box->find_col("vy");
        if (c_lp < 0 || c_tr < 0 || c_x < 0 || c_y < 0 || c_yaw < 0 ||
            c_w < 0 || c_l < 0 || c_h < 0 || c_vx < 0 || c_vy < 0) {
            return false;
        }
        const int mc = std::max({c_btok, c_lp, c_tr, c_x, c_y, c_yaw, c_w, c_l, c_h, c_vx, c_vy});
        std::vector<Token16> pending_track_toks;
        if (lazy_track_lookup) {
            track_to_type.reserve(1024U);
            pending_track_toks.reserve(1024U);
        }
        auto parse_box_row = [&](uint32_t uid, const SqliteCellVal* cols, int ncols) {
            if (ncols <= mc || cols[c_tr].kind != SqliteCellVal::Kind::Blob) return;
            Token16 ttok{};
            if (!Token16::try_from_blob(cols[c_tr].ptr, cols[c_tr].len, ttok)) return;
            int8_t ot = -1;
            if (lazy_track_lookup) {
                if (const int8_t* p_ot = track_to_type.find(ttok)) {
                    ot = *p_ot;
                } else {
                    // Defer track lookup to one sorted batch after lidar_box leaf reads finish!
                    track_to_type.insert(ttok, -2);
                    pending_track_toks.push_back(ttok);
                    ot = -2;
                }
            } else {
                const int8_t* p_ot = track_to_type.find(ttok);
                if (!p_ot || *p_ot < 0) return;
                ot = *p_ot;
            }
            NativeBoxObj b{};
            b.track_lo = ttok.lo;
            b.track_hi = ttok.hi;
            b.track_nbytes = ttok.nbytes;
            if (c_btok >= 0 && cols[c_btok].kind == SqliteCellVal::Kind::Blob) {
                Token16 btok{};
                if (Token16::try_from_blob(cols[c_btok].ptr, cols[c_btok].len, btok)) {
                    b.box_lo = btok.lo;
                    b.box_hi = btok.hi;
                    b.box_nbytes = btok.nbytes;
                }
            }
            b.cx = cell_f64(cols[c_x]);
            b.cy = cell_f64(cols[c_y]);
            b.yaw = cell_f64(cols[c_yaw]);
            b.width = cell_f64(cols[c_w]);
            b.length = cell_f64(cols[c_l]);
            b.height = cell_f64(cols[c_h]);
            b.vx = cell_f64(cols[c_vx]);
            b.vy = cell_f64(cols[c_vy]);
            if (ot >= 0) {
                b.type = static_cast<NativeObjType>(ot);
                b.is_agent = is_agent_obj_type(b.type);
            }
            boxes_by_ulp[uid].push_back(b);
        };
        if (box_idx_root != 0) {
            std::vector<std::pair<Token16, uint32_t>> lp_keys;
            lp_keys.reserve(n_ulp);
            for (uint32_t uid = 0; uid < n_ulp; ++uid) {
                lp_keys.emplace_back(needed_lp_toks[uid], uid);
            }
            std::sort(lp_keys.begin(), lp_keys.end(), [](const auto& a, const auto& b) noexcept {
                return a.first.compare_bytes(b.first) < 0;
            });
            std::vector<std::pair<int64_t, uint32_t>> box_jobs;
            box_jobs.reserve(n_ulp * 80U);
            std::vector<uint32_t> counts_by_ulp(n_ulp, 0U);
            if (!mdb.lookup_index_blobs_batch(
                    box_idx_root, lp_keys.data(), lp_keys.size(),
                    [&](int64_t rid, uint32_t uid) {
                        box_jobs.emplace_back(rid, uid);
                        ++counts_by_ulp[uid];
                    })) {
                return false;
            }
            for (uint32_t uid = 0; uid < n_ulp; ++uid) {
                boxes_by_ulp[uid].reserve(counts_by_ulp[uid]);
            }
            std::sort(box_jobs.begin(), box_jobs.end(), [](const auto& a, const auto& b) noexcept {
                return a.first < b.first;
            });
            if (prof2) t_box_idx_done = now_ms();
            uint64_t box_col_mask = 0ULL;
            auto mark_col = [&](int c) noexcept {
                if (c >= 0 && c < 64) box_col_mask |= (1ULL << c);
            };
            mark_col(c_btok);
            mark_col(c_tr);
            mark_col(c_x);
            mark_col(c_y);
            mark_col(c_yaw);
            mark_col(c_w);
            mark_col(c_l);
            mark_col(c_h);
            mark_col(c_vx);
            mark_col(c_vy);
            if (!mdb.lookup_table_rowids_batch(
                    t_box->rootpage, box_jobs.data(), box_jobs.size(),
                    [&](int64_t, uint32_t uid, const SqliteCellVal* cols, int ncols) { parse_box_row(uid, cols, ncols); },
                    mc, box_col_mask)) {
                return false;
            }
        } else {
            if (!mdb.scan_table(
                    t_box->rootpage,
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= mc || cols[c_lp].kind != SqliteCellVal::Kind::Blob) {
                            return true;
                        }
                        Token16 lptok{};
                        if (!Token16::try_from_blob(cols[c_lp].ptr, cols[c_lp].len, lptok)) return true;
                        const uint32_t* uid = needed_lp_to_uid.find(lptok);
                        if (uid) parse_box_row(*uid, cols, ncols);
                        return true;
                    },
                    mc)) {
                return false;
            }
        }
        if (lazy_track_lookup && !pending_track_toks.empty()) {
            std::vector<std::pair<Token16, uint32_t>> tr_keys;
            tr_keys.reserve(pending_track_toks.size());
            for (uint32_t i = 0; i < pending_track_toks.size(); ++i) {
                tr_keys.emplace_back(pending_track_toks[i], i);
            }
            std::sort(tr_keys.begin(), tr_keys.end(), [](const auto& a, const auto& b) noexcept {
                return a.first.compare_bytes(b.first) < 0;
            });
            std::vector<std::pair<int64_t, uint32_t>> tr_jobs;
            tr_jobs.reserve(tr_keys.size());
            if (!mdb.lookup_index_blobs_batch(
                    track_idx_root, tr_keys.data(), tr_keys.size(),
                    [&](int64_t rid, uint32_t ti) { tr_jobs.emplace_back(rid, ti); })) {
                return false;
            }
            std::sort(tr_jobs.begin(), tr_jobs.end(), [](const auto& a, const auto& b) noexcept {
                return a.first < b.first;
            });
            std::vector<int8_t> resolved_types(pending_track_toks.size(), -1);
            if (!mdb.lookup_table_rowids_batch(
                    t_track->rootpage, tr_jobs.data(), tr_jobs.size(),
                    [&](int64_t, uint32_t ti, const SqliteCellVal* tcols, int tncols) {
                        if (tncols <= mc_track || tcols[c_track_cat].kind != SqliteCellVal::Kind::Blob) return;
                        Token16 ctok{};
                        if (Token16::try_from_blob(tcols[c_track_cat].ptr, tcols[c_track_cat].len, ctok)) {
                            if (const int8_t* ot = cat_to_type.find(ctok)) {
                                resolved_types[ti] = *ot;
                            }
                        }
                    },
                    mc_track)) {
                return false;
            }
            for (uint32_t i = 0; i < pending_track_toks.size(); ++i) {
                track_to_type.insert(pending_track_toks[i], resolved_types[i]);
            }
            for (auto& blist : boxes_by_ulp) {
                size_t w = 0;
                for (size_t r = 0; r < blist.size(); ++r) {
                    auto& b = blist[r];
                    Token16 ttok{b.track_lo, b.track_hi, b.track_nbytes};
                    const int8_t* p_ot = track_to_type.find(ttok);
                    if (!p_ot || *p_ot < 0) continue;
                    b.type = static_cast<NativeObjType>(*p_ot);
                    b.is_agent = is_agent_obj_type(b.type);
                    if (w != r) blist[w] = b;
                    ++w;
                }
                blist.resize(w);
            }
        }
    }
    const double t_box_done = prof2 ? now_ms() : 0.0;
    if (prof2) {
        std::fprintf(
            stderr,
            "[db_prof] n=%zu ulp=%zu box_idx=%u open=%.2fms lp=%.2fms ep=%.2fms tl=%.2fms box_idx=%.2fms box_rows=%.2fms\n",
            n_specs, n_ulp, box_idx_root,
            t_open - t0, t_lp_done - t_open, t_ep_done - t_lp_done,
            t_tl_done - t_ep_done, t_box_idx_done - t_tl_done, t_box_done - t_box_idx_done);
    }

    // 9. Assemble per-scenario NativeDbScenarioData
    out_data.clear();
    out_data.resize(n_specs);
    for (size_t si = 0; si < n_specs; ++si) {
        const NativeScenarioSpec& sp = *specs[si];
        auto& d = out_data[si];
        const auto& frames = scen_lp_indices[si];
        const size_t nf = frames.size();
        if (nf == 0) {
            continue;
        }
        d.timestamps.resize(nf);
        d.expert.resize(nf);
        d.tl_offsets.resize(nf + 1);
        d.obj_offsets.resize(nf + 1);

        const uint32_t* sc_uid = needed_sc_to_uid.find(scen_scene_toks[si]);
        if (sc_uid) {
            const auto& sr = scene_rows[*sc_uid];
            parse_space_i64_list(sr.roadblock_ids, d.route_rb_fids);
            if (sr.has_goal) {
                const uint32_t* g_uid = needed_ep_to_uid.find(sr.goal_ep_tok);
                if (g_uid && ep_rows[*g_uid].valid) {
                    const auto& gep = ep_rows[*g_uid];
                    d.has_mission_goal = true;
                    d.goal_x = gep.x;
                    d.goal_y = gep.y;
                    d.goal_h = compute_ego_yaw(gep.qw, gep.qx, gep.qy, gep.qz, math_exact);
                }
            }
        }
        if (d.route_rb_fids.empty()) return false;

        size_t total_tl = 0, total_obj = 0;
        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& lp = lp_rows[frames[fi]];
            const uint32_t* uid = needed_lp_to_uid.find(lp.token);
            if (!uid) return false;
            total_tl += tl_by_ulp[*uid].size();
            total_obj += boxes_by_ulp[*uid].size();
        }
        d.tl_entries.reserve(total_tl);
        d.objs.reserve(total_obj);

        const double r_to_c = sp.vehicle.rear_axle_to_center;
        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& lp = lp_rows[frames[fi]];
            d.timestamps[fi] = lp.timestamp;
            const uint32_t* ep_uid = needed_ep_to_uid.find(lp.ego_pose_token);
            if (!ep_uid || !ep_rows[*ep_uid].valid) return false;
            const auto& ep = ep_rows[*ep_uid];
            d.expert[fi] = make_ego_from_pose(
                lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy, ep.ax, ep.ay, r_to_c, math_exact);

            const uint32_t* uid = needed_lp_to_uid.find(lp.token);
            d.tl_offsets[fi] = static_cast<uint32_t>(d.tl_entries.size());
            const auto& tlv = tl_by_ulp[*uid];
            d.tl_entries.insert(d.tl_entries.end(), tlv.begin(), tlv.end());

            d.obj_offsets[fi] = static_cast<uint32_t>(d.objs.size());
            const auto& bv = boxes_by_ulp[*uid];
            d.objs.insert(d.objs.end(), bv.begin(), bv.end());
        }
        d.tl_offsets[nf] = static_cast<uint32_t>(d.tl_entries.size());
        d.obj_offsets[nf] = static_cast<uint32_t>(d.objs.size());

        const auto& pframes = scen_past_lp_indices[si];
        const size_t np = pframes.size();
        d.past_timestamps.resize(np);
        d.past_ego.resize(np);
        d.past_obj_offsets.resize(np + 1);
        size_t total_pobj = 0;
        for (size_t pi = 0; pi < np; ++pi) {
            const auto& lp = lp_rows[pframes[pi]];
            const uint32_t* uid = needed_lp_to_uid.find(lp.token);
            if (!uid) return false;
            total_pobj += boxes_by_ulp[*uid].size();
        }
        d.past_objs.reserve(total_pobj);
        for (size_t pi = 0; pi < np; ++pi) {
            const auto& lp = lp_rows[pframes[pi]];
            d.past_timestamps[pi] = lp.timestamp;
            const uint32_t* ep_uid = needed_ep_to_uid.find(lp.ego_pose_token);
            if (!ep_uid || !ep_rows[*ep_uid].valid) return false;
            const auto& ep = ep_rows[*ep_uid];
            d.past_ego[pi] = make_ego_from_pose(
                lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy, ep.ax, ep.ay, r_to_c, math_exact);
            const uint32_t* uid = needed_lp_to_uid.find(lp.token);
            d.past_obj_offsets[pi] = static_cast<uint32_t>(d.past_objs.size());
            const auto& bv = boxes_by_ulp[*uid];
            d.past_objs.insert(d.past_objs.end(), bv.begin(), bv.end());
        }
        d.past_obj_offsets[np] = static_cast<uint32_t>(d.past_objs.size());
    }
    return true;
}

// ---------------------------------------------------------------------------
// Portable Fallback: Bundled SQLite3 C-API loader (Windows / WAL / journal)
// ---------------------------------------------------------------------------
bool load_native_db_group_sqlite3(
    const std::string& log_file,
    const std::vector<const NativeScenarioSpec*>& specs,
    bool math_exact,
    std::vector<NativeDbScenarioData>& out_data,
    std::string& err_out) {
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(log_file.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, nullptr) != SQLITE_OK) {
        err_out = "sqlite3_open_v2 failed for " + log_file;
        if (db) sqlite3_close(db);
        return false;
    }
    struct DbGuard {
        sqlite3* h;
        ~DbGuard() { if (h) sqlite3_close(h); }
    } guard{db};
    sqlite3_exec(db, "PRAGMA query_only=ON; PRAGMA cache_size=-32000;", nullptr, nullptr, nullptr);

    // 1. MergedPointCloud token + lidar_pc timeline
    std::vector<RawLidarPcEntry> lp_rows;
    {
        sqlite3_stmt* st = nullptr;
        const char* sql =
            "SELECT lp.token, lp.ego_pose_token, lp.scene_token, lp.timestamp "
            "FROM lidar_pc AS lp INNER JOIN lidar AS l ON lp.lidar_token = l.token "
            "WHERE l.channel = 'MergedPointCloud' ORDER BY lp.timestamp ASC;";
        if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK) {
            err_out = sqlite3_errmsg(db);
            return false;
        }
        while (sqlite3_step(st) == SQLITE_ROW) {
            const void* t0 = sqlite3_column_blob(st, 0);
            const int l0 = sqlite3_column_bytes(st, 0);
            const void* t1 = sqlite3_column_blob(st, 1);
            const int l1 = sqlite3_column_bytes(st, 1);
            const void* t2 = sqlite3_column_blob(st, 2);
            const int l2 = sqlite3_column_bytes(st, 2);
            RawLidarPcEntry e{};
            if (!t0 || !Token16::try_from_blob(t0, static_cast<uint32_t>(l0), e.token)) continue;
            if (!t1 || !Token16::try_from_blob(t1, static_cast<uint32_t>(l1), e.ego_pose_token)) continue;
            if (t2 && l2 > 0) (void)Token16::try_from_blob(t2, static_cast<uint32_t>(l2), e.scene_token);
            e.timestamp = sqlite3_column_int64(st, 3);
            lp_rows.push_back(e);
        }
        sqlite3_finalize(st);
    }
    Token16Map<uint32_t> lp_tok_to_idx;
    lp_tok_to_idx.reserve(lp_rows.size());
    for (uint32_t i = 0; i < lp_rows.size(); ++i) lp_tok_to_idx.insert(lp_rows[i].token, i);

    // 2. Prepare point statements for ego_pose, scene, traffic_light_status, lidar_box
    sqlite3_stmt *st_sc = nullptr, *st_ep = nullptr, *st_tl = nullptr, *st_bx = nullptr;
    struct StmtGuard {
        sqlite3_stmt*& s;
        ~StmtGuard() { if (s) sqlite3_finalize(s); }
    } g1{st_sc}, g2{st_ep}, g3{st_tl}, g4{st_bx};
    if (sqlite3_prepare_v2(db, "SELECT roadblock_ids, goal_ego_pose_token FROM scene WHERE token = ?;", -1, &st_sc, nullptr) != SQLITE_OK ||
        sqlite3_prepare_v2(db, "SELECT x, y, qw, qx, qy, qz, vx, vy, acceleration_x, acceleration_y FROM ego_pose WHERE token = ?;", -1, &st_ep, nullptr) != SQLITE_OK ||
        sqlite3_prepare_v2(db, "SELECT lane_connector_id, status FROM traffic_light_status WHERE lidar_pc_token = ?;", -1, &st_tl, nullptr) != SQLITE_OK ||
        sqlite3_prepare_v2(
            db,
            "SELECT lb.track_token, lb.x, lb.y, lb.yaw, lb.width, lb.length, lb.height, lb.vx, lb.vy, c.name, lb.token "
            "FROM lidar_box AS lb "
            "INNER JOIN track AS t ON t.token = lb.track_token "
            "INNER JOIN category AS c ON c.token = t.category_token "
            "WHERE lb.lidar_pc_token = ?;",
            -1, &st_bx, nullptr) != SQLITE_OK) {
        err_out = sqlite3_errmsg(db);
        return false;
    }

    auto fetch_ep = [&](const Token16& tok, RawEgoPoseRow& out) -> bool {
        uint8_t b[16];
        const uint32_t blen = tok.to_bytes(b);
        sqlite3_reset(st_ep);
        sqlite3_bind_blob(st_ep, 1, b, static_cast<int>(blen), SQLITE_STATIC);
        if (sqlite3_step(st_ep) != SQLITE_ROW) return false;
        out.x = sqlite3_column_double(st_ep, 0);
        out.y = sqlite3_column_double(st_ep, 1);
        out.qw = sqlite3_column_double(st_ep, 2);
        out.qx = sqlite3_column_double(st_ep, 3);
        out.qy = sqlite3_column_double(st_ep, 4);
        out.qz = sqlite3_column_double(st_ep, 5);
        out.vx = sqlite3_column_double(st_ep, 6);
        out.vy = sqlite3_column_double(st_ep, 7);
        out.ax = sqlite3_column_double(st_ep, 8);
        out.ay = sqlite3_column_double(st_ep, 9);
        out.valid = true;
        return true;
    };

    out_data.clear();
    out_data.resize(specs.size());
    for (size_t si = 0; si < specs.size(); ++si) {
        const NativeScenarioSpec& sp = *specs[si];
        auto& d = out_data[si];
        Token16 init_tok{};
        if (!hex_to_token16(sp.scenario_token, init_tok)) return false;
        const uint32_t* init_idx_p = lp_tok_to_idx.find(init_tok);
        if (!init_idx_p) return false;

        // Scene roadblock_ids + goal
        {
            const Token16 sc_tok = lp_rows[*init_idx_p].scene_token;
            uint8_t b[16];
            const uint32_t blen = sc_tok.to_bytes(b);
            sqlite3_reset(st_sc);
            sqlite3_bind_blob(st_sc, 1, b, static_cast<int>(blen), SQLITE_STATIC);
            if (sqlite3_step(st_sc) == SQLITE_ROW) {
                const unsigned char* rb_txt = sqlite3_column_text(st_sc, 0);
                if (rb_txt) parse_space_i64_list(reinterpret_cast<const char*>(rb_txt), d.route_rb_fids);
                const void* gtok = sqlite3_column_blob(st_sc, 1);
                Token16 goal_t{};
                if (gtok && Token16::try_from_blob(gtok, static_cast<uint32_t>(sqlite3_column_bytes(st_sc, 1)), goal_t)) {
                    RawEgoPoseRow gep{};
                    if (fetch_ep(goal_t, gep)) {
                        d.has_mission_goal = true;
                        d.goal_x = gep.x;
                        d.goal_y = gep.y;
                        d.goal_h = compute_ego_yaw(gep.qw, gep.qx, gep.qy, gep.qz, math_exact);
                    }
                }
            }
        }
        if (d.route_rb_fids.empty()) return false;

        std::vector<uint32_t> frames;
        if (!sp.has_extraction_info) {
            frames.push_back(*init_idx_p);
        } else {
            const int64_t start_ts = static_cast<int64_t>(
                static_cast<double>(sp.initial_lidar_timestamp) + sp.extraction_offset * 1e6);
            const int64_t end_ts = static_cast<int64_t>(
                static_cast<double>(start_ts) + sp.scenario_duration * 1e6);
            const int step = std::max(1, static_cast<int>(1.0 / sp.subsample_ratio));
            auto it_lo = std::lower_bound(
                lp_rows.begin(), lp_rows.end(), start_ts,
                [](const RawLidarPcEntry& e, int64_t ts) noexcept { return e.timestamp < ts; });
            auto it_hi = std::upper_bound(
                it_lo, lp_rows.end(), end_ts,
                [](int64_t ts, const RawLidarPcEntry& e) noexcept { return ts < e.timestamp; });
            for (size_t idx = static_cast<size_t>(it_lo - lp_rows.begin());
                 idx < static_cast<size_t>(it_hi - lp_rows.begin());
                 idx += static_cast<size_t>(step)) {
                frames.push_back(static_cast<uint32_t>(idx));
            }
        }
        if (frames.empty()) return false;

        const size_t nf = frames.size();
        d.timestamps.resize(nf);
        d.expert.resize(nf);
        d.tl_offsets.resize(nf + 1);
        d.obj_offsets.resize(nf + 1);
        const double r_to_c = sp.vehicle.rear_axle_to_center;

        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& lp = lp_rows[frames[fi]];
            d.timestamps[fi] = lp.timestamp;
            RawEgoPoseRow ep{};
            if (!fetch_ep(lp.ego_pose_token, ep)) return false;
            d.expert[fi] = make_ego_from_pose(
                lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy, ep.ax, ep.ay, r_to_c, math_exact);

            uint8_t lpb[16];
            const uint32_t lpblen = lp.token.to_bytes(lpb);

            d.tl_offsets[fi] = static_cast<uint32_t>(d.tl_entries.size());
            sqlite3_reset(st_tl);
            sqlite3_bind_blob(st_tl, 1, lpb, static_cast<int>(lpblen), SQLITE_STATIC);
            while (sqlite3_step(st_tl) == SQLITE_ROW) {
                NativeTlEntry te{};
                te.lc_fid = sqlite3_column_int64(st_tl, 0);
                const unsigned char* stxt = sqlite3_column_text(st_tl, 1);
                te.status = stxt ? parse_tl_status(reinterpret_cast<const char*>(stxt)) : NativeTlStatus::UNKNOWN;
                d.tl_entries.push_back(te);
            }

            d.obj_offsets[fi] = static_cast<uint32_t>(d.objs.size());
            sqlite3_reset(st_bx);
            sqlite3_bind_blob(st_bx, 1, lpb, static_cast<int>(lpblen), SQLITE_STATIC);
            while (sqlite3_step(st_bx) == SQLITE_ROW) {
                const void* trp = sqlite3_column_blob(st_bx, 0);
                const unsigned char* ctxt = sqlite3_column_text(st_bx, 9);
                Token16 ttok{};
                if (!trp || !Token16::try_from_blob(trp, static_cast<uint32_t>(sqlite3_column_bytes(st_bx, 0)), ttok) || !ctxt) continue;
                NativeObjType ot{};
                if (!parse_category_type(reinterpret_cast<const char*>(ctxt), ot)) continue;
                NativeBoxObj b{};
                b.track_lo = ttok.lo;
                b.track_hi = ttok.hi;
                b.track_nbytes = ttok.nbytes;
                const void* btp = sqlite3_column_blob(st_bx, 10);
                Token16 btok{};
                if (btp && Token16::try_from_blob(btp, static_cast<uint32_t>(sqlite3_column_bytes(st_bx, 10)), btok)) {
                    b.box_lo = btok.lo;
                    b.box_hi = btok.hi;
                    b.box_nbytes = btok.nbytes;
                }
                b.cx = sqlite3_column_double(st_bx, 1);
                b.cy = sqlite3_column_double(st_bx, 2);
                b.yaw = sqlite3_column_double(st_bx, 3);
                b.width = sqlite3_column_double(st_bx, 4);
                b.length = sqlite3_column_double(st_bx, 5);
                b.height = sqlite3_column_double(st_bx, 6);
                b.vx = sqlite3_column_double(st_bx, 7);
                b.vy = sqlite3_column_double(st_bx, 8);
                b.type = ot;
                b.is_agent = is_agent_obj_type(ot);
                d.objs.push_back(b);
            }
        }
        d.tl_offsets[nf] = static_cast<uint32_t>(d.tl_entries.size());
        d.obj_offsets[nf] = static_cast<uint32_t>(d.objs.size());

        std::vector<uint32_t> pframes;
        if (!compute_past_lp_indices(frames[0], sp, pframes)) {
            d = NativeDbScenarioData{};
            continue;
        }
        const size_t np = pframes.size();
        d.past_timestamps.resize(np);
        d.past_ego.resize(np);
        d.past_obj_offsets.resize(np + 1);
        for (size_t pi = 0; pi < np; ++pi) {
            const auto& lp = lp_rows[pframes[pi]];
            d.past_timestamps[pi] = lp.timestamp;
            RawEgoPoseRow ep{};
            if (!fetch_ep(lp.ego_pose_token, ep)) return false;
            d.past_ego[pi] = make_ego_from_pose(
                lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy, ep.ax, ep.ay, r_to_c, math_exact);

            uint8_t lpb[16];
            const uint32_t lpblen = lp.token.to_bytes(lpb);
            d.past_obj_offsets[pi] = static_cast<uint32_t>(d.past_objs.size());
            sqlite3_reset(st_bx);
            sqlite3_bind_blob(st_bx, 1, lpb, static_cast<int>(lpblen), SQLITE_STATIC);
            while (sqlite3_step(st_bx) == SQLITE_ROW) {
                const void* trp = sqlite3_column_blob(st_bx, 0);
                const unsigned char* ctxt = sqlite3_column_text(st_bx, 9);
                Token16 ttok{};
                if (!trp || !Token16::try_from_blob(trp, static_cast<uint32_t>(sqlite3_column_bytes(st_bx, 0)), ttok) || !ctxt) continue;
                NativeObjType ot{};
                if (!parse_category_type(reinterpret_cast<const char*>(ctxt), ot)) continue;
                NativeBoxObj b{};
                b.track_lo = ttok.lo;
                b.track_hi = ttok.hi;
                b.track_nbytes = ttok.nbytes;
                const void* btp = sqlite3_column_blob(st_bx, 10);
                Token16 btok{};
                if (btp && Token16::try_from_blob(btp, static_cast<uint32_t>(sqlite3_column_bytes(st_bx, 10)), btok)) {
                    b.box_lo = btok.lo;
                    b.box_hi = btok.hi;
                    b.box_nbytes = btok.nbytes;
                }
                b.cx = sqlite3_column_double(st_bx, 1);
                b.cy = sqlite3_column_double(st_bx, 2);
                b.yaw = sqlite3_column_double(st_bx, 3);
                b.width = sqlite3_column_double(st_bx, 4);
                b.length = sqlite3_column_double(st_bx, 5);
                b.height = sqlite3_column_double(st_bx, 6);
                b.vx = sqlite3_column_double(st_bx, 7);
                b.vy = sqlite3_column_double(st_bx, 8);
                b.type = ot;
                b.is_agent = is_agent_obj_type(ot);
                d.past_objs.push_back(b);
            }
        }
        d.past_obj_offsets[np] = static_cast<uint32_t>(d.past_objs.size());
    }
    return true;
}

}  // namespace

bool load_native_db_group(
    const std::string& log_file,
    const std::vector<const NativeScenarioSpec*>& specs,
    bool math_exact,
    std::vector<NativeDbScenarioData>& out_data,
    std::string& err_out) {
    if (specs.empty()) {
        out_data.clear();
        return true;
    }
    if (load_native_db_group_mmap(log_file, specs, math_exact, out_data)) {
        return true;
    }
    return load_native_db_group_sqlite3(log_file, specs, math_exact, out_data, err_out);
}

}  // namespace nuplan_fast
