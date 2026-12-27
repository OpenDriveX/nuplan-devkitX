// Bundled SQLite 3.55.0 amalgamation C++20 bridge with per-DB LRU metadata caches
// (lidar_pc timeline, traffic_light_status index, lazy track->category PK cache),
// C++20 heterogeneous unordered_map lookup, std::span hex encoding, and cached CPython slot descriptors.
#include "sqlite_bridge.hpp"
#include "sqlite_mmap_reader.hpp"
#include "sqlite3.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nuplan_fast {

namespace {

constexpr int kSqliteOk = SQLITE_OK;
constexpr int kSqliteRow = SQLITE_ROW;
constexpr int kSqliteDone = SQLITE_DONE;
constexpr int kSqliteOpenReadonly = SQLITE_OPEN_READONLY;
constexpr int kSqliteOpenNoMutex = SQLITE_OPEN_NOMUTEX;
constexpr int kSqliteInteger = SQLITE_INTEGER;
constexpr int kSqliteFloat = SQLITE_FLOAT;
constexpr int kSqliteText = SQLITE_TEXT;
constexpr int kSqliteBlob = SQLITE_BLOB;
constexpr int kSqliteNull = SQLITE_NULL;

constexpr size_t kDbPoolMax = 32;
constexpr size_t kHexCacheMax = 65536;

// C++20 transparent hash & equality (P0919R3) -> zero std::string heap allocation on string_view lookup!
struct TransparentBytesHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
        return static_cast<size_t>(hash_bytes_span(
            std::span<const uint8_t>{reinterpret_cast<const uint8_t*>(sv.data()), sv.size()}));
    }
};

struct TransparentBytesEq {
    using is_transparent = void;

    [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

struct FileIdentity {
    uint64_t dev{0};
    uint64_t ino{0};
    int64_t size{0};
    int64_t mtime_sec{0};
    int64_t mtime_nsec{0};
    std::array<uint8_t, 24> hdr_fp{};
    bool has_wal{false};
    uint64_t wal_ino{0};
    int64_t wal_size{0};
    int64_t wal_mtime_sec{0};
    int64_t wal_mtime_nsec{0};
    std::array<uint8_t, 32> wal_hdr{};
    bool has_shm{false};
    std::array<uint8_t, 48> shm_hdr{};
    bool has_journal{false};
    uint64_t journal_ino{0};
    int64_t journal_size{0};
    int64_t journal_mtime_sec{0};
    int64_t journal_mtime_nsec{0};

    auto operator<=>(const FileIdentity&) const = default;
};

[[nodiscard]] inline size_t read_file_head(const char* path, uint8_t* dst, size_t cap) noexcept {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) {
        return 0;
    }
    const size_t n = std::fread(dst, 1, cap, f);
    std::fclose(f);
    return n;
}

[[nodiscard]] bool stat_file_identity(const char* path, FileIdentity& out) noexcept {
    struct stat st{};
    if (stat(path, &st) != 0) {
        return false;
    }
    int64_t m_sec = 0;
    int64_t m_nsec = 0;
#if defined(__APPLE__)
    m_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    m_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#elif defined(_WIN32)
    m_sec = static_cast<int64_t>(st.st_mtime);
#else
    m_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    m_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
    out = FileIdentity{
        .dev = static_cast<uint64_t>(st.st_dev),
        .ino = static_cast<uint64_t>(st.st_ino),
        .size = static_cast<int64_t>(st.st_size),
        .mtime_sec = m_sec,
        .mtime_nsec = m_nsec,
    };
    {
        std::array<uint8_t, 100> hdr{};
        const size_t nh = read_file_head(path, hdr.data(), hdr.size());
        if (nh >= 96) {
            std::memcpy(out.hdr_fp.data(), hdr.data() + 24, 20);
            std::memcpy(out.hdr_fp.data() + 20, hdr.data() + 92, 4);
        } else if (nh > 0) {
            std::memcpy(out.hdr_fp.data(), hdr.data(), std::min(nh, out.hdr_fp.size()));
        }
    }
    std::string wal_path(path);
    wal_path += "-wal";
    struct stat wst{};
    if (stat(wal_path.c_str(), &wst) == 0) {
        out.has_wal = true;
        out.wal_ino = static_cast<uint64_t>(wst.st_ino);
        out.wal_size = static_cast<int64_t>(wst.st_size);
#if defined(__APPLE__)
        out.wal_mtime_sec = static_cast<int64_t>(wst.st_mtimespec.tv_sec);
        out.wal_mtime_nsec = static_cast<int64_t>(wst.st_mtimespec.tv_nsec);
#elif defined(_WIN32)
        out.wal_mtime_sec = static_cast<int64_t>(wst.st_mtime);
#else
        out.wal_mtime_sec = static_cast<int64_t>(wst.st_mtim.tv_sec);
        out.wal_mtime_nsec = static_cast<int64_t>(wst.st_mtim.tv_nsec);
#endif
        (void)read_file_head(wal_path.c_str(), out.wal_hdr.data(), out.wal_hdr.size());
        std::string shm_path(path);
        shm_path += "-shm";
        if (read_file_head(shm_path.c_str(), out.shm_hdr.data(), out.shm_hdr.size()) > 0) {
            out.has_shm = true;
        }
    }
    std::string journal_path(path);
    journal_path += "-journal";
    struct stat jst{};
    if (stat(journal_path.c_str(), &jst) == 0) {
        out.has_journal = true;
        out.journal_ino = static_cast<uint64_t>(jst.st_ino);
        out.journal_size = static_cast<int64_t>(jst.st_size);
#if defined(__APPLE__)
        out.journal_mtime_sec = static_cast<int64_t>(jst.st_mtimespec.tv_sec);
        out.journal_mtime_nsec = static_cast<int64_t>(jst.st_mtimespec.tv_nsec);
#elif defined(_WIN32)
        out.journal_mtime_sec = static_cast<int64_t>(jst.st_mtime);
#else
        out.journal_mtime_sec = static_cast<int64_t>(jst.st_mtim.tv_sec);
        out.journal_mtime_nsec = static_cast<int64_t>(jst.st_mtim.tv_nsec);
#endif
    }
    return true;
}

struct CompactTlEntry {
    int64_t lc_id{0};
    uint8_t status{3};  // 0=green, 1=yellow, 2=red, 3=unknown
};

struct LidarPcLight {
    int64_t timestamp{0};
    std::string token;
    std::string ego_pose_token;
};

struct LidarPcMeta {
    int64_t timestamp{0};
    std::string ego_pose_token;
};

struct SensorTokEntry {
    bool valid{false};
    std::string blob;
};

struct CachedRoDb {
    sqlite3* db{nullptr};
    MmapSqliteDb mmap_db;
    bool mmap_attempted{false};
    FileIdentity ident{};
    uint64_t last_use{0};

    // Lazy per-DB caches (automatically invalidated whenever FileIdentity changes or pool clears)
    bool lp_ts_loaded{false};
    bool lp_ts_ok{false};
    std::unordered_map<std::string, int64_t, TransparentBytesHash, TransparentBytesEq> lp_ts_by_token;

    bool lp_loaded{false};
    bool lp_ok{false};
    bool lp_has_dup_ts{false};
    std::unordered_map<std::string, std::vector<LidarPcLight>, TransparentBytesHash, TransparentBytesEq> lp_by_lidar;
    std::unordered_map<std::string, LidarPcMeta, TransparentBytesHash, TransparentBytesEq> lp_by_token;
    std::unordered_map<std::string, SensorTokEntry, TransparentBytesHash, TransparentBytesEq> sensor_tokens;

    bool tl_loaded{false};
    bool tl_ok{false};
    uint32_t tl_direct_scans{0};
    std::unordered_map<std::string, std::vector<CompactTlEntry>, TransparentBytesHash, TransparentBytesEq> tl_by_lp;

    // Lazy PK-indexed track_token -> category_name ("" sentinel = dangling FK)
    std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> track_to_cat;
};

struct ThreadLocalDbPool {
    std::unordered_map<std::string, CachedRoDb> conns;
    uint64_t clock{0};

    void clear() noexcept {
        for (auto& [_, entry] : conns) {
            if (entry.db) {
                sqlite3_close_v2(entry.db);
            }
        }
        conns.clear();
        clock = 0;
    }

    ~ThreadLocalDbPool() {
        clear();
    }
};

thread_local ThreadLocalDbPool tl_db_pool;

// Process-wide GIL-protected raw-bytes -> PyUnicode hex cache (zero PyBytes allocation on lookup).
// NOTE: Intentionally NOT thread_local and intentionally has a trivial destructor that never
// calls Py_XDECREF during thread exit or C++ static teardown (when GIL / PyThreadState may be gone).
struct HexUnicodeCache {
    std::unordered_map<std::string, PyObject*, TransparentBytesHash, TransparentBytesEq> map;

    void clear_with_gil() noexcept {
        auto old_map = std::move(map);
        map.clear();
        const bool can_decref = Py_IsInitialized()
#if PY_VERSION_HEX >= 0x030D0000
            && !Py_IsFinalizing()
#else
            && !_Py_IsFinalizing()
#endif
            ;
        if (can_decref) {
            for (auto& [_, obj] : old_map) {
                Py_XDECREF(obj);
            }
        }
    }

    ~HexUnicodeCache() noexcept = default;
};

HexUnicodeCache g_hex_cache;

// Cross-platform read-only SQLite open helper with safe URI escaping and optional immutable=1.
sqlite3* open_ro_sqlite_handle(const char* log_file, bool has_sidecar, bool enable_mmap) noexcept {
    sqlite3* db = nullptr;
    int rc = SQLITE_ERROR;
    if (!has_sidecar) {
        std::string_view raw_path{log_file};
        std::string norm_path;
        norm_path.reserve(raw_path.size() + 8);
#ifdef _WIN32
        if (raw_path.size() >= 8 &&
            (raw_path.substr(0, 8) == "\\\\?\\UNC\\" || raw_path.substr(0, 8) == "\\\\?\\unc\\")) {
            norm_path = "//";
            raw_path.remove_prefix(8);
        } else if (raw_path.size() >= 4 && raw_path.substr(0, 4) == "\\\\?\\") {
            raw_path.remove_prefix(4);
        }
        for (char c : raw_path) {
            norm_path.push_back(c == '\\' ? '/' : c);
        }
#else
        while (raw_path.size() >= 2 && raw_path[0] == '/' && raw_path[1] == '/') {
            raw_path.remove_prefix(1);
        }
        norm_path.assign(raw_path.data(), raw_path.size());
#endif
        std::string uri;
        uri.reserve(norm_path.size() + 38);
        uri += "file:";
#ifdef _WIN32
        if (norm_path.size() >= 2 && norm_path[0] == '/' && norm_path[1] == '/') {
            std::size_t first_non_slash = norm_path.find_first_not_of('/');
            if (first_non_slash != std::string::npos && first_non_slash > 2) {
                norm_path.erase(0, first_non_slash - 2);
            }
            uri += "//";
        } else if (norm_path.size() >= 2 && norm_path[1] == ':') {
            uri += "///";
        }
#endif
        for (unsigned char ch : norm_path) {
            if (ch == '%') {
                uri += "%25";
            } else if (ch == '?') {
                uri += "%3F";
            } else if (ch == '#') {
                uri += "%23";
            } else {
                uri.push_back(static_cast<char>(ch));
            }
        }
        uri += "?mode=ro&immutable=1";
        rc = sqlite3_open_v2(uri.c_str(), &db, kSqliteOpenReadonly | kSqliteOpenNoMutex | SQLITE_OPEN_URI, nullptr);
        if (rc != kSqliteOk || !db) {
            if (db) {
                sqlite3_close_v2(db);
                db = nullptr;
            }
            rc = sqlite3_open_v2(log_file, &db, kSqliteOpenReadonly | kSqliteOpenNoMutex, nullptr);
        }
    } else {
        rc = sqlite3_open_v2(log_file, &db, kSqliteOpenReadonly | kSqliteOpenNoMutex, nullptr);
    }
    if (rc != kSqliteOk || !db) {
        if (db) sqlite3_close_v2(db);
        return nullptr;
    }
    if (!has_sidecar && enable_mmap) {
        sqlite3_exec(db, "PRAGMA query_only=ON; PRAGMA temp_store=MEMORY; PRAGMA mmap_size=268435456;", nullptr, nullptr, nullptr);
    } else if (enable_mmap) {
        sqlite3_exec(db, "PRAGMA query_only=ON; PRAGMA temp_store=MEMORY;", nullptr, nullptr, nullptr);
    }
    // Note: when enable_mmap==false (one-shot discovery handles), SQLITE_OPEN_READONLY,
    // SQLITE_TEMP_STORE=3, default cache_size=-2000, and default mmap_size=0 already apply,
    // avoiding 4 redundant PRAGMA parses per database open.
    return db;
}

CachedRoDb* get_ro_db_entry(const char* log_file) noexcept {
    FileIdentity cur_id{};
    if (!stat_file_identity(log_file, cur_id)) {
        return nullptr;
    }
    std::string key(log_file);
    auto it = tl_db_pool.conns.find(key);
    if (it != tl_db_pool.conns.end()) {
        if (it->second.ident == cur_id && it->second.db != nullptr) [[likely]] {
            it->second.last_use = ++tl_db_pool.clock;
            return &it->second;
        }
        if (it->second.db) {
            sqlite3_close_v2(it->second.db);
        }
        tl_db_pool.conns.erase(it);
    }
    // Genuine LRU eviction of a single oldest entry instead of wiping the whole pool.
    if (tl_db_pool.conns.size() >= kDbPoolMax) {
        auto oldest = tl_db_pool.conns.begin();
        for (auto cand = std::next(oldest); cand != tl_db_pool.conns.end(); ++cand) {
            if (cand->second.last_use < oldest->second.last_use) {
                oldest = cand;
            }
        }
        if (oldest->second.db) {
            sqlite3_close_v2(oldest->second.db);
        }
        tl_db_pool.conns.erase(oldest);
    }
    const bool has_sidecar = cur_id.has_wal || cur_id.has_journal;
    sqlite3* db = open_ro_sqlite_handle(log_file, has_sidecar, /*enable_mmap=*/true);
    if (!db) {
        return nullptr;
    }
    CachedRoDb entry{};
    entry.db = db;
    entry.ident = cur_id;
    entry.last_use = ++tl_db_pool.clock;
    if (!has_sidecar) {
        entry.mmap_attempted = true;
        (void)entry.mmap_db.open(log_file, /*skip_sidecar_check=*/true);
    }
    auto [ins_it, _] = tl_db_pool.conns.emplace(std::move(key), std::move(entry));
    return &ins_it->second;
}

// Populate per-DB lidar_pc (token -> timestamp) ONCE (~0.3 ms mmap / ~1.5 ms sqlite3).
bool ensure_lp_timestamps(CachedRoDb& entry) {
    if (entry.lp_ts_loaded) [[likely]] {
        return entry.lp_ts_ok;
    }
    entry.lp_ts_loaded = true;
    entry.lp_ts_ok = false;
    entry.lp_ts_by_token.clear();

    if (entry.mmap_db.is_open()) {
        const auto* lp_tbl = entry.mmap_db.find_table("lidar_pc");
        if (lp_tbl && !lp_tbl->has_defaults_or_generated) {
            const int c_tok = lp_tbl->find_col("token");
            const int c_ts = lp_tbl->find_col("timestamp");
            if (c_tok >= 0 && c_ts >= 0) {
                const int max_c = std::max(c_tok, c_ts);
                entry.lp_ts_by_token.reserve(16384);
                const bool ok = entry.mmap_db.scan_table(
                    lp_tbl->rootpage,
                    [&](int64_t /*rid*/, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= max_c) return true;
                        if (cols[c_tok].kind != SqliteCellVal::Kind::Blob || cols[c_tok].len == 0 ||
                            cols[c_ts].kind != SqliteCellVal::Kind::Int) {
                            return true;
                        }
                        entry.lp_ts_by_token.emplace(
                            std::string(reinterpret_cast<const char*>(cols[c_tok].ptr), cols[c_tok].len),
                            cols[c_ts].i);
                        return true;
                    },
                    max_c);
                if (ok) {
                    entry.lp_ts_ok = true;
                    return true;
                }
                entry.lp_ts_by_token.clear();
            }
        }
    }

    const char* sql = "SELECT token, timestamp FROM lidar_pc";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(entry.db, sql, -1, &stmt, nullptr) != kSqliteOk || !stmt) {
        return false;
    }
    entry.lp_ts_by_token.reserve(16384);
    while (true) {
        const int rc = sqlite3_step(stmt);
        if (rc == kSqliteDone) break;
        if (rc != kSqliteRow) [[unlikely]] {
            sqlite3_finalize(stmt);
            entry.lp_ts_by_token.clear();
            return false;
        }
        const auto* tok_p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
        const int tok_n = sqlite3_column_bytes(stmt, 0);
        if (!tok_p || tok_n <= 0 || sqlite3_column_type(stmt, 1) != kSqliteInteger) {
            continue;
        }
        entry.lp_ts_by_token.emplace(
            std::string(tok_p, static_cast<size_t>(tok_n)), sqlite3_column_int64(stmt, 1));
    }
    sqlite3_finalize(stmt);
    entry.lp_ts_ok = true;
    return true;
}

// Populate per-DB full lidar_pc timeline ONCE (~2 ms for 13,300 rows, ~530 KB RAM).
bool ensure_lp_timeline(CachedRoDb& entry) {
    if (entry.lp_loaded) [[likely]] {
        return entry.lp_ok;
    }
    entry.lp_loaded = true;
    entry.lp_ok = false;
    entry.lp_has_dup_ts = false;
    entry.lp_by_lidar.clear();
    entry.lp_by_token.clear();

    if (entry.mmap_db.is_open()) {
        const auto* lp_tbl = entry.mmap_db.find_table("lidar_pc");
        if (lp_tbl && !lp_tbl->has_defaults_or_generated) {
            const int c_tok = lp_tbl->find_col("token");
            const int c_ep = lp_tbl->find_col("ego_pose_token");
            const int c_lid = lp_tbl->find_col("lidar_token");
            const int c_ts = lp_tbl->find_col("timestamp");
            if (c_tok >= 0 && c_ep >= 0 && c_lid >= 0 && c_ts >= 0) {
                const int max_c = std::max({c_tok, c_ep, c_lid, c_ts});
                entry.lp_by_token.reserve(16384);
                if (!entry.lp_ts_loaded) entry.lp_ts_by_token.reserve(16384);
                const bool ok = entry.mmap_db.scan_table(
                    lp_tbl->rootpage,
                    [&](int64_t /*rid*/, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= max_c) return true;
                        if (cols[c_tok].kind != SqliteCellVal::Kind::Blob || cols[c_tok].len == 0 ||
                            cols[c_ts].kind != SqliteCellVal::Kind::Int) {
                            return true;
                        }
                        const int64_t ts = cols[c_ts].i;
                        std::string ep_str =
                            (cols[c_ep].kind == SqliteCellVal::Kind::Blob && cols[c_ep].len > 0)
                                ? std::string(reinterpret_cast<const char*>(cols[c_ep].ptr), cols[c_ep].len)
                                : std::string{};
                        std::string tok_str(reinterpret_cast<const char*>(cols[c_tok].ptr), cols[c_tok].len);
                        entry.lp_by_token.emplace(tok_str, LidarPcMeta{.timestamp = ts, .ego_pose_token = ep_str});
                        if (!entry.lp_ts_loaded) {
                            entry.lp_ts_by_token.emplace(tok_str, ts);
                        }
                        if (cols[c_lid].kind == SqliteCellVal::Kind::Blob && cols[c_lid].len > 0) {
                            const std::string_view lid_sv(
                                reinterpret_cast<const char*>(cols[c_lid].ptr), cols[c_lid].len);
                            auto lit = entry.lp_by_lidar.find(lid_sv);
                            if (lit == entry.lp_by_lidar.end()) {
                                auto [new_it, _] =
                                    entry.lp_by_lidar.emplace(std::string(lid_sv), std::vector<LidarPcLight>{});
                                new_it->second.reserve(16384);
                                lit = new_it;
                            }
                            lit->second.push_back(LidarPcLight{
                                .timestamp = ts,
                                .token = std::move(tok_str),
                                .ego_pose_token = std::move(ep_str),
                            });
                        }
                        return true;
                    },
                    max_c);
                if (ok) {
                    for (auto& [_, vec] : entry.lp_by_lidar) {
                        std::stable_sort(
                            vec.begin(), vec.end(),
                            [](const LidarPcLight& a, const LidarPcLight& b) noexcept {
                                return a.timestamp < b.timestamp;
                            });
                        for (size_t i = 1; i < vec.size(); ++i) {
                            if (vec[i].timestamp == vec[i - 1].timestamp) {
                                entry.lp_has_dup_ts = true;
                                break;
                            }
                        }
                    }
                    if (!entry.lp_ts_loaded) {
                        entry.lp_ts_loaded = true;
                        entry.lp_ts_ok = true;
                    }
                    entry.lp_ok = true;
                    return true;
                }
                entry.lp_by_lidar.clear();
                entry.lp_by_token.clear();
                if (!entry.lp_ts_loaded) entry.lp_ts_by_token.clear();
            }
        }
    }

    const char* sql = "SELECT token, ego_pose_token, lidar_token, timestamp FROM lidar_pc";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(entry.db, sql, -1, &stmt, nullptr) != kSqliteOk || !stmt) {
        return false;
    }
    entry.lp_by_token.reserve(16384);
    if (!entry.lp_ts_loaded) {
        entry.lp_ts_by_token.reserve(16384);
    }
    while (true) {
        const int rc = sqlite3_step(stmt);
        if (rc == kSqliteDone) break;
        if (rc != kSqliteRow) [[unlikely]] {
            sqlite3_finalize(stmt);
            entry.lp_by_lidar.clear();
            entry.lp_by_token.clear();
            return false;
        }
        const auto* tok_p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
        const int tok_n = sqlite3_column_bytes(stmt, 0);
        if (!tok_p || tok_n <= 0 || sqlite3_column_type(stmt, 3) != kSqliteInteger) {
            continue;
        }
        const int64_t ts = sqlite3_column_int64(stmt, 3);
        const auto* ep_p = static_cast<const char*>(sqlite3_column_blob(stmt, 1));
        const int ep_n = sqlite3_column_bytes(stmt, 1);
        std::string ep_str = (ep_p && ep_n > 0) ? std::string(ep_p, static_cast<size_t>(ep_n)) : std::string{};
        std::string tok_str(tok_p, static_cast<size_t>(tok_n));

        entry.lp_by_token.emplace(tok_str, LidarPcMeta{.timestamp = ts, .ego_pose_token = ep_str});
        if (!entry.lp_ts_loaded) {
            entry.lp_ts_by_token.emplace(tok_str, ts);
        }

        const auto* lid_p = static_cast<const char*>(sqlite3_column_blob(stmt, 2));
        const int lid_n = sqlite3_column_bytes(stmt, 2);
        if (lid_p && lid_n > 0) {
            std::string_view lid_sv(lid_p, static_cast<size_t>(lid_n));
            auto lit = entry.lp_by_lidar.find(lid_sv);
            if (lit == entry.lp_by_lidar.end()) {
                auto [new_it, _] = entry.lp_by_lidar.emplace(std::string(lid_sv), std::vector<LidarPcLight>{});
                new_it->second.reserve(16384);
                lit = new_it;
            }
            lit->second.push_back(LidarPcLight{
                .timestamp = ts,
                .token = std::move(tok_str),
                .ego_pose_token = std::move(ep_str),
            });
        }
    }
    sqlite3_finalize(stmt);

    for (auto& [_, vec] : entry.lp_by_lidar) {
        std::stable_sort(vec.begin(), vec.end(), [](const LidarPcLight& a, const LidarPcLight& b) noexcept {
            return a.timestamp < b.timestamp;
        });
        for (size_t i = 1; i < vec.size(); ++i) {
            if (vec[i].timestamp == vec[i - 1].timestamp) {
                entry.lp_has_dup_ts = true;
                break;
            }
        }
    }
    if (!entry.lp_ts_loaded) {
        entry.lp_ts_loaded = true;
        entry.lp_ts_ok = true;
    }
    entry.lp_ok = true;
    return true;
}

const std::string* resolve_lidar_sensor_token(CachedRoDb& entry, std::string_view channel) {
    auto it = entry.sensor_tokens.find(channel);
    if (it != entry.sensor_tokens.end()) [[likely]] {
        return it->second.valid ? &it->second.blob : nullptr;
    }
    const char* sql = "SELECT token FROM lidar WHERE channel = ?";
    sqlite3_stmt* stmt = nullptr;
    SensorTokEntry res{};
    if (sqlite3_prepare_v2(entry.db, sql, -1, &stmt, nullptr) == kSqliteOk && stmt) {
        sqlite3_bind_text(stmt, 1, channel.data(), static_cast<int>(channel.size()), SQLITE_TRANSIENT);
        const int rc1 = sqlite3_step(stmt);
        if (rc1 == kSqliteRow) {
            const auto* p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
            const int n = sqlite3_column_bytes(stmt, 0);
            if (p && n > 0) {
                std::string tok_copy(p, static_cast<size_t>(n));
                const int rc2 = sqlite3_step(stmt);
                if (rc2 == kSqliteDone) {
                    res.valid = true;
                    res.blob = std::move(tok_copy);
                }
            }
        }
        sqlite3_finalize(stmt);
    }
    auto [ins_it, _] = entry.sensor_tokens.emplace(std::string(channel), std::move(res));
    return ins_it->second.valid ? &ins_it->second.blob : nullptr;
}

// Populate per-DB traffic_light_status index ONCE (~8-15 ms for 138k-486k rows; 0.05 ms thereafter!).
bool ensure_tl_index(CachedRoDb& entry) {
    if (entry.tl_loaded) [[likely]] {
        return entry.tl_ok;
    }
    entry.tl_loaded = true;
    entry.tl_ok = false;
    entry.tl_by_lp.clear();

    if (entry.mmap_db.is_open()) {
        const auto* tl_tbl = entry.mmap_db.find_table("traffic_light_status");
        if (tl_tbl && !tl_tbl->has_defaults_or_generated) {
            const int c_lp = tl_tbl->find_col("lidar_pc_token");
            const int c_st = tl_tbl->find_col("status");
            const int c_lc = tl_tbl->find_col("lane_connector_id");
            if (c_lp >= 0 && c_st >= 0 && c_lc >= 0) {
                const int max_c = std::max({c_lp, c_st, c_lc});
                entry.tl_by_lp.reserve(16384);
                bool bad_lc = false;
                const bool ok = entry.mmap_db.scan_table(
                    tl_tbl->rootpage,
                    [&](int64_t /*rid*/, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= max_c) return true;
                        if (cols[c_lp].kind != SqliteCellVal::Kind::Blob || cols[c_lp].len == 0) return true;
                        if (cols[c_lc].kind != SqliteCellVal::Kind::Int) [[unlikely]] {
                            bad_lc = true;
                            return false;
                        }
                        uint8_t st = 3;
                        if (cols[c_st].kind == SqliteCellVal::Kind::Text && cols[c_st].ptr) [[likely]] {
                            const auto* s_p = reinterpret_cast<const char*>(cols[c_st].ptr);
                            const uint32_t s_n = cols[c_st].len;
                            if (s_n == 5 && std::memcmp(s_p, "green", 5) == 0) st = 0;
                            else if (s_n == 6 && std::memcmp(s_p, "yellow", 6) == 0) st = 1;
                            else if (s_n == 3 && std::memcmp(s_p, "red", 3) == 0) st = 2;
                        }
                        const std::string_view lp_sv(
                            reinterpret_cast<const char*>(cols[c_lp].ptr), cols[c_lp].len);
                        auto it = entry.tl_by_lp.find(lp_sv);
                        if (it == entry.tl_by_lp.end()) {
                            auto [new_it, _] =
                                entry.tl_by_lp.emplace(std::string(lp_sv), std::vector<CompactTlEntry>{});
                            new_it->second.reserve(12);
                            it = new_it;
                        }
                        it->second.push_back(CompactTlEntry{.lc_id = cols[c_lc].i, .status = st});
                        return true;
                    },
                    max_c);
                if (ok && !bad_lc) {
                    entry.tl_ok = true;
                    return true;
                }
                entry.tl_by_lp.clear();
            }
        }
    }

    const char* sql = "SELECT lidar_pc_token, status, lane_connector_id FROM traffic_light_status";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(entry.db, sql, -1, &stmt, nullptr) != kSqliteOk || !stmt) {
        return false;
    }
    entry.tl_by_lp.reserve(16384);
    while (true) {
        const int rc = sqlite3_step(stmt);
        if (rc == kSqliteDone) break;
        if (rc != kSqliteRow) [[unlikely]] {
            sqlite3_finalize(stmt);
            entry.tl_by_lp.clear();
            return false;
        }
        const auto* lp_p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
        const int lp_n = sqlite3_column_bytes(stmt, 0);
        if (!lp_p || lp_n <= 0) continue;
        if (sqlite3_column_type(stmt, 2) != kSqliteInteger) [[unlikely]] {
            // Non-integer lane_connector_id (synthetic test DB edge case): fall back to Python.
            sqlite3_finalize(stmt);
            entry.tl_by_lp.clear();
            return false;
        }
        const int64_t lc_id = sqlite3_column_int64(stmt, 2);
        uint8_t st = 3;
        if (sqlite3_column_type(stmt, 1) == kSqliteText) [[likely]] {
            const auto* s_p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
            const int s_n = sqlite3_column_bytes(stmt, 1);
            if (s_p) {
                if (s_n == 5 && std::memcmp(s_p, "green", 5) == 0) {
                    st = 0;
                } else if (s_n == 6 && std::memcmp(s_p, "yellow", 6) == 0) {
                    st = 1;
                } else if (s_n == 3 && std::memcmp(s_p, "red", 3) == 0) {
                    st = 2;
                }
            }
        }
        std::string_view lp_sv(lp_p, static_cast<size_t>(lp_n));
        auto it = entry.tl_by_lp.find(lp_sv);
        if (it == entry.tl_by_lp.end()) {
            auto [new_it, _] = entry.tl_by_lp.emplace(std::string(lp_sv), std::vector<CompactTlEntry>{});
            new_it->second.reserve(12);
            it = new_it;
        }
        it->second.push_back(CompactTlEntry{.lc_id = lc_id, .status = st});
    }
    sqlite3_finalize(stmt);
    entry.tl_ok = true;
    return true;
}

// Resolve missing track_tokens via primary-key index sqlite_autoindex_track_1 (~0.2 ms for 300 tracks!).
bool ensure_track_categories(CachedRoDb& entry, const std::vector<std::string>& missing_tracks) {
    if (missing_tracks.empty()) return true;
    constexpr size_t kChunk = 500;
    for (size_t start = 0; start < missing_tracks.size(); start += kChunk) {
        const size_t n = std::min(kChunk, missing_tracks.size() - start);
        std::string sql;
        sql.reserve(128 + n * 2);
        sql += "SELECT t.token, c.name FROM track AS t "
               "INNER JOIN category AS c ON c.token = t.category_token "
               "WHERE t.token IN (";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) sql.push_back(',');
            sql.push_back('?');
        }
        sql.push_back(')');
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(entry.db, sql.c_str(), static_cast<int>(sql.size()), &stmt, nullptr) != kSqliteOk || !stmt) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& b = missing_tracks[start + i];
            sqlite3_bind_blob(stmt, static_cast<int>(i + 1), b.data(), static_cast<int>(b.size()), SQLITE_STATIC);
        }
        while (true) {
            const int rc = sqlite3_step(stmt);
            if (rc == kSqliteDone) break;
            if (rc != kSqliteRow) [[unlikely]] {
                sqlite3_finalize(stmt);
                return false;
            }
            const auto* tt_p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
            const int tt_n = sqlite3_column_bytes(stmt, 0);
            const auto* cn_p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
            const int cn_n = sqlite3_column_bytes(stmt, 1);
            if (tt_p && tt_n > 0 && cn_p && cn_n > 0) {
                entry.track_to_cat[std::string(tt_p, static_cast<size_t>(tt_n))] =
                    std::string(cn_p, static_cast<size_t>(cn_n));
            }
        }
        sqlite3_finalize(stmt);
        // Mark any queried track_token absent from track/category join with empty sentinel
        for (size_t i = 0; i < n; ++i) {
            entry.track_to_cat.try_emplace(missing_tracks[start + i], std::string{});
        }
    }
    return true;
}

// Direct C++20 std::span hex encoder (zero intermediate PyBytes!)
[[nodiscard]] inline PyObject* span_to_hex_unicode(std::span<const uint8_t> raw) noexcept {
    static constexpr std::array<char, 16> kHex = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
    };
    const size_t n = raw.size();
    if (n <= 32) [[likely]] {
        std::array<char, 64> buf{};
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = raw[i];
            buf[2 * i] = kHex[b >> 4];
            buf[2 * i + 1] = kHex[b & 0x0f];
        }
        return PyUnicode_FromStringAndSize(buf.data(), static_cast<Py_ssize_t>(2 * n));
    }
    std::vector<char> buf(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = raw[i];
        buf[2 * i] = kHex[b >> 4];
        buf[2 * i + 1] = kHex[b & 0x0f];
    }
    return PyUnicode_FromStringAndSize(buf.data(), static_cast<Py_ssize_t>(2 * n));
}

[[nodiscard]] inline PyObject* get_or_cache_hex_unicode(const uint8_t* ptr, uint32_t len) noexcept {
    std::string_view sv(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
    auto it = g_hex_cache.map.find(sv);
    if (it != g_hex_cache.map.end()) [[likely]] {
        Py_INCREF(it->second);
        return it->second;
    }
    if (g_hex_cache.map.size() >= kHexCacheMax) [[unlikely]] {
        g_hex_cache.clear_with_gil();
    }
    PyObject* s = span_to_hex_unicode(std::span<const uint8_t>{ptr, static_cast<size_t>(len)});
    if (!s) return nullptr;
    auto [ins_it, inserted] = g_hex_cache.map.try_emplace(std::string(sv), s);
    if (inserted) {
        Py_INCREF(s);
    }
    return s;
}

[[nodiscard]] inline bool hex_str_to_bytes(std::string_view hex, std::string& out) noexcept {
    if ((hex.size() & 1U) != 0) return false;
    out.resize(hex.size() / 2);
    auto nib = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < out.size(); ++i) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<char>((hi << 4) | lo);
    }
    return true;
}

struct DirectBridgeStrings {
    bool ready{false};
    PyObject* s_x{nullptr};
    PyObject* s_y{nullptr};
    PyObject* s_heading{nullptr};
    PyObject* s_ux{nullptr};
    PyObject* s_uy{nullptr};
    PyObject* s_uarray{nullptr};
    PyObject* s_time_us{nullptr};
    PyObject* s_center{nullptr};
    PyObject* s_width{nullptr};
    PyObject* s_length{nullptr};
    PyObject* s_height{nullptr};
    PyObject* s_timestamp_us{nullptr};
    PyObject* s_token{nullptr};
    PyObject* s_track_id{nullptr};
    PyObject* s_track_token{nullptr};
    PyObject* s_category_name{nullptr};
    PyObject* s_initial_time_stamp{nullptr};
    PyObject* s_predictions{nullptr};
    PyObject* s_past_trajectory{nullptr};
    PyObject* s_metadata{nullptr};
    PyObject* s_instance_token{nullptr};
    PyObject* s_tracked_object_type{nullptr};
    PyObject* s_box{nullptr};
    PyObject* s_velocity{nullptr};
    PyObject* s_angular_velocity{nullptr};
    PyObject* s_pub_predictions{nullptr};
    PyObject* s_pub_past_trajectory{nullptr};
    PyObject* s_pub_velocity{nullptr};
    PyObject* s_status{nullptr};
    PyObject* s_lane_connector_id{nullptr};
    PyObject* s_timestamp{nullptr};
    PyObject* s_ucache{nullptr};
    PyObject* s_uhits{nullptr};
    PyObject* f_zero{nullptr};
    PyObject* f_nan{nullptr};
};

DirectBridgeStrings g_db_str{};

inline void ensure_db_strings() noexcept {
    if (g_db_str.ready) [[likely]] return;
    g_db_str.s_x = PyUnicode_InternFromString("x");
    g_db_str.s_y = PyUnicode_InternFromString("y");
    g_db_str.s_heading = PyUnicode_InternFromString("heading");
    g_db_str.s_ux = PyUnicode_InternFromString("_x");
    g_db_str.s_uy = PyUnicode_InternFromString("_y");
    g_db_str.s_uarray = PyUnicode_InternFromString("_array");
    g_db_str.s_time_us = PyUnicode_InternFromString("time_us");
    g_db_str.s_center = PyUnicode_InternFromString("_center");
    g_db_str.s_width = PyUnicode_InternFromString("_width");
    g_db_str.s_length = PyUnicode_InternFromString("_length");
    g_db_str.s_height = PyUnicode_InternFromString("_height");
    g_db_str.s_timestamp_us = PyUnicode_InternFromString("timestamp_us");
    g_db_str.s_token = PyUnicode_InternFromString("token");
    g_db_str.s_track_id = PyUnicode_InternFromString("track_id");
    g_db_str.s_track_token = PyUnicode_InternFromString("track_token");
    g_db_str.s_category_name = PyUnicode_InternFromString("category_name");
    g_db_str.s_initial_time_stamp = PyUnicode_InternFromString("_initial_time_stamp");
    g_db_str.s_predictions = PyUnicode_InternFromString("_predictions");
    g_db_str.s_past_trajectory = PyUnicode_InternFromString("_past_trajectory");
    g_db_str.s_metadata = PyUnicode_InternFromString("_metadata");
    g_db_str.s_instance_token = PyUnicode_InternFromString("instance_token");
    g_db_str.s_tracked_object_type = PyUnicode_InternFromString("_tracked_object_type");
    g_db_str.s_box = PyUnicode_InternFromString("_box");
    g_db_str.s_velocity = PyUnicode_InternFromString("_velocity");
    g_db_str.s_angular_velocity = PyUnicode_InternFromString("_angular_velocity");
    g_db_str.s_pub_predictions = PyUnicode_InternFromString("predictions");
    g_db_str.s_pub_past_trajectory = PyUnicode_InternFromString("past_trajectory");
    g_db_str.s_pub_velocity = PyUnicode_InternFromString("velocity");
    g_db_str.s_status = PyUnicode_InternFromString("status");
    g_db_str.s_lane_connector_id = PyUnicode_InternFromString("lane_connector_id");
    g_db_str.s_timestamp = PyUnicode_InternFromString("timestamp");
    g_db_str.s_ucache = PyUnicode_InternFromString("_cache");
    g_db_str.s_uhits = PyUnicode_InternFromString("_hits");
    g_db_str.f_zero = PyFloat_FromDouble(0.0);
    g_db_str.f_nan = PyFloat_FromDouble(std::numeric_limits<double>::quiet_NaN());
    g_db_str.ready = true;
}

struct RawColVal {
    union {
        double d;
        int64_t i;
    } u{};
    uint8_t ctype{kSqliteFloat};
};

struct RawBoxRow {
    uint32_t tt_off{0};
    uint32_t tt_len{0};
    uint32_t tok_off{0};
    uint32_t tok_len{0};
    uint32_t track_idx{0xFFFFFFFFu};
    int16_t cat_idx{-1};  // index into TrackedObjectFrameStore::cat_names (-1 = dangling FK / unresolved)
    // x(0), y(1), z(2), yaw(3), width(4), length(5), height(6), vx(7), vy(8)
    RawColVal cols[8];  // x, y, yaw, width, length, height, vx, vy (lb.z unused)
};

struct UniqueTrackEntry {
    uint32_t tt_off{0};
    uint32_t tt_len{0};
    mutable PyObject* tt_hex{nullptr};     // lazily cached owned PyUnicode ref
    mutable PyObject* cached_ow{nullptr};  // lazily cached immutable width PyFloat/PyLong
    mutable PyObject* cached_ol{nullptr};  // lazily cached immutable length PyFloat/PyLong
    mutable PyObject* cached_oh{nullptr};  // lazily cached immutable height PyFloat/PyLong
    mutable uint64_t cached_w_bits{0};
    mutable uint64_t cached_l_bits{0};
    mutable uint64_t cached_h_bits{0};
    mutable uint8_t cached_w_type{0};
    mutable uint8_t cached_l_type{0};
    mutable uint8_t cached_h_type{0};
};

struct RawFrameEntry {
    int64_t timestamp{0};
    bool has_ts{false};
    std::vector<RawBoxRow> rows;
};

struct TrackedObjectFrameStore {
    std::vector<uint8_t> arena;
    std::vector<std::string> cat_names;
    std::vector<UniqueTrackEntry> unique_tracks;
    bool has_embedded_meta{false};
    std::unordered_map<std::string, RawFrameEntry, TransparentBytesHash, TransparentBytesEq> frames;

    void clear_py_refs_with_gil() noexcept {
        const bool can_decref = Py_IsInitialized()
#if PY_VERSION_HEX >= 0x030D0000
            && !Py_IsFinalizing()
#else
            && !_Py_IsFinalizing()
#endif
            ;
        for (auto& ut : unique_tracks) {
            PyObject* refs[4] = {ut.tt_hex, ut.cached_ow, ut.cached_ol, ut.cached_oh};
            ut.tt_hex = nullptr;
            ut.cached_ow = nullptr;
            ut.cached_ol = nullptr;
            ut.cached_oh = nullptr;
            if (can_decref) {
                for (PyObject* obj : refs) {
                    if (obj != nullptr) {
                        Py_DECREF(obj);
                    }
                }
            }
        }
    }

    ~TrackedObjectFrameStore() noexcept {
        clear_py_refs_with_gil();
    }
};

static const char* kRawFrameStoreCapsuleName = "nuplan._fast.raw_frame_store";

void raw_frame_store_destructor(PyObject* cap) {
    auto* ptr = static_cast<TrackedObjectFrameStore*>(
        PyCapsule_GetPointer(cap, kRawFrameStoreCapsuleName));
    if (ptr) {
        ptr->clear_py_refs_with_gil();
        delete ptr;
    }
}

[[nodiscard]] inline RawColVal col_to_raw_val(sqlite3_stmt* stmt, int col) noexcept {
    RawColVal rv{};
    const int ctype = sqlite3_column_type(stmt, col);
    if (ctype == kSqliteFloat) [[likely]] {
        rv.ctype = kSqliteFloat;
        rv.u.d = sqlite3_column_double(stmt, col);
    } else if (ctype == kSqliteInteger) {
        rv.ctype = kSqliteInteger;
        rv.u.i = sqlite3_column_int64(stmt, col);
    } else if (ctype == kSqliteNull) {
        rv.ctype = kSqliteNull;
    } else {
        rv.ctype = kSqliteFloat;
        rv.u.d = sqlite3_column_double(stmt, col);
    }
    return rv;
}

[[nodiscard]] inline PyObject* raw_val_to_py(const RawColVal& rv) noexcept {
    if (rv.ctype == kSqliteFloat) [[likely]] {
        if (g_db_str.f_zero != nullptr && std::bit_cast<uint64_t>(rv.u.d) == 0ULL) [[unlikely]] {
            Py_INCREF(g_db_str.f_zero);
            return g_db_str.f_zero;
        }
        return PyFloat_FromDouble(rv.u.d);
    }
    if (rv.ctype == kSqliteInteger) {
        return PyLong_FromLongLong(rv.u.i);
    }
    Py_INCREF(Py_None);
    return Py_None;
}

[[nodiscard]] inline PyObject* raw_dim_cached_to_py(
    const RawColVal& rv,
    PyObject*& slot_obj,
    uint64_t& slot_bits,
    uint8_t& slot_type) noexcept {
    if (rv.ctype == kSqliteFloat) [[likely]] {
        const uint64_t bits = std::bit_cast<uint64_t>(rv.u.d);
        if (slot_obj != nullptr && slot_type == kSqliteFloat && slot_bits == bits) [[likely]] {
            Py_INCREF(slot_obj);
            return slot_obj;
        }
        PyObject* obj = raw_val_to_py(rv);
        if (obj && slot_obj == nullptr) {
            Py_INCREF(obj);
            slot_obj = obj;
            slot_bits = bits;
            slot_type = kSqliteFloat;
        }
        return obj;
    }
    if (rv.ctype == kSqliteInteger) {
        const uint64_t bits = static_cast<uint64_t>(rv.u.i);
        if (slot_obj != nullptr && slot_type == kSqliteInteger && slot_bits == bits) [[likely]] {
            Py_INCREF(slot_obj);
            return slot_obj;
        }
        PyObject* obj = raw_val_to_py(rv);
        if (obj && slot_obj == nullptr) {
            Py_INCREF(obj);
            slot_obj = obj;
            slot_bits = bits;
            slot_type = kSqliteInteger;
        }
        return obj;
    }
    return raw_val_to_py(rv);
}

// Immutable, ref-counted snapshot of slot descriptors for a (StateSE2, StateVector2D, TimePoint, Metadata)
// class tuple. Readers hold a local ScopedSlotSnapshot across Python callbacks (e.g. track_id_fn) so
// concurrent clear_sqlite_bridge_cache() or calls with different dynamic classes can NEVER mutate or
// null out descriptors in use. Trivial destructor guarantees zero Py_XDECREF outside the GIL at exit.
struct CachedSlotDescrs {
    uint64_t refcnt{1};

    PyObject* cls_se2{nullptr};
    PyObject* cls_vec2{nullptr};
    PyObject* cls_tp{nullptr};
    PyObject* cls_meta{nullptr};

    PyObject* d_se2_x{nullptr};
    PyObject* d_se2_y{nullptr};
    PyObject* d_se2_h{nullptr};
    PyObject* d_v_x{nullptr};
    PyObject* d_v_y{nullptr};
    PyObject* d_v_a{nullptr};
    PyObject* d_tp_t{nullptr};
    PyObject* d_m_ts{nullptr};
    PyObject* d_m_tok{nullptr};
    PyObject* d_m_tid{nullptr};
    PyObject* d_m_tt{nullptr};
    PyObject* d_m_cat{nullptr};

    descrsetfunc set_se2_x{nullptr};
    descrsetfunc set_se2_y{nullptr};
    descrsetfunc set_se2_h{nullptr};
    descrsetfunc set_v_x{nullptr};
    descrsetfunc set_v_y{nullptr};
    descrsetfunc set_v_a{nullptr};
    descrsetfunc set_tp_t{nullptr};
    descrsetfunc set_m_ts{nullptr};
    descrsetfunc set_m_tok{nullptr};
    descrsetfunc set_m_tid{nullptr};
    descrsetfunc set_m_tt{nullptr};
    descrsetfunc set_m_cat{nullptr};

    Py_ssize_t off_se2_x{-1};
    Py_ssize_t off_se2_y{-1};
    Py_ssize_t off_se2_h{-1};
    Py_ssize_t off_v_x{-1};
    Py_ssize_t off_v_y{-1};
    Py_ssize_t off_v_a{-1};
    Py_ssize_t off_tp_t{-1};
    bool se2_direct_slots{false};
    bool vec_direct_slots{false};
    bool meta_has_slots{false};

    ~CachedSlotDescrs() noexcept = default;
};

[[nodiscard]] static inline Py_ssize_t extract_obj_slot_offset(PyObject* d) noexcept {
#if defined(Py_T_OBJECT_EX)
    if (d != nullptr && Py_TYPE(d) == &PyMemberDescr_Type) {
        const auto* md = reinterpret_cast<const PyMemberDescrObject*>(d);
        if (md->d_member != nullptr && md->d_member->type == Py_T_OBJECT_EX &&
            md->d_member->flags == 0 && md->d_member->offset > 0) {
            return md->d_member->offset;
        }
    }
#else
    (void)d;
#endif
    return -1;
}

static inline void decref_slot_snapshot_with_gil(CachedSlotDescrs* snap) noexcept {
    if (!snap) return;
    if (--snap->refcnt != 0) return;
    // Copy out all owned PyObject* references and destroy the struct BEFORE any Py_XDECREF,
    // so arbitrary reentrancy during finalizers can never observe half-cleared state or double-decref.
    PyObject* refs[16] = {
        snap->cls_se2, snap->cls_vec2, snap->cls_tp, snap->cls_meta,
        snap->d_se2_x, snap->d_se2_y, snap->d_se2_h,
        snap->d_v_x, snap->d_v_y, snap->d_v_a, snap->d_tp_t,
        snap->d_m_ts, snap->d_m_tok, snap->d_m_tid, snap->d_m_tt, snap->d_m_cat,
    };
    delete snap;
    const bool can_decref = Py_IsInitialized()
#if PY_VERSION_HEX >= 0x030D0000
        && !Py_IsFinalizing()
#else
        && !_Py_IsFinalizing()
#endif
        ;
    if (can_decref) {
        for (PyObject* obj : refs) {
            Py_XDECREF(obj);
        }
    }
}

// Stack-only RAII guard used strictly within GIL-holding CPython API entry points.
struct ScopedSlotSnapshot {
    CachedSlotDescrs* ptr{nullptr};
    ScopedSlotSnapshot() noexcept = default;
    explicit ScopedSlotSnapshot(CachedSlotDescrs* p) noexcept : ptr(p) {}
    ScopedSlotSnapshot(const ScopedSlotSnapshot&) = delete;
    ScopedSlotSnapshot& operator=(const ScopedSlotSnapshot&) = delete;
    ScopedSlotSnapshot(ScopedSlotSnapshot&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    ScopedSlotSnapshot& operator=(ScopedSlotSnapshot&& o) noexcept {
        if (this != &o) {
            CachedSlotDescrs* old = ptr;
            ptr = o.ptr;
            o.ptr = nullptr;
            decref_slot_snapshot_with_gil(old);
        }
        return *this;
    }
    ~ScopedSlotSnapshot() noexcept {
        CachedSlotDescrs* old = ptr;
        ptr = nullptr;
        decref_slot_snapshot_with_gil(old);
    }
    explicit operator bool() const noexcept { return ptr != nullptr; }
    const CachedSlotDescrs& operator*() const noexcept { return *ptr; }
};

struct SlotCacheGlobal {
    CachedSlotDescrs* current{nullptr};

    // Trivial destructor avoids calling Py_XDECREF outside the GIL at process teardown.
    ~SlotCacheGlobal() noexcept = default;

    void release() noexcept {
        CachedSlotDescrs* old = current;
        current = nullptr;
        decref_slot_snapshot_with_gil(old);
    }

    ScopedSlotSnapshot acquire(PyObject* c_se2, PyObject* c_vec2, PyObject* c_tp, PyObject* c_meta) noexcept {
        if (current != nullptr &&
            current->cls_se2 == c_se2 &&
            current->cls_vec2 == c_vec2 &&
            current->cls_tp == c_tp &&
            current->cls_meta == c_meta) [[likely]] {
            ++current->refcnt;
            return ScopedSlotSnapshot(current);
        }

        // Build a brand-new independent snapshot so concurrent clear/calls or reentrant
        // metaclass __getattr__ never mutate any active reader's descriptors.
        ScopedSlotSnapshot fresh(new (std::nothrow) CachedSlotDescrs());
        if (!fresh) {
            PyErr_NoMemory();
            return {};
        }
        CachedSlotDescrs* s = fresh.ptr;

        auto lookup_req = [&](PyObject* cls, PyObject* attr, PyObject*& dst, descrsetfunc& setter) noexcept -> bool {
            PyObject* d = PyObject_GetAttr(cls, attr);
            if (!d) {
                return false;  // preserve original AttributeError / exception immediately
            }
            dst = d;
            setter = Py_TYPE(d)->tp_descr_set;
            if (!setter) {
                PyErr_SetString(
                    PyExc_TypeError,
                    "Expected slotted data descriptor with tp_descr_set for StateSE2/StateVector2D/TimePoint");
                return false;
            }
            return true;
        };

        if (!lookup_req(c_se2, g_db_str.s_x, s->d_se2_x, s->set_se2_x) ||
            !lookup_req(c_se2, g_db_str.s_y, s->d_se2_y, s->set_se2_y) ||
            !lookup_req(c_se2, g_db_str.s_heading, s->d_se2_h, s->set_se2_h) ||
            !lookup_req(c_vec2, g_db_str.s_ux, s->d_v_x, s->set_v_x) ||
            !lookup_req(c_vec2, g_db_str.s_uy, s->d_v_y, s->set_v_y) ||
            !lookup_req(c_vec2, g_db_str.s_uarray, s->d_v_a, s->set_v_a) ||
            !lookup_req(c_tp, g_db_str.s_time_us, s->d_tp_t, s->set_tp_t)) {
            return {};
        }
        s->off_se2_x = extract_obj_slot_offset(s->d_se2_x);
        s->off_se2_y = extract_obj_slot_offset(s->d_se2_y);
        s->off_se2_h = extract_obj_slot_offset(s->d_se2_h);
        s->off_v_x = extract_obj_slot_offset(s->d_v_x);
        s->off_v_y = extract_obj_slot_offset(s->d_v_y);
        s->off_v_a = extract_obj_slot_offset(s->d_v_a);
        s->off_tp_t = extract_obj_slot_offset(s->d_tp_t);
        s->se2_direct_slots = (s->off_se2_x > 0 && s->off_se2_y > 0 && s->off_se2_h > 0);
        s->vec_direct_slots = (s->off_v_x > 0 && s->off_v_y > 0 && s->off_v_a > 0);

        // Probe optional member_descriptor slots on a class (only accepts CPython member_descriptor,
        // never @property setters which may validate or mutate side effects).
        auto lookup_member = [&](PyObject* cls, PyObject* attr, PyObject*& dst, descrsetfunc& setter, bool& ok_slot) noexcept -> bool {
            PyObject* d = PyObject_GetAttr(cls, attr);
            if (!d) {
                if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                    PyErr_Clear();
                    ok_slot = false;
                    return true;
                }
                return false;
            }
            if (Py_TYPE(d) != &PyMemberDescr_Type || Py_TYPE(d)->tp_descr_set == nullptr) {
                Py_DECREF(d);
                ok_slot = false;
                return true;
            }
            dst = d;
            setter = Py_TYPE(d)->tp_descr_set;
            return true;
        };

        bool meta_ok = true;
        if (!lookup_member(c_meta, g_db_str.s_timestamp_us, s->d_m_ts, s->set_m_ts, meta_ok) ||
            (meta_ok && !lookup_member(c_meta, g_db_str.s_token, s->d_m_tok, s->set_m_tok, meta_ok)) ||
            (meta_ok && !lookup_member(c_meta, g_db_str.s_track_id, s->d_m_tid, s->set_m_tid, meta_ok)) ||
            (meta_ok && !lookup_member(c_meta, g_db_str.s_track_token, s->d_m_tt, s->set_m_tt, meta_ok)) ||
            (meta_ok && !lookup_member(c_meta, g_db_str.s_category_name, s->d_m_cat, s->set_m_cat, meta_ok))) {
            return {};
        }
        s->meta_has_slots = meta_ok;

        Py_INCREF(c_se2);
        Py_INCREF(c_vec2);
        Py_INCREF(c_tp);
        Py_INCREF(c_meta);
        s->cls_se2 = c_se2;
        s->cls_vec2 = c_vec2;
        s->cls_tp = c_tp;
        s->cls_meta = c_meta;

        // Publish into global cache (one ref for cache, one ref retained by `fresh`).
        ++s->refcnt;
        CachedSlotDescrs* old = current;
        current = s;
        decref_slot_snapshot_with_gil(old);
        return fresh;
    }
};

SlotCacheGlobal g_slot_cache{};

// Pure C++ bulk SQLite scan into TrackedObjectFrameStore (ZERO Python calls, ZERO track_id side effects).
// When entry != nullptr, also resolves frame timestamps & track->category indices via cached PK lookups.
bool fetch_raw_rows_into_store(
    sqlite3* db,
    CachedRoDb* entry,
    const std::vector<std::string>& tok_blobs,
    TrackedObjectFrameStore& store) {
    store.frames.reserve(tok_blobs.size() * 2 + 1);
    store.arena.reserve(tok_blobs.size() * 35 * 32);
    std::vector<const std::string*> unique_blobs;
    unique_blobs.reserve(tok_blobs.size());
    for (const auto& b : tok_blobs) {
        auto [it, inserted] = store.frames.try_emplace(b);
        if (inserted) {
            unique_blobs.push_back(&b);
            if (entry != nullptr && entry->lp_ts_ok) {
                auto lp_it = entry->lp_ts_by_token.find(b);
                if (lp_it != entry->lp_ts_by_token.end()) {
                    it->second.timestamp = lp_it->second;
                    it->second.has_ts = true;
                }
            }
        }
    }

    // Pre-setup inline unique-track dedup & category mapping when entry != nullptr (avoids 2 extra 15k-row scans!)
    std::vector<std::string> missing_tracks;
    struct LocalTrackInfo {
        uint32_t tt_off{0};
        uint32_t tt_len{0};
        uint32_t track_idx{0};
        int16_t cat_idx{-1};
    };
    std::unordered_map<std::string, LocalTrackInfo, TransparentBytesHash, TransparentBytesEq> local_tt;
    std::unordered_map<std::string, int16_t, TransparentBytesHash, TransparentBytesEq> cat_name_to_idx;
    if (entry != nullptr) {
        local_tt.reserve(512);
    }
    auto get_cat_idx = [&](const std::string& cname) -> int16_t {
        if (cname.empty()) return -1;
        auto it = cat_name_to_idx.find(cname);
        if (it != cat_name_to_idx.end()) return it->second;
        const auto idx = static_cast<int16_t>(store.cat_names.size());
        store.cat_names.push_back(cname);
        cat_name_to_idx.emplace(cname, idx);
        return idx;
    };

    constexpr size_t kChunkSize = 500;
    for (size_t start = 0; start < unique_blobs.size(); start += kChunkSize) {
        const size_t chunk_n = std::min(kChunkSize, unique_blobs.size() - start);
        std::string sql;
        sql.reserve(256 + chunk_n * 2);
        sql += "SELECT lb.track_token, lb.x, lb.y, lb.yaw, lb.width, lb.length, lb.height, "
               "lb.vx, lb.vy, lb.token, lb.lidar_pc_token "
               "FROM lidar_box AS lb WHERE lb.lidar_pc_token IN (";
        for (size_t i = 0; i < chunk_n; ++i) {
            if (i > 0) sql.push_back(',');
            sql.push_back('?');
        }
        sql.push_back(')');

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, sql.c_str(), static_cast<int>(sql.size()), &stmt, nullptr) != kSqliteOk || !stmt) {
            return false;
        }
        for (size_t i = 0; i < chunk_n; ++i) {
            const auto& b = *unique_blobs[start + i];
            sqlite3_bind_blob(stmt, static_cast<int>(i + 1), b.data(), static_cast<int>(b.size()), SQLITE_STATIC);
        }

        // Cache consecutive same-frame lidar_pc_token (SQLite index scan groups rows by lidar_pc_token!).
        std::array<char, 64> last_lp_buf{};
        int last_lp_len = -1;
        RawFrameEntry* last_frame = nullptr;

        while (true) {
            const int rc = sqlite3_step(stmt);
            if (rc == kSqliteDone) break;
            if (rc != kSqliteRow) [[unlikely]] {
                sqlite3_finalize(stmt);
                return false;
            }
            const auto* lp_ptr = static_cast<const char*>(sqlite3_column_blob(stmt, 10));
            const int lp_len = sqlite3_column_bytes(stmt, 10);
            if (!lp_ptr || lp_len <= 0) [[unlikely]] continue;

            RawFrameEntry* frame_ptr = nullptr;
            if (last_frame != nullptr && lp_len == last_lp_len &&
                std::memcmp(lp_ptr, last_lp_buf.data(), static_cast<size_t>(lp_len)) == 0) [[likely]] {
                frame_ptr = last_frame;
            } else {
                auto f_it = store.frames.find(std::string_view{lp_ptr, static_cast<size_t>(lp_len)});
                if (f_it == store.frames.end()) [[unlikely]] continue;
                frame_ptr = &f_it->second;
                if (static_cast<size_t>(lp_len) <= last_lp_buf.size()) [[likely]] {
                    std::memcpy(last_lp_buf.data(), lp_ptr, static_cast<size_t>(lp_len));
                    last_lp_len = lp_len;
                    last_frame = frame_ptr;
                } else {
                    last_frame = nullptr;
                    last_lp_len = -1;
                }
            }

            const auto* tt_ptr = static_cast<const uint8_t*>(sqlite3_column_blob(stmt, 0));
            const int tt_len = sqlite3_column_bytes(stmt, 0);
            if (!tt_ptr || tt_len <= 0) [[unlikely]] continue;

            const auto* tok_ptr = static_cast<const uint8_t*>(sqlite3_column_blob(stmt, 9));
            const int tok_len = sqlite3_column_bytes(stmt, 9);
            const uint32_t tok_sz = (tok_ptr && tok_len > 0) ? static_cast<uint32_t>(tok_len) : 0U;

            RawBoxRow row{};
            if (entry != nullptr) [[likely]] {
                const std::string_view tt_sv(reinterpret_cast<const char*>(tt_ptr), static_cast<size_t>(tt_len));
                auto lt_it = local_tt.find(tt_sv);
                if (lt_it != local_tt.end()) [[likely]] {
                    row.tt_off = lt_it->second.tt_off;
                    row.tt_len = lt_it->second.tt_len;
                    row.track_idx = lt_it->second.track_idx;
                    row.cat_idx = lt_it->second.cat_idx;
                } else {
                    const size_t cur_sz = store.arena.size();
                    if (cur_sz + static_cast<size_t>(tt_len) + static_cast<size_t>(tok_sz) >
                        static_cast<size_t>(std::numeric_limits<uint32_t>::max())) [[unlikely]] {
                        sqlite3_finalize(stmt);
                        return false;
                    }
                    const uint32_t new_off = static_cast<uint32_t>(cur_sz);
                    const uint32_t new_len = static_cast<uint32_t>(tt_len);
                    store.arena.insert(store.arena.end(), tt_ptr, tt_ptr + tt_len);
                    const uint32_t tidx = static_cast<uint32_t>(store.unique_tracks.size());
                    store.unique_tracks.push_back(UniqueTrackEntry{.tt_off = new_off, .tt_len = new_len});
                    int16_t cidx = -2;
                    auto cached = entry->track_to_cat.find(tt_sv);
                    if (cached != entry->track_to_cat.end()) {
                        cidx = get_cat_idx(cached->second);
                    } else {
                        missing_tracks.emplace_back(tt_sv);
                    }
                    local_tt.emplace(std::string(tt_sv), LocalTrackInfo{new_off, new_len, tidx, cidx});
                    row.tt_off = new_off;
                    row.tt_len = new_len;
                    row.track_idx = tidx;
                    row.cat_idx = cidx;
                }
                const size_t tok_base = store.arena.size();
                if (tok_base + static_cast<size_t>(tok_sz) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max())) [[unlikely]] {
                    sqlite3_finalize(stmt);
                    return false;
                }
                row.tok_off = static_cast<uint32_t>(tok_base);
                row.tok_len = tok_sz;
                if (tok_sz > 0) {
                    store.arena.insert(store.arena.end(), tok_ptr, tok_ptr + tok_sz);
                }
            } else {
                const size_t cur_sz = store.arena.size();
                if (cur_sz + static_cast<size_t>(tt_len) + static_cast<size_t>(tok_sz) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max())) [[unlikely]] {
                    sqlite3_finalize(stmt);
                    return false;
                }
                row.tt_off = static_cast<uint32_t>(cur_sz);
                row.tt_len = static_cast<uint32_t>(tt_len);
                store.arena.insert(store.arena.end(), tt_ptr, tt_ptr + tt_len);
                row.tok_off = static_cast<uint32_t>(store.arena.size());
                row.tok_len = tok_sz;
                if (tok_sz > 0) {
                    store.arena.insert(store.arena.end(), tok_ptr, tok_ptr + tok_sz);
                }
            }
            for (int c = 0; c < 8; ++c) {
                row.cols[c] = col_to_raw_val(stmt, c + 1);
            }
            frame_ptr->rows.push_back(row);
        }
        sqlite3_finalize(stmt);
    }

    if (entry != nullptr) {
        if (!missing_tracks.empty()) {
            if (!ensure_track_categories(*entry, missing_tracks)) {
                return false;
            }
            std::vector<int16_t> track_cat_fix(store.unique_tracks.size(), -1);
            for (auto& [sv, info] : local_tt) {
                if (info.cat_idx == -2) {
                    auto cached = entry->track_to_cat.find(sv);
                    info.cat_idx = (cached != entry->track_to_cat.end()) ? get_cat_idx(cached->second) : -1;
                }
                track_cat_fix[info.track_idx] = info.cat_idx;
            }
            for (auto& [_, f] : store.frames) {
                for (auto& r : f.rows) {
                    if (r.cat_idx == -2) {
                        r.cat_idx = track_cat_fix[r.track_idx];
                    }
                }
            }
        }
        store.has_embedded_meta = true;
    }
    return true;
}

struct CatResolved {
    PyObject* cat_name{nullptr};     // owned PyUnicode
    PyObject* tracked_type{nullptr}; // borrowed from cat_map
    bool is_agent{false};
    bool allowed{true};
    bool unknown{false};
};

// Direct C dict lookup into _IncrementalTrackIdCache._cache on cache hit (98%+ of rows),
// falling back to PyObject_CallOneArg on misses and bumping _hits once on scope exit.
struct TidCacheGuard {
    PyObject* fn{nullptr};
    PyObject* dict{nullptr};
    Py_ssize_t c_hits{0};
    explicit TidCacheGuard(PyObject* track_fn) noexcept : fn(track_fn) {
        PyObject* attr = PyObject_GetAttr(track_fn, g_db_str.s_ucache);
        if (attr != nullptr) {
            if (PyDict_CheckExact(attr)) {
                dict = attr;
            } else {
                Py_DECREF(attr);
            }
        } else {
            PyErr_Clear();
        }
    }
    ~TidCacheGuard() noexcept {
        if (dict != nullptr) {
            if (c_hits > 0 && !PyErr_Occurred()) {
                PyObject* cur_hits = PyObject_GetAttr(fn, g_db_str.s_uhits);
                if (cur_hits != nullptr && PyLong_CheckExact(cur_hits)) {
                    const long long v = PyLong_AsLongLong(cur_hits);
                    if (!PyErr_Occurred()) {
                        PyObject* new_hits = PyLong_FromLongLong(v + static_cast<long long>(c_hits));
                        if (new_hits != nullptr) {
                            PyObject_SetAttr(fn, g_db_str.s_uhits, new_hits);
                            Py_DECREF(new_hits);
                        }
                    }
                    PyErr_Clear();
                } else {
                    PyErr_Clear();
                }
                Py_XDECREF(cur_hits);
            }
            Py_DECREF(dict);
        }
    }
};

struct ScopedCatTable {
    std::vector<CatResolved> entries;
    ~ScopedCatTable() noexcept {
        for (auto& c : entries) Py_XDECREF(c.cat_name);
    }
    bool build(
        const TrackedObjectFrameStore& store,
        PyObject* cat_map,
        PyObject* allowed_cats,
        bool filter_cats) noexcept {
        entries.resize(store.cat_names.size());
        for (size_t ci = 0; ci < store.cat_names.size(); ++ci) {
            PyObject* cname = PyUnicode_FromStringAndSize(
                store.cat_names[ci].data(), static_cast<Py_ssize_t>(store.cat_names[ci].size()));
            if (!cname) {
                return false;
            }
            entries[ci].cat_name = cname;
            PyObject* info = PyDict_GetItem(cat_map, cname);  // borrowed
            if (info == nullptr) {
                entries[ci].unknown = true;
            } else {
                entries[ci].tracked_type = PyTuple_GET_ITEM(info, 0);
                entries[ci].is_agent = PyObject_IsTrue(PyTuple_GET_ITEM(info, 1)) > 0;
                if (filter_cats) {
                    const int has_cat = PySet_Contains(allowed_cats, cname);
                    if (has_cat < 0) {
                        return false;
                    }
                    entries[ci].allowed = (has_cat > 0);
                } else {
                    entries[ci].allowed = true;
                }
            }
        }
        return true;
    }
};

// Materialize one frame's RawBoxRows in exact SQLite row order.
// Always registers track_id via track_id_fn BEFORE allowed_cats filtering so global track_id
// counters remain bit-exact with upstream. Returns false on Python exception.
bool materialize_frame_rows(
    const TrackedObjectFrameStore& store,
    const std::vector<RawBoxRow>& rows,
    PyObject* ts_obj,
    const CachedSlotDescrs& sd,
    PyObject* track_to_cat,  // may be nullptr/Py_None when store.has_embedded_meta
    PyObject* cat_map,
    PyObject* allowed_cats,
    bool filter_cats,
    PyObject* track_id_fn,
    PyTypeObject* tp_agent,
    PyTypeObject* tp_static,
    PyTypeObject* tp_box,
    PyTypeObject* tp_meta,
    PyTypeObject* tp_se2,
    PyTypeObject* tp_vec2,
    PyTypeObject* tp_tp,
    std::vector<PyObject*>& out_objs,
    bool& unknown_category,
    const std::vector<CatResolved>* pre_cats = nullptr,
    TidCacheGuard* pre_tid_guard = nullptr) {
    if (rows.empty() || ts_obj == nullptr) {
        return true;
    }

    const bool use_embedded = store.has_embedded_meta && (track_to_cat == nullptr || track_to_cat == Py_None);
    ScopedCatTable local_cats;
    const std::vector<CatResolved>* cat_table_ptr = pre_cats;
    if (use_embedded && cat_table_ptr == nullptr) {
        if (!local_cats.build(store, cat_map, allowed_cats, filter_cats)) {
            return false;
        }
        cat_table_ptr = &local_cats.entries;
    }

    PyObject* tp_obj = tp_tp->tp_alloc(tp_tp, 0);
    if (!tp_obj || sd.set_tp_t(sd.d_tp_t, tp_obj, ts_obj) != 0) {
        Py_XDECREF(tp_obj);
        return false;
    }

    out_objs.reserve(rows.size());
    const uint8_t* arena_ptr = store.arena.data();

    std::unique_ptr<TidCacheGuard> local_tid_guard;
    TidCacheGuard* tid_guard_ptr = pre_tid_guard;
    if (tid_guard_ptr == nullptr) {
        local_tid_guard = std::make_unique<TidCacheGuard>(track_id_fn);
        tid_guard_ptr = local_tid_guard.get();
    }
    TidCacheGuard& tid_guard = *tid_guard_ptr;
    auto cleanup_cats = [&]() noexcept {};

    for (const RawBoxRow& r : rows) {
        const uint8_t* tt_ptr = arena_ptr + r.tt_off;
        PyObject* cat_name = nullptr;
        PyObject* tracked_type = nullptr;
        bool is_agent = false;
        bool is_allowed = true;

        if (use_embedded) [[likely]] {
            if (r.cat_idx < 0) continue;  // dangling FK excluded like INNER JOIN
            const auto& cr = (*cat_table_ptr)[static_cast<size_t>(r.cat_idx)];
            if (cr.unknown) [[unlikely]] {
                Py_DECREF(tp_obj);
                unknown_category = true;
                return true;
            }
            cat_name = cr.cat_name;
            tracked_type = cr.tracked_type;
            is_agent = cr.is_agent;
            is_allowed = cr.allowed;
        } else {
            PyObject* tt_bytes = PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(tt_ptr), static_cast<Py_ssize_t>(r.tt_len));
            if (!tt_bytes) {
                Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            cat_name = PyDict_GetItem(track_to_cat, tt_bytes);  // borrowed
            Py_DECREF(tt_bytes);
            if (cat_name == nullptr) continue;
            PyObject* info = PyDict_GetItem(cat_map, cat_name);  // borrowed
            if (info == nullptr) {
                Py_DECREF(tp_obj);
                cleanup_cats();
                unknown_category = true;
                return true;
            }
            tracked_type = PyTuple_GET_ITEM(info, 0);
            is_agent = PyObject_IsTrue(PyTuple_GET_ITEM(info, 1)) > 0;
            if (filter_cats) {
                const int has_cat = PySet_Contains(allowed_cats, cat_name);
                if (has_cat < 0) {
                    Py_DECREF(tp_obj);
                    cleanup_cats();
                    return false;
                }
                is_allowed = (has_cat > 0);
            }
        }

        // O(1) per-store cached PyUnicode hex for unique tracks (avoids repeated FNV1a + g_hex_cache lookup).
        PyObject* tt_hex = nullptr;
        if (r.track_idx < store.unique_tracks.size()) [[likely]] {
            const auto& ut = store.unique_tracks[r.track_idx];
            if (ut.tt_hex != nullptr) [[likely]] {
                tt_hex = ut.tt_hex;
                Py_INCREF(tt_hex);
            } else {
                tt_hex = get_or_cache_hex_unicode(tt_ptr, r.tt_len);
                if (!tt_hex) {
                    Py_DECREF(tp_obj);
                    cleanup_cats();
                    return false;
                }
                Py_INCREF(tt_hex);
                ut.tt_hex = tt_hex;
            }
        } else {
            tt_hex = get_or_cache_hex_unicode(tt_ptr, r.tt_len);
            if (!tt_hex) {
                Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
        }

        // Register track_id BEFORE allowed_cats check (matches upstream get_tracked_objects_at_iteration).
        PyObject* track_id = nullptr;
        if (tid_guard.dict != nullptr) [[likely]] {
            PyObject* cached_tid = PyDict_GetItem(tid_guard.dict, tt_hex);  // borrowed
            if (cached_tid != nullptr) [[likely]] {
                Py_INCREF(cached_tid);
                track_id = cached_tid;
                ++tid_guard.c_hits;
            }
        }
        if (track_id == nullptr) {
            track_id = PyObject_CallOneArg(track_id_fn, tt_hex);
            if (!track_id) {
                Py_DECREF(tt_hex);
                Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
        }

        if (!is_allowed) {
            Py_DECREF(track_id);
            Py_DECREF(tt_hex);
            continue;
        }

        // StateSE2(x, y, yaw) + per-track immutable (width, length, height) PyFloat cache
        PyObject* ox = raw_val_to_py(r.cols[0]);
        PyObject* oy = raw_val_to_py(r.cols[1]);
        PyObject* oyaw = raw_val_to_py(r.cols[2]);
        PyObject* ow = nullptr;
        PyObject* ol = nullptr;
        PyObject* oh = nullptr;
        if (r.track_idx < store.unique_tracks.size()) [[likely]] {
            const auto& ut = store.unique_tracks[r.track_idx];
            ow = raw_dim_cached_to_py(r.cols[3], ut.cached_ow, ut.cached_w_bits, ut.cached_w_type);
            ol = raw_dim_cached_to_py(r.cols[4], ut.cached_ol, ut.cached_l_bits, ut.cached_l_type);
            oh = raw_dim_cached_to_py(r.cols[5], ut.cached_oh, ut.cached_h_bits, ut.cached_h_type);
        } else {
            ow = raw_val_to_py(r.cols[3]);
            ol = raw_val_to_py(r.cols[4]);
            oh = raw_val_to_py(r.cols[5]);
        }
        if (!ox || !oy || !oyaw || !ow || !ol || !oh) {
            Py_XDECREF(ox); Py_XDECREF(oy); Py_XDECREF(oyaw);
            Py_XDECREF(ow); Py_XDECREF(ol); Py_XDECREF(oh);
            Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }

        PyObject* pose = tp_se2->tp_alloc(tp_se2, 0);
        if (!pose) {
            Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oyaw);
            Py_DECREF(ow); Py_DECREF(ol); Py_DECREF(oh);
            Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }
        if (sd.se2_direct_slots) [[likely]] {
            // Fresh tp_alloc slot memory is zero-initialized: steal refs directly with zero refcount traffic!
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose) + sd.off_se2_x) = ox;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose) + sd.off_se2_y) = oy;
            *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(pose) + sd.off_se2_h) = oyaw;
        } else {
            const int pose_ok =
                sd.set_se2_x(sd.d_se2_x, pose, ox) == 0 &&
                sd.set_se2_y(sd.d_se2_y, pose, oy) == 0 &&
                sd.set_se2_h(sd.d_se2_h, pose, oyaw) == 0;
            Py_DECREF(ox); Py_DECREF(oy); Py_DECREF(oyaw);
            if (!pose_ok) {
                Py_DECREF(pose); Py_DECREF(ow); Py_DECREF(ol); Py_DECREF(oh);
                Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
        }

        PyObject* box = tp_box->tp_alloc(tp_box, 0);
        if (!box) {
            Py_DECREF(pose); Py_DECREF(ow); Py_DECREF(ol); Py_DECREF(oh);
            Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }
        const int box_ok =
            PyObject_GenericSetAttr(box, g_db_str.s_center, pose) == 0 &&
            PyObject_GenericSetAttr(box, g_db_str.s_width, ow) == 0 &&
            PyObject_GenericSetAttr(box, g_db_str.s_length, ol) == 0 &&
            PyObject_GenericSetAttr(box, g_db_str.s_height, oh) == 0;
        Py_DECREF(pose); Py_DECREF(ow); Py_DECREF(ol); Py_DECREF(oh);
        if (!box_ok) {
            Py_DECREF(box); Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }

        const uint8_t* tok_ptr = (r.tok_len > 0) ? (arena_ptr + r.tok_off) : nullptr;
        PyObject* tok_hex = span_to_hex_unicode(std::span<const uint8_t>{tok_ptr, r.tok_len});
        if (!tok_hex) {
            Py_DECREF(box); Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }

        PyObject* meta = tp_meta->tp_alloc(tp_meta, 0);
        if (!meta) {
            Py_DECREF(tok_hex); Py_DECREF(box); Py_DECREF(track_id); Py_DECREF(tt_hex); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }
        int meta_ok = 0;
        if (sd.meta_has_slots) [[likely]] {
            meta_ok =
                sd.set_m_ts(sd.d_m_ts, meta, ts_obj) == 0 &&
                sd.set_m_tok(sd.d_m_tok, meta, tok_hex) == 0 &&
                sd.set_m_tid(sd.d_m_tid, meta, track_id) == 0 &&
                sd.set_m_tt(sd.d_m_tt, meta, tt_hex) == 0 &&
                sd.set_m_cat(sd.d_m_cat, meta, cat_name) == 0;
        } else {
            meta_ok =
                PyObject_GenericSetAttr(meta, g_db_str.s_timestamp_us, ts_obj) == 0 &&
                PyObject_GenericSetAttr(meta, g_db_str.s_token, tok_hex) == 0 &&
                PyObject_GenericSetAttr(meta, g_db_str.s_track_id, track_id) == 0 &&
                PyObject_GenericSetAttr(meta, g_db_str.s_track_token, tt_hex) == 0 &&
                PyObject_GenericSetAttr(meta, g_db_str.s_category_name, cat_name) == 0;
        }
        Py_DECREF(tok_hex);
        Py_DECREF(track_id);
        Py_DECREF(tt_hex);
        if (!meta_ok) {
            Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }

        PyObject* ovx = is_agent ? raw_val_to_py(r.cols[6]) : g_db_str.f_zero;
        PyObject* ovy = is_agent ? raw_val_to_py(r.cols[7]) : g_db_str.f_zero;
        if (is_agent && (!ovx || !ovy)) {
            Py_XDECREF(ovx); Py_XDECREF(ovy);
            Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
            cleanup_cats();
            return false;
        }
        PyObject* vec = nullptr;
        if (is_agent && ((!PyFloat_CheckExact(ovx) && !PyLong_CheckExact(ovx)) ||
                         (!PyFloat_CheckExact(ovy) && !PyLong_CheckExact(ovy)))) {
            vec = PyObject_CallFunctionObjArgs(reinterpret_cast<PyObject*>(tp_vec2), ovx, ovy, nullptr);
            Py_DECREF(ovx);
            Py_DECREF(ovy);
            if (!vec) {
                Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
        } else {
            vec = tp_vec2->tp_alloc(tp_vec2, 0);
            if (!vec) {
                if (is_agent) { Py_DECREF(ovx); Py_DECREF(ovy); }
                Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            if (sd.vec_direct_slots) [[likely]] {
                if (!is_agent) {
                    Py_INCREF(ovx);
                    Py_INCREF(ovy);
                }
                Py_INCREF(Py_None);
                *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vec) + sd.off_v_x) = ovx;
                *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vec) + sd.off_v_y) = ovy;
                *reinterpret_cast<PyObject**>(reinterpret_cast<char*>(vec) + sd.off_v_a) = Py_None;
            } else {
                const int vec_ok =
                    sd.set_v_x(sd.d_v_x, vec, ovx) == 0 &&
                    sd.set_v_y(sd.d_v_y, vec, ovy) == 0 &&
                    sd.set_v_a(sd.d_v_a, vec, Py_None) == 0;
                if (is_agent) {
                    Py_DECREF(ovx);
                    Py_DECREF(ovy);
                }
                if (!vec_ok) {
                    Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
                    cleanup_cats();
                    return false;
                }
            }
        }

        if (is_agent) {
            PyObject* preds = PyList_New(0);
            PyObject* ag = preds ? tp_agent->tp_alloc(tp_agent, 0) : nullptr;
            if (!ag) {
                Py_XDECREF(preds); Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            const int ag_ok =
                PyObject_GenericSetAttr(ag, g_db_str.s_initial_time_stamp, tp_obj) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_predictions, preds) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_past_trajectory, Py_None) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_metadata, meta) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_instance_token, Py_None) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_tracked_object_type, tracked_type) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_box, box) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_velocity, vec) == 0 &&
                PyObject_GenericSetAttr(ag, g_db_str.s_angular_velocity, g_db_str.f_nan) == 0;
            Py_DECREF(preds); Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
            if (!ag_ok) {
                Py_DECREF(ag); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            out_objs.push_back(ag);
        } else {
            PyObject* sobj = tp_static->tp_alloc(tp_static, 0);
            if (!sobj) {
                Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            const int st_ok =
                PyObject_GenericSetAttr(sobj, g_db_str.s_metadata, meta) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_instance_token, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_tracked_object_type, tracked_type) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_box, box) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_pub_predictions, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_pub_past_trajectory, Py_None) == 0 &&
                PyObject_GenericSetAttr(sobj, g_db_str.s_pub_velocity, vec) == 0;
            Py_DECREF(vec); Py_DECREF(meta); Py_DECREF(box);
            if (!st_ok) {
                Py_DECREF(sobj); Py_DECREF(tp_obj);
                cleanup_cats();
                return false;
            }
            out_objs.push_back(sobj);
        }
    }

    Py_DECREF(tp_obj);
    cleanup_cats();
    return true;
}

// Helper: sample timeline entries by 0-based offset indices from initial_token (sorted by timestamp ASC).
// Returns false if timeline/sensor unavailable or duplicate timestamps exist (caller falls back to SQLite).
bool sample_timeline_entries(
    CachedRoDb& entry,
    std::string_view initial_token_hex,
    std::string_view channel,
    PyObject* sample_indexes_seq,
    bool future,
    std::vector<const LidarPcLight*>& out_entries,
    bool& py_err) {
    py_err = false;
    out_entries.clear();
    if (!ensure_lp_timeline(entry) || entry.lp_has_dup_ts) {
        return false;
    }
    const std::string* sensor_blob = resolve_lidar_sensor_token(entry, channel);
    if (!sensor_blob) {
        return false;
    }
    std::string init_blob;
    if (!hex_str_to_bytes(initial_token_hex, init_blob)) {
        return false;
    }

    PyObject* fast_idx = PySequence_Fast(sample_indexes_seq, "sample_indexes must be a sequence");
    if (!fast_idx) {
        py_err = true;
        return false;
    }
    const Py_ssize_t n_idx = PySequence_Fast_GET_SIZE(fast_idx);
    PyObject** idx_items = PySequence_Fast_ITEMS(fast_idx);
    std::vector<int64_t> idxs;
    idxs.reserve(static_cast<size_t>(n_idx));
    for (Py_ssize_t i = 0; i < n_idx; ++i) {
        const long long v = PyLong_AsLongLong(idx_items[i]);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(fast_idx);
            py_err = true;
            return false;
        }
        if (v >= 0) {
            idxs.push_back(static_cast<int64_t>(v));
        }
    }
    Py_DECREF(fast_idx);

    if (idxs.empty()) {
        return true;
    }
    auto init_it = entry.lp_by_token.find(init_blob);
    if (init_it == entry.lp_by_token.end()) {
        return true;
    }
    auto vec_it = entry.lp_by_lidar.find(*sensor_blob);
    if (vec_it == entry.lp_by_lidar.end() || vec_it->second.empty()) {
        return true;
    }
    const auto& vec = vec_it->second;
    const int64_t init_ts = init_it->second.timestamp;

    std::sort(idxs.begin(), idxs.end());
    idxs.erase(std::unique(idxs.begin(), idxs.end()), idxs.end());

    if (future) {
        auto lb = std::lower_bound(
            vec.begin(), vec.end(), init_ts,
            [](const LidarPcLight& e, int64_t t) noexcept { return e.timestamp < t; });
        const size_t base = static_cast<size_t>(lb - vec.begin());
        for (int64_t k : idxs) {
            const size_t pos = base + static_cast<size_t>(k);
            if (pos < vec.size()) {
                out_entries.push_back(&vec[pos]);
            }
        }
    } else {
        auto ub = std::upper_bound(
            vec.begin(), vec.end(), init_ts,
            [](int64_t t, const LidarPcLight& e) noexcept { return t < e.timestamp; });
        const size_t count = static_cast<size_t>(ub - vec.begin());
        // Iterate k descending so (count - 1 - k) is strictly ascending -> ascending timestamp!
        for (auto rit = idxs.rbegin(); rit != idxs.rend(); ++rit) {
            const size_t k = static_cast<size_t>(*rit);
            if (k < count) {
                out_entries.push_back(&vec[count - 1 - k]);
            }
        }
    }
    return true;
}

struct EgoPoseRaw {
    RawColVal cols[10];  // x, y, qw, qx, qy, qz, vx, vy, ax, ay
};

bool fetch_ego_poses_by_tokens(
    sqlite3* db,
    const std::vector<std::string>& ep_tokens,
    std::unordered_map<std::string, EgoPoseRaw, TransparentBytesHash, TransparentBytesEq>& out_map) {
    out_map.clear();
    if (ep_tokens.empty()) return true;
    std::vector<const std::string*> uniq;
    uniq.reserve(ep_tokens.size());
    out_map.reserve(ep_tokens.size() * 2 + 1);
    std::unordered_map<std::string_view, bool, TransparentBytesHash, TransparentBytesEq> seen;
    seen.reserve(ep_tokens.size() * 2 + 1);
    for (const auto& t : ep_tokens) {
        if (!t.empty() && seen.emplace(t, true).second) {
            uniq.push_back(&t);
        }
    }
    constexpr size_t kChunk = 500;
    for (size_t start = 0; start < uniq.size(); start += kChunk) {
        const size_t n = std::min(kChunk, uniq.size() - start);
        std::string sql;
        sql.reserve(256 + n * 2);
        sql += "SELECT token, x, y, qw, qx, qy, qz, vx, vy, acceleration_x, acceleration_y "
               "FROM ego_pose WHERE token IN (";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) sql.push_back(',');
            sql.push_back('?');
        }
        sql.push_back(')');
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, sql.c_str(), static_cast<int>(sql.size()), &stmt, nullptr) != kSqliteOk || !stmt) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& b = *uniq[start + i];
            sqlite3_bind_blob(stmt, static_cast<int>(i + 1), b.data(), static_cast<int>(b.size()), SQLITE_STATIC);
        }
        while (true) {
            const int rc = sqlite3_step(stmt);
            if (rc == kSqliteDone) break;
            if (rc != kSqliteRow) [[unlikely]] {
                sqlite3_finalize(stmt);
                return false;
            }
            const auto* p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
            const int len = sqlite3_column_bytes(stmt, 0);
            if (!p || len <= 0) continue;
            EgoPoseRaw row{};
            for (int c = 0; c < 10; ++c) {
                row.cols[c] = col_to_raw_val(stmt, c + 1);
            }
            out_map.emplace(std::string(p, static_cast<size_t>(len)), row);
        }
        sqlite3_finalize(stmt);
    }
    return true;
}

}  // namespace

bool sqlite_bridge_available() noexcept {
    return true;
}

const char* sqlite_bridge_version() noexcept {
    return sqlite3_libversion();
}

void clear_sqlite_bridge_cache() noexcept {
    tl_db_pool.clear();
    g_hex_cache.clear_with_gil();
    g_slot_cache.release();
}

PyObject* fetch_raw_tracked_objects_store_raw(
    const char* log_file,
    PyObject* tokens_seq) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry) {
        Py_RETURN_NONE;
    }
    if (!ensure_lp_timestamps(*entry)) {
        Py_RETURN_NONE;
    }

    PyObject* fast_tokens = PySequence_Fast(tokens_seq, "tokens must be a sequence");
    if (!fast_tokens) return nullptr;
    const Py_ssize_t n_toks = PySequence_Fast_GET_SIZE(fast_tokens);
    PyObject** tok_items = PySequence_Fast_ITEMS(fast_tokens);

    auto store = std::make_unique<TrackedObjectFrameStore>();
    std::vector<std::string> tok_blobs;
    tok_blobs.reserve(static_cast<size_t>(n_toks));
    std::unordered_map<std::string, bool, TransparentBytesHash, TransparentBytesEq> seen;
    seen.reserve(static_cast<size_t>(n_toks) * 2 + 1);

    for (Py_ssize_t i = 0; i < n_toks; ++i) {
        Py_ssize_t slen = 0;
        const char* sdata = PyUnicode_AsUTF8AndSize(tok_items[i], &slen);
        if (!sdata) {
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        std::string blob;
        if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
            PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        if (seen.emplace(blob, true).second) {
            tok_blobs.push_back(std::move(blob));
        }
    }
    Py_DECREF(fast_tokens);

    if (!tok_blobs.empty()) {
        if (!fetch_raw_rows_into_store(entry->db, entry, tok_blobs, *store)) {
            Py_RETURN_NONE;
        }
    } else {
        store->has_embedded_meta = true;
    }

    TrackedObjectFrameStore* raw_ptr = store.release();
    PyObject* cap = PyCapsule_New(raw_ptr, kRawFrameStoreCapsuleName, raw_frame_store_destructor);
    if (!cap) {
        delete raw_ptr;
        return nullptr;
    }
    return cap;
}

PyObject* materialize_tracked_objects_from_store_raw(
    PyObject* store_cap,
    PyObject* tok_hex_obj,
    PyObject* track_to_cat,
    PyObject* lp_to_ts,
    PyObject* cat_map,
    PyObject* allowed_cats,
    PyObject* /*hex_cache*/,
    PyObject* track_id_fn,
    PyObject* cls_agent,
    PyObject* cls_static,
    PyObject* cls_box,
    PyObject* cls_meta,
    PyObject* cls_se2,
    PyObject* cls_vec2,
    PyObject* cls_tp,
    int return_tuple) {
    ensure_db_strings();

    auto* store = static_cast<TrackedObjectFrameStore*>(
        PyCapsule_GetPointer(store_cap, kRawFrameStoreCapsuleName));
    if (!store) {
        return nullptr;
    }
    const bool has_py_t2c = (track_to_cat != nullptr && track_to_cat != Py_None);
    const bool has_py_lp2ts = (lp_to_ts != nullptr && lp_to_ts != Py_None);
    if ((has_py_t2c && !PyDict_Check(track_to_cat)) ||
        (has_py_lp2ts && !PyDict_Check(lp_to_ts)) ||
        (!has_py_t2c && !store->has_embedded_meta) ||
        !PyDict_Check(cat_map) ||
        !PyType_Check(cls_agent) || !PyType_Check(cls_static) || !PyType_Check(cls_box) ||
        !PyType_Check(cls_meta) || !PyType_Check(cls_se2) || !PyType_Check(cls_vec2) || !PyType_Check(cls_tp)) {
        PyErr_SetString(PyExc_TypeError, "Invalid types passed to materialize_tracked_objects_from_store_c");
        return nullptr;
    }
    const bool filter_cats = (allowed_cats != nullptr && allowed_cats != Py_None);
    if (filter_cats && !PyAnySet_Check(allowed_cats)) {
        PyErr_SetString(PyExc_TypeError, "allowed_cats must be a set/frozenset or None");
        return nullptr;
    }

    Py_ssize_t slen = 0;
    const char* sdata = PyUnicode_AsUTF8AndSize(tok_hex_obj, &slen);
    if (!sdata) return nullptr;
    std::string tok_blob;
    if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, tok_blob)) {
        PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
        return nullptr;
    }

    auto f_it = store->frames.find(tok_blob);
    if (f_it == store->frames.end()) {
        // Token was never fetched into this RawFrameStore; return None so caller falls back cleanly.
        Py_RETURN_NONE;
    }

    PyObject* ts_obj = nullptr;
    bool ts_owned = false;
    if (has_py_lp2ts) {
        PyObject* b_key = PyBytes_FromStringAndSize(tok_blob.data(), static_cast<Py_ssize_t>(tok_blob.size()));
        if (!b_key) return nullptr;
        ts_obj = PyDict_GetItem(lp_to_ts, b_key);  // borrowed
        Py_DECREF(b_key);
    } else if (f_it->second.has_ts) {
        ts_obj = PyLong_FromLongLong(f_it->second.timestamp);
        if (!ts_obj) return nullptr;
        ts_owned = true;
    }

    if (ts_obj == nullptr || f_it->second.rows.empty()) {
        if (ts_owned) Py_XDECREF(ts_obj);
        return return_tuple ? PyTuple_New(0) : PyList_New(0);
    }

    ScopedSlotSnapshot sd = g_slot_cache.acquire(cls_se2, cls_vec2, cls_tp, cls_meta);
    if (!sd) {
        if (ts_owned) Py_DECREF(ts_obj);
        return nullptr;
    }

    std::vector<PyObject*> objs;
    bool unknown_category = false;
    const bool ok = materialize_frame_rows(
        *store,
        f_it->second.rows,
        ts_obj,
        *sd,
        has_py_t2c ? track_to_cat : nullptr,
        cat_map,
        allowed_cats,
        filter_cats,
        track_id_fn,
        reinterpret_cast<PyTypeObject*>(cls_agent),
        reinterpret_cast<PyTypeObject*>(cls_static),
        reinterpret_cast<PyTypeObject*>(cls_box),
        reinterpret_cast<PyTypeObject*>(cls_meta),
        reinterpret_cast<PyTypeObject*>(cls_se2),
        reinterpret_cast<PyTypeObject*>(cls_vec2),
        reinterpret_cast<PyTypeObject*>(cls_tp),
        objs,
        unknown_category);
    if (ts_owned) Py_DECREF(ts_obj);

    if (!ok) {
        for (PyObject* o : objs) Py_DECREF(o);
        return nullptr;
    }
    if (unknown_category) {
        for (PyObject* o : objs) Py_DECREF(o);
        Py_RETURN_NONE;
    }

    const Py_ssize_t m = static_cast<Py_ssize_t>(objs.size());
    if (return_tuple) {
        PyObject* tup = PyTuple_New(m);
        if (!tup) {
            for (PyObject* o : objs) Py_DECREF(o);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < m; ++i) {
            PyTuple_SET_ITEM(tup, i, objs[static_cast<size_t>(i)]);
        }
        return tup;
    }
    PyObject* lst = PyList_New(m);
    if (!lst) {
        for (PyObject* o : objs) Py_DECREF(o);
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < m; ++i) {
        PyList_SET_ITEM(lst, i, objs[static_cast<size_t>(i)]);
    }
    return lst;
}

PyObject* fetch_parsed_tracked_objects_direct_raw(
    const char* log_file,
    PyObject* tokens_seq,
    PyObject* track_to_cat,
    PyObject* lp_to_ts,
    PyObject* /*filter_cat_toks*/,
    PyObject* cat_map,
    PyObject* allowed_cats,
    PyObject* /*hex_cache*/,
    PyObject* track_id_fn,
    PyObject* cls_agent,
    PyObject* cls_static,
    PyObject* cls_box,
    PyObject* cls_meta,
    PyObject* cls_se2,
    PyObject* cls_vec2,
    PyObject* cls_tp) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry) {
        Py_RETURN_NONE;
    }
    ensure_db_strings();

    const bool has_py_t2c = (track_to_cat != nullptr && track_to_cat != Py_None);
    const bool has_py_lp2ts = (lp_to_ts != nullptr && lp_to_ts != Py_None);
    if ((has_py_t2c && !PyDict_Check(track_to_cat)) ||
        (has_py_lp2ts && !PyDict_Check(lp_to_ts)) ||
        !PyDict_Check(cat_map) ||
        !PyType_Check(cls_agent) || !PyType_Check(cls_static) || !PyType_Check(cls_box) ||
        !PyType_Check(cls_meta) || !PyType_Check(cls_se2) || !PyType_Check(cls_vec2) || !PyType_Check(cls_tp)) {
        PyErr_SetString(PyExc_TypeError, "Invalid types passed to fetch_parsed_tracked_objects_direct_c");
        return nullptr;
    }
    const bool filter_cats = (allowed_cats != nullptr && allowed_cats != Py_None);
    if (filter_cats && !PyAnySet_Check(allowed_cats)) {
        PyErr_SetString(PyExc_TypeError, "allowed_cats must be a set/frozenset or None");
        return nullptr;
    }
    if (!has_py_lp2ts && !ensure_lp_timestamps(*entry)) {
        Py_RETURN_NONE;
    }

    PyObject* fast_tokens = PySequence_Fast(tokens_seq, "tokens must be a sequence");
    if (!fast_tokens) return nullptr;
    const Py_ssize_t n_toks = PySequence_Fast_GET_SIZE(fast_tokens);
    PyObject** tok_items = PySequence_Fast_ITEMS(fast_tokens);

    if (n_toks == 0) {
        Py_DECREF(fast_tokens);
        return PyDict_New();
    }

    struct UniqueFrame {
        std::string blob;
        PyObject* ts_obj{nullptr};
        bool ts_owned{false};
    };
    std::vector<UniqueFrame> unique_frames;
    unique_frames.reserve(static_cast<size_t>(n_toks));
    std::vector<std::string> query_blobs;
    query_blobs.reserve(static_cast<size_t>(n_toks));
    std::unordered_map<std::string, size_t, TransparentBytesHash, TransparentBytesEq> blob_to_idx;
    blob_to_idx.reserve(static_cast<size_t>(n_toks) * 2 + 1);
    std::vector<std::pair<PyObject*, size_t>> tok_bindings;
    tok_bindings.reserve(static_cast<size_t>(n_toks));

    auto cleanup_ts = [&]() noexcept {
        for (auto& uf : unique_frames) {
            if (uf.ts_owned) Py_XDECREF(uf.ts_obj);
        }
    };

    for (Py_ssize_t i = 0; i < n_toks; ++i) {
        PyObject* t_str = tok_items[i];
        Py_ssize_t slen = 0;
        const char* sdata = PyUnicode_AsUTF8AndSize(t_str, &slen);
        if (!sdata) {
            cleanup_ts();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        std::string blob;
        if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
            PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
            cleanup_ts();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        auto existing = blob_to_idx.find(blob);
        if (existing != blob_to_idx.end()) {
            tok_bindings.emplace_back(t_str, existing->second);
            continue;
        }
        PyObject* ts_obj = nullptr;
        bool ts_owned = false;
        if (has_py_lp2ts) {
            PyObject* b_key = PyBytes_FromStringAndSize(blob.data(), static_cast<Py_ssize_t>(blob.size()));
            if (!b_key) {
                cleanup_ts();
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            ts_obj = PyDict_GetItem(lp_to_ts, b_key);  // borrowed
            Py_DECREF(b_key);
        } else {
            auto lp_it = entry->lp_ts_by_token.find(blob);
            if (lp_it != entry->lp_ts_by_token.end()) {
                ts_obj = PyLong_FromLongLong(lp_it->second);
                if (!ts_obj) {
                    cleanup_ts();
                    Py_DECREF(fast_tokens);
                    return nullptr;
                }
                ts_owned = true;
            }
        }
        const size_t idx = unique_frames.size();
        blob_to_idx.emplace(blob, idx);
        tok_bindings.emplace_back(t_str, idx);
        if (ts_obj != nullptr) {
            query_blobs.push_back(blob);
        }
        unique_frames.push_back(UniqueFrame{.blob = std::move(blob), .ts_obj = ts_obj, .ts_owned = ts_owned});
    }

    TrackedObjectFrameStore store{};
    if (!query_blobs.empty()) {
        if (!fetch_raw_rows_into_store(entry->db, has_py_t2c ? nullptr : entry, query_blobs, store)) {
            cleanup_ts();
            Py_DECREF(fast_tokens);
            Py_RETURN_NONE;
        }
    }

    ScopedSlotSnapshot sd = g_slot_cache.acquire(cls_se2, cls_vec2, cls_tp, cls_meta);
    if (!sd) {
        cleanup_ts();
        Py_DECREF(fast_tokens);
        return nullptr;
    }

    std::vector<PyObject*> frame_tuples(unique_frames.size(), nullptr);
    auto cleanup_tuples = [&]() noexcept {
        for (PyObject* t : frame_tuples) Py_XDECREF(t);
        cleanup_ts();
    };

    // Hoist category table, track_id cache guard, and scratch vector ONCE across all frames!
    ScopedCatTable batch_cats;
    const std::vector<CatResolved>* batch_cats_ptr = nullptr;
    if (store.has_embedded_meta && !has_py_t2c) {
        if (!batch_cats.build(store, cat_map, allowed_cats, filter_cats)) {
            cleanup_tuples();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        batch_cats_ptr = &batch_cats.entries;
    }
    TidCacheGuard batch_tid_guard(track_id_fn);
    std::vector<PyObject*> objs;
    objs.reserve(128);

    // Pause cyclic GC across bulk non-cyclic DAG object construction (prevents O(N^2) mid-batch
    // Gen-0/1/2 sweeps scanning existing heap objects; all created objects remain GC-tracked & refcounted).
    struct ScopedBulkGcPause {
        bool was_enabled{false};
        ScopedBulkGcPause() noexcept {
#if PY_VERSION_HEX >= 0x030A0000
            was_enabled = (PyGC_IsEnabled() != 0);
            if (was_enabled) {
                (void)PyGC_Disable();
            }
#endif
        }
        ~ScopedBulkGcPause() noexcept {
#if PY_VERSION_HEX >= 0x030A0000
            if (was_enabled) {
                (void)PyGC_Enable();
            }
#endif
        }
    };
    ScopedBulkGcPause bulk_gc_pause;

    // Materialize strictly in tokens_seq order (NOT SQLite index order!)
    for (size_t bi = 0; bi < unique_frames.size(); ++bi) {
        const auto& uf = unique_frames[bi];
        auto f_it = store.frames.find(uf.blob);
        if (uf.ts_obj == nullptr || f_it == store.frames.end() || f_it->second.rows.empty()) {
            frame_tuples[bi] = PyTuple_New(0);
            if (!frame_tuples[bi]) {
                cleanup_tuples();
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            continue;
        }
        objs.clear();
        bool unknown_category = false;
        const bool ok = materialize_frame_rows(
            store,
            f_it->second.rows,
            uf.ts_obj,
            *sd,
            has_py_t2c ? track_to_cat : nullptr,
            cat_map,
            allowed_cats,
            filter_cats,
            track_id_fn,
            reinterpret_cast<PyTypeObject*>(cls_agent),
            reinterpret_cast<PyTypeObject*>(cls_static),
            reinterpret_cast<PyTypeObject*>(cls_box),
            reinterpret_cast<PyTypeObject*>(cls_meta),
            reinterpret_cast<PyTypeObject*>(cls_se2),
            reinterpret_cast<PyTypeObject*>(cls_vec2),
            reinterpret_cast<PyTypeObject*>(cls_tp),
            objs,
            unknown_category,
            batch_cats_ptr,
            &batch_tid_guard);
        if (!ok) {
            for (PyObject* o : objs) Py_DECREF(o);
            cleanup_tuples();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        if (unknown_category) {
            for (PyObject* o : objs) Py_DECREF(o);
            cleanup_tuples();
            Py_DECREF(fast_tokens);
            Py_RETURN_NONE;
        }
        const Py_ssize_t m = static_cast<Py_ssize_t>(objs.size());
        PyObject* tup = PyTuple_New(m);
        if (!tup) {
            for (PyObject* o : objs) Py_DECREF(o);
            cleanup_tuples();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        for (Py_ssize_t i = 0; i < m; ++i) {
            PyTuple_SET_ITEM(tup, i, objs[static_cast<size_t>(i)]);
        }
        frame_tuples[bi] = tup;
    }

    PyObject* res_dict = PyDict_New();
    if (!res_dict) {
        cleanup_tuples();
        Py_DECREF(fast_tokens);
        return nullptr;
    }
    for (const auto& [tok_hex, bi] : tok_bindings) {
        if (PyDict_SetItem(res_dict, tok_hex, frame_tuples[bi]) != 0) {
            Py_DECREF(res_dict);
            cleanup_tuples();
            Py_DECREF(fast_tokens);
            return nullptr;
        }
    }
    cleanup_tuples();
    Py_DECREF(fast_tokens);
    return res_dict;
}

PyObject* fetch_traffic_light_status_raw(
    const char* log_file,
    PyObject* tokens_seq,
    PyObject* cls_tl,
    PyObject* status_tuple) {
    ensure_db_strings();
    if (!PyType_Check(cls_tl) || !PyTuple_Check(status_tuple) || PyTuple_GET_SIZE(status_tuple) != 4) {
        PyErr_SetString(PyExc_TypeError, "Invalid arguments to fetch_traffic_light_status_c");
        return nullptr;
    }
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry || !ensure_lp_timestamps(*entry)) {
        Py_RETURN_NONE;
    }

    PyObject* fast_tokens = PySequence_Fast(tokens_seq, "tokens must be a sequence");
    if (!fast_tokens) return nullptr;
    const Py_ssize_t n_toks = PySequence_Fast_GET_SIZE(fast_tokens);
    PyObject** tok_items = PySequence_Fast_ITEMS(fast_tokens);

    PyObject* res_dict = PyDict_New();
    if (!res_dict) {
        Py_DECREF(fast_tokens);
        return nullptr;
    }
    auto* tp_tl = reinterpret_cast<PyTypeObject*>(cls_tl);
    PyObject* st_objs[4] = {
        PyTuple_GET_ITEM(status_tuple, 0),
        PyTuple_GET_ITEM(status_tuple, 1),
        PyTuple_GET_ITEM(status_tuple, 2),
        PyTuple_GET_ITEM(status_tuple, 3),
    };

    // Direct filtered single-pass scan for the first 2 queries on a DB: avoids allocating
    // 60k+ std::string/std::vector entries across 600k rows when a worker only visits 1-2 scenarios from a DB.
    if (!entry->tl_loaded && entry->tl_direct_scans < 2 && n_toks > 0) {
        struct TlReq {
            std::vector<PyObject*> tok_strs;
            std::string blob;
            int64_t ts;
            bool has_ts;
            std::vector<CompactTlEntry> rows;
        };
        std::vector<TlReq> reqs;
        reqs.reserve(static_cast<size_t>(n_toks));
        std::unordered_map<std::string_view, size_t, TransparentBytesHash, TransparentBytesEq> target_map;
        target_map.reserve(static_cast<size_t>(n_toks) * 2 + 1);
        for (Py_ssize_t i = 0; i < n_toks; ++i) {
            PyObject* t_str = tok_items[i];
            Py_ssize_t slen = 0;
            const char* sdata = PyUnicode_AsUTF8AndSize(t_str, &slen);
            if (!sdata) {
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            std::string blob;
            if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
                PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            auto existing_it = target_map.find(blob);
            if (existing_it != target_map.end()) {
                reqs[existing_it->second].tok_strs.push_back(t_str);
                continue;
            }
            auto lp_it = entry->lp_ts_by_token.find(blob);
            const size_t ridx = reqs.size();
            reqs.push_back(TlReq{
                .tok_strs = {t_str},
                .blob = std::move(blob),
                .ts = (lp_it != entry->lp_ts_by_token.end()) ? lp_it->second : 0,
                .has_ts = (lp_it != entry->lp_ts_by_token.end()),
                .rows = {},
            });
            target_map.emplace(reqs.back().blob, ridx);
        }
        // Rebuild string_view keys in case reqs vector reallocated (safe since reserved, double-check)
        bool scan_ok = false;
        if (entry->mmap_db.is_open()) {
            const auto* tl_tbl = entry->mmap_db.find_table("traffic_light_status");
            if (tl_tbl && !tl_tbl->has_defaults_or_generated) {
                const int c_lp = tl_tbl->find_col("lidar_pc_token");
                const int c_st = tl_tbl->find_col("status");
                const int c_lc = tl_tbl->find_col("lane_connector_id");
                if (c_lp >= 0 && c_st >= 0 && c_lc >= 0) {
                    const int max_c = std::max({c_lp, c_st, c_lc});
                    bool bad_lc = false;
                    const bool ok = entry->mmap_db.scan_table(
                        tl_tbl->rootpage,
                        [&](int64_t /*rid*/, const SqliteCellVal* cols, int ncols) -> bool {
                            if (ncols <= max_c) return true;
                            if (cols[c_lp].kind != SqliteCellVal::Kind::Blob || cols[c_lp].len == 0) return true;
                            auto it = target_map.find(std::string_view{
                                reinterpret_cast<const char*>(cols[c_lp].ptr), cols[c_lp].len});
                            if (it == target_map.end()) [[likely]] return true;
                            auto& req = reqs[it->second];
                            if (!req.has_ts) return true;
                            if (cols[c_lc].kind != SqliteCellVal::Kind::Int) [[unlikely]] {
                                bad_lc = true;
                                return false;
                            }
                            uint8_t st = 3;
                            if (cols[c_st].kind == SqliteCellVal::Kind::Text && cols[c_st].ptr) [[likely]] {
                                const auto* s_p = reinterpret_cast<const char*>(cols[c_st].ptr);
                                const uint32_t s_n = cols[c_st].len;
                                if (s_n == 5 && std::memcmp(s_p, "green", 5) == 0) st = 0;
                                else if (s_n == 6 && std::memcmp(s_p, "yellow", 6) == 0) st = 1;
                                else if (s_n == 3 && std::memcmp(s_p, "red", 3) == 0) st = 2;
                            }
                            req.rows.push_back(CompactTlEntry{.lc_id = cols[c_lc].i, .status = st});
                            return true;
                        },
                        max_c);
                    if (ok && !bad_lc) {
                        scan_ok = true;
                    } else {
                        for (auto& r : reqs) r.rows.clear();
                    }
                }
            }
        }
        if (!scan_ok) {
            const char* sql = "SELECT lidar_pc_token, status, lane_connector_id FROM traffic_light_status";
            sqlite3_stmt* stmt = nullptr;
            if (sqlite3_prepare_v2(entry->db, sql, -1, &stmt, nullptr) == kSqliteOk && stmt) {
                scan_ok = true;
                while (true) {
                    const int rc = sqlite3_step(stmt);
                    if (rc == kSqliteDone) break;
                    if (rc != kSqliteRow) [[unlikely]] {
                        scan_ok = false;
                        break;
                    }
                    const auto* lp_p = static_cast<const char*>(sqlite3_column_blob(stmt, 0));
                    const int lp_n = sqlite3_column_bytes(stmt, 0);
                    if (!lp_p || lp_n <= 0) continue;
                    auto it = target_map.find(std::string_view{lp_p, static_cast<size_t>(lp_n)});
                    if (it == target_map.end()) [[likely]] continue;
                    auto& req = reqs[it->second];
                    if (!req.has_ts) continue;
                    if (sqlite3_column_type(stmt, 2) != kSqliteInteger) [[unlikely]] {
                        scan_ok = false;
                        break;
                    }
                    const int64_t lc_id = sqlite3_column_int64(stmt, 2);
                    uint8_t st = 3;
                    if (sqlite3_column_type(stmt, 1) == kSqliteText) [[likely]] {
                        const auto* s_p = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
                        const int s_n = sqlite3_column_bytes(stmt, 1);
                        if (s_p) {
                            if (s_n == 5 && std::memcmp(s_p, "green", 5) == 0) st = 0;
                            else if (s_n == 6 && std::memcmp(s_p, "yellow", 6) == 0) st = 1;
                            else if (s_n == 3 && std::memcmp(s_p, "red", 3) == 0) st = 2;
                        }
                    }
                    req.rows.push_back(CompactTlEntry{.lc_id = lc_id, .status = st});
                }
                sqlite3_finalize(stmt);
            }
        }
        if (!scan_ok) {
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            Py_RETURN_NONE;
        }
        ++entry->tl_direct_scans;
        for (const auto& req : reqs) {
            if (!req.has_ts || req.rows.empty()) {
                PyObject* empty_tup = PyTuple_New(0);
                if (!empty_tup) {
                    Py_DECREF(res_dict);
                    Py_DECREF(fast_tokens);
                    return nullptr;
                }
                for (PyObject* t_str : req.tok_strs) {
                    if (PyDict_SetItem(res_dict, t_str, empty_tup) != 0) {
                        Py_DECREF(empty_tup);
                        Py_DECREF(res_dict);
                        Py_DECREF(fast_tokens);
                        return nullptr;
                    }
                }
                Py_DECREF(empty_tup);
                continue;
            }
            PyObject* ts_obj = PyLong_FromLongLong(req.ts);
            PyObject* tup = ts_obj ? PyTuple_New(static_cast<Py_ssize_t>(req.rows.size())) : nullptr;
            if (!tup) {
                Py_XDECREF(ts_obj);
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            for (size_t j = 0; j < req.rows.size(); ++j) {
                PyObject* d = tp_tl->tp_alloc(tp_tl, 0);
                PyObject* lc_obj = d ? PyLong_FromLongLong(req.rows[j].lc_id) : nullptr;
                if (!lc_obj) {
                    Py_XDECREF(d);
                    Py_DECREF(tup);
                    Py_DECREF(ts_obj);
                    Py_DECREF(res_dict);
                    Py_DECREF(fast_tokens);
                    return nullptr;
                }
                const int ok =
                    PyObject_GenericSetAttr(d, g_db_str.s_status, st_objs[req.rows[j].status & 3U]) == 0 &&
                    PyObject_GenericSetAttr(d, g_db_str.s_lane_connector_id, lc_obj) == 0 &&
                    PyObject_GenericSetAttr(d, g_db_str.s_timestamp, ts_obj) == 0;
                Py_DECREF(lc_obj);
                if (!ok) {
                    Py_DECREF(d);
                    Py_DECREF(tup);
                    Py_DECREF(ts_obj);
                    Py_DECREF(res_dict);
                    Py_DECREF(fast_tokens);
                    return nullptr;
                }
                PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(j), d);
            }
            Py_DECREF(ts_obj);
            for (PyObject* t_str : req.tok_strs) {
                if (PyDict_SetItem(res_dict, t_str, tup) != 0) {
                    Py_DECREF(tup);
                    Py_DECREF(res_dict);
                    Py_DECREF(fast_tokens);
                    return nullptr;
                }
            }
            Py_DECREF(tup);
        }
        Py_DECREF(fast_tokens);
        return res_dict;
    }

    if (!ensure_tl_index(*entry)) {
        Py_DECREF(res_dict);
        Py_DECREF(fast_tokens);
        Py_RETURN_NONE;
    }

    for (Py_ssize_t i = 0; i < n_toks; ++i) {
        PyObject* t_str = tok_items[i];
        if (PyDict_GetItem(res_dict, t_str) != nullptr) {
            continue;
        }
        Py_ssize_t slen = 0;
        const char* sdata = PyUnicode_AsUTF8AndSize(t_str, &slen);
        if (!sdata) {
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        std::string blob;
        if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
            PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        auto lp_it = entry->lp_ts_by_token.find(blob);
        auto tl_it = (lp_it != entry->lp_ts_by_token.end()) ? entry->tl_by_lp.find(blob) : entry->tl_by_lp.end();
        if (lp_it == entry->lp_ts_by_token.end() || tl_it == entry->tl_by_lp.end() || tl_it->second.empty()) {
            PyObject* empty_tup = PyTuple_New(0);
            if (!empty_tup || PyDict_SetItem(res_dict, t_str, empty_tup) != 0) {
                Py_XDECREF(empty_tup);
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            Py_DECREF(empty_tup);
            continue;
        }
        const auto& rows = tl_it->second;
        PyObject* ts_obj = PyLong_FromLongLong(lp_it->second);
        PyObject* tup = ts_obj ? PyTuple_New(static_cast<Py_ssize_t>(rows.size())) : nullptr;
        if (!tup) {
            Py_XDECREF(ts_obj);
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        for (size_t j = 0; j < rows.size(); ++j) {
            PyObject* d = tp_tl->tp_alloc(tp_tl, 0);
            PyObject* lc_obj = d ? PyLong_FromLongLong(rows[j].lc_id) : nullptr;
            if (!lc_obj) {
                Py_XDECREF(d);
                Py_DECREF(tup);
                Py_DECREF(ts_obj);
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            const int ok =
                PyObject_GenericSetAttr(d, g_db_str.s_status, st_objs[rows[j].status & 3U]) == 0 &&
                PyObject_GenericSetAttr(d, g_db_str.s_lane_connector_id, lc_obj) == 0 &&
                PyObject_GenericSetAttr(d, g_db_str.s_timestamp, ts_obj) == 0;
            Py_DECREF(lc_obj);
            if (!ok) {
                Py_DECREF(d);
                Py_DECREF(tup);
                Py_DECREF(ts_obj);
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, static_cast<Py_ssize_t>(j), d);
        }
        Py_DECREF(ts_obj);
        if (PyDict_SetItem(res_dict, t_str, tup) != 0) {
            Py_DECREF(tup);
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        Py_DECREF(tup);
    }
    Py_DECREF(fast_tokens);
    return res_dict;
}

PyObject* fetch_timestamps_raw(
    const char* log_file,
    PyObject* tokens_seq) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry || !ensure_lp_timestamps(*entry)) {
        Py_RETURN_NONE;
    }
    PyObject* fast_tokens = PySequence_Fast(tokens_seq, "tokens must be a sequence");
    if (!fast_tokens) return nullptr;
    const Py_ssize_t n_toks = PySequence_Fast_GET_SIZE(fast_tokens);
    PyObject** tok_items = PySequence_Fast_ITEMS(fast_tokens);

    PyObject* res_dict = PyDict_New();
    if (!res_dict) {
        Py_DECREF(fast_tokens);
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < n_toks; ++i) {
        PyObject* t_str = tok_items[i];
        Py_ssize_t slen = 0;
        const char* sdata = PyUnicode_AsUTF8AndSize(t_str, &slen);
        if (!sdata) {
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        std::string blob;
        if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
            PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
            Py_DECREF(res_dict);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        auto it = entry->lp_ts_by_token.find(blob);
        if (it != entry->lp_ts_by_token.end()) {
            PyObject* ts = PyLong_FromLongLong(it->second);
            if (!ts || PyDict_SetItem(res_dict, t_str, ts) != 0) {
                Py_XDECREF(ts);
                Py_DECREF(res_dict);
                Py_DECREF(fast_tokens);
                return nullptr;
            }
            Py_DECREF(ts);
        }
    }
    Py_DECREF(fast_tokens);
    return res_dict;
}

PyObject* fetch_ego_states_rows_raw(
    const char* log_file,
    PyObject* tokens_seq) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry || !ensure_lp_timeline(*entry)) {
        Py_RETURN_NONE;
    }
    PyObject* fast_tokens = PySequence_Fast(tokens_seq, "tokens must be a sequence");
    if (!fast_tokens) return nullptr;
    const Py_ssize_t n_toks = PySequence_Fast_GET_SIZE(fast_tokens);
    PyObject** tok_items = PySequence_Fast_ITEMS(fast_tokens);

    struct ReqItem {
        PyObject* tok_str;
        std::string ep_tok;
        int64_t ts;
    };
    std::vector<ReqItem> reqs;
    reqs.reserve(static_cast<size_t>(n_toks));
    std::vector<std::string> ep_toks;
    ep_toks.reserve(static_cast<size_t>(n_toks));
    std::unordered_map<std::string, bool, TransparentBytesHash, TransparentBytesEq> seen;
    seen.reserve(static_cast<size_t>(n_toks) * 2 + 1);

    for (Py_ssize_t i = 0; i < n_toks; ++i) {
        PyObject* t_str = tok_items[i];
        Py_ssize_t slen = 0;
        const char* sdata = PyUnicode_AsUTF8AndSize(t_str, &slen);
        if (!sdata) {
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        std::string blob;
        if (!hex_str_to_bytes(std::string_view{sdata, static_cast<size_t>(slen)}, blob)) {
            PyErr_SetString(PyExc_ValueError, "Invalid lidar_pc hex token");
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        if (!seen.emplace(blob, true).second) continue;
        auto it = entry->lp_by_token.find(blob);
        if (it != entry->lp_by_token.end() && !it->second.ego_pose_token.empty()) {
            ep_toks.push_back(it->second.ego_pose_token);
            reqs.push_back(ReqItem{.tok_str = t_str, .ep_tok = it->second.ego_pose_token, .ts = it->second.timestamp});
        }
    }

    std::unordered_map<std::string, EgoPoseRaw, TransparentBytesHash, TransparentBytesEq> ep_map;
    if (!fetch_ego_poses_by_tokens(entry->db, ep_toks, ep_map)) {
        Py_DECREF(fast_tokens);
        Py_RETURN_NONE;
    }

    PyObject* out = PyList_New(0);
    if (!out) {
        Py_DECREF(fast_tokens);
        return nullptr;
    }
    for (const auto& req : reqs) {
        auto ep_it = ep_map.find(req.ep_tok);
        if (ep_it == ep_map.end()) continue;
        const auto& ep = ep_it->second;
        PyObject* tup = PyTuple_New(12);
        if (!tup) {
            Py_DECREF(out);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        Py_INCREF(req.tok_str);
        PyTuple_SET_ITEM(tup, 0, req.tok_str);
        bool ok = true;
        // (tok_hex, x, y, qw, qx, qy, qz, ts, vx, vy, ax, ay)
        for (int c = 0; c < 6 && ok; ++c) {
            PyObject* v = raw_val_to_py(ep.cols[c]);
            if (!v) ok = false;
            else PyTuple_SET_ITEM(tup, c + 1, v);
        }
        if (ok) {
            PyObject* ts_obj = PyLong_FromLongLong(req.ts);
            if (!ts_obj) ok = false;
            else PyTuple_SET_ITEM(tup, 7, ts_obj);
        }
        for (int c = 6; c < 10 && ok; ++c) {
            PyObject* v = raw_val_to_py(ep.cols[c]);
            if (!v) ok = false;
            else PyTuple_SET_ITEM(tup, c + 2, v);
        }
        if (!ok || PyList_Append(out, tup) != 0) {
            Py_DECREF(tup);
            Py_DECREF(out);
            Py_DECREF(fast_tokens);
            return nullptr;
        }
        Py_DECREF(tup);
    }
    Py_DECREF(fast_tokens);
    return out;
}

PyObject* sample_lidarpc_tokens_in_window_raw(
    const char* log_file,
    const char* channel,
    int64_t start_ts,
    int64_t end_ts,
    int64_t subsample_interval) {
    if (subsample_interval <= 0) {
        Py_RETURN_NONE;
    }
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry || !ensure_lp_timeline(*entry) || entry->lp_has_dup_ts) {
        Py_RETURN_NONE;
    }
    const std::string* sensor_blob = resolve_lidar_sensor_token(*entry, std::string_view(channel));
    if (!sensor_blob) {
        Py_RETURN_NONE;
    }
    auto vec_it = entry->lp_by_lidar.find(*sensor_blob);
    if (vec_it == entry->lp_by_lidar.end() || vec_it->second.empty()) {
        return PyList_New(0);
    }
    const auto& vec = vec_it->second;
    auto lb = std::lower_bound(
        vec.begin(), vec.end(), start_ts,
        [](const LidarPcLight& e, int64_t t) noexcept { return e.timestamp < t; });
    auto ub = std::upper_bound(
        lb, vec.end(), end_ts,
        [](int64_t t, const LidarPcLight& e) noexcept { return t < e.timestamp; });
    const size_t lo = static_cast<size_t>(lb - vec.begin());
    const size_t hi = static_cast<size_t>(ub - vec.begin());
    if (lo >= hi) {
        return PyList_New(0);
    }
    const size_t step = static_cast<size_t>(subsample_interval);
    const size_t count = (hi - lo + step - 1) / step;
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(count));
    if (!out) return nullptr;
    size_t idx = 0;
    for (size_t pos = lo; pos < hi; pos += step, ++idx) {
        const auto& tok = vec[pos].token;
        PyObject* s = span_to_hex_unicode(
            std::span<const uint8_t>{reinterpret_cast<const uint8_t*>(tok.data()), tok.size()});
        if (!s) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(idx), s);
    }
    return out;
}

PyObject* sample_lidarpcs_rows_raw(
    const char* log_file,
    const char* initial_token_hex,
    const char* channel,
    PyObject* sample_indexes_seq,
    int future) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry) {
        Py_RETURN_NONE;
    }
    std::vector<const LidarPcLight*> picked;
    bool py_err = false;
    if (!sample_timeline_entries(
            *entry, std::string_view(initial_token_hex), std::string_view(channel),
            sample_indexes_seq, future != 0, picked, py_err)) {
        if (py_err) return nullptr;
        Py_RETURN_NONE;
    }
    if (picked.empty()) {
        return PyList_New(0);
    }

    struct LpFullRow {
        std::string next_tok;
        std::string prev_tok;
        std::string ep_tok;
        std::string lid_tok;
        std::string scene_tok;
        std::string filename;
        bool has_filename{false};
        int64_t ts{0};
    };
    std::unordered_map<std::string, LpFullRow, TransparentBytesHash, TransparentBytesEq> row_map;
    row_map.reserve(picked.size() * 2 + 1);

    constexpr size_t kChunk = 500;
    for (size_t start = 0; start < picked.size(); start += kChunk) {
        const size_t n = std::min(kChunk, picked.size() - start);
        std::string sql;
        sql.reserve(256 + n * 2);
        sql += "SELECT token, next_token, prev_token, ego_pose_token, lidar_token, scene_token, filename, timestamp "
               "FROM lidar_pc WHERE token IN (";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) sql.push_back(',');
            sql.push_back('?');
        }
        sql.push_back(')');
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(entry->db, sql.c_str(), static_cast<int>(sql.size()), &stmt, nullptr) != kSqliteOk || !stmt) {
            Py_RETURN_NONE;
        }
        for (size_t i = 0; i < n; ++i) {
            const auto& b = picked[start + i]->token;
            sqlite3_bind_blob(stmt, static_cast<int>(i + 1), b.data(), static_cast<int>(b.size()), SQLITE_STATIC);
        }
        while (true) {
            const int rc = sqlite3_step(stmt);
            if (rc == kSqliteDone) break;
            if (rc != kSqliteRow) [[unlikely]] {
                sqlite3_finalize(stmt);
                Py_RETURN_NONE;
            }
            // Fall back to Python if any required blob column is NULL (matches upstream LidarPc.from_db_row).
            for (int c = 0; c < 6; ++c) {
                if (sqlite3_column_type(stmt, c) != kSqliteBlob) {
                    sqlite3_finalize(stmt);
                    Py_RETURN_NONE;
                }
            }
            auto col_str = [&](int c) {
                const auto* p = static_cast<const char*>(sqlite3_column_blob(stmt, c));
                const int len = sqlite3_column_bytes(stmt, c);
                return std::string(p, static_cast<size_t>(len));
            };
            std::string tok = col_str(0);
            LpFullRow r{};
            r.next_tok = col_str(1);
            r.prev_tok = col_str(2);
            r.ep_tok = col_str(3);
            r.lid_tok = col_str(4);
            r.scene_tok = col_str(5);
            if (sqlite3_column_type(stmt, 6) == kSqliteText) {
                const auto* fp = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 6));
                const int fn = sqlite3_column_bytes(stmt, 6);
                r.has_filename = true;
                if (fp && fn > 0) r.filename.assign(fp, static_cast<size_t>(fn));
            }
            r.ts = sqlite3_column_int64(stmt, 7);
            row_map.emplace(std::move(tok), std::move(r));
        }
        sqlite3_finalize(stmt);
    }

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    auto mk_hex = [](const std::string& b) noexcept -> PyObject* {
        return span_to_hex_unicode(
            std::span<const uint8_t>{reinterpret_cast<const uint8_t*>(b.data()), b.size()});
    };
    for (const LidarPcLight* e : picked) {
        auto it = row_map.find(e->token);
        if (it == row_map.end()) continue;
        const auto& r = it->second;
        PyObject* tup = PyTuple_New(8);
        if (!tup) {
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* v0 = mk_hex(e->token);
        PyObject* v1 = mk_hex(r.next_tok);
        PyObject* v2 = mk_hex(r.prev_tok);
        PyObject* v3 = mk_hex(r.ep_tok);
        PyObject* v4 = mk_hex(r.lid_tok);
        PyObject* v5 = mk_hex(r.scene_tok);
        PyObject* v6 = r.has_filename
            ? PyUnicode_FromStringAndSize(r.filename.data(), static_cast<Py_ssize_t>(r.filename.size()))
            : (Py_INCREF(Py_None), Py_None);
        PyObject* v7 = PyLong_FromLongLong(r.ts);
        if (!v0 || !v1 || !v2 || !v3 || !v4 || !v5 || !v6 || !v7) {
            Py_XDECREF(v0); Py_XDECREF(v1); Py_XDECREF(v2); Py_XDECREF(v3);
            Py_XDECREF(v4); Py_XDECREF(v5); Py_XDECREF(v6); Py_XDECREF(v7);
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, v0);
        PyTuple_SET_ITEM(tup, 1, v1);
        PyTuple_SET_ITEM(tup, 2, v2);
        PyTuple_SET_ITEM(tup, 3, v3);
        PyTuple_SET_ITEM(tup, 4, v4);
        PyTuple_SET_ITEM(tup, 5, v5);
        PyTuple_SET_ITEM(tup, 6, v6);
        PyTuple_SET_ITEM(tup, 7, v7);
        if (PyList_Append(out, tup) != 0) {
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        Py_DECREF(tup);
    }
    return out;
}

PyObject* sample_ego_states_rows_raw(
    const char* log_file,
    const char* initial_token_hex,
    const char* channel,
    PyObject* sample_indexes_seq,
    int future) {
    CachedRoDb* entry = get_ro_db_entry(log_file);
    if (!entry) {
        Py_RETURN_NONE;
    }
    std::vector<const LidarPcLight*> picked;
    bool py_err = false;
    if (!sample_timeline_entries(
            *entry, std::string_view(initial_token_hex), std::string_view(channel),
            sample_indexes_seq, future != 0, picked, py_err)) {
        if (py_err) return nullptr;
        Py_RETURN_NONE;
    }
    if (picked.empty()) {
        return PyList_New(0);
    }

    std::vector<std::string> ep_toks;
    ep_toks.reserve(picked.size());
    for (const LidarPcLight* e : picked) {
        if (!e->ego_pose_token.empty()) {
            ep_toks.push_back(e->ego_pose_token);
        }
    }
    std::unordered_map<std::string, EgoPoseRaw, TransparentBytesHash, TransparentBytesEq> ep_map;
    if (!fetch_ego_poses_by_tokens(entry->db, ep_toks, ep_map)) {
        Py_RETURN_NONE;
    }

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (const LidarPcLight* e : picked) {
        auto ep_it = ep_map.find(e->ego_pose_token);
        if (ep_it == ep_map.end()) continue;
        const auto& ep = ep_it->second;
        PyObject* tup = PyTuple_New(11);
        if (!tup) {
            Py_DECREF(out);
            return nullptr;
        }
        bool ok = true;
        // (x, y, qw, qx, qy, qz, ts, vx, vy, ax, ay)
        for (int c = 0; c < 6 && ok; ++c) {
            PyObject* v = raw_val_to_py(ep.cols[c]);
            if (!v) ok = false;
            else PyTuple_SET_ITEM(tup, c, v);
        }
        if (ok) {
            PyObject* ts_obj = PyLong_FromLongLong(e->timestamp);
            if (!ts_obj) ok = false;
            else PyTuple_SET_ITEM(tup, 6, ts_obj);
        }
        for (int c = 6; c < 10 && ok; ++c) {
            PyObject* v = raw_val_to_py(ep.cols[c]);
            if (!v) ok = false;
            else PyTuple_SET_ITEM(tup, c + 1, v);
        }
        if (!ok || PyList_Append(out, tup) != 0) {
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        Py_DECREF(tup);
    }
    return out;
}

namespace {

struct ScenarioDiscoveryFilter {
    bool has_filter_tokens{false};
    std::vector<std::string> filter_tokens_unique;
    std::vector<std::pair<Token16, uint32_t>> filter_tokens_tok16;
    bool has_filter_types{false};
    std::unordered_set<std::string, TransparentBytesHash, TransparentBytesEq> filter_types;
    std::vector<std::string> sorted_filter_types;
    bool has_filter_map_names{false};
    std::unordered_set<std::string, TransparentBytesHash, TransparentBytesEq> filter_map_names;
    bool include_invalid_mission_goals{true};
    bool include_cameras{false};
};

struct DiscoveredScenarioRow {
    std::string token_bytes;
    bool has_timestamp{false};
    int64_t timestamp{0};
    bool has_map_name{false};
    std::string map_name;
    int32_t map_pool_idx{-1};
    bool has_scenario_type{false};
    std::string scenario_type;
    int32_t filter_type_idx{-1};
};

struct MapVersionVal {
    bool has_value{false};
    std::string value;
};

struct SceneGoalVal {
    bool has_goal{false};
    std::string goal_token;
};

struct CandidateLpRow {
    std::string token;
    bool has_timestamp{false};
    int64_t timestamp{0};
    MapVersionVal map_ver{};
    std::string scene_token;
    bool has_ego_pose_token{false};
    std::string ego_pose_token;
};

[[nodiscard]] bool parse_discovery_filter(
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    bool include_invalid_mission_goals,
    bool include_cameras,
    ScenarioDiscoveryFilter& out) {
    out = ScenarioDiscoveryFilter{};
    out.include_invalid_mission_goals = include_invalid_mission_goals;
    out.include_cameras = include_cameras;

    if (filter_tokens_bytes_seq != nullptr && filter_tokens_bytes_seq != Py_None) {
        out.has_filter_tokens = true;
        PyObject* fast = PySequence_Fast(filter_tokens_bytes_seq, "filter_tokens must be a sequence");
        if (!fast) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        PyObject** items = PySequence_Fast_ITEMS(fast);
        std::unordered_set<std::string, TransparentBytesHash, TransparentBytesEq> seen;
        seen.reserve(static_cast<size_t>(n));
        out.filter_tokens_unique.reserve(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            Py_buffer view{};
            if (PyObject_GetBuffer(items[i], &view, PyBUF_SIMPLE) != 0) {
                Py_DECREF(fast);
                return false;
            }
            std::string tok(static_cast<const char*>(view.buf), static_cast<size_t>(view.len));
            PyBuffer_Release(&view);
            if (seen.insert(tok).second) {
                out.filter_tokens_unique.push_back(std::move(tok));
            }
        }
        Py_DECREF(fast);
        // Sort ascending by raw BLOB bytes so SQLite PRIMARY KEY probes walk the B-tree sequentially.
        std::sort(out.filter_tokens_unique.begin(), out.filter_tokens_unique.end());
        bool all_tok16 = !out.filter_tokens_unique.empty();
        out.filter_tokens_tok16.reserve(out.filter_tokens_unique.size());
        for (uint32_t i = 0; i < out.filter_tokens_unique.size(); ++i) {
            Token16 t16{};
            if (!Token16::try_from_blob(
                    out.filter_tokens_unique[i].data(),
                    static_cast<uint32_t>(out.filter_tokens_unique[i].size()),
                    t16)) {
                all_tok16 = false;
                break;
            }
            out.filter_tokens_tok16.emplace_back(t16, i);
        }
        if (!all_tok16) {
            out.filter_tokens_tok16.clear();
        }
    }

    if (filter_types_seq != nullptr && filter_types_seq != Py_None) {
        out.has_filter_types = true;
        PyObject* fast = PySequence_Fast(filter_types_seq, "filter_types must be a sequence");
        if (!fast) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        PyObject** items = PySequence_Fast_ITEMS(fast);
        out.filter_types.reserve(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyUnicode_Check(items[i])) {
                Py_DECREF(fast);
                PyErr_SetString(PyExc_TypeError, "filter_types elements must be str");
                return false;
            }
            Py_ssize_t len = 0;
            const char* s = PyUnicode_AsUTF8AndSize(items[i], &len);
            if (!s) {
                Py_DECREF(fast);
                return false;
            }
            out.filter_types.emplace(s, static_cast<size_t>(len));
        }
        Py_DECREF(fast);
        out.sorted_filter_types.assign(out.filter_types.begin(), out.filter_types.end());
        std::sort(out.sorted_filter_types.begin(), out.sorted_filter_types.end());
    }

    if (filter_map_names_seq != nullptr && filter_map_names_seq != Py_None) {
        out.has_filter_map_names = true;
        PyObject* fast = PySequence_Fast(filter_map_names_seq, "filter_map_names must be a sequence");
        if (!fast) return false;
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
        PyObject** items = PySequence_Fast_ITEMS(fast);
        out.filter_map_names.reserve(static_cast<size_t>(n));
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyUnicode_Check(items[i])) {
                Py_DECREF(fast);
                PyErr_SetString(PyExc_TypeError, "filter_map_names elements must be str");
                return false;
            }
            Py_ssize_t len = 0;
            const char* s = PyUnicode_AsUTF8AndSize(items[i], &len);
            if (!s) {
                Py_DECREF(fast);
                return false;
            }
            out.filter_map_names.emplace(s, static_cast<size_t>(len));
        }
        Py_DECREF(fast);
    }
    return true;
}

[[nodiscard]] bool validate_discovery_schema(sqlite3* db, const ScenarioDiscoveryFilter& flt) noexcept {
    // Validate that the file is a valid SQLite DB and every table/column referenced by
    // get_scenarios_from_db SQL exists without executing any table scans (~10 us in-memory prepare).
    std::string sql =
        "SELECT lp.token, lp.timestamp, l.map_version, st.type "
        "FROM lidar_pc AS lp "
        "LEFT OUTER JOIN scenario_tag AS st ON lp.token = st.lidar_pc_token "
        "INNER JOIN lidar AS ld ON ld.token = lp.lidar_token "
        "INNER JOIN log AS l ON ld.log_token = l.token "
        "INNER JOIN scene AS s ON lp.scene_token = s.token ";
    if (flt.include_cameras) {
        sql += "INNER JOIN image AS img ON img.ego_pose_token = lp.ego_pose_token ";
    }
    if (!flt.include_invalid_mission_goals) {
        sql += "INNER JOIN ego_pose AS ep ON s.goal_ego_pose_token = ep.token ";
    }
    sql += "WHERE s.name IS NULL AND 0";
    sqlite3_stmt* stmt = nullptr;
    const int rc = sqlite3_prepare_v2(db, sql.c_str(), static_cast<int>(sql.size()), &stmt, nullptr);
    if (stmt) sqlite3_finalize(stmt);
    return rc == kSqliteOk;
}

// Zero-copy mmap SQLite3 B-tree discovery fast path (~15-30x faster across 1,349 DBs!).
// Strictly validates every required table & column in sqlite_master before any early exit,
// and falls back transparently to sqlite3_step on any non-standard schema/sidecar/edge case.
[[nodiscard]] bool discover_scenarios_single_db_mmap(
    const char* db_path,
    const ScenarioDiscoveryFilter& flt,
    std::vector<DiscoveredScenarioRow>& out_rows,
    std::vector<std::string>& out_map_pool) {
    out_rows.clear();
    out_map_pool.clear();
    MmapSqliteDb mdb;
    if (!mdb.open(db_path, /*skip_sidecar_check=*/false, /*use_pread=*/true)) {
        return false;
    }

    const auto* t_lp = mdb.find_table("lidar_pc");
    const auto* t_st = mdb.find_table("scenario_tag");
    const auto* t_ld = mdb.find_table("lidar");
    const auto* t_log = mdb.find_table("log");
    const auto* t_sc = mdb.find_table("scene");
    const auto* t_ep = flt.include_invalid_mission_goals ? nullptr : mdb.find_table("ego_pose");
    const auto* t_img = flt.include_cameras ? mdb.find_table("image") : nullptr;
    if (!t_lp || !t_st || !t_ld || !t_log || !t_sc ||
        (!flt.include_invalid_mission_goals && !t_ep) || (flt.include_cameras && !t_img)) {
        return false;
    }
    if (t_lp->has_defaults_or_generated || t_st->has_defaults_or_generated ||
        t_ld->has_defaults_or_generated || t_log->has_defaults_or_generated ||
        t_sc->has_defaults_or_generated || (t_ep && t_ep->has_defaults_or_generated) ||
        (t_img && t_img->has_defaults_or_generated)) {
        return false;
    }

    const int lp_tok = t_lp->find_col("token");
    const int lp_ts = t_lp->find_col("timestamp");
    const int lp_lid = t_lp->find_col("lidar_token");
    const int lp_sc = t_lp->find_col("scene_token");
    const int lp_ep = t_lp->find_col("ego_pose_token");
    const int st_lp = t_st->find_col("lidar_pc_token");
    const int st_ty = t_st->find_col("type");
    const int ld_tok = t_ld->find_col("token");
    const int ld_log = t_ld->find_col("log_token");
    const int log_tok = t_log->find_col("token");
    const int log_mv = t_log->find_col("map_version");
    const int sc_tok = t_sc->find_col("token");
    const int sc_name = t_sc->find_col("name");
    const int sc_goal = t_sc->find_col("goal_ego_pose_token");
    const int ep_tok = t_ep ? t_ep->find_col("token") : 0;
    const int img_ep = t_img ? t_img->find_col("ego_pose_token") : 0;
    if (lp_tok < 0 || lp_ts < 0 || lp_lid < 0 || lp_sc < 0 || lp_ep < 0 ||
        st_lp < 0 || st_ty < 0 || ld_tok < 0 || ld_log < 0 ||
        log_tok < 0 || log_mv < 0 || sc_tok < 0 || sc_name < 0 || sc_goal < 0 ||
        (t_ep && ep_tok < 0) || (t_img && img_ep < 0)) {
        return false;
    }

    // Indexes needed for PK probes (if absent, fall back cleanly to sqlite3_step).
    const uint32_t lp_pk_idx = mdb.find_single_col_index_root("lidar_pc", "token", /*accept_autoindex_1=*/true);
    const uint32_t ep_pk_idx =
        t_ep ? mdb.find_single_col_index_root("ego_pose", "token", /*accept_autoindex_1=*/true) : 0;
    if ((flt.has_filter_tokens || flt.has_filter_types) && lp_pk_idx == 0) return false;
    if (t_ep && ep_pk_idx == 0) return false;

    // 1. Load log table (typically 1 row)
    std::unordered_map<std::string, MapVersionVal, TransparentBytesHash, TransparentBytesEq> log_to_map;
    {
        const int max_c = std::max(log_tok, log_mv);
        bool ok = mdb.scan_table(
            t_log->rootpage,
            [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols <= max_c) return true;
                if (cols[log_tok].kind != SqliteCellVal::Kind::Blob || cols[log_tok].len == 0) return true;
                MapVersionVal mv{};
                if (cols[log_mv].kind != SqliteCellVal::Kind::Null) {
                    if (cols[log_mv].kind != SqliteCellVal::Kind::Text) return false;
                    mv.has_value = true;
                    mv.value.assign(cols[log_mv].sv());
                }
                if (flt.has_filter_map_names) {
                    if (!mv.has_value ||
                        flt.filter_map_names.find(std::string_view(mv.value)) == flt.filter_map_names.end()) {
                        return true;
                    }
                }
                log_to_map.emplace(std::string(cols[log_tok].sv()), std::move(mv));
                return true;
            },
            max_c);
        if (!ok) return false;
        if (log_to_map.empty()) return true;
    }

    // 2. Load lidar table (typically 1 row)
    std::unordered_map<std::string, MapVersionVal, TransparentBytesHash, TransparentBytesEq> lidar_to_map;
    {
        const int max_c = std::max(ld_tok, ld_log);
        bool ok = mdb.scan_table(
            t_ld->rootpage,
            [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols <= max_c) return true;
                if (cols[ld_tok].kind != SqliteCellVal::Kind::Blob || cols[ld_tok].len == 0 ||
                    cols[ld_log].kind != SqliteCellVal::Kind::Blob || cols[ld_log].len == 0) {
                    return true;
                }
                auto it = log_to_map.find(cols[ld_log].sv());
                if (it != log_to_map.end()) {
                    lidar_to_map.emplace(std::string(cols[ld_tok].sv()), it->second);
                }
                return true;
            },
            max_c);
        if (!ok) return false;
        if (lidar_to_map.empty()) return true;
    }

    // 3. Helper: load valid_scenes (ORDER BY name ASC, 0-based [2, cnt - 2))
    std::unordered_map<std::string, SceneGoalVal, TransparentBytesHash, TransparentBytesEq> valid_scenes;
    auto load_valid_scenes = [&]() -> int {
        struct RawSc {
            bool has_name{false};
            std::string name;
            std::string tok;
            SceneGoalVal gv;
        };
        std::vector<RawSc> ordered;
        const int max_c = std::max({sc_tok, sc_name, sc_goal});
        bool non_text_name = false;
        const bool ok = mdb.scan_table(
            t_sc->rootpage,
            [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols <= max_c) return true;
                RawSc r{};
                if (cols[sc_name].kind == SqliteCellVal::Kind::Text) {
                    r.has_name = true;
                    r.name.assign(cols[sc_name].sv());
                } else if (cols[sc_name].kind != SqliteCellVal::Kind::Null) {
                    non_text_name = true;
                    return false;
                }
                if (cols[sc_tok].kind == SqliteCellVal::Kind::Blob && cols[sc_tok].len > 0) {
                    r.tok.assign(cols[sc_tok].sv());
                }
                if (cols[sc_goal].kind == SqliteCellVal::Kind::Blob && cols[sc_goal].len > 0) {
                    r.gv.has_goal = true;
                    r.gv.goal_token.assign(cols[sc_goal].sv());
                }
                ordered.push_back(std::move(r));
                return true;
            },
            max_c);
        if (!ok || non_text_name) return -1;
        std::stable_sort(ordered.begin(), ordered.end(), [](const RawSc& a, const RawSc& b) noexcept {
            if (a.has_name != b.has_name) return !a.has_name;  // NULL sorts first in SQLite ASC
            return a.name < b.name;
        });
        const size_t cnt = ordered.size();
        if (cnt < 5) return 0;
        valid_scenes.reserve(cnt - 4);
        for (size_t idx = 2; idx + 2 < cnt; ++idx) {
            if (!ordered[idx].tok.empty()) {
                valid_scenes.emplace(std::move(ordered[idx].tok), std::move(ordered[idx].gv));
            }
        }
        return valid_scenes.empty() ? 0 : 1;
    };

    std::unordered_map<std::string, bool, TransparentBytesHash, TransparentBytesEq> scene_goal_ok;
    auto is_scene_goal_valid = [&](std::string_view scene_tok, const SceneGoalVal& gv, bool& ok_out) -> bool {
        if (flt.include_invalid_mission_goals) return true;
        auto cit = scene_goal_ok.find(scene_tok);
        if (cit != scene_goal_ok.end()) return cit->second;
        bool valid = false;
        if (gv.has_goal) {
            const bool ok = mdb.lookup_index_blob(ep_pk_idx, gv.goal_token, [&](int64_t) noexcept -> bool {
                valid = true;
                return false;  // LIMIT 1
            });
            if (!ok) {
                ok_out = false;
                return false;
            }
        }
        scene_goal_ok.emplace(std::string(scene_tok), valid);
        return valid;
    };

    std::unordered_set<std::string, TransparentBytesHash, TransparentBytesEq> img_ego_poses;
    auto load_image_ego_poses = [&]() -> bool {
        if (!flt.include_cameras) return true;
        return mdb.scan_table(
            t_img->rootpage,
            [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols <= img_ep) return true;
                if (cols[img_ep].kind == SqliteCellVal::Kind::Blob && cols[img_ep].len > 0) {
                    img_ego_poses.emplace(cols[img_ep].sv());
                }
                return true;
            },
            img_ep);
    };

    const int lp_max_c = std::max({lp_tok, lp_ts, lp_lid, lp_sc, lp_ep});
    auto probe_lp_by_token = [&](std::string_view tok, CandidateLpRow& row, bool& found) -> bool {
        found = false;
        bool idx_found = false;
        int64_t rid = 0;
        if (!mdb.lookup_index_blob(lp_pk_idx, tok, [&](int64_t r) noexcept -> bool {
                rid = r;
                idx_found = true;
                return false;
            })) {
            return false;
        }
        if (!idx_found) return true;
        bool row_found = false;
        bool bad_type = false;
        if (!mdb.lookup_table_rowid(
                t_lp->rootpage,
                rid,
                row_found,
                [&](int64_t, const SqliteCellVal* cols, int ncols) {
                    if (ncols <= lp_max_c) return;
                    if (cols[lp_lid].kind != SqliteCellVal::Kind::Blob || cols[lp_lid].len == 0 ||
                        cols[lp_sc].kind != SqliteCellVal::Kind::Blob || cols[lp_sc].len == 0) {
                        return;
                    }
                    auto lit = lidar_to_map.find(cols[lp_lid].sv());
                    if (lit == lidar_to_map.end()) return;
                    row.token.assign(tok);
                    if (cols[lp_ts].kind == SqliteCellVal::Kind::Int) {
                        row.has_timestamp = true;
                        row.timestamp = cols[lp_ts].i;
                    } else if (cols[lp_ts].kind != SqliteCellVal::Kind::Null) {
                        bad_type = true;
                        return;
                    }
                    row.map_ver = lit->second;
                    row.scene_token.assign(cols[lp_sc].sv());
                    if (cols[lp_ep].kind == SqliteCellVal::Kind::Blob && cols[lp_ep].len > 0) {
                        row.has_ego_pose_token = true;
                        row.ego_pose_token.assign(cols[lp_ep].sv());
                    }
                    found = true;
                },
                lp_max_c)) {
            return false;
        }
        return !bad_type;
    };

    if (flt.has_filter_tokens) {
        std::vector<CandidateLpRow> cands;
        if (!flt.filter_tokens_tok16.empty()) {
            // Single sorted batch B-tree traversal visits shared index interior pages ONCE!
            std::vector<std::pair<int64_t, uint32_t>> rid_jobs;
            if (!mdb.lookup_index_blobs_batch(
                    lp_pk_idx,
                    flt.filter_tokens_tok16.data(),
                    flt.filter_tokens_tok16.size(),
                    [&](int64_t rid, uint32_t tidx) { rid_jobs.emplace_back(rid, tidx); })) {
                return false;
            }
            if (rid_jobs.empty()) return true;
            std::sort(rid_jobs.begin(), rid_jobs.end(), [](const auto& a, const auto& b) noexcept {
                return a.first < b.first;
            });
            bool bad_type = false;
            cands.reserve(rid_jobs.size());
            if (!mdb.lookup_table_rowids_batch(
                    t_lp->rootpage,
                    rid_jobs.data(),
                    rid_jobs.size(),
                    [&](int64_t, uint32_t tidx, const SqliteCellVal* cols, int ncols) {
                        if (bad_type || ncols <= lp_max_c) return;
                        if (cols[lp_lid].kind != SqliteCellVal::Kind::Blob || cols[lp_lid].len == 0 ||
                            cols[lp_sc].kind != SqliteCellVal::Kind::Blob || cols[lp_sc].len == 0) {
                            return;
                        }
                        auto lit = lidar_to_map.find(cols[lp_lid].sv());
                        if (lit == lidar_to_map.end()) return;
                        CandidateLpRow row{};
                        row.token = flt.filter_tokens_unique[tidx];
                        if (cols[lp_ts].kind == SqliteCellVal::Kind::Int) {
                            row.has_timestamp = true;
                            row.timestamp = cols[lp_ts].i;
                        } else if (cols[lp_ts].kind != SqliteCellVal::Kind::Null) {
                            bad_type = true;
                            return;
                        }
                        row.map_ver = lit->second;
                        row.scene_token.assign(cols[lp_sc].sv());
                        if (cols[lp_ep].kind == SqliteCellVal::Kind::Blob && cols[lp_ep].len > 0) {
                            row.has_ego_pose_token = true;
                            row.ego_pose_token.assign(cols[lp_ep].sv());
                        }
                        cands.push_back(std::move(row));
                    },
                    lp_max_c) ||
                bad_type) {
                return false;
            }
        } else {
            for (const std::string& tok : flt.filter_tokens_unique) {
                CandidateLpRow row{};
                bool found = false;
                if (!probe_lp_by_token(tok, row, found)) return false;
                if (found) cands.push_back(std::move(row));
            }
        }
        if (cands.empty()) return true;

        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;
        if (!load_image_ego_poses()) return false;

        std::vector<CandidateLpRow> filtered;
        filtered.reserve(cands.size());
        std::unordered_set<std::string_view, TransparentBytesHash, TransparentBytesEq> cand_toks;
        cand_toks.reserve(cands.size());
        for (auto& c : cands) {
            auto sit = valid_scenes.find(std::string_view(c.scene_token));
            if (sit == valid_scenes.end()) continue;
            bool ok_g = true;
            if (!is_scene_goal_valid(c.scene_token, sit->second, ok_g)) {
                if (!ok_g) return false;
                continue;
            }
            if (flt.include_cameras) {
                if (!c.has_ego_pose_token ||
                    img_ego_poses.find(std::string_view(c.ego_pose_token)) == img_ego_poses.end()) {
                    continue;
                }
            }
            filtered.push_back(std::move(c));
        }
        if (filtered.empty()) return true;
        for (const auto& c : filtered) cand_toks.insert(std::string_view(c.token));

        std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> max_type;
        const int st_max = std::max(st_lp, st_ty);
        if (!mdb.scan_table(
                t_st->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= st_max) return true;
                    if (cols[st_lp].kind != SqliteCellVal::Kind::Blob || cols[st_lp].len == 0 ||
                        cols[st_ty].kind != SqliteCellVal::Kind::Text) {
                        return true;
                    }
                    const std::string_view tv = cols[st_lp].sv();
                    if (cand_toks.find(tv) == cand_toks.end()) [[likely]] return true;
                    const std::string_view ty_v = cols[st_ty].sv();
                    if (flt.has_filter_types && flt.filter_types.find(ty_v) == flt.filter_types.end()) return true;
                    auto mit = max_type.find(tv);
                    if (mit == max_type.end()) {
                        max_type.emplace(std::string(tv), std::string(ty_v));
                    } else if (ty_v > std::string_view(mit->second)) {
                        mit->second.assign(ty_v.data(), ty_v.size());
                    }
                    return true;
                },
                st_max)) {
            return false;
        }
        out_rows.reserve(filtered.size());
        for (auto& c : filtered) {
            auto mit = max_type.find(std::string_view(c.token));
            if (flt.has_filter_types && mit == max_type.end()) continue;
            DiscoveredScenarioRow out{};
            out.token_bytes = std::move(c.token);
            out.has_timestamp = c.has_timestamp;
            out.timestamp = c.timestamp;
            out.has_map_name = c.map_ver.has_value;
            out.map_name = std::move(c.map_ver.value);
            if (mit != max_type.end()) {
                out.has_scenario_type = true;
                out.scenario_type = mit->second;
            }
            out_rows.push_back(std::move(out));
        }
    } else if (flt.has_filter_types) {
        // PATH B (Test14-random): Pre-validate scenes/goals, scan scenario_tag via coalesced pread
        // into Token16Map<uint16_t>, then scan lidar_pc sequentially (zero random index thrash and
        // zero per-row map_name/scenario_type std::string heap allocations!).
        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;

        if (!flt.include_invalid_mission_goals) {
            for (auto it = valid_scenes.begin(); it != valid_scenes.end();) {
                bool ok_g = true;
                if (!is_scene_goal_valid(it->first, it->second, ok_g)) {
                    if (!ok_g) return false;
                    it = valid_scenes.erase(it);
                } else {
                    ++it;
                }
            }
            if (valid_scenes.empty()) return true;
        }

        const auto& sorted_types = flt.sorted_filter_types;
        Token16Map<uint16_t> max_type16;
        max_type16.reserve(512);
        bool non16_tok = false;
        const int st_max = std::max(st_lp, st_ty);
        if (!mdb.scan_table(
                t_st->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= st_max) return true;
                    if (cols[st_lp].kind != SqliteCellVal::Kind::Blob || cols[st_lp].len == 0 ||
                        cols[st_ty].kind != SqliteCellVal::Kind::Text) {
                        return true;
                    }
                    const std::string_view ty_v = cols[st_ty].sv();
                    auto it_ty = std::lower_bound(
                        sorted_types.begin(), sorted_types.end(), ty_v,
                        [](const std::string& a, std::string_view b) noexcept { return std::string_view(a) < b; });
                    if (it_ty == sorted_types.end() || std::string_view(*it_ty) != ty_v) [[likely]] return true;
                    if (cols[st_lp].len > 16U) [[unlikely]] {
                        non16_tok = true;
                        return false;
                    }
                    const uint16_t ty_id = static_cast<uint16_t>(it_ty - sorted_types.begin());
                    const Token16 k = Token16::from_bytes(cols[st_lp].ptr, cols[st_lp].len);
                    auto [val_p, inserted] = max_type16.emplace_default(k);
                    if (inserted || ty_id > *val_p) {
                        *val_p = ty_id;
                    }
                    return true;
                },
                st_max)) {
            return false;
        }
        if (non16_tok) return false;
        if (max_type16.empty()) return true;
        if (!load_image_ego_poses()) return false;

        // Intern per-DB map_name strings into out_map_pool (typically 1 entry) for zero per-row heap allocs!
        Token16Map<int32_t> lidar_to_map_idx;
        lidar_to_map_idx.reserve(lidar_to_map.size() + 4U);
        bool lidar_tok16_ok = true;
        for (const auto& kv : lidar_to_map) {
            Token16 lk{};
            if (!Token16::try_from_blob(kv.first.data(), static_cast<uint32_t>(kv.first.size()), lk)) {
                lidar_tok16_ok = false;
                break;
            }
            int32_t mid = -1;
            if (kv.second.has_value) {
                for (size_t i = 0; i < out_map_pool.size(); ++i) {
                    if (out_map_pool[i] == kv.second.value) {
                        mid = static_cast<int32_t>(i);
                        break;
                    }
                }
                if (mid < 0) {
                    mid = static_cast<int32_t>(out_map_pool.size());
                    out_map_pool.push_back(kv.second.value);
                }
            }
            lidar_to_map_idx.insert(lk, mid);
        }
        Token16Map<uint8_t> valid_scenes_tok16;
        valid_scenes_tok16.reserve(valid_scenes.size() + 8U);
        bool scene_tok16_ok = true;
        for (const auto& kv : valid_scenes) {
            Token16 sk{};
            if (!Token16::try_from_blob(kv.first.data(), static_cast<uint32_t>(kv.first.size()), sk)) {
                scene_tok16_ok = false;
                break;
            }
            valid_scenes_tok16.insert(sk, 1U);
        }

        out_rows.reserve(max_type16.size());
        if (max_type16.size() <= 64U) {
            // Very selective type filter: use sorted batch index + rowid lookup.
            std::vector<std::pair<Token16, uint16_t>> ordered_matches;
            ordered_matches.reserve(max_type16.size());
            max_type16.for_each([&](const Token16& k, uint16_t ty_id) { ordered_matches.emplace_back(k, ty_id); });
            std::sort(
                ordered_matches.begin(),
                ordered_matches.end(),
                [](const auto& a, const auto& b) noexcept { return a.first.compare_bytes(b.first) < 0; });
            std::vector<std::pair<int64_t, uint32_t>> rid_jobs;
            rid_jobs.reserve(ordered_matches.size());
            std::vector<std::pair<Token16, uint32_t>> idx_keys;
            idx_keys.reserve(ordered_matches.size());
            for (uint32_t i = 0; i < ordered_matches.size(); ++i) {
                idx_keys.emplace_back(ordered_matches[i].first, i);
            }
            if (!mdb.lookup_index_blobs_batch(
                    lp_pk_idx, idx_keys.data(), idx_keys.size(),
                    [&](int64_t rid, uint32_t mi) { rid_jobs.emplace_back(rid, mi); })) {
                return false;
            }
            std::sort(rid_jobs.begin(), rid_jobs.end(), [](const auto& a, const auto& b) noexcept {
                return a.first < b.first;
            });
            bool bad_ts = false;
            if (!mdb.lookup_table_rowids_batch(
                    t_lp->rootpage, rid_jobs.data(), rid_jobs.size(),
                    [&](int64_t, uint32_t mi, const SqliteCellVal* cols, int ncols) {
                        if (bad_ts || ncols <= lp_max_c) return;
                        if (cols[lp_lid].kind != SqliteCellVal::Kind::Blob || cols[lp_lid].len == 0 ||
                            cols[lp_sc].kind != SqliteCellVal::Kind::Blob || cols[lp_sc].len == 0) {
                            return;
                        }
                        int32_t map_idx = -2;
                        if (lidar_tok16_ok) {
                            Token16 lk{};
                            if (!Token16::try_from_blob(cols[lp_lid].ptr, cols[lp_lid].len, lk)) return;
                            const int32_t* mp = lidar_to_map_idx.find(lk);
                            if (!mp) return;
                            map_idx = *mp;
                        } else {
                            auto lit = lidar_to_map.find(cols[lp_lid].sv());
                            if (lit == lidar_to_map.end()) return;
                            map_idx = lit->second.has_value ? -3 : -1;
                        }
                        if (scene_tok16_ok) {
                            Token16 sk{};
                            if (!Token16::try_from_blob(cols[lp_sc].ptr, cols[lp_sc].len, sk) ||
                                !valid_scenes_tok16.find(sk)) {
                                return;
                            }
                        } else if (valid_scenes.find(cols[lp_sc].sv()) == valid_scenes.end()) {
                            return;
                        }
                        if (flt.include_cameras) {
                            if (cols[lp_ep].kind != SqliteCellVal::Kind::Blob || cols[lp_ep].len == 0) return;
                            if (img_ego_poses.find(cols[lp_ep].sv()) == img_ego_poses.end()) return;
                        }
                        DiscoveredScenarioRow out{};
                        uint8_t tb[16];
                        const uint32_t tl = ordered_matches[mi].first.to_bytes(tb);
                        out.token_bytes.assign(reinterpret_cast<const char*>(tb), tl);
                        if (cols[lp_ts].kind == SqliteCellVal::Kind::Int) {
                            out.has_timestamp = true;
                            out.timestamp = cols[lp_ts].i;
                        } else if (cols[lp_ts].kind != SqliteCellVal::Kind::Null) {
                            bad_ts = true;
                            return;
                        }
                        if (map_idx >= 0) {
                            out.has_map_name = true;
                            out.map_pool_idx = map_idx;
                        } else if (map_idx == -3) {
                            out.has_map_name = true;
                            out.map_name = lidar_to_map.find(cols[lp_lid].sv())->second.value;
                        }
                        out.has_scenario_type = true;
                        out.filter_type_idx = static_cast<int32_t>(ordered_matches[mi].second);
                        out_rows.push_back(std::move(out));
                    },
                    lp_max_c) ||
                bad_ts) {
                return false;
            }
        } else {
            // Broad type filter (e.g. Test14-random matching ~27% of lidar_pc):
            // One coalesced sequential scan of tiny lidar_pc (~100 leaf pages) beats 1,150+ random index probes!
            uint16_t matched_ty_id = 0;
            bool bad_ts = false;
            if (!mdb.scan_table_filter_blob_col(
                    t_lp->rootpage,
                    lp_tok,
                    lp_max_c,
                    [&](const uint8_t* ptr, uint32_t len) noexcept -> bool {
                        Token16 tk{};
                        if (!Token16::try_from_blob(ptr, len, tk)) return false;
                        const uint16_t* tp = max_type16.find(tk);
                        if (!tp) return false;
                        matched_ty_id = *tp;
                        return true;
                    },
                    [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                        if (ncols <= lp_max_c) return true;
                        if (cols[lp_lid].kind != SqliteCellVal::Kind::Blob || cols[lp_lid].len == 0 ||
                            cols[lp_sc].kind != SqliteCellVal::Kind::Blob || cols[lp_sc].len == 0) {
                            return true;
                        }
                        int32_t map_idx = -2;
                        if (lidar_tok16_ok) {
                            Token16 lk{};
                            if (!Token16::try_from_blob(cols[lp_lid].ptr, cols[lp_lid].len, lk)) return true;
                            const int32_t* mp = lidar_to_map_idx.find(lk);
                            if (!mp) return true;
                            map_idx = *mp;
                        } else {
                            auto lit = lidar_to_map.find(cols[lp_lid].sv());
                            if (lit == lidar_to_map.end()) return true;
                            map_idx = lit->second.has_value ? -3 : -1;
                        }
                        if (scene_tok16_ok) {
                            Token16 sk{};
                            if (!Token16::try_from_blob(cols[lp_sc].ptr, cols[lp_sc].len, sk) ||
                                !valid_scenes_tok16.find(sk)) {
                                return true;
                            }
                        } else if (valid_scenes.find(cols[lp_sc].sv()) == valid_scenes.end()) {
                            return true;
                        }
                        if (flt.include_cameras) {
                            if (cols[lp_ep].kind != SqliteCellVal::Kind::Blob || cols[lp_ep].len == 0) return true;
                            if (img_ego_poses.find(cols[lp_ep].sv()) == img_ego_poses.end()) return true;
                        }
                        DiscoveredScenarioRow out{};
                        out.token_bytes.assign(cols[lp_tok].sv());
                        if (cols[lp_ts].kind == SqliteCellVal::Kind::Int) {
                            out.has_timestamp = true;
                            out.timestamp = cols[lp_ts].i;
                        } else if (cols[lp_ts].kind != SqliteCellVal::Kind::Null) {
                            bad_ts = true;
                            return false;
                        }
                        if (map_idx >= 0) {
                            out.has_map_name = true;
                            out.map_pool_idx = map_idx;
                        } else if (map_idx == -3) {
                            out.has_map_name = true;
                            out.map_name = lidar_to_map.find(cols[lp_lid].sv())->second.value;
                        }
                        out.has_scenario_type = true;
                        out.filter_type_idx = static_cast<int32_t>(matched_ty_id);
                        out_rows.push_back(std::move(out));
                        return true;
                    }) ||
                bad_ts) {
                return false;
            }
        }
    } else {
        // PATH C: Unfiltered full scan via mmap
        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;
        if (!flt.include_invalid_mission_goals) {
            for (auto it = valid_scenes.begin(); it != valid_scenes.end();) {
                bool ok_g = true;
                if (!is_scene_goal_valid(it->first, it->second, ok_g)) {
                    if (!ok_g) return false;
                    it = valid_scenes.erase(it);
                } else {
                    ++it;
                }
            }
            if (valid_scenes.empty()) return true;
        }
        std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> max_type;
        const int st_max = std::max(st_lp, st_ty);
        if (!mdb.scan_table(
                t_st->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= st_max) return true;
                    if (cols[st_lp].kind != SqliteCellVal::Kind::Blob || cols[st_lp].len == 0 ||
                        cols[st_ty].kind != SqliteCellVal::Kind::Text) {
                        return true;
                    }
                    const std::string_view tv = cols[st_lp].sv();
                    const std::string_view ty_v = cols[st_ty].sv();
                    auto mit = max_type.find(tv);
                    if (mit == max_type.end()) {
                        max_type.emplace(std::string(tv), std::string(ty_v));
                    } else if (ty_v > std::string_view(mit->second)) {
                        mit->second.assign(ty_v.data(), ty_v.size());
                    }
                    return true;
                },
                st_max)) {
            return false;
        }
        if (!load_image_ego_poses()) return false;
        bool bad_ts = false;
        if (!mdb.scan_table(
                t_lp->rootpage,
                [&](int64_t, const SqliteCellVal* cols, int ncols) -> bool {
                    if (ncols <= lp_max_c) return true;
                    if (cols[lp_tok].kind != SqliteCellVal::Kind::Blob || cols[lp_tok].len == 0 ||
                        cols[lp_lid].kind != SqliteCellVal::Kind::Blob || cols[lp_lid].len == 0 ||
                        cols[lp_sc].kind != SqliteCellVal::Kind::Blob || cols[lp_sc].len == 0) {
                        return true;
                    }
                    auto lit = lidar_to_map.find(cols[lp_lid].sv());
                    if (lit == lidar_to_map.end()) return true;
                    if (valid_scenes.find(cols[lp_sc].sv()) == valid_scenes.end()) return true;
                    if (flt.include_cameras) {
                        if (cols[lp_ep].kind != SqliteCellVal::Kind::Blob || cols[lp_ep].len == 0) return true;
                        if (img_ego_poses.find(cols[lp_ep].sv()) == img_ego_poses.end()) return true;
                    }
                    DiscoveredScenarioRow out{};
                    out.token_bytes.assign(cols[lp_tok].sv());
                    if (cols[lp_ts].kind == SqliteCellVal::Kind::Int) {
                        out.has_timestamp = true;
                        out.timestamp = cols[lp_ts].i;
                    } else if (cols[lp_ts].kind != SqliteCellVal::Kind::Null) {
                        bad_ts = true;
                        return false;
                    }
                    out.has_map_name = lit->second.has_value;
                    out.map_name = lit->second.value;
                    auto mit = max_type.find(std::string_view(out.token_bytes));
                    if (mit != max_type.end()) {
                        out.has_scenario_type = true;
                        out.scenario_type = mit->second;
                    }
                    out_rows.push_back(std::move(out));
                    return true;
                },
                lp_max_c) ||
            bad_ts) {
            return false;
        }
    }

    std::sort(out_rows.begin(), out_rows.end(), [](const DiscoveredScenarioRow& a, const DiscoveredScenarioRow& b) {
        if (a.has_timestamp != b.has_timestamp) return !a.has_timestamp;
        if (a.has_timestamp && a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
        return a.token_bytes < b.token_bytes;
    });
    return true;
}

[[nodiscard]] bool discover_scenarios_single_db_impl(
    const char* db_path,
    const ScenarioDiscoveryFilter& flt,
    std::vector<DiscoveredScenarioRow>& out_rows,
    std::vector<std::string>& out_map_pool) {
    out_rows.clear();
    out_map_pool.clear();

    // Fall back to Python SQLite on empty filter lists so DB/schema errors raise identically.
    if ((flt.has_filter_tokens && flt.filter_tokens_unique.empty()) ||
        (flt.has_filter_types && flt.filter_types.empty()) ||
        (flt.has_filter_map_names && flt.filter_map_names.empty())) {
        return false;
    }

    if (discover_scenarios_single_db_mmap(db_path, flt, out_rows, out_map_pool)) {
        return true;
    }
    out_rows.clear();
    out_map_pool.clear();

    struct stat st{};
    if (stat(db_path, &st) != 0) {
        return false;
    }
    bool has_sidecar = false;
    {
        std::string wal_p(db_path);
        wal_p += "-wal";
        struct stat wst{};
        if (stat(wal_p.c_str(), &wst) == 0) {
            has_sidecar = true;
        } else {
            std::string jrn_p(db_path);
            jrn_p += "-journal";
            struct stat jst{};
            if (stat(jrn_p.c_str(), &jst) == 0) {
                has_sidecar = true;
            }
        }
    }

    sqlite3* db = open_ro_sqlite_handle(db_path, has_sidecar, /*enable_mmap=*/false);
    if (!db) {
        return false;
    }
    struct DbCloser {
        sqlite3* handle;
        ~DbCloser() {
            if (handle) sqlite3_close_v2(handle);
        }
    } closer{db};

    // Always validate SQLite header + full required schema before any early exit can return [].
    if (!validate_discovery_schema(db, flt)) {
        return false;
    }

    // 1. Load log table (typically 1 row) and apply filter_map_names immediately.
    std::unordered_map<std::string, MapVersionVal, TransparentBytesHash, TransparentBytesEq> log_to_map;
    {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, "SELECT token, map_version FROM log", -1, &stmt, nullptr) != kSqliteOk) {
            return false;
        }
        int rc = kSqliteOk;
        while ((rc = sqlite3_step(stmt)) == kSqliteRow) {
            if (sqlite3_column_type(stmt, 0) != kSqliteBlob) continue;
            const void* tok_p = sqlite3_column_blob(stmt, 0);
            const int tok_n = sqlite3_column_bytes(stmt, 0);
            if (!tok_p || tok_n <= 0) continue;

            MapVersionVal mv{};
            if (sqlite3_column_type(stmt, 1) != kSqliteNull) {
                const unsigned char* mp = sqlite3_column_text(stmt, 1);
                const int mn = sqlite3_column_bytes(stmt, 1);
                mv.has_value = true;
                if (mp && mn > 0) {
                    mv.value.assign(reinterpret_cast<const char*>(mp), static_cast<size_t>(mn));
                }
            }
            if (flt.has_filter_map_names) {
                if (!mv.has_value || flt.filter_map_names.find(std::string_view(mv.value)) == flt.filter_map_names.end()) {
                    continue;
                }
            }
            log_to_map.emplace(
                std::string(static_cast<const char*>(tok_p), static_cast<size_t>(tok_n)),
                std::move(mv));
        }
        sqlite3_finalize(stmt);
        if (rc != kSqliteDone) return false;
        if (log_to_map.empty()) return true;
    }

    // 2. Load lidar table (typically 1 row) -> lidar_token -> map_version.
    std::unordered_map<std::string, MapVersionVal, TransparentBytesHash, TransparentBytesEq> lidar_to_map;
    {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, "SELECT token, log_token FROM lidar", -1, &stmt, nullptr) != kSqliteOk) {
            return false;
        }
        int rc = kSqliteOk;
        while ((rc = sqlite3_step(stmt)) == kSqliteRow) {
            if (sqlite3_column_type(stmt, 0) != kSqliteBlob || sqlite3_column_type(stmt, 1) != kSqliteBlob) continue;
            const void* lt_p = sqlite3_column_blob(stmt, 0);
            const int lt_n = sqlite3_column_bytes(stmt, 0);
            const void* log_p = sqlite3_column_blob(stmt, 1);
            const int log_n = sqlite3_column_bytes(stmt, 1);
            if (!lt_p || lt_n <= 0 || !log_p || log_n <= 0) continue;
            auto it = log_to_map.find(std::string_view(static_cast<const char*>(log_p), static_cast<size_t>(log_n)));
            if (it != log_to_map.end()) {
                lidar_to_map.emplace(
                    std::string(static_cast<const char*>(lt_p), static_cast<size_t>(lt_n)),
                    it->second);
            }
        }
        sqlite3_finalize(stmt);
        if (rc != kSqliteDone) return false;
        if (lidar_to_map.empty()) return true;
    }

    // Helper: lazily load valid_scenes (exact SQLite ORDER BY name ASC, 0-based [2, cnt - 2)).
    std::unordered_map<std::string, SceneGoalVal, TransparentBytesHash, TransparentBytesEq> valid_scenes;
    auto load_valid_scenes = [&]() -> int {
        // returns 1 if non-empty, 0 if valid empty, -1 on SQLite error
        std::vector<std::pair<std::string, SceneGoalVal>> ordered;
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, "SELECT token, goal_ego_pose_token FROM scene ORDER BY name ASC", -1, &stmt, nullptr) != kSqliteOk) {
            return -1;
        }
        int rc = kSqliteOk;
        while ((rc = sqlite3_step(stmt)) == kSqliteRow) {
            std::string sc_tok;
            if (sqlite3_column_type(stmt, 0) == kSqliteBlob) {
                const void* sp = sqlite3_column_blob(stmt, 0);
                const int sn = sqlite3_column_bytes(stmt, 0);
                if (sp && sn > 0) sc_tok.assign(static_cast<const char*>(sp), static_cast<size_t>(sn));
            }
            SceneGoalVal gv{};
            if (sqlite3_column_type(stmt, 1) == kSqliteBlob) {
                const void* gp = sqlite3_column_blob(stmt, 1);
                const int gn = sqlite3_column_bytes(stmt, 1);
                if (gp && gn > 0) {
                    gv.has_goal = true;
                    gv.goal_token.assign(static_cast<const char*>(gp), static_cast<size_t>(gn));
                }
            }
            ordered.emplace_back(std::move(sc_tok), std::move(gv));
        }
        sqlite3_finalize(stmt);
        if (rc != kSqliteDone) return -1;
        const size_t cnt = ordered.size();
        if (cnt < 5) return 0;  // 1-based row_num >= 3 AND row_num < cnt - 1 -> empty for cnt <= 4
        valid_scenes.reserve(cnt - 4);
        for (size_t idx = 2; idx + 2 < cnt; ++idx) {
            if (!ordered[idx].first.empty()) {
                valid_scenes.emplace(std::move(ordered[idx].first), std::move(ordered[idx].second));
            }
        }
        return valid_scenes.empty() ? 0 : 1;
    };

    // Helper: cached per-scene goal_ego_pose existence check via ego_pose PRIMARY KEY.
    sqlite3_stmt* ep_check_stmt = nullptr;
    struct StmtGuard {
        sqlite3_stmt*& s;
        ~StmtGuard() {
            if (s) sqlite3_finalize(s);
        }
    } ep_guard{ep_check_stmt};
    std::unordered_map<std::string, bool, TransparentBytesHash, TransparentBytesEq> scene_goal_ok;

    auto is_scene_goal_valid = [&](std::string_view scene_tok, const SceneGoalVal& gv, bool& sql_ok) -> bool {
        if (flt.include_invalid_mission_goals) return true;
        auto cit = scene_goal_ok.find(scene_tok);
        if (cit != scene_goal_ok.end()) return cit->second;
        bool valid = false;
        if (gv.has_goal) {
            if (!ep_check_stmt) {
                if (sqlite3_prepare_v2(db, "SELECT 1 FROM ego_pose WHERE token = ? LIMIT 1", -1, &ep_check_stmt, nullptr) != kSqliteOk) {
                    sql_ok = false;
                    return false;
                }
            }
            sqlite3_reset(ep_check_stmt);
            sqlite3_bind_blob(ep_check_stmt, 1, gv.goal_token.data(), static_cast<int>(gv.goal_token.size()), SQLITE_STATIC);
            const int rc = sqlite3_step(ep_check_stmt);
            if (rc == kSqliteRow) {
                valid = true;
            } else if (rc != kSqliteDone) {
                sql_ok = false;
                return false;
            }
        }
        scene_goal_ok.emplace(std::string(scene_tok), valid);
        return valid;
    };

    // Helper: lazily load image ego_pose_token set when include_cameras=True.
    std::unordered_set<std::string, TransparentBytesHash, TransparentBytesEq> img_ego_poses;
    auto load_image_ego_poses = [&]() -> bool {
        if (!flt.include_cameras) return true;
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, "SELECT ego_pose_token FROM image WHERE ego_pose_token IS NOT NULL", -1, &stmt, nullptr) != kSqliteOk) {
            return false;
        }
        int rc = kSqliteOk;
        while ((rc = sqlite3_step(stmt)) == kSqliteRow) {
            if (sqlite3_column_type(stmt, 0) != kSqliteBlob) continue;
            const void* p = sqlite3_column_blob(stmt, 0);
            const int n = sqlite3_column_bytes(stmt, 0);
            if (p && n > 0) {
                img_ego_poses.emplace(static_cast<const char*>(p), static_cast<size_t>(n));
            }
        }
        sqlite3_finalize(stmt);
        return rc == kSqliteDone;
    };

    if (flt.has_filter_tokens) {
        // PATH A: Probe lidar_pc PRIMARY KEY first! Short-circuits non-matching DBs in <0.05 ms.
        sqlite3_stmt* lp_stmt = nullptr;
        if (sqlite3_prepare_v2(
                db,
                "SELECT timestamp, lidar_token, scene_token, ego_pose_token FROM lidar_pc WHERE token = ?",
                -1, &lp_stmt, nullptr) != kSqliteOk) {
            return false;
        }
        std::vector<CandidateLpRow> cands;
        for (const std::string& tok : flt.filter_tokens_unique) {
            sqlite3_reset(lp_stmt);
            sqlite3_bind_blob(lp_stmt, 1, tok.data(), static_cast<int>(tok.size()), SQLITE_STATIC);
            const int rc = sqlite3_step(lp_stmt);
            if (rc == kSqliteRow) {
                if (sqlite3_column_type(lp_stmt, 1) != kSqliteBlob || sqlite3_column_type(lp_stmt, 2) != kSqliteBlob) {
                    continue;
                }
                const void* lt_p = sqlite3_column_blob(lp_stmt, 1);
                const int lt_n = sqlite3_column_bytes(lp_stmt, 1);
                const void* sc_p = sqlite3_column_blob(lp_stmt, 2);
                const int sc_n = sqlite3_column_bytes(lp_stmt, 2);
                if (!lt_p || lt_n <= 0 || !sc_p || sc_n <= 0) continue;
                auto lit = lidar_to_map.find(std::string_view(static_cast<const char*>(lt_p), static_cast<size_t>(lt_n)));
                if (lit == lidar_to_map.end()) continue;

                CandidateLpRow row{};
                row.token = tok;
                if (sqlite3_column_type(lp_stmt, 0) != kSqliteNull) {
                    row.has_timestamp = true;
                    row.timestamp = sqlite3_column_int64(lp_stmt, 0);
                }
                row.map_ver = lit->second;
                row.scene_token.assign(static_cast<const char*>(sc_p), static_cast<size_t>(sc_n));
                if (sqlite3_column_type(lp_stmt, 3) == kSqliteBlob) {
                    const void* ep_p = sqlite3_column_blob(lp_stmt, 3);
                    const int ep_n = sqlite3_column_bytes(lp_stmt, 3);
                    if (ep_p && ep_n > 0) {
                        row.has_ego_pose_token = true;
                        row.ego_pose_token.assign(static_cast<const char*>(ep_p), static_cast<size_t>(ep_n));
                    }
                }
                cands.push_back(std::move(row));
            } else if (rc != kSqliteDone) {
                sqlite3_finalize(lp_stmt);
                return false;
            }
        }
        sqlite3_finalize(lp_stmt);
        if (cands.empty()) return true;

        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;

        if (!load_image_ego_poses()) return false;

        std::vector<CandidateLpRow> filtered;
        filtered.reserve(cands.size());
        std::unordered_set<std::string_view, TransparentBytesHash, TransparentBytesEq> cand_toks;
        cand_toks.reserve(cands.size());
        for (auto& c : cands) {
            auto sit = valid_scenes.find(std::string_view(c.scene_token));
            if (sit == valid_scenes.end()) continue;
            bool sql_ok = true;
            if (!is_scene_goal_valid(c.scene_token, sit->second, sql_ok)) {
                if (!sql_ok) return false;
                continue;
            }
            if (flt.include_cameras) {
                if (!c.has_ego_pose_token || img_ego_poses.find(std::string_view(c.ego_pose_token)) == img_ego_poses.end()) {
                    continue;
                }
            }
            filtered.push_back(std::move(c));
        }
        if (filtered.empty()) return true;
        for (const auto& c : filtered) {
            cand_toks.insert(std::string_view(c.token));
        }

        // Scan scenario_tag once for surviving candidate tokens
        std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> max_type;
        {
            sqlite3_stmt* st_stmt = nullptr;
            if (sqlite3_prepare_v2(db, "SELECT lidar_pc_token, type FROM scenario_tag", -1, &st_stmt, nullptr) != kSqliteOk) {
                return false;
            }
            int rc = kSqliteOk;
            while ((rc = sqlite3_step(st_stmt)) == kSqliteRow) {
                if (sqlite3_column_type(st_stmt, 0) != kSqliteBlob || sqlite3_column_type(st_stmt, 1) == kSqliteNull) {
                    continue;
                }
                const void* tp = sqlite3_column_blob(st_stmt, 0);
                const int tn = sqlite3_column_bytes(st_stmt, 0);
                if (!tp || tn <= 0) continue;
                std::string_view tv(static_cast<const char*>(tp), static_cast<size_t>(tn));
                if (cand_toks.find(tv) == cand_toks.end()) continue;

                const unsigned char* ty_p = sqlite3_column_text(st_stmt, 1);
                const int ty_n = sqlite3_column_bytes(st_stmt, 1);
                std::string_view ty_v(ty_p ? reinterpret_cast<const char*>(ty_p) : "", static_cast<size_t>(ty_n > 0 ? ty_n : 0));
                if (flt.has_filter_types && flt.filter_types.find(ty_v) == flt.filter_types.end()) {
                    continue;
                }
                auto mit = max_type.find(tv);
                if (mit == max_type.end()) {
                    max_type.emplace(std::string(tv), std::string(ty_v));
                } else if (ty_v > std::string_view(mit->second)) {
                    mit->second.assign(ty_v.data(), ty_v.size());
                }
            }
            sqlite3_finalize(st_stmt);
            if (rc != kSqliteDone) return false;
        }

        out_rows.reserve(filtered.size());
        for (auto& c : filtered) {
            auto mit = max_type.find(std::string_view(c.token));
            if (flt.has_filter_types && mit == max_type.end()) {
                continue;
            }
            DiscoveredScenarioRow out{};
            out.token_bytes = std::move(c.token);
            out.has_timestamp = c.has_timestamp;
            out.timestamp = c.timestamp;
            out.has_map_name = c.map_ver.has_value;
            out.map_name = std::move(c.map_ver.value);
            if (mit != max_type.end()) {
                out.has_scenario_type = true;
                out.scenario_type = mit->second;
            }
            out_rows.push_back(std::move(out));
        }
    } else if (flt.has_filter_types) {
        // PATH B (Test14-random): Scan tiny scenario_tag first, aggregate MAX(type), then PK-probe lidar_pc!
        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;

        std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> max_type;
        {
            sqlite3_stmt* st_stmt = nullptr;
            if (sqlite3_prepare_v2(db, "SELECT lidar_pc_token, type FROM scenario_tag", -1, &st_stmt, nullptr) != kSqliteOk) {
                return false;
            }
            int rc = kSqliteOk;
            while ((rc = sqlite3_step(st_stmt)) == kSqliteRow) {
                if (sqlite3_column_type(st_stmt, 0) != kSqliteBlob || sqlite3_column_type(st_stmt, 1) == kSqliteNull) {
                    continue;
                }
                const unsigned char* ty_p = sqlite3_column_text(st_stmt, 1);
                const int ty_n = sqlite3_column_bytes(st_stmt, 1);
                std::string_view ty_v(ty_p ? reinterpret_cast<const char*>(ty_p) : "", static_cast<size_t>(ty_n > 0 ? ty_n : 0));
                if (flt.filter_types.find(ty_v) == flt.filter_types.end()) {
                    continue;
                }
                const void* tp = sqlite3_column_blob(st_stmt, 0);
                const int tn = sqlite3_column_bytes(st_stmt, 0);
                if (!tp || tn <= 0) continue;
                std::string_view tv(static_cast<const char*>(tp), static_cast<size_t>(tn));
                auto mit = max_type.find(tv);
                if (mit == max_type.end()) {
                    max_type.emplace(std::string(tv), std::string(ty_v));
                } else if (ty_v > std::string_view(mit->second)) {
                    mit->second.assign(ty_v.data(), ty_v.size());
                }
            }
            sqlite3_finalize(st_stmt);
            if (rc != kSqliteDone) return false;
            if (max_type.empty()) return true;
        }

        if (!load_image_ego_poses()) return false;

        // Sort matching tokens by raw BLOB bytes so lidar_pc PK probes traverse leaf pages sequentially.
        std::vector<const std::pair<const std::string, std::string>*> ordered_matches;
        ordered_matches.reserve(max_type.size());
        for (const auto& kv : max_type) {
            ordered_matches.push_back(&kv);
        }
        std::sort(
            ordered_matches.begin(),
            ordered_matches.end(),
            [](const auto* a, const auto* b) noexcept { return a->first < b->first; });

        sqlite3_stmt* lp_stmt = nullptr;
        if (sqlite3_prepare_v2(
                db,
                "SELECT timestamp, lidar_token, scene_token, ego_pose_token FROM lidar_pc WHERE token = ?",
                -1, &lp_stmt, nullptr) != kSqliteOk) {
            return false;
        }
        out_rows.reserve(ordered_matches.size());
        for (const auto* kv_ptr : ordered_matches) {
            const std::string& tok = kv_ptr->first;
            const std::string& scen_type = kv_ptr->second;
            sqlite3_reset(lp_stmt);
            sqlite3_bind_blob(lp_stmt, 1, tok.data(), static_cast<int>(tok.size()), SQLITE_STATIC);
            const int rc = sqlite3_step(lp_stmt);
            if (rc == kSqliteRow) {
                if (sqlite3_column_type(lp_stmt, 1) != kSqliteBlob || sqlite3_column_type(lp_stmt, 2) != kSqliteBlob) {
                    continue;
                }
                const void* lt_p = sqlite3_column_blob(lp_stmt, 1);
                const int lt_n = sqlite3_column_bytes(lp_stmt, 1);
                const void* sc_p = sqlite3_column_blob(lp_stmt, 2);
                const int sc_n = sqlite3_column_bytes(lp_stmt, 2);
                if (!lt_p || lt_n <= 0 || !sc_p || sc_n <= 0) continue;

                auto lit = lidar_to_map.find(std::string_view(static_cast<const char*>(lt_p), static_cast<size_t>(lt_n)));
                if (lit == lidar_to_map.end()) continue;

                std::string_view sc_sv(static_cast<const char*>(sc_p), static_cast<size_t>(sc_n));
                auto sit = valid_scenes.find(sc_sv);
                if (sit == valid_scenes.end()) continue;

                bool sql_ok = true;
                if (!is_scene_goal_valid(sc_sv, sit->second, sql_ok)) {
                    if (!sql_ok) {
                        sqlite3_finalize(lp_stmt);
                        return false;
                    }
                    continue;
                }
                if (flt.include_cameras) {
                    if (sqlite3_column_type(lp_stmt, 3) != kSqliteBlob) continue;
                    const void* ep_p = sqlite3_column_blob(lp_stmt, 3);
                    const int ep_n = sqlite3_column_bytes(lp_stmt, 3);
                    if (!ep_p || ep_n <= 0) continue;
                    if (img_ego_poses.find(std::string_view(static_cast<const char*>(ep_p), static_cast<size_t>(ep_n))) == img_ego_poses.end()) {
                        continue;
                    }
                }
                DiscoveredScenarioRow out{};
                out.token_bytes = tok;
                if (sqlite3_column_type(lp_stmt, 0) != kSqliteNull) {
                    out.has_timestamp = true;
                    out.timestamp = sqlite3_column_int64(lp_stmt, 0);
                }
                out.has_map_name = lit->second.has_value;
                out.map_name = lit->second.value;
                out.has_scenario_type = true;
                out.scenario_type = scen_type;
                out_rows.push_back(std::move(out));
            } else if (rc != kSqliteDone) {
                sqlite3_finalize(lp_stmt);
                return false;
            }
        }
        sqlite3_finalize(lp_stmt);
    } else {
        // PATH C: Unfiltered full scan (still replaces CTE + per-row ego_pose join with O(|scene|) PK probes!)
        const int vs_rc = load_valid_scenes();
        if (vs_rc < 0) return false;
        if (vs_rc == 0) return true;

        if (!flt.include_invalid_mission_goals) {
            for (auto it = valid_scenes.begin(); it != valid_scenes.end();) {
                bool sql_ok = true;
                if (!is_scene_goal_valid(it->first, it->second, sql_ok)) {
                    if (!sql_ok) return false;
                    it = valid_scenes.erase(it);
                } else {
                    ++it;
                }
            }
            if (valid_scenes.empty()) return true;
        }

        std::unordered_map<std::string, std::string, TransparentBytesHash, TransparentBytesEq> max_type;
        {
            sqlite3_stmt* st_stmt = nullptr;
            if (sqlite3_prepare_v2(db, "SELECT lidar_pc_token, type FROM scenario_tag", -1, &st_stmt, nullptr) != kSqliteOk) {
                return false;
            }
            int rc = kSqliteOk;
            while ((rc = sqlite3_step(st_stmt)) == kSqliteRow) {
                if (sqlite3_column_type(st_stmt, 0) != kSqliteBlob || sqlite3_column_type(st_stmt, 1) == kSqliteNull) {
                    continue;
                }
                const void* tp = sqlite3_column_blob(st_stmt, 0);
                const int tn = sqlite3_column_bytes(st_stmt, 0);
                if (!tp || tn <= 0) continue;
                const unsigned char* ty_p = sqlite3_column_text(st_stmt, 1);
                const int ty_n = sqlite3_column_bytes(st_stmt, 1);
                std::string_view ty_v(ty_p ? reinterpret_cast<const char*>(ty_p) : "", static_cast<size_t>(ty_n > 0 ? ty_n : 0));
                std::string_view tv(static_cast<const char*>(tp), static_cast<size_t>(tn));
                auto mit = max_type.find(tv);
                if (mit == max_type.end()) {
                    max_type.emplace(std::string(tv), std::string(ty_v));
                } else if (ty_v > std::string_view(mit->second)) {
                    mit->second.assign(ty_v.data(), ty_v.size());
                }
            }
            sqlite3_finalize(st_stmt);
            if (rc != kSqliteDone) return false;
        }

        if (!load_image_ego_poses()) return false;

        sqlite3_stmt* lp_stmt = nullptr;
        if (sqlite3_prepare_v2(
                db,
                "SELECT token, timestamp, lidar_token, scene_token, ego_pose_token FROM lidar_pc",
                -1, &lp_stmt, nullptr) != kSqliteOk) {
            return false;
        }
        int rc = kSqliteOk;
        while ((rc = sqlite3_step(lp_stmt)) == kSqliteRow) {
            if (sqlite3_column_type(lp_stmt, 0) != kSqliteBlob ||
                sqlite3_column_type(lp_stmt, 2) != kSqliteBlob ||
                sqlite3_column_type(lp_stmt, 3) != kSqliteBlob) {
                continue;
            }
            const void* lt_p = sqlite3_column_blob(lp_stmt, 2);
            const int lt_n = sqlite3_column_bytes(lp_stmt, 2);
            const void* sc_p = sqlite3_column_blob(lp_stmt, 3);
            const int sc_n = sqlite3_column_bytes(lp_stmt, 3);
            if (!lt_p || lt_n <= 0 || !sc_p || sc_n <= 0) continue;

            auto lit = lidar_to_map.find(std::string_view(static_cast<const char*>(lt_p), static_cast<size_t>(lt_n)));
            if (lit == lidar_to_map.end()) continue;

            if (valid_scenes.find(std::string_view(static_cast<const char*>(sc_p), static_cast<size_t>(sc_n))) == valid_scenes.end()) {
                continue;
            }
            if (flt.include_cameras) {
                if (sqlite3_column_type(lp_stmt, 4) != kSqliteBlob) continue;
                const void* ep_p = sqlite3_column_blob(lp_stmt, 4);
                const int ep_n = sqlite3_column_bytes(lp_stmt, 4);
                if (!ep_p || ep_n <= 0) continue;
                if (img_ego_poses.find(std::string_view(static_cast<const char*>(ep_p), static_cast<size_t>(ep_n))) == img_ego_poses.end()) {
                    continue;
                }
            }
            const void* tok_p = sqlite3_column_blob(lp_stmt, 0);
            const int tok_n = sqlite3_column_bytes(lp_stmt, 0);
            if (!tok_p || tok_n <= 0) continue;

            DiscoveredScenarioRow out{};
            out.token_bytes.assign(static_cast<const char*>(tok_p), static_cast<size_t>(tok_n));
            if (sqlite3_column_type(lp_stmt, 1) != kSqliteNull) {
                out.has_timestamp = true;
                out.timestamp = sqlite3_column_int64(lp_stmt, 1);
            }
            out.has_map_name = lit->second.has_value;
            out.map_name = lit->second.value;
            auto mit = max_type.find(std::string_view(out.token_bytes));
            if (mit != max_type.end()) {
                out.has_scenario_type = true;
                out.scenario_type = mit->second;
            }
            out_rows.push_back(std::move(out));
        }
        sqlite3_finalize(lp_stmt);
        if (rc != kSqliteDone) return false;
    }

    std::sort(out_rows.begin(), out_rows.end(), [](const DiscoveredScenarioRow& a, const DiscoveredScenarioRow& b) {
        if (a.has_timestamp != b.has_timestamp) return !a.has_timestamp;
        if (a.has_timestamp && a.timestamp != b.timestamp) return a.timestamp < b.timestamp;
        return a.token_bytes < b.token_bytes;
    });
    return true;
}

[[nodiscard]] inline PyObject* bytes_to_hex_pyunicode(std::string_view raw) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t n = raw.size();
    if (n <= 64) {
        char buf[128];
        for (size_t i = 0; i < n; ++i) {
            const unsigned char b = static_cast<unsigned char>(raw[i]);
            buf[2 * i] = kHex[b >> 4];
            buf[2 * i + 1] = kHex[b & 0x0F];
        }
        return PyUnicode_FromStringAndSize(buf, static_cast<Py_ssize_t>(2 * n));
    }
    std::string hex(2 * n, '\0');
    for (size_t i = 0; i < n; ++i) {
        const unsigned char b = static_cast<unsigned char>(raw[i]);
        hex[2 * i] = kHex[b >> 4];
        hex[2 * i + 1] = kHex[b & 0x0F];
    }
    return PyUnicode_FromStringAndSize(hex.data(), static_cast<Py_ssize_t>(hex.size()));
}

[[nodiscard]] inline std::string_view resolve_row_map_name(
    const DiscoveredScenarioRow& r,
    const std::vector<std::string>& map_pool) noexcept {
    if (r.map_pool_idx >= 0 && static_cast<size_t>(r.map_pool_idx) < map_pool.size()) {
        return map_pool[static_cast<size_t>(r.map_pool_idx)];
    }
    return r.map_name;
}

[[nodiscard]] inline std::string_view resolve_row_scenario_type(
    const DiscoveredScenarioRow& r,
    const ScenarioDiscoveryFilter& flt) noexcept {
    if (r.filter_type_idx >= 0 && static_cast<size_t>(r.filter_type_idx) < flt.sorted_filter_types.size()) {
        return flt.sorted_filter_types[static_cast<size_t>(r.filter_type_idx)];
    }
    return r.scenario_type;
}

[[nodiscard]] PyObject* rows_to_py_list(
    const std::vector<DiscoveredScenarioRow>& rows,
    const std::vector<std::string>& map_pool,
    const ScenarioDiscoveryFilter& flt,
    bool hex_tokens) {
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(rows.size()));
    if (!out) return nullptr;
    std::unordered_map<std::string_view, PyObject*, TransparentBytesHash, TransparentBytesEq> str_intern;
    auto get_interned = [&](std::string_view sv) -> PyObject* {
        auto it = str_intern.find(sv);
        if (it != str_intern.end()) {
            Py_INCREF(it->second);
            return it->second;
        }
        PyObject* s = PyUnicode_FromStringAndSize(sv.data(), static_cast<Py_ssize_t>(sv.size()));
        if (!s) return nullptr;
        str_intern.emplace(sv, s);
        Py_INCREF(s);  // caller's reference; str_intern holds one until cleanup
        return s;
    };
    auto cleanup_intern = [&]() {
        for (auto& kv : str_intern) {
            Py_DECREF(kv.second);
        }
    };
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        PyObject* tup = PyTuple_New(4);
        if (!tup) {
            cleanup_intern();
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* tok_obj = hex_tokens
            ? bytes_to_hex_pyunicode(r.token_bytes)
            : PyBytes_FromStringAndSize(r.token_bytes.data(), static_cast<Py_ssize_t>(r.token_bytes.size()));
        PyObject* ts_obj = r.has_timestamp ? PyLong_FromLongLong(r.timestamp) : Py_NewRef(Py_None);
        PyObject* map_obj = r.has_map_name ? get_interned(resolve_row_map_name(r, map_pool)) : Py_NewRef(Py_None);
        PyObject* type_obj = r.has_scenario_type ? get_interned(resolve_row_scenario_type(r, flt)) : Py_NewRef(Py_None);
        if (!tok_obj || !ts_obj || !map_obj || !type_obj) {
            Py_XDECREF(tok_obj);
            Py_XDECREF(ts_obj);
            Py_XDECREF(map_obj);
            Py_XDECREF(type_obj);
            Py_DECREF(tup);
            cleanup_intern();
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, tok_obj);
        PyTuple_SET_ITEM(tup, 1, ts_obj);
        PyTuple_SET_ITEM(tup, 2, map_obj);
        PyTuple_SET_ITEM(tup, 3, type_obj);
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), tup);
    }
    cleanup_intern();
    return out;
}

[[nodiscard]] bool parse_db_paths_seq(PyObject* db_paths_seq, std::vector<std::string>& out_paths) {
    out_paths.clear();
    PyObject* fast_paths = PySequence_Fast(db_paths_seq, "db_paths must be a sequence");
    if (!fast_paths) return false;
    const Py_ssize_t n_dbs = PySequence_Fast_GET_SIZE(fast_paths);
    PyObject** path_items = PySequence_Fast_ITEMS(fast_paths);
    out_paths.reserve(static_cast<size_t>(n_dbs));
    for (Py_ssize_t i = 0; i < n_dbs; ++i) {
        if (!PyUnicode_Check(path_items[i])) {
            Py_DECREF(fast_paths);
            PyErr_SetString(PyExc_TypeError, "db_paths elements must be str");
            return false;
        }
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(path_items[i], &len);
        if (!s) {
            Py_DECREF(fast_paths);
            return false;
        }
        out_paths.emplace_back(s, static_cast<size_t>(len));
    }
    Py_DECREF(fast_paths);
    return true;
}

void run_discovery_batch_parallel(
    const std::vector<std::string>& db_paths,
    const ScenarioDiscoveryFilter& flt,
    int num_threads,
    std::vector<std::vector<DiscoveredScenarioRow>>& all_rows,
    std::vector<std::vector<std::string>>& all_map_pools,
    std::vector<uint8_t>& all_ok) {
    const size_t count = db_paths.size();
    all_rows.assign(count, {});
    all_map_pools.assign(count, {});
    all_ok.assign(count, 0);
    if (count == 0) return;

    const size_t n_workers = std::min(count, static_cast<size_t>(std::max(1, num_threads)));
    Py_BEGIN_ALLOW_THREADS
    if (n_workers <= 1) {
        for (size_t i = 0; i < count; ++i) {
            try {
                all_ok[i] =
                    discover_scenarios_single_db_impl(db_paths[i].c_str(), flt, all_rows[i], all_map_pools[i]) ? 1 : 0;
            } catch (...) {
                all_ok[i] = 0;
            }
        }
    } else {
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        for (size_t t = 0; t < n_workers; ++t) {
            threads.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    try {
                        all_ok[i] =
                            discover_scenarios_single_db_impl(db_paths[i].c_str(), flt, all_rows[i], all_map_pools[i])
                                ? 1
                                : 0;
                    } catch (...) {
                        all_ok[i] = 0;
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    Py_END_ALLOW_THREADS
}

}  // namespace

PyObject* discover_scenarios_from_db_raw(
    const char* log_file,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras) {
    ScenarioDiscoveryFilter flt{};
    if (!parse_discovery_filter(
            filter_tokens_bytes_seq, filter_types_seq, filter_map_names_seq,
            include_invalid_mission_goals != 0, include_cameras != 0, flt)) {
        return nullptr;
    }
    std::vector<DiscoveredScenarioRow> rows;
    std::vector<std::string> map_pool;
    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = discover_scenarios_single_db_impl(log_file, flt, rows, map_pool);
    Py_END_ALLOW_THREADS
    if (!ok) {
        Py_RETURN_NONE;
    }
    return rows_to_py_list(rows, map_pool, flt, /*hex_tokens=*/false);
}

PyObject* discover_scenarios_batch_raw(
    PyObject* db_paths_seq,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras,
    int num_threads) {
    ScenarioDiscoveryFilter flt{};
    if (!parse_discovery_filter(
            filter_tokens_bytes_seq, filter_types_seq, filter_map_names_seq,
            include_invalid_mission_goals != 0, include_cameras != 0, flt)) {
        return nullptr;
    }
    std::vector<std::string> db_paths;
    if (!parse_db_paths_seq(db_paths_seq, db_paths)) return nullptr;
    if (db_paths.empty()) {
        return PyList_New(0);
    }

    std::vector<std::vector<DiscoveredScenarioRow>> all_rows;
    std::vector<std::vector<std::string>> all_map_pools;
    std::vector<uint8_t> all_ok;
    run_discovery_batch_parallel(db_paths, flt, num_threads, all_rows, all_map_pools, all_ok);

    const size_t count = db_paths.size();
    PyObject* out = PyList_New(static_cast<Py_ssize_t>(count));
    if (!out) return nullptr;
    for (size_t i = 0; i < count; ++i) {
        PyObject* item =
            all_ok[i] ? rows_to_py_list(all_rows[i], all_map_pools[i], flt, /*hex_tokens=*/true) : Py_NewRef(Py_None);
        if (!item) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), item);
    }
    return out;
}

PyObject* discover_scenarios_grouped_raw(
    PyObject* db_paths_seq,
    PyObject* filter_tokens_bytes_seq,
    PyObject* filter_types_seq,
    PyObject* filter_map_names_seq,
    int include_invalid_mission_goals,
    int include_cameras,
    int num_threads,
    const char* default_scenario_name,
    Py_ssize_t equisample_per_type) {
    ScenarioDiscoveryFilter flt{};
    if (!parse_discovery_filter(
            filter_tokens_bytes_seq, filter_types_seq, filter_map_names_seq,
            include_invalid_mission_goals != 0, include_cameras != 0, flt)) {
        return nullptr;
    }
    std::vector<std::string> db_paths;
    if (!parse_db_paths_seq(db_paths_seq, db_paths)) return nullptr;
    if (db_paths.empty()) {
        return PyDict_New();
    }

    std::vector<std::vector<DiscoveredScenarioRow>> all_rows;
    std::vector<std::vector<std::string>> all_map_pools;
    std::vector<uint8_t> all_ok;
    run_discovery_batch_parallel(db_paths, flt, num_threads, all_rows, all_map_pools, all_ok);

    const size_t count = db_paths.size();
    for (size_t i = 0; i < count; ++i) {
        if (!all_ok[i]) {
            Py_RETURN_NONE;
        }
    }

    // Group pointers by scenario_type in exact DB order & exact within-DB order.
    const std::string_view default_name(default_scenario_name ? default_scenario_name : "unknown");
    struct GroupBucket {
        std::string key;
        std::vector<std::pair<size_t, const DiscoveredScenarioRow*>> entries;
    };
    std::vector<GroupBucket> ordered_groups;
    std::unordered_map<std::string_view, size_t, TransparentBytesHash, TransparentBytesEq> group_index;
    std::vector<int32_t> filter_type_to_gid(flt.sorted_filter_types.size(), -1);

    for (size_t db_idx = 0; db_idx < count; ++db_idx) {
        for (const auto& r : all_rows[db_idx]) {
            if (r.has_scenario_type && r.filter_type_idx >= 0 &&
                static_cast<size_t>(r.filter_type_idx) < filter_type_to_gid.size()) [[likely]] {
                int32_t& gid_slot = filter_type_to_gid[static_cast<size_t>(r.filter_type_idx)];
                if (gid_slot < 0) {
                    const std::string& st = flt.sorted_filter_types[static_cast<size_t>(r.filter_type_idx)];
                    auto it = group_index.find(std::string_view(st));
                    if (it == group_index.end()) {
                        gid_slot = static_cast<int32_t>(ordered_groups.size());
                        ordered_groups.push_back(GroupBucket{st, {}});
                        group_index.clear();
                        for (size_t g = 0; g < ordered_groups.size(); ++g) {
                            group_index.emplace(std::string_view(ordered_groups[g].key), g);
                        }
                    } else {
                        gid_slot = static_cast<int32_t>(it->second);
                    }
                }
                ordered_groups[static_cast<size_t>(gid_slot)].entries.emplace_back(db_idx, &r);
                continue;
            }
            const std::string_view st =
                r.has_scenario_type ? resolve_row_scenario_type(r, flt) : default_name;
            auto it = group_index.find(st);
            if (it == group_index.end()) {
                const size_t gid = ordered_groups.size();
                ordered_groups.push_back(GroupBucket{std::string(st), {}});
                group_index.clear();
                for (size_t g = 0; g < ordered_groups.size(); ++g) {
                    group_index.emplace(std::string_view(ordered_groups[g].key), g);
                }
                ordered_groups[gid].entries.emplace_back(db_idx, &r);
            } else {
                ordered_groups[it->second].entries.emplace_back(db_idx, &r);
            }
        }
    }

    PyObject* out_dict = PyDict_New();
    if (!out_dict) return nullptr;

    // Intern map_name strings across the entire output dict (typically 1-4 unique city names).
    std::unordered_map<std::string_view, PyObject*, TransparentBytesHash, TransparentBytesEq> map_intern;
    auto get_map_obj = [&](size_t db_idx, const DiscoveredScenarioRow& r) -> PyObject* {
        if (!r.has_map_name) return Py_NewRef(Py_None);
        const std::string_view sv = resolve_row_map_name(r, all_map_pools[db_idx]);
        auto it = map_intern.find(sv);
        if (it != map_intern.end()) {
            Py_INCREF(it->second);
            return it->second;
        }
        PyObject* s = PyUnicode_FromStringAndSize(sv.data(), static_cast<Py_ssize_t>(sv.size()));
        if (!s) return nullptr;
        map_intern.emplace(sv, s);
        Py_INCREF(s);
        return s;
    };
    auto cleanup_maps = [&]() {
        for (auto& kv : map_intern) {
            Py_DECREF(kv.second);
        }
    };

    for (const auto& bucket : ordered_groups) {
        const size_t total = bucket.entries.size();
        size_t step = 1;
        size_t out_n = total;
        if (equisample_per_type > 0) {
            const size_t cap = static_cast<size_t>(equisample_per_type);
            step = std::max<size_t>(total / cap, 1);
            // Match Python: lst[::step][:cap]
            const size_t sliced = (total == 0) ? 0 : ((total - 1) / step + 1);
            out_n = std::min(sliced, cap);
        }

        PyObject* py_list = PyList_New(static_cast<Py_ssize_t>(out_n));
        if (!py_list) {
            cleanup_maps();
            Py_DECREF(out_dict);
            return nullptr;
        }
        for (size_t j = 0; j < out_n; ++j) {
            const auto& [db_idx, row_ptr] = bucket.entries[j * step];
            PyObject* tup = PyTuple_New(4);
            if (!tup) {
                Py_DECREF(py_list);
                cleanup_maps();
                Py_DECREF(out_dict);
                return nullptr;
            }
            PyObject* idx_obj = PyLong_FromSize_t(db_idx);
            PyObject* tok_obj = bytes_to_hex_pyunicode(row_ptr->token_bytes);
            PyObject* ts_obj = row_ptr->has_timestamp ? PyLong_FromLongLong(row_ptr->timestamp) : Py_NewRef(Py_None);
            PyObject* map_obj = get_map_obj(db_idx, *row_ptr);
            if (!idx_obj || !tok_obj || !ts_obj || !map_obj) {
                Py_XDECREF(idx_obj);
                Py_XDECREF(tok_obj);
                Py_XDECREF(ts_obj);
                Py_XDECREF(map_obj);
                Py_DECREF(tup);
                Py_DECREF(py_list);
                cleanup_maps();
                Py_DECREF(out_dict);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, 0, idx_obj);
            PyTuple_SET_ITEM(tup, 1, tok_obj);
            PyTuple_SET_ITEM(tup, 2, ts_obj);
            PyTuple_SET_ITEM(tup, 3, map_obj);
            PyList_SET_ITEM(py_list, static_cast<Py_ssize_t>(j), tup);
        }

        PyObject* key_obj = PyUnicode_FromStringAndSize(
            bucket.key.data(), static_cast<Py_ssize_t>(bucket.key.size()));
        if (!key_obj || PyDict_SetItem(out_dict, key_obj, py_list) != 0) {
            Py_XDECREF(key_obj);
            Py_DECREF(py_list);
            cleanup_maps();
            Py_DECREF(out_dict);
            return nullptr;
        }
        Py_DECREF(key_obj);
        Py_DECREF(py_list);
    }
    cleanup_maps();
    return out_dict;
}

namespace {

struct MissionGoalVal {
    bool found{false};
    double vals[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};  // x, y, qw, qx, qy, qz
};

[[nodiscard]] bool fetch_mission_goals_single_db_impl(
    const char* db_path,
    const std::vector<std::string>& tok_blobs,
    std::vector<MissionGoalVal>& out_goals) {
    out_goals.assign(tok_blobs.size(), MissionGoalVal{});
    if (tok_blobs.empty()) return true;

    struct stat st{};
    if (stat(db_path, &st) != 0) {
        return false;
    }
    bool has_sidecar = false;
    {
        std::string wal_p(db_path);
        wal_p += "-wal";
        struct stat wst{};
        if (stat(wal_p.c_str(), &wst) == 0) {
            has_sidecar = true;
        } else {
            std::string jrn_p(db_path);
            jrn_p += "-journal";
            struct stat jst{};
            if (stat(jrn_p.c_str(), &jst) == 0) {
                has_sidecar = true;
            }
        }
    }

    sqlite3* db = open_ro_sqlite_handle(db_path, has_sidecar, /*enable_mmap=*/false);
    if (!db) return false;
    struct DbCloser {
        sqlite3* handle;
        ~DbCloser() {
            if (handle) sqlite3_close_v2(handle);
        }
    } closer{db};

    sqlite3_stmt* stmt = nullptr;
    constexpr const char* kSql =
        "SELECT ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz "
        "FROM lidar_pc AS lp "
        "INNER JOIN scene AS s ON s.token = lp.scene_token "
        "INNER JOIN ego_pose AS ep ON ep.token = s.goal_ego_pose_token "
        "WHERE lp.token = ?";
    if (sqlite3_prepare_v2(db, kSql, -1, &stmt, nullptr) != kSqliteOk || !stmt) {
        return false;
    }
    struct StmtGuard {
        sqlite3_stmt* s;
        ~StmtGuard() {
            if (s) sqlite3_finalize(s);
        }
    } sg{stmt};

    for (size_t i = 0; i < tok_blobs.size(); ++i) {
        const auto& b = tok_blobs[i];
        sqlite3_reset(stmt);
        sqlite3_bind_blob(stmt, 1, b.data(), static_cast<int>(b.size()), SQLITE_STATIC);
        const int rc = sqlite3_step(stmt);
        if (rc == kSqliteDone) {
            out_goals[i].found = false;
            continue;
        }
        if (rc != kSqliteRow) {
            return false;
        }
        for (int c = 0; c < 6; ++c) {
            const int ct = sqlite3_column_type(stmt, c);
            if (ct != kSqliteFloat && ct != kSqliteInteger) {
                return false;
            }
            out_goals[i].vals[c] = sqlite3_column_double(stmt, c);
        }
        // Ensure execute_one uniqueness semantics: if >1 row, fall back to Python.
        if (sqlite3_step(stmt) != kSqliteDone) {
            return false;
        }
        out_goals[i].found = true;
    }
    return true;
}

}  // namespace

PyObject* fetch_mission_goals_batch_raw(PyObject* db_groups_seq, int num_threads) {
    PyObject* fast_groups = PySequence_Fast(db_groups_seq, "db_groups must be a sequence");
    if (!fast_groups) return nullptr;
    const Py_ssize_t n_dbs = PySequence_Fast_GET_SIZE(fast_groups);
    PyObject** grp_items = PySequence_Fast_ITEMS(fast_groups);

    std::vector<std::string> db_paths;
    std::vector<std::vector<std::string>> db_tokens;
    db_paths.reserve(static_cast<size_t>(n_dbs));
    db_tokens.reserve(static_cast<size_t>(n_dbs));

    for (Py_ssize_t i = 0; i < n_dbs; ++i) {
        PyObject* pair = PySequence_Fast(grp_items[i], "db_groups item must be (path, tokens)");
        if (!pair) {
            Py_DECREF(fast_groups);
            return nullptr;
        }
        if (PySequence_Fast_GET_SIZE(pair) != 2) {
            Py_DECREF(pair);
            Py_DECREF(fast_groups);
            PyErr_SetString(PyExc_ValueError, "db_groups item must have length 2");
            return nullptr;
        }
        PyObject* path_obj = PySequence_Fast_GET_ITEM(pair, 0);
        PyObject* toks_obj = PySequence_Fast_GET_ITEM(pair, 1);
        if (!PyUnicode_Check(path_obj)) {
            Py_DECREF(pair);
            Py_DECREF(fast_groups);
            PyErr_SetString(PyExc_TypeError, "db_path must be str");
            return nullptr;
        }
        Py_ssize_t plen = 0;
        const char* pdata = PyUnicode_AsUTF8AndSize(path_obj, &plen);
        if (!pdata) {
            Py_DECREF(pair);
            Py_DECREF(fast_groups);
            return nullptr;
        }
        PyObject* fast_toks = PySequence_Fast(toks_obj, "tokens must be a sequence");
        if (!fast_toks) {
            Py_DECREF(pair);
            Py_DECREF(fast_groups);
            return nullptr;
        }
        const Py_ssize_t nt = PySequence_Fast_GET_SIZE(fast_toks);
        PyObject** t_items = PySequence_Fast_ITEMS(fast_toks);
        std::vector<std::string> blobs;
        blobs.reserve(static_cast<size_t>(nt));
        for (Py_ssize_t j = 0; j < nt; ++j) {
            Py_buffer view{};
            if (PyObject_GetBuffer(t_items[j], &view, PyBUF_SIMPLE) != 0) {
                Py_DECREF(fast_toks);
                Py_DECREF(pair);
                Py_DECREF(fast_groups);
                return nullptr;
            }
            blobs.emplace_back(static_cast<const char*>(view.buf), static_cast<size_t>(view.len));
            PyBuffer_Release(&view);
        }
        Py_DECREF(fast_toks);
        Py_DECREF(pair);
        db_paths.emplace_back(pdata, static_cast<size_t>(plen));
        db_tokens.push_back(std::move(blobs));
    }
    Py_DECREF(fast_groups);

    const size_t count = db_paths.size();
    if (count == 0) {
        return PyList_New(0);
    }

    std::vector<std::vector<MissionGoalVal>> all_goals(count);
    std::vector<uint8_t> all_ok(count, 0);
    const size_t n_workers = std::min(count, static_cast<size_t>(std::max(1, num_threads)));

    Py_BEGIN_ALLOW_THREADS
    if (n_workers <= 1) {
        for (size_t i = 0; i < count; ++i) {
            try {
                all_ok[i] = fetch_mission_goals_single_db_impl(db_paths[i].c_str(), db_tokens[i], all_goals[i]) ? 1 : 0;
            } catch (...) {
                all_ok[i] = 0;
            }
        }
    } else {
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        for (size_t t = 0; t < n_workers; ++t) {
            threads.emplace_back([&]() {
                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    try {
                        all_ok[i] =
                            fetch_mission_goals_single_db_impl(db_paths[i].c_str(), db_tokens[i], all_goals[i]) ? 1 : 0;
                    } catch (...) {
                        all_ok[i] = 0;
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    Py_END_ALLOW_THREADS

    PyObject* out = PyList_New(static_cast<Py_ssize_t>(count));
    if (!out) return nullptr;
    for (size_t i = 0; i < count; ++i) {
        if (!all_ok[i]) {
            PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), Py_NewRef(Py_None));
            continue;
        }
        const auto& gv = all_goals[i];
        PyObject* sub = PyList_New(static_cast<Py_ssize_t>(gv.size()));
        if (!sub) {
            Py_DECREF(out);
            return nullptr;
        }
        for (size_t j = 0; j < gv.size(); ++j) {
            if (!gv[j].found) {
                PyList_SET_ITEM(sub, static_cast<Py_ssize_t>(j), Py_NewRef(Py_None));
                continue;
            }
            PyObject* tup = PyTuple_New(6);
            if (!tup) {
                Py_DECREF(sub);
                Py_DECREF(out);
                return nullptr;
            }
            bool ok_f = true;
            for (int c = 0; c < 6; ++c) {
                PyObject* f = PyFloat_FromDouble(gv[j].vals[c]);
                if (!f) {
                    ok_f = false;
                    break;
                }
                PyTuple_SET_ITEM(tup, c, f);
            }
            if (!ok_f) {
                Py_DECREF(tup);
                Py_DECREF(sub);
                Py_DECREF(out);
                return nullptr;
            }
            PyList_SET_ITEM(sub, static_cast<Py_ssize_t>(j), tup);
        }
        PyList_SET_ITEM(out, static_cast<Py_ssize_t>(i), sub);
    }
    return out;
}

}  // namespace nuplan_fast
