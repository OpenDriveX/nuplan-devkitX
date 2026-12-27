#pragma once
// Zero-copy read-only mmap SQLite3 B-tree reader & inline Token16 flat hash table.
//
// Strictly validates SQLite3 file header, absence of WAL/journal sidecars, page bounds,
// UTF-8 encoding, table/index schemas, and record formats. On ANY non-standard, corrupt,
// WAL-backed, WITHOUT ROWID, or unsupported edge case, methods return false so callers
// fall back transparently to bundled sqlite3_step with 100% exact upstream semantics.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nuplan_fast {

// ---------------------------------------------------------------------------
// Inline <=16-byte nuPlan token (supports 8-byte standard nuPlan BLOBs & 16-byte UUIDs; zero heap allocation!)
// ---------------------------------------------------------------------------
struct Token16 {
    uint64_t lo{0};
    uint64_t hi{0};
    uint8_t nbytes{0};

    [[nodiscard]] static inline Token16 from_bytes(const void* p, uint32_t len = 16) noexcept {
        Token16 t{};
        if (!p || len == 0 || len > 16) return t;
        uint8_t buf[16]{};
        std::memcpy(buf, p, len);
        std::memcpy(&t.lo, buf, 8);
        std::memcpy(&t.hi, buf + 8, 8);
        t.nbytes = static_cast<uint8_t>(len);
        return t;
    }

    [[nodiscard]] static inline bool try_from_blob(const void* p, uint32_t len, Token16& out) noexcept {
        if (!p || len == 0 || len > 16) return false;
        out = from_bytes(p, len);
        return true;
    }

    inline uint32_t to_bytes(uint8_t out[16]) const noexcept {
        std::memcpy(out, &lo, 8);
        std::memcpy(out + 8, &hi, 8);
        return static_cast<uint32_t>(nbytes);
    }

    [[nodiscard]] inline bool operator==(const Token16& o) const noexcept {
        return lo == o.lo && hi == o.hi && nbytes == o.nbytes;
    }

    [[nodiscard]] inline int compare_bytes(const Token16& o) const noexcept {
        uint8_t a[16], b[16];
        const uint32_t la = to_bytes(a);
        const uint32_t lb = o.to_bytes(b);
        const uint32_t ml = std::min(la, lb);
        if (ml > 0) {
            const int c = std::memcmp(a, b, ml);
            if (c != 0) return c;
        }
        return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
    }

    [[nodiscard]] inline uint64_t hash64() const noexcept {
        // SplitMix64 finalizer over 128-bit token + length
        uint64_t x = lo ^ (hi * 0x9e3779b97f4a7c15ULL) ^ (static_cast<uint64_t>(nbytes) * 0x517cc1b727220a95ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }
};

// Open-addressing power-of-2 flat hash map keyed by Token16 (zero per-entry malloc!)
template <typename V>
class Token16Map {
public:
    struct Slot {
        Token16 key{};
        V value{};
        uint8_t occupied{0};
    };

    void clear() noexcept {
        slots_.clear();
        mask_ = 0;
        size_ = 0;
    }

    void reserve(size_t n) {
        size_t cap = 16;
        while (cap < n * 2) cap <<= 1;
        if (cap > slots_.size()) rehash(cap);
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] V* find(const Token16& k) noexcept {
        if (slots_.empty()) return nullptr;
        size_t idx = static_cast<size_t>(k.hash64()) & mask_;
        while (true) {
            auto& s = slots_[idx];
            if (!s.occupied) return nullptr;
            if (s.key == k) return &s.value;
            idx = (idx + 1) & mask_;
        }
    }

    [[nodiscard]] const V* find(const Token16& k) const noexcept {
        if (slots_.empty()) return nullptr;
        size_t idx = static_cast<size_t>(k.hash64()) & mask_;
        while (true) {
            const auto& s = slots_[idx];
            if (!s.occupied) return nullptr;
            if (s.key == k) return &s.value;
            idx = (idx + 1) & mask_;
        }
    }

    // Insert or overwrite key -> value.
    void insert(const Token16& k, const V& v) {
        auto [ptr, _] = emplace_default(k);
        *ptr = v;
    }

    // Returns pointer to value and true if newly inserted.
    std::pair<V*, bool> emplace_default(const Token16& k) {
        if ((size_ + 1) * 10 >= slots_.size() * 7) {
            rehash(slots_.empty() ? 32 : slots_.size() * 2);
        }
        size_t idx = static_cast<size_t>(k.hash64()) & mask_;
        while (true) {
            auto& s = slots_[idx];
            if (!s.occupied) {
                s.key = k;
                s.value = V{};
                s.occupied = 1;
                ++size_;
                return {&s.value, true};
            }
            if (s.key == k) {
                return {&s.value, false};
            }
            idx = (idx + 1) & mask_;
        }
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (const auto& s : slots_) {
            if (s.occupied) fn(s.key, s.value);
        }
    }

    template <typename Fn>
    void for_each_mut(Fn&& fn) {
        for (auto& s : slots_) {
            if (s.occupied) fn(s.key, s.value);
        }
    }

private:
    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        mask_ = new_cap - 1;
        size_ = 0;
        for (auto& s : old) {
            if (!s.occupied) continue;
            size_t idx = static_cast<size_t>(s.key.hash64()) & mask_;
            while (slots_[idx].occupied) {
                idx = (idx + 1) & mask_;
            }
            slots_[idx].key = s.key;
            slots_[idx].value = std::move(s.value);
            slots_[idx].occupied = 1;
            ++size_;
        }
    }

    std::vector<Slot> slots_;
    size_t mask_{0};
    size_t size_{0};
};

// ---------------------------------------------------------------------------
// SQLite3 zero-copy mmap read-only B-tree reader
// ---------------------------------------------------------------------------
struct SqliteCellVal {
    enum class Kind : uint8_t { Null = 0, Int = 1, Float = 2, Blob = 3, Text = 4 };
    Kind kind{Kind::Null};
    int64_t i{0};
    double d{0.0};
    const uint8_t* ptr{nullptr};
    uint32_t len{0};

    [[nodiscard]] inline std::string_view sv() const noexcept {
        return ptr ? std::string_view(reinterpret_cast<const char*>(ptr), len) : std::string_view{};
    }

    [[nodiscard]] inline double as_double() const noexcept {
        if (kind == Kind::Float) return d;
        if (kind == Kind::Int) return static_cast<double>(i);
        return 0.0;
    }
};

struct SqliteTableSchema {
    uint32_t rootpage{0};
    std::vector<std::string> col_names;  // lowercase trimmed column names in DDL order
    int rowid_alias_col{-1};             // column index of INTEGER PRIMARY KEY (aliased to rowid)
    std::string autoindex_1_col;         // lowercase single-col ASC key of sqlite_autoindex_<table>_1 (empty if multi/expr/desc/collate/unknown)
    bool without_rowid{false};
    bool has_defaults_or_generated{false};

    [[nodiscard]] int find_col(std::string_view lower_name) const noexcept {
        for (size_t i = 0; i < col_names.size(); ++i) {
            if (col_names[i] == lower_name) return static_cast<int>(i);
        }
        return -1;
    }
};

struct SqliteIndexSchema {
    std::string name;
    std::string tbl_name;
    uint32_t rootpage{0};
    std::string first_col;  // lowercase single-column index key (or empty if multi/expr/autoindex)
    bool is_single_col_asc{false};
    bool is_autoindex_pk{false};
};

class MmapSqliteDb {
public:
    MmapSqliteDb() noexcept = default;
    ~MmapSqliteDb() noexcept { close(); }

    MmapSqliteDb(const MmapSqliteDb&) = delete;
    MmapSqliteDb& operator=(const MmapSqliteDb&) = delete;

    MmapSqliteDb(MmapSqliteDb&& o) noexcept
        : data_(o.data_),
          fd_(o.fd_),
          cache_gen_(o.cache_gen_),
          file_size_(o.file_size_),
          page_size_(o.page_size_),
          usable_size_(o.usable_size_),
          page_count_(o.page_count_),
          tables_(std::move(o.tables_)),
          indexes_(std::move(o.indexes_)) {
        o.data_ = nullptr;
        o.fd_ = -1;
        o.cache_gen_ = 0;
        o.file_size_ = 0;
    }

    MmapSqliteDb& operator=(MmapSqliteDb&& o) noexcept {
        if (this != &o) {
            close();
            data_ = o.data_;
            fd_ = o.fd_;
            cache_gen_ = o.cache_gen_;
            file_size_ = o.file_size_;
            page_size_ = o.page_size_;
            usable_size_ = o.usable_size_;
            page_count_ = o.page_count_;
            tables_ = std::move(o.tables_);
            indexes_ = std::move(o.indexes_);
            o.data_ = nullptr;
            o.fd_ = -1;
            o.cache_gen_ = 0;
            o.file_size_ = 0;
        }
        return *this;
    }

    void close() noexcept {
#if !defined(_WIN32)
        if (data_ != nullptr && file_size_ > 0) {
            ::munmap(const_cast<uint8_t*>(data_), file_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
#endif
        data_ = nullptr;
        fd_ = -1;
        cache_gen_ = 0;
        file_size_ = 0;
        page_size_ = 0;
        usable_size_ = 0;
        page_count_ = 0;
        tables_.clear();
        indexes_.clear();
    }

    [[nodiscard]] bool is_open() const noexcept { return data_ != nullptr || fd_ >= 0; }
    [[nodiscard]] const uint8_t* data() const noexcept { return data_; }
    [[nodiscard]] size_t file_size() const noexcept { return file_size_; }

    // Opens a read-only SQLite file via mmap (default, best for long-lived GPKG maps) or
    // via pread + thread-local direct-mapped page cache (use_pread=true, eliminates Linux
    // mmap_lock & 48-core TLB shootdown contention when opening hundreds of DBs in parallel!).
    [[nodiscard]] bool open(const char* path, bool skip_sidecar_check = false, bool use_pread = false) {
        close();
#if defined(_WIN32)
        (void)path;
        (void)skip_sidecar_check;
        (void)use_pread;
        return false;
#else
        if (!path) return false;
        if (!skip_sidecar_check) {
            std::string sc(path);
            sc += "-wal";
            if (::access(sc.c_str(), F_OK) == 0) return false;
            sc.resize(std::strlen(path));
            sc += "-journal";
            if (::access(sc.c_str(), F_OK) == 0) return false;
        }
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 512) {
            ::close(fd);
            return false;
        }
        const size_t sz = static_cast<size_t>(st.st_size);
        if (use_pread) {
            fd_ = fd;
            file_size_ = sz;
            auto& pc = tl_pread_cache();
            cache_gen_ = pc.alloc_gen();
        } else {
            void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (mapped == MAP_FAILED || mapped == nullptr) {
                return false;
            }
            data_ = static_cast<const uint8_t*>(mapped);
            file_size_ = sz;
        }

        if (!parse_header_and_schema()) {
            close();
            return false;
        }
        return true;
#endif
    }

    [[nodiscard]] const SqliteTableSchema* find_table(std::string_view lower_name) const noexcept {
        for (const auto& kv : tables_) {
            if (kv.first == lower_name) return &kv.second;
        }
        return nullptr;
    }

    // Find an index on `lower_table` whose indexed column is `lower_col` (or autoindex_1 on PK).
    [[nodiscard]] uint32_t find_single_col_index_root(
        std::string_view lower_table,
        std::string_view lower_col,
        bool accept_autoindex_1 = false) const noexcept {
        for (const auto& ix : indexes_) {
            if (ix.tbl_name != lower_table || ix.rootpage == 0) continue;
            if (ix.is_single_col_asc && ix.first_col == lower_col) {
                return ix.rootpage;
            }
        }
        if (accept_autoindex_1) {
            const SqliteTableSchema* tbl = find_table(lower_table);
            if (tbl != nullptr && !tbl->autoindex_1_col.empty() && tbl->autoindex_1_col == lower_col) {
                std::string auto_name = "sqlite_autoindex_";
                auto_name += lower_table;
                auto_name += "_1";
                for (const auto& ix : indexes_) {
                    if (ix.tbl_name == lower_table && ix.name == auto_name && ix.rootpage != 0) {
                        return ix.rootpage;
                    }
                }
            }
        }
        return 0;
    }

    // Stack-allocated cell value buffer (zero heap alloc for <= 32 columns).
    struct FastCellBuf {
        SqliteCellVal small[32];
        std::vector<SqliteCellVal> heap;
        uint32_t count{0};
        bool on_heap{false};

        inline void clear() noexcept {
            count = 0;
            on_heap = false;
        }
        inline void push_back(const SqliteCellVal& v) {
            if (!on_heap && count < 32U) [[likely]] {
                small[count++] = v;
                return;
            }
            if (!on_heap) {
                heap.assign(small, small + count);
                on_heap = true;
            }
            heap.push_back(v);
            ++count;
        }
        [[nodiscard]] inline uint32_t size() const noexcept { return count; }
        [[nodiscard]] inline const SqliteCellVal* data() const noexcept {
            return on_heap ? heap.data() : small;
        }
        [[nodiscard]] inline const SqliteCellVal& operator[](size_t i) const noexcept {
            return on_heap ? heap[i] : small[i];
        }
        [[nodiscard]] inline const SqliteCellVal& back() const noexcept {
            return on_heap ? heap.back() : small[count - 1U];
        }
    };

    // Walk every row of a table B-tree in rowid order.
    // Callback signature: bool fn(int64_t rowid, const SqliteCellVal* cols, int ncols)
    // Return false from fn to stop early (still returns true overall unless corruption encountered).
    template <typename Fn>
    [[nodiscard]] bool scan_table(uint32_t rootpage, Fn&& fn, int max_col_needed = -1) const {
        if (rootpage == 0 || rootpage > page_count_) return false;
        std::vector<uint8_t> overflow_buf;
        FastCellBuf vals;
        bool stopped = false;
        return scan_table_page(rootpage, 0, fn, max_col_needed, overflow_buf, vals, stopped);
    }

    // O(log N) rowid point lookup in a table B-tree (zero heap allocations!).
    // Sets found=true and invokes fn(rowid, cols, ncols) if present. Returns false on corruption.
    template <typename Fn>
    [[nodiscard]] bool lookup_table_rowid(
        uint32_t rootpage,
        int64_t target_rowid,
        bool& found,
        Fn&& fn,
        int max_col_needed = -1) const {
        found = false;
        if (rootpage == 0 || rootpage > page_count_) return false;
        uint32_t pgno = rootpage;
        for (int depth = 0; depth < 24; ++depth) {
            const uint8_t* pg = page_ptr(pgno);
            if (!pg) return false;
            const uint32_t hdr = (pgno == 1) ? 100U : 0U;
            if (hdr + 8 > usable_size_) return false;
            const uint8_t ptype = pg[hdr];
            const uint16_t n_cells = read_be16(pg + hdr + 3);
            if (ptype == 0x05) {
                if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
                const uint8_t* ptrs = pg + hdr + 12;
                uint32_t lo = 0, hi = n_cells;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    const uint32_t coff = read_be16(ptrs + mid * 2);
                    if (coff + 5U > usable_size_) return false;
                    uint64_t key_u = 0;
                    if (!read_varint(pg + coff + 4, pg + usable_size_, key_u)) return false;
                    const int64_t key = static_cast<int64_t>(key_u);
                    if (target_rowid <= key) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                if (lo < n_cells) {
                    const uint32_t coff = read_be16(ptrs + lo * 2);
                    if (coff + 4U > usable_size_) return false;
                    pgno = read_be32(pg + coff);
                } else {
                    pgno = read_be32(pg + hdr + 8);
                }
                if (pgno == 0 || pgno > page_count_) return false;
            } else if (ptype == 0x0D) {
                if (hdr + 8 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
                const uint8_t* ptrs = pg + hdr + 8;
                const uint8_t* pend = pg + usable_size_;
                uint32_t lo = 0, hi = n_cells;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    const uint32_t coff = read_be16(ptrs + mid * 2);
                    if (coff + 2U > usable_size_) return false;
                    const uint8_t* p = pg + coff;
                    uint64_t psz = 0, rid_u = 0;
                    if (!read_varint_adv(p, pend, psz) || !read_varint_adv(p, pend, rid_u)) return false;
                    const int64_t rid = static_cast<int64_t>(rid_u);
                    if (rid < target_rowid) {
                        lo = mid + 1;
                    } else if (rid > target_rowid) {
                        hi = mid;
                    } else {
                        std::vector<uint8_t> overflow_buf;
                        FastCellBuf vals;
                        const uint8_t* rec = nullptr;
                        uint32_t rec_len = 0;
                        if (!extract_payload(p, pend, psz, /*is_index=*/false, overflow_buf, rec, rec_len)) {
                            return false;
                        }
                        if (!decode_record(rec, rec_len, vals, max_col_needed)) return false;
                        found = true;
                        fn(rid, vals.data(), static_cast<int>(vals.size()));
                        return true;
                    }
                }
                return true;
            } else {
                return false;
            }
        }
        return false;
    }

    // Leaf-cached & pread-coalesced batch lookup for sorted (rowid, tag) items:
    //  - Traverses B-tree top-down skipping untouched subtrees in O(log n_cells).
    //  - In pread mode, coalesces ascending contiguous leaf-page runs (up to 64 pages = 256 KB)
    //    into a single ::pread() syscall, slashing multi-thread syscall contention.
    //  - Zero heap allocations per row (reuses stack FastCellBuf & overflow_buf across entire batch).
    //  - Callback signature: void fn(int64_t rowid, Tag tag, const SqliteCellVal* cols, int ncols)
    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_table_rowids_batch(
        uint32_t rootpage,
        const std::pair<int64_t, Tag>* sorted_items,
        size_t n_items,
        Fn&& fn,
        int max_col_needed = -1,
        uint64_t col_mask = ~0ULL) const {
        if (n_items == 0) return true;
        if (rootpage == 0 || rootpage > page_count_) return false;
        std::vector<uint8_t> overflow_buf;
        FastCellBuf vals;
        return lookup_table_rowids_page(
            rootpage, 0, sorted_items, 0, n_items, fn, max_col_needed, col_mask, overflow_buf, vals);
    }

    // Sorted multi-key batch lookup on a single-column ascending BLOB index B-tree.
    // `sorted_keys[0..n_items)` must be sorted ascending by `Token16::compare_bytes`.
    // Visits every shared interior and leaf page ONCE, invoking `fn(int64_t rowid, Tag tag)`
    // for every matching index entry in exact B-tree order.
    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_index_blobs_batch(
        uint32_t idx_rootpage,
        const std::pair<Token16, Tag>* sorted_keys,
        size_t n_items,
        Fn&& fn) const {
        if (n_items == 0) return true;
        if (idx_rootpage == 0 || idx_rootpage > page_count_) return false;
        std::vector<uint8_t> overflow_buf;
        FastCellBuf vals;
        return lookup_index_blobs_page(
            idx_rootpage, 0, sorted_keys, 0, n_items, fn, overflow_buf, vals);
    }

    // Fast early-reject table scan: decodes ONLY columns [0..filter_col], calls match_fn(ptr, len)
    // on the BLOB column `filter_col`, and skips decoding columns (filter_col+1..max_col_needed)
    // when match_fn returns false. Visits 100% of rows with zero monotonicity assumptions!
    template <typename MatchFn, typename RowFn>
    [[nodiscard]] bool scan_table_filter_blob_col(
        uint32_t rootpage,
        int filter_col,
        int max_col_needed,
        MatchFn&& match_fn,
        RowFn&& row_fn) const {
        if (rootpage == 0 || rootpage > page_count_ || filter_col < 0) return false;
        std::vector<uint8_t> overflow_buf;
        FastCellBuf vals;
        bool stopped = false;
        return scan_table_filter_blob_page(
            rootpage, 0, filter_col, std::max(filter_col, max_col_needed),
            match_fn, row_fn, overflow_buf, vals, stopped);
    }

    // O(log N) BLOB key point/range lookup on a single-column ascending index B-tree (zero heap alloc!).
    // Invokes fn(int64_t rowid) for every matching index entry where col0 == target_blob.
    // Returns false if corruption or non-blob / unexpected index layout encountered.
    template <typename Fn>
    [[nodiscard]] bool lookup_index_blob(
        uint32_t idx_rootpage,
        std::string_view target_blob,
        Fn&& fn) const {
        if (idx_rootpage == 0 || idx_rootpage > page_count_) return false;
        std::vector<uint8_t> overflow_buf;
        FastCellBuf vals;
        bool stop = false;
        return search_index_blob_page(idx_rootpage, 0, target_blob, fn, overflow_buf, vals, stop);
    }

    [[nodiscard]] bool search_blob_index_equal(
        uint32_t idx_rootpage,
        const uint8_t* key_ptr,
        size_t key_len,
        std::vector<int64_t>& out_rowids) const {
        return lookup_index_blob(
            idx_rootpage,
            std::string_view(reinterpret_cast<const char*>(key_ptr), key_len),
            [&](int64_t rid) -> bool {
                out_rowids.push_back(rid);
                return true;
            });
    }

private:
    static inline uint16_t read_be16(const uint8_t* p) noexcept {
        return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | static_cast<uint16_t>(p[1]));
    }
    static inline uint32_t read_be32(const uint8_t* p) noexcept {
        return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
    }
    static inline uint64_t read_be64(const uint8_t* p) noexcept {
        return (static_cast<uint64_t>(read_be32(p)) << 32) | static_cast<uint64_t>(read_be32(p + 4));
    }

    static inline bool read_varint_adv(const uint8_t*& p, const uint8_t* end, uint64_t& out) noexcept {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            if (p >= end) return false;
            const uint8_t b = *p++;
            v = (v << 7) | static_cast<uint64_t>(b & 0x7FU);
            if ((b & 0x80U) == 0) {
                out = v;
                return true;
            }
        }
        if (p >= end) return false;
        out = (v << 8) | static_cast<uint64_t>(*p++);
        return true;
    }

    static inline bool read_varint(const uint8_t* p, const uint8_t* end, uint64_t& out) noexcept {
        return read_varint_adv(p, end, out);
    }

    struct PreadPageCache {
        // 1024 x 4KB = 4 MB per active DB-loader thread reduces direct-mapped B-tree conflicts.
        static constexpr uint32_t kSlots = 1024U;
        uint64_t gen[kSlots]{};
        uint32_t pgno[kSlots]{};
        uint32_t cap_page_size{0};
        std::vector<uint8_t> buf;

        static inline uint64_t alloc_gen() noexcept {
            // Process-wide monotonic generation prevents cross-thread cache_gen_ collisions
            // if an MmapSqliteDb opened on thread A is later read on thread B.
            static std::atomic<uint64_t> g_next_gen{1};
            uint64_t g = g_next_gen.fetch_add(1, std::memory_order_relaxed);
            if (g == 0) g = g_next_gen.fetch_add(1, std::memory_order_relaxed);
            return g;
        }

        inline void ensure(uint32_t ps) {
            if (cap_page_size < ps) {
                cap_page_size = ps;
                buf.resize(static_cast<size_t>(kSlots) * static_cast<size_t>(ps));
                std::memset(gen, 0, sizeof(gen));
            }
        }
    };

    static inline PreadPageCache& tl_pread_cache() {
        thread_local PreadPageCache cache;
        return cache;
    }

    [[nodiscard]] inline const uint8_t* page_ptr(uint32_t pgno) const noexcept {
        if (pgno == 0 || pgno > page_count_) return nullptr;
        const size_t off = static_cast<size_t>(pgno - 1) * static_cast<size_t>(page_size_);
        if (off + page_size_ > file_size_) return nullptr;
        if (data_ != nullptr) [[likely]] {
            return data_ + off;
        }
#if !defined(_WIN32)
        if (fd_ < 0) return nullptr;
        auto& pc = tl_pread_cache();
        if (pc.cap_page_size < page_size_) [[unlikely]] {
            pc.ensure(page_size_);
        }
        const uint32_t slot = pgno & (PreadPageCache::kSlots - 1U);
        uint8_t* dst = pc.buf.data() + static_cast<size_t>(slot) * static_cast<size_t>(pc.cap_page_size);
        if (pc.gen[slot] == cache_gen_ && pc.pgno[slot] == pgno) [[likely]] {
            return dst;
        }
        // Invalidate slot BEFORE pread so any partial-read failure cannot poison old cached metadata.
        pc.gen[slot] = 0;
        size_t got = 0;
        while (got < page_size_) {
            const ssize_t r = ::pread(fd_, dst + got, page_size_ - got, static_cast<off_t>(off + got));
            if (r > 0) {
                got += static_cast<size_t>(r);
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                return nullptr;
            }
        }
        pc.gen[slot] = cache_gen_;
        pc.pgno[slot] = pgno;
        return dst;
#else
        return nullptr;
#endif
    }

    [[nodiscard]] bool extract_payload(
        const uint8_t* p,
        const uint8_t* page_end,
        uint64_t payload_sz,
        bool is_index,
        std::vector<uint8_t>& overflow_buf,
        const uint8_t*& out_ptr,
        uint32_t& out_len) const {
        if (payload_sz > 64ULL * 1024ULL * 1024ULL) return false;
        const uint32_t P = static_cast<uint32_t>(payload_sz);
        const uint32_t U = usable_size_;
        const uint32_t X = is_index ? (((U - 12U) * 64U) / 255U - 23U) : (U - 35U);
        if (P <= X) [[likely]] {
            if (p + P > page_end) return false;
            out_ptr = p;
            out_len = P;
            return true;
        }
        const uint32_t M = ((U - 12U) * 32U) / 255U - 23U;
        const uint32_t K = M + ((P - M) % (U - 4U));
        const uint32_t local = (K <= X) ? K : M;
        if (p + local + 4U > page_end) return false;
        overflow_buf.resize(P);
        std::memcpy(overflow_buf.data(), p, local);
        uint32_t copied = local;
        uint32_t ov_pg = read_be32(p + local);
        uint32_t hops = 0;
        while (copied < P) {
            if (ov_pg == 0 || ov_pg > page_count_ || ++hops > 65536U) return false;
            const uint8_t* opg = page_ptr(ov_pg);
            if (!opg) return false;
            const uint32_t next_ov = read_be32(opg);
            const uint32_t chunk = std::min(P - copied, U - 4U);
            std::memcpy(overflow_buf.data() + copied, opg + 4U, chunk);
            copied += chunk;
            ov_pg = next_ov;
        }
        out_ptr = overflow_buf.data();
        out_len = P;
        return true;
    }

    static inline bool decode_record(
        const uint8_t* rec,
        uint32_t rec_len,
        FastCellBuf& vals,
        int max_col_needed,
        uint64_t col_mask = ~0ULL) {
        vals.clear();
        const uint8_t* p = rec;
        const uint8_t* end = rec + rec_len;
        uint64_t hdr_sz = 0;
        if (!read_varint_adv(p, end, hdr_sz) || hdr_sz == 0 || hdr_sz > rec_len) return false;
        const uint8_t* hdr_end = rec + hdr_sz;
        const uint8_t* body = hdr_end;

        int col_idx = 0;
        while (p < hdr_end) {
            if (max_col_needed >= 0 && col_idx > max_col_needed) break;
            uint64_t st = 0;
            if (!read_varint_adv(p, hdr_end, st)) return false;
            const bool want = (col_idx >= 64) || (((col_mask >> col_idx) & 1ULL) != 0ULL);
            SqliteCellVal cv{};
            if (!want) {
                uint64_t skip = 0;
                if (st == 0 || st == 8 || st == 9) {
                    skip = 0;
                } else if (st <= 4) {
                    skip = st;
                } else if (st == 5) {
                    skip = 6;
                } else if (st == 6 || st == 7) {
                    skip = 8;
                } else if (st >= 12) {
                    skip = (st - 12ULL) >> 1;
                } else {
                    return false;
                }
                if (skip > static_cast<size_t>(end - body)) return false;
                body += skip;
                vals.push_back(cv);
                ++col_idx;
                continue;
            }
            if (st == 0) {
                cv.kind = SqliteCellVal::Kind::Null;
            } else if (st == 8) {
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = 0;
            } else if (st == 9) {
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = 1;
            } else if (st == 1) {
                if (1U > static_cast<size_t>(end - body)) return false;
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = static_cast<int8_t>(*body++);
            } else if (st == 2) {
                if (2U > static_cast<size_t>(end - body)) return false;
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = static_cast<int16_t>(read_be16(body));
                body += 2;
            } else if (st == 3) {
                if (3U > static_cast<size_t>(end - body)) return false;
                int32_t v = (static_cast<int32_t>(static_cast<int8_t>(body[0])) << 16) |
                            (static_cast<int32_t>(body[1]) << 8) | static_cast<int32_t>(body[2]);
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = v;
                body += 3;
            } else if (st == 4) {
                if (4U > static_cast<size_t>(end - body)) return false;
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = static_cast<int32_t>(read_be32(body));
                body += 4;
            } else if (st == 5) {
                if (6U > static_cast<size_t>(end - body)) return false;
                int64_t v = (static_cast<int64_t>(static_cast<int8_t>(body[0])) << 40) |
                            (static_cast<int64_t>(body[1]) << 32) |
                            (static_cast<int64_t>(read_be32(body + 2)));
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = v;
                body += 6;
            } else if (st == 6) {
                if (8U > static_cast<size_t>(end - body)) return false;
                cv.kind = SqliteCellVal::Kind::Int;
                cv.i = static_cast<int64_t>(read_be64(body));
                body += 8;
            } else if (st == 7) {
                if (8U > static_cast<size_t>(end - body)) return false;
                cv.kind = SqliteCellVal::Kind::Float;
                cv.d = std::bit_cast<double>(read_be64(body));
                body += 8;
            } else if (st >= 12) {
                const uint64_t n = (st - 12ULL) >> 1;
                if (n > static_cast<size_t>(end - body)) return false;
                cv.kind = ((st & 1ULL) == 0) ? SqliteCellVal::Kind::Blob : SqliteCellVal::Kind::Text;
                cv.ptr = body;
                cv.len = static_cast<uint32_t>(n);
                body += n;
            } else {
                return false;  // reserved serial types 10/11
            }
            vals.push_back(cv);
            ++col_idx;
        }
        // SQLite ALTER TABLE ADD COLUMN (without DEFAULT) leaves old rows with fewer stored
        // columns; trailing schema columns evaluate to SQLITE_NULL.
        while (max_col_needed >= 0 && col_idx <= max_col_needed) {
            vals.push_back(SqliteCellVal{});
            ++col_idx;
        }
        return true;
    }

    template <typename Fn>
    [[nodiscard]] bool scan_table_leaf_buf(
        const uint8_t* pg,
        uint32_t pgno,
        Fn& fn,
        int max_col_needed,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals,
        bool& stopped) const {
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint16_t n_cells = read_be16(pg + hdr + 3);
        if (hdr + 8 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
        const uint8_t* ptrs = pg + hdr + 8;
        const uint8_t* pend = pg + usable_size_;
        const uint32_t max_local = usable_size_ - 35U;
        for (uint16_t i = 0; i < n_cells; ++i) {
            const uint32_t coff = read_be16(ptrs + i * 2);
            if (coff + 2U > usable_size_) return false;
            const uint8_t* p = pg + coff;
            uint64_t psz = 0, rid_u = 0;
            if (!read_varint_adv(p, pend, psz) || !read_varint_adv(p, pend, rid_u)) return false;
            const uint8_t* rec = nullptr;
            uint32_t rec_len = 0;
            if (psz <= max_local) [[likely]] {
                if (p + psz > pend) return false;
                rec = p;
                rec_len = static_cast<uint32_t>(psz);
            } else if (!extract_payload(p, pend, psz, /*is_index=*/false, overflow_buf, rec, rec_len)) {
                return false;
            }
            if (!decode_record(rec, rec_len, vals, max_col_needed)) return false;
            if (!fn(static_cast<int64_t>(rid_u), vals.data(), static_cast<int>(vals.size()))) {
                stopped = true;
                return true;
            }
        }
        return true;
    }

    template <typename Fn>
    [[nodiscard]] bool scan_table_page(
        uint32_t pgno,
        int depth,
        Fn& fn,
        int max_col_needed,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals,
        bool& stopped) const {
        if (depth > 24 || pgno == 0 || pgno > page_count_) return false;
        const uint8_t* pg = page_ptr(pgno);
        if (!pg) return false;
        // In pread mode, reading overflow pages inside extract_payload (or child recursion) can
        // evict the same direct-mapped cache slot (`ovf_pgno % 1024 == pgno % 1024`). Copy the
        // current page into a private buffer so `pg` and `ptrs` stay immutable for this frame.
        uint8_t page_stack[4096];
        std::vector<uint8_t> page_heap;
        if (data_ == nullptr) {
            if (page_size_ <= sizeof(page_stack)) [[likely]] {
                std::memcpy(page_stack, pg, page_size_);
                pg = page_stack;
            } else {
                page_heap.assign(pg, pg + page_size_);
                pg = page_heap.data();
            }
        }
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint8_t ptype = pg[hdr];
        const uint16_t n_cells = read_be16(pg + hdr + 3);

        if (ptype == 0x05) {
            if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
            const uint8_t* ptrs = pg + hdr + 12;
            std::vector<uint32_t> children;
            children.reserve(static_cast<size_t>(n_cells) + 1U);
            for (uint16_t i = 0; i < n_cells; ++i) {
                const uint32_t coff = read_be16(ptrs + i * 2);
                if (coff + 4U > usable_size_) return false;
                children.push_back(read_be32(pg + coff));
            }
            children.push_back(read_be32(pg + hdr + 8));
#if !defined(_WIN32)
            if (data_ == nullptr && fd_ >= 0 && children.size() >= 2 && depth < 8) {
                thread_local std::vector<uint8_t> tl_scan_run_bufs[8];
                std::vector<uint8_t>& run_buf = tl_scan_run_bufs[depth];
                size_t ci = 0;
                const size_t nc = children.size();
                while (ci < nc) {
                    const uint32_t p0 = children[ci];
                    uint32_t p_last = p0;
                    size_t run = 1;
                    while (ci + run < nc) {
                        const uint32_t nxt = children[ci + run];
                        if (nxt > p_last && (nxt - p_last) <= 3U && (nxt - p0 + 1U) <= 64U) {
                            p_last = nxt;
                            ++run;
                        } else {
                            break;
                        }
                    }
                    const uint32_t span = p_last - p0 + 1U;
                    if (run >= 2 && p0 >= 1 && p_last <= page_count_) {
                        const size_t total_b = static_cast<size_t>(span) * static_cast<size_t>(page_size_);
                        const size_t off = static_cast<size_t>(p0 - 1) * static_cast<size_t>(page_size_);
                        if (off + total_b <= file_size_) {
                            if (run_buf.size() < total_b) run_buf.resize(total_b);
                            size_t got = 0;
                            bool read_ok = true;
                            while (got < total_b) {
                                const ssize_t r = ::pread(
                                    fd_, run_buf.data() + got, total_b - got, static_cast<off_t>(off + got));
                                if (r > 0) got += static_cast<size_t>(r);
                                else if (r < 0 && errno == EINTR) continue;
                                else { read_ok = false; break; }
                            }
                            if (!read_ok) return false;
                            for (size_t k = 0; k < run; ++k) {
                                const uint32_t cpg = children[ci + k];
                                const uint8_t* cbuf =
                                    run_buf.data() + static_cast<size_t>(cpg - p0) * static_cast<size_t>(page_size_);
                                const uint32_t chdr = (cpg == 1) ? 100U : 0U;
                                if (chdr + 8 > usable_size_) return false;
                                if (cbuf[chdr] == 0x0D) {
                                    if (!scan_table_leaf_buf(cbuf, cpg, fn, max_col_needed, overflow_buf, vals, stopped)) {
                                        return false;
                                    }
                                    if (stopped) return true;
                                } else {
                                    if (!scan_table_page(cpg, depth + 1, fn, max_col_needed, overflow_buf, vals, stopped)) {
                                        return false;
                                    }
                                    if (stopped) return true;
                                }
                            }
                            ci += run;
                            continue;
                        }
                    }
                    if (!scan_table_page(children[ci], depth + 1, fn, max_col_needed, overflow_buf, vals, stopped)) {
                        return false;
                    }
                    if (stopped) return true;
                    ++ci;
                }
                return true;
            }
#endif
            for (uint32_t child : children) {
                if (!scan_table_page(child, depth + 1, fn, max_col_needed, overflow_buf, vals, stopped)) {
                    return false;
                }
                if (stopped) return true;
            }
            return true;
        }
        if (ptype == 0x0D) {
            uint8_t leaf_stack[4096];
            std::vector<uint8_t> leaf_heap;
            if (data_ == nullptr) {
                if (page_size_ <= sizeof(leaf_stack)) [[likely]] {
                    std::memcpy(leaf_stack, pg, page_size_);
                    pg = leaf_stack;
                } else {
                    leaf_heap.assign(pg, pg + page_size_);
                    pg = leaf_heap.data();
                }
            }
            return scan_table_leaf_buf(pg, pgno, fn, max_col_needed, overflow_buf, vals, stopped);
        }
        return false;
    }

    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_table_rowids_leaf_buf(
        const uint8_t* leaf_pg,
        uint32_t pgno,
        const std::pair<int64_t, Tag>* sorted_items,
        size_t lo_item,
        size_t hi_item,
        Fn& fn,
        int max_col_needed,
        uint64_t col_mask,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals) const {
        const uint32_t leaf_hdr = (pgno == 1) ? 100U : 0U;
        if (leaf_hdr + 8 > usable_size_) return false;
        const uint16_t leaf_ncells = read_be16(leaf_pg + leaf_hdr + 3);
        if (leaf_hdr + 8 + static_cast<uint32_t>(leaf_ncells) * 2 > usable_size_) return false;
        if (leaf_ncells == 0) return true;

        const uint8_t* ptrs = leaf_pg + leaf_hdr + 8;
        const uint8_t* pend = leaf_pg + usable_size_;
        const uint32_t max_local = usable_size_ - 35U;

        uint32_t cursor = 0;
        {
            const int64_t first_rid = sorted_items[lo_item].first;
            uint32_t lo = 0, hi = leaf_ncells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const uint32_t coff = read_be16(ptrs + mid * 2U);
                if (coff + 2U > usable_size_) return false;
                const uint8_t* p = leaf_pg + coff;
                uint64_t psz = 0, rid_u = 0;
                if (!read_varint_adv(p, pend, psz) || !read_varint_adv(p, pend, rid_u)) return false;
                if (static_cast<int64_t>(rid_u) < first_rid) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            cursor = lo;
        }

        size_t idx = lo_item;
        while (idx < hi_item && cursor < leaf_ncells) {
            const int64_t want = sorted_items[idx].first;
            uint32_t hit_pos = leaf_ncells;
            const uint8_t* hit_p = nullptr;
            uint64_t hit_psz = 0;

            const uint32_t coff = read_be16(ptrs + cursor * 2U);
            if (coff + 2U > usable_size_) return false;
            const uint8_t* p = leaf_pg + coff;
            uint64_t psz = 0, rid_u = 0;
            if (!read_varint_adv(p, pend, psz) || !read_varint_adv(p, pend, rid_u)) return false;
            const int64_t crid = static_cast<int64_t>(rid_u);
            if (crid == want) {
                hit_pos = cursor;
                hit_p = p;
                hit_psz = psz;
            } else if (crid < want) {
                uint32_t lo = cursor + 1U, hi = leaf_ncells;
                if (lo < hi) {
                    const uint32_t coff2 = read_be16(ptrs + lo * 2U);
                    if (coff2 + 2U > usable_size_) return false;
                    const uint8_t* p2 = leaf_pg + coff2;
                    uint64_t psz2 = 0, rid2_u = 0;
                    if (!read_varint_adv(p2, pend, psz2) || !read_varint_adv(p2, pend, rid2_u)) return false;
                    if (static_cast<int64_t>(rid2_u) == want) {
                        hit_pos = lo;
                        hit_p = p2;
                        hit_psz = psz2;
                    } else if (static_cast<int64_t>(rid2_u) < want) {
                        lo = lo + 1U;
                        while (lo < hi) {
                            const uint32_t mid = lo + ((hi - lo) >> 1);
                            const uint32_t cm = read_be16(ptrs + mid * 2U);
                            if (cm + 2U > usable_size_) return false;
                            const uint8_t* pm = leaf_pg + cm;
                            uint64_t pszm = 0, ridm_u = 0;
                            if (!read_varint_adv(pm, pend, pszm) || !read_varint_adv(pm, pend, ridm_u)) return false;
                            const int64_t rm = static_cast<int64_t>(ridm_u);
                            if (rm < want) {
                                lo = mid + 1U;
                            } else if (rm > want) {
                                hi = mid;
                            } else {
                                hit_pos = mid;
                                hit_p = pm;
                                hit_psz = pszm;
                                break;
                            }
                        }
                        if (hit_pos == leaf_ncells) cursor = lo;
                    } else {
                        cursor = lo;
                    }
                } else {
                    cursor = leaf_ncells;
                }
            }

            if (hit_pos < leaf_ncells) {
                const uint8_t* rec = nullptr;
                uint32_t rec_len = 0;
                if (hit_psz <= max_local) [[likely]] {
                    if (hit_p + hit_psz > pend) return false;
                    rec = hit_p;
                    rec_len = static_cast<uint32_t>(hit_psz);
                } else if (!extract_payload(hit_p, pend, hit_psz, /*is_index=*/false, overflow_buf, rec, rec_len)) {
                    return false;
                }
                if (!decode_record(rec, rec_len, vals, max_col_needed, col_mask)) return false;
                do {
                    fn(want, sorted_items[idx].second, vals.data(), static_cast<int>(vals.size()));
                    ++idx;
                } while (idx < hi_item && sorted_items[idx].first == want);
                cursor = hit_pos + 1U;
            } else {
                ++idx;
            }
        }
        return true;
    }

    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_table_rowids_page(
        uint32_t pgno,
        int depth,
        const std::pair<int64_t, Tag>* sorted_items,
        size_t lo_item,
        size_t hi_item,
        Fn& fn,
        int max_col_needed,
        uint64_t col_mask,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals) const {
        if (lo_item >= hi_item) return true;
        if (depth > 24 || pgno == 0 || pgno > page_count_) return false;
        const uint8_t* pg = page_ptr(pgno);
        if (!pg) return false;
        // In pread mode, reading overflow pages inside extract_payload (or child recursion) can
        // evict the same direct-mapped cache slot (`ovf_pgno % 1024 == pgno % 1024`). Copy the
        // current page into a private buffer so `pg` and `ptrs` stay immutable for this frame.
        uint8_t page_stack[4096];
        std::vector<uint8_t> page_heap;
        if (data_ == nullptr) {
            if (page_size_ <= sizeof(page_stack)) [[likely]] {
                std::memcpy(page_stack, pg, page_size_);
                pg = page_stack;
            } else {
                page_heap.assign(pg, pg + page_size_);
                pg = page_heap.data();
            }
        }
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint8_t ptype = pg[hdr];
        const uint16_t n_cells = read_be16(pg + hdr + 3);

        if (ptype == 0x0D) {
            uint8_t leaf_stack[4096];
            std::vector<uint8_t> leaf_heap;
            if (data_ == nullptr) {
                if (page_size_ <= sizeof(leaf_stack)) [[likely]] {
                    std::memcpy(leaf_stack, pg, page_size_);
                    pg = leaf_stack;
                } else {
                    leaf_heap.assign(pg, pg + page_size_);
                    pg = leaf_heap.data();
                }
            }
            return lookup_table_rowids_leaf_buf(
                pg, pgno, sorted_items, lo_item, hi_item, fn, max_col_needed, col_mask, overflow_buf, vals);
        }
        if (ptype != 0x05) return false;
        if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
        const uint8_t* ptrs = pg + hdr + 12;
        const uint8_t* pend = pg + usable_size_;

        struct ChildJob {
            uint32_t child_pg;
            size_t sub_lo;
            size_t sub_hi;
        };
        std::vector<ChildJob> jobs;
        jobs.reserve(std::min<size_t>(static_cast<size_t>(n_cells) + 1U, hi_item - lo_item));

        size_t cur = lo_item;
        uint32_t cell_lo = 0;
        while (cur < hi_item) {
            const int64_t want = sorted_items[cur].first;
            uint32_t lo = cell_lo, hi = n_cells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const uint32_t coff = read_be16(ptrs + mid * 2U);
                if (coff + 5U > usable_size_) return false;
                uint64_t key_u = 0;
                if (!read_varint(pg + coff + 4, pend, key_u)) return false;
                if (want <= static_cast<int64_t>(key_u)) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if (lo < n_cells) {
                const uint32_t coff = read_be16(ptrs + lo * 2U);
                if (coff + 5U > usable_size_) return false;
                const uint32_t cpg = read_be32(pg + coff);
                uint64_t sep_u = 0;
                if (!read_varint(pg + coff + 4, pend, sep_u)) return false;
                const int64_t sep_key = static_cast<int64_t>(sep_u);
                size_t sub_end = cur + 1;
                while (sub_end < hi_item && sorted_items[sub_end].first <= sep_key) {
                    ++sub_end;
                }
                jobs.push_back(ChildJob{cpg, cur, sub_end});
                cur = sub_end;
                cell_lo = lo + 1;
            } else {
                const uint32_t rchild = read_be32(pg + hdr + 8);
                jobs.push_back(ChildJob{rchild, cur, hi_item});
                break;
            }
        }

#if !defined(_WIN32)
        // Coalesce strictly contiguous ascending leaf-page runs (nxt == p_last + 1, up to 64 pages = 256 KB)
        // into one ::pread()! Never bridge gaps (>1 page) because 10Hz subsampled queries skip alternate
        // 20Hz frames and gap-bridging would double memory bandwidth across threads.
        if (data_ == nullptr && fd_ >= 0 && jobs.size() >= 2 && depth < 8) {
            thread_local std::vector<uint8_t> tl_rowid_run_bufs[8];
            std::vector<uint8_t>& run_buf = tl_rowid_run_bufs[depth];
            size_t ji = 0;
            const size_t nj = jobs.size();
            while (ji < nj) {
                const uint32_t p0 = jobs[ji].child_pg;
                uint32_t p_last = p0;
                size_t run = 1;
                while (ji + run < nj) {
                    const uint32_t nxt = jobs[ji + run].child_pg;
                    if (nxt == p_last + 1U && run < 64U) {
                        p_last = nxt;
                        ++run;
                    } else {
                        break;
                    }
                }
                if (run >= 2 && p0 >= 1 && p_last <= page_count_) {
                    const size_t total_b = run * static_cast<size_t>(page_size_);
                    const size_t off = static_cast<size_t>(p0 - 1) * static_cast<size_t>(page_size_);
                    if (off + total_b <= file_size_) {
                        if (run_buf.size() < total_b) run_buf.resize(total_b);
                        size_t got = 0;
                        bool read_ok = true;
                        while (got < total_b) {
                            const ssize_t r = ::pread(
                                fd_, run_buf.data() + got, total_b - got, static_cast<off_t>(off + got));
                            if (r > 0) got += static_cast<size_t>(r);
                            else if (r < 0 && errno == EINTR) continue;
                            else { read_ok = false; break; }
                        }
                        if (!read_ok) return false;
                        for (size_t k = 0; k < run; ++k) {
                            const auto& jb = jobs[ji + k];
                            const uint8_t* cbuf =
                                run_buf.data() + k * static_cast<size_t>(page_size_);
                            const uint32_t chdr = (jb.child_pg == 1) ? 100U : 0U;
                            if (chdr + 8 > usable_size_) return false;
                            if (cbuf[chdr] == 0x0D) {
                                if (!lookup_table_rowids_leaf_buf(
                                        cbuf, jb.child_pg, sorted_items, jb.sub_lo, jb.sub_hi,
                                        fn, max_col_needed, col_mask, overflow_buf, vals)) {
                                    return false;
                                }
                            } else {
                                if (!lookup_table_rowids_page(
                                        jb.child_pg, depth + 1, sorted_items, jb.sub_lo, jb.sub_hi,
                                        fn, max_col_needed, col_mask, overflow_buf, vals)) {
                                    return false;
                                }
                            }
                        }
                        ji += run;
                        continue;
                    }
                }
                const auto& jb = jobs[ji];
                if (!lookup_table_rowids_page(
                        jb.child_pg, depth + 1, sorted_items, jb.sub_lo, jb.sub_hi,
                        fn, max_col_needed, col_mask, overflow_buf, vals)) {
                    return false;
                }
                ++ji;
            }
            return true;
        }
#endif
        for (const auto& jb : jobs) {
            if (!lookup_table_rowids_page(
                    jb.child_pg, depth + 1, sorted_items, jb.sub_lo, jb.sub_hi,
                    fn, max_col_needed, col_mask, overflow_buf, vals)) {
                return false;
            }
        }
        return true;
    }

    static inline int compare_key_to_token16(const SqliteCellVal& k, const Token16& target) noexcept {
        if (k.kind != SqliteCellVal::Kind::Blob) {
            return -1;
        }
        uint8_t tb[16];
        const uint32_t tlen = target.to_bytes(tb);
        const uint32_t min_len = std::min(k.len, tlen);
        if (min_len > 0) {
            const int c = std::memcmp(k.ptr, tb, min_len);
            if (c != 0) return c;
        }
        if (k.len < tlen) return -1;
        if (k.len > tlen) return 1;
        return 0;
    }

    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_index_blobs_leaf_buf(
        const uint8_t* pg,
        uint32_t pgno,
        const std::pair<Token16, Tag>* sorted_keys,
        size_t lo_item,
        size_t hi_item,
        Fn& fn,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals) const {
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint16_t n_cells = read_be16(pg + hdr + 3);
        if (hdr + 8 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
        if (n_cells == 0) return true;
        const uint8_t* ptrs = pg + hdr + 8;
        const uint8_t* pend = pg + usable_size_;
        const uint32_t max_local = ((usable_size_ - 12U) * 64U) / 255U - 23U;

        auto decode_leaf_fast = [&](uint32_t ci, const uint8_t*& kptr, uint32_t& klen, int64_t& out_rid, bool& is_fast) -> bool {
            is_fast = false;
            const uint32_t coff = read_be16(ptrs + ci * 2U);
            if (coff + 2U > usable_size_) return false;
            const uint8_t* p = pg + coff;
            uint64_t psz = 0;
            if (!read_varint_adv(p, pend, psz)) return false;
            const uint8_t* rec = nullptr;
            uint32_t rec_len = 0;
            if (psz <= max_local) [[likely]] {
                if (p + psz > pend) return false;
                rec = p;
                rec_len = static_cast<uint32_t>(psz);
                // Fast path for standard 2-col SQLite BLOB index record: hdr_sz==3, st0==28(8B) or 44(16B), st1==int(1..6,8,9)
                if (rec_len >= 11U && rec[0] == 3U && (rec[1] == 28U || rec[1] == 44U)) [[likely]] {
                    const uint32_t blen = (rec[1] == 28U) ? 8U : 16U;
                    const uint8_t st1 = rec[2];
                    const uint8_t* rptr = rec + 3U + blen;
                    uint32_t rbytes = 0;
                    if (st1 == 8U || st1 == 9U) {
                        rbytes = 0U;
                    } else if (st1 >= 1U && st1 <= 4U) {
                        rbytes = st1;
                    } else if (st1 == 5U) {
                        rbytes = 6U;
                    } else if (st1 == 6U) {
                        rbytes = 8U;
                    } else {
                        rbytes = 99U;
                    }
                    if (rbytes <= 8U && 3U + blen + rbytes <= rec_len) [[likely]] {
                        kptr = rec + 3U;
                        klen = blen;
                        if (st1 == 8U) out_rid = 0;
                        else if (st1 == 9U) out_rid = 1;
                        else if (st1 == 1U) out_rid = static_cast<int8_t>(rptr[0]);
                        else if (st1 == 2U) out_rid = static_cast<int16_t>(read_be16(rptr));
                        else if (st1 == 3U) {
                            out_rid = (static_cast<int32_t>(static_cast<int8_t>(rptr[0])) << 16) |
                                      (static_cast<int32_t>(rptr[1]) << 8) | rptr[2];
                        } else if (st1 == 4U) out_rid = static_cast<int32_t>(read_be32(rptr));
                        else if (st1 == 5U) {
                            out_rid = (static_cast<int64_t>(static_cast<int8_t>(rptr[0])) << 40) |
                                      (static_cast<int64_t>(rptr[1]) << 32) |
                                      static_cast<int64_t>(read_be32(rptr + 2));
                        } else {
                            out_rid = static_cast<int64_t>(read_be64(rptr));
                        }
                        is_fast = true;
                        return true;
                    }
                }
            } else if (!extract_payload(p, pend, psz, /*is_index=*/true, overflow_buf, rec, rec_len)) {
                return false;
            }
            return decode_record(rec, rec_len, vals, -1) && vals.size() >= 2;
        };

        auto cmp_blob_to_tok = [](const uint8_t* kp, uint32_t kl, const uint8_t* tb, uint32_t tlen) noexcept -> int {
            const uint32_t ml = std::min(kl, tlen);
            if (ml > 0) {
                const int c = std::memcmp(kp, tb, ml);
                if (c != 0) return c;
            }
            return (kl < tlen) ? -1 : ((kl > tlen) ? 1 : 0);
        };

        uint32_t cell_lo = 0;
        size_t idx = lo_item;
        while (idx < hi_item && cell_lo < n_cells) {
            const Token16& want = sorted_keys[idx].first;
            uint8_t tb[16];
            const uint32_t tlen = want.to_bytes(tb);
            size_t eq_end = idx + 1;
            while (eq_end < hi_item && sorted_keys[eq_end].first == want) ++eq_end;

            uint32_t lo = cell_lo, hi = n_cells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const uint8_t* kp = nullptr;
                uint32_t kl = 0;
                int64_t rid = 0;
                bool is_fast = false;
                if (!decode_leaf_fast(mid, kp, kl, rid, is_fast)) return false;
                const int cmp = is_fast ? cmp_blob_to_tok(kp, kl, tb, tlen) : compare_key_to_token16(vals[0], want);
                if (cmp < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            uint32_t scan = lo;
            while (scan < n_cells) {
                const uint8_t* kp = nullptr;
                uint32_t kl = 0;
                int64_t rid = 0;
                bool is_fast = false;
                if (!decode_leaf_fast(scan, kp, kl, rid, is_fast)) return false;
                const int cmp = is_fast ? cmp_blob_to_tok(kp, kl, tb, tlen) : compare_key_to_token16(vals[0], want);
                if (cmp > 0) break;
                if (cmp == 0) {
                    if (!is_fast) {
                        const auto& rid_val = vals.back();
                        if (rid_val.kind != SqliteCellVal::Kind::Int) return false;
                        rid = rid_val.i;
                    }
                    for (size_t j = idx; j < eq_end; ++j) {
                        fn(rid, sorted_keys[j].second);
                    }
                }
                ++scan;
            }
            cell_lo = scan;
            idx = eq_end;
        }
        return true;
    }

    template <typename Tag, typename Fn>
    [[nodiscard]] bool lookup_index_blobs_page(
        uint32_t pgno,
        int depth,
        const std::pair<Token16, Tag>* sorted_keys,
        size_t lo_item,
        size_t hi_item,
        Fn& fn,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals) const {
        if (lo_item >= hi_item) return true;
        if (depth > 24 || pgno == 0 || pgno > page_count_) return false;
        const uint8_t* pg = page_ptr(pgno);
        if (!pg) return false;
        // In pread mode, reading overflow pages inside extract_payload (or child recursion) can
        // evict the same direct-mapped cache slot (`ovf_pgno % 1024 == pgno % 1024`). Copy the
        // current page into a private buffer so `pg` and `ptrs` stay immutable for this frame.
        uint8_t page_stack[4096];
        std::vector<uint8_t> page_heap;
        if (data_ == nullptr) {
            if (page_size_ <= sizeof(page_stack)) [[likely]] {
                std::memcpy(page_stack, pg, page_size_);
                pg = page_stack;
            } else {
                page_heap.assign(pg, pg + page_size_);
                pg = page_heap.data();
            }
        }
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint8_t ptype = pg[hdr];
        const uint16_t n_cells = read_be16(pg + hdr + 3);

        if (ptype == 0x0A) {
            uint8_t leaf_stack[4096];
            std::vector<uint8_t> leaf_heap;
            if (data_ == nullptr) {
                if (page_size_ <= sizeof(leaf_stack)) [[likely]] {
                    std::memcpy(leaf_stack, pg, page_size_);
                    pg = leaf_stack;
                } else {
                    leaf_heap.assign(pg, pg + page_size_);
                    pg = leaf_heap.data();
                }
            }
            return lookup_index_blobs_leaf_buf(pg, pgno, sorted_keys, lo_item, hi_item, fn, overflow_buf, vals);
        }
        if (ptype != 0x02) return false;
        if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;

        if (data_ == nullptr) {
            thread_local std::vector<uint8_t> tl_idx_int_bufs[25];
            auto& ibuf = tl_idx_int_bufs[depth];
            ibuf.assign(pg, pg + page_size_);
            pg = ibuf.data();
        }
        const uint8_t* ptrs = pg + hdr + 12;
        const uint8_t* pend = pg + usable_size_;
        const uint32_t max_local = ((usable_size_ - 12U) * 64U) / 255U - 23U;

        auto decode_int_cell = [&](uint32_t ci, uint32_t& out_left) -> bool {
            const uint32_t coff = read_be16(ptrs + ci * 2U);
            if (coff + 5U > usable_size_) return false;
            const uint8_t* p = pg + coff;
            out_left = read_be32(p);
            p += 4;
            uint64_t psz = 0;
            if (!read_varint_adv(p, pend, psz)) return false;
            const uint8_t* rec = nullptr;
            uint32_t rec_len = 0;
            if (psz <= max_local) [[likely]] {
                if (psz > static_cast<size_t>(pend - p)) return false;
                rec = p;
                rec_len = static_cast<uint32_t>(psz);
            } else if (!extract_payload(p, pend, psz, /*is_index=*/true, overflow_buf, rec, rec_len)) {
                return false;
            }
            return decode_record(rec, rec_len, vals, -1) && vals.size() >= 2;
        };

        size_t cur = lo_item;
        uint32_t cell_lo = 0;
        while (cur < hi_item) {
            const Token16& want = sorted_keys[cur].first;
            uint32_t lo = cell_lo, hi = n_cells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                uint32_t dummy = 0;
                if (!decode_int_cell(mid, dummy)) return false;
                if (compare_key_to_token16(vals[0], want) < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo < n_cells) {
                uint32_t left_child = 0;
                if (!decode_int_cell(lo, left_child)) return false;
                const auto rid_val = vals.back();
                const bool sep_is_blob = (vals[0].kind == SqliteCellVal::Kind::Blob);
                Token16 sep_tok{};
                const bool sep_is_tok16 = sep_is_blob && Token16::try_from_blob(vals[0].ptr, vals[0].len, sep_tok);
                std::string sep_blob_fallback;
                if (sep_is_blob && !sep_is_tok16) {
                    sep_blob_fallback.assign(reinterpret_cast<const char*>(vals[0].ptr), vals[0].len);
                }
                auto cmp_sep = [&](const Token16& q) noexcept -> int {
                    if (!sep_is_blob) return -1;
                    if (sep_is_tok16) return sep_tok.compare_bytes(q);
                    uint8_t qb[16];
                    const uint32_t qlen = q.to_bytes(qb);
                    const size_t ml = std::min<size_t>(sep_blob_fallback.size(), qlen);
                    if (ml > 0) {
                        const int c = std::memcmp(sep_blob_fallback.data(), qb, ml);
                        if (c != 0) return c;
                    }
                    return (sep_blob_fallback.size() < qlen) ? -1 : ((sep_blob_fallback.size() > qlen) ? 1 : 0);
                };

                size_t sub_end = cur;
                while (sub_end < hi_item && cmp_sep(sorted_keys[sub_end].first) >= 0) {
                    ++sub_end;
                }
                if (sub_end > cur) {
                    if (!lookup_index_blobs_page(
                            left_child, depth + 1, sorted_keys, cur, sub_end, fn, overflow_buf, vals)) {
                        return false;
                    }
                }
                size_t eq_start = sub_end;
                while (eq_start > cur && cmp_sep(sorted_keys[eq_start - 1].first) == 0) {
                    --eq_start;
                }
                if (eq_start < sub_end) {
                    if (rid_val.kind != SqliteCellVal::Kind::Int) return false;
                    for (size_t j = eq_start; j < sub_end; ++j) {
                        fn(rid_val.i, sorted_keys[j].second);
                    }
                }
                if (data_ == nullptr && depth >= 16) {
                    pg = page_ptr(pgno);
                    if (!pg) return false;
                    ptrs = pg + hdr + 12;
                    pend = pg + usable_size_;
                }
                cur = eq_start;
                cell_lo = lo + 1;
            } else {
                const uint32_t rchild = read_be32(pg + hdr + 8);
                return lookup_index_blobs_page(
                    rchild, depth + 1, sorted_keys, cur, hi_item, fn, overflow_buf, vals);
            }
        }
        return true;
    }

    template <typename MatchFn, typename RowFn>
    [[nodiscard]] bool scan_table_filter_blob_leaf_buf(
        const uint8_t* pg,
        uint32_t pgno,
        int filter_col,
        int max_col_needed,
        MatchFn& match_fn,
        RowFn& row_fn,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals,
        bool& stopped) const {
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint16_t n_cells = read_be16(pg + hdr + 3);
        if (hdr + 8 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
        const uint8_t* ptrs = pg + hdr + 8;
        const uint8_t* pend = pg + usable_size_;
        const uint32_t max_local = usable_size_ - 35U;
        for (uint16_t i = 0; i < n_cells; ++i) {
            const uint32_t coff = read_be16(ptrs + i * 2);
            if (coff + 2U > usable_size_) return false;
            const uint8_t* p = pg + coff;
            uint64_t psz = 0, rid_u = 0;
            if (!read_varint_adv(p, pend, psz) || !read_varint_adv(p, pend, rid_u)) return false;
            const uint8_t* rec = nullptr;
            uint32_t rec_len = 0;
            if (psz <= max_local) [[likely]] {
                if (p + psz > pend) return false;
                rec = p;
                rec_len = static_cast<uint32_t>(psz);
            } else {
                if (!extract_payload(p, pend, psz, /*is_index=*/false, overflow_buf, rec, rec_len)) {
                    return false;
                }
            }
            const uint8_t* rp = rec;
            const uint8_t* rend = rec + rec_len;
            const uint8_t* fptr = nullptr;
            uint32_t flen = 0;
            bool fis_blob = false;
            bool ok_hdr = true;
            // Fast path for the common 1-byte header + fixed 8-byte (28) or 16-byte (44) BLOB col0/col1 layout
            if (filter_col == 0 && rec_len >= 12U && rec[0] >= 2U && rec[0] < 128U &&
                rec[1] == 28U && static_cast<uint32_t>(rec[0]) + 8U <= rec_len) [[likely]] {
                fis_blob = true;
                fptr = rec + rec[0];
                flen = 8U;
            } else if (filter_col == 0 && rec_len >= 20U && rec[0] >= 2U && rec[0] < 128U &&
                       rec[1] == 44U && static_cast<uint32_t>(rec[0]) + 16U <= rec_len) {
                fis_blob = true;
                fptr = rec + rec[0];
                flen = 16U;
            } else if (filter_col == 1 && rec_len >= 20U && rec[0] >= 3U && rec[0] < 128U &&
                rec[1] == 28U && rec[2] == 28U && static_cast<uint32_t>(rec[0]) + 16U <= rec_len) [[likely]] {
                fis_blob = true;
                fptr = rec + rec[0] + 8U;
                flen = 8U;
            } else if (filter_col == 1 && rec_len >= 36U && rec[0] >= 3U && rec[0] < 128U &&
                       rec[1] == 44U && rec[2] == 44U && static_cast<uint32_t>(rec[0]) + 32U <= rec_len) {
                fis_blob = true;
                fptr = rec + rec[0] + 16U;
                flen = 16U;
            } else {
                uint64_t hdr_sz = 0;
                if (!read_varint_adv(rp, rend, hdr_sz) || hdr_sz == 0 || hdr_sz > rec_len) return false;
                const uint8_t* hdr_end = rec + hdr_sz;
                const uint8_t* body = hdr_end;
                for (int ci = 0; ci <= filter_col; ++ci) {
                    if (rp >= hdr_end) {
                        ok_hdr = false;
                        break;
                    }
                    uint64_t st = 0;
                    if (!read_varint_adv(rp, hdr_end, st)) return false;
                    uint64_t nbytes = 0;
                    if (st == 0 || st == 8 || st == 9) {
                        nbytes = 0;
                    } else if (st <= 4) {
                        nbytes = st;
                    } else if (st == 5) {
                        nbytes = 6;
                    } else if (st == 6 || st == 7) {
                        nbytes = 8;
                    } else if (st >= 12) {
                        nbytes = (st - 12ULL) >> 1;
                    } else {
                        return false;
                    }
                    if (nbytes > static_cast<size_t>(rend - body)) return false;
                    if (ci == filter_col) {
                        fis_blob = (st >= 12 && (st & 1ULL) == 0);
                        fptr = body;
                        flen = static_cast<uint32_t>(nbytes);
                    }
                    body += nbytes;
                }
            }
            if (!ok_hdr || !fis_blob || !match_fn(fptr, flen)) [[likely]] {
                continue;
            }
            if (!decode_record(rec, rec_len, vals, max_col_needed)) return false;
            if (!row_fn(static_cast<int64_t>(rid_u), vals.data(), static_cast<int>(vals.size()))) {
                stopped = true;
                return true;
            }
        }
        return true;
    }

    template <typename MatchFn, typename RowFn>
    [[nodiscard]] bool scan_table_filter_blob_page(
        uint32_t pgno,
        int depth,
        int filter_col,
        int max_col_needed,
        MatchFn& match_fn,
        RowFn& row_fn,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals,
        bool& stopped) const {
        if (depth > 24 || pgno == 0 || pgno > page_count_) return false;
        const uint8_t* pg = page_ptr(pgno);
        if (!pg) return false;
        // In pread mode, reading overflow pages inside extract_payload (or child recursion) can
        // evict the same direct-mapped cache slot (`ovf_pgno % 1024 == pgno % 1024`). Copy the
        // current page into a private buffer so `pg` and `ptrs` stay immutable for this frame.
        uint8_t page_stack[4096];
        std::vector<uint8_t> page_heap;
        if (data_ == nullptr) {
            if (page_size_ <= sizeof(page_stack)) [[likely]] {
                std::memcpy(page_stack, pg, page_size_);
                pg = page_stack;
            } else {
                page_heap.assign(pg, pg + page_size_);
                pg = page_heap.data();
            }
        }
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint8_t ptype = pg[hdr];
        const uint16_t n_cells = read_be16(pg + hdr + 3);

        if (ptype == 0x05) {
            if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
            const uint8_t* ptrs = pg + hdr + 12;
            std::vector<uint32_t> children;
            children.reserve(static_cast<size_t>(n_cells) + 1U);
            for (uint16_t i = 0; i < n_cells; ++i) {
                const uint32_t coff = read_be16(ptrs + i * 2);
                if (coff + 4U > usable_size_) return false;
                children.push_back(read_be32(pg + coff));
            }
            children.push_back(read_be32(pg + hdr + 8));
#if !defined(_WIN32)
            // In pread mode, batch ascending runs with gaps <= 2 pages (up to 32 pages = 128 KB) using a depth-indexed reusable buffer!
            if (data_ == nullptr && fd_ >= 0 && children.size() >= 2 && depth < 8) {
                thread_local std::vector<uint8_t> tl_run_bufs[8];
                std::vector<uint8_t>& run_buf = tl_run_bufs[depth];
                size_t ci = 0;
                const size_t nc = children.size();
                while (ci < nc) {
                    const uint32_t p0 = children[ci];
                    uint32_t p_last = p0;
                    size_t run = 1;
                    while (ci + run < nc) {
                        const uint32_t nxt = children[ci + run];
                        if (nxt > p_last && (nxt - p_last) <= 3U && (nxt - p0 + 1U) <= 32U) {
                            p_last = nxt;
                            ++run;
                        } else {
                            break;
                        }
                    }
                    const uint32_t span = p_last - p0 + 1U;
                    if (run >= 2 && p0 >= 1 && p_last <= page_count_) {
                        const size_t total_b = static_cast<size_t>(span) * static_cast<size_t>(page_size_);
                        const size_t off = static_cast<size_t>(p0 - 1) * static_cast<size_t>(page_size_);
                        if (off + total_b <= file_size_) {
                            if (run_buf.size() < total_b) run_buf.resize(total_b);
                            size_t got = 0;
                            bool read_ok = true;
                            while (got < total_b) {
                                const ssize_t r = ::pread(
                                    fd_, run_buf.data() + got, total_b - got, static_cast<off_t>(off + got));
                                if (r > 0) got += static_cast<size_t>(r);
                                else if (r < 0 && errno == EINTR) continue;
                                else { read_ok = false; break; }
                            }
                            if (!read_ok) return false;
                            for (size_t k = 0; k < run; ++k) {
                                const uint32_t cpg = children[ci + k];
                                const uint8_t* cbuf =
                                    run_buf.data() + static_cast<size_t>(cpg - p0) * static_cast<size_t>(page_size_);
                                const uint32_t chdr = (cpg == 1) ? 100U : 0U;
                                if (chdr + 8 > usable_size_) return false;
                                if (cbuf[chdr] == 0x0D) {
                                    if (!scan_table_filter_blob_leaf_buf(
                                            cbuf, cpg, filter_col, max_col_needed,
                                            match_fn, row_fn, overflow_buf, vals, stopped)) {
                                        return false;
                                    }
                                    if (stopped) return true;
                                } else {
                                    if (!scan_table_filter_blob_page(
                                            cpg, depth + 1, filter_col, max_col_needed,
                                            match_fn, row_fn, overflow_buf, vals, stopped)) {
                                        return false;
                                    }
                                    if (stopped) return true;
                                }
                            }
                            ci += run;
                            continue;
                        }
                    }
                    if (!scan_table_filter_blob_page(
                            children[ci], depth + 1, filter_col, max_col_needed,
                            match_fn, row_fn, overflow_buf, vals, stopped)) {
                        return false;
                    }
                    if (stopped) return true;
                    ++ci;
                }
                return true;
            }
#endif
            for (uint32_t child : children) {
                if (!scan_table_filter_blob_page(
                        child, depth + 1, filter_col, max_col_needed,
                        match_fn, row_fn, overflow_buf, vals, stopped)) {
                    return false;
                }
                if (stopped) return true;
            }
            return true;
        }
        if (ptype == 0x0D) {
            uint8_t leaf_stack[4096];
            std::vector<uint8_t> leaf_heap;
            if (data_ == nullptr) {
                if (page_size_ <= sizeof(leaf_stack)) [[likely]] {
                    std::memcpy(leaf_stack, pg, page_size_);
                    pg = leaf_stack;
                } else {
                    leaf_heap.assign(pg, pg + page_size_);
                    pg = leaf_heap.data();
                }
            }
            return scan_table_filter_blob_leaf_buf(
                pg, pgno, filter_col, max_col_needed, match_fn, row_fn, overflow_buf, vals, stopped);
        }
        return false;
    }

    // Compare SQLite storage class & value of cell col0 against target BLOB.
    // SQLite sort order: NULL < Int/Float < TEXT < BLOB.
    // Returns <0 if cell_key < target_blob, 0 if equal BLOB, >0 if cell_key > target_blob.
    static inline int compare_key_to_blob(const SqliteCellVal& k, std::string_view target) noexcept {
        if (k.kind != SqliteCellVal::Kind::Blob) {
            return -1;  // NULL, numeric, TEXT all sort strictly before BLOB in SQLite
        }
        const size_t min_len = std::min(static_cast<size_t>(k.len), target.size());
        if (min_len > 0) {
            const int c = std::memcmp(k.ptr, target.data(), min_len);
            if (c != 0) return c;
        }
        if (k.len < target.size()) return -1;
        if (k.len > target.size()) return 1;
        return 0;
    }

    template <typename Fn>
    [[nodiscard]] bool search_index_blob_page(
        uint32_t pgno,
        int depth,
        std::string_view target,
        Fn& fn,
        std::vector<uint8_t>& overflow_buf,
        FastCellBuf& vals,
        bool& stop) const {
        if (depth > 24 || pgno == 0 || pgno > page_count_) return false;
        const uint8_t* pg = page_ptr(pgno);
        if (!pg) return false;
        // In pread mode, reading overflow pages inside extract_payload (or child recursion) can
        // evict the same direct-mapped cache slot (`ovf_pgno % 1024 == pgno % 1024`). Copy the
        // current page into a private buffer so `pg` and `ptrs` stay immutable for this frame.
        uint8_t page_stack[4096];
        std::vector<uint8_t> page_heap;
        if (data_ == nullptr) {
            if (page_size_ <= sizeof(page_stack)) [[likely]] {
                std::memcpy(page_stack, pg, page_size_);
                pg = page_stack;
            } else {
                page_heap.assign(pg, pg + page_size_);
                pg = page_heap.data();
            }
        }
        const uint32_t hdr = (pgno == 1) ? 100U : 0U;
        if (hdr + 8 > usable_size_) return false;
        const uint8_t ptype = pg[hdr];
        const uint16_t n_cells = read_be16(pg + hdr + 3);
        const uint8_t* pend = pg + usable_size_;

        auto decode_idx_cell = [&](const uint8_t* cell_p, bool is_interior, uint32_t& left_child) -> bool {
            const uint8_t* p = cell_p;
            if (is_interior) {
                if (p + 4 > pend) return false;
                left_child = read_be32(p);
                p += 4;
            }
            uint64_t psz = 0;
            if (!read_varint_adv(p, pend, psz)) return false;
            const uint8_t* rec = nullptr;
            uint32_t rec_len = 0;
            if (!extract_payload(p, pend, psz, /*is_index=*/true, overflow_buf, rec, rec_len)) return false;
            return decode_record(rec, rec_len, vals, -1);
        };

        if (ptype == 0x02) {
            if (hdr + 12 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
            const uint8_t* ptrs = pg + hdr + 12;
            // Binary search for first cell with key >= target
            uint32_t lo = 0, hi = n_cells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const uint32_t coff = read_be16(ptrs + mid * 2);
                if (coff + 5U > usable_size_) return false;
                uint32_t dummy = 0;
                if (!decode_idx_cell(pg + coff, true, dummy) || vals.size() < 2) return false;
                if (compare_key_to_blob(vals[0], target) < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            // Visit left child of `lo`, then emit matching separator cells and their children
            // until a separator cell has key > target.
            for (uint32_t i = lo; i < n_cells; ++i) {
                const uint32_t coff = read_be16(ptrs + i * 2);
                if (coff + 5U > usable_size_) return false;
                uint32_t left_child = 0;
                if (!decode_idx_cell(pg + coff, true, left_child) || vals.size() < 2) return false;
                const int cmp = compare_key_to_blob(vals[0], target);
                const auto rid_val = vals.back();
                if (!search_index_blob_page(left_child, depth + 1, target, fn, overflow_buf, vals, stop)) {
                    return false;
                }
                if (stop) return true;
                if (cmp > 0) {
                    return true;
                }
                if (cmp == 0) {
                    if (rid_val.kind != SqliteCellVal::Kind::Int) return false;
                    if (!fn(rid_val.i)) {
                        stop = true;
                        return true;
                    }
                }
            }
            const uint32_t rchild = read_be32(pg + hdr + 8);
            return search_index_blob_page(rchild, depth + 1, target, fn, overflow_buf, vals, stop);
        }
        if (ptype == 0x0A) {
            if (hdr + 8 + static_cast<uint32_t>(n_cells) * 2 > usable_size_) return false;
            const uint8_t* ptrs = pg + hdr + 8;
            uint32_t lo = 0, hi = n_cells;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                const uint32_t coff = read_be16(ptrs + mid * 2);
                if (coff + 2U > usable_size_) return false;
                uint32_t dummy = 0;
                if (!decode_idx_cell(pg + coff, false, dummy) || vals.size() < 2) return false;
                if (compare_key_to_blob(vals[0], target) < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (uint32_t i = lo; i < n_cells; ++i) {
                const uint32_t coff = read_be16(ptrs + i * 2);
                if (coff + 2U > usable_size_) return false;
                uint32_t dummy = 0;
                if (!decode_idx_cell(pg + coff, false, dummy) || vals.size() < 2) return false;
                const int cmp = compare_key_to_blob(vals[0], target);
                if (cmp > 0) break;
                if (cmp == 0) {
                    const auto& rid_val = vals.back();
                    if (rid_val.kind != SqliteCellVal::Kind::Int) return false;
                    if (!fn(rid_val.i)) {
                        stop = true;
                        return true;
                    }
                }
            }
            return true;
        }
        return false;
    }

    static inline std::string to_lower_ascii(std::string_view s) {
        std::string r;
        r.reserve(s.size());
        for (char c : s) {
            r.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return r;
    }

    static inline std::string strip_ident_quotes(std::string_view s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
        if (s.size() >= 2 &&
            ((s.front() == '"' && s.back() == '"') ||
             (s.front() == '`' && s.back() == '`') ||
             (s.front() == '[' && s.back() == ']') ||
             (s.front() == '\'' && s.back() == '\''))) {
            s.remove_prefix(1);
            s.remove_suffix(1);
        }
        return to_lower_ascii(s);
    }

    static bool parse_create_table_sql(std::string_view sql, SqliteTableSchema& out) {
        // Strip SQL comments (-- ... and /* ... */) outside quoted literals/identifiers.
        std::string cleaned;
        cleaned.reserve(sql.size());
        {
            char q = 0;
            for (size_t i = 0; i < sql.size(); ++i) {
                const char c = sql[i];
                if (q != 0) {
                    cleaned.push_back(c);
                    if (q == '[') {
                        if (c == ']') q = 0;
                    } else if (c == q) {
                        if (i + 1 < sql.size() && sql[i + 1] == q) {
                            cleaned.push_back(sql[++i]);
                        } else {
                            q = 0;
                        }
                    }
                    continue;
                }
                if (c == '-' && i + 1 < sql.size() && sql[i + 1] == '-') {
                    cleaned.push_back(' ');
                    i += 2;
                    while (i < sql.size() && sql[i] != '\n') ++i;
                    continue;
                }
                if (c == '/' && i + 1 < sql.size() && sql[i + 1] == '*') {
                    cleaned.push_back(' ');
                    i += 2;
                    while (i + 1 < sql.size() && !(sql[i] == '*' && sql[i + 1] == '/')) ++i;
                    if (i + 1 < sql.size()) ++i;
                    continue;
                }
                if (c == '\'' || c == '"' || c == '`' || c == '[') {
                    q = c;
                }
                cleaned.push_back(c);
            }
        }
        const std::string low = to_lower_ascii(cleaned);
        if (low.find("without rowid") != std::string::npos ||
            low.find("generated always") != std::string::npos ||
            low.find("virtual table") != std::string::npos) {
            out.without_rowid = true;
            return false;
        }
        const size_t lp = cleaned.find('(');
        const size_t rp = cleaned.rfind(')');
        if (lp == std::string::npos || rp == std::string::npos || rp <= lp) return false;
        std::string_view body(cleaned.data() + lp + 1, rp - lp - 1);

        // Tokenize an unquoted SQL clause into lowercase identifier/keyword tokens (skipping quoted literals).
        auto extract_keywords = [](std::string_view sv) -> std::vector<std::string> {
            std::vector<std::string> toks;
            size_t i = 0;
            while (i < sv.size()) {
                const char c = sv[i];
                if (c == '\'' || c == '"' || c == '`' || c == '[') {
                    const char endc = (c == '[') ? ']' : c;
                    ++i;
                    while (i < sv.size()) {
                        if (sv[i] == endc) {
                            if (endc != ']' && i + 1 < sv.size() && sv[i + 1] == endc) {
                                i += 2;
                                continue;
                            }
                            ++i;
                            break;
                        }
                        ++i;
                    }
                    continue;
                }
                if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
                    const size_t s = i;
                    while (i < sv.size() && (std::isalnum(static_cast<unsigned char>(sv[i])) || sv[i] == '_')) ++i;
                    toks.push_back(to_lower_ascii(sv.substr(s, i - s)));
                } else {
                    ++i;
                }
            }
            return toks;
        };

        auto has_kw = [](const std::vector<std::string>& toks, std::string_view kw) -> bool {
            for (const auto& t : toks) {
                if (t == kw) return true;
            }
            return false;
        };
        auto has_kw_pair = [](const std::vector<std::string>& toks, std::string_view a, std::string_view b) -> bool {
            for (size_t i = 0; i + 1 < toks.size(); ++i) {
                if (toks[i] == a && toks[i + 1] == b) return true;
            }
            return false;
        };

        std::vector<bool> col_is_exact_integer;
        bool first_autoindex_seen = false;

        // Split top-level comma-separated definitions (respecting parens, quotes & [...] brackets).
        int depth = 0;
        char quote = 0;
        size_t start = 0;
        auto handle_item = [&](std::string_view item) {
            while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.remove_prefix(1);
            while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.remove_suffix(1);
            if (item.empty()) return;
            const bool is_quoted =
                (item.front() == '"' || item.front() == '`' || item.front() == '[' || item.front() == '\'');
            std::string_view tok;
            if (is_quoted) {
                const char endc = (item.front() == '[') ? ']' : item.front();
                size_t close = 1;
                while (close < item.size()) {
                    if (item[close] == endc) {
                        if (endc != ']' && close + 1 < item.size() && item[close + 1] == endc) {
                            close += 2;
                            continue;
                        }
                        break;
                    }
                    ++close;
                }
                if (close >= item.size()) return;
                tok = item.substr(0, close + 1);
            } else {
                size_t k = 0;
                while (k < item.size() && !std::isspace(static_cast<unsigned char>(item[k])) && item[k] != '(') ++k;
                tok = item.substr(0, k);
            }
            const std::string cname = strip_ident_quotes(tok);

            // Only UNQUOTED leading keywords start a table-level constraint.
            if (!is_quoted &&
                (cname == "primary" || cname == "foreign" || cname == "unique" ||
                 cname == "check" || cname == "constraint")) {
                const auto kws = extract_keywords(item);
                const bool is_pk = has_kw_pair(kws, "primary", "key");
                const bool is_uniq = (!is_pk && has_kw(kws, "unique"));
                if (is_pk || is_uniq) {
                    const size_t pl = item.find('(');
                    const size_t pr = item.rfind(')');
                    bool single_col = false;
                    std::string target_col;
                    bool has_desc_or_collate = false;
                    if (pl != std::string_view::npos && pr != std::string_view::npos && pr > pl) {
                        std::string_view inside = item.substr(pl + 1, pr - pl - 1);
                        while (!inside.empty() && std::isspace(static_cast<unsigned char>(inside.front()))) {
                            inside.remove_prefix(1);
                        }
                        if (inside.find(',') == std::string_view::npos && !inside.empty()) {
                            std::string_view ctok;
                            if (inside.front() == '"' || inside.front() == '`' || inside.front() == '[' || inside.front() == '\'') {
                                const char ec = (inside.front() == '[') ? ']' : inside.front();
                                const size_t cl = inside.find(ec, 1);
                                if (cl != std::string_view::npos) ctok = inside.substr(0, cl + 1);
                            } else {
                                size_t k = 0;
                                while (k < inside.size() && !std::isspace(static_cast<unsigned char>(inside[k])) && inside[k] != '(') ++k;
                                ctok = inside.substr(0, k);
                            }
                            if (!ctok.empty()) {
                                target_col = strip_ident_quotes(ctok);
                                const auto mod_kws = extract_keywords(inside.substr(ctok.size()));
                                has_desc_or_collate = has_kw(mod_kws, "desc") || has_kw(mod_kws, "collate");
                                single_col = true;
                            }
                        }
                    }
                    bool aliased_rowid = false;
                    if (is_pk && single_col && !has_desc_or_collate && out.rowid_alias_col < 0) {
                        const int cidx = out.find_col(target_col);
                        if (cidx >= 0 && static_cast<size_t>(cidx) < col_is_exact_integer.size() &&
                            col_is_exact_integer[static_cast<size_t>(cidx)]) {
                            out.rowid_alias_col = cidx;
                            aliased_rowid = true;
                        }
                    }
                    if (!aliased_rowid && !first_autoindex_seen) {
                        first_autoindex_seen = true;
                        if (single_col && !has_desc_or_collate) {
                            out.autoindex_1_col = target_col;
                        }
                    }
                }
                return;
            }

            std::string_view rest = item.substr(tok.size());
            const auto rest_kws = extract_keywords(rest);
            if (has_kw(rest_kws, "default") || has_kw(rest_kws, "generated")) {
                out.has_defaults_or_generated = true;
            }
            // SQLite rowid alias requires the ENTIRE declared column type to be the bare single
            // token `INTEGER` (not `INTEGER(8)`, not `INTEGER UNSIGNED`, not `INT`).
            auto is_col_constraint_start = [](std::string_view w) noexcept -> bool {
                return w == "constraint" || w == "primary" || w == "not" || w == "null" ||
                       w == "unique" || w == "check" || w == "default" || w == "collate" ||
                       w == "references" || w == "generated" || w == "as";
            };
            bool is_exact_int = false;
            if (!rest_kws.empty() && rest_kws[0] == "integer") {
                // Verify nothing like `(8)` immediately follows `integer` and the next token (if any) starts a constraint.
                size_t p_after = 0;
                while (p_after < rest.size() && std::isspace(static_cast<unsigned char>(rest[p_after]))) ++p_after;
                p_after += 7;  // strlen("integer")
                while (p_after < rest.size() && std::isspace(static_cast<unsigned char>(rest[p_after]))) ++p_after;
                const bool has_type_parens = (p_after < rest.size() && rest[p_after] == '(');
                if (!has_type_parens && (rest_kws.size() == 1 || is_col_constraint_start(rest_kws[1]))) {
                    is_exact_int = true;
                }
            }
            const bool has_pk = has_kw_pair(rest_kws, "primary", "key");
            const bool has_uniq = has_kw(rest_kws, "unique");
            const bool has_desc = has_kw(rest_kws, "desc");
            const bool has_collate = has_kw(rest_kws, "collate");

            bool is_rowid_alias = false;
            if (out.rowid_alias_col < 0 && is_exact_int && has_pk && !has_desc) {
                out.rowid_alias_col = static_cast<int>(out.col_names.size());
                is_rowid_alias = true;
            }
            if ((has_uniq || (has_pk && !is_rowid_alias)) && !first_autoindex_seen) {
                first_autoindex_seen = true;
                if (!has_desc && !has_collate) {
                    out.autoindex_1_col = cname;
                }
            }
            out.col_names.push_back(cname);
            col_is_exact_integer.push_back(is_exact_int);
        };
        for (size_t i = 0; i < body.size(); ++i) {
            const char c = body[i];
            if (quote != 0) {
                if (quote == '[') {
                    if (c == ']') quote = 0;
                } else if (c == quote) {
                    if (i + 1 < body.size() && body[i + 1] == quote) {
                        ++i;
                    } else {
                        quote = 0;
                    }
                }
                continue;
            }
            if (c == '\'' || c == '"' || c == '`' || c == '[') {
                quote = c;
            } else if (c == '(') {
                ++depth;
            } else if (c == ')') {
                --depth;
            } else if (c == ',' && depth == 0) {
                handle_item(body.substr(start, i - start));
                start = i + 1;
            }
        }
        handle_item(body.substr(start));
        return !out.col_names.empty();
    }

    static void parse_create_index_sql(std::string_view sql, SqliteIndexSchema& ix) {
        if (sql.empty()) {
            ix.is_autoindex_pk = true;
            return;
        }
        const std::string low = to_lower_ascii(sql);
        if (low.find(" where ") != std::string::npos) {
            return;  // partial index: skip
        }
        const size_t lp = sql.find('(');
        const size_t rp = sql.rfind(')');
        if (lp == std::string_view::npos || rp == std::string_view::npos || rp <= lp) return;
        std::string_view inside = sql.substr(lp + 1, rp - lp - 1);
        if (inside.find(',') != std::string_view::npos || inside.find('(') != std::string_view::npos) {
            return;  // multi-column or expression index
        }
        const std::string low_in = to_lower_ascii(inside);
        if (low_in.find(" desc") != std::string::npos || low_in.find("collate") != std::string::npos) {
            return;
        }
        // Strip optional trailing "ASC"
        while (!inside.empty() && std::isspace(static_cast<unsigned char>(inside.front()))) inside.remove_prefix(1);
        size_t tok_end = 0;
        if (!inside.empty() &&
            (inside.front() == '"' || inside.front() == '`' || inside.front() == '[' || inside.front() == '\'')) {
            const char endc = (inside.front() == '[') ? ']' : inside.front();
            const size_t close = inside.find(endc, 1);
            if (close == std::string_view::npos) return;
            tok_end = close + 1;
        } else {
            while (tok_end < inside.size() && !std::isspace(static_cast<unsigned char>(inside[tok_end]))) ++tok_end;
        }
        ix.first_col = strip_ident_quotes(inside.substr(0, tok_end));
        ix.is_single_col_asc = !ix.first_col.empty();
    }

    [[nodiscard]] bool parse_header_and_schema() {
        static constexpr char kMagic[16] = "SQLite format 3";
        if (file_size_ < 100) return false;
        uint8_t hdr100[100];
        const uint8_t* h = data_;
        if (h == nullptr) {
#if !defined(_WIN32)
            size_t got = 0;
            while (got < 100) {
                const ssize_t r = ::pread(fd_, hdr100 + got, 100 - got, static_cast<off_t>(got));
                if (r > 0) got += static_cast<size_t>(r);
                else if (r < 0 && errno == EINTR) continue;
                else return false;
            }
            h = hdr100;
#else
            return false;
#endif
        }
        if (std::memcmp(h, kMagic, 16) != 0) return false;
        const uint16_t raw_ps = read_be16(h + 16);
        page_size_ = (raw_ps == 1) ? 65536U : static_cast<uint32_t>(raw_ps);
        if (page_size_ < 512U || page_size_ > 65536U || (page_size_ & (page_size_ - 1U)) != 0) return false;
        // Require non-WAL format version 1
        if (h[18] != 1 || h[19] != 1) return false;
        const uint32_t reserved = h[20];
        if (reserved >= page_size_ || page_size_ - reserved < 480U) return false;
        usable_size_ = page_size_ - reserved;
        uint32_t pcnt = read_be32(h + 28);
        if (pcnt == 0) {
            pcnt = static_cast<uint32_t>(file_size_ / page_size_);
        }
        if (pcnt == 0 || static_cast<size_t>(pcnt) * static_cast<size_t>(page_size_) > file_size_) return false;
        page_count_ = pcnt;
        const uint32_t schema_fmt = read_be32(h + 44);
        if (schema_fmt < 1 || schema_fmt > 4) return false;
        const uint32_t text_enc = read_be32(h + 56);
        if (text_enc != 1) return false;  // UTF-8 only
        if (data_ == nullptr) {
            tl_pread_cache().ensure(page_size_);
        }

        // Scan sqlite_master (rootpage 1): (type, name, tbl_name, rootpage, sql)
        bool ok = scan_table(
            1,
            [&](int64_t /*rowid*/, const SqliteCellVal* cols, int ncols) -> bool {
                if (ncols < 5) return true;
                if (cols[0].kind != SqliteCellVal::Kind::Text ||
                    cols[1].kind != SqliteCellVal::Kind::Text ||
                    cols[2].kind != SqliteCellVal::Kind::Text ||
                    cols[3].kind != SqliteCellVal::Kind::Int) {
                    return true;
                }
                const std::string_view obj_type = cols[0].sv();
                const std::string name_l = to_lower_ascii(cols[1].sv());
                const std::string tbl_l = to_lower_ascii(cols[2].sv());
                const int64_t rp = cols[3].i;
                const std::string_view sql =
                    (cols[4].kind == SqliteCellVal::Kind::Text) ? cols[4].sv() : std::string_view{};
                if (rp <= 0 || static_cast<uint64_t>(rp) > page_count_) return true;
                if (obj_type == "table") {
                    SqliteTableSchema ts{};
                    ts.rootpage = static_cast<uint32_t>(rp);
                    if (parse_create_table_sql(sql, ts)) {
                        tables_.emplace_back(name_l, std::move(ts));
                    }
                } else if (obj_type == "index") {
                    SqliteIndexSchema ix{};
                    ix.name = name_l;
                    ix.tbl_name = tbl_l;
                    ix.rootpage = static_cast<uint32_t>(rp);
                    parse_create_index_sql(sql, ix);
                    indexes_.push_back(std::move(ix));
                }
                return true;
            },
            4);
        return ok && !tables_.empty();
    }

    const uint8_t* data_{nullptr};
    int fd_{-1};
    uint64_t cache_gen_{0};
    size_t file_size_{0};
    uint32_t page_size_{0};
    uint32_t usable_size_{0};
    uint32_t page_count_{0};
    std::vector<std::pair<std::string, SqliteTableSchema>> tables_;
    std::vector<SqliteIndexSchema> indexes_;
};

}  // namespace nuplan_fast
