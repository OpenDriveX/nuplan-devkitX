// Runtime Shapely 2.x PyCapsule + libgeos_c bridge (used by bit-exact mode).
#pragma once

#include "common.hpp"

namespace nuplan_fast {

struct GeosBridge {
    int state{0};  // 0 = uninitialized, 1 = ready, -1 = unavailable

    // Shapely 2.x PyCapsule C-API slots (verified against shapely/_pygeos_api.pxd)
    PyObject* (*py_create_geom)(void* ptr, void* ctx){nullptr};
    char (*py_get_geom)(PyObject* obj, void** out){nullptr};
    void* (*py_init_ctx)(){nullptr};

    // libgeos_c reentrant C-API symbols
    void* (*geos_init_r)(){nullptr};
    void (*geos_finish_r)(void* ctx){nullptr};
    void (*geos_set_error_handler_r)(void* ctx, void (*)(const char*, void*), void*){nullptr};
    void (*geos_set_notice_handler_r)(void* ctx, void (*)(const char*, void*), void*){nullptr};
    void* (*cs_copy_from_buf)(void* ctx, const double* buf, unsigned int size, int hasZ, int hasM){nullptr};
    void* (*cs_create)(void* ctx, unsigned int size, unsigned int dims){nullptr};
    int (*cs_set_xy)(void* ctx, void* s, unsigned int idx, double x, double y){nullptr};
    int (*cs_get_x)(void* ctx, const void* s, unsigned int idx, double* val){nullptr};
    int (*cs_get_y)(void* ctx, const void* s, unsigned int idx, double* val){nullptr};
    void (*cs_destroy)(void* ctx, void* s){nullptr};

    void* (*create_point)(void* ctx, void* cs){nullptr};
    void* (*create_point_xy)(void* ctx, double x, double y){nullptr};
    void* (*create_linestring)(void* ctx, void* cs){nullptr};
    void* (*create_linearring)(void* ctx, void* cs){nullptr};
    void* (*create_polygon)(void* ctx, void* shell, void** holes, unsigned int nholes){nullptr};
    void* (*create_collection)(void* ctx, int type, void** geoms, unsigned int ngeoms){nullptr};
    void* (*geom_clone)(void* ctx, const void* g){nullptr};
    void (*geom_destroy)(void* ctx, void* g){nullptr};
    char (*is_empty)(void* ctx, const void* g){nullptr};

    void* (*buf_params_create)(void* ctx){nullptr};
    void (*buf_params_destroy)(void* ctx, void* p){nullptr};
    int (*buf_params_set_cap)(void* ctx, void* p, int style){nullptr};
    int (*buf_params_set_join)(void* ctx, void* p, int style){nullptr};
    int (*buf_params_set_mitre)(void* ctx, void* p, double lim){nullptr};
    int (*buf_params_set_quad)(void* ctx, void* p, int segs){nullptr};
    int (*buf_params_set_single)(void* ctx, void* p, int single){nullptr};
    void* (*buffer_with_params)(void* ctx, const void* g, const void* p, double width){nullptr};

    void* (*unary_union)(void* ctx, const void* g){nullptr};
    char (*intersects)(void* ctx, const void* g1, const void* g2){nullptr};
    int (*distance)(void* ctx, const void* g1, const void* g2, double* dist){nullptr};
    void* (*nearest_points)(void* ctx, const void* g1, const void* g2){nullptr};
    double (*project)(void* ctx, const void* g, const void* p){nullptr};

    // Optional GEOS STRtree + extent C-API symbols (for exact C++ tie resolution & map spatial index)
    void* (*strtree_create)(void* ctx, size_t node_capacity){nullptr};
    void (*strtree_insert)(void* ctx, void* tree, const void* g, void* item){nullptr};
    int (*strtree_build)(void* ctx, void* tree){nullptr};
    void (*strtree_query)(
        void* ctx, void* tree, const void* g, void (*callback)(void* item, void* userdata), void* userdata){nullptr};
    const void* (*strtree_nearest_generic)(
        void* ctx,
        void* tree,
        const void* item,
        const void* item_env,
        int (*dist_cb)(const void*, const void*, double*, void*),
        void* userdata){nullptr};
    void (*strtree_destroy)(void* ctx, void* tree){nullptr};
    int (*geom_get_extent)(
        void* ctx, const void* g, double* xmin, double* ymin, double* xmax, double* ymax){nullptr};

    // Optional GEOS PreparedGeometry C-API symbols (for O(log V) kind==2 distance-within checks)
    const void* (*prep_create)(void* ctx, const void* g){nullptr};
    void (*prep_destroy)(void* ctx, const void* pg){nullptr};
    char (*prep_contains_xy)(void* ctx, const void* pg, double x, double y){nullptr};
    char (*prep_dwithin)(void* ctx, const void* pg, const void* g2, double dist){nullptr};

    // Optional GEOS geometry inspection C-API symbols (for exact C++ polygon/linestring extraction)
    int (*geom_type_id)(void* ctx, const void* g){nullptr};
    int (*get_num_geometries)(void* ctx, const void* g){nullptr};
    const void* (*get_geometry_n)(void* ctx, const void* g, int n){nullptr};
    const void* (*get_exterior_ring)(void* ctx, const void* g){nullptr};
    int (*get_num_interior_rings)(void* ctx, const void* g){nullptr};
    const void* (*get_interior_ring_n)(void* ctx, const void* g, int n){nullptr};
    const void* (*get_coord_seq)(void* ctx, const void* g){nullptr};
    int (*cs_get_size)(void* ctx, const void* s, unsigned int* size){nullptr};
    int (*cs_copy_to_buf)(void* ctx, const void* s, double* buf, int hasZ, int hasM){nullptr};

    // Interned attribute strings for fast C++ slot materialization / upsert
    PyObject* str_geometry{nullptr};
    PyObject* str_center{nullptr};
    PyObject* str_x{nullptr};
    PyObject* str_y{nullptr};
    PyObject* str_heading{nullptr};
    PyObject* str_width{nullptr};
    PyObject* str_length{nullptr};
    PyObject* str_box{nullptr};
    PyObject* str_metadata{nullptr};
    PyObject* str_track_token{nullptr};
    PyObject* str_box_tag{nullptr};
    PyObject* str_idm_tag{nullptr};
    PyObject* str_idm_agent_tag{nullptr};
    PyObject* str_projected_footprint{nullptr};
    PyObject* str_tie_tag{nullptr};
    PyObject* str_time_point{nullptr};
    PyObject* str_time_us{nullptr};
    PyObject* str_car_footprint{nullptr};
    PyObject* str_rear_axle{nullptr};
    PyObject* str_dynamic_car_state{nullptr};
    PyObject* str_rear_axle_velocity_2d{nullptr};
    PyObject* str_rear_axle_acceleration_2d{nullptr};
    PyObject* str_tire_steering_angle{nullptr};
    PyObject* str_ux{nullptr};
    PyObject* str_uy{nullptr};
    PyObject* str_velocity{nullptr};
    PyObject* str_progress{nullptr};
};

extern GeosBridge g_geos;

void ensure_interned_strings() noexcept;
bool ensure_geos_bridge() noexcept;
void* get_thread_local_geos_ctx() noexcept;

void* make_coordseq_xy(void* ctx, const double* xy, unsigned int n) noexcept;
void* make_box_geos(void* ctx, double cx, double cy, double h, double width, double length, bool exact_mode = false) noexcept;
void* make_buffer_geos(void* ctx, const double* pts, Py_ssize_t k, double half_w, int cap_style = 2) noexcept;
void* make_idm_footprint_geos(
    void* ctx,
    const double* pts, Py_ssize_t k, double half_w,
    double cx, double cy, double h, double width, double length, int cap_style = 2, bool exact_mode = false) noexcept;
bool geos_nearest_dist_raw(void* ctx, const void* g1, const void* g2, double& out_dist) noexcept;
bool geos_project_xy_raw(void* ctx, const void* ls_g, double x, double y, double& out_dist) noexcept;
bool read_oriented_box(PyObject* box_obj, double& cx, double& cy, double& h, double& w, double& l) noexcept;
PyObject* materialize_slot_geos(
    void* ctx,
    Py_ssize_t idx,
    PyObject* ids_list,
    PyObject* geoms_list,
    PyObject* lazy_spec_list,
    PyObject* geom_map_dict,
    Py_ssize_t& lazy_delta,
    bool exact_mode = false) noexcept;
void* make_local_ls_geos(
    void* ctx,
    const double* q_pts,
    const std::vector<std::pair<Py_ssize_t, Py_ssize_t>>& runs) noexcept;
const void* get_cached_prepared_geos(void* ctx, PyObject* owner_py, const void* raw_g) noexcept;
struct ConfirmedHit {
    Py_ssize_t slot_idx{0};
    PyObject* gid{nullptr};
    PyObject* geom_py{nullptr};
    void* cand_g{nullptr};
};

int strtree_confirmed_dist_cb(const void* a, const void* b, double* dist, void* userdata) noexcept;

PyObject* py_geos_box_polygon(PyObject* self, PyObject* args);
PyObject* py_geos_buffer_linestring(PyObject* self, PyObject* args);
PyObject* py_geos_idm_projected_footprint(PyObject* self, PyObject* args);
PyObject* py_geos_union_pair(PyObject* self, PyObject* args);
PyObject* py_geos_nearest_distance(PyObject* self, PyObject* args);

// Zero-Point-allocation C++20 map layer spatial index over Shapely geometries
PyObject* py_geos_layer_index_create_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_contains_xy_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_containing_indices_xy_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_nearest_xy_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_distances_xy_batch_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_contains_xy_batch_c(PyObject* self, PyObject* args);
PyObject* py_geos_layer_containing_indices_xy_batch_c(PyObject* self, PyObject* args);

}  // namespace nuplan_fast
