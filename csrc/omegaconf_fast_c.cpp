// CPython C-API fast helpers for OmegaConf plain-scalar ListConfig construction, cloning,
// re-parenting, and scalar extraction (version & runtime-layout guarded in yaml_loader.py).
#include <Python.h>
#include <nanobind/nanobind.h>

#include <cstring>
#include <vector>

namespace nb = nanobind;

namespace nuplan_fast {

namespace {

struct OcFastKeys {
    bool initialized{false};
    PyObject* k_ref_type{nullptr};
    PyObject* k_object_type{nullptr};
    PyObject* k_optional{nullptr};
    PyObject* k_key{nullptr};
    PyObject* k_flags{nullptr};
    PyObject* k_flags_root{nullptr};
    PyObject* k_resolver_cache{nullptr};
    PyObject* k_val{nullptr};
    PyObject* k_metadata{nullptr};
    PyObject* k_parent{nullptr};
    PyObject* k_flags_cache{nullptr};
    PyObject* k_content{nullptr};
    PyObject* k_interp_prefix{nullptr};
};

OcFastKeys g_oc_keys;

bool ensure_oc_keys() noexcept {
    if (g_oc_keys.initialized) [[likely]] {
        return true;
    }
    auto mk = [](const char* s) -> PyObject* {
        PyObject* o = PyUnicode_InternFromString(s);
        return o;
    };
    g_oc_keys.k_ref_type = mk("ref_type");
    g_oc_keys.k_object_type = mk("object_type");
    g_oc_keys.k_optional = mk("optional");
    g_oc_keys.k_key = mk("key");
    g_oc_keys.k_flags = mk("flags");
    g_oc_keys.k_flags_root = mk("flags_root");
    g_oc_keys.k_resolver_cache = mk("resolver_cache");
    g_oc_keys.k_val = mk("_val");
    g_oc_keys.k_metadata = mk("_metadata");
    g_oc_keys.k_parent = mk("_parent");
    g_oc_keys.k_flags_cache = mk("_flags_cache");
    g_oc_keys.k_content = mk("_content");
    g_oc_keys.k_interp_prefix = mk("${");
    if (!g_oc_keys.k_ref_type || !g_oc_keys.k_object_type || !g_oc_keys.k_optional || !g_oc_keys.k_key ||
        !g_oc_keys.k_flags || !g_oc_keys.k_flags_root || !g_oc_keys.k_resolver_cache || !g_oc_keys.k_val ||
        !g_oc_keys.k_metadata || !g_oc_keys.k_parent || !g_oc_keys.k_flags_cache || !g_oc_keys.k_content ||
        !g_oc_keys.k_interp_prefix) {
        return false;
    }
    g_oc_keys.initialized = true;
    return true;
}

inline bool is_safe_dict_backed_type(PyObject* cls_obj) noexcept {
    if (!PyType_Check(cls_obj)) return false;
    auto* tp = reinterpret_cast<PyTypeObject*>(cls_obj);
    return tp->tp_itemsize == 0 && tp->tp_dictoffset != 0 && tp->tp_alloc == PyType_GenericAlloc;
}

inline bool is_plain_scalar_no_interp(PyObject* v) noexcept {
    if (PyUnicode_CheckExact(v)) [[likely]] {
        const Py_ssize_t len = PyUnicode_GET_LENGTH(v);
        if (PyUnicode_IS_ASCII(v)) [[likely]] {
            const char* data = reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(v));
            if (len == 3 && data[0] == '?' && data[1] == '?' && data[2] == '?') [[unlikely]] {
                return false;
            }
            const char* end = data + len;
            const char* cur = data;
            while (cur < end) {
                const void* found = std::memchr(cur, '$', static_cast<size_t>(end - cur));
                if (!found) [[likely]] {
                    return true;
                }
                const char* p = static_cast<const char*>(found);
                if (p + 1 < end && p[1] == '{') {
                    return false;
                }
                cur = p + 1;
            }
            return true;
        }
        const Py_ssize_t pos = PyUnicode_Find(v, g_oc_keys.k_interp_prefix, 0, len, 1);
        if (pos == -2) [[unlikely]] {
            PyErr_Clear();
            return false;
        }
        return pos < 0;
    }
    return v == Py_None || PyLong_CheckExact(v) || PyFloat_CheckExact(v) || PyBool_Check(v) ||
           PyBytes_CheckExact(v);
}

inline PyObject* alloc_plain_any_node(
    PyTypeObject* any_node_tp,
    PyTypeObject* meta_tp,
    PyObject* v,
    Py_ssize_t idx,
    PyObject* parent,
    PyObject* any_obj,
    PyObject* defaultdict_cls,
    PyObject* dict_cls) noexcept {
    PyObject* m = PyType_GenericAlloc(meta_tp, 0);
    if (!m) [[unlikely]] return nullptr;
    PyObject* md = PyObject_GenericGetDict(m, nullptr);
    if (!md) [[unlikely]] {
        Py_DECREF(m);
        return nullptr;
    }

    PyObject* py_idx = PyLong_FromSsize_t(idx);
    PyObject* flags = PyDict_New();
    PyObject* rc = PyObject_CallOneArg(defaultdict_cls, dict_cls);
    if (!py_idx || !flags || !rc) [[unlikely]] {
        Py_XDECREF(py_idx);
        Py_XDECREF(flags);
        Py_XDECREF(rc);
        Py_DECREF(md);
        Py_DECREF(m);
        return nullptr;
    }

    int err = 0;
    err |= PyDict_SetItem(md, g_oc_keys.k_ref_type, any_obj);
    err |= PyDict_SetItem(md, g_oc_keys.k_object_type, Py_None);
    err |= PyDict_SetItem(md, g_oc_keys.k_optional, Py_True);
    err |= PyDict_SetItem(md, g_oc_keys.k_key, py_idx);
    err |= PyDict_SetItem(md, g_oc_keys.k_flags, flags);
    err |= PyDict_SetItem(md, g_oc_keys.k_flags_root, Py_False);
    err |= PyDict_SetItem(md, g_oc_keys.k_resolver_cache, rc);
    Py_DECREF(py_idx);
    Py_DECREF(flags);
    Py_DECREF(rc);
    Py_DECREF(md);
    if (err != 0) [[unlikely]] {
        Py_DECREF(m);
        return nullptr;
    }

    PyObject* n = PyType_GenericAlloc(any_node_tp, 0);
    if (!n) [[unlikely]] {
        Py_DECREF(m);
        return nullptr;
    }
    PyObject* nd = PyObject_GenericGetDict(n, nullptr);
    if (!nd) [[unlikely]] {
        Py_DECREF(m);
        Py_DECREF(n);
        return nullptr;
    }
    err |= PyDict_SetItem(nd, g_oc_keys.k_val, v);
    err |= PyDict_SetItem(nd, g_oc_keys.k_metadata, m);
    err |= PyDict_SetItem(nd, g_oc_keys.k_parent, parent);
    err |= PyDict_SetItem(nd, g_oc_keys.k_flags_cache, Py_None);
    Py_DECREF(nd);
    Py_DECREF(m);
    if (err != 0) [[unlikely]] {
        Py_DECREF(n);
        return nullptr;
    }
    return n;
}

nb::object make_plain_any_nodes_py(
    nb::handle items_h,
    nb::handle parent_h,
    nb::handle any_node_cls_h,
    nb::handle meta_cls_h,
    nb::handle any_obj_h,
    nb::handle defaultdict_cls_h,
    nb::handle dict_cls_h) {
    if (!ensure_oc_keys()) {
        throw nb::python_error();
    }
    PyObject* items = items_h.ptr();
    const bool is_list = PyList_CheckExact(items);
    const bool is_tuple = !is_list && PyTuple_CheckExact(items);
    if (!is_list && !is_tuple) {
        return nb::none();
    }
    if (!is_safe_dict_backed_type(any_node_cls_h.ptr()) || !is_safe_dict_backed_type(meta_cls_h.ptr())) {
        return nb::none();
    }
    auto* any_node_tp = reinterpret_cast<PyTypeObject*>(any_node_cls_h.ptr());
    auto* meta_tp = reinterpret_cast<PyTypeObject*>(meta_cls_h.ptr());
    const Py_ssize_t n = is_list ? PyList_GET_SIZE(items) : PyTuple_GET_SIZE(items);

    // Pre-validate all items before allocating any Python objects.
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* v = is_list ? PyList_GET_ITEM(items, i) : PyTuple_GET_ITEM(items, i);
        if (!is_plain_scalar_no_interp(v)) {
            return nb::none();
        }
    }

    PyObject* out = PyList_New(n);
    if (!out) {
        throw nb::python_error();
    }
    PyObject* parent = parent_h.ptr();
    PyObject* any_obj = any_obj_h.ptr();
    PyObject* dd_cls = defaultdict_cls_h.ptr();
    PyObject* d_cls = dict_cls_h.ptr();
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* v = is_list ? PyList_GET_ITEM(items, i) : PyTuple_GET_ITEM(items, i);
        PyObject* node = alloc_plain_any_node(any_node_tp, meta_tp, v, i, parent, any_obj, dd_cls, d_cls);
        if (!node) {
            Py_DECREF(out);
            throw nb::python_error();
        }
        PyList_SET_ITEM(out, i, node);
    }
    return nb::steal<nb::object>(out);
}

nb::object clone_plain_any_nodes_py(
    nb::handle src_nodes_h,
    nb::handle parent_h,
    nb::handle any_node_cls_h,
    nb::handle meta_cls_h,
    nb::handle any_obj_h,
    nb::handle defaultdict_cls_h,
    nb::handle dict_cls_h) {
    if (!ensure_oc_keys()) {
        throw nb::python_error();
    }
    PyObject* src_nodes = src_nodes_h.ptr();
    if (!PyList_CheckExact(src_nodes)) {
        return nb::none();
    }
    if (!is_safe_dict_backed_type(any_node_cls_h.ptr()) || !is_safe_dict_backed_type(meta_cls_h.ptr())) {
        return nb::none();
    }
    auto* any_node_tp = reinterpret_cast<PyTypeObject*>(any_node_cls_h.ptr());
    auto* meta_tp = reinterpret_cast<PyTypeObject*>(meta_cls_h.ptr());
    PyObject* any_obj = any_obj_h.ptr();
    const Py_ssize_t n = PyList_GET_SIZE(src_nodes);

    // Validate and collect borrowed _val pointers before allocating.
    std::vector<PyObject*> vals;
    vals.resize(static_cast<size_t>(n));
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* src_n = PyList_GET_ITEM(src_nodes, i);
        if (Py_TYPE(src_n) != any_node_tp) {
            return nb::none();
        }
        PyObject* nd = PyObject_GenericGetDict(src_n, nullptr);
        if (!nd) {
            throw nb::python_error();
        }
        PyObject* sm = PyDict_GetItem(nd, g_oc_keys.k_metadata);
        PyObject* v = PyDict_GetItem(nd, g_oc_keys.k_val);
        Py_DECREF(nd);
        if (!sm || !v || Py_TYPE(sm) != meta_tp || !is_plain_scalar_no_interp(v)) {
            return nb::none();
        }
        PyObject* smd = PyObject_GenericGetDict(sm, nullptr);
        if (!smd) {
            throw nb::python_error();
        }
        PyObject* flags = PyDict_GetItem(smd, g_oc_keys.k_flags);
        PyObject* flags_root = PyDict_GetItem(smd, g_oc_keys.k_flags_root);
        PyObject* ref_type = PyDict_GetItem(smd, g_oc_keys.k_ref_type);
        PyObject* object_type = PyDict_GetItem(smd, g_oc_keys.k_object_type);
        PyObject* optional = PyDict_GetItem(smd, g_oc_keys.k_optional);
        PyObject* rc = PyDict_GetItem(smd, g_oc_keys.k_resolver_cache);
        const bool ok_meta = (ref_type == any_obj) && (object_type == Py_None) && (optional == Py_True) &&
                             (flags_root == Py_False || flags_root == Py_None) &&
                             (flags == nullptr || flags == Py_None ||
                              (PyDict_CheckExact(flags) && PyDict_GET_SIZE(flags) == 0)) &&
                             (rc == nullptr || rc == Py_None ||
                              (PyDict_Check(rc) && PyDict_GET_SIZE(rc) == 0));
        Py_DECREF(smd);
        if (!ok_meta) {
            return nb::none();
        }
        vals[static_cast<size_t>(i)] = v;
    }

    PyObject* out = PyList_New(n);
    if (!out) {
        throw nb::python_error();
    }
    PyObject* parent = parent_h.ptr();
    PyObject* dd_cls = defaultdict_cls_h.ptr();
    PyObject* d_cls = dict_cls_h.ptr();
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* node = alloc_plain_any_node(any_node_tp, meta_tp, vals[static_cast<size_t>(i)], i, parent, any_obj, dd_cls, d_cls);
        if (!node) {
            Py_DECREF(out);
            throw nb::python_error();
        }
        PyList_SET_ITEM(out, i, node);
    }
    return nb::steal<nb::object>(out);
}

bool re_parent_box_py(
    nb::handle root_h,
    nb::handle dict_cfg_cls_h,
    nb::handle list_cfg_cls_h,
    nb::handle any_node_cls_h) {
    if (!ensure_oc_keys()) {
        throw nb::python_error();
    }
    if (!is_safe_dict_backed_type(dict_cfg_cls_h.ptr()) || !is_safe_dict_backed_type(list_cfg_cls_h.ptr()) ||
        !is_safe_dict_backed_type(any_node_cls_h.ptr())) {
        return false;
    }
    auto* dict_tp = reinterpret_cast<PyTypeObject*>(dict_cfg_cls_h.ptr());
    auto* list_tp = reinterpret_cast<PyTypeObject*>(list_cfg_cls_h.ptr());
    auto* any_tp = reinterpret_cast<PyTypeObject*>(any_node_cls_h.ptr());

    PyObject* root = root_h.ptr();
    if (Py_TYPE(root) != dict_tp && Py_TYPE(root) != list_tp) {
        return false;
    }

    std::vector<PyObject*> stack;
    stack.reserve(64);
    stack.push_back(root);

    while (!stack.empty()) {
        PyObject* cur = stack.back();
        stack.pop_back();
        PyObject* cd = PyObject_GenericGetDict(cur, nullptr);
        if (!cd) {
            throw nb::python_error();
        }
        PyObject* content = PyDict_GetItem(cd, g_oc_keys.k_content);
        Py_DECREF(cd);
        if (!content) continue;

        if (Py_TYPE(cur) == dict_tp) {
            if (!PyDict_CheckExact(content)) continue;
            Py_ssize_t pos = 0;
            PyObject* key = nullptr;
            PyObject* val = nullptr;
            while (PyDict_Next(content, &pos, &key, &val)) {
                if (val == Py_None) continue;
                PyTypeObject* vt = Py_TYPE(val);
                if (vt == any_tp) {
                    PyObject* vd = PyObject_GenericGetDict(val, nullptr);
                    if (!vd) throw nb::python_error();
                    const int err = PyDict_SetItem(vd, g_oc_keys.k_parent, cur) |
                                    PyDict_SetItem(vd, g_oc_keys.k_flags_cache, Py_None);
                    Py_DECREF(vd);
                    if (err != 0) throw nb::python_error();
                } else if (vt == dict_tp || vt == list_tp) {
                    PyObject* vd = PyObject_GenericGetDict(val, nullptr);
                    if (!vd) throw nb::python_error();
                    const int err = PyDict_SetItem(vd, g_oc_keys.k_parent, cur) |
                                    PyDict_SetItem(vd, g_oc_keys.k_flags_cache, Py_None);
                    Py_DECREF(vd);
                    if (err != 0) throw nb::python_error();
                    stack.push_back(val);
                } else {
                    return false;
                }
            }
        } else {
            if (!PyList_CheckExact(content)) continue;
            const Py_ssize_t n = PyList_GET_SIZE(content);
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject* item = PyList_GET_ITEM(content, i);
                if (item == Py_None) continue;
                PyTypeObject* it = Py_TYPE(item);
                if (it == any_tp) {
                    PyObject* idict = PyObject_GenericGetDict(item, nullptr);
                    if (!idict) throw nb::python_error();
                    const int err = PyDict_SetItem(idict, g_oc_keys.k_parent, cur) |
                                    PyDict_SetItem(idict, g_oc_keys.k_flags_cache, Py_None);
                    Py_DECREF(idict);
                    if (err != 0) throw nb::python_error();
                } else if (it == dict_tp || it == list_tp) {
                    PyObject* idict = PyObject_GenericGetDict(item, nullptr);
                    if (!idict) throw nb::python_error();
                    const int err = PyDict_SetItem(idict, g_oc_keys.k_parent, cur) |
                                    PyDict_SetItem(idict, g_oc_keys.k_flags_cache, Py_None);
                    Py_DECREF(idict);
                    if (err != 0) throw nb::python_error();
                    stack.push_back(item);
                } else {
                    return false;
                }
            }
        }
    }
    return true;
}

nb::object extract_plain_any_nodes_py(nb::handle content_h, nb::handle any_node_cls_h) {
    if (!ensure_oc_keys()) {
        throw nb::python_error();
    }
    PyObject* content = content_h.ptr();
    if (!PyList_CheckExact(content) || !is_safe_dict_backed_type(any_node_cls_h.ptr())) {
        return nb::none();
    }
    auto* any_tp = reinterpret_cast<PyTypeObject*>(any_node_cls_h.ptr());
    const Py_ssize_t n = PyList_GET_SIZE(content);
    PyObject* out = PyList_New(n);
    if (!out) {
        throw nb::python_error();
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(content, i);
        if (Py_TYPE(item) != any_tp) {
            Py_DECREF(out);
            return nb::none();
        }
        PyObject* nd = PyObject_GenericGetDict(item, nullptr);
        if (!nd) {
            Py_DECREF(out);
            throw nb::python_error();
        }
        PyObject* v = PyDict_GetItem(nd, g_oc_keys.k_val);
        Py_DECREF(nd);
        if (!v || !is_plain_scalar_no_interp(v)) {
            Py_DECREF(out);
            return nb::none();
        }
        Py_INCREF(v);
        PyList_SET_ITEM(out, i, v);
    }
    return nb::steal<nb::object>(out);
}

bool is_plain_any_node_list_py(nb::handle content_h, nb::handle any_node_cls_h) {
    if (!ensure_oc_keys()) {
        throw nb::python_error();
    }
    PyObject* content = content_h.ptr();
    if (!PyList_CheckExact(content) || !is_safe_dict_backed_type(any_node_cls_h.ptr())) {
        return false;
    }
    auto* any_tp = reinterpret_cast<PyTypeObject*>(any_node_cls_h.ptr());
    const Py_ssize_t n = PyList_GET_SIZE(content);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = PyList_GET_ITEM(content, i);
        if (Py_TYPE(item) != any_tp) {
            return false;
        }
        PyObject* nd = PyObject_GenericGetDict(item, nullptr);
        if (!nd) {
            throw nb::python_error();
        }
        PyObject* v = PyDict_GetItem(nd, g_oc_keys.k_val);
        Py_DECREF(nd);
        if (!v || !is_plain_scalar_no_interp(v)) {
            return false;
        }
    }
    return true;
}

}  // namespace

void register_omegaconf_fast_c(nb::module_& m) {
    m.def(
        "oc_make_plain_any_nodes_c",
        &make_plain_any_nodes_py,
        nb::arg("items"),
        nb::arg("parent"),
        nb::arg("any_node_cls"),
        nb::arg("meta_cls"),
        nb::arg("any_obj"),
        nb::arg("defaultdict_cls"),
        nb::arg("dict_cls"),
        "C-API fast construction of plain non-interpolated OmegaConf AnyNode lists.");
    m.def(
        "oc_clone_plain_any_nodes_c",
        &clone_plain_any_nodes_py,
        nb::arg("src_nodes"),
        nb::arg("parent"),
        nb::arg("any_node_cls"),
        nb::arg("meta_cls"),
        nb::arg("any_obj"),
        nb::arg("defaultdict_cls"),
        nb::arg("dict_cls"),
        "C-API fast cloning of plain non-interpolated OmegaConf AnyNode lists.");
    m.def(
        "oc_re_parent_box_c",
        &re_parent_box_py,
        nb::arg("root"),
        nb::arg("dict_cfg_cls"),
        nb::arg("list_cfg_cls"),
        nb::arg("any_node_cls"),
        "C-API fast iterative re-parenting for standard OmegaConf DictConfig/ListConfig trees.");
    m.def(
        "oc_extract_plain_any_nodes_c",
        &extract_plain_any_nodes_py,
        nb::arg("content"),
        nb::arg("any_node_cls"),
        "C-API fast plain scalar list extraction for BaseContainer._to_content.");
    m.def(
        "oc_is_plain_any_node_list_c",
        &is_plain_any_node_list_py,
        nb::arg("content"),
        nb::arg("any_node_cls"),
        "C-API fast plain non-interpolated scalar list check for OmegaConf.resolve.");
}

}  // namespace nuplan_fast
