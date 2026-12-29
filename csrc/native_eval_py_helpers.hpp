#pragma once
// Shared nanobind & guarded CPython layout helpers between native_eval_runner.cpp
// and native_external_eval.cpp.

#include "native_eval.hpp"

#include <Python.h>
#if PY_VERSION_HEX < 0x030C0000
#include <structmember.h>
#endif
#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace nuplan_fast {

void parse_native_scenario_spec_py(
    nanobind::tuple t,
    uint32_t orig_index,
    NativeScenarioSpec& s);

NativeMetricsConfig parse_native_metrics_config_py(nanobind::dict mcfg_dict);

nanobind::dict pack_native_metrics_dict_py(
    const std::vector<NativeScenarioMetricsOut>& results,
    const NativeMetricsConfig& mcfg);

// ---------------------------------------------------------------------------
// Guarded CPython class identity & slot-layout verification helpers
// ---------------------------------------------------------------------------
// Protects tp_alloc + direct slot / GenericSetAttr fast paths against:
//   1. Downstream users replacing EgoState / Agent / StaticObject / StateSE2 / etc.
//      in their defining modules with subclasses or custom classes (before OR after cache init).
//   2. Subclasses or modified classes that add/remove/reorder __slots__ (preventing raw
//      slot-offset memory misalignment or uninitialized NULL slots).
//   3. In-place mutations or @functools.wraps wrapping of __init__, MRO base-class __init__,
//      __new__, __setattr__, or slot descriptors (detected in O(1) via CPython tp_version_tag
//      + module dict identity, with full MRO provenance verification on revalidation).
struct GuardedPyType {
    static constexpr int kMaxDirectSlots = 4;

    PyObject* mod_ref{nullptr};          // immortal ref to defining module
    PyObject* mod_dict{nullptr};         // borrowed ref to module __dict__
    PyObject* mod_file_str{nullptr};     // immortal ref to defining module __file__ (if str)
    PyObject* expected_mod_str{nullptr}; // interned expected __module__ string
    PyObject* cls_name_str{nullptr};     // interned attribute name in module
    const char* expected_module{nullptr};
    const char* expected_qualname{nullptr};
    bool expect_slotted{false};
    bool allow_custom_setattr{false};
    bool allow_dataclass_string{false};
    int num_expected_slots{0};
    const char* expected_slot_names[kMaxDirectSlots]{nullptr};

    // Validated stock class snapshot (immortal refs; used for O(1) fast-path check)
    PyTypeObject* fast_tp{nullptr};
    PyObject* orig_init_fn{nullptr};
    PyObject* orig_setattr_fn{nullptr};
    setattrofunc orig_setattro{nullptr};
    bool orig_mro_captured{false};
    std::vector<std::pair<PyTypeObject*, PyObject*>> orig_mro_inits;
    unsigned int fast_version_tag{0};
    Py_ssize_t fast_basicsize{0};
    Py_ssize_t fast_dictoffset{0};
    Py_ssize_t slot_offsets[kMaxDirectSlots]{0};

    // Live per-call state updated by refresh()
    PyObject* live_cls{nullptr};         // borrowed ref to current module attribute
    bool fast_ok{false};

    static inline bool py_str_equals(PyObject* obj, const char* expected) noexcept {
        if (!obj || !expected || !PyUnicode_Check(obj)) return false;
        return PyUnicode_CompareWithASCIIString(obj, expected) == 0;
    }

    static inline bool py_filenames_match(PyObject* co_file, PyObject* mod_file) noexcept {
        if (!co_file || !PyUnicode_Check(co_file)) return false;
        if (!mod_file || !PyUnicode_Check(mod_file)) {
            return !py_str_equals(co_file, "<string>");
        }
        if (PyUnicode_Compare(co_file, mod_file) == 0) return true;
        // Handle .pyc module __file__ paired with .py co_filename.
        Py_ssize_t c_len = 0, m_len = 0;
        const char* c_utf8 = PyUnicode_AsUTF8AndSize(co_file, &c_len);
        const char* m_utf8 = PyUnicode_AsUTF8AndSize(mod_file, &m_len);
        if (!c_utf8 || !m_utf8) {
            PyErr_Clear();
            return false;
        }
        if (m_len == c_len + 1 && m_utf8[m_len - 1] == 'c' && std::memcmp(c_utf8, m_utf8, static_cast<size_t>(c_len)) == 0) {
            return true;
        }
        return false;
    }

    // Verify that `fn` is an unmodified stock Python function from `expected_mod_str`
    // (rejects @functools.wraps decorators, external functions, C wrappers, or mocks).
    static inline bool is_verified_stock_fn(
        PyObject* fn,
        PyObject* expected_mod,
        PyObject* expected_file,
        bool allow_dataclass_str) noexcept {
        if (!fn || !PyFunction_Check(fn)) return false;
        if (PyObject_HasAttrString(fn, "__wrapped__")) {
            return false;
        }
        PyObject* fn_mod = PyFunction_GetModule(fn);  // borrowed
        if (!fn_mod || !expected_mod || !PyUnicode_Check(fn_mod) || !PyUnicode_Check(expected_mod)) {
            return false;
        }
        if (PyUnicode_Compare(fn_mod, expected_mod) != 0) {
            PyErr_Clear();
            return false;
        }
        PyObject* code_obj = PyFunction_GetCode(fn);  // borrowed
        if (!code_obj) return false;
        PyObject* co_file = PyObject_GetAttrString(code_obj, "co_filename");
        if (!co_file) {
            PyErr_Clear();
            return false;
        }
        const bool file_ok =
            (allow_dataclass_str && py_str_equals(co_file, "<string>")) ||
            py_filenames_match(co_file, expected_file);
        Py_DECREF(co_file);
        PyErr_Clear();
        return file_ok;
    }

    static inline bool lookup_verified_object_slot_offset(
        PyTypeObject* tp,
        const char* name,
        Py_ssize_t& out_off) noexcept {
        PyObject* descr = PyObject_GetAttrString(reinterpret_cast<PyObject*>(tp), name);
        if (!descr) {
            PyErr_Clear();
            return false;
        }
        bool ok = false;
#if defined(Py_T_OBJECT_EX)
        constexpr int kObjExType = Py_T_OBJECT_EX;
#elif defined(T_OBJECT_EX)
        constexpr int kObjExType = T_OBJECT_EX;
#else
        constexpr int kObjExType = -1;
#endif
        if (kObjExType >= 0 && Py_TYPE(descr) == &PyMemberDescr_Type) {
            const auto* md = reinterpret_cast<const PyMemberDescrObject*>(descr);
            PyTypeObject* owner_tp = PyDescr_TYPE(descr);
            if (md->d_member != nullptr &&
                md->d_member->type == kObjExType &&
                md->d_member->flags == 0 &&
                owner_tp != nullptr &&
                PyType_IsSubtype(tp, owner_tp)) {
                const Py_ssize_t off = md->d_member->offset;
                const Py_ssize_t min_off = static_cast<Py_ssize_t>(sizeof(PyObject));
                const Py_ssize_t ptr_sz = static_cast<Py_ssize_t>(sizeof(PyObject*));
                const Py_ssize_t align_sz = static_cast<Py_ssize_t>(alignof(PyObject*));
                if (off >= min_off &&
                    (off % align_sz) == 0 &&
                    off + ptr_sz <= tp->tp_basicsize) {
                    out_off = off;
                    ok = true;
                }
            }
        }
        Py_DECREF(descr);
        return ok;
    }

    // Count all PyMemberDescr_Type descriptors declared across tp->tp_mro (excluding object).
    // Returns -1 on unexpected/uninspectable MRO.
    static inline int count_mro_member_descriptors(PyTypeObject* tp) noexcept {
        PyObject* mro = tp->tp_mro;
        if (!mro || !PyTuple_Check(mro)) return -1;
        const Py_ssize_t n_mro = PyTuple_GET_SIZE(mro);
        int count = 0;
        for (Py_ssize_t i = 0; i < n_mro; ++i) {
            PyObject* base_obj = PyTuple_GET_ITEM(mro, i);
            if (!base_obj || !PyType_Check(base_obj)) return -1;
            auto* base_tp = reinterpret_cast<PyTypeObject*>(base_obj);
            if (base_tp == &PyBaseObject_Type) continue;
            PyObject* bdict = base_tp->tp_dict;
            if (!bdict || !PyDict_Check(bdict)) return -1;
            Py_ssize_t pos = 0;
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            while (PyDict_Next(bdict, &pos, &k, &v)) {
                if (Py_TYPE(v) == &PyMemberDescr_Type) {
                    ++count;
                }
            }
        }
        return count;
    }

    // Return a new strong reference to the currently active live class (safe across re-entrant Python calls).
    inline PyObject* live_cls_newref() const noexcept {
        if (!live_cls) return nullptr;
        Py_INCREF(live_cls);
        return live_cls;
    }

    bool init(
        const char* mod_name,
        const char* cls_name,
        bool is_slotted,
        bool custom_setattr = false,
        int n_slots = 0,
        const char* s0 = nullptr,
        const char* s1 = nullptr,
        const char* s2 = nullptr,
        const char* s3 = nullptr,
        bool is_dataclass = false) {
        expected_module = mod_name;
        expected_qualname = cls_name;
        expect_slotted = is_slotted;
        allow_custom_setattr = custom_setattr;
        allow_dataclass_string = is_dataclass;
        num_expected_slots = n_slots;
        expected_slot_names[0] = s0;
        expected_slot_names[1] = s1;
        expected_slot_names[2] = s2;
        expected_slot_names[3] = s3;

        mod_ref = PyImport_ImportModule(mod_name);
        if (!mod_ref) return false;
        mod_dict = PyModule_GetDict(mod_ref);
        expected_mod_str = PyUnicode_InternFromString(mod_name);
        cls_name_str = PyUnicode_InternFromString(cls_name);
        if (!mod_dict || !expected_mod_str || !cls_name_str) return false;
        PyObject* mf = PyObject_GetAttrString(mod_ref, "__file__");
        if (mf && PyUnicode_Check(mf)) {
            mod_file_str = mf;  // immortal ref
        } else {
            Py_XDECREF(mf);
            PyErr_Clear();
            mod_file_str = nullptr;
        }
        return refresh();
    }

    inline bool refresh() noexcept {
        PyObject* cur = PyDict_GetItem(mod_dict, cls_name_str);  // borrowed
        if (!cur) {
            live_cls = nullptr;
            fast_ok = false;
            return false;
        }
        live_cls = cur;
        if (fast_tp != nullptr &&
            cur == reinterpret_cast<PyObject*>(fast_tp) &&
            fast_tp->tp_version_tag != 0U &&
            fast_tp->tp_version_tag == fast_version_tag &&
            fast_tp->tp_basicsize == fast_basicsize &&
            fast_tp->tp_dictoffset == fast_dictoffset) [[likely]] {
            fast_ok = true;
            return true;
        }
        return revalidate(cur);
    }

    bool revalidate(PyObject* cur) noexcept {
        fast_ok = false;
        if (!cur || !PyType_Check(cur)) {
            return cur != nullptr && PyCallable_Check(cur);
        }
        auto* tp = reinterpret_cast<PyTypeObject*>(cur);
        if (fast_tp != nullptr && tp != fast_tp) {
            return true;  // replaced class -> safe Python fallback
        }

        // 1. Class identity: exact expected __module__ and __qualname__ (rejects subclasses/replacements).
        PyObject* mod_attr = PyObject_GetAttrString(cur, "__module__");
        PyObject* qual_attr = PyObject_GetAttrString(cur, "__qualname__");
        const bool ident_ok = py_str_equals(mod_attr, expected_module) && py_str_equals(qual_attr, expected_qualname);
        Py_XDECREF(mod_attr);
        Py_XDECREF(qual_attr);
        if (!ident_ok) {
            PyErr_Clear();
            return true;  // callable custom class/subclass -> safe Python fallback
        }

        // 2. Allocator, __new__, __setattr__, and itemsize invariants.
        if (tp->tp_itemsize != 0 ||
            tp->tp_alloc != PyType_GenericAlloc ||
            tp->tp_new != PyBaseObject_Type.tp_new) {
            return true;
        }
        PyObject* setattr_fn = nullptr;
        if (!allow_custom_setattr) {
            if (tp->tp_setattro != PyObject_GenericSetAttr) {
                return true;
            }
        } else {
            setattr_fn = PyObject_GetAttrString(cur, "__setattr__");
            if (!is_verified_stock_fn(setattr_fn, expected_mod_str, mod_file_str, /*allow_dataclass_str=*/true) ||
                (orig_setattr_fn != nullptr && (setattr_fn != orig_setattr_fn || tp->tp_setattro != orig_setattro))) {
                Py_XDECREF(setattr_fn);
                PyErr_Clear();
                return true;
            }
        }

        // 3. __init__ provenance & identity check across the full MRO (catches @functools.wraps
        //    cold-start decorators AND in-place monkeypatches on base classes like SceneObject/OrientedBox).
        PyObject* init_fn = PyObject_GetAttrString(cur, "__init__");
        if (!is_verified_stock_fn(init_fn, expected_mod_str, mod_file_str, allow_dataclass_string) ||
            (orig_init_fn != nullptr && init_fn != orig_init_fn)) {
            Py_XDECREF(init_fn);
            Py_XDECREF(setattr_fn);
            PyErr_Clear();
            return true;
        }

        PyObject* mro = tp->tp_mro;
        if (!mro || !PyTuple_Check(mro)) {
            Py_DECREF(init_fn);
            Py_XDECREF(setattr_fn);
            return true;
        }
        PyObject* sys_modules = PyImport_GetModuleDict();  // borrowed
        std::vector<std::pair<PyTypeObject*, PyObject*>> cur_mro_inits;
        const Py_ssize_t n_mro = PyTuple_GET_SIZE(mro);
        for (Py_ssize_t i = 0; i < n_mro; ++i) {
            PyObject* base_obj = PyTuple_GET_ITEM(mro, i);
            if (!base_obj || !PyType_Check(base_obj)) {
                Py_DECREF(init_fn);
                Py_XDECREF(setattr_fn);
                return true;
            }
            auto* base_tp = reinterpret_cast<PyTypeObject*>(base_obj);
            if (base_tp == &PyBaseObject_Type) continue;
            PyObject* bdict = base_tp->tp_dict;
            if (!bdict || !PyDict_Check(bdict)) {
                Py_DECREF(init_fn);
                Py_XDECREF(setattr_fn);
                return true;
            }
            PyObject* b_init = PyDict_GetItemString(bdict, "__init__");  // borrowed
            if (!b_init) continue;
            PyObject* b_mod_name = PyObject_GetAttrString(base_obj, "__module__");
            PyObject* b_file = nullptr;
            if (b_mod_name && PyUnicode_Check(b_mod_name) && sys_modules) {
                PyObject* b_mod = PyDict_GetItem(sys_modules, b_mod_name);  // borrowed
                if (b_mod) {
                    PyObject* bf = PyObject_GetAttrString(b_mod, "__file__");
                    if (bf && PyUnicode_Check(bf)) {
                        b_file = bf;
                    } else {
                        Py_XDECREF(bf);
                        PyErr_Clear();
                    }
                }
            }
            const bool b_ok = is_verified_stock_fn(b_init, b_mod_name, b_file, allow_dataclass_string);
            Py_XDECREF(b_file);
            Py_XDECREF(b_mod_name);
            if (!b_ok) {
                Py_DECREF(init_fn);
                Py_XDECREF(setattr_fn);
                PyErr_Clear();
                return true;
            }
            cur_mro_inits.emplace_back(base_tp, b_init);
        }
        if (orig_mro_captured && cur_mro_inits != orig_mro_inits) {
            Py_DECREF(init_fn);
            Py_XDECREF(setattr_fn);
            return true;
        }

        // 4. Slot & __dict__ layout check across the full MRO.
        const int mro_member_count = count_mro_member_descriptors(tp);
        if (expect_slotted) {
            if (tp->tp_dictoffset != 0 || mro_member_count != num_expected_slots) {
                Py_DECREF(init_fn);
                Py_XDECREF(setattr_fn);
                return true;
            }
            Py_ssize_t offs[kMaxDirectSlots]{0};
            for (int i = 0; i < num_expected_slots; ++i) {
                if (!lookup_verified_object_slot_offset(tp, expected_slot_names[i], offs[i])) {
                    Py_DECREF(init_fn);
                    Py_XDECREF(setattr_fn);
                    return true;
                }
                for (int j = 0; j < i; ++j) {
                    if (offs[i] == offs[j]) {
                        Py_DECREF(init_fn);
                        Py_XDECREF(setattr_fn);
                        return true;
                    }
                }
            }
            for (int i = 0; i < num_expected_slots; ++i) {
                slot_offsets[i] = offs[i];
            }
        } else {
            // Dict-backed stock classes (EgoState, Agent, StaticObject, etc.): reject if any
            // __slots__ member descriptors were introduced or __dict__ was removed.
            if (tp->tp_dictoffset == 0 || mro_member_count != 0) {
                Py_DECREF(init_fn);
                Py_XDECREF(setattr_fn);
                return true;
            }
        }

        // Ensure CPython has assigned a non-zero tp_version_tag after attribute lookups above.
        if (tp->tp_version_tag == 0U) {
            Py_DECREF(init_fn);
            Py_XDECREF(setattr_fn);
            return true;
        }
        if (orig_init_fn == nullptr) {
            orig_init_fn = init_fn;  // keep immortal ref to verified stock __init__
        } else {
            Py_DECREF(init_fn);
        }
        if (allow_custom_setattr) {
            if (orig_setattr_fn == nullptr) {
                orig_setattr_fn = setattr_fn;
                orig_setattro = tp->tp_setattro;
            } else {
                Py_XDECREF(setattr_fn);
            }
        }
        if (!orig_mro_captured) {
            orig_mro_inits = std::move(cur_mro_inits);
            for (const auto& entry : orig_mro_inits) {
                Py_INCREF(reinterpret_cast<PyObject*>(entry.first));
                Py_INCREF(entry.second);
            }
            orig_mro_captured = true;
        }
        if (fast_tp == nullptr) {
            Py_INCREF(reinterpret_cast<PyObject*>(tp));  // keep immortal ref so tp address cannot be recycled
            fast_tp = tp;
        }
        fast_version_tag = tp->tp_version_tag;
        fast_basicsize = tp->tp_basicsize;
        fast_dictoffset = tp->tp_dictoffset;
        fast_ok = true;
        return true;
    }

    inline PyObject* alloc_fast() const noexcept {
        if (!fast_ok || fast_tp == nullptr) return nullptr;
        PyObject* obj = fast_tp->tp_alloc(fast_tp, 0);
        if (obj != nullptr && Py_TYPE(obj) != fast_tp) [[unlikely]] {
            Py_DECREF(obj);
            return nullptr;
        }
        return obj;
    }
};

}  // namespace nuplan_fast
