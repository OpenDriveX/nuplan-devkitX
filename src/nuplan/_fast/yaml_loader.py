"""Fast PyYAML C-loader (CSafeLoader / CLoader), OmegaConf list/deepcopy, and Hydra instantiate accelerators.

All monkey-patches into third-party OmegaConf / Hydra internals are guarded by explicit
version-range and runtime structural/signature self-checks. When an upstream upgrade
(e.g. OmegaConf 2.4+ or Hydra 1.4+) changes version or internal layout/signatures, the
affected patch group is atomically skipped and stock OmegaConf / Hydra behavior is preserved
without silent semantic drift.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import os
import pathlib
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, BinaryIO, Callable, Dict, List, Optional, TextIO, Tuple, Union

import yaml

logger = logging.getLogger(__name__)

CSafeLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
CLoader = getattr(yaml, "CLoader", yaml.Loader)

_OMEGACONF_PATCHED = False
_HYDRA_PATCHED = False
_CACHED_OMEGACONF_LOADER: Any = None
_SCALAR_TYPES = (str, int, float, bool, bytes, type(None))
_NEW_OBJ = object.__new__

# Verified version ranges for private-internals fast paths (min inclusive, max exclusive).
_OMEGACONF_MIN_VERSION = (2, 3, 0)
_OMEGACONF_MAX_EXCLUSIVE = (2, 4, 0)
_HYDRA_MIN_VERSION = (1, 3, 0)
_HYDRA_MAX_EXCLUSIVE = (1, 4, 0)

_EXPECTED_METADATA_FIELDS = frozenset(
    (
        "ref_type",
        "object_type",
        "optional",
        "key",
        "flags",
        "flags_root",
        "resolver_cache",
    )
)
_EXPECTED_CONTAINER_METADATA_FIELDS = frozenset(
    (
        "ref_type",
        "object_type",
        "optional",
        "key",
        "flags",
        "flags_root",
        "resolver_cache",
        "key_type",
        "element_type",
    )
)
_EXPECTED_ANYNODE_ATTRS = frozenset(("_val", "_metadata", "_parent", "_flags_cache"))
_EXPECTED_CONTAINER_ATTRS = frozenset(("_content", "_metadata", "_parent", "_flags_cache"))

_VERSION_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")

_PATCH_STATUS: Dict[str, Dict[str, Any]] = {
    "omegaconf_yaml_loader": {"patched": False, "reason": "not_initialized", "version": ""},
    "omegaconf_fast_paths": {"patched": False, "reason": "not_initialized", "version": ""},
    "hydra_locate": {"patched": False, "reason": "not_initialized", "version": ""},
    "hydra_instantiate": {"patched": False, "reason": "not_initialized", "version": ""},
}


def get_fast_yaml_patch_status() -> Dict[str, Dict[str, Any]]:
    """Return a copy of the per-group compatibility check & patch status dictionary."""
    return {k: dict(v) for k, v in _PATCH_STATUS.items()}


def _parse_version_tuple(version_str: Any) -> Optional[Tuple[int, int, int]]:
    """Parse leading ``major[.minor[.patch]]`` numeric components without external deps."""
    if not isinstance(version_str, str):
        return None
    m = _VERSION_RE.match(version_str)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def _version_in_range(
    version_str: Any,
    min_inclusive: Tuple[int, int, int],
    max_exclusive: Tuple[int, int, int],
) -> Tuple[bool, str]:
    parsed = _parse_version_tuple(version_str)
    if parsed is None:
        return False, f"unparseable version {version_str!r}"
    if parsed < min_inclusive or parsed >= max_exclusive:
        return (
            False,
            f"version {version_str!r} outside verified range "
            f"[{'.'.join(map(str, min_inclusive))}, {'.'.join(map(str, max_exclusive))})",
        )
    return True, "ok"


def _check_callable_positional_arity(
    fn: Any,
    name: str,
    *,
    min_positional: int,
    max_positional: Optional[int] = None,
    required_kw_names: Tuple[str, ...] = (),
) -> Tuple[bool, str]:
    """Verify ``fn`` is callable and its signature accepts the expected positional/keyword arguments."""
    if not callable(fn):
        return False, f"{name} is not callable"
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        return False, f"{name} signature unavailable: {exc}"

    pos_params = []
    req_kw_only = []
    has_var_pos = False
    has_var_kw = False
    for p in sig.parameters.values():
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_params.append(p)
        elif p.kind == inspect.Parameter.KEYWORD_ONLY:
            if p.default is inspect.Parameter.empty:
                req_kw_only.append(p.name)
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            has_var_pos = True
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True

    required_pos = sum(1 for p in pos_params if p.default is inspect.Parameter.empty)
    if required_pos > min_positional:
        return False, f"{name} requires {required_pos} positional args (> {min_positional})"
    if not has_var_pos and len(pos_params) < min_positional:
        return False, f"{name} accepts only {len(pos_params)} positional args (< {min_positional})"
    if max_positional is not None and not has_var_pos and len(pos_params) > max_positional:
        return False, f"{name} accepts {len(pos_params)} positional args (> {max_positional})"

    for kw_name in req_kw_only:
        if kw_name not in required_kw_names:
            return False, f"{name} requires unexpected keyword-only arg {kw_name!r}"

    for kw in required_kw_names:
        param = sig.parameters.get(kw)
        if param is None and not has_var_kw:
            return False, f"{name} missing expected parameter {kw!r}"
        if param is not None and param.kind == inspect.Parameter.POSITIONAL_ONLY:
            return False, f"{name} parameter {kw!r} is positional-only"
    return True, "ok"


def _check_omegaconf_yaml_loader_compat(
    oc_utils: Any, oc_mod: Any, oc_ver: Optional[str] = None
) -> Tuple[bool, str]:
    """Verify OmegaConf version and YAML loader hook match the expected SafeLoader factory contract."""
    if not hasattr(yaml, "CSafeLoader"):
        return False, "yaml.CSafeLoader unavailable"
    if oc_ver is None:
        try:
            import omegaconf as _oc_pkg

            oc_ver = str(getattr(_oc_pkg, "__version__", ""))
        except Exception:
            oc_ver = ""
    ok_ver, ver_reason = _version_in_range(oc_ver, _OMEGACONF_MIN_VERSION, _OMEGACONF_MAX_EXCLUSIVE)
    if not ok_ver:
        return False, f"omegaconf {ver_reason}"
    getter = getattr(oc_utils, "get_yaml_loader", None)
    ok, reason = _check_callable_positional_arity(
        getter, "omegaconf._utils.get_yaml_loader", min_positional=0, max_positional=0
    )
    if not ok:
        return False, reason
    if hasattr(oc_mod, "get_yaml_loader"):
        ok_mod, reason_mod = _check_callable_positional_arity(
            getattr(oc_mod, "get_yaml_loader", None),
            "omegaconf.omegaconf.get_yaml_loader",
            min_positional=0,
            max_positional=0,
        )
        if not ok_mod:
            return False, reason_mod
    try:
        orig_loader = oc_utils.get_yaml_loader()
    except Exception as exc:
        return False, f"omegaconf._utils.get_yaml_loader() probe failed: {exc}"
    allowed_bases = (yaml.SafeLoader, CSafeLoader) if CSafeLoader is not yaml.SafeLoader else (yaml.SafeLoader,)
    if not (isinstance(orig_loader, type) and issubclass(orig_loader, allowed_bases)):
        return False, f"unexpected YAML loader class {orig_loader!r}"
    return True, "ok"


def _check_omegaconf_internals_compat(
    oc_pkg: Any,
    any_node_cls: Any,
    dict_cfg_cls: Any,
    list_cfg_cls: Any,
    box_cls: Any,
    container_meta_cls: Any,
    meta_cls: Any,
    base_container_cls: Any,
    node_cls: Any,
) -> Tuple[bool, str]:
    """Verify OmegaConf version, dataclass fields, instance __dict__ layout, and private method signatures."""
    ver = getattr(oc_pkg, "__version__", "")
    ok, reason = _version_in_range(ver, _OMEGACONF_MIN_VERSION, _OMEGACONF_MAX_EXCLUSIVE)
    if not ok:
        return False, f"omegaconf {reason}"

    if not dataclasses.is_dataclass(meta_cls):
        return False, "Metadata is not a dataclass"
    meta_fields = frozenset(f.name for f in dataclasses.fields(meta_cls))
    if meta_fields != _EXPECTED_METADATA_FIELDS:
        return False, f"Metadata fields mismatch: {sorted(meta_fields)}"

    if not dataclasses.is_dataclass(container_meta_cls):
        return False, "ContainerMetadata is not a dataclass"
    cm_fields = frozenset(f.name for f in dataclasses.fields(container_meta_cls))
    if cm_fields != _EXPECTED_CONTAINER_METADATA_FIELDS:
        return False, f"ContainerMetadata fields mismatch: {sorted(cm_fields)}"

    # Live instance layout probes verify exact __dict__ attributes written by fast constructors.
    try:
        probe_any = any_node_cls(1)
        probe_list = list_cfg_cls([1])
        probe_dict = dict_cfg_cls({"a": 1})
    except Exception as exc:
        return False, f"OmegaConf probe instantiation failed: {exc}"

    for label, obj, expected_attrs in (
        ("AnyNode", probe_any, _EXPECTED_ANYNODE_ATTRS),
        ("ListConfig", probe_list, _EXPECTED_CONTAINER_ATTRS),
        ("DictConfig", probe_dict, _EXPECTED_CONTAINER_ATTRS),
    ):
        obj_dict = getattr(obj, "__dict__", None)
        if not isinstance(obj_dict, dict) or frozenset(obj_dict.keys()) != expected_attrs:
            keys = sorted(obj_dict.keys()) if isinstance(obj_dict, dict) else None
            return False, f"{label}.__dict__ layout mismatch: {keys}"

    any_meta = probe_any.__dict__["_metadata"]
    if type(any_meta) is not meta_cls or frozenset(any_meta.__dict__.keys()) != _EXPECTED_METADATA_FIELDS:
        return False, "AnyNode._metadata runtime layout mismatch"
    list_meta = probe_list.__dict__["_metadata"]
    if (
        type(list_meta) is not container_meta_cls
        or frozenset(list_meta.__dict__.keys()) != _EXPECTED_CONTAINER_METADATA_FIELDS
    ):
        return False, "ListConfig._metadata runtime layout mismatch"

    # Method descriptor & signature checks.
    list_merge_raw = base_container_cls.__dict__.get("_list_merge")
    if not isinstance(list_merge_raw, staticmethod):
        return False, "BaseContainer._list_merge is not a staticmethod"

    sig_checks = (
        (getattr(list_cfg_cls, "_set_value_impl", None), "ListConfig._set_value_impl", 2, 3, ("flags",)),
        (getattr(base_container_cls, "_list_merge", None), "BaseContainer._list_merge", 2, 2, ()),
        (getattr(any_node_cls, "__deepcopy__", None), "AnyNode.__deepcopy__", 2, 2, ()),
        (getattr(list_cfg_cls, "__deepcopy__", None), "ListConfig.__deepcopy__", 2, 2, ()),
        (getattr(box_cls, "_re_parent", None), "Box._re_parent", 1, 1, ()),
        (getattr(box_cls, "_get_flag", None), "Box._get_flag", 2, 3, ()),
        (getattr(box_cls, "_set_flag", None), "Box._set_flag", 3, 4, ()),
        (getattr(node_cls, "_set_parent", None), "Node._set_parent", 2, 2, ()),
    )
    for fn, label, min_pos, max_pos, req_kw in sig_checks:
        ok, reason = _check_callable_positional_arity(
            fn, label, min_positional=min_pos, max_positional=max_pos, required_kw_names=req_kw
        )
        if not ok:
            return False, reason
    return True, "ok"


def _check_hydra_locate_compat(
    hydra_pkg: Any, h_utils: Any, instantiate2_mod: Any, oc_pkg: Any = None
) -> Tuple[bool, str]:
    """Verify Hydra (and companion OmegaConf) version and ``_locate`` interface before installing cached lookup."""
    ver = getattr(hydra_pkg, "__version__", "")
    ok, reason = _version_in_range(ver, _HYDRA_MIN_VERSION, _HYDRA_MAX_EXCLUSIVE)
    if not ok:
        return False, f"hydra {reason}"
    if oc_pkg is not None:
        oc_ver = getattr(oc_pkg, "__version__", "")
        ok_oc, oc_reason = _version_in_range(oc_ver, _OMEGACONF_MIN_VERSION, _OMEGACONF_MAX_EXCLUSIVE)
        if not ok_oc:
            return False, f"omegaconf {oc_reason}"
    ok, reason = _check_callable_positional_arity(
        getattr(h_utils, "_locate", None), "hydra._internal.utils._locate", min_positional=1, max_positional=1
    )
    if not ok:
        return False, reason
    if not callable(getattr(instantiate2_mod, "_locate", None)):
        return False, "hydra._internal.instantiate._instantiate2._locate is not callable"
    return True, "ok"


def _check_hydra_instantiate_compat(
    hydra_pkg: Any,
    instantiate2_mod: Any,
    h_pub: Any,
    dict_cfg_cls: Any,
    oc_internals_ok: bool,
    oc_reason: str,
) -> Tuple[bool, str]:
    """Verify Hydra instantiate hooks AND OmegaConf node layout before installing fast instantiate."""
    ver = getattr(hydra_pkg, "__version__", "")
    ok, reason = _version_in_range(ver, _HYDRA_MIN_VERSION, _HYDRA_MAX_EXCLUSIVE)
    if not ok:
        return False, f"hydra {reason}"
    if not oc_internals_ok:
        return False, f"requires compatible OmegaConf internals ({oc_reason})"
    if not callable(getattr(dict_cfg_cls, "_get_full_key", None)):
        return False, "DictConfig._get_full_key is not callable"

    orig_impl = getattr(instantiate2_mod, "_instantiate_impl", None)
    if orig_impl is not None:
        ok, reason = _check_callable_positional_arity(
            orig_impl,
            "hydra._internal.instantiate._instantiate2._instantiate_impl",
            min_positional=3,
            max_positional=3,
        )
        if not ok:
            return False, reason
    else:
        for label, fn in (
            ("_instantiate2.instantiate", getattr(instantiate2_mod, "instantiate", None)),
            ("hydra.utils.instantiate", getattr(h_pub, "instantiate", None)),
        ):
            ok, reason = _check_callable_positional_arity(fn, label, min_positional=1)
            if not ok:
                return False, reason

    orig_resolve_target = getattr(instantiate2_mod, "_resolve_target", None)
    if orig_resolve_target is None:
        return False, "_instantiate2._resolve_target missing (required for Hydra target policy)"
    ok, reason = _check_callable_positional_arity(
        orig_resolve_target,
        "_instantiate2._resolve_target",
        min_positional=2,
        max_positional=2,
        required_kw_names=("full_key",),
    )
    if not ok:
        return False, reason

    orig_call_target = getattr(instantiate2_mod, "_call_target", None)
    if orig_call_target is None:
        return False, "_instantiate2._call_target missing (required for Hydra target invocation)"
    ok, reason = _check_callable_positional_arity(
        orig_call_target,
        "_instantiate2._call_target",
        min_positional=5,
        max_positional=5,
    )
    if not ok:
        return False, reason
    return True, "ok"


def fast_yaml_safe_load(stream: Union[str, bytes, TextIO, BinaryIO]) -> Any:
    """Load YAML using libyaml's C-accelerated ``CSafeLoader`` when available."""
    return yaml.load(stream, Loader=CSafeLoader)


def get_fast_omegaconf_yaml_loader() -> Any:
    """Return a cached ``CSafeLoader`` subclass matching OmegaConf's exact YAML semantics."""
    global _CACHED_OMEGACONF_LOADER
    if _CACHED_OMEGACONF_LOADER is not None:
        return _CACHED_OMEGACONF_LOADER

    class _FastOmegaConfLoader(CSafeLoader):  # type: ignore[misc,valid-type]
        def construct_mapping(self, node: yaml.Node, deep: bool = False) -> Any:
            keys = set()
            for key_node, _ in node.value:
                if key_node.tag != yaml.resolver.BaseResolver.DEFAULT_SCALAR_TAG:
                    continue
                if key_node.value in keys:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key_node.value}",
                        key_node.start_mark,
                    )
                keys.add(key_node.value)
            return super().construct_mapping(node, deep=deep)

    _FastOmegaConfLoader.yaml_implicit_resolvers = {
        k: list(v) for k, v in CSafeLoader.yaml_implicit_resolvers.items()
    }
    _FastOmegaConfLoader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            """^(?:
         [-+]?[0-9]+(?:_[0-9]+)*\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9]+(?:_[0-9]+)*(?:[eE][-+]?[0-9]+)
        |\\.[0-9]+(?:_[0-9]+)*(?:[eE][-+][0-9]+)?
        |[-+]?[0-9]+(?:_[0-9]+)*(?::[0-5]?[0-9])+\\.[0-9_]*
        |[-+]?\\.(?:inf|Inf|INF)
        |\\.(?:nan|NaN|NAN))$""",
            re.X,
        ),
        list("-+0123456789."),
    )
    _FastOmegaConfLoader.yaml_implicit_resolvers = {
        k: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:timestamp"]
        for k, resolvers in _FastOmegaConfLoader.yaml_implicit_resolvers.items()
    }
    _FastOmegaConfLoader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:pathlib.Path",
        lambda loader, node: pathlib.Path(*loader.construct_sequence(node)),
    )
    _FastOmegaConfLoader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
        lambda loader, node: pathlib.PosixPath(*loader.construct_sequence(node)),
    )
    _FastOmegaConfLoader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:pathlib.WindowsPath",
        lambda loader, node: pathlib.WindowsPath(*loader.construct_sequence(node)),
    )
    _CACHED_OMEGACONF_LOADER = _FastOmegaConfLoader
    return _CACHED_OMEGACONF_LOADER


def _patch_omegaconf_fast_paths() -> bool:
    """Accelerate plain primitive-scalar ListConfig creation, merging, and AnyNode deepcopy.

    Preserves exact OmegaConf node structure, flags, interpolation handling, and validation semantics
    by verifying version & internal layout up front (skipping cleanly on incompatible versions) and
    falling back to stock OmegaConf whenever any non-primitive, interpolation, MISSING, or custom
    element type / flag is present.
    """
    import omegaconf
    from omegaconf import AnyNode, DictConfig, ListConfig
    from omegaconf.base import Box, ContainerMetadata, Metadata, Node
    from omegaconf.basecontainer import BaseContainer

    ver = str(getattr(omegaconf, "__version__", ""))
    if getattr(ListConfig, "_nuplan_fast_patched", False):
        _PATCH_STATUS["omegaconf_fast_paths"] = {"patched": True, "reason": "ok", "version": ver}
        return True

    ok, reason = _check_omegaconf_internals_compat(
        omegaconf, AnyNode, DictConfig, ListConfig, Box, ContainerMetadata, Metadata, BaseContainer, Node
    )
    if not ok:
        _PATCH_STATUS["omegaconf_fast_paths"] = {"patched": False, "reason": reason, "version": ver}
        logger.debug("Skipping OmegaConf fast-path monkey-patches (safe fallback): %s", reason)
        return False

    orig_set_value_impl = ListConfig._set_value_impl
    orig_list_merge = BaseContainer._list_merge
    orig_any_deepcopy = AnyNode.__deepcopy__
    orig_list_deepcopy = ListConfig.__deepcopy__
    orig_re_parent = Box._re_parent

    def _make_plain_any_nodes(items: Any, parent: Any) -> Optional[List[Any]]:
        out: List[Any] = []
        append = out.append
        for idx, v in enumerate(items):
            tv = type(v)
            if tv is str:
                if "${" in v or v == "???":
                    return None
            elif tv not in _SCALAR_TYPES:
                return None
            m = _NEW_OBJ(Metadata)
            m.__dict__ = {
                "ref_type": Any,
                "object_type": None,
                "optional": True,
                "key": idx,
                "flags": {},
                "flags_root": False,
                "resolver_cache": defaultdict(dict),
            }
            n = _NEW_OBJ(AnyNode)
            n.__dict__ = {"_val": v, "_metadata": m, "_parent": parent, "_flags_cache": None}
            append(n)
        return out

    def _clone_plain_any_nodes(src_nodes: List[Any], parent: Any) -> Optional[List[Any]]:
        out: List[Any] = []
        append = out.append
        for idx, src_n in enumerate(src_nodes):
            if type(src_n) is not AnyNode:
                return None
            sm = src_n.__dict__["_metadata"]
            if sm.flags or sm.flags_root or sm.ref_type is not Any or not sm.optional or sm.resolver_cache:
                return None
            v = src_n.__dict__["_val"]
            tv = type(v)
            if tv is str:
                if "${" in v or v == "???":
                    return None
            elif tv not in _SCALAR_TYPES:
                return None
            m = _NEW_OBJ(Metadata)
            m.__dict__ = {
                "ref_type": Any,
                "object_type": None,
                "optional": True,
                "key": idx,
                "flags": {},
                "flags_root": False,
                "resolver_cache": defaultdict(dict),
            }
            n = _NEW_OBJ(AnyNode)
            n.__dict__ = {"_val": v, "_metadata": m, "_parent": parent, "_flags_cache": None}
            append(n)
        return out

    def _fast_any_deepcopy(self: Any, memo: Dict[int, Any]) -> Any:
        if type(self) is AnyNode:
            v = self.__dict__["_val"]
            if type(v) in _SCALAR_TYPES:
                sm = self.__dict__["_metadata"]
                if not sm.resolver_cache:
                    m = _NEW_OBJ(Metadata)
                    m.__dict__ = {
                        "ref_type": sm.ref_type,
                        "object_type": sm.object_type,
                        "optional": sm.optional,
                        "key": sm.key,
                        "flags": dict(sm.flags) if sm.flags else {},
                        "flags_root": sm.flags_root,
                        "resolver_cache": defaultdict(dict),
                    }
                    n = _NEW_OBJ(AnyNode)
                    n.__dict__ = {"_val": v, "_metadata": m, "_parent": None, "_flags_cache": None}
                    memo[id(self)] = n
                    return n
        return orig_any_deepcopy(self, memo)

    def _fast_list_deepcopy(self: Any, memo: Dict[int, Any]) -> Any:
        if type(self) is ListConfig:
            sc = self.__dict__["_content"]
            sm = self.__dict__["_metadata"]
            if (
                type(sc) is list
                and len(sc) >= 8
                and type(sm) is ContainerMetadata
                and sm.element_type is Any
                and not sm.resolver_cache
                and len(sm.__dict__) == 9
            ):
                res = _NEW_OBJ(ListConfig)
                nodes = _clone_plain_any_nodes(sc, res)
                if nodes is not None:
                    cm = _NEW_OBJ(ContainerMetadata)
                    cm.__dict__ = {
                        "ref_type": sm.ref_type,
                        "object_type": sm.object_type,
                        "optional": sm.optional,
                        "key": sm.key,
                        "flags": dict(sm.flags) if sm.flags else {},
                        "flags_root": sm.flags_root,
                        "resolver_cache": defaultdict(dict),
                        "key_type": sm.key_type,
                        "element_type": sm.element_type,
                    }
                    res.__dict__.update(
                        {
                            "_content": nodes,
                            "_metadata": cm,
                            "_parent": None,
                            "_flags_cache": None,
                        }
                    )
                    memo[id(self)] = res
                    return res
        return orig_list_deepcopy(self, memo)

    def _fast_set_value_impl(self: Any, value: Any, flags: Optional[Dict[str, bool]] = None) -> None:
        if self._metadata.element_type is Any and not self._get_flag("readonly"):
            tv = type(value)
            if (tv is list or tv is tuple) and len(value) >= 8:
                nodes = _make_plain_any_nodes(value, self)
                if nodes is not None:
                    self.__dict__["_content"] = nodes
                    self._metadata.object_type = list
                    return
            elif tv is ListConfig:
                sc = value.__dict__["_content"]
                if type(sc) is list and len(sc) >= 8:
                    nodes = _clone_plain_any_nodes(sc, self)
                    if nodes is not None:
                        self._metadata.flags = dict(flags) if flags else {}
                        self.__dict__["_content"] = nodes
                        self._metadata.object_type = list
                        return
        orig_set_value_impl(self, value, flags)

    @staticmethod
    def _fast_list_merge(dest: Any, src: Any) -> None:
        if (
            type(dest) is ListConfig
            and type(src) is ListConfig
            and dest._metadata.element_type is Any
            and not dest._get_flag("readonly")
            and not dest._metadata.resolver_cache
            and not src._metadata.resolver_cache
        ):
            sc = src.__dict__["_content"]
            if type(sc) is list and len(sc) >= 8:
                nodes = _clone_plain_any_nodes(sc, dest)
                if nodes is not None:
                    dest.__dict__["_content"] = nodes
                    dest.__dict__["_flags_cache"] = None
                    flags = src._metadata.flags
                    if flags:
                        for flag, value in flags.items():
                            if value is not None:
                                dest._set_flag(flag, value)
                    return
        orig_list_merge(dest, src)

    def _fast_re_parent(self: Any) -> None:
        ts = type(self)
        if ts is DictConfig:
            content = self.__dict__["_content"]
            if type(content) is dict:
                for value in content.values():
                    tv = type(value)
                    if tv is AnyNode:
                        vd = value.__dict__
                        vd["_parent"] = self
                        vd["_flags_cache"] = None
                    elif tv is DictConfig or tv is ListConfig:
                        vd = value.__dict__
                        vd["_parent"] = self
                        vd["_flags_cache"] = None
                        _fast_re_parent(value)
                    elif value is not None:
                        value._set_parent(self)
                        if isinstance(value, Box):
                            value._re_parent()
            return
        if ts is ListConfig:
            content = self.__dict__["_content"]
            if type(content) is list:
                for item in content:
                    ti = type(item)
                    if ti is AnyNode:
                        idict = item.__dict__
                        idict["_parent"] = self
                        idict["_flags_cache"] = None
                    elif ti is DictConfig or ti is ListConfig:
                        idict = item.__dict__
                        idict["_parent"] = self
                        idict["_flags_cache"] = None
                        _fast_re_parent(item)
                    elif item is not None:
                        item._set_parent(self)
                        if isinstance(item, Box):
                            item._re_parent()
            return
        orig_re_parent(self)

    ListConfig._set_value_impl = _fast_set_value_impl  # type: ignore[method-assign]
    ListConfig.__deepcopy__ = _fast_list_deepcopy  # type: ignore[method-assign]
    BaseContainer._list_merge = _fast_list_merge  # type: ignore[assignment]
    AnyNode.__deepcopy__ = _fast_any_deepcopy  # type: ignore[method-assign]
    Box._re_parent = _fast_re_parent  # type: ignore[method-assign]
    ListConfig._nuplan_fast_patched = True  # type: ignore[attr-defined]
    _PATCH_STATUS["omegaconf_fast_paths"] = {"patched": True, "reason": "ok", "version": ver}
    return True


def enable_fast_hydra() -> bool:
    """Install cached ``_locate`` and fast-path ``instantiate`` into Hydra (version & schema guarded)."""
    global _HYDRA_PATCHED
    if _HYDRA_PATCHED:
        return True
    try:
        import hydra
        import hydra.utils as h_pub
        import omegaconf
        from hydra._internal import utils as h_utils
        from hydra._internal.instantiate import _instantiate2
        from hydra.types import TargetConf
        from omegaconf import MISSING, AnyNode, DictConfig, ListConfig
        from omegaconf._utils import is_structured_config
        from omegaconf.base import Box, ContainerMetadata, Metadata, Node
        from omegaconf.basecontainer import BaseContainer
    except Exception as exc:
        reason = f"import unavailable: {exc}"
        _PATCH_STATUS["hydra_locate"] = {"patched": False, "reason": reason, "version": ""}
        _PATCH_STATUS["hydra_instantiate"] = {"patched": False, "reason": reason, "version": ""}
        return False

    hydra_ver = str(getattr(hydra, "__version__", ""))
    locate_ok, locate_reason = _check_hydra_locate_compat(hydra, h_utils, _instantiate2, oc_pkg=omegaconf)

    # Check OmegaConf internal compatibility (re-checked cleanly even if enable_fast_hydra called standalone).
    if getattr(ListConfig, "_nuplan_fast_patched", False) and _PATCH_STATUS["omegaconf_fast_paths"]["patched"]:
        oc_internals_ok, oc_reason = True, "ok"
    else:
        oc_internals_ok, oc_reason = _check_omegaconf_internals_compat(
            omegaconf, AnyNode, DictConfig, ListConfig, Box, ContainerMetadata, Metadata, BaseContainer, Node
        )

    inst_ok, inst_reason = _check_hydra_instantiate_compat(
        hydra, _instantiate2, h_pub, DictConfig, oc_internals_ok, oc_reason
    )

    if not locate_ok and not inst_ok:
        _PATCH_STATUS["hydra_locate"] = {"patched": False, "reason": locate_reason, "version": hydra_ver}
        _PATCH_STATUS["hydra_instantiate"] = {"patched": False, "reason": inst_reason, "version": hydra_ver}
        logger.debug("Skipping Hydra fast-path monkey-patches (safe fallback): locate=%s, inst=%s", locate_reason, inst_reason)
        return False

    orig_locate: Callable[[str], Any] = h_utils._locate
    orig_resolve_target = getattr(_instantiate2, "_resolve_target", None)
    orig_call_target = getattr(_instantiate2, "_call_target", None)
    locate_cache: Dict[str, Any] = {}
    safe_target_cache: Dict[str, Any] = {}

    def _cached_locate(path: str) -> Any:
        res = locate_cache.get(path)
        if res is not None:
            return res
        res = orig_locate(path)
        locate_cache[path] = res
        return res

    if locate_ok:
        h_utils._locate = _cached_locate  # type: ignore[assignment]
        _instantiate2._locate = _cached_locate  # type: ignore[assignment]
        _PATCH_STATUS["hydra_locate"] = {"patched": True, "reason": "ok", "version": hydra_ver}
    else:
        _PATCH_STATUS["hydra_locate"] = {"patched": False, "reason": locate_reason, "version": hydra_ver}
        logger.debug("Skipping Hydra _locate patch (safe fallback): %s", locate_reason)

    if not inst_ok:
        _PATCH_STATUS["hydra_instantiate"] = {"patched": False, "reason": inst_reason, "version": hydra_ver}
        logger.debug("Skipping Hydra instantiate patch (safe fallback): %s", inst_reason)
        _HYDRA_PATCHED = locate_ok
        return locate_ok

    def _cached_safe_target(path: str) -> Any:
        if os.environ.get("HYDRA_INSTANTIATE_ALLOWLIST_OVERRIDE"):
            if callable(orig_resolve_target):
                return orig_resolve_target(path, full_key="")
            return _cached_locate(path)
        res = safe_target_cache.get(path)
        if res is not None:
            return res
        if callable(orig_resolve_target):
            res = orig_resolve_target(path, full_key="")
        else:
            res = _cached_locate(path)
        safe_target_cache[path] = res
        return res

    orig_impl = getattr(_instantiate2, "_instantiate_impl", None)
    orig_instantiate = _instantiate2.instantiate

    _safe_override_scalars = (int, float, bool, type(None))
    _hydra_control_keys = frozenset(("_recursive_", "_convert_", "_partial_", "_target_", "_args_"))

    class _TargetPlan:
        __slots__ = ("fn", "full_key", "items")

        def __init__(self, fn: Any, full_key: str, items: List[Tuple[str, Any]]) -> None:
            self.fn = fn
            self.full_key = full_key
            self.items = items

    class _ListPlan:
        __slots__ = ("items",)

        def __init__(self, items: List[Any]) -> None:
            self.items = items

    class _DictPlan:
        __slots__ = ("items",)

        def __init__(self, items: List[Tuple[str, Any]]) -> None:
            self.items = items

    def _is_safe_override_value(v: Any) -> bool:
        tv = type(v)
        if tv in _safe_override_scalars:
            return True
        if tv is str:
            return "${" not in v and v != "???" and v is not MISSING
        if isinstance(v, (dict, list, tuple, Mapping, Sequence, Node, TargetConf, type)):
            return False
        if dataclasses.is_dataclass(v) or is_structured_config(v):
            return False
        return True

    def _plan_node(
        node: Any,
        convert_all: bool,
        full_key: str,
        depth: int,
    ) -> Tuple[bool, Any]:
        """Pure-static validation & plan construction; never invokes user constructors."""
        if depth > 4:
            return False, None
        tn = type(node)
        if tn is AnyNode:
            meta = node.__dict__["_metadata"]
            if meta.ref_type is not Any or meta.resolver_cache:
                return False, None
            v = node.__dict__["_val"]
            if v is MISSING:
                return False, None
            tv = type(v)
            if tv is str:
                if "${" in v or v == "???":
                    return False, None
                return True, v
            if tv in _SCALAR_TYPES:
                return True, v
            return False, None
        if tn is ListConfig:
            if not convert_all:
                return False, None
            meta = node.__dict__["_metadata"]
            if meta.resolver_cache:
                return False, None
            c = node.__dict__["_content"]
            if type(c) is not list:
                return False, None
            out_list: List[Any] = []
            has_subplan = False
            for idx, ch in enumerate(c):
                ck = f"{full_key}[{idx}]" if full_key else f"[{idx}]"
                ok, val = _plan_node(ch, convert_all, ck, depth + 1)
                if not ok:
                    return False, None
                if isinstance(val, (_TargetPlan, _ListPlan, _DictPlan)):
                    has_subplan = True
                out_list.append(val)
            return True, (_ListPlan(out_list) if has_subplan else out_list)
        if tn is DictConfig:
            meta = node.__dict__["_metadata"]
            if meta.object_type not in (None, dict) or meta.ref_type not in (Any, dict) or meta.resolver_cache:
                return False, None
            c = node.__dict__["_content"]
            if type(c) is not dict:
                return False, None
            if "_target_" in c:
                return _plan_instantiate_dict(node, {}, convert_all, full_key, depth + 1)
            if not convert_all or "_convert_" in c or "_recursive_" in c or "_partial_" in c:
                return False, None
            out_items: List[Tuple[str, Any]] = []
            has_subplan = False
            for k, ch in c.items():
                ck = f"{full_key}.{k}" if full_key else str(k)
                ok, val = _plan_node(ch, convert_all, ck, depth + 1)
                if not ok:
                    return False, None
                if isinstance(val, (_TargetPlan, _ListPlan, _DictPlan)):
                    has_subplan = True
                out_items.append((k, val))
            if has_subplan:
                return True, _DictPlan(out_items)
            return True, dict(out_items)
        return False, None

    def _plan_instantiate_dict(
        config: Any,
        overrides: Dict[str, Any],
        parent_convert_all: Optional[bool],
        full_key: str,
        depth: int,
    ) -> Tuple[bool, Optional[_TargetPlan]]:
        """Phase 1: validate entire tree & resolve targets statically without invoking constructors."""
        if depth > 4 or type(config) is not DictConfig:
            return False, None
        meta = config.__dict__["_metadata"]
        if meta.object_type not in (None, dict) or meta.ref_type not in (Any, dict) or meta.resolver_cache:
            return False, None
        content = config.__dict__["_content"]
        if type(content) is not dict or "_target_" not in content:
            return False, None
        if "_args_" in content or "_partial_" in content:
            return False, None
        t_node = content["_target_"]
        if type(t_node) is not AnyNode:
            return False, None
        t_val = t_node.__dict__["_val"]
        if type(t_val) is not str or "${" in t_val or t_val == "???" or t_val == "functools.partial":
            return False, None
        conv_node = content.get("_convert_")
        if conv_node is None:
            convert_all = bool(parent_convert_all)
        elif type(conv_node) is AnyNode:
            conv_val = conv_node.__dict__["_val"]
            if conv_val not in (None, "none", "all", "partial", "object"):
                return False, None
            convert_all = conv_val in ("all", "partial", "object")
        else:
            return False, None
        rec_node = content.get("_recursive_")
        if rec_node is not None and not (type(rec_node) is AnyNode and rec_node.__dict__["_val"] is True):
            return False, None

        # Validate overrides strictly: reject containers, dataclasses, configs, interpolations,
        # and overrides colliding with non-AnyNode / typed fields in config.
        if overrides:
            for ok_k, ok_v in overrides.items():
                if ok_k in _hydra_control_keys:
                    return False, None
                if not _is_safe_override_value(ok_v):
                    return False, None
                existing = content.get(ok_k)
                if existing is not None:
                    if type(existing) is not AnyNode or existing.__dict__["_metadata"].ref_type is not Any:
                        return False, None

        # Resolve target callable statically (no invocation yet)
        try:
            fn = _cached_safe_target(t_val)
        except Exception:
            return False, None

        plan_items: List[Tuple[str, Any]] = []
        for k, vnode in content.items():
            if type(k) is not str:
                return False, None
            if k in ("_target_", "_convert_", "_recursive_"):
                continue
            if k in overrides:
                continue
            ck = f"{full_key}.{k}" if full_key else str(k)
            ok, val = _plan_node(vnode, convert_all, ck, depth + 1)
            if not ok:
                return False, None
            plan_items.append((k, val))
        for k, v in overrides.items():
            plan_items.append((k, v))
        return True, _TargetPlan(fn, full_key, plan_items)

    def _exec_plan(node: Any) -> Any:
        """Phase 2: execute a fully validated plan once, never retrying on constructor exceptions."""
        tn = type(node)
        if tn is _TargetPlan:
            resolved_kwargs = {k: _exec_plan(v) for k, v in node.items}
            if callable(orig_call_target):
                return orig_call_target(node.fn, False, (), resolved_kwargs, node.full_key)
            return node.fn(**resolved_kwargs)
        if tn is _ListPlan:
            return [_exec_plan(ch) for ch in node.items]
        if tn is _DictPlan:
            return {k: _exec_plan(v) for k, v in node.items}
        return node

    def _can_use_fast_instantiate(config: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
        return type(config) is DictConfig and not args

    if callable(orig_impl):
        # Hook _instantiate_impl so even callers that imported `from hydra.utils import instantiate`
        # before importing `nuplan` get the fast path, while preserving Hydra's target policy wrapper.
        def _fast_instantiate_impl(config: Any, args: Any, kwargs: Any) -> Any:
            if _can_use_fast_instantiate(config, args, kwargs):
                root_key = config._get_full_key(None) or ""
                ok, plan = _plan_instantiate_dict(config, kwargs, False, root_key, 0)
                if ok and plan is not None:
                    return _exec_plan(plan)
            return orig_impl(config, args, kwargs)

        _instantiate2._instantiate_impl = _fast_instantiate_impl  # type: ignore[assignment]
    else:

        def _fast_instantiate(config: Any, *args: Any, **kwargs: Any) -> Any:
            if _can_use_fast_instantiate(config, args, kwargs):
                root_key = config._get_full_key(None) or ""
                ok, plan = _plan_instantiate_dict(config, kwargs, False, root_key, 0)
                if ok and plan is not None:
                    return _exec_plan(plan)
            return orig_instantiate(config, *args, **kwargs)

        _instantiate2.instantiate = _fast_instantiate  # type: ignore[assignment]
        h_pub.instantiate = _fast_instantiate  # type: ignore[assignment]

    _PATCH_STATUS["hydra_instantiate"] = {"patched": True, "reason": "ok", "version": hydra_ver}
    _HYDRA_PATCHED = True
    return True


def enable_fast_yaml_loader() -> bool:
    """Install ``CSafeLoader``, OmegaConf fast paths, and Hydra fast instantiate. Idempotent.

    Each patch group (YAML C-loader, OmegaConf internal fast paths, Hydra locate/instantiate)
    is independently compatibility-checked; incompatible third-party versions safely fall back
    to stock behavior without raising or mutating internals.
    """
    global _OMEGACONF_PATCHED
    if _OMEGACONF_PATCHED:
        enable_fast_hydra()
        return True
    if not hasattr(yaml, "CSafeLoader"):
        _PATCH_STATUS["omegaconf_yaml_loader"] = {
            "patched": False,
            "reason": "yaml.CSafeLoader unavailable",
            "version": "",
        }
        return False
    try:
        import omegaconf
        import omegaconf._utils as oc_utils
        import omegaconf.omegaconf as oc_mod

        oc_ver = str(getattr(omegaconf, "__version__", ""))
        loader_ok, loader_reason = _check_omegaconf_yaml_loader_compat(oc_utils, oc_mod, oc_ver=oc_ver)
        if loader_ok:
            c_loader = get_fast_omegaconf_yaml_loader()

            def _get_c_loader() -> Any:
                return c_loader

            oc_utils.get_yaml_loader = _get_c_loader  # type: ignore[assignment]
            if hasattr(oc_mod, "get_yaml_loader"):
                oc_mod.get_yaml_loader = _get_c_loader  # type: ignore[assignment]
            _PATCH_STATUS["omegaconf_yaml_loader"] = {"patched": True, "reason": "ok", "version": oc_ver}
        else:
            _PATCH_STATUS["omegaconf_yaml_loader"] = {"patched": False, "reason": loader_reason, "version": oc_ver}
            logger.debug("Skipping OmegaConf CSafeLoader patch (safe fallback): %s", loader_reason)

        oc_fast_ok = _patch_omegaconf_fast_paths()
        hydra_ok = enable_fast_hydra()
        _OMEGACONF_PATCHED = loader_ok or oc_fast_ok
        return loader_ok or oc_fast_ok or hydra_ok
    except Exception as exc:
        logger.debug("Fast YAML/OmegaConf/Hydra initialization fell back cleanly: %s", exc)
        return False
