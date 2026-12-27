"""Fast Hydra-compatible instantiation helpers for repeated OmegaConf configs."""

from __future__ import annotations

import copy
import re
from typing import Any, Callable, Collection, Dict, List, Optional, Set, Tuple

from hydra._internal.utils import _locate
from hydra.errors import InstantiationException
from hydra.utils import instantiate as _hydra_instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict, read_write

_LOCATE_CACHE: Dict[str, Any] = {}
_UNSUPPORTED_HYDRA_KEYS = frozenset({"_partial_", "_args_"})
_ALLOWED_CONVERT_VALUES = frozenset({"none", "partial", "object", "all"})
_INTERP_RE = re.compile(r"\$\{([^}]+)\}")
_SIMPLE_REF_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def locate_cached(target: str) -> Any:
    """Cached wrapper around ``hydra._internal.utils._locate``."""
    obj = _LOCATE_CACHE.get(target)
    if obj is None:
        obj = _locate(target)
        _LOCATE_CACHE[target] = obj
    return obj


def fast_has_key(cfg: Any, key: Any) -> bool:
    """O(1) equivalent of ``key in cfg`` avoiding OmegaConf struct-mode exception formatting."""
    if isinstance(cfg, dict):
        return key in cfg
    content = getattr(cfg, "_content", None)
    if isinstance(content, dict) and isinstance(key, str):
        meta = getattr(cfg, "_metadata", None)
        key_type = getattr(meta, "key_type", None) if meta is not None else None
        if key_type in (None, Any, str, object) and key not in content:
            return False
    return key in cfg


def _overrides_need_hydra(overrides: Dict[str, Any]) -> bool:
    """Return True if any override uses Hydra directives, interpolations, MISSING, or container values."""
    for k, v in overrides.items():
        if not isinstance(k, str) or k.startswith("_"):
            return True
        if isinstance(v, (dict, list, tuple, DictConfig, ListConfig)):
            return True
        if isinstance(v, str) and ("${" in v or v == "???"):
            return True
    return False


def _scan_interpolations(cfg: Any) -> Tuple[Set[str], bool]:
    """Scan an unresolved OmegaConf/dict config for ``${...}`` interpolation roots.

    Returns ``(simple_roots, has_complex_interp)``. When ``has_complex_interp`` is True or any
    override key appears in ``simple_roots``, callers must fall back to ``hydra.utils.instantiate``
    so overrides properly re-evaluate interpolations.
    """
    roots: Set[str] = set()
    has_complex = False

    def _inspect_str(s: str) -> None:
        nonlocal has_complex
        if "${" not in s:
            return
        matches = _INTERP_RE.findall(s)
        if not matches:
            has_complex = True
            return
        for expr in matches:
            if "${" in expr or not _SIMPLE_REF_RE.match(expr):
                has_complex = True
            else:
                roots.add(expr.split(".", 1)[0])

    def _walk(obj: Any) -> None:
        nonlocal has_complex
        if isinstance(obj, str):
            _inspect_str(obj)
        elif isinstance(obj, DictConfig):
            content = getattr(obj, "_content", None)
            if isinstance(content, dict):
                for k, node in content.items():
                    if isinstance(k, str):
                        _inspect_str(k)
                    _walk(node)
            elif isinstance(content, str):
                _inspect_str(content)
            elif content is not None:
                has_complex = True
        elif isinstance(obj, ListConfig):
            content = getattr(obj, "_content", None)
            if isinstance(content, list):
                for node in content:
                    _walk(node)
            elif isinstance(content, str):
                _inspect_str(content)
            elif content is not None:
                has_complex = True
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str):
                    _inspect_str(k)
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        else:
            raw_val = getattr(obj, "_val", None)
            if isinstance(raw_val, str):
                _inspect_str(raw_val)

    if isinstance(cfg, (DictConfig, ListConfig, dict, list, tuple)):
        _walk(cfg)
    return roots, has_complex


class _ListConfigNode:
    """Template that materializes a fresh ``omegaconf.ListConfig`` on each call."""

    __slots__ = ("items",)

    def __init__(self, items: Tuple[Any, ...]) -> None:
        self.items = items

    def materialize(self) -> ListConfig:
        return ListConfig([_eval_plan_value(x) for x in self.items])


class _CallNode:
    """Compiled recursive instantiation node: ``target_fn(**evaluated_kwargs)``."""

    __slots__ = ("target_name", "target_fn", "items")

    def __init__(
        self,
        target_name: str,
        target_fn: Callable[..., Any],
        items: Tuple[Tuple[str, Any, bool], ...],
    ) -> None:
        self.target_name = target_name
        self.target_fn = target_fn
        # Each item is (key, val_or_node, needs_copy_or_eval)
        self.items = items

    def instantiate(self, overrides: Optional[Dict[str, Any]] = None) -> Any:
        kwargs: Dict[str, Any] = {}
        for k, v, dynamic in self.items:
            if overrides and k in overrides:
                continue
            if dynamic:
                kwargs[k] = _eval_plan_value(v)
            else:
                kwargs[k] = v
        if overrides:
            kwargs.update(overrides)
        try:
            return self.target_fn(**kwargs)
        except InstantiationException:
            raise
        except Exception as exc:
            raise InstantiationException(f"Error in call to target '{self.target_name}':\n{exc!r}") from exc


def _eval_plan_value(val: Any) -> Any:
    t = type(val)
    if t is _CallNode:
        return val.instantiate()
    if t is _ListConfigNode:
        return val.materialize()
    if t is list:
        return [_eval_plan_value(x) for x in val]
    if t is dict:
        return {k: _eval_plan_value(v) for k, v in val.items()}
    if val is None or t is int or t is float or t is str or t is bool:
        return val
    return copy.deepcopy(val)


def _is_structured_dictconfig(val: DictConfig) -> bool:
    try:
        obj_type = OmegaConf.get_type(val)
    except Exception:
        return True
    return obj_type is not None and obj_type is not dict


def _compile_value(raw: Any, convert_mode: str = "none") -> Tuple[Any, bool]:
    """Compile a plain container value from ``OmegaConf.to_container(..., resolve=True)``.

    Returns ``(compiled_value, is_dynamic)`` where ``is_dynamic=False`` means the value is
    an immutable primitive that can be shared directly across calls without copying.
    """
    t = type(raw)
    if raw is None or t is int or t is float or t is str or t is bool:
        return raw, False
    if t is dict:
        if "_target_" in raw:
            node = _compile_call_dict(raw, default_convert_mode=convert_mode)
            if node is None:
                raise ValueError("unsupported hydra directive")
            return node, True
        if convert_mode == "none":
            # Preserve Hydra _convert_="none" semantics (nested non-_target_ DictConfigs stay DictConfig).
            raise ValueError("nested non-target dict")
        compiled_d: Dict[Any, Any] = {}
        for k, v in raw.items():
            cv, _ = _compile_value(v, convert_mode=convert_mode)
            compiled_d[k] = cv
        return compiled_d, True
    if t is list:
        if convert_mode == "none":
            # Preserve Hydra _convert_="none" semantics: lists remain omegaconf.ListConfig.
            # Fall back to Hydra if any element is a dict/target so exact ListConfig wrapping matches.
            lc_items: List[Any] = []
            for x in raw:
                tx = type(x)
                if tx is dict:
                    raise ValueError("dict element inside ListConfig under _convert_='none'")
                cx, _ = _compile_value(x, convert_mode="none")
                lc_items.append(cx)
            return _ListConfigNode(tuple(lc_items)), True
        compiled_l: List[Any] = []
        for x in raw:
            cx, _ = _compile_value(x, convert_mode=convert_mode)
            compiled_l.append(cx)
        return compiled_l, True
    return raw, True


def _compile_call_dict(
    raw: Dict[Any, Any],
    exclude_keys: Optional[Collection[str]] = None,
    default_convert_mode: str = "none",
) -> Optional[_CallNode]:
    target = raw.get("_target_")
    if not isinstance(target, str) or not target:
        return None
    convert_mode = default_convert_mode
    for k in raw:
        if not isinstance(k, str):
            return None
        if k in _UNSUPPORTED_HYDRA_KEYS:
            return None
        if k == "_recursive_" and raw[k] is not True:
            return None
        if k == "_convert_":
            cv_mode = str(raw[k]).lower()
            if cv_mode not in _ALLOWED_CONVERT_VALUES:
                return None
            convert_mode = cv_mode
            continue
        if k.startswith("_") and k not in ("_target_", "_recursive_"):
            return None
    target_fn = locate_cached(target)
    items: List[Tuple[str, Any, bool]] = []
    for k, v in raw.items():
        if k in ("_target_", "_recursive_", "_convert_"):
            continue
        if exclude_keys is not None and k in exclude_keys:
            continue
        cv, dyn = _compile_value(v, convert_mode=convert_mode)
        items.append((k, cv, dyn))
    return _CallNode(target, target_fn, tuple(items))


def _has_structured_non_target_dict(
    cfg: Any,
    convert_mode: str,
    exclude_keys: Optional[Collection[str]] = None,
) -> bool:
    """Return True if ``cfg`` has a structured DictConfig that ``partial``/``object`` preserves as dataclass."""
    if isinstance(cfg, DictConfig):
        if fast_has_key(cfg, "_target_"):
            sub_mode = str(cfg["_convert_"]).lower() if fast_has_key(cfg, "_convert_") else convert_mode
            for k in cfg.keys():
                if k in ("_target_", "_recursive_", "_convert_"):
                    continue
                if exclude_keys is not None and k in exclude_keys:
                    continue
                if _has_structured_non_target_dict(cfg[k], sub_mode):
                    return True
            return False
        if convert_mode in ("partial", "object") and _is_structured_dictconfig(cfg):
            return True
        for k in cfg.keys():
            if _has_structured_non_target_dict(cfg[k], convert_mode):
                return True
        return False
    if isinstance(cfg, ListConfig):
        for i in range(len(cfg)):
            if _has_structured_non_target_dict(cfg[i], convert_mode):
                return True
    return False


def compile_instantiate_plan(
    cfg: Any,
    exclude_keys: Optional[Collection[str]] = None,
) -> Optional[Callable[..., Any]]:
    """Compile an OmegaConf ``DictConfig`` (or plain dict) into a fast reusable factory.

    Returns ``None`` if ``cfg`` uses advanced Hydra directives or cannot be resolved cleanly,
    signaling the caller to fall back to ``hydra.utils.instantiate``.
    """
    try:
        interp_roots, has_complex_interp = _scan_interpolations(cfg)
        if has_complex_interp:
            # Dynamic resolvers (e.g., ${oc.env:...}, ${now:...}) must be evaluated live per call.
            return None
        if isinstance(cfg, DictConfig):
            top_mode = str(cfg["_convert_"]).lower() if fast_has_key(cfg, "_convert_") else "none"
            if _has_structured_non_target_dict(cfg, top_mode, exclude_keys=exclude_keys):
                return None
            raw = OmegaConf.to_container(cfg, resolve=True)
        elif isinstance(cfg, dict):
            raw = cfg
        else:
            return None
        if not isinstance(raw, dict) or "_target_" not in raw:
            return None
        node = _compile_call_dict(raw, exclude_keys=exclude_keys)
        if node is None:
            return None
    except Exception:
        return None

    def _factory(**overrides: Any) -> Any:
        if overrides:
            if _overrides_need_hydra(overrides) or has_complex_interp or (interp_roots and bool(interp_roots & overrides.keys())):
                if exclude_keys is not None:
                    if isinstance(cfg, DictConfig):
                        # Preserve unresolved "${...}" interpolations AND structured dataclass metadata
                        base_cfg = copy.deepcopy(cfg)
                        with open_dict(base_cfg), read_write(base_cfg):
                            for ek in exclude_keys:
                                if ek in base_cfg:
                                    del base_cfg[ek]
                        return _hydra_instantiate(base_cfg, **overrides)
                    elif isinstance(cfg, dict):
                        base_dict = {k: v for k, v in cfg.items() if k not in exclude_keys}
                        return _hydra_instantiate(base_dict, **overrides)
                return _hydra_instantiate(cfg, **overrides)
            return node.instantiate(overrides)
        return node.instantiate(None)

    return _factory


def _prepare_cfg_value_node(val: Any, convert_mode: str = "none") -> Tuple[Any, bool]:
    """Build a pure call-tree representation for a ``DictConfig`` value without invoking targets."""
    if isinstance(val, DictConfig):
        if fast_has_key(val, "_target_"):
            return _prepare_dictconfig_node(val, None, default_convert_mode=convert_mode), True
        if convert_mode == "none":
            raise ValueError("nested non-target DictConfig")
        if convert_mode in ("partial", "object") and _is_structured_dictconfig(val):
            raise ValueError("structured DictConfig under partial/object")
        return {k: _prepare_cfg_value_node(val[k], convert_mode=convert_mode)[0] for k in val.keys()}, True
    if isinstance(val, ListConfig):
        if convert_mode == "none":
            lc_items: List[Any] = []
            for i in range(len(val)):
                elem = val[i]
                if isinstance(elem, (DictConfig, dict)):
                    raise ValueError("dict/DictConfig inside ListConfig under _convert_='none'")
                cv, _ = _prepare_cfg_value_node(elem, convert_mode="none")
                lc_items.append(cv)
            return _ListConfigNode(tuple(lc_items)), True
        return [_prepare_cfg_value_node(val[i], convert_mode=convert_mode)[0] for i in range(len(val))], True
    t = type(val)
    if val is None or t is int or t is float or t is str or t is bool:
        return val, False
    return val, True


def _prepare_dictconfig_node(
    cfg: DictConfig,
    overrides: Optional[Dict[str, Any]],
    default_convert_mode: str = "none",
) -> _CallNode:
    """Validate and prepare a ``_CallNode`` tree from ``cfg`` WITHOUT executing any target callable."""
    keys = list(cfg.keys())
    target = cfg["_target_"]
    if not isinstance(target, str) or not target:
        raise ValueError("non-string _target_")
    convert_mode = default_convert_mode
    for k in keys:
        if not isinstance(k, str):
            raise ValueError("non-string key")
        if k in _UNSUPPORTED_HYDRA_KEYS:
            raise ValueError("unsupported hydra key")
        if k == "_recursive_" and cfg[k] is not True:
            raise ValueError("non-recursive")
        if k == "_convert_":
            cv_mode = str(cfg[k]).lower()
            if cv_mode not in _ALLOWED_CONVERT_VALUES:
                raise ValueError("unsupported _convert_")
            convert_mode = cv_mode
            continue
        if k.startswith("_") and k not in ("_target_", "_recursive_"):
            raise ValueError("special hydra key")
    target_fn = locate_cached(target)
    items: List[Tuple[str, Any, bool]] = []
    for k in keys:
        if k in ("_target_", "_recursive_", "_convert_"):
            continue
        if overrides and k in overrides:
            continue
        cv, dyn = _prepare_cfg_value_node(cfg[k], convert_mode=convert_mode)
        items.append((k, cv, dyn))
    return _CallNode(target, target_fn, tuple(items))


def fast_instantiate(cfg: Any, **overrides: Any) -> Any:
    """Drop-in fast equivalent of ``hydra.utils.instantiate(cfg, **overrides)``.

    Reads ``cfg`` live on every call (safe even if ``cfg`` is mutated in place) while skipping
    Hydra's deepcopy/merge/locate overhead. Falls back transparently to ``hydra.utils.instantiate``
    for advanced directives, interpolation-dependent overrides, or preparation errors; never
    catches or double-invokes target constructor exceptions.
    """
    if isinstance(cfg, DictConfig) and fast_has_key(cfg, "_target_"):
        can_fast = True
        if overrides:
            if _overrides_need_hydra(overrides):
                can_fast = False
            else:
                interp_roots, has_complex_interp = _scan_interpolations(cfg)
                if has_complex_interp or (interp_roots and bool(interp_roots & overrides.keys())):
                    can_fast = False
        if can_fast:
            node: Optional[_CallNode] = None
            try:
                node = _prepare_dictconfig_node(cfg, overrides if overrides else None)
            except Exception:
                node = None
            if node is not None:
                return node.instantiate(overrides if overrides else None)
    return _hydra_instantiate(cfg, **overrides)
