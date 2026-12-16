"""Fast Hydra-compatible instantiation helpers for repeated OmegaConf configs."""

from __future__ import annotations

import copy
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple

from hydra._internal.utils import _locate
from hydra.utils import instantiate as _hydra_instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

_LOCATE_CACHE: Dict[str, Any] = {}
_UNSUPPORTED_HYDRA_KEYS = frozenset({"_partial_", "_args_"})
_ALLOWED_CONVERT_VALUES = frozenset({"none", "partial", "object", "all"})


def locate_cached(target: str) -> Any:
    """Cached wrapper around ``hydra._internal.utils._locate``."""
    obj = _LOCATE_CACHE.get(target)
    if obj is None:
        obj = _locate(target)
        _LOCATE_CACHE[target] = obj
    return obj


class _CallNode:
    """Compiled recursive instantiation node: ``target_fn(**evaluated_kwargs)``."""

    __slots__ = ("target_fn", "items")

    def __init__(self, target_fn: Callable[..., Any], items: Tuple[Tuple[str, Any, bool], ...]) -> None:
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
        return self.target_fn(**kwargs)


def _eval_plan_value(val: Any) -> Any:
    t = type(val)
    if t is _CallNode:
        return val.instantiate()
    if t is list:
        return [_eval_plan_value(x) for x in val]
    if t is dict:
        return {k: _eval_plan_value(v) for k, v in val.items()}
    return copy.deepcopy(val)


def _compile_value(raw: Any, convert_all: bool = False) -> Tuple[Any, bool]:
    """Compile a plain container value from ``OmegaConf.to_container(..., resolve=True)``.

    Returns ``(compiled_value, is_dynamic)`` where ``is_dynamic=False`` means the value is
    an immutable primitive that can be shared directly across calls without copying.
    """
    t = type(raw)
    if raw is None or t is int or t is float or t is str or t is bool:
        return raw, False
    if t is dict:
        if "_target_" in raw:
            node = _compile_call_dict(raw)
            if node is None:
                raise ValueError("unsupported hydra directive")
            return node, True
        if not convert_all:
            # Preserve Hydra _convert_="none" semantics (nested non-_target_ DictConfigs stay DictConfig).
            raise ValueError("nested non-target dict")
        compiled_d: Dict[Any, Any] = {}
        for k, v in raw.items():
            cv, _ = _compile_value(v, convert_all=True)
            compiled_d[k] = cv
        return compiled_d, True
    if t is list:
        compiled_l: List[Any] = []
        for x in raw:
            cx, _ = _compile_value(x, convert_all=convert_all)
            compiled_l.append(cx)
        return compiled_l, True
    return raw, True


def _compile_call_dict(
    raw: Dict[Any, Any],
    exclude_keys: Optional[Collection[str]] = None,
) -> Optional[_CallNode]:
    target = raw.get("_target_")
    if not isinstance(target, str) or not target:
        return None
    convert_all = False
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
            convert_all = cv_mode == "all"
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
        cv, dyn = _compile_value(v, convert_all=convert_all)
        items.append((k, cv, dyn))
    return _CallNode(target_fn, tuple(items))


def compile_instantiate_plan(
    cfg: Any,
    exclude_keys: Optional[Collection[str]] = None,
) -> Optional[Callable[..., Any]]:
    """Compile an OmegaConf ``DictConfig`` (or plain dict) into a fast reusable factory.

    Returns ``None`` if ``cfg`` uses advanced Hydra directives or cannot be resolved cleanly,
    signaling the caller to fall back to ``hydra.utils.instantiate``.
    """
    try:
        if isinstance(cfg, (DictConfig, ListConfig)):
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
        return node.instantiate(overrides if overrides else None)

    return _factory


def _fast_resolve_cfg_value(val: Any, convert_all: bool = False) -> Any:
    """Resolve an OmegaConf value directly without full ``to_container`` + ``OmegaConf.merge``."""
    if isinstance(val, DictConfig):
        if "_target_" in val:
            return _fast_instantiate_dictconfig(val, None)
        if not convert_all:
            raise ValueError("nested non-target DictConfig")
        return {k: _fast_resolve_cfg_value(val[k], convert_all=True) for k in val.keys()}
    if isinstance(val, ListConfig):
        return [_fast_resolve_cfg_value(val[i], convert_all=convert_all) for i in range(len(val))]
    return val


def _fast_instantiate_dictconfig(cfg: DictConfig, overrides: Optional[Dict[str, Any]]) -> Any:
    keys = list(cfg.keys())
    target = cfg["_target_"]
    if not isinstance(target, str) or not target:
        raise ValueError("non-string _target_")
    convert_all = False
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
            convert_all = cv_mode == "all"
            continue
        if k.startswith("_") and k not in ("_target_", "_recursive_"):
            raise ValueError("special hydra key")
    target_fn = locate_cached(target)
    kwargs: Dict[str, Any] = {}
    for k in keys:
        if k in ("_target_", "_recursive_", "_convert_"):
            continue
        if overrides and k in overrides:
            continue
        kwargs[k] = _fast_resolve_cfg_value(cfg[k], convert_all=convert_all)
    if overrides:
        kwargs.update(overrides)
    return target_fn(**kwargs)


def fast_instantiate(cfg: Any, **overrides: Any) -> Any:
    """Drop-in fast equivalent of ``hydra.utils.instantiate(cfg, **overrides)``.

    Reads ``cfg`` live on every call (safe even if ``cfg`` is mutated in place) while skipping
    Hydra's deepcopy/merge/locate overhead. Falls back transparently to ``hydra.utils.instantiate``
    for any advanced directive or error.
    """
    if isinstance(cfg, DictConfig) and "_target_" in cfg:
        try:
            return _fast_instantiate_dictconfig(cfg, overrides if overrides else None)
        except Exception:
            pass
    return _hydra_instantiate(cfg, **overrides)
