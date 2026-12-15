"""Tests for OmegaConf / Hydra compatibility guards and automatic safe fallback."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from nuplan._fast import yaml_loader as yl


def _run_py_isolated(code: str, env_overrides: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    env["NUPLAN_FAST"] = "0"
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_version_parser_and_range_guards() -> None:
    assert yl._parse_version_tuple("2.3.1") == (2, 3, 1)
    assert yl._parse_version_tuple("2.4.0.dev0") == (2, 4, 0)
    assert yl._parse_version_tuple("1.3") == (1, 3, 0)
    assert yl._parse_version_tuple("not-a-version") is None
    assert yl._parse_version_tuple(None) is None

    assert yl._version_in_range("2.3.0", (2, 3, 0), (2, 4, 0))[0] is True
    assert yl._version_in_range("2.3.1", (2, 3, 0), (2, 4, 0))[0] is True
    assert yl._version_in_range("2.3.99", (2, 3, 0), (2, 4, 0))[0] is True
    assert yl._version_in_range("2.4.0", (2, 3, 0), (2, 4, 0))[0] is False
    assert yl._version_in_range("2.2.9", (2, 3, 0), (2, 4, 0))[0] is False
    assert yl._version_in_range("1.3.8", (1, 3, 0), (1, 4, 0))[0] is True
    assert yl._version_in_range("1.4.0", (1, 3, 0), (1, 4, 0))[0] is False


def test_compatible_installed_versions_enable_all_fast_paths() -> None:
    yl.enable_fast_yaml_loader()
    status = yl.get_fast_yaml_patch_status()
    assert status["omegaconf_yaml_loader"]["patched"] is True
    assert status["omegaconf_fast_paths"]["patched"] is True
    assert status["hydra_locate"]["patched"] is True
    assert status["hydra_instantiate"]["patched"] is True


def test_nuplan_fast_zero_never_patches_omegaconf_or_hydra() -> None:
    code = """
import json
import omegaconf._utils as oc_utils
import omegaconf.omegaconf as oc_mod
from omegaconf import AnyNode, ListConfig
from omegaconf.base import Box
from omegaconf.basecontainer import BaseContainer
from hydra._internal import utils as h_utils
from hydra._internal.instantiate import _instantiate2

orig = (
    oc_utils.get_yaml_loader,
    getattr(oc_mod, "get_yaml_loader", None),
    ListConfig._set_value_impl,
    ListConfig.__deepcopy__,
    BaseContainer._list_merge,
    AnyNode.__deepcopy__,
    Box._re_parent,
    h_utils._locate,
    _instantiate2._locate,
    _instantiate2._instantiate_impl,
)
import nuplan  # noqa: F401
after = (
    oc_utils.get_yaml_loader,
    getattr(oc_mod, "get_yaml_loader", None),
    ListConfig._set_value_impl,
    ListConfig.__deepcopy__,
    BaseContainer._list_merge,
    AnyNode.__deepcopy__,
    Box._re_parent,
    h_utils._locate,
    _instantiate2._locate,
    _instantiate2._instantiate_impl,
)
print(json.dumps({"all_unchanged": all(a is b for a, b in zip(orig, after))}))
"""
    res = _run_py_isolated(code, {"NUPLAN_FAST": "0"})
    assert res["all_unchanged"] is True


def test_simulated_omegaconf_2_4_safely_falls_back() -> None:
    """When OmegaConf is 2.4.0, ALL 4 patch groups must safely skip without mutating OmegaConf or Hydra."""
    code = """
import copy, json
import omegaconf
import omegaconf._utils as oc_utils
from omegaconf import AnyNode, DictConfig, ListConfig, OmegaConf
from omegaconf.base import Box
from omegaconf.basecontainer import BaseContainer
from hydra._internal import utils as h_utils
from hydra._internal.instantiate import _instantiate2
from hydra.utils import instantiate

orig_yaml_loader = oc_utils.get_yaml_loader
orig_set = ListConfig._set_value_impl
orig_list_dc = ListConfig.__deepcopy__
orig_merge = BaseContainer._list_merge
orig_any_dc = AnyNode.__deepcopy__
orig_reparent = Box._re_parent
orig_locate = h_utils._locate
orig_i2_locate = _instantiate2._locate
orig_impl = _instantiate2._instantiate_impl

omegaconf.__version__ = "2.4.0"

from nuplan._fast.yaml_loader import enable_fast_yaml_loader, get_fast_yaml_patch_status
enable_fast_yaml_loader()
status = get_fast_yaml_patch_status()

# Stock OmegaConf & Hydra operations must continue working identically
cfg = OmegaConf.create({"xs": list(range(12)), "pt": {"_target_": "nuplan.common.actor_state.state_representation.Point2D", "x": 3.0, "y": 4.0}})
merged = OmegaConf.merge(cfg, {"xs": list(range(20, 32))})
cloned = copy.deepcopy(merged)
pt = instantiate(cloned.pt)

print(json.dumps({
    "status": status,
    "yaml_loader_untouched": oc_utils.get_yaml_loader is orig_yaml_loader,
    "oc_untouched": (
        ListConfig._set_value_impl is orig_set
        and ListConfig.__deepcopy__ is orig_list_dc
        and BaseContainer._list_merge is orig_merge
        and AnyNode.__deepcopy__ is orig_any_dc
        and Box._re_parent is orig_reparent
    ),
    "hydra_untouched": (
        h_utils._locate is orig_locate
        and _instantiate2._locate is orig_i2_locate
        and _instantiate2._instantiate_impl is orig_impl
    ),
    "pt": [pt.x, pt.y],
    "xs_len": len(cloned.xs),
}))
"""
    res = _run_py_isolated(code)
    assert res["yaml_loader_untouched"] is True
    assert res["oc_untouched"] is True
    assert res["hydra_untouched"] is True
    for group in ("omegaconf_yaml_loader", "omegaconf_fast_paths", "hydra_locate", "hydra_instantiate"):
        assert res["status"][group]["patched"] is False, f"{group} should be skipped under OmegaConf 2.4.0"
        assert "2.4.0" in res["status"][group]["reason"]
    assert res["pt"] == [3.0, 4.0]
    assert res["xs_len"] == 12


def test_simulated_hydra_1_4_safely_falls_back() -> None:
    """When Hydra is 1.4.0, Hydra _locate and instantiate patches must NOT install."""
    code = """
import json
import hydra
import hydra.utils as h_pub
from hydra._internal import utils as h_utils
from hydra._internal.instantiate import _instantiate2
from omegaconf import OmegaConf

orig_locate = h_utils._locate
orig_i2_locate = _instantiate2._locate
orig_impl = _instantiate2._instantiate_impl
orig_pub_inst = h_pub.instantiate

hydra.__version__ = "1.4.0"

from nuplan._fast.yaml_loader import enable_fast_yaml_loader, get_fast_yaml_patch_status
enable_fast_yaml_loader()
status = get_fast_yaml_patch_status()

pt = h_pub.instantiate(OmegaConf.create({
    "_target_": "nuplan.common.actor_state.state_representation.Point2D",
    "x": 1.25,
    "y": 2.5,
}))
print(json.dumps({
    "status": status,
    "hydra_untouched": (
        h_utils._locate is orig_locate
        and _instantiate2._locate is orig_i2_locate
        and _instantiate2._instantiate_impl is orig_impl
        and h_pub.instantiate is orig_pub_inst
    ),
    "pt": [pt.x, pt.y],
}))
"""
    res = _run_py_isolated(code)
    assert res["hydra_untouched"] is True
    assert res["status"]["hydra_locate"]["patched"] is False
    assert res["status"]["hydra_instantiate"]["patched"] is False
    assert "1.4.0" in res["status"]["hydra_locate"]["reason"]
    assert res["status"]["omegaconf_fast_paths"]["patched"] is True
    assert res["pt"] == [1.25, 2.5]


def test_omegaconf_schema_and_signature_drift_rejected() -> None:
    """Structural & signature drift within 2.3.x must be caught by runtime probes."""
    import omegaconf
    from omegaconf import AnyNode, DictConfig, ListConfig
    from omegaconf.base import Box, ContainerMetadata, Metadata, Node
    from omegaconf.basecontainer import BaseContainer

    # 1. Extra dataclass field in Metadata (e.g. upstream adds `allow_objects`)
    @dataclasses.dataclass
    class _DriftedMetadata(Metadata):
        allow_objects: bool = False

    ok, reason = yl._check_omegaconf_internals_compat(
        omegaconf, AnyNode, DictConfig, ListConfig, Box, ContainerMetadata, _DriftedMetadata, BaseContainer, Node
    )
    assert not ok
    assert "Metadata fields mismatch" in reason

    # 2. Extra dataclass field in ContainerMetadata
    @dataclasses.dataclass
    class _DriftedContainerMetadata(ContainerMetadata):
        extra_flag: bool = False

    ok, reason = yl._check_omegaconf_internals_compat(
        omegaconf, AnyNode, DictConfig, ListConfig, Box, _DriftedContainerMetadata, Metadata, BaseContainer, Node
    )
    assert not ok
    assert "ContainerMetadata fields mismatch" in reason

    # 3. Altered AnyNode.__dict__ layout (e.g. renamed internal attribute)
    class _DriftedAnyNode:
        def __init__(self, v: Any) -> None:
            self._value = v
            self._metadata = Metadata(ref_type=Any, object_type=None, optional=True, key=None)
            self._parent = None
            self._flags_cache = None

        def __deepcopy__(self, memo: Any) -> Any:
            return self

    ok, reason = yl._check_omegaconf_internals_compat(
        omegaconf, _DriftedAnyNode, DictConfig, ListConfig, Box, ContainerMetadata, Metadata, BaseContainer, Node
    )
    assert not ok
    assert "AnyNode.__dict__" in reason

    # 4. BaseContainer._list_merge is no longer a staticmethod
    class _DriftedBaseContainer:
        def _list_merge(self, dest: Any, src: Any) -> None:
            pass

    ok, reason = yl._check_omegaconf_internals_compat(
        omegaconf, AnyNode, DictConfig, ListConfig, Box, ContainerMetadata, Metadata, _DriftedBaseContainer, Node
    )
    assert not ok
    assert "staticmethod" in reason

    # 5. ListConfig._set_value_impl signature drift (missing flags or extra required arg)
    class _DriftedListConfig(ListConfig):
        def _set_value_impl(self, value: Any, flags: Any, required_new_arg: Any) -> None:  # type: ignore[override]
            pass

    ok, reason = yl._check_omegaconf_internals_compat(
        omegaconf, AnyNode, DictConfig, _DriftedListConfig, Box, ContainerMetadata, Metadata, BaseContainer, Node
    )
    assert not ok
    assert "_set_value_impl" in reason

    # 6. YAML loader hook returning non-SafeLoader class or incompatible OmegaConf version
    fake_oc_mod = SimpleNamespace(get_yaml_loader=lambda: object)
    ok, reason = yl._check_omegaconf_yaml_loader_compat(fake_oc_mod, fake_oc_mod, oc_ver="2.3.1")
    assert not ok
    assert "unexpected YAML loader" in reason

    valid_oc_mod = SimpleNamespace(get_yaml_loader=lambda: yaml.SafeLoader)
    ok, reason = yl._check_omegaconf_yaml_loader_compat(valid_oc_mod, valid_oc_mod, oc_ver="2.4.0")
    assert not ok
    assert "2.4.0" in reason

    # Valid SafeLoader factory + verified OmegaConf version passes
    ok, _ = yl._check_omegaconf_yaml_loader_compat(valid_oc_mod, valid_oc_mod, oc_ver="2.3.1")
    assert ok

    # 7. Unexpected required KEYWORD_ONLY parameter must be rejected (R5-m2)
    def _fn_req_kw_only(a: Any, *, must_pass: int) -> None:
        pass

    ok, reason = yl._check_callable_positional_arity(_fn_req_kw_only, "fn_req_kw_only", min_positional=1, max_positional=1)
    assert not ok
    assert "keyword-only" in reason
    assert "must_pass" in reason

    # Optional KEYWORD_ONLY parameter (with default) remains accepted
    def _fn_opt_kw_only(a: Any, *, opt_flag: bool = False) -> None:
        pass

    ok, _ = yl._check_callable_positional_arity(_fn_opt_kw_only, "fn_opt_kw_only", min_positional=1, max_positional=1)
    assert ok

    # Declared required KEYWORD_ONLY parameter remains accepted
    ok, _ = yl._check_callable_positional_arity(
        _fn_req_kw_only, "fn_req_kw_only", min_positional=1, max_positional=1, required_kw_names=("must_pass",)
    )
    assert ok


def test_hydra_signature_drift_rejected() -> None:
    """Signature changes in Hydra's private instantiate/locate helpers must trigger safe fallback."""
    from omegaconf import DictConfig

    fake_hydra = SimpleNamespace(__version__="1.3.8")
    fake_pub = SimpleNamespace(instantiate=lambda config, *args, **kwargs: None)

    # 1. _locate takes 2 required args instead of 1
    bad_h_utils = SimpleNamespace(_locate=lambda path, extra: None)
    good_i2 = SimpleNamespace(_locate=lambda path: None)
    ok, reason = yl._check_hydra_locate_compat(fake_hydra, bad_h_utils, good_i2)
    assert not ok
    assert "_locate" in reason

    # 2. _instantiate_impl changed from 3 args to 4 args
    bad_i2_impl = SimpleNamespace(
        _instantiate_impl=lambda config, args, kwargs, extra: None,
        _resolve_target=lambda target, full_key: None,
        _call_target=lambda t, p, a, kw, fk: None,
        instantiate=lambda config, *a, **kw: None,
    )
    ok, reason = yl._check_hydra_instantiate_compat(fake_hydra, bad_i2_impl, fake_pub, DictConfig, True, "ok")
    assert not ok
    assert "_instantiate_impl" in reason

    # 3. _call_target changed from 5 args to 4 args
    bad_i2_call = SimpleNamespace(
        _instantiate_impl=lambda config, args, kwargs: None,
        _resolve_target=lambda target, full_key: None,
        _call_target=lambda t, p, a, kw: None,
        instantiate=lambda config, *a, **kw: None,
    )
    ok, reason = yl._check_hydra_instantiate_compat(fake_hydra, bad_i2_call, fake_pub, DictConfig, True, "ok")
    assert not ok
    assert "_call_target" in reason

    # 4. _resolve_target missing keyword param `full_key`
    bad_i2_res = SimpleNamespace(
        _instantiate_impl=lambda config, args, kwargs: None,
        _resolve_target=lambda target, key_path: None,
        _call_target=lambda t, p, a, kw, fk: None,
        instantiate=lambda config, *a, **kw: None,
    )
    ok, reason = yl._check_hydra_instantiate_compat(fake_hydra, bad_i2_res, fake_pub, DictConfig, True, "ok")
    assert not ok
    assert "full_key" in reason

    # 4b. Missing _resolve_target or _call_target must be rejected (R5-m3 security policy guard)
    missing_res = SimpleNamespace(
        _instantiate_impl=lambda config, args, kwargs: None,
        _resolve_target=None,
        _call_target=lambda t, p, a, kw, fk: None,
        instantiate=lambda config, *a, **kw: None,
    )
    ok, reason = yl._check_hydra_instantiate_compat(fake_hydra, missing_res, fake_pub, DictConfig, True, "ok")
    assert not ok
    assert "_resolve_target missing" in reason

    missing_call = SimpleNamespace(
        _instantiate_impl=lambda config, args, kwargs: None,
        _resolve_target=lambda target, full_key: None,
        _call_target=None,
        instantiate=lambda config, *a, **kw: None,
    )
    ok, reason = yl._check_hydra_instantiate_compat(fake_hydra, missing_call, fake_pub, DictConfig, True, "ok")
    assert not ok
    assert "_call_target missing" in reason

    # 5. Live subprocess with mutated _instantiate_impl leaves Hydra untouched and functional
    code = """
import json
from hydra._internal.instantiate import _instantiate2
from hydra.utils import instantiate
from omegaconf import OmegaConf

orig_impl = _instantiate2._instantiate_impl
def _fake_impl(config, args, kwargs, extra_required):
    return orig_impl(config, args, kwargs)
_instantiate2._instantiate_impl = _fake_impl

from nuplan._fast.yaml_loader import enable_fast_yaml_loader, get_fast_yaml_patch_status
enable_fast_yaml_loader()
status = get_fast_yaml_patch_status()
still_fake = _instantiate2._instantiate_impl is _fake_impl
# Restore to verify stock instantiate still works
_instantiate2._instantiate_impl = orig_impl
pt = instantiate(OmegaConf.create({
    "_target_": "nuplan.common.actor_state.state_representation.Point2D",
    "x": 7.0,
    "y": 8.0,
}))
print(json.dumps({"status": status, "still_fake": still_fake, "pt": [pt.x, pt.y]}))
"""
    res = _run_py_isolated(code)
    assert res["still_fake"] is True
    assert res["status"]["hydra_instantiate"]["patched"] is False
    assert "_instantiate_impl" in res["status"]["hydra_instantiate"]["reason"]
    assert res["pt"] == [7.0, 8.0]


@pytest.mark.parametrize("bad_version", ["", "2.4.0", "3.0.0", "2.2.0", "invalid"])
def test_omegaconf_version_rejection_parametrized(bad_version: str) -> None:
    from omegaconf import AnyNode, DictConfig, ListConfig
    from omegaconf.base import Box, ContainerMetadata, Metadata, Node
    from omegaconf.basecontainer import BaseContainer

    fake_pkg = SimpleNamespace(__version__=bad_version)
    ok, _ = yl._check_omegaconf_internals_compat(
        fake_pkg, AnyNode, DictConfig, ListConfig, Box, ContainerMetadata, Metadata, BaseContainer, Node
    )
    assert not ok
