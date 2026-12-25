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


def test_fast_yaml_loader_dumper_to_yaml_and_resolve_exact_parity() -> None:
    """Verify fast YAML resolve, to_container, resolve(cfg), and to_yaml match stock OmegaConf byte-for-byte."""
    code = """
import json
import yaml
from omegaconf import OmegaConf

sample_yaml = '''
splitter:
  log_splits:
    train:
    - 2021.05.12.22.00.38_veh-35_01008_01518
    - 2021.05.12.22.00.38_veh-35_01519_02029
    - 00a1b2c3d4e5f678
    - '1234567890123456'
    - '12345678e9012345'
    - '2021-05-12'
    - '0x1234'
    - '0b1010'
    - '0777'
    - '1_000'
    - 'null'
    - 'Null'
    - 'NULL'
    - '~'
    - 'y'
    - 'n'
    - 'yes'
    - 'no'
    - 'on'
    - 'off'
    - 'true'
    - 'false'
    - 'inf'
    - 'nan'
    - 'plain with spaces'
    - 'colon: value'
    - 'normal_identifier_1'
scalars:
  s_y: y
  s_n: n
  b_yes: yes
  b_no: no
  b_true: true
  b_false: false
  b_on: on
  b_off: off
  n_null: null
  n_tilde: ~
  n_empty:
  i_dec: 42
  i_hex: 0x10
  i_oct: 010
  i_sep: 1_000
  f_std: 1.5
  f_sci: 1e5
  f_sex: 12:34.5
  f_inf: .inf
  f_nan: .nan
  ts_str: 2021-05-12
  log_str: 2021.05.12.22.00.38_veh-35_01008_01518
interp:
  base: hello
  ref: ${interp.base}_world
  plain_list:
  - a0
  - a1
  - a2
  - a3
  - a4
  - a5
  - a6
  - a7
  - a8
  - a9
  interp_list:
  - a0
  - a1
  - a2
  - a3
  - a4
  - a5
  - a6
  - a7
  - ${interp.base}
'''

# Stock OmegaConf (NUPLAN_FAST=0)
cfg_stock = OmegaConf.create(sample_yaml)
y_stock = OmegaConf.to_yaml(cfg_stock, resolve=False, sort_keys=False)
y_stock_sorted = OmegaConf.to_yaml(cfg_stock, resolve=False, sort_keys=True)
c_stock = OmegaConf.to_container(cfg_stock, resolve=False)
OmegaConf.resolve(cfg_stock)
y_stock_res = OmegaConf.to_yaml(cfg_stock, resolve=True, sort_keys=False)

# Enable fast paths in-process
from nuplan._fast.yaml_loader import enable_fast_yaml_loader
enable_fast_yaml_loader()

cfg_fast = OmegaConf.create(sample_yaml)
y_fast = OmegaConf.to_yaml(cfg_fast, resolve=False, sort_keys=False)
y_fast_sorted = OmegaConf.to_yaml(cfg_fast, resolve=False, sort_keys=True)
c_fast = OmegaConf.to_container(cfg_fast, resolve=False)
OmegaConf.resolve(cfg_fast)
y_fast_res = OmegaConf.to_yaml(cfg_fast, resolve=True, sort_keys=False)

# Shared list alias preservation check in to_yaml (plain Python dict via OmegaConf? No, nested check)
print(json.dumps({
    "yaml_eq": y_fast == y_stock,
    "yaml_sorted_eq": y_fast_sorted == y_stock_sorted,
    "yaml_res_eq": y_fast_res == y_stock_res,
    "s_y_is_str": type(c_fast["scalars"]["s_y"]) is str and c_fast["scalars"]["s_y"] == "y",
    "b_yes_is_bool": c_fast["scalars"]["b_yes"] is True,
    "ts_is_str": c_fast["scalars"]["ts_str"] == "2021-05-12",
    "f_sci": c_fast["scalars"]["f_sci"],
    "interp_resolved": cfg_fast.interp.interp_list[-1],
}))
"""
    res = _run_py_isolated(code)
    assert res["yaml_eq"] is True
    assert res["yaml_sorted_eq"] is True
    assert res["yaml_res_eq"] is True
    assert res["s_y_is_str"] is True
    assert res["b_yes_is_bool"] is True
    assert res["ts_is_str"] is True
    assert res["f_sci"] == 1e5
    assert res["interp_resolved"] == "hello"


def test_hydra_run_prefetch_single_compose_and_multirun_fallback(tmp_path: Any) -> None:
    """Hydra.get_mode -> Hydra.run reuses composed config (1 compose instead of 2) and falls back on multirun/sweep."""
    cfg_dir = tmp_path / "conf"
    cfg_dir.mkdir()
    (cfg_dir / "demo.yaml").write_text("val: 1\nhydra:\n  run:\n    dir: " + str(tmp_path / "run_out") + "\n")

    code = f"""
import json
from hydra._internal.hydra import Hydra
from hydra._internal.utils import _run_app
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from nuplan._fast.yaml_loader import enable_fast_yaml_loader, get_fast_yaml_patch_status

enable_fast_yaml_loader()
status = get_fast_yaml_patch_status()
assert status["hydra_run_prefetch"]["patched"] is True

h = Hydra.create_main_hydra_file_or_module(calling_file="{tmp_path / 'app.py'}", calling_module=None, config_path="conf", job_name="demo_app")

load_calls = 0
orig_load = h.config_loader.load_configuration
def counted_load(*args, **kwargs):
    global load_calls
    load_calls += 1
    return orig_load(*args, **kwargs)
h.config_loader.load_configuration = counted_load

# 1. Standard RUN flow (mode=None -> _run_app appends hydra.mode=RUN -> hydra.run)
seen = {{}}
def task_fn(cfg):
    hc = HydraConfig.get()
    seen["val"] = int(cfg.val)
    seen["mode"] = str(hc.mode)
    seen["hydra_ov"] = list(hc.overrides.hydra)
    return 42

ov = ["val=7"]
mode = h.get_mode(config_name="demo", overrides=ov)
_run_app(run=True, multirun=False, mode=mode, hydra=h, config_name="demo", task_function=task_fn, overrides=ov)
calls_after_run = load_calls

# 2. Sweep override in get_mode must NOT crash and must fall back cleanly
mode_sweep = h.get_mode(config_name="demo", overrides=["val=1,2"])
# 3. Direct compose_config after get_mode must NOT consume prefetch stash outside Hydra.run
load_calls = 0
_ = h.get_mode(config_name="demo", overrides=["val=9"])
c_direct = h.compose_config(config_name="demo", overrides=["val=9"], run_mode=RunMode.RUN)
calls_direct = load_calls

print(json.dumps({{
    "calls_after_run": calls_after_run,
    "seen": seen,
    "mode_sweep": mode_sweep,
    "calls_direct": calls_direct,
    "direct_val": int(c_direct.val),
}}))
"""
    res = _run_py_isolated(code)
    assert res["calls_after_run"] == 1, f"Expected single compose_config call, got {res['calls_after_run']}"
    assert res["seen"]["val"] == 7
    assert "RUN" in res["seen"]["mode"]
    assert "hydra.mode=RUN" in res["seen"]["hydra_ov"]
    assert res["mode_sweep"] is None
    assert res["calls_direct"] == 2
    assert res["direct_val"] == 9


def test_hydra_run_prefetch_skipped_under_hydra_1_4() -> None:
    code = """
import json
import hydra
from hydra._internal.hydra import Hydra

orig_get_mode = Hydra.get_mode
orig_run = Hydra.run
orig_compose = Hydra.compose_config

hydra.__version__ = "1.4.0"
from nuplan._fast.yaml_loader import enable_fast_yaml_loader, get_fast_yaml_patch_status
enable_fast_yaml_loader()
status = get_fast_yaml_patch_status()
print(json.dumps({
    "patched": status["hydra_run_prefetch"]["patched"],
    "reason": status["hydra_run_prefetch"]["reason"],
    "untouched": (
        Hydra.get_mode is orig_get_mode
        and Hydra.run is orig_run
        and Hydra.compose_config is orig_compose
    ),
}))
"""
    res = _run_py_isolated(code)
    assert res["patched"] is False
    assert "1.4.0" in res["reason"]
    assert res["untouched"] is True


def test_fast_yaml_edge_cases_newlines_wrapping_floats_and_object_type() -> None:
    """Regression test: trailing-newline strings, multiline indent, line wrapping, 1_.2 float, and object_type clone."""
    code = """
import copy, json, yaml
from omegaconf import OmegaConf, ListConfig

tricky = [
    "abc\\n", "a\\n", "\\n", "hello\\n\\nworld\\n", "a\\nb", "\\nhello",
    "word " * 20, "x" * 64, "x" * 70, "0o123", "1_.2", "null", "true", "y", "n",
]

# Pre-compute stock OmegaConf outputs before patching
stock_nested = {}
stock_top = {}
for i, s in enumerate(tricky):
    lst = [f"item_{k}" for k in range(15)] + [s]
    stock_nested[i] = OmegaConf.to_yaml(OmegaConf.create({"outer": {"nested": {"my_list": lst}}}))
    stock_top[i] = OmegaConf.to_yaml(OmegaConf.create(lst))
stock_key_nl = OmegaConf.to_yaml(OmegaConf.create({"bad_key\\n": [f"item_{k}" for k in range(16)]}))
stock_1_2 = OmegaConf.to_container(OmegaConf.create("val: 1_.2\\n"))["val"]

from nuplan._fast.yaml_loader import enable_fast_yaml_loader
enable_fast_yaml_loader()

diffs = []
for i, s in enumerate(tricky):
    lst = [f"item_{k}" for k in range(15)] + [s]
    got_n = OmegaConf.to_yaml(OmegaConf.create({"outer": {"nested": {"my_list": lst}}}))
    got_t = OmegaConf.to_yaml(OmegaConf.create(lst))
    if got_n != stock_nested[i]:
        diffs.append(("nested", s))
    if got_t != stock_top[i]:
        diffs.append(("top", s))
if OmegaConf.to_yaml(OmegaConf.create({"bad_key\\n": [f"item_{k}" for k in range(16)]})) != stock_key_nl:
    diffs.append(("key_nl", "bad_key\\n"))

fast_1_2 = OmegaConf.to_container(OmegaConf.create("val: 1_.2\\n"))["val"]

# Verify object_type on AnyNode is preserved across deepcopy & ListConfig clone
src_lc = ListConfig([1, 2, 3, 4, 5, 6, 7, 8])
src_lc.__dict__["_content"][0].__dict__["_metadata"].object_type = int
cloned_lc = copy.deepcopy(src_lc)
cloned_obj_type = cloned_lc.__dict__["_content"][0].__dict__["_metadata"].object_type

print(json.dumps({
    "diffs": diffs,
    "float_1_2_eq": (type(fast_1_2) is type(stock_1_2) and fast_1_2 == stock_1_2),
    "object_type_preserved": (cloned_obj_type is int),
}))
"""
    res = _run_py_isolated(code)
    assert res["diffs"] == [], f"Unexpected to_yaml diffs: {res['diffs']}"
    assert res["float_1_2_eq"] is True
    assert res["object_type_preserved"] is True
