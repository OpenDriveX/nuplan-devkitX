"""Deterministic random seeding without requiring pytorch-lightning or eager torch imports."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import random
import sys
import threading
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_TORCH_HOOK_LOCK = threading.Lock()
_PENDING_TORCH_SEED: Optional[int] = None
_TORCH_SEED_FINDER: Optional["_LazyTorchSeedFinder"] = None


def _seed_torch_module(torch_mod: Any, seed: int) -> None:
    torch_mod.manual_seed(seed)
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.manual_seed_all(seed)


class _LazyTorchSeedLoader(importlib.abc.Loader):
    """Wraps torch's real loader to apply the pending seed immediately after exec_module."""

    def __init__(self, wrapped: Any, finder: "_LazyTorchSeedFinder") -> None:
        self._wrapped = wrapped
        self._finder = finder

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        create_fn = getattr(self._wrapped, "create_module", None)
        if create_fn is not None:
            return create_fn(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        seed_val: Optional[int] = None
        with _TORCH_HOOK_LOCK:
            global _PENDING_TORCH_SEED
            seed_val = _PENDING_TORCH_SEED
            _PENDING_TORCH_SEED = None
            self._finder.uninstall()
        if seed_val is not None:
            _seed_torch_module(module, seed_val)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _LazyTorchSeedFinder(importlib.abc.MetaPathFinder):
    """Zero-overhead meta_path hook that seeds ``torch`` lazily on first import."""

    def __init__(self) -> None:
        self._reentrant = threading.local()

    def uninstall(self) -> None:
        global _TORCH_SEED_FINDER
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        if _TORCH_SEED_FINDER is self:
            _TORCH_SEED_FINDER = None

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[Any] = None,
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if fullname != "torch" or getattr(self._reentrant, "active", False):
            return None
        self._reentrant.active = True
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if find_spec_fn is None:
                    continue
                spec = find_spec_fn(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _LazyTorchSeedLoader(spec.loader, self)
                    return spec
                if spec is not None:
                    return spec
        finally:
            self._reentrant.active = False
        return None


def _schedule_lazy_torch_seed(seed: int) -> None:
    """Seed ``torch`` immediately if already imported; otherwise apply automatically upon import."""
    global _PENDING_TORCH_SEED, _TORCH_SEED_FINDER
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "manual_seed"):
        with _TORCH_HOOK_LOCK:
            _PENDING_TORCH_SEED = None
            if _TORCH_SEED_FINDER is not None:
                _TORCH_SEED_FINDER.uninstall()
        _seed_torch_module(torch_mod, seed)
        return

    with _TORCH_HOOK_LOCK:
        # Re-check under lock in case another thread just imported torch.
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "manual_seed"):
            _PENDING_TORCH_SEED = None
            if _TORCH_SEED_FINDER is not None:
                _TORCH_SEED_FINDER.uninstall()
            _seed_torch_module(torch_mod, seed)
            return
        _PENDING_TORCH_SEED = seed
        if _TORCH_SEED_FINDER is None:
            _TORCH_SEED_FINDER = _LazyTorchSeedFinder()
            sys.meta_path.insert(0, _TORCH_SEED_FINDER)


def seed_everything(seed: Optional[int] = None, workers: bool = False) -> int:
    """Seed Python, NumPy, and (when installed/imported) PyTorch RNGs deterministically.

    Drop-in lightweight replacement for ``pytorch_lightning.seed_everything``.
    Avoids eagerly importing PyTorch (~2 s, ~500 MiB RSS) when the workload never uses ``torch``;
    if ``torch`` is already loaded or imported later in the process, its RNG is seeded identically.
    """
    if seed is None:
        env_seed = os.environ.get("PL_GLOBAL_SEED") or os.environ.get("NUPLAN_GLOBAL_SEED")
        seed = int(env_seed) if env_seed is not None else random.randint(0, 2**31 - 1)
    else:
        seed = int(seed)

    os.environ["PL_GLOBAL_SEED"] = str(seed)
    os.environ["NUPLAN_GLOBAL_SEED"] = str(seed)
    if workers:
        os.environ["PL_SEED_WORKERS"] = "1"

    random.seed(seed)
    np.random.seed(seed % (2**32))

    _schedule_lazy_torch_seed(seed)

    logger.info("Global seed set to %d", seed)
    return seed
