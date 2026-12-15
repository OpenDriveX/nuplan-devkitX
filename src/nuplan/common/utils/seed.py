"""Deterministic random seeding without requiring pytorch-lightning."""

from __future__ import annotations

import logging
import os
import random
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def seed_everything(seed: Optional[int] = None, workers: bool = False) -> int:
    """Seed Python, NumPy, and (when installed) PyTorch RNGs deterministically.

    Drop-in lightweight replacement for ``pytorch_lightning.seed_everything``.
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

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    logger.info("Global seed set to %d", seed)
    return seed
