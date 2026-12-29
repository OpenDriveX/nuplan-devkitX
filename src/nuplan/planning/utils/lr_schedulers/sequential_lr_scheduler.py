"""Backward-compatible wrapper delegating ``SequentialLR`` to PyTorch's built-in implementation."""

from __future__ import annotations

from typing import List

from torch.optim.lr_scheduler import LRScheduler
from torch.optim.lr_scheduler import SequentialLR as _TorchSequentialLR
from torch.optim.optimizer import Optimizer


class SequentialLR(_TorchSequentialLR):
    """Thin wrapper over ``torch.optim.lr_scheduler.SequentialLR`` keeping legacy ``verbose`` kwarg compatibility."""

    def __init__(
        self,
        optimizer: Optimizer,
        schedulers: List[LRScheduler],
        milestones: List[int],
        last_epoch: int = -1,
        verbose: bool = False,
    ) -> None:
        del verbose
        super().__init__(
            optimizer=optimizer,
            schedulers=schedulers,
            milestones=milestones,
            last_epoch=last_epoch,
        )
