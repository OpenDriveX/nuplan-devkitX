import concurrent
import concurrent.futures
import logging
import multiprocessing
from concurrent.futures import Future
from typing import Any, Iterable, List, Optional, Union

from tqdm import tqdm

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.hardware import WorkerPlan, init_worker_process, recommend_worker_plan
from nuplan.planning.utils.multithreading.worker_pool import (
    Task,
    WorkerPool,
    WorkerResources,
    get_max_size_of_arguments,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_PROCESS_CHUNKSIZE: int = 8


def _parse_chunksize(chunksize: Optional[Union[int, str]]) -> Optional[int]:
    """Return explicit positive chunksize override, or ``None`` for adaptive/auto selection."""
    if chunksize is None:
        return None
    if isinstance(chunksize, bool):
        raise ValueError(f"chunksize must be a positive integer, 'auto', or None; got bool {chunksize!r}")
    if isinstance(chunksize, int):
        if chunksize < 1:
            raise ValueError(f"chunksize must be >= 1, got {chunksize}")
        return chunksize
    if isinstance(chunksize, str):
        key = chunksize.strip().lower()
        if key == "auto":
            return None
        try:
            parsed = int(key)
        except ValueError as exc:
            raise ValueError(f"Invalid chunksize={chunksize!r}; expected positive integer, 'auto', or None.") from exc
        if parsed < 1:
            raise ValueError(f"chunksize must be >= 1, got {parsed}")
        return parsed
    raise ValueError(f"Invalid chunksize type {type(chunksize).__name__}: {chunksize!r}; expected int, 'auto', or None.")


class SingleMachineParallelExecutor(WorkerPool):
    """
    This worker distributes all tasks across multiple threads or processes on this machine.
    """

    def __init__(
        self,
        use_process_pool: Optional[Union[bool, str]] = False,
        max_workers: Optional[Union[int, str]] = None,
        mp_start_method: Optional[str] = "auto",
        single_thread_blas: Optional[bool] = None,
        city_grouped: Optional[bool] = None,
        chunksize: Optional[Union[int, str]] = "auto",
    ):
        """
        Create worker with conservative hardware-adaptive defaults and full manual overrides.
        :param use_process_pool: False for ThreadPoolExecutor, True for ProcessPoolExecutor,
            'auto' to select a process pool for multi-worker CPU workloads, or None to use
            'auto' when NUPLAN_FAST=1 and False (upstream ThreadPoolExecutor) when NUPLAN_FAST=0.
        :param max_workers: explicit positive integer override; None or 'auto' selects the
            hardware-adaptive conservative ceiling.
        :param mp_start_method: multiprocessing start method ('auto', 'fork', 'spawn', 'forkserver')
            when using ProcessPoolExecutor.
        :param single_thread_blas: if True (or None with >1 workers), pin BLAS/OpenMP threads to 1
            inside worker processes unless manually overridden in the environment.
        :param city_grouped: optional scheduling hint for multi-city runner batching (None='auto').
        :param chunksize: explicit positive int for ProcessPoolExecutor.map IPC chunksize, or
            'auto'/None to adapt automatically for ungrouped process-pool batches (1 under NUPLAN_FAST=0).
        """
        resolved_use_process_pool: Union[bool, str] = (
            ("auto" if is_fast_enabled() else False) if use_process_pool is None else use_process_pool
        )
        self._manual_chunksize: Optional[int] = _parse_chunksize(chunksize)
        plan = recommend_worker_plan(
            max_workers=max_workers,
            use_process_pool=resolved_use_process_pool,
            workload="cpu",
            city_grouped=city_grouped,
            mp_start_method=mp_start_method,
            single_thread_blas=single_thread_blas,
        )
        self._worker_plan: WorkerPlan = plan
        self._use_process_pool: bool = plan.use_process_pool
        self._city_grouped: bool = plan.city_grouped

        number_of_cpus_per_node = plan.max_workers

        super().__init__(
            WorkerResources(
                number_of_nodes=1, number_of_cpus_per_node=number_of_cpus_per_node, number_of_gpus_per_node=0
            )
        )

        # Defer executor creation until first use so runs using C++20 in-process execution
        # or C++ parallel discovery never pay eager ProcessPoolExecutor fork overhead.
        self._executor_inst: Optional[concurrent.futures.Executor] = None

    @property
    def _executor(self) -> concurrent.futures.Executor:
        """Lazily materialize the underlying ProcessPoolExecutor / ThreadPoolExecutor on first access."""
        ex = self._executor_inst
        if ex is None:
            plan = self._worker_plan
            if plan.use_process_pool:
                mp_ctx = multiprocessing.get_context(plan.mp_start_method) if plan.mp_start_method else None
                ex = concurrent.futures.ProcessPoolExecutor(
                    max_workers=plan.max_workers,
                    mp_context=mp_ctx,
                    initializer=init_worker_process,
                    initargs=(plan.single_thread_blas,),
                )
            else:
                ex = concurrent.futures.ThreadPoolExecutor(max_workers=plan.max_workers)
            self._executor_inst = ex
        return ex

    @_executor.setter
    def _executor(self, value: Optional[concurrent.futures.Executor]) -> None:
        self._executor_inst = value

    @property
    def worker_plan(self) -> WorkerPlan:
        """Resolved hardware-adaptive worker plan."""
        return self._worker_plan

    @property
    def use_process_pool(self) -> bool:
        """Whether this executor uses a ProcessPoolExecutor backend."""
        return self._use_process_pool

    @property
    def city_grouped(self) -> bool:
        """Whether multi-city runner batching is enabled for this executor."""
        return self._city_grouped

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the underlying executor cleanly."""
        if self._executor_inst is not None:
            self._executor_inst.shutdown(wait=wait)

    def _resolve_chunksize(self, task: Task, total_items: int) -> int:
        """Compute ProcessPoolExecutor.map chunksize while preserving manual overrides and pre-chunked batches."""
        if not self._use_process_pool:
            return 1
        if self._manual_chunksize is not None:
            return self._manual_chunksize
        if getattr(task.fn, "_nuplan_prechunked", False):
            return 1
        if not is_fast_enabled():
            return 1
        workers = max(1, self.number_of_threads)
        return min(DEFAULT_MAX_PROCESS_CHUNKSIZE, max(1, total_items // (4 * workers)))

    def _map(self, task: Task, *item_lists: Iterable[List[Any]], verbose: bool = False) -> List[Any]:
        """Inherited, see superclass."""
        total = get_max_size_of_arguments(*item_lists)
        chunksize = self._resolve_chunksize(task, total)
        return list(
            tqdm(
                self._executor.map(task.fn, *item_lists, chunksize=chunksize),
                leave=False,
                total=total,
                desc='SingleMachineParallelExecutor',
                disable=not verbose,
            )
        )

    def submit(self, task: Task, *args: Any, **kwargs: Any) -> Future[Any]:
        """Inherited, see superclass."""
        return self._executor.submit(task.fn, *args, **kwargs)
