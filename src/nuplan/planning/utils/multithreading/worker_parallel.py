import concurrent
import concurrent.futures
import logging
import multiprocessing
from concurrent.futures import Future
from typing import Any, Iterable, List, Optional, Union

from tqdm import tqdm

from nuplan._fast.hardware import WorkerPlan, init_worker_process, recommend_worker_plan
from nuplan.planning.utils.multithreading.worker_pool import (
    Task,
    WorkerPool,
    WorkerResources,
    get_max_size_of_arguments,
)

logger = logging.getLogger(__name__)


class SingleMachineParallelExecutor(WorkerPool):
    """
    This worker distributes all tasks across multiple threads or processes on this machine.
    """

    def __init__(
        self,
        use_process_pool: Union[bool, str] = False,
        max_workers: Optional[Union[int, str]] = None,
        mp_start_method: Optional[str] = "auto",
        single_thread_blas: Optional[bool] = None,
        city_grouped: Optional[bool] = None,
    ):
        """
        Create worker with conservative hardware-adaptive defaults and full manual overrides.
        :param use_process_pool: False for ThreadPoolExecutor, True for ProcessPoolExecutor,
            or 'auto' to select a process pool for multi-worker CPU workloads.
        :param max_workers: explicit positive integer override; None or 'auto' selects the
            hardware-adaptive conservative ceiling.
        :param mp_start_method: multiprocessing start method ('auto', 'fork', 'spawn', 'forkserver')
            when using ProcessPoolExecutor.
        :param single_thread_blas: if True (or None with >1 workers), pin BLAS/OpenMP threads to 1
            inside worker processes unless manually overridden in the environment.
        :param city_grouped: optional scheduling hint for multi-city runner batching (None='auto').
        """
        plan = recommend_worker_plan(
            max_workers=max_workers,
            use_process_pool=use_process_pool,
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

        # Create executor
        if plan.use_process_pool:
            mp_ctx = multiprocessing.get_context(plan.mp_start_method) if plan.mp_start_method else None
            self._executor: concurrent.futures.Executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=number_of_cpus_per_node,
                mp_context=mp_ctx,
                initializer=init_worker_process,
                initargs=(plan.single_thread_blas,),
            )
        else:
            self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=number_of_cpus_per_node)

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
        self._executor.shutdown(wait=wait)

    def _map(self, task: Task, *item_lists: Iterable[List[Any]], verbose: bool = False) -> List[Any]:
        """Inherited, see superclass."""
        return list(
            tqdm(
                self._executor.map(task.fn, *item_lists),
                leave=False,
                total=get_max_size_of_arguments(*item_lists),
                desc='SingleMachineParallelExecutor',
                disable=not verbose,
            )
        )

    def submit(self, task: Task, *args: Any, **kwargs: Any) -> Future[Any]:
        """Inherited, see superclass."""
        return self._executor.submit(task.fn, *args, **kwargs)
