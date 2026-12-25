import importlib.util
import logging
import os
import sys

from hydra.utils import instantiate
from omegaconf import DictConfig

from nuplan._fast.config import is_fast_enabled
from nuplan.planning.script.builders.utils.utils_type import is_target_type, validate_type
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool

logger = logging.getLogger(__name__)


def _has_ray_available() -> bool:
    if "ray" in sys.modules:
        return sys.modules["ray"] is not None
    return importlib.util.find_spec("ray") is not None


def _is_ray_worker_config(worker_cfg: DictConfig) -> bool:
    target = str(worker_cfg.get("_target_", "") or "")
    if "worker_ray" in target or target.endswith(".RayDistributed"):
        return True
    if target in (
        "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
        "nuplan.planning.utils.multithreading.worker_sequential.Sequential",
    ):
        return False
    if not _has_ray_available():
        return False
    if target:
        from hydra.utils import get_class

        cls = get_class(target)
        if "ray" not in sys.modules:
            return False
        from nuplan.planning.utils.multithreading.worker_ray import RayDistributed

        return isinstance(cls, type) and issubclass(cls, RayDistributed)
    from nuplan.planning.utils.multithreading.worker_ray import RayDistributed

    return is_target_type(worker_cfg, RayDistributed)


def build_worker(cfg: DictConfig) -> WorkerPool:
    """
    Builds the worker.
    :param cfg: DictConfig. Configuration that is used to run the experiment.
    :return: Instance of WorkerPool.
    """
    logger.info('Building WorkerPool...')
    if _is_ray_worker_config(cfg.worker):
        target_str = str(cfg.worker.get("_target_", "") or "")
        is_stock_ray = target_str == "nuplan.planning.utils.multithreading.worker_ray.RayDistributed"
        num_gpus_alloc = cfg.get("number_of_gpus_allocated_per_simulation", 0)
        wants_gpu_ray = bool(num_gpus_alloc is not None and float(num_gpus_alloc) > 0.0)
        force_ray = os.environ.get("NUPLAN_FORCE_RAY", "0").strip() == "1"
        is_local_single_node = (
            not bool(cfg.worker.get("use_distributed", False))
            and not cfg.worker.get("master_node_ip", None)
        )
        if (
            is_fast_enabled()
            and is_local_single_node
            and (not _has_ray_available() or (is_stock_ray and not wants_gpu_ray and not force_ray))
        ):
            if bool(cfg.worker.get("debug_mode", False)):
                from nuplan.planning.utils.multithreading.worker_sequential import Sequential

                logger.info(
                    "Using Sequential for local RayDistributed(debug_mode=True) under NUPLAN_FAST=1."
                )
                worker: WorkerPool = Sequential()
            else:
                from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

                logger.info(
                    "Using lazy SingleMachineParallelExecutor(use_process_pool='auto') for single-node local CPU "
                    "execution (set NUPLAN_FORCE_RAY=1 to force local Ray)."
                )
                worker = SingleMachineParallelExecutor(
                    use_process_pool="auto",
                    max_workers=cfg.worker.get("threads_per_node", None),
                    single_thread_blas=cfg.worker.get("single_thread_blas", None),
                )
        else:
            worker = instantiate(cfg.worker, output_dir=cfg.output_dir)
    else:
        worker = instantiate(cfg.worker)
    validate_type(worker, WorkerPool)

    logger.info('Building WorkerPool...DONE!')
    return worker
