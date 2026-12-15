import importlib.util
import logging

from hydra.utils import instantiate
from omegaconf import DictConfig

from nuplan.planning.script.builders.utils.utils_type import is_target_type, validate_type
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool

logger = logging.getLogger(__name__)


def _is_ray_worker_config(worker_cfg: DictConfig) -> bool:
    if importlib.util.find_spec("ray") is None and "worker_ray" not in str(worker_cfg.get("_target_", "")):
        return False
    from nuplan.planning.utils.multithreading.worker_ray import RayDistributed

    return is_target_type(worker_cfg, RayDistributed)


def build_worker(cfg: DictConfig) -> WorkerPool:
    """
    Builds the worker.
    :param cfg: DictConfig. Configuration that is used to run the experiment.
    :return: Instance of WorkerPool.
    """
    logger.info('Building WorkerPool...')
    worker: WorkerPool = (
        instantiate(cfg.worker, output_dir=cfg.output_dir)
        if _is_ray_worker_config(cfg.worker)
        else instantiate(cfg.worker)
    )
    validate_type(worker, WorkerPool)

    logger.info('Building WorkerPool...DONE!')
    return worker
