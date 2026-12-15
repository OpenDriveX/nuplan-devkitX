import logging

from hydra.utils import instantiate
from omegaconf import DictConfig

from nuplan._fast.config import is_fast_enabled, is_metric_summary_skipped
from nuplan.planning.script.builders.metric_aggregator_builder import build_metrics_aggregators
from nuplan.planning.script.builders.utils.utils_type import is_target_type, validate_type
from nuplan.planning.simulation.main_callback.abstract_main_callback import AbstractMainCallback
from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
from nuplan.planning.simulation.main_callback.multi_main_callback import MultiMainCallback

logger = logging.getLogger(__name__)


def build_main_multi_callback(cfg: DictConfig) -> MultiMainCallback:
    """
    Build a multi main callback.
    :param cfg: Configuration that is used to run the experiment.
    """
    logger.info('Building MultiMainCallback...')

    main_callbacks = []
    skip_metric_summary = is_fast_enabled() and is_metric_summary_skipped()

    for callback_name, config in cfg.main_callback.items():
        if skip_metric_summary and (
            callback_name == "metric_summary_callback"
            or str(config.get("_target_", "")).endswith(".MetricSummaryCallback")
        ):
            logger.info("NUPLAN_SKIP_METRIC_SUMMARY=1: skipping MetricSummaryCallback (summary.pdf)")
            continue
        if is_target_type(config, MetricAggregatorCallback):
            # Build metric aggregators and callbacks
            metric_aggregators = build_metrics_aggregators(cfg)
            callback: MetricAggregatorCallback = instantiate(config, metric_aggregators=metric_aggregators)
        else:
            callback = instantiate(config)
        validate_type(callback, AbstractMainCallback)
        main_callbacks.append(callback)

    multi_main_callback = MultiMainCallback(main_callbacks)
    logger.info(f'Building MultiMainCallback: {len(multi_main_callback)}...DONE!')

    return multi_main_callback
