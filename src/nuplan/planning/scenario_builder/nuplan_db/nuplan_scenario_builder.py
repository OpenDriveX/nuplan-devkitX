from __future__ import annotations

import logging
import os
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Type, Union, cast

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.sqlite import discover_scenarios_grouped_fast
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.common.maps.abstract_map_factory import AbstractMapFactory
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.scenario_builder.abstract_scenario_builder import AbstractScenarioBuilder, RepartitionStrategy
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils import (
    FilterWrapper,
    GetScenariosFromDbFileParams,
    ScenarioDict,
    _can_use_fast_discovery_hooks,
    _validate_extraction_info,
    discover_log_dbs,
    filter_ego_has_route,
    filter_ego_starts,
    filter_ego_stops,
    filter_fraction_lidarpc_tokens_in_set,
    filter_non_stationary_ego,
    filter_num_scenarios_per_type,
    filter_scenarios_by_timestamp,
    filter_total_num_scenarios,
    get_scenarios_from_log_file,
    scenario_dict_to_list,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (
    DEFAULT_SCENARIO_NAME,
    ScenarioExtractionInfo,
    ScenarioMapping,
    absolute_path_to_log_name,
)
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.utils.multithreading.worker_utils import WorkerPool, worker_map

logger = logging.getLogger(__name__)

_ORIG_WORKER_MAP = worker_map
_ORIG_GET_SCENARIOS_FROM_LOG_FILE = get_scenarios_from_log_file
_ORIG_FILTER_NUM_SCENARIOS_PER_TYPE = filter_num_scenarios_per_type
_LOCAL_WORKER_CLASS_NAMES = frozenset({"Sequential", "SingleMachineParallelExecutor", "RayDistributed"})


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "NuPlanMapFactory":
        from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory

        globals()["NuPlanMapFactory"] = NuPlanMapFactory
        return NuPlanMapFactory
    if name == "get_maps_db":
        from nuplan.common.maps.nuplan_map.map_factory import get_maps_db

        globals()["get_maps_db"] = get_maps_db
        return get_maps_db
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"NuPlanMapFactory", "get_maps_db"})


class NuPlanScenarioBuilder(AbstractScenarioBuilder):
    """Builder class for constructing nuPlan scenarios for training and simulation."""

    def __init__(
        self,
        data_root: str,
        map_root: str,
        sensor_root: str,
        db_files: Optional[Union[List[str], str]],
        map_version: str,
        include_cameras: bool = False,
        max_workers: Optional[Union[int, str]] = None,
        verbose: bool = True,
        scenario_mapping: Optional[ScenarioMapping] = None,
        vehicle_parameters: Optional[VehicleParameters] = None,
    ):
        """
        Initialize scenario builder that filters and retrieves scenarios from the nuPlan dataset.
        :param data_root: Local data root for loading (or storing downloaded) the log databases.
                          If `db_files` is not None, all downloaded databases will be stored to this data root.
                          E.g.: /data/sets/nuplan
        :param map_root: Local map root for loading (or storing downloaded) the map database.
        :param sensor_root: Local map root for loading (or storing downloaded) the sensor blobs.
        :param db_files: Path to load the log database(s) from.
                         It can be a local/remote path to a single database, list of databases or dir of databases.
                         If None, all database filenames found under `data_root` will be used.
                         E.g.: /data/sets/nuplan/nuplan-v1.1/splits/mini/2021.10.11.08.31.07_veh-50_01750_01948.db
        :param map_version: Version of map database to load. The map database is passed to each loaded log database.
        :param include_cameras: If true, make camera data available in scenarios.
        :param max_workers: Maximum number of workers to use when loading the databases concurrently.
                            Only used when the number of databases to load is larger than this parameter.
        :param verbose: Whether to print progress and details during the database loading and scenario building.
        :param scenario_mapping: Mapping of scenario types to extraction information.
        :param vehicle_parameters: Vehicle parameters for this db.
        """
        self._data_root = data_root
        self._map_root = map_root
        self._sensor_root = sensor_root
        self._db_files = discover_log_dbs(data_root if db_files is None else db_files)
        self._map_version = map_version
        self._include_cameras = include_cameras
        self._max_workers = max_workers
        self._verbose = verbose
        self._scenario_mapping = scenario_mapping if scenario_mapping is not None else ScenarioMapping({}, None)
        self._vehicle_parameters = vehicle_parameters if vehicle_parameters is not None else get_pacifica_parameters()

    def __reduce__(self) -> Tuple[Type[NuPlanScenarioBuilder], Tuple[Any, ...]]:
        """
        :return: tuple of class and its constructor parameters, this is used to pickle the class
        """
        return self.__class__, (
            self._data_root,
            self._map_root,
            self._sensor_root,
            self._db_files,
            self._map_version,
            self._include_cameras,
            self._max_workers,
            self._verbose,
            self._scenario_mapping,
            self._vehicle_parameters,
        )

    @classmethod
    def get_scenario_type(cls) -> Type[AbstractScenario]:
        """Inherited. See superclass."""
        return cast(Type[AbstractScenario], NuPlanScenario)

    def get_map_factory(self) -> AbstractMapFactory:
        """Inherited. See superclass."""
        map_factory_cls = _get_lazy_attr("NuPlanMapFactory")
        get_maps_db_fn = _get_lazy_attr("get_maps_db")

        return map_factory_cls(get_maps_db_fn(self._map_root, self._map_version))

    def _aggregate_dicts(self, dicts: List[ScenarioDict]) -> ScenarioDict:
        """
        Combines multiple scenario dicts into a single dictionary by concatenating lists of matching scenario names.
        Sample input:
            [{"a": [1, 2, 3], "b": [2, 3, 4]}, {"b": [3, 4, 5], "c": [4, 5]}]
        Sample output:
            {"a": [1, 2, 3], "b": [2, 3, 4, 3, 4, 5], "c": [4, 5]}
        :param dicts: The list of dictionaries to concatenate.
        :return: The concatenated dictionaries.
        """
        output_dict = dicts[0]
        for merge_dict in dicts[1:]:
            for key in merge_dict:
                if key not in output_dict:
                    output_dict[key] = merge_dict[key]
                else:
                    output_dict[key] += merge_dict[key]

        return output_dict

    def _discover_scenarios_in_process_fast(
        self,
        scenario_filter: ScenarioFilter,
        worker: WorkerPool,
        *,
        apply_num_per_type_early: bool,
    ) -> Optional[Tuple[ScenarioDict, bool]]:
        """Run GIL-free C++20 parallel batch discovery in-process to avoid multi-process IPC pickling.

        When ``apply_num_per_type_early`` is True and ``num_scenarios_per_type`` is set, applies
        ``filter_num_scenarios_per_type`` to raw discovered tuples before instantiating ``NuPlanScenario``
        objects, preserving exact output order, RNG draws, and validation errors.
        """
        if not (
            is_fast_enabled()
            and worker_map is _ORIG_WORKER_MAP
            and get_scenarios_from_log_file is _ORIG_GET_SCENARIOS_FROM_LOG_FILE
            and _can_use_fast_discovery_hooks()
            and getattr(getattr(worker, "config", None), "number_of_nodes", 0) == 1
            and any(cls.__name__ in _LOCAL_WORKER_CLASS_NAMES for cls in type(worker).__mro__)
        ):
            return None

        allowable_log_names = set(scenario_filter.log_names) if scenario_filter.log_names is not None else None
        log_files = [
            log_file
            for log_file in self._db_files
            if (allowable_log_names is None) or (absolute_path_to_log_name(log_file) in allowable_log_names)
        ]
        if len(log_files) == 0:
            logger.warning(
                "No log files found! This may mean that you need to set your environment, "
                "or that all of your log files got filtered out on this worker."
            )
            return {}, False

        from nuplan._fast.hardware import resolve_native_cpp_threads

        # Avoid 1,349 serial Python os.path.isfile() syscalls; C++ validates every file in parallel
        # and returns None if any path is missing/non-regular so Python fallback raises identically.
        abs_log_files = [os.path.abspath(lf) for lf in log_files]
        n_files = len(abs_log_files)
        n_threads = resolve_native_cpp_threads(worker, n_files, max_auto_threads=48)

        can_equisample_in_cpp = (
            apply_num_per_type_early
            and not scenario_filter.shuffle
            and isinstance(scenario_filter.num_scenarios_per_type, int)
            and scenario_filter.num_scenarios_per_type > 0
            and filter_num_scenarios_per_type is _ORIG_FILTER_NUM_SCENARIOS_PER_TYPE
        )
        equisample_k = int(scenario_filter.num_scenarios_per_type) if can_equisample_in_cpp else 0  # type: ignore[arg-type]

        raw_dict = discover_scenarios_grouped_fast(
            abs_log_files,
            scenario_filter.scenario_tokens,
            scenario_filter.scenario_types,
            scenario_filter.map_names,
            include_invalid_mission_goals=not scenario_filter.remove_invalid_goals,
            include_cameras=self._include_cameras,
            num_threads=n_threads,
            default_scenario_name=DEFAULT_SCENARIO_NAME,
            equisample_per_type=equisample_k,
        )
        if raw_dict is None:
            return None

        # Validate extraction_info / subsample_ratio once per unique discovered scenario type
        # before any early filtering so invalid subsample ratios raise identically to upstream.
        expand = scenario_filter.expand_scenarios
        extraction_by_type: Dict[str, Optional[ScenarioExtractionInfo]] = {}
        for st in raw_dict:
            info = None if expand else self._scenario_mapping.get_extraction_info(st)
            _validate_extraction_info(info)
            extraction_by_type[st] = info

        applied_num_per_type = can_equisample_in_cpp
        if (
            not applied_num_per_type
            and apply_num_per_type_early
            and scenario_filter.num_scenarios_per_type is not None
            and filter_num_scenarios_per_type is _ORIG_FILTER_NUM_SCENARIOS_PER_TYPE
        ):
            raw_dict = filter_num_scenarios_per_type(
                raw_dict,  # type: ignore[arg-type]
                scenario_filter.num_scenarios_per_type,
                randomize=scenario_filter.shuffle,
            )  # type: ignore[assignment]
            applied_num_per_type = True

        log_name_cache: Dict[int, str] = {}
        scenario_dict: ScenarioDict = {}
        from_disc = NuPlanScenario._from_discovered
        data_root = self._data_root
        map_root = self._map_root
        map_version = self._map_version
        ego_params = self._vehicle_parameters
        sensor_root = self._sensor_root

        for st, entries in raw_dict.items():
            ext_info = extraction_by_type[st]
            scen_list: List[NuPlanScenario] = []
            for db_idx, tok_hex, ts, map_name in entries:
                lf = log_files[db_idx]
                ln = log_name_cache.get(db_idx)
                if ln is None:
                    ln = absolute_path_to_log_name(lf)
                    log_name_cache[db_idx] = ln
                scen_list.append(
                    from_disc(
                        data_root=data_root,
                        log_file_load_path=lf,
                        resolved_log_file=lf,
                        log_name=ln,
                        initial_lidar_token=tok_hex,
                        initial_lidar_timestamp=ts,
                        scenario_type=st,
                        map_root=map_root,
                        map_version=map_version,
                        map_name=map_name,
                        scenario_extraction_info=ext_info,
                        ego_vehicle_parameters=ego_params,
                        sensor_root=sensor_root,
                    )
                )
            scenario_dict[st] = scen_list

        return scenario_dict, applied_num_per_type

    def _create_scenarios(self, scenario_filter: ScenarioFilter, worker: WorkerPool) -> ScenarioDict:
        """
        Creates a scenario dictionary with scenario type as key and list of scenarios for each type.
        :param scenario_filter: Structure that contains scenario filtering instructions.
        :param worker: Worker pool for concurrent scenario processing.
        :return: Constructed scenario dictionary.
        """
        fast_res = self._discover_scenarios_in_process_fast(
            scenario_filter, worker, apply_num_per_type_early=False
        )
        if fast_res is not None:
            return fast_res[0]

        allowable_log_names = set(scenario_filter.log_names) if scenario_filter.log_names is not None else None
        map_parameters = [
            GetScenariosFromDbFileParams(
                data_root=self._data_root,
                log_file_absolute_path=log_file,
                expand_scenarios=scenario_filter.expand_scenarios,
                map_root=self._map_root,
                map_version=self._map_version,
                scenario_mapping=self._scenario_mapping,
                vehicle_parameters=self._vehicle_parameters,
                filter_tokens=scenario_filter.scenario_tokens,
                filter_types=scenario_filter.scenario_types,
                filter_map_names=scenario_filter.map_names,
                remove_invalid_goals=scenario_filter.remove_invalid_goals,
                sensor_root=self._sensor_root,
                include_cameras=self._include_cameras,
                verbose=self._verbose,
            )
            for log_file in self._db_files
            if (allowable_log_names is None) or (absolute_path_to_log_name(log_file) in allowable_log_names)
        ]

        if len(map_parameters) == 0:
            logger.warning(
                "No log files found! This may mean that you need to set your environment, "
                "or that all of your log files got filtered out on this worker."
            )
            return {}

        dicts = worker_map(worker, get_scenarios_from_log_file, map_parameters)

        return self._aggregate_dicts(dicts)

    def _create_filter_wrappers(self, scenario_filter: ScenarioFilter, worker: WorkerPool) -> List[FilterWrapper]:
        """
        Creates a series of filter wrappers that will be applied sequentially to construct the list of scenarios.
        :param scenario_filter: Structure that contains scenario filtering instructions.
        :param worker: Worker pool for concurrent scenario processing.
        :return: Series of filter wrappers.
        """
        filters = [
            FilterWrapper(
                fn=partial(
                    filter_num_scenarios_per_type,
                    num_scenarios_per_type=scenario_filter.num_scenarios_per_type,
                    randomize=scenario_filter.shuffle,
                ),
                enable=(scenario_filter.num_scenarios_per_type is not None),
                name='num_scenarios_per_type',
            ),
            FilterWrapper(
                fn=partial(
                    filter_total_num_scenarios,
                    limit_total_scenarios=scenario_filter.limit_total_scenarios,
                    randomize=scenario_filter.shuffle,
                ),
                enable=(scenario_filter.limit_total_scenarios is not None),
                name='limit_total_scenarios',
            ),
            FilterWrapper(
                fn=partial(
                    filter_scenarios_by_timestamp,
                    timestamp_threshold_s=scenario_filter.timestamp_threshold_s,
                ),
                enable=(scenario_filter.timestamp_threshold_s is not None),
                name='filter_scenarios_by_timestamp',
            ),
            FilterWrapper(
                fn=partial(
                    filter_non_stationary_ego,
                    minimum_threshold=scenario_filter.ego_displacement_minimum_m,
                ),
                enable=(scenario_filter.ego_displacement_minimum_m is not None),
                name='filter_non_stationary_ego',
            ),
            FilterWrapper(
                fn=partial(
                    filter_ego_starts,
                    speed_threshold=scenario_filter.ego_start_speed_threshold,
                    speed_noise_tolerance=scenario_filter.speed_noise_tolerance,
                ),
                enable=(scenario_filter.ego_start_speed_threshold is not None),
                name='filter_ego_starts',
            ),
            FilterWrapper(
                fn=partial(
                    filter_ego_stops,
                    speed_threshold=scenario_filter.ego_stop_speed_threshold,
                    speed_noise_tolerance=scenario_filter.speed_noise_tolerance,
                ),
                enable=(scenario_filter.ego_stop_speed_threshold is not None),
                name='filter_ego_stops',
            ),
            FilterWrapper(
                fn=partial(
                    filter_fraction_lidarpc_tokens_in_set,
                    token_set_path=scenario_filter.token_set_path,
                    fraction_threshold=scenario_filter.fraction_in_token_set_threshold,
                ),
                enable=(
                    scenario_filter.token_set_path is not None
                    and scenario_filter.fraction_in_token_set_threshold is not None
                ),
                name='filter_fraction_lidarpc_tokens_in_set',
            ),
            FilterWrapper(
                fn=partial(
                    filter_ego_has_route,
                    map_radius=scenario_filter.ego_route_radius,
                ),
                enable=(scenario_filter.ego_route_radius is not None),
                name='filter_ego_has_route',
            ),
        ]

        return filters

    def get_scenarios(self, scenario_filter: ScenarioFilter, worker: WorkerPool) -> List[AbstractScenario]:
        """Implemented. See interface."""
        # Create scenario dictionary and series of filters to apply
        applied_num_per_type = False
        fast_res: Optional[Tuple[ScenarioDict, bool]] = None
        if (
            type(self)._create_scenarios is NuPlanScenarioBuilder._create_scenarios
            and type(self)._create_filter_wrappers is NuPlanScenarioBuilder._create_filter_wrappers
        ):
            fast_res = self._discover_scenarios_in_process_fast(
                scenario_filter, worker, apply_num_per_type_early=True
            )
        if fast_res is not None:
            scenario_dict, applied_num_per_type = fast_res
        else:
            scenario_dict = self._create_scenarios(scenario_filter, worker)

        filter_wrappers = self._create_filter_wrappers(scenario_filter, worker)

        # Apply filtering strategy sequentially to the scenario dictionary
        for filter_wrapper in filter_wrappers:
            if applied_num_per_type and filter_wrapper.name == 'num_scenarios_per_type':
                continue
            scenario_dict = filter_wrapper.run(scenario_dict)

        return scenario_dict_to_list(scenario_dict, shuffle=scenario_filter.shuffle)  # type: ignore

    @property
    def repartition_strategy(self) -> RepartitionStrategy:
        """Implemented. See interface."""
        return RepartitionStrategy.REPARTITION_FILE_DISK
