import copy
from abc import ABC
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple, Union

from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.database.utils.image import Image
from nuplan.database.utils.pointclouds.lidar import LidarPointCloud


class CameraChannel(Enum):
    """
    An enum class representing supported camera channels
    """

    CAM_F0 = "CAM_F0"
    CAM_B0 = "CAM_B0"
    CAM_L0 = "CAM_L0"
    CAM_L1 = "CAM_L1"
    CAM_L2 = "CAM_L2"
    CAM_R0 = "CAM_R0"
    CAM_R1 = "CAM_R1"
    CAM_R2 = "CAM_R2"


class LidarChannel(Enum):
    """
    An enum class representing supported lidar channels
    """

    MERGED_PC = "MergedPointCloud"


SensorChannel = Union[CameraChannel, LidarChannel]


@dataclass
class Observation(ABC):
    """
    Abstract observation container.
    """

    @classmethod
    def detection_type(cls) -> str:
        """
        Returns detection type of the observation.
        """
        return cls.__name__


@dataclass
class Sensors(Observation):
    """
    Output of sensors, e.g. images or pointclouds.
    """

    pointcloud: Optional[Dict[LidarChannel, LidarPointCloud]]
    images: Optional[Dict[CameraChannel, Image]]


@dataclass
class DetectionsTracks(Observation):
    """
    Output of the perception system, i.e. tracks.
    """

    tracked_objects: TrackedObjects

    @classmethod
    def _from_lazy(
        cls,
        loader: Callable[["DetectionsTracks"], TrackedObjects],
        extra_attrs: Optional[Dict[str, Any]] = None,
    ) -> "DetectionsTracks":
        """Construct an authentic ``DetectionsTracks`` whose ``tracked_objects`` loads lazily on first read.

        Preserves exact ``type(obs) is DetectionsTracks`` identity required by external planners
        (e.g. ``ZhengYinan-AIR/Diffusion-Planner`` checking ``type(obs) == DetectionsTracks``)
        while avoiding Python ``TrackedObjects`` materialization on C++ fast paths.
        """
        obj = object.__new__(cls)
        d = obj.__dict__
        if extra_attrs:
            d.update(extra_attrs)
        d["_lazy_materialize"] = loader
        return obj

    def __getattr__(self, name: str) -> Any:
        if name == "tracked_objects":
            d = self.__dict__
            loader = d.get("_lazy_materialize")
            if loader is not None:
                tos = loader(self)
                d.pop("_lazy_materialize", None)
                d["tracked_objects"] = tos
                return tos
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        d = self.__dict__
        if name == "tracked_objects" and ("_lazy_materialize" in d or "_group" in d or "_cpp" in d):
            d.pop("_lazy_materialize", None)
            if "_group" in d:
                d["_group"] = None
            if "_cpp" in d:
                d["_cpp"] = None
            if "_cap" in d:
                d["_cap"] = None
            if "_materialized" in d:
                d["_materialized"] = value
        d[name] = value

    def __reduce__(self) -> Tuple[Any, Tuple[TrackedObjects]]:
        return (DetectionsTracks, (self.tracked_objects,))

    def __deepcopy__(self, memo: Dict[int, Any]) -> "DetectionsTracks":
        res = DetectionsTracks(copy.deepcopy(self.tracked_objects, memo))
        memo[id(self)] = res
        return res
