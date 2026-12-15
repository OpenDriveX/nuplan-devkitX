"""O(1)-updatable occupancy map backend, WKB-exact Shapely helpers, and IDM corridor propagation.

Modularized facade re-exporting ``occupancy_index`` and ``occupancy_corridor``.
"""

from nuplan._fast.occupancy_corridor import (
    fast_propagate_idm_agents_batch_algo,
    fast_propagate_idm_agents_batch_exact,
    fast_propagate_idm_corridor_step,
)
from nuplan._fast.occupancy_index import (
    _CORRIDOR_EPS,
    _HAS_FAST_NEAREST_DIST,
    _HAS_SHAPELY_LIB,
    _IDM_CLS_TUPLE,
    _IDM_EXACT_CLS_TUPLE,
    FastOccupancyIndex,
    _cur_occ_mode,
    fast_agent_relative_angle,
    fast_flat_buffer_linestring,
    fast_get_nearest_entry_to,
    fast_nearest_distance,
    fast_path_to_linestring,
    fast_square_buffer_linestring,
    fast_union_pair,
)

__all__ = [
    "_CORRIDOR_EPS",
    "_HAS_FAST_NEAREST_DIST",
    "_HAS_SHAPELY_LIB",
    "_IDM_CLS_TUPLE",
    "_IDM_EXACT_CLS_TUPLE",
    "FastOccupancyIndex",
    "_cur_occ_mode",
    "fast_agent_relative_angle",
    "fast_flat_buffer_linestring",
    "fast_get_nearest_entry_to",
    "fast_nearest_distance",
    "fast_path_to_linestring",
    "fast_propagate_idm_agents_batch_algo",
    "fast_propagate_idm_agents_batch_exact",
    "fast_propagate_idm_corridor_step",
    "fast_square_buffer_linestring",
    "fast_union_pair",
]
