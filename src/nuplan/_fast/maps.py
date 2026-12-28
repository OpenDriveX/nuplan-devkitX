"""Spatial index caching, GPKG layer caching, and fast map lookup helpers."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
import shapely.geometry as geom
from shapely.strtree import STRtree

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
from nuplan._fast.gpkg_lazy import (
    _LazyDrivableAreaLayer,
    _LazyGpkgLayer,
    _LazyGpkgLayerBase,
    _LazyGpkgMapBackend,
    clear_lazy_gpkg_caches,
    get_lazy_gpkg_backend,
)
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, StopLineType

if TYPE_CHECKING:
    import geopandas as gpd

    from nuplan.common.maps.maps_datatypes import VectorLayer


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "gpd":
        import geopandas as gpd

        globals()["gpd"] = gpd
        return gpd
    if name == "VectorLayer":
        from nuplan.common.maps.maps_datatypes import VectorLayer

        globals()["VectorLayer"] = VectorLayer
        return VectorLayer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"gpd", "VectorLayer"})

# Process-wide read-only caches used only when NUPLAN_FAST is active.
_FAST_GPKG_DB_CACHE: Dict[Tuple[str, str], Any] = {}
_MapFileIdent = Tuple[int, int, int, int, bytes, Optional[Tuple[int, int, int]], Optional[Tuple[int, int, int]], Optional[bytes]]
_FAST_PROJECTION_CACHE: Dict[str, Tuple[Optional[_MapFileIdent], str]] = {}
_FAST_VECTOR_LAYER_CACHE: Dict[Tuple[str, str], Tuple[Optional[_MapFileIdent], gpd.GeoDataFrame]] = {}
_PYPROJ_TRANSFORMER_CACHE: Dict[Tuple[str, str], Any] = {}


def _map_file_identity(path: str) -> Optional[_MapFileIdent]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    try:
        with open(path, "rb") as f:
            hdr = f.read(100)
        hdr_fp = hdr[24:44] + hdr[92:96] if len(hdr) >= 96 else hdr
    except OSError:
        hdr_fp = b""
    try:
        wst = os.stat(path + "-wal")
        wal_id: Optional[Tuple[int, int, int]] = (wst.st_ino, wst.st_size, wst.st_mtime_ns)
    except OSError:
        wal_id = None
    try:
        jst = os.stat(path + "-journal")
        jrn_id: Optional[Tuple[int, int, int]] = (jst.st_ino, jst.st_size, jst.st_mtime_ns)
    except OSError:
        jrn_id = None
    shm_fp: Optional[bytes] = None
    if wal_id is not None:
        try:
            with open(path + "-shm", "rb") as f:
                shm_bytes = f.read(48)
            if shm_bytes:
                shm_fp = shm_bytes
        except OSError:
            pass
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, hdr_fp, wal_id, jrn_id, shm_fp)


def clear_map_caches() -> None:
    """Clear process-wide read-only map caches (primarily for testing)."""
    _FAST_GPKG_DB_CACHE.clear()
    _FAST_PROJECTION_CACHE.clear()
    _FAST_VECTOR_LAYER_CACHE.clear()
    _PYPROJ_TRANSFORMER_CACHE.clear()
    clear_lazy_gpkg_caches()


def get_lazy_backend_for_gpkg_db(maps_db: Any, location: str) -> Optional[_LazyGpkgMapBackend]:
    """Return a validated lazy SQLite+R-tree GPKG backend for ``(maps_db, location)`` if available."""
    loc = location.replace(".gpkg", "")
    try:
        rel_path = maps_db._get_gpkg_file_path(loc)
        path_on_disk = os.path.join(maps_db._map_root, rel_path)
        if not os.path.exists(path_on_disk):
            layer_lock_file = f"{maps_db._map_lock_dir}/{loc}_lazy.lock"
            maps_db._safe_save_layer(layer_lock_file, rel_path)
        maps_db._wait_for_expected_filesize(path_on_disk, loc)
    except Exception:
        return None
    return get_lazy_gpkg_backend(
        path_on_disk=path_on_disk,
        maps_db=maps_db,
        location=loc,
        file_identity_fn=_map_file_identity,
        transformer_cache=_PYPROJ_TRANSFORMER_CACHE,
    )


def reconstruct_gpkg_maps_db(map_version: str, map_root: str) -> Any:
    """Reconstruct a ``GPKGMapsDB`` via the process-wide cache when fast mode is active."""
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB

    if is_fast_enabled():
        key = (map_version, map_root)
        db = _FAST_GPKG_DB_CACHE.get(key)
        if db is None:
            db = GPKGMapsDB(map_version, map_root)
            _FAST_GPKG_DB_CACHE[key] = db
        return db
    return GPKGMapsDB(map_version, map_root)


def reconstruct_nuplan_map(map_root: str, map_version: str, map_name: str) -> Any:
    """Reconstruct a ``NuPlanMap`` via process-wide ``get_maps_api`` cache when fast mode is active."""
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    return get_maps_api(map_root, map_version, map_name)


def get_cached_vector_layer(path_on_disk: str, layer_name: str) -> Optional[gpd.GeoDataFrame]:
    """Return a cached GeoDataFrame for ``(path_on_disk, layer_name)`` if the file identity matches."""
    entry = _FAST_VECTOR_LAYER_CACHE.get((path_on_disk, layer_name))
    if entry is None:
        return None
    if entry[0] != _map_file_identity(path_on_disk):
        _FAST_VECTOR_LAYER_CACHE.pop((path_on_disk, layer_name), None)
        return None
    return entry[1]


def set_cached_vector_layer(path_on_disk: str, layer_name: str, gdf: gpd.GeoDataFrame) -> None:
    """Store a read-only GeoDataFrame in the process-wide vector layer cache."""
    _FAST_VECTOR_LAYER_CACHE[(path_on_disk, layer_name)] = (_map_file_identity(path_on_disk), gdf)


def get_cached_projection(path_on_disk: str) -> Optional[str]:
    """Return the cached UTM projection string for a GPKG file if the file identity matches."""
    entry = _FAST_PROJECTION_CACHE.get(path_on_disk)
    if entry is None:
        return None
    if entry[0] != _map_file_identity(path_on_disk):
        _FAST_PROJECTION_CACHE.pop(path_on_disk, None)
        return None
    return entry[1]


def set_cached_projection(path_on_disk: str, projection_system: str) -> None:
    """Cache the UTM projection string for a GPKG file."""
    _FAST_PROJECTION_CACHE[path_on_disk] = (_map_file_identity(path_on_disk), projection_system)


def fast_read_gpkg_projection(path_on_disk: str) -> Optional[str]:
    """Read ``projectedCoordSystem`` directly from GPKG SQLite ``meta`` table without opening GDAL."""
    try:
        from nuplan._fast.sqlite import connect_sqlite_ro

        conn = connect_sqlite_ro(path_on_disk, immutable=False)
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'projectedCoordSystem' LIMIT 1").fetchone()
            if row is not None and row[0]:
                return str(row[0])
        finally:
            conn.close()
    except Exception:
        return None
    return None


def fast_reproject_gdf(gdf: gpd.GeoDataFrame, projection_system: Any) -> gpd.GeoDataFrame:
    """Fast 0-bit-exact GeoDataFrame reprojection for GPKG loading via cached ``pyproj.Transformer``.

    Accepts any CRS specification supported by ``gdf.to_crs()`` (EPSG string, ``pyproj.CRS``, int, etc.)
    and falls back to stock ``gdf.to_crs()`` for empty frames, missing CRS, or 3D geometries.
    """
    if len(gdf) == 0 or gdf.crs is None:
        return gdf.to_crs(projection_system)
    geom_col = gdf.geometry.name
    arr = gdf.geometry.to_numpy()
    if bool(np.any(shapely.has_z(arr))):
        return gdf.to_crs(projection_system)

    try:
        import pyproj

        src_epsg = gdf.crs.to_epsg()
        src_key = f"epsg:{src_epsg}" if src_epsg is not None else gdf.crs.to_wkt()
        if isinstance(projection_system, str):
            dst_key = projection_system
        elif isinstance(projection_system, pyproj.CRS):
            dst_epsg = projection_system.to_epsg()
            dst_key = f"epsg:{dst_epsg}" if dst_epsg is not None else projection_system.to_wkt()
        else:
            dst_crs = pyproj.CRS.from_user_input(projection_system)
            dst_epsg = dst_crs.to_epsg()
            dst_key = f"epsg:{dst_epsg}" if dst_epsg is not None else dst_crs.to_wkt()

        tr_key = (src_key, dst_key)
        tr = _PYPROJ_TRANSFORMER_CACHE.get(tr_key)
        if tr is None:
            tr = pyproj.Transformer.from_crs(gdf.crs, projection_system, always_xy=True)
            _PYPROJ_TRANSFORMER_CACHE[tr_key] = tr

        def _transform_xy(xy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            if len(xy) == 0:
                return xy
            xs, ys = tr.transform(xy[:, 0], xy[:, 1])
            return np.column_stack((xs, ys))

        gpd = _get_lazy_attr("gpd")

        new_geoms = shapely.transform(arr, _transform_xy)
        out = gdf.copy(deep=False)
        out[geom_col] = gpd.array.from_shapely(new_geoms, crs=projection_system)
        return out
    except Exception:
        return gdf.to_crs(projection_system)


def _make_cow_pin(df: Any) -> Any:
    """Hold a zero-copy shallow BlockManager reference so pandas 3.x CoW copies on .at/.loc/.iloc writes."""
    try:
        return df.copy(deep=False)._mgr
    except Exception:
        return None


def gdf_live_signature(df: Any) -> Tuple[Any, ...]:
    """Return a lightweight identity fingerprint for a GeoDataFrame including block buffer IDs.

    Under pandas 3.x Copy-on-Write, in-place column reassignment (``gdf["geometry"] = ...``)
    reuses the same ``BlockManager`` instance (``id(df._mgr)`` stays unchanged) while replacing
    the underlying block value/data arrays. Paired with a zero-copy CoW pin (``_make_cow_pin``),
    tracking block array and index identities catches ``_mgr`` replacement, column reassignment,
    and scalar ``.at``/``.loc``/``.iloc`` writes in O(num_blocks).
    """
    mgr = getattr(df, "_mgr", None)
    idx_id = id(getattr(df, "index", None))
    if mgr is None:
        return (id(df), len(df), idx_id, None)
    blocks = getattr(mgr, "blocks", None)
    if blocks is None:
        return (id(df), len(df), idx_id, id(mgr))
    b_sigs: List[Tuple[int, int]] = []
    for b in blocks:
        bv = b.values
        b_sigs.append((id(bv), id(getattr(bv, "_data", None))))
    return (id(df), len(df), idx_id, id(mgr), tuple(b_sigs))


def snapshot_gdf_cow_signature(df: Any) -> Tuple[Tuple[Any, ...], Any]:
    """Return ``(gdf_live_signature(df), cow_pin)`` so future scalar writes trigger CoW buffer replacement."""
    return (gdf_live_signature(df), _make_cow_pin(df))


def _get_fast_layer_cache(df: Any) -> Dict[str, Any]:
    """Attach a non-propagating transient cache dict directly on a GeoDataFrame instance.

    Invalidates automatically if pandas replaces ``df._mgr`` or mutates column blocks in-place
    (including ``.at``/``.loc``/``.iloc`` writes via a zero-copy CoW pin).
    """
    cache = df.__dict__.get("_fast_map_cache")
    mgr = getattr(df, "_mgr", None)
    sig = gdf_live_signature(df)
    if cache is None:
        cache = {"_mgr_ref": mgr, "_gdf_sig": sig, "_cow_pin": _make_cow_pin(df)}
        object.__setattr__(df, "_fast_map_cache", cache)
    elif cache.get("_mgr_ref") is not mgr or cache.get("_gdf_sig") != sig:
        cache.clear()
        cache["_mgr_ref"] = mgr
        cache["_gdf_sig"] = sig
        cache["_cow_pin"] = _make_cow_pin(df)
    return cache


def get_layer_strtree(vector_layer: VectorLayer) -> Tuple[STRtree, npt.NDArray[Any]]:
    """Build or retrieve a cached Shapely 2.x STRtree and geometry array for a VectorLayer."""
    cache = _get_fast_layer_cache(vector_layer)
    entry = cache.get("strtree")
    if entry is None:
        geoms = vector_layer.geometry.to_numpy()
        entry = (STRtree(geoms), geoms)
        cache["strtree"] = entry
    return entry


def get_layer_geos_index(vector_layer: VectorLayer) -> Tuple[Any, Any]:
    """Build or retrieve a cached C++20 ``GeosLayerIndex`` capsule (zero-Point-alloc spatial queries)."""
    cache = _get_fast_layer_cache(vector_layer)
    if "geos_idx" in cache:
        return cache["geos_idx"]
    cpp = get_fast_sim_cpp_geos()
    create_fn = getattr(cpp, "geos_layer_index_create_c", None) if cpp is not None else None
    if create_fn is None:
        entry = (None, None)
    else:
        geoms = vector_layer.geometry.to_numpy()
        cap = create_fn(geoms)
        entry = (cpp, cap) if cap is not None else (None, None)
    cache["geos_idx"] = entry
    return entry


def get_int_column_index(elements: gpd.GeoDataFrame, column_label: str) -> Dict[int, npt.NDArray[np.intp]]:
    """Build or retrieve a cached O(1) int-value -> row-positions index for a GeoDataFrame column."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_int_column_index(column_label)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    cache = _get_fast_layer_cache(elements)
    col_indices: Dict[str, Dict[int, npt.NDArray[np.intp]]] = cache.setdefault("int_col_idx", {})
    idx_map = col_indices.get(column_label)
    if idx_map is not None:
        return idx_map

    ints = elements[column_label].to_numpy().astype(int)
    buckets: Dict[int, List[int]] = {}
    for pos, val in enumerate(ints.tolist()):
        buckets.setdefault(val, []).append(pos)

    idx_map = {k: np.asarray(v, dtype=np.intp) for k, v in buckets.items()}
    col_indices[column_label] = idx_map
    return idx_map


def get_fid_pos_index(elements: gpd.GeoDataFrame) -> Optional[Dict[Any, int]]:
    """Build or retrieve a cached O(1) exact-key -> row integer position index (None if index is non-unique)."""
    cache = _get_fast_layer_cache(elements)
    if "fid_pos_idx" not in cache:
        if elements.index.is_unique:
            cache["fid_pos_idx"] = {(type(fid), fid): pos for pos, fid in enumerate(elements.index.tolist())}
        else:
            cache["fid_pos_idx"] = None
    return cache["fid_pos_idx"]


def get_fid_array(elements: gpd.GeoDataFrame) -> npt.NDArray[Any]:
    """Build or retrieve a cached NumPy array of ``fid`` values for O(1) positional lookup."""
    cache = _get_fast_layer_cache(elements)
    arr = cache.get("fid_arr")
    if arr is None:
        arr = elements["fid"].to_numpy()
        cache["fid_arr"] = arr
    return arr


def get_col_str_array(elements: gpd.GeoDataFrame, column_label: str) -> List[str]:
    """Build or retrieve a cached list of stringified values for a GeoDataFrame column."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_col_str_list(column_label)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    cache = _get_fast_layer_cache(elements)
    col_strs: Dict[str, List[str]] = cache.setdefault("col_str_arr", {})
    arr = col_strs.get(column_label)
    if arr is None:
        arr = [str(v) for v in elements[column_label].tolist()]
        col_strs[column_label] = arr
    return arr


def get_col_membership_set(elements: gpd.GeoDataFrame, column_label: str, as_int: bool = False) -> Set[Any]:
    """Build or retrieve a cached O(1) membership set matching ``key in elements[column_label].tolist()``."""
    del as_int
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_col_membership_set(column_label)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    cache = _get_fast_layer_cache(elements)
    col_sets: Dict[str, Set[Any]] = cache.setdefault("col_sets", {})
    val_set = col_sets.get(column_label)
    if val_set is None:
        val_set = set(elements[column_label].tolist())
        col_sets[column_label] = val_set
    return val_set


def fast_is_in_type(x: float, y: float, vector_layer: VectorLayer) -> bool:
    """Zero-Point-alloc C++20 ``GeosLayerIndex`` (or lazy R-tree / STRtree fallback) ``is_in_type`` check."""
    if isinstance(vector_layer, (_LazyGpkgLayer, _LazyDrivableAreaLayer)):
        hit = vector_layer.is_in_xy(float(x), float(y))
        if hit is not None:
            return hit
        vector_layer = vector_layer.to_gdf()
    cpp, cap = get_layer_geos_index(vector_layer)
    if cap is not None:
        return bool(cpp.geos_layer_contains_xy_c(cap, float(x), float(y)))
    tree, geoms = get_layer_strtree(vector_layer)
    pt = geom.Point(x, y)
    for idx in tree.query(pt):
        if geoms[idx].contains(pt):
            return True
    return False


def fast_get_all_rows_with_value(elements: gpd.GeoDataFrame, column_label: str, desired_value: str) -> gpd.GeoDataFrame:
    """O(1) indexed equivalent of ``get_all_rows_with_value``."""
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    idx_map = get_int_column_index(elements, column_label)
    positions = idx_map.get(int(desired_value))
    if positions is None:
        return elements.iloc[[]]
    return elements.iloc[positions]


def fast_get_row_with_value(elements: gpd.GeoDataFrame, column_label: str, desired_value: str) -> pd.Series:
    """O(1) indexed equivalent of ``get_row_with_value``."""
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    if column_label == "fid":
        fid_map = get_fid_pos_index(elements)
        if fid_map is not None:
            pos = fid_map.get((type(desired_value), desired_value))
            if pos is not None:
                return elements.iloc[pos]
        return elements.loc[desired_value]

    idx_map = get_int_column_index(elements, column_label)
    positions = idx_map.get(int(desired_value))
    assert positions is not None and len(positions) > 0, f"Could not find the desired key = {desired_value}"
    assert len(positions) == 1, (
        f"{len(positions)} matching keys found. Expected to only find one.Try using get_all_rows_with_value"
    )
    return elements.iloc[int(positions[0])]


def fast_get_row_pos(elements: gpd.GeoDataFrame, column_label: str, desired_value: Any) -> int:
    """Return O(1) integer row position for a unique key, or ``-1`` to fall back to pandas lookup."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_row_pos(column_label, desired_value)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    if column_label == "fid":
        fid_map = get_fid_pos_index(elements)
        if fid_map is not None:
            pos = fid_map.get((type(desired_value), desired_value))
            if pos is not None:
                return pos
        return -1
    idx_map = get_int_column_index(elements, column_label)
    positions = idx_map.get(int(desired_value))
    if positions is None or len(positions) != 1:
        return -1
    return int(positions[0])


def fast_get_col_list(elements: gpd.GeoDataFrame, column_label: str) -> List[Any]:
    """Build or retrieve a cached Python list of column values (avoids pandas/Arrow Series slicing)."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_col_list(column_label)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    cache = _get_fast_layer_cache(elements)
    col_lists: Dict[str, List[Any]] = cache.setdefault("col_lists", {})
    vals = col_lists.get(column_label)
    if vals is None:
        vals = elements[column_label].tolist()
        col_lists[column_label] = vals
    return vals


def fast_get_geom_array(elements: gpd.GeoDataFrame) -> npt.NDArray[Any]:
    """Build or retrieve a cached object array of Shapely geometries for O(1) positional access."""
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    cache = _get_fast_layer_cache(elements)
    arr = cache.get("geom_arr")
    if arr is None:
        arr = elements.geometry.to_numpy()
        cache["geom_arr"] = arr
    return arr


def fast_get_geom_at(elements: Any, pos: int) -> Any:
    """Return a single Shapely geometry by integer row position (on-demand PK decode for lazy layers)."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_geom_by_pos(pos)
    return fast_get_geom_array(elements)[pos]


def fast_get_col_values_for_key(
    elements: gpd.GeoDataFrame, lookup_col: str, desired_value: Any, target_col: str
) -> List[Any]:
    """Return ``get_all_rows_with_value(elements, lookup_col, desired_value)[target_col].tolist()`` without slicing."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_col_values_for_key(lookup_col, desired_value, target_col)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    idx_map = get_int_column_index(elements, lookup_col)
    positions = idx_map.get(int(desired_value))
    if positions is None or len(positions) == 0:
        return []
    col_vals = fast_get_col_list(elements, target_col)
    return [col_vals[int(p)] for p in positions]


def fast_get_polyline_fid_geom(
    elements: gpd.GeoDataFrame, column_label: str, desired_value: Any
) -> Optional[Tuple[Any, Any, bool]]:
    """Return ``(fid, linestring, length_verified)`` for a unique polyline row without building a ``pd.Series``."""
    if isinstance(elements, _LazyGpkgLayer):
        return elements.get_polyline_fid_geom(column_label, desired_value)
    if isinstance(elements, _LazyGpkgLayerBase):
        elements = elements.to_gdf()
    pos = fast_get_row_pos(elements, column_label, desired_value)
    if pos < 0:
        return None
    fids = fast_get_col_list(elements, "fid")
    geoms = fast_get_geom_array(elements)
    cache = _get_fast_layer_cache(elements)
    verified: Set[int] = cache.setdefault("poly_len_ok", set())
    geom_obj = geoms[pos]
    if pos in verified:
        return fids[pos], geom_obj, True
    if geom_obj.length > 0.0:
        verified.add(pos)
        return fids[pos], geom_obj, True
    return None


def fast_is_in_turn_stop(point: Point2D, stop_lines: VectorLayer) -> bool:
    """Zero-Point-alloc C++20 / lazy R-tree ``TURN_STOP`` membership query for ``NuPlanMap.is_in_layer``."""
    target_val = StopLineType.TURN_STOP.value
    if isinstance(stop_lines, _LazyGpkgLayer):
        hit = stop_lines.is_in_turn_stop_xy(float(point.x), float(point.y), target_val)
        if hit is not None:
            return hit
        stop_lines = stop_lines.to_gdf()
    cache = _get_fast_layer_cache(stop_lines)
    stop_types = cache.get("stop_types")
    if stop_types is None:
        stop_types = stop_lines["stop_polygon_type_fid"].to_numpy()
        cache["stop_types"] = stop_types
    cpp, cap = get_layer_geos_index(stop_lines)
    if cap is not None:
        hits = cpp.geos_layer_containing_indices_xy_c(cap, float(point.x), float(point.y))
        for idx in hits:
            if stop_types[idx] == target_val:
                return True
        return False
    tree, geoms = get_layer_strtree(stop_lines)
    pt = geom.Point(point.x, point.y)
    candidates = tree.query(pt)
    if len(candidates) == 0:
        return False
    for idx in candidates:
        if stop_types[idx] == target_val and geoms[idx].contains(pt):
            return True
    return False


def fast_distance_to_nearest_map_object(point: Point2D, surfaces: VectorLayer) -> Tuple[Any, float]:
    """Fast lazy R-tree / C++20 ``GeosLayerIndex`` nearest-surface lookup (with NaN/empty-layer fallback)."""
    px = float(point.x)
    py = float(point.y)
    if isinstance(surfaces, (_LazyGpkgLayer, _LazyDrivableAreaLayer)):
        res = surfaces.nearest_fid_dist_xy(px, py)
        if res is not None:
            return res
        surfaces = surfaces.to_gdf()
    fids = get_fid_array(surfaces)
    if len(fids) == 0:
        raise ValueError("Cannot compute nearest map object for an empty vector layer")
    if math.isfinite(px) and math.isfinite(py):
        cpp, cap = get_layer_geos_index(surfaces)
        if cap is not None:
            res = cpp.geos_layer_nearest_xy_c(cap, px, py)
            if res is not None:
                idx, dist = res
                return fids[idx], float(dist)
    tree, geoms = get_layer_strtree(surfaces)
    pt = geom.Point(px, py)
    if not pt.is_empty and math.isfinite(pt.x) and math.isfinite(pt.y):
        idxs, dists = tree.query_nearest(pt, return_distance=True, all_matches=True)
        if len(idxs) == 1 and math.isfinite(float(dists[0])):
            idx = int(idxs[0])
            return fids[idx], float(dists[0])
    all_dists = shapely.distance(pt, geoms)
    valid = np.flatnonzero(~np.isnan(all_dists))
    if len(valid) == 0:
        return fids[0], float(all_dists[0])
    idx = int(valid[int(np.argsort(all_dists[valid], kind="quicksort")[0])])
    return fids[idx], float(all_dists[idx])


def fast_distances_to_nearest_map_object(points: List[Point2D], surfaces: VectorLayer) -> npt.NDArray[np.float64]:
    """Batch lazy R-tree / C++20 ``GeosLayerIndex`` nearest-surface distances."""
    n_pts = len(points)
    if n_pts == 0:
        return cast(npt.NDArray[np.float64], np.asarray([], dtype=np.float64))
    if isinstance(surfaces, (_LazyGpkgLayer, _LazyDrivableAreaLayer)):
        res = surfaces.distances_batch_xy(points)
        if res is not None:
            return res
        surfaces = surfaces.to_gdf()
    cpp, cap = get_layer_geos_index(surfaces)
    if cap is not None:
        xs = np.fromiter((float(p.x) for p in points), dtype=np.float64, count=n_pts)
        ys = np.fromiter((float(p.y) for p in points), dtype=np.float64, count=n_pts)
        out = np.empty(n_pts, dtype=np.float64)
        cpp.geos_layer_distances_xy_batch_c(cap, xs, ys, out)
        return cast(npt.NDArray[np.float64], out)
    tree, geoms = get_layer_strtree(surfaces)
    pts = shapely.points([(float(point.x), float(point.y)) for point in points])
    nearest_idx = tree.nearest(pts)
    if nearest_idx is None:
        return cast(npt.NDArray[np.float64], np.full(n_pts, np.nan, dtype=np.float64))
    if isinstance(nearest_idx, np.ndarray) and nearest_idx.dtype == object:
        out = np.full(n_pts, np.nan, dtype=np.float64)
        for i, idx in enumerate(nearest_idx):
            if idx is not None:
                out[i] = float(pts[i].distance(geoms[int(idx)]))
        return cast(npt.NDArray[np.float64], out)
    distances = shapely.distance(pts, geoms[nearest_idx])
    return cast(npt.NDArray[np.float64], np.asarray(distances, dtype=np.float64))


def fast_get_all_map_objects(
    point: Point2D,
    layer: SemanticMapLayer,
    layer_df: VectorLayer,
    get_map_object: Callable[[str, SemanticMapLayer], Any],
) -> List[Any]:
    """Zero-Point-alloc lazy R-tree / C++20 containment query preserving pandas row scan order."""
    if isinstance(layer_df, (_LazyGpkgLayer, _LazyDrivableAreaLayer)):
        fids_hit = layer_df.containing_fids_xy(float(point.x), float(point.y))
        if fids_hit is not None:
            return [get_map_object(fid, layer) for fid in fids_hit]
        layer_df = layer_df.to_gdf()
    cpp, cap = get_layer_geos_index(layer_df)
    if cap is not None:
        hits = cpp.geos_layer_containing_indices_xy_c(cap, float(point.x), float(point.y))
        if not hits:
            return []
        fids = get_fid_array(layer_df)
        return [get_map_object(fids[idx], layer) for idx in hits]
    tree, geoms = get_layer_strtree(layer_df)
    pt = geom.Point(point.x, point.y)
    candidates = tree.query(pt)
    if len(candidates) == 0:
        return []
    if len(candidates) > 1:
        candidates = np.sort(candidates)
    fids = get_fid_array(layer_df)
    return [get_map_object(fids[idx], layer) for idx in candidates if geoms[idx].contains(pt)]


def fast_get_all_lane_connectors(
    point: Point2D,
    lane_connectors_df: VectorLayer,
    get_lane_connector: Callable[[str], Any],
) -> List[Any]:
    """Zero-Point-alloc lazy R-tree / C++20 lane-connector containment query preserving pandas scan order."""
    if isinstance(lane_connectors_df, _LazyGpkgLayer):
        lc_ids = lane_connectors_df.containing_col_strs_xy(float(point.x), float(point.y), "lane_connector_fid")
        if lc_ids is not None:
            return [get_lane_connector(lc_id) for lc_id in lc_ids]
        lane_connectors_df = lane_connectors_df.to_gdf()
    cpp, cap = get_layer_geos_index(lane_connectors_df)
    if cap is not None:
        hits = cpp.geos_layer_containing_indices_xy_c(cap, float(point.x), float(point.y))
        if not hits:
            return []
        lc_fids = get_col_str_array(lane_connectors_df, "lane_connector_fid")
        return [get_lane_connector(lc_fids[idx]) for idx in hits]
    tree, geoms = get_layer_strtree(lane_connectors_df)
    pt = geom.Point(point.x, point.y)
    candidates = tree.query(pt)
    if len(candidates) == 0:
        return []
    if len(candidates) > 1:
        candidates = np.sort(candidates)
    lc_fids = get_col_str_array(lane_connectors_df, "lane_connector_fid")
    return [get_lane_connector(lc_fids[idx]) for idx in candidates if geoms[idx].contains(pt)]


def fast_get_proximal_map_objects(
    patch: geom.Polygon,
    layer: SemanticMapLayer,
    layer_df: VectorLayer,
    get_map_object: Callable[[str, SemanticMapLayer], Any],
) -> List[Any]:
    """Lazy R-tree / STRtree-indexed intersection query preserving pandas row scan order."""
    if isinstance(layer_df, (_LazyGpkgLayer, _LazyDrivableAreaLayer)):
        fids_hit = layer_df.intersecting_fids_patch(patch)
        if fids_hit is not None:
            return [get_map_object(fid, layer) for fid in fids_hit]
        layer_df = layer_df.to_gdf()
    tree, _ = get_layer_strtree(layer_df)
    candidates = tree.query(patch, predicate="intersects")
    if len(candidates) == 0:
        return []
    if len(candidates) > 1:
        candidates = np.sort(candidates)
    fids = get_fid_array(layer_df)
    return [get_map_object(fids[idx], layer) for idx in candidates]
