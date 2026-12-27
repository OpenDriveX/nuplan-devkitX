"""Lazy SQLite + R-tree GPKG vector layer backend for fast map loading.

Avoids reading and reprojecting all ~25k geometries across all GPKG layers on
worker startup. Metadata columns are read lazily per layer via SQLite (~1-2 ms),
while individual geometries are decoded from GPKG WKB blobs and reprojected with
the exact same ``pyproj.Transformer`` (0-ULP parity with ``fast_reproject_gdf``)
only when accessed by PK or returned by the built-in SQLite ``rtree_<layer>_geom``
spatial index.
"""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import weakref
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
import shapely.geometry as geom

if TYPE_CHECKING:
    import geopandas as gpd

from nuplan._fast.sqlite import connect_sqlite_ro


def __getattr__(name: str) -> Any:
    if name == "gpd":
        import geopandas as gpd

        globals()["gpd"] = gpd
        return gpd
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"gpd"})

_DRIVABLE_SUBLAYERS: Tuple[str, ...] = (
    "road_segments",
    "intersections",
    "generic_drivable_areas",
    "carpark_areas",
)

_GPKG_ENVELOPE_SIZES: Tuple[int, ...] = (0, 32, 48, 48, 64)
_NEAREST_SEARCH_RADII: Tuple[float, ...] = (20.0, 100.0, 500.0, 2500.0, 15000.0)
_SQLITE_IN_CHUNK = 500

_SHAPELY_LIB = getattr(shapely, "lib", None)
_SHAPELY_CONTAINS_XY = getattr(_SHAPELY_LIB, "contains_xy", None) if _SHAPELY_LIB is not None else None


def _contains_xy_fast(g: Any, x: float, y: float) -> bool:
    if _SHAPELY_CONTAINS_XY is not None:
        return bool(_SHAPELY_CONTAINS_XY(g, x, y))
    return bool(shapely.contains_xy(g, x, y))


def _strip_gpkg_wkb(blob: bytes) -> Optional[bytes]:
    """Strip the GeoPackage StandardBinary header and return raw WKB bytes."""
    if blob is None or len(blob) < 8:
        return None
    if blob[0] != 0x47 or blob[1] != 0x50:  # 'GP'
        return None
    flags = blob[3]
    env_ind = (flags >> 1) & 0x07
    if env_ind > 4:
        return None
    offset = 8 + _GPKG_ENVELOPE_SIZES[env_ind]
    if offset >= len(blob):
        return None
    return blob[offset:]


def _unpickle_lazy_layer_gdf(gdf: Any) -> Any:
    return gdf


class _LazyGpkgLayerBase:
    """Common marker base class for lazy GPKG vector layers."""

    def to_gdf(self) -> gpd.GeoDataFrame:
        raise NotImplementedError

    def __reduce__(self) -> Tuple[Any, Tuple[Any]]:
        # Materialize to a standard GeoDataFrame when pickled (e.g. SimulationLogCallback)
        # because weakref/RLock handles on the live SQLite backend are non-picklable.
        return (_unpickle_lazy_layer_gdf, (self.to_gdf(),))

    def __len__(self) -> int:
        return len(self.to_gdf())

    def __getitem__(self, key: Any) -> Any:
        return self.to_gdf()[key]

    def __contains__(self, key: Any) -> bool:
        return key in self.to_gdf()

    def __iter__(self) -> Any:
        return iter(self.to_gdf())

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self.to_gdf(), name)


class _LazyGpkgLayer(_LazyGpkgLayerBase):
    """Single GPKG vector table backed by lazy SQLite metadata + R-tree spatial queries."""

    def __init__(
        self,
        backend: "_LazyGpkgMapBackend",
        layer_name: str,
        geom_col: str,
        rtree_table: Optional[str],
    ) -> None:
        # Weak reference breaks _LazyGpkgMapBackend._layers <-> _LazyGpkgLayer reference cycle.
        self._backend_ref: "weakref.ReferenceType[_LazyGpkgMapBackend]" = weakref.ref(backend)
        self._layer_name = layer_name
        self._geom_col = geom_col
        self._rtree_table = rtree_table
        self._lock = threading.RLock()
        self._pk_col: Optional[str] = None
        self._non_geom_cols: Optional[List[str]] = None

        self._meta_loaded: bool = False
        self._pk_ints: List[int] = []
        self._fids: List[str] = []
        self._fid_to_pos: Dict[str, int] = {}
        self._pk_to_pos: Dict[int, int] = {}
        self._cols: Dict[str, List[Any]] = {}
        self._int_col_idx: Dict[str, Dict[int, npt.NDArray[np.intp]]] = {}
        self._col_sets: Dict[str, Set[Any]] = {}
        self._col_strs: Dict[str, List[str]] = {}

        # Per-PK geometry cache (UTM shapely geometries, prepared on demand for spatial predicates).
        self._geom_by_pk: Dict[int, Any] = {}
        self._prepared_pks: Set[int] = set()
        self._poly_len_ok_pks: Set[int] = set()
        self._last_hit_geom: Any = None
        self._gdf_cache: Optional[gpd.GeoDataFrame] = None

        # In-memory R-tree bounds cache (loaded once per layer -> zero per-query SQLite calls).
        self._rtree_loaded: bool = False
        self._rtree_ids: Optional[npt.NDArray[np.int64]] = None
        self._rtree_minx: Optional[npt.NDArray[np.float32]] = None
        self._rtree_maxx: Optional[npt.NDArray[np.float32]] = None
        self._rtree_miny: Optional[npt.NDArray[np.float32]] = None
        self._rtree_maxy: Optional[npt.NDArray[np.float32]] = None

    @property
    def _backend(self) -> "_LazyGpkgMapBackend":
        backend = self._backend_ref()
        if backend is None:
            raise RuntimeError("Lazy GPKG backend has been closed and reclaimed")
        return backend

    def _ensure_schema(self) -> Tuple[str, List[str]]:
        pk_col = self._pk_col
        non_geom = self._non_geom_cols
        if pk_col is not None and non_geom is not None:
            return pk_col, non_geom
        with self._lock:
            if self._pk_col is not None and self._non_geom_cols is not None:
                return self._pk_col, self._non_geom_cols
            info = self._backend._fetchall(f'PRAGMA table_info("{self._layer_name}")')
            pk_found: Optional[str] = None
            non_geom_list: List[str] = []
            for row in info:
                cname = str(row[1])
                is_pk = int(row[5])
                if is_pk == 1 and pk_found is None:
                    pk_found = cname
                if cname != self._geom_col:
                    non_geom_list.append(cname)
            if pk_found is None:
                pk_found = non_geom_list[0] if non_geom_list else "fid"
            self._non_geom_cols = non_geom_list
            self._pk_col = pk_found
            return pk_found, non_geom_list

    def _ensure_meta(self) -> None:
        if self._meta_loaded:
            return
        with self._lock:
            if self._meta_loaded:
                return
            pk_col, non_geom = self._ensure_schema()
            # Put pk_col first if not already first.
            select_cols = [pk_col] + [c for c in non_geom if c != pk_col]
            sql_cols = ", ".join(f'"{c}"' for c in select_cols)
            rows = self._backend._fetchall(f'SELECT {sql_cols} FROM "{self._layer_name}" ORDER BY "{pk_col}"')
            n = len(rows)
            if n == 0:
                self._pk_ints = []
                self._fids = []
                self._fid_to_pos = {}
                self._pk_to_pos = {}
                self._cols = {c: [] for c in select_cols}
                self._cols["fid"] = self._fids
                self._meta_loaded = True
                return

            col_tuples = list(zip(*rows))
            pk_ints = [int(v) for v in col_tuples[0]]
            fids = [str(v) for v in pk_ints]
            self._pk_ints = pk_ints
            self._fids = fids
            self._fid_to_pos = {fid: i for i, fid in enumerate(fids)}
            self._pk_to_pos = {pk: i for i, pk in enumerate(pk_ints)}
            cols: Dict[str, List[Any]] = {}
            for idx, cname in enumerate(select_cols):
                if cname == pk_col:
                    cols[cname] = fids if cname == "fid" else list(col_tuples[idx])
                else:
                    cols[cname] = list(col_tuples[idx])
            cols["fid"] = fids
            self._cols = cols
            self._meta_loaded = True

    def __len__(self) -> int:
        self._ensure_meta()
        return len(self._pk_ints)

    def to_gdf(self) -> gpd.GeoDataFrame:
        gdf = self._gdf_cache
        if gdf is not None:
            return gdf
        with self._lock:
            if self._gdf_cache is None:
                self._gdf_cache = self._backend._load_full_gdf(self._layer_name)
            return self._gdf_cache

    def has_value(self, column_label: str, key: Any) -> bool:
        self._ensure_meta()
        if column_label == "fid":
            return isinstance(key, str) and key in self._fid_to_pos
        s = self._col_sets.get(column_label)
        if s is None:
            col = self._cols.get(column_label)
            if col is None:
                return key in self.to_gdf()[column_label].tolist()
            s = {v for v in col if v is not None}
            self._col_sets[column_label] = s
        return key in s

    def get_col_membership_set(self, column_label: str) -> Set[Any]:
        self._ensure_meta()
        s = self._col_sets.get(column_label)
        if s is None:
            if column_label == "fid":
                s = set(self._fids)
            else:
                col = self._cols.get(column_label)
                if col is None:
                    return set(self.to_gdf()[column_label].tolist())
                s = {v for v in col if v is not None}
            self._col_sets[column_label] = s
        return s

    def get_col_list(self, column_label: str) -> List[Any]:
        self._ensure_meta()
        col = self._cols.get(column_label)
        if col is None:
            col = self.to_gdf()[column_label].tolist()
            self._cols[column_label] = col
        return col

    def get_col_str_list(self, column_label: str) -> List[str]:
        self._ensure_meta()
        if column_label == "fid":
            return self._fids
        strs = self._col_strs.get(column_label)
        if strs is None:
            col = self.get_col_list(column_label)
            strs = [str(v) for v in col]
            self._col_strs[column_label] = strs
        return strs

    def get_int_column_index(self, column_label: str) -> Dict[int, npt.NDArray[np.intp]]:
        self._ensure_meta()
        idx_map = self._int_col_idx.get(column_label)
        if idx_map is not None:
            return idx_map
        col = self.get_col_list(column_label)
        buckets: Dict[int, List[int]] = {}
        for pos, val in enumerate(col):
            if val is None:
                continue
            try:
                ival = int(val)
            except (TypeError, ValueError):
                continue
            buckets.setdefault(ival, []).append(pos)
        idx_map = {k: np.asarray(v, dtype=np.intp) for k, v in buckets.items()}
        self._int_col_idx[column_label] = idx_map
        return idx_map

    def get_row_pos(self, column_label: str, desired_value: Any) -> int:
        self._ensure_meta()
        if column_label == "fid":
            if isinstance(desired_value, str):
                return self._fid_to_pos.get(desired_value, -1)
            return -1
        idx_map = self.get_int_column_index(column_label)
        try:
            key = int(desired_value)
        except (TypeError, ValueError):
            return -1
        positions = idx_map.get(key)
        if positions is None or len(positions) != 1:
            return -1
        return int(positions[0])

    def get_col_values_for_key(self, lookup_col: str, desired_value: Any, target_col: str) -> List[Any]:
        idx_map = self.get_int_column_index(lookup_col)
        positions = idx_map.get(int(desired_value))
        if positions is None or len(positions) == 0:
            return []
        col_vals = self.get_col_list(target_col)
        return [col_vals[int(p)] for p in positions]

    def get_geom_by_pk(self, pk_int: int) -> Any:
        g = self._geom_by_pk.get(pk_int)
        if g is not None:
            return g
        backend = self._backend
        pk_col, _ = self._ensure_schema()
        row = backend._fetchone(
            f'SELECT "{self._geom_col}" FROM "{self._layer_name}" WHERE "{pk_col}" = ? LIMIT 1',
            (pk_int,),
        )
        if row is None or row[0] is None:
            return None
        g = backend.decode_single_blob(row[0])
        if g is None:
            # 3D or exotic geometry: fall back to GeoDataFrame geometry for this row.
            gdf = self.to_gdf()
            g = gdf.loc[str(pk_int)].geometry
        with self._lock:
            existing = self._geom_by_pk.get(pk_int)
            if existing is not None:
                return existing
            self._geom_by_pk[pk_int] = g
            return g

    def get_geoms_by_pks(self, pks: Sequence[int]) -> List[Any]:
        missing = [pk for pk in pks if pk not in self._geom_by_pk]
        if missing:
            backend = self._backend
            pk_col, _ = self._ensure_schema()
            fetched_pks: List[int] = []
            fetched_blobs: List[bytes] = []
            for start in range(0, len(missing), _SQLITE_IN_CHUNK):
                chunk = missing[start : start + _SQLITE_IN_CHUNK]
                placeholders = ",".join("?" for _ in chunk)
                rows = backend._fetchall(
                    f'SELECT "{pk_col}", "{self._geom_col}" FROM "{self._layer_name}" WHERE "{pk_col}" IN ({placeholders})',
                    chunk,
                )
                for pk_val, blob in rows:
                    if blob is not None:
                        fetched_pks.append(int(pk_val))
                        fetched_blobs.append(blob)
            if fetched_pks:
                decoded = backend.decode_blobs_batch(fetched_blobs)
                if decoded is None:
                    gdf = self.to_gdf()
                    with self._lock:
                        for pk_val in fetched_pks:
                            if pk_val not in self._geom_by_pk:
                                self._geom_by_pk[pk_val] = gdf.loc[str(pk_val)].geometry
                else:
                    with self._lock:
                        for pk_val, g in zip(fetched_pks, decoded):
                            if pk_val not in self._geom_by_pk:
                                self._geom_by_pk[pk_val] = g
        return [self._geom_by_pk.get(pk) for pk in pks]

    def get_geom_by_pos(self, pos: int) -> Any:
        self._ensure_meta()
        return self.get_geom_by_pk(self._pk_ints[pos])

    def get_polyline_fid_geom(self, column_label: str, desired_value: Any) -> Optional[Tuple[Any, Any, bool]]:
        """Direct PK lookup for ``fid`` (zero full-table scan for ``boundaries``) or indexed lookup."""
        if column_label == "fid" and not self._meta_loaded:
            if not isinstance(desired_value, str):
                return None
            try:
                pk_int = int(desired_value)
            except ValueError:
                return None
            # Reject non-canonical integer strings (e.g. "00020000" or " 42 ") so behavior
            # stays identical before and after _meta_loaded populates exact str(pk) dict.
            if str(pk_int) != desired_value:
                return None
            g = self.get_geom_by_pk(pk_int)
            if g is None:
                return None
            if pk_int in self._poly_len_ok_pks:
                return desired_value, g, True
            if g.length > 0.0:
                self._poly_len_ok_pks.add(pk_int)
                return desired_value, g, True
            return None

        pos = self.get_row_pos(column_label, desired_value)
        if pos < 0:
            return None
        pk_int = self._pk_ints[pos]
        g = self.get_geom_by_pk(pk_int)
        if g is None:
            return None
        fid = self._fids[pos]
        if pk_int in self._poly_len_ok_pks:
            return fid, g, True
        if g.length > 0.0:
            self._poly_len_ok_pks.add(pk_int)
            return fid, g, True
        return None

    def _prepare_geom(self, pk: int, g: Any) -> Any:
        if pk in self._prepared_pks:
            return g
        with self._lock:
            if pk not in self._prepared_pks:
                shapely.prepare(g)
                self._prepared_pks.add(pk)
        return g

    def _ensure_rtree(self) -> bool:
        if self._rtree_loaded:
            return self._rtree_ids is not None
        with self._lock:
            if self._rtree_loaded:
                return self._rtree_ids is not None
            if self._rtree_table is None:
                self._rtree_loaded = True
                return False
            rows = self._backend._fetchall(
                f'SELECT id, minx, maxx, miny, maxy FROM "{self._rtree_table}" ORDER BY id'
            )
            if not rows:
                empty_f = np.empty(0, dtype=np.float32)
                self._rtree_minx = empty_f
                self._rtree_maxx = empty_f
                self._rtree_miny = empty_f
                self._rtree_maxy = empty_f
                self._rtree_ids = np.empty(0, dtype=np.int64)
                self._rtree_loaded = True
                return True
            cols = list(zip(*rows))
            self._rtree_minx = np.asarray(cols[1], dtype=np.float32)
            self._rtree_maxx = np.asarray(cols[2], dtype=np.float32)
            self._rtree_miny = np.asarray(cols[3], dtype=np.float32)
            self._rtree_maxy = np.asarray(cols[4], dtype=np.float32)
            self._rtree_ids = np.asarray(cols[0], dtype=np.int64)
            self._rtree_loaded = True
            return True

    def _rtree_pks_wgs(self, lon0: float, lat0: float, lon1: float, lat1: float) -> Optional[List[int]]:
        if not self._ensure_rtree():
            return None
        ids = self._rtree_ids
        if ids is None or len(ids) == 0:
            return []
        mask = (
            (self._rtree_minx <= lon1)
            & (self._rtree_maxx >= lon0)
            & (self._rtree_miny <= lat1)
            & (self._rtree_maxy >= lat0)
        )
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return []
        return [int(ids[i]) for i in idxs.tolist()]

    def _rtree_pks_point(self, x: float, y: float) -> Optional[List[int]]:
        if self._rtree_table is None:
            return None
        lon0, lat0, lon1, lat1 = self._backend.utm_point_to_wgs_bbox(x, y)
        return self._rtree_pks_wgs(lon0, lat0, lon1, lat1)

    def _rtree_pks_box(self, x0: float, y0: float, x1: float, y1: float) -> Optional[List[int]]:
        if self._rtree_table is None:
            return None
        lon0, lat0, lon1, lat1 = self._backend.utm_box_to_wgs_bbox(x0, y0, x1, y1)
        return self._rtree_pks_wgs(lon0, lat0, lon1, lat1)

    def is_in_xy(self, x: float, y: float) -> Optional[bool]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        last = self._last_hit_geom
        if last is not None and _contains_xy_fast(last, x, y):
            return True
        pks = self._rtree_pks_point(x, y)
        if pks is None:
            return None
        if not pks:
            return False
        geoms = self.get_geoms_by_pks(pks)
        for pk, g in zip(pks, geoms):
            if g is None:
                continue
            self._prepare_geom(pk, g)
            if _contains_xy_fast(g, x, y):
                self._last_hit_geom = g
                return True
        return False

    def containing_pks_xy(self, x: float, y: float) -> Optional[List[int]]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        pks = self._rtree_pks_point(x, y)
        if pks is None:
            return None
        if not pks:
            return []
        geoms = self.get_geoms_by_pks(pks)
        hits: List[int] = []
        for pk, g in zip(pks, geoms):
            if g is None:
                continue
            self._prepare_geom(pk, g)
            if _contains_xy_fast(g, x, y):
                hits.append(pk)
        return hits

    def containing_fids_xy(self, x: float, y: float) -> Optional[List[str]]:
        pks = self.containing_pks_xy(x, y)
        if pks is None:
            return None
        return [str(pk) for pk in pks]

    def containing_col_strs_xy(self, x: float, y: float, column_label: str) -> Optional[List[str]]:
        pks = self.containing_pks_xy(x, y)
        if pks is None:
            return None
        if not pks:
            return []
        self._ensure_meta()
        col_strs = self.get_col_str_list(column_label)
        pk_to_pos = self._pk_to_pos
        return [col_strs[pos] for pk in pks if (pos := pk_to_pos.get(pk)) is not None]

    def intersecting_fids_patch(self, patch: geom.Polygon) -> Optional[List[str]]:
        if self._rtree_table is None:
            return None
        if patch.is_empty:
            return []
        x0, y0, x1, y1 = patch.bounds
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            return None
        pks = self._rtree_pks_box(x0, y0, x1, y1)
        if pks is None:
            return None
        if not pks:
            return []
        geoms = self.get_geoms_by_pks(pks)
        shapely.prepare(patch)
        return [str(pk) for pk, g in zip(pks, geoms) if g is not None and shapely.intersects(patch, g)]

    def is_in_turn_stop_xy(self, x: float, y: float, target_type_val: int) -> Optional[bool]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        pks = self._rtree_pks_point(x, y)
        if pks is None:
            return None
        if not pks:
            return False
        self._ensure_meta()
        stop_types = self.get_col_list("stop_polygon_type_fid")
        pk_to_pos = self._pk_to_pos
        matching_pks = [
            pk for pk in pks if (pos := pk_to_pos.get(pk)) is not None and stop_types[pos] == target_type_val
        ]
        if not matching_pks:
            return False
        geoms = self.get_geoms_by_pks(matching_pks)
        for pk, g in zip(matching_pks, geoms):
            if g is None:
                continue
            self._prepare_geom(pk, g)
            if _contains_xy_fast(g, x, y):
                return True
        return False

    def nearest_fid_dist_xy(self, x: float, y: float) -> Optional[Tuple[str, float]]:
        if self._rtree_table is None or not (math.isfinite(x) and math.isfinite(y)):
            return None

        # Step 1: point query for immediate containment or boundary touch (dist == 0.0).
        pt: Optional[geom.Point] = None
        pks = self._rtree_pks_point(x, y)
        if pks is None:
            return None
        if pks:
            geoms = self.get_geoms_by_pks(pks)
            for idx, (pk, g) in enumerate(zip(pks, geoms)):
                if g is None:
                    continue
                self._prepare_geom(pk, g)
                if _contains_xy_fast(g, x, y):
                    self._last_hit_geom = g
                    if idx > 0:
                        if pt is None:
                            pt = geom.Point(x, y)
                        for prev_pk, prev_g in zip(pks[:idx], geoms[:idx]):
                            if prev_g is not None and float(shapely.distance(pt, prev_g)) == 0.0:
                                return str(prev_pk), 0.0
                    return str(pk), 0.0
            # Check boundary touch (dist == 0.0) among point candidates.
            pt = geom.Point(x, y)
            for pk, g in zip(pks, geoms):
                if g is not None and float(shapely.distance(pt, g)) == 0.0:
                    return str(pk), 0.0

        if pt is None:
            pt = geom.Point(x, y)

        seen: Set[int] = set()
        best_dist = math.inf
        best_pk: Optional[int] = None
        for radius in _NEAREST_SEARCH_RADII:
            box_pks = self._rtree_pks_box(x - radius, y - radius, x + radius, y + radius)
            if box_pks is None:
                return None
            new_pks = [pk for pk in box_pks if pk not in seen]
            if new_pks:
                seen.update(new_pks)
                geoms = self.get_geoms_by_pks(new_pks)
                valid_pks: List[int] = []
                valid_geoms: List[Any] = []
                for pk, g in zip(new_pks, geoms):
                    if g is not None:
                        valid_pks.append(pk)
                        valid_geoms.append(g)
                if valid_geoms:
                    dists = shapely.distance(pt, valid_geoms)
                    for pk, d_raw in zip(valid_pks, dists):
                        d = float(d_raw)
                        if math.isnan(d):
                            continue
                        if d < best_dist or (d == best_dist and (best_pk is None or pk < best_pk)):
                            best_dist = d
                            best_pk = pk
            if best_pk is not None and best_dist < radius:
                return str(best_pk), best_dist
        return None

    def distances_batch_xy(self, points: Sequence[Any]) -> Optional[npt.NDArray[np.float64]]:
        if self._rtree_table is None:
            return None
        n_pts = len(points)
        if n_pts == 0:
            return cast(npt.NDArray[np.float64], np.asarray([], dtype=np.float64))
        out = np.empty(n_pts, dtype=np.float64)
        for i, point in enumerate(points):
            px = float(point.x)
            py = float(point.y)
            last = self._last_hit_geom
            if last is not None and math.isfinite(px) and math.isfinite(py) and _contains_xy_fast(last, px, py):
                out[i] = 0.0
                continue
            res = self.nearest_fid_dist_xy(px, py)
            if res is None:
                return None
            out[i] = res[1]
        return cast(npt.NDArray[np.float64], out)


class _LazyDrivableAreaLayer(_LazyGpkgLayerBase):
    """Composite lazy layer matching ``pd.concat([road_segments, intersections, generic_drivable_areas, carpark_areas])``."""

    def __init__(self, backend: "_LazyGpkgMapBackend", sublayers: Tuple[_LazyGpkgLayer, ...]) -> None:
        self._backend_ref: "weakref.ReferenceType[_LazyGpkgMapBackend]" = weakref.ref(backend)
        self._sublayers = sublayers
        self._last_hit_geom: Any = None
        self._gdf_cache: Optional[gpd.GeoDataFrame] = None

    @property
    def _backend(self) -> "_LazyGpkgMapBackend":
        backend = self._backend_ref()
        if backend is None:
            raise RuntimeError("Lazy GPKG backend has been closed and reclaimed")
        return backend

    def __len__(self) -> int:
        return sum(len(sub) for sub in self._sublayers)

    def to_gdf(self) -> gpd.GeoDataFrame:
        if self._gdf_cache is None:
            frames = [sub.to_gdf() for sub in self._sublayers]
            self._gdf_cache = cast("gpd.GeoDataFrame", pd.concat(frames).dropna(axis=1, how="any"))
        return self._gdf_cache

    def is_in_xy(self, x: float, y: float) -> Optional[bool]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        last = self._last_hit_geom
        if last is not None and _contains_xy_fast(last, x, y):
            return True
        for sub in self._sublayers:
            hit = sub.is_in_xy(x, y)
            if hit is None:
                return None
            if hit:
                self._last_hit_geom = sub._last_hit_geom
                return True
        return False

    def containing_fids_xy(self, x: float, y: float) -> Optional[List[str]]:
        out: List[str] = []
        for sub in self._sublayers:
            fids = sub.containing_fids_xy(x, y)
            if fids is None:
                return None
            out.extend(fids)
        return out

    def intersecting_fids_patch(self, patch: geom.Polygon) -> Optional[List[str]]:
        out: List[str] = []
        for sub in self._sublayers:
            fids = sub.intersecting_fids_patch(patch)
            if fids is None:
                return None
            out.extend(fids)
        return out

    def nearest_fid_dist_xy(self, x: float, y: float) -> Optional[Tuple[str, float]]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        pt: Optional[geom.Point] = None
        # Step 1: check exact 0.0 hits in exact concatenation sublayer order (0..3).
        for sub in self._sublayers:
            pks = sub._rtree_pks_point(x, y)
            if pks is None:
                return None
            if not pks:
                continue
            geoms = sub.get_geoms_by_pks(pks)
            for idx, (pk, g) in enumerate(zip(pks, geoms)):
                if g is None:
                    continue
                sub._prepare_geom(pk, g)
                if _contains_xy_fast(g, x, y):
                    self._last_hit_geom = g
                    sub._last_hit_geom = g
                    if idx > 0:
                        if pt is None:
                            pt = geom.Point(x, y)
                        for prev_pk, prev_g in zip(pks[:idx], geoms[:idx]):
                            if prev_g is not None and float(shapely.distance(pt, prev_g)) == 0.0:
                                return str(prev_pk), 0.0
                    return str(pk), 0.0
            if pt is None:
                pt = geom.Point(x, y)
            for pk, g in zip(pks, geoms):
                if g is not None and float(shapely.distance(pt, g)) == 0.0:
                    return str(pk), 0.0

        if pt is None:
            pt = geom.Point(x, y)

        seen_per_sub: List[Set[int]] = [set() for _ in self._sublayers]
        best_dist = math.inf
        best_key: Optional[Tuple[int, int]] = None
        for radius in _NEAREST_SEARCH_RADII:
            for sub_idx, sub in enumerate(self._sublayers):
                box_pks = sub._rtree_pks_box(x - radius, y - radius, x + radius, y + radius)
                if box_pks is None:
                    return None
                seen = seen_per_sub[sub_idx]
                new_pks = [pk for pk in box_pks if pk not in seen]
                if not new_pks:
                    continue
                seen.update(new_pks)
                geoms = sub.get_geoms_by_pks(new_pks)
                valid_pks: List[int] = []
                valid_geoms: List[Any] = []
                for pk, g in zip(new_pks, geoms):
                    if g is not None:
                        valid_pks.append(pk)
                        valid_geoms.append(g)
                if valid_geoms:
                    dists = shapely.distance(pt, valid_geoms)
                    for pk, d_raw in zip(valid_pks, dists):
                        d = float(d_raw)
                        if math.isnan(d):
                            continue
                        cand_key = (sub_idx, pk)
                        if d < best_dist or (d == best_dist and (best_key is None or cand_key < best_key)):
                            best_dist = d
                            best_key = cand_key
            if best_key is not None and best_dist < radius:
                return str(best_key[1]), best_dist
        return None

    def distances_batch_xy(self, points: Sequence[Any]) -> Optional[npt.NDArray[np.float64]]:
        n_pts = len(points)
        if n_pts == 0:
            return cast(npt.NDArray[np.float64], np.asarray([], dtype=np.float64))
        out = np.empty(n_pts, dtype=np.float64)
        for i, point in enumerate(points):
            px = float(point.x)
            py = float(point.y)
            last = self._last_hit_geom
            if last is not None and math.isfinite(px) and math.isfinite(py) and _contains_xy_fast(last, px, py):
                out[i] = 0.0
                continue
            res = self.nearest_fid_dist_xy(px, py)
            if res is None:
                return None
            out[i] = res[1]
        return cast(npt.NDArray[np.float64], out)


_PROJ_CREATE_LOCK = threading.Lock()


def _utm_pipeline_for_crs(proj_crs: str) -> Optional[str]:
    low_crs = proj_crs.strip().lower()
    if low_crs.startswith("epsg:"):
        try:
            code = int(low_crs[5:])
        except ValueError:
            code = -1
        if 32601 <= code <= 32660:
            return f"+proj=utm +zone={code - 32600} +datum=WGS84 +units=m +no_defs"
        if 32701 <= code <= 32760:
            return f"+proj=utm +zone={code - 32700} +south +datum=WGS84 +units=m +no_defs"
    return None


def _make_transformers(proj_crs: str, utm_pipe: Optional[str]) -> Tuple[Any, Any]:
    import pyproj

    if utm_pipe is not None:
        tr_fwd = pyproj.Transformer.from_pipeline(utm_pipe)
        tr_inv = pyproj.Transformer.from_pipeline(f"+proj=pipeline +step +inv {utm_pipe}")
        return tr_fwd, tr_inv
    with _PROJ_CREATE_LOCK:
        tr_fwd = pyproj.Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)
        tr_inv = pyproj.Transformer.from_crs(proj_crs, "EPSG:4326", always_xy=True)
        return tr_fwd, tr_inv


class _TrackedConn:
    """Thread-owned SQLite connection wrapper with per-connection lock serializing queries vs close()."""

    __slots__ = ("conn", "lock", "_closed", "__weakref__")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self.lock:
            if not self._closed:
                self._closed = True
                try:
                    self.conn.close()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.close()


class _LazyGpkgMapBackend:
    """Process-local, fork-safe and thread-safe lazy SQLite backend for one ``map.gpkg`` file."""

    def __init__(
        self,
        path_on_disk: str,
        maps_db: Any,
        location: str,
        projection_system: str,
        tables: Set[str],
        geom_cols: Dict[str, Tuple[str, int]],
        tr_fwd: Any,
        tr_inv: Any,
        immutable: bool = False,
        affine_inv: Optional[Tuple[float, float, float, float, float, float, float, float, float, float, float, float]] = None,
        utm_pipe: Optional[str] = None,
    ) -> None:
        self._path_on_disk = path_on_disk
        self._maps_db = maps_db
        self._location = location
        self._projection_system = projection_system
        self._utm_pipe = utm_pipe
        self._tables = tables
        self._geom_cols = geom_cols
        self._immutable = immutable
        # (ux0, uy0, ux1, uy1, a0, a1, a2, b0, b1, b2, pad_lon, pad_lat)
        self._affine_inv = affine_inv
        self._tls = threading.local()
        self._conn_lock = threading.Lock()
        # WeakSet of _TrackedConn (strong owner is each thread's _tls.conn_state): short-lived
        # threads auto-close and evict on thread exit, while close()/clear_lazy_gpkg_caches()
        # deterministically closes every live thread's handle even under gc.disable().
        self._open_conns: "weakref.WeakSet[_TrackedConn]" = weakref.WeakSet()
        self._conn_gen: int = 0
        self._layers_lock = threading.RLock()
        # Strong dict keeps hot R-tree & decoded geometry caches alive across repeated queries;
        # layers hold only a weakref back to backend so zero reference cycle exists.
        self._layers: Dict[str, _LazyGpkgLayerBase] = {}

        # Seed creating thread's thread-local pyproj transformers (PROJ contexts are not thread-safe).
        self._seed_thread_transformers(tr_fwd, tr_inv)

    def _seed_thread_transformers(self, tr_fwd: Any, tr_inv: Any) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
        def _transform_xy(xy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            if len(xy) == 0:
                return xy
            xs, ys = tr_fwd.transform(xy[:, 0], xy[:, 1])
            return np.column_stack((xs, ys))

        self._tls.proj_state = (tr_fwd, tr_inv, _transform_xy)
        return _transform_xy

    def _get_proj_state(self) -> Tuple[Any, Any, Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]]:
        st = getattr(self._tls, "proj_state", None)
        if st is not None:
            return cast(Tuple[Any, Any, Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]], st)
        tr_fwd, tr_inv = _make_transformers(self._projection_system, self._utm_pipe)
        tf_xy = self._seed_thread_transformers(tr_fwd, tr_inv)
        return tr_fwd, tr_inv, tf_xy

    def _get_tracked_conn(self) -> _TrackedConn:
        pid = os.getpid()
        gen = self._conn_gen
        state = getattr(self._tls, "conn_state", None)
        if state is not None and state[0] == pid and state[1] == gen and not state[2]._closed:
            return cast(_TrackedConn, state[2])
        # Strictly owned by the calling thread; check_same_thread=False only allows close() /
        # clear_lazy_gpkg_caches() to release OS file handles across threads (prevents WinError 32),
        # serialized against concurrent queries via tracked.lock.
        conn = connect_sqlite_ro(self._path_on_disk, immutable=self._immutable, check_same_thread=False)
        tracked = _TrackedConn(conn)
        with self._conn_lock:
            cur_gen = self._conn_gen
            if cur_gen != gen:
                # close() raced with connect; bind to current generation so future close() still tracks it.
                gen = cur_gen
            self._open_conns.add(tracked)
        self._tls.conn_state = (pid, gen, tracked)
        return tracked

    def _get_conn(self) -> sqlite3.Connection:
        return self._get_tracked_conn().conn

    def _fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[Tuple[Any, ...]]:
        """Execute ``sql`` and fetch all rows under per-connection lock, retrying if closed concurrently."""
        for _ in range(3):
            tracked = self._get_tracked_conn()
            with tracked.lock:
                if tracked._closed:
                    continue
                cur = tracked.conn.cursor()
                try:
                    cur.execute(sql, params)
                    return cur.fetchall()
                finally:
                    cur.close()
        conn = connect_sqlite_ro(self._path_on_disk, immutable=self._immutable)
        try:
            cur = conn.cursor()
            try:
                cur.execute(sql, params)
                return cur.fetchall()
            finally:
                cur.close()
        finally:
            conn.close()

    def _fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[Tuple[Any, ...]]:
        """Execute ``sql`` and fetch one row under per-connection lock, retrying if closed concurrently."""
        for _ in range(3):
            tracked = self._get_tracked_conn()
            with tracked.lock:
                if tracked._closed:
                    continue
                cur = tracked.conn.cursor()
                try:
                    cur.execute(sql, params)
                    return cast(Optional[Tuple[Any, ...]], cur.fetchone())
                finally:
                    cur.close()
        conn = connect_sqlite_ro(self._path_on_disk, immutable=self._immutable)
        try:
            cur = conn.cursor()
            try:
                cur.execute(sql, params)
                return cast(Optional[Tuple[Any, ...]], cur.fetchone())
            finally:
                cur.close()
        finally:
            conn.close()

    def _close_conns(self) -> None:
        """Close all tracked SQLite connections across threads and invalidate TLS handles."""
        with self._conn_lock:
            self._conn_gen += 1
            conns = list(self._open_conns)
            self._open_conns.clear()
        for tracked in conns:
            tracked.close()

    def close(self) -> None:
        """Close all tracked SQLite connections and clear cached layer wrappers."""
        self._close_conns()
        with self._layers_lock:
            self._layers.clear()

    def _reset_after_fork_child(self) -> None:
        self._conn_lock = threading.Lock()
        self._open_conns = weakref.WeakSet()
        self._conn_gen += 1
        self._tls = threading.local()
        self._layers_lock = threading.RLock()
        for layer in list(self._layers.values()):
            if isinstance(layer, _LazyGpkgLayer):
                layer._lock = threading.RLock()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _load_full_gdf(self, layer_name: str) -> gpd.GeoDataFrame:
        return cast("gpd.GeoDataFrame", self._maps_db.load_vector_layer(self._location, layer_name))

    def supports_layer(self, layer_name: str) -> bool:
        if layer_name == "drivable_area":
            return all(self.supports_layer(sub) for sub in _DRIVABLE_SUBLAYERS)
        info = self._geom_cols.get(layer_name)
        return info is not None and info[1] == 4326

    def get_layer(self, layer_name: str) -> Optional[_LazyGpkgLayerBase]:
        layer = self._layers.get(layer_name)
        if layer is not None:
            return layer
        with self._layers_lock:
            layer = self._layers.get(layer_name)
            if layer is not None:
                return layer
            if layer_name == "drivable_area":
                subs: List[_LazyGpkgLayer] = []
                for sub_name in _DRIVABLE_SUBLAYERS:
                    sub_l = self.get_layer(sub_name)
                    if not isinstance(sub_l, _LazyGpkgLayer):
                        return None
                    subs.append(sub_l)
                layer = _LazyDrivableAreaLayer(self, tuple(subs))
                self._layers[layer_name] = layer
                return layer

            info = self._geom_cols.get(layer_name)
            if info is None or info[1] != 4326:
                return None
            geom_col, _ = info
            rtree_name = f"rtree_{layer_name}_{geom_col}"
            rtree_table = rtree_name if rtree_name in self._tables else None
            layer = _LazyGpkgLayer(self, layer_name, geom_col, rtree_table)
            self._layers[layer_name] = layer
            return layer

    def utm_point_to_wgs_bbox(self, x: float, y: float) -> Tuple[float, float, float, float]:
        aff = self._affine_inv
        if aff is not None and aff[0] <= x <= aff[2] and aff[1] <= y <= aff[3]:
            lon = aff[4] * x + aff[5] * y + aff[6]
            lat = aff[7] * x + aff[8] * y + aff[9]
            plon = aff[10]
            plat = aff[11]
            return (lon - plon, lat - plat, lon + plon, lat + plat)
        _, tr_inv, _ = self._get_proj_state()
        lon, lat = tr_inv.transform(x, y)
        # Pad by 2.5e-5 deg (~2-3 m) to safely cover SQLite R-tree float32 bounds rounding.
        eps = 2.5e-5
        return (lon - eps, lat - eps, lon + eps, lat + eps)

    def utm_box_to_wgs_bbox(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> Tuple[float, float, float, float]:
        aff = self._affine_inv
        if aff is not None and aff[0] <= x0 and x1 <= aff[2] and aff[1] <= y0 and y1 <= aff[3]:
            a0, a1, a2, b0, b1, b2, plon, plat = aff[4], aff[5], aff[6], aff[7], aff[8], aff[9], aff[10], aff[11]
            l00 = a0 * x0 + a1 * y0 + a2
            l10 = a0 * x1 + a1 * y0 + a2
            l01 = a0 * x0 + a1 * y1 + a2
            l11 = a0 * x1 + a1 * y1 + a2
            t00 = b0 * x0 + b1 * y0 + b2
            t10 = b0 * x1 + b1 * y0 + b2
            t01 = b0 * x0 + b1 * y1 + b2
            t11 = b0 * x1 + b1 * y1 + b2
            return (
                min(l00, l10, l01, l11) - plon,
                min(t00, t10, t01, t11) - plat,
                max(l00, l10, l01, l11) + plon,
                max(t00, t10, t01, t11) + plat,
            )
        _, tr_inv, _ = self._get_proj_state()
        lons, lats = tr_inv.transform((x0, x1, x0, x1), (y0, y0, y1, y1))
        span = max(abs(x1 - x0), abs(y1 - y0))
        # Covers float32 R-tree rounding + UTM-to-WGS84 box edge curvature sagitta.
        eps = max(3.0e-5, 2.0e-7 * span)
        return (min(lons) - eps, min(lats) - eps, max(lons) + eps, max(lats) + eps)

    def decode_single_blob(self, blob: bytes) -> Any:
        wkb = _strip_gpkg_wkb(blob)
        if wkb is None:
            return None
        g_wgs = shapely.from_wkb(wkb)
        if shapely.has_z(g_wgs):
            return None
        _, _, tf_xy = self._get_proj_state()
        return shapely.transform(g_wgs, tf_xy)

    def decode_blobs_batch(self, blobs: Sequence[bytes]) -> Optional[List[Any]]:
        if len(blobs) == 1:
            g = self.decode_single_blob(blobs[0])
            return [g] if g is not None else None
        wkbs: List[bytes] = []
        for b in blobs:
            w = _strip_gpkg_wkb(b)
            if w is None:
                return None
            wkbs.append(w)
        geoms_wgs = shapely.from_wkb(wkbs)
        if bool(np.any(shapely.has_z(geoms_wgs))):
            return None
        _, _, tf_xy = self._get_proj_state()
        geoms_utm = shapely.transform(geoms_wgs, tf_xy)
        return list(geoms_utm)


_BACKEND_CACHE_LOCK = threading.RLock()
_LAZY_BACKEND_CACHE: Dict[Tuple[int, str], Tuple[Any, _LazyGpkgMapBackend]] = {}
_ALL_OPEN_BACKENDS: "weakref.WeakSet[_LazyGpkgMapBackend]" = weakref.WeakSet()


def clear_lazy_gpkg_caches() -> None:
    """Clear process-local lazy GPKG backends and close all open SQLite handles."""
    with _BACKEND_CACHE_LOCK:
        _LAZY_BACKEND_CACHE.clear()
        backends = list(_ALL_OPEN_BACKENDS)
    for backend in backends:
        backend.close()


def _at_fork_before() -> None:
    _BACKEND_CACHE_LOCK.acquire()
    for backend in list(_ALL_OPEN_BACKENDS):
        backend._close_conns()


def _at_fork_after_in_parent() -> None:
    _BACKEND_CACHE_LOCK.release()


def _at_fork_after_in_child() -> None:
    global _BACKEND_CACHE_LOCK, _PROJ_CREATE_LOCK
    _BACKEND_CACHE_LOCK = threading.RLock()
    _PROJ_CREATE_LOCK = threading.Lock()
    _LAZY_BACKEND_CACHE.clear()
    for backend in list(_ALL_OPEN_BACKENDS):
        backend._reset_after_fork_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_at_fork_before,
        after_in_parent=_at_fork_after_in_parent,
        after_in_child=_at_fork_after_in_child,
    )


def get_lazy_gpkg_backend(
    path_on_disk: str,
    maps_db: Any,
    location: str,
    file_identity_fn: Any,
    transformer_cache: Dict[Tuple[str, str], Any],
) -> Optional[_LazyGpkgMapBackend]:
    """Return or create a validated ``_LazyGpkgMapBackend`` for ``path_on_disk``."""
    ident = file_identity_fn(path_on_disk)
    if ident is None:
        return None
    key = (os.getpid(), path_on_disk)
    stale_backend: Optional[_LazyGpkgMapBackend] = None
    with _BACKEND_CACHE_LOCK:
        entry = _LAZY_BACKEND_CACHE.get(key)
        if entry is not None:
            if entry[0] == ident:
                return entry[1]
            stale_backend = entry[1]
            _LAZY_BACKEND_CACHE.pop(key, None)
    if stale_backend is not None:
        stale_backend.close()

    try:
        # Use SQLite immutable=1 only when no WAL/journal sidecar exists; avoids POSIX fcntl lock contention
        # across many concurrent read-only workers sharing the same map.gpkg inode.
        has_sidecar = (ident[5] is not None) or (ident[6] is not None)
        immutable = not has_sidecar
        conn = connect_sqlite_ro(path_on_disk, immutable=immutable)
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "meta" not in tables or "gpkg_geometry_columns" not in tables:
                return None
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'projectedCoordSystem' LIMIT 1"
            ).fetchone()
            if row is None or not row[0]:
                return None
            proj_crs = str(row[0])
            geom_cols: Dict[str, Tuple[str, int]] = {}
            for tbl, gcol, srs_id in conn.execute(
                "SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns"
            ).fetchall():
                geom_cols[str(tbl)] = (str(gcol), int(srs_id))
            # Extract overall WGS84 extent from gpkg_contents (if valid) to fit a guaranteed-bounded affine
            # UTM -> WGS84 prefilter for in-memory R-tree queries (always verified against exact UTM geometry).
            wgs_ext = None
            if "gpkg_contents" in tables:
                ext_row = conn.execute(
                    "SELECT MIN(min_x), MIN(min_y), MAX(max_x), MAX(max_y) "
                    "FROM gpkg_contents WHERE srs_id = 4326 AND min_x IS NOT NULL"
                ).fetchone()
                if ext_row is not None and all(v is not None and math.isfinite(float(v)) for v in ext_row):
                    wgs_ext = (float(ext_row[0]), float(ext_row[1]), float(ext_row[2]), float(ext_row[3]))
        finally:
            conn.close()

        utm_pipe = _utm_pipeline_for_crs(proj_crs)
        tr_fwd, tr_inv = _make_transformers(proj_crs, utm_pipe)
        with _PROJ_CREATE_LOCK:
            transformer_cache.setdefault(("epsg:4326", proj_crs), tr_fwd)
            transformer_cache.setdefault((proj_crs, "epsg:4326"), tr_inv)

        affine_inv = None
        if wgs_ext is not None:
            lon_min, lat_min, lon_max, lat_max = wgs_ext
            if (
                lon_max > lon_min
                and lat_max > lat_min
                and (lon_max - lon_min) < 2.0
                and (lat_max - lat_min) < 2.0
                and max(abs(lat_min), abs(lat_max)) <= 75.0
            ):
                margin_lon = 0.05 * (lon_max - lon_min) + 0.005
                margin_lat = 0.05 * (lat_max - lat_min) + 0.005
                lons_g = np.linspace(lon_min - margin_lon, lon_max + margin_lon, 9)
                lats_g = np.linspace(lat_min - margin_lat, lat_max + margin_lat, 9)
                ll, la = np.meshgrid(lons_g, lats_g)
                ll_f = ll.ravel()
                la_f = la.ravel()
                xs_f, ys_f = tr_fwd.transform(ll_f, la_f)
                if bool(np.all(np.isfinite(xs_f)) and np.all(np.isfinite(ys_f))):
                    mat = np.column_stack((xs_f, ys_f, np.ones_like(xs_f)))
                    c_lon, _, _, _ = np.linalg.lstsq(mat, ll_f, rcond=None)
                    c_lat, _, _, _ = np.linalg.lstsq(mat, la_f, rcond=None)
                    ux0, uy0 = float(np.min(xs_f)), float(np.min(ys_f))
                    ux1, uy1 = float(np.max(xs_f)), float(np.max(ys_f))
                    # Validate affine error directly over the full UTM domain box including all 4 corners.
                    ux_g, uy_g = np.meshgrid(np.linspace(ux0, ux1, 9), np.linspace(uy0, uy1, 9))
                    ux_v = ux_g.ravel()
                    uy_v = uy_g.ravel()
                    true_lon, true_lat = tr_inv.transform(ux_v, uy_v)
                    if bool(np.all(np.isfinite(true_lon)) and np.all(np.isfinite(true_lat))):
                        pred_lon = c_lon[0] * ux_v + c_lon[1] * uy_v + c_lon[2]
                        pred_lat = c_lat[0] * ux_v + c_lat[1] * uy_v + c_lat[2]
                        err_lon = float(np.max(np.abs(pred_lon - true_lon)))
                        err_lat = float(np.max(np.abs(pred_lat - true_lat)))
                        if err_lon <= 0.05 and err_lat <= 0.05:
                            pad_lon = 4.0 * err_lon + 3.0e-5
                            pad_lat = 4.0 * err_lat + 3.0e-5
                            affine_inv = (
                                ux0,
                                uy0,
                                ux1,
                                uy1,
                                float(c_lon[0]),
                                float(c_lon[1]),
                                float(c_lon[2]),
                                float(c_lat[0]),
                                float(c_lat[1]),
                                float(c_lat[2]),
                                pad_lon,
                                pad_lat,
                            )

        backend = _LazyGpkgMapBackend(
            path_on_disk=path_on_disk,
            maps_db=maps_db,
            location=location,
            projection_system=proj_crs,
            tables=tables,
            geom_cols=geom_cols,
            tr_fwd=tr_fwd,
            tr_inv=tr_inv,
            immutable=immutable,
            affine_inv=affine_inv,
            utm_pipe=utm_pipe,
        )
        with _BACKEND_CACHE_LOCK:
            existing = _LAZY_BACKEND_CACHE.get(key)
            if existing is not None and existing[0] == ident:
                backend.close()
                return existing[1]
            _LAZY_BACKEND_CACHE[key] = (ident, backend)
            _ALL_OPEN_BACKENDS.add(backend)
        return backend
    except Exception:
        return None
