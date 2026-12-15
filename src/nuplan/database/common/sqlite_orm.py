"""Lightweight native sqlite3 micro-ORM replacing SQLAlchemy for nuPlan databases.

Preserves the declarative model definitions, relationship navigation, expression-based
``Session.query(...)`` API, and read/write SQLite `.db` compatibility with zero external
dependencies beyond Python's standard library ``sqlite3``.
"""

from __future__ import annotations

import pickle
import sqlite3
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Type, TypeVar, Union

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Column types & TypeDecorator
# ---------------------------------------------------------------------------


class TypeEngine:
    """Base SQLite column type descriptor."""

    sql_type: str = "BLOB"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def process_bind_param(self, value: Any, dialect: Any = None) -> Any:
        return value

    def process_result_value(self, value: Any, dialect: Any = None) -> Any:
        return value


class BLOB(TypeEngine):
    sql_type = "BLOB"


class Integer(TypeEngine):
    sql_type = "INTEGER"


class Float(TypeEngine):
    sql_type = "FLOAT"


class String(TypeEngine):
    sql_type = "VARCHAR"


class Text(TypeEngine):
    sql_type = "TEXT"


class PickleType(TypeEngine):
    sql_type = "BLOB"

    def process_bind_param(self, value: Any, dialect: Any = None) -> Optional[bytes]:
        if value is None:
            return None
        return pickle.dumps(value)

    def process_result_value(self, value: Any, dialect: Any = None) -> Any:
        if value is None:
            return None
        return pickle.loads(value)


class TypeDecorator(TypeEngine):
    """Drop-in lightweight equivalent of SQLAlchemy's ``TypeDecorator``."""

    impl: Type[TypeEngine] = BLOB
    cache_ok: bool = True

    @property
    def sql_type(self) -> str:  # type: ignore[override]
        return getattr(self.impl, "sql_type", "BLOB")

    def load_dialect_impl(self, dialect: Any) -> TypeEngine:
        return self.impl()

    def process_bind_param(self, value: Any, dialect: Any = None) -> Any:
        return value

    def process_result_value(self, value: Any, dialect: Any = None) -> Any:
        return value


def _coerce_type(type_obj: Any) -> TypeEngine:
    if isinstance(type_obj, TypeEngine):
        return type_obj
    if isinstance(type_obj, type) and issubclass(type_obj, TypeEngine):
        return type_obj()
    return TypeEngine()


# ---------------------------------------------------------------------------
# Schema primitives: ForeignKey, Column, Expression tree, func
# ---------------------------------------------------------------------------


class ForeignKey:
    """Foreign key constraint referencing ``'table.column'``."""

    def __init__(self, target: str) -> None:
        self.target = target
        parts = target.split(".")
        if len(parts) != 2:
            raise ValueError(f"Invalid ForeignKey target {target!r}; expected 'table.column'")
        self.target_table, self.target_column = parts[0], parts[1]


class Expr:
    """Composable SQL expression node."""

    def __eq__(self, other: Any) -> BinaryExpr:  # type: ignore[override]
        if other is None:
            return BinaryExpr(self, "IS", None)
        return BinaryExpr(self, "=", other)

    def __ne__(self, other: Any) -> BinaryExpr:  # type: ignore[override]
        if other is None:
            return BinaryExpr(self, "IS NOT", None)
        return BinaryExpr(self, "!=", other)

    def __lt__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "<", other)

    def __le__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "<=", other)

    def __gt__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, ">", other)

    def __ge__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, ">=", other)

    def __sub__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "-", other)

    def __rsub__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(other, "-", self)

    def __add__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "+", other)

    def __radd__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(other, "+", self)

    def __mul__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "*", other)

    def __truediv__(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "/", other)

    def is_(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "IS", other)

    def is_not(self, other: Any) -> BinaryExpr:
        return BinaryExpr(self, "IS NOT", other)

    def in_(self, values: Sequence[Any]) -> InExpr:
        return InExpr(self, list(values))

    def asc(self) -> OrderExpr:
        return OrderExpr(self, "ASC")

    def desc(self) -> OrderExpr:
        return OrderExpr(self, "DESC")

    def compile_sql(self, params: List[Any]) -> str:
        raise NotImplementedError

    def referenced_models(self) -> List[Type[Any]]:
        return []

    def compare(self, other: Any) -> bool:
        """Structural equality check matching SQLAlchemy's ``ClauseElement.compare()``."""
        if type(self) is not type(other):
            return False
        p1: List[Any] = []
        p2: List[Any] = []
        return self.compile_sql(p1) == other.compile_sql(p2) and p1 == p2


class BinaryExpr(Expr):
    def __init__(self, left: Any, op: str, right: Any) -> None:
        self.left = left
        self.op = op
        self.right = right

    def _infer_col_type(self) -> Optional[TypeEngine]:
        if isinstance(self.left, Column):
            return self.left.type
        if isinstance(self.right, Column):
            return self.right.type
        return None

    def _compile_side(self, side: Any, params: List[Any], col_type: Optional[TypeEngine]) -> str:
        if isinstance(side, Expr):
            return side.compile_sql(params)
        if side is None:
            return "NULL"
        if col_type is not None:
            side = _bind_value(col_type, side)
        params.append(side)
        return "?"

    def compile_sql(self, params: List[Any]) -> str:
        col_type = self._infer_col_type() if self.op in ("=", "!=", "<", "<=", ">", ">=") else None
        lsql = self._compile_side(self.left, params, col_type)
        rsql = self._compile_side(self.right, params, col_type)
        return f"({lsql} {self.op} {rsql})"

    def referenced_models(self) -> List[Type[Any]]:
        out: List[Type[Any]] = []
        if isinstance(self.left, Expr):
            out.extend(self.left.referenced_models())
        if isinstance(self.right, Expr):
            out.extend(self.right.referenced_models())
        return out


class InExpr(Expr):
    def __init__(self, col: Expr, values: List[Any]) -> None:
        self.col = col
        self.values = values

    def compile_sql(self, params: List[Any]) -> str:
        if not self.values:
            return "(1 = 0)"
        lhs_sql = self.col.compile_sql(params)
        col_type = self.col.type if isinstance(self.col, Column) else None
        placeholders: List[str] = []
        for v in self.values:
            params.append(_bind_value(col_type, v) if col_type is not None else v)
            placeholders.append("?")
        return f"({lhs_sql} IN ({', '.join(placeholders)}))"

    def referenced_models(self) -> List[Type[Any]]:
        return self.col.referenced_models()


class FuncExpr(Expr):
    def __init__(self, name: str, args: Tuple[Any, ...]) -> None:
        self.name = name
        self.args = args

    def compile_sql(self, params: List[Any]) -> str:
        compiled: List[str] = []
        for arg in self.args:
            if isinstance(arg, Expr):
                compiled.append(arg.compile_sql(params))
            else:
                params.append(arg)
                compiled.append("?")
        return f"{self.name}({', '.join(compiled)})"

    def referenced_models(self) -> List[Type[Any]]:
        out: List[Type[Any]] = []
        for arg in self.args:
            if isinstance(arg, Expr):
                out.extend(arg.referenced_models())
        return out


class OrderExpr(Expr):
    def __init__(self, expr: Expr, direction: str) -> None:
        self.expr = expr
        self.direction = direction

    def compile_sql(self, params: List[Any]) -> str:
        return f"{self.expr.compile_sql(params)} {self.direction}"

    def referenced_models(self) -> List[Type[Any]]:
        return self.expr.referenced_models()


class _FuncNamespace:
    """Lightweight equivalent of ``sqlalchemy.func`` (e.g. ``func.abs(...)``)."""

    def __getattr__(self, name: str) -> Callable[..., FuncExpr]:
        sql_name = name.upper()

        def _factory(*args: Any) -> FuncExpr:
            return FuncExpr(sql_name, args)

        return _factory


func = _FuncNamespace()


def _bind_value(col_type: TypeEngine, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)) and col_type.sql_type == "BLOB":
        return bytes(value)
    bound = col_type.process_bind_param(value, None)
    if isinstance(bound, bytearray):
        return bytes(bound)
    return bound


class Column(Expr):
    """Declarative column descriptor supporting class-level SQL expressions and instance attribute access."""

    def __init__(
        self,
        type_: Any,
        *args: Any,
        primary_key: bool = False,
        nullable: bool = True,
        default: Any = None,
    ) -> None:
        self.type: TypeEngine = _coerce_type(type_)
        self.foreign_keys: List[ForeignKey] = [a for a in args if isinstance(a, ForeignKey)]
        self.primary_key: bool = primary_key
        self.nullable: bool = False if primary_key else nullable
        self.default: Any = default
        self.name: str = ""
        self.model: Optional[Type[Any]] = None
        self.table_name: str = ""

    def __hash__(self) -> int:
        return object.__hash__(self)

    def __set_name__(self, owner: Type[Any], name: str) -> None:
        self.name = name
        self.model = owner
        self.table_name = getattr(owner, "__tablename__", owner.__name__.lower())

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        if self.name in instance.__dict__:
            return instance.__dict__[self.name]
        return None if callable(self.default) else self.default

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__[self.name] = value

    def compile_sql(self, params: List[Any]) -> str:
        return f'"{self.table_name}"."{self.name}"'

    def referenced_models(self) -> List[Type[Any]]:
        return [self.model] if self.model is not None else []


# ---------------------------------------------------------------------------
# Relationships (forward many-to-one, self-referential, reverse one-to-many)
# ---------------------------------------------------------------------------


class Relationship:
    """Lazy-loading relationship descriptor supporting class-body and post-definition attachment."""

    def __init__(
        self,
        target: Union[str, Type[Any]],
        foreign_keys: Any = None,
        remote_side: Any = None,
        back_populates: Optional[str] = None,
        uselist: Optional[bool] = None,
        order_by: Any = None,
    ) -> None:
        self.target = target
        self.foreign_keys = foreign_keys
        self.remote_side = remote_side
        self.back_populates = back_populates
        self.uselist = uselist
        self.order_by = order_by
        self.attr_name: Optional[str] = None
        self.owner: Optional[Type[Any]] = None
        self._resolved: Optional[Tuple[Type[Any], str, str, bool]] = None

    def __set_name__(self, owner: Type[Any], name: str) -> None:
        self.owner = owner
        self.attr_name = name

    def _resolve_target_cls(self, owner_cls: Type[Any]) -> Type[Any]:
        if isinstance(self.target, type):
            return self.target
        registry = getattr(owner_cls, "_orm_registry", {})
        if self.target in registry:
            return registry[self.target]
        raise KeyError(f"Unknown relationship target model {self.target!r} on {owner_cls.__name__}")

    def _resolve_fk_col(self, owner_cls: Type[Any], target_cls: Type[Any]) -> Column:
        fk = self.foreign_keys
        if isinstance(fk, (list, tuple)):
            fk = fk[0]
        if isinstance(fk, Column):
            return fk
        if isinstance(fk, str):
            parts = fk.split(".")
            if len(parts) == 2:
                cls_name, col_name = parts
                registry = getattr(owner_cls, "_orm_registry", {})
                ref_cls = registry.get(cls_name)
                if ref_cls is not None and col_name in ref_cls.__table__.columns:
                    return ref_cls.__table__.columns[col_name]
            elif fk in owner_cls.__table__.columns:
                return owner_cls.__table__.columns[fk]
            elif fk in target_cls.__table__.columns:
                return target_cls.__table__.columns[fk]
        # Fallback: infer from ForeignKey metadata
        target_tbl = target_cls.__tablename__
        for col in owner_cls.__table__.columns.values():
            if any(f.target_table == target_tbl for f in col.foreign_keys):
                return col
        owner_tbl = owner_cls.__tablename__
        for col in target_cls.__table__.columns.values():
            if any(f.target_table == owner_tbl for f in col.foreign_keys):
                return col
        raise ValueError(f"Cannot resolve foreign_keys={self.foreign_keys!r} between {owner_cls} and {target_cls}")

    def _resolve_binding(self, owner_cls: Type[Any]) -> Tuple[Type[Any], str, str, bool]:
        """Return ``(target_cls, local_col_name, remote_col_name, is_many)``."""
        if self._resolved is not None:
            return self._resolved
        target_cls = self._resolve_target_cls(owner_cls)
        fk_col = self._resolve_fk_col(owner_cls, target_cls)
        remote_side_col: Optional[Column] = None
        if self.remote_side is not None:
            rs = self.remote_side[0] if isinstance(self.remote_side, (list, tuple)) else self.remote_side
            if isinstance(rs, Column):
                remote_side_col = rs

        if remote_side_col is not None:
            # Self-referential or explicit remote_side: local is fk_col, remote is remote_side_col (many-to-one)
            is_many = bool(self.uselist) if self.uselist is not None else False
            self._resolved = (target_cls, fk_col.name, remote_side_col.name, is_many)
            return self._resolved

        if fk_col.model is owner_cls:
            # Many-to-one: FK lives on owner_cls, references target_cls PK (or FK target column)
            target_col_name = target_cls._orm_pk_name
            for f in fk_col.foreign_keys:
                if f.target_table == target_cls.__tablename__:
                    target_col_name = f.target_column
                    break
            is_many = bool(self.uselist) if self.uselist is not None else False
            self._resolved = (target_cls, fk_col.name, target_col_name, is_many)
            return self._resolved

        # One-to-many / one-to-one reverse: FK lives on target_cls, references owner_cls PK
        local_col_name = owner_cls._orm_pk_name
        for f in fk_col.foreign_keys:
            if f.target_table == owner_cls.__tablename__:
                local_col_name = f.target_column
                break
        is_many = True if self.uselist is None else bool(self.uselist)
        self._resolved = (target_cls, local_col_name, fk_col.name, is_many)
        return self._resolved

    def _resolve_order_by(self, target_cls: Type[Any]) -> List[Expr]:
        if self.order_by is None:
            return []
        spec = self.order_by() if (callable(self.order_by) and not isinstance(self.order_by, Expr)) else self.order_by
        items = list(spec) if isinstance(spec, (list, tuple)) else [spec]
        out: List[Expr] = []
        cols = target_cls.__table__.columns
        for item in items:
            if isinstance(item, Expr):
                out.append(item)
            elif isinstance(item, str):
                parts = item.strip().split()
                if not parts:
                    continue
                col_name = parts[0].split(".")[-1]
                if col_name in cols:
                    col_expr = cols[col_name]
                    if len(parts) > 1 and parts[1].upper() == "DESC":
                        out.append(col_expr.desc())
                    elif len(parts) > 1 and parts[1].upper() == "ASC":
                        out.append(col_expr.asc())
                    else:
                        out.append(col_expr)
        return out

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        cache: Optional[Dict[int, Any]] = instance.__dict__.get("_orm_rel_cache")
        key = id(self)
        if cache is not None and key in cache:
            return cache[key]
        session: Optional[SqliteSession] = instance.__dict__.get("_orm_session")
        if session is None:
            return None
        owner_cls = self.owner if self.owner is not None else type(instance)
        target_cls, local_col, remote_col, is_many = self._resolve_binding(owner_cls)
        local_val = instance.__dict__.get(local_col)
        if local_val is None:
            result: Any = [] if is_many else None
        elif not is_many and remote_col == target_cls._orm_pk_name:
            result = session.get(target_cls, local_val)
        else:
            q = session.query(target_cls).filter_by(**{remote_col: local_val})
            order_exprs = self._resolve_order_by(target_cls)
            if order_exprs:
                q = q.order_by(*order_exprs)
            result = q.all() if is_many else q.first()
        if cache is None:
            cache = {}
            instance.__dict__["_orm_rel_cache"] = cache
        cache[key] = result
        return result

    def __set__(self, instance: Any, value: Any) -> None:
        cache: Optional[Dict[int, Any]] = instance.__dict__.get("_orm_rel_cache")
        if cache is None:
            cache = {}
            instance.__dict__["_orm_rel_cache"] = cache
        cache[id(self)] = value


def relationship(
    target: Union[str, Type[Any]],
    *,
    foreign_keys: Any = None,
    remote_side: Any = None,
    back_populates: Optional[str] = None,
    uselist: Optional[bool] = None,
    order_by: Any = None,
) -> Any:
    """Declarative relationship factory matching SQLAlchemy's ``relationship(...)``."""
    return Relationship(
        target=target,
        foreign_keys=foreign_keys,
        remote_side=remote_side,
        back_populates=back_populates,
        uselist=uselist,
        order_by=order_by,
    )


# ---------------------------------------------------------------------------
# Declarative Base, TableSchema, Metadata
# ---------------------------------------------------------------------------


class TableSchema:
    """Table metadata exposing ``.name`` and ``.columns`` (compatible with ``simple_repr``)."""

    def __init__(self, name: str, model: Type[Any], columns: OrderedDict[str, Column]) -> None:
        self.name = name
        self.model = model
        self.columns = columns


class MetaData:
    """Declarative metadata registry supporting ``create_all`` for SQLite read/write workflows."""

    def __init__(self) -> None:
        self.tables: OrderedDict[str, TableSchema] = OrderedDict()

    def register(self, schema: TableSchema) -> None:
        self.tables[schema.name] = schema

    def create_all(self, bind: Union[sqlite3.Connection, SqliteEngine, str, Path]) -> None:
        close_after = False
        if isinstance(bind, SqliteEngine):
            conn = bind.connect()
        elif isinstance(bind, (str, Path)):
            conn = sqlite3.connect(str(bind))
            close_after = True
        else:
            conn = bind
        try:
            for tbl_name, schema in self.tables.items():
                col_defs: List[str] = []
                fk_defs: List[str] = []
                for col_name, col in schema.columns.items():
                    parts = [f'"{col_name}"', col.type.sql_type]
                    if col.primary_key:
                        parts.append("PRIMARY KEY")
                    elif not col.nullable:
                        parts.append("NOT NULL")
                    col_defs.append(" ".join(parts))
                    for fk in col.foreign_keys:
                        fk_defs.append(
                            f'FOREIGN KEY("{col_name}") REFERENCES "{fk.target_table}"("{fk.target_column}")'
                        )
                sql = f'CREATE TABLE IF NOT EXISTS "{tbl_name}" ({", ".join(col_defs + fk_defs)})'
                conn.execute(sql)
            conn.commit()
        finally:
            if close_after:
                conn.close()


class _DeclarativeMeta(type):
    def __new__(mcs, name: str, bases: Tuple[Type[Any], ...], namespace: Dict[str, Any]) -> Any:
        cls = super().__new__(mcs, name, bases, namespace)
        tablename = namespace.get("__tablename__")
        if tablename is not None:
            cols: OrderedDict[str, Column] = OrderedDict()
            pk_name: Optional[str] = None
            for attr_name, attr_val in namespace.items():
                if isinstance(attr_val, Column):
                    attr_val.name = attr_name
                    attr_val.model = cls
                    attr_val.table_name = tablename
                    cols[attr_name] = attr_val
                    if attr_val.primary_key and pk_name is None:
                        pk_name = attr_name
            if pk_name is None and cols:
                pk_name = next(iter(cols))
            schema = TableSchema(tablename, cls, cols)
            cls.__table__ = schema  # type: ignore[attr-defined]
            cls._orm_col_names = tuple(cols.keys())  # type: ignore[attr-defined]
            cls._orm_col_types = tuple(c.type for c in cols.values())  # type: ignore[attr-defined]
            cls._orm_col_decoders = tuple(  # type: ignore[attr-defined]
                None
                if type(c.type) in (TypeEngine, BLOB, Integer, Float, String, Text)
                else c.type.process_result_value
                for c in cols.values()
            )
            cls._orm_col_sql = ", ".join(f'"{tablename}"."{c}"' for c in cols.keys())  # type: ignore[attr-defined]
            cls._orm_pk_name = pk_name or "token"  # type: ignore[attr-defined]
            cls._orm_pk_idx = cls._orm_col_names.index(cls._orm_pk_name) if cols else 0  # type: ignore[attr-defined]
            cls._orm_pk_col = cols[cls._orm_pk_name] if cols else None  # type: ignore[attr-defined]
            registry = getattr(cls, "_orm_registry", None)
            if registry is not None:
                registry[name] = cls
            metadata = getattr(cls, "metadata", None)
            if isinstance(metadata, MetaData):
                metadata.register(schema)
        return cls


def declarative_base(cls: Optional[Type[Any]] = None) -> Type[Any]:
    """Create a declarative base class backed by native ``sqlite3``."""
    _registry: Dict[str, Type[Any]] = {}
    _metadata = MetaData()
    bases: Tuple[Type[Any], ...] = (cls,) if cls is not None else (object,)

    class _Base(*bases, metaclass=_DeclarativeMeta):  # type: ignore[misc]
        _orm_registry = _registry
        metadata = _metadata

        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    return _Base


# ---------------------------------------------------------------------------
# Instance inspection
# ---------------------------------------------------------------------------


class _InstanceState:
    __slots__ = ("session",)

    def __init__(self, session: Optional[SqliteSession]) -> None:
        self.session = session


def inspect(instance: Any) -> _InstanceState:
    """Return lightweight instance state exposing ``.session``."""
    return _InstanceState(instance.__dict__.get("_orm_session") if hasattr(instance, "__dict__") else None)


# ---------------------------------------------------------------------------
# Engine, Session & Query
# ---------------------------------------------------------------------------


class SqliteEngine:
    """Thin wrapper around a per-thread ``sqlite3.Connection`` creator."""

    def __init__(self, creator: Callable[[], sqlite3.Connection]) -> None:
        self._creator = creator
        self._conn: Optional[sqlite3.Connection] = None

    def connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._creator()
        return self._conn

    def dispose(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


def create_engine(url: str = "sqlite:///", creator: Optional[Callable[[], sqlite3.Connection]] = None) -> SqliteEngine:
    """Create a lightweight ``SqliteEngine`` from a URL or DBAPI connection creator."""
    if creator is not None:
        return SqliteEngine(creator)
    if url.startswith("sqlite:///"):
        db_path = url[len("sqlite:///") :] or ":memory:"
    else:
        db_path = url
    return SqliteEngine(lambda: sqlite3.connect(db_path))


class SqliteSession:
    """Lightweight per-thread session with identity cache and direct sqlite3 execution."""

    def __init__(
        self,
        bind: Union[SqliteEngine, sqlite3.Connection],
        tables_by_model: Optional[Dict[Type[Any], Any]] = None,
    ) -> None:
        self._engine: Optional[SqliteEngine] = bind if isinstance(bind, SqliteEngine) else None
        self._conn: sqlite3.Connection = bind.connect() if isinstance(bind, SqliteEngine) else bind
        self._tables_by_model: Dict[Type[Any], Any] = tables_by_model if tables_by_model is not None else {}
        self._identity_map: Dict[Tuple[Type[Any], Any], Any] = {}
        self._pending_adds: List[Any] = []
        self._pending_deletes: List[Any] = []

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def register_table(self, model_cls: Type[Any], table_wrapper: Any) -> None:
        self._tables_by_model[model_cls] = table_wrapper

    def unregister_table(self, model_cls: Type[Any]) -> None:
        self._tables_by_model.pop(model_cls, None)

    def _hydrate(self, model_cls: Type[Any], row: Sequence[Any]) -> Any:
        col_names: Tuple[str, ...] = model_cls._orm_col_names
        decoders: Tuple[Any, ...] = model_cls._orm_col_decoders
        pk_idx: int = model_cls._orm_pk_idx
        raw_pk = row[pk_idx]
        pk_dec = decoders[pk_idx]
        pk_val = pk_dec(raw_pk, None) if (pk_dec is not None and raw_pk is not None) else raw_pk
        id_key = (model_cls, pk_val)
        cached = self._identity_map.get(id_key)
        if cached is not None:
            return cached
        obj = object.__new__(model_cls)
        d = obj.__dict__
        for name, dec, raw_val in zip(col_names, decoders, row):
            d[name] = dec(raw_val, None) if (dec is not None and raw_val is not None) else raw_val
        d["_orm_session"] = self
        tbl = self._tables_by_model.get(model_cls)
        if tbl is not None:
            d["_table"] = tbl
        if pk_val is not None:
            if len(self._identity_map) > 32768:
                self._identity_map.clear()
            self._identity_map[id_key] = obj
        return obj

    def get(self, model_cls: Type[Any], pk_value: Any) -> Any:
        if pk_value is None:
            return None
        id_key = (model_cls, pk_value)
        cached = self._identity_map.get(id_key)
        if cached is not None:
            return cached
        pk_col: Column = model_cls._orm_pk_col
        bound_pk = _bind_value(pk_col.type, pk_value)
        sql = f'SELECT {model_cls._orm_col_sql} FROM "{model_cls.__tablename__}" WHERE "{pk_col.name}" = ? LIMIT 1'
        row = self._conn.execute(sql, (bound_pk,)).fetchone()
        if row is None:
            return None
        return self._hydrate(model_cls, row)

    def query(self, *entities: Any) -> SqliteQuery:
        return SqliteQuery(self, entities)

    def add(self, instance: Any) -> None:
        self._pending_adds.append(instance)

    def add_all(self, instances: Sequence[Any]) -> None:
        self._pending_adds.extend(instances)

    def delete(self, instance: Any) -> None:
        if instance in self._pending_adds:
            self._pending_adds.remove(instance)
        self._pending_deletes.append(instance)

    def flush(self) -> None:
        if self._pending_adds:
            for obj in self._pending_adds:
                model_cls = type(obj)
                cols = model_cls.__table__.columns
                col_names: Tuple[str, ...] = model_cls._orm_col_names
                values: List[Any] = []
                for cn in col_names:
                    col = cols[cn]
                    if cn in obj.__dict__:
                        raw_val = obj.__dict__[cn]
                    elif col.default is not None:
                        raw_val = col.default() if callable(col.default) else col.default
                        obj.__dict__[cn] = raw_val
                    else:
                        raw_val = None
                    values.append(_bind_value(col.type, raw_val))
                cols_sql = ", ".join(f'"{c}"' for c in col_names)
                ph_sql = ", ".join("?" for _ in col_names)
                sql = f'INSERT OR REPLACE INTO "{model_cls.__tablename__}" ({cols_sql}) VALUES ({ph_sql})'
                self._conn.execute(sql, values)
                obj.__dict__["_orm_session"] = self
                pk_val = obj.__dict__.get(model_cls._orm_pk_name)
                if pk_val is not None:
                    self._identity_map[(model_cls, pk_val)] = obj
            self._pending_adds.clear()
        if self._pending_deletes:
            for obj in self._pending_deletes:
                model_cls = type(obj)
                pk_col: Column = model_cls._orm_pk_col
                pk_val = obj.__dict__.get(pk_col.name)
                if pk_val is not None:
                    bound_pk = _bind_value(pk_col.type, pk_val)
                    self._conn.execute(
                        f'DELETE FROM "{model_cls.__tablename__}" WHERE "{pk_col.name}" = ?',
                        (bound_pk,),
                    )
                    self._identity_map.pop((model_cls, pk_val), None)
                obj.__dict__.pop("_orm_session", None)
            self._pending_deletes.clear()

    def commit(self) -> None:
        self.flush()
        self._conn.commit()

    def rollback(self) -> None:
        self._pending_adds.clear()
        self._pending_deletes.clear()
        self._identity_map.clear()
        self._conn.rollback()

    def close(self) -> None:
        self._identity_map.clear()
        self._tables_by_model.clear()
        self._pending_adds.clear()
        self._pending_deletes.clear()
        if self._engine is not None:
            self._engine.dispose()
        else:
            try:
                self._conn.close()
            except Exception:
                pass


class SqliteQuery:
    """Composable SQL query builder backed directly by ``sqlite3``."""

    def __init__(self, session: SqliteSession, entities: Tuple[Any, ...]) -> None:
        self._session = session
        self._entities = entities
        self._filters: List[Expr] = []
        self._joins: List[Tuple[Type[Any], Optional[Expr]]] = []
        self._order_bys: List[Expr] = []
        self._distinct: bool = False
        self._limit_val: Optional[int] = None
        self._offset_val: Optional[int] = None
        self._yield_batch: int = 2000

    def _clone(self) -> SqliteQuery:
        q = SqliteQuery(self._session, self._entities)
        q._filters = list(self._filters)
        q._joins = list(self._joins)
        q._order_bys = list(self._order_bys)
        q._distinct = self._distinct
        q._limit_val = self._limit_val
        q._offset_val = self._offset_val
        q._yield_batch = self._yield_batch
        return q

    def _primary_model(self) -> Type[Any]:
        for ent in self._entities:
            if isinstance(ent, Column):
                if ent.model is not None:
                    return ent.model
            elif isinstance(ent, Expr):
                refs = ent.referenced_models()
                if refs:
                    return refs[0]
            elif hasattr(ent, "__tablename__"):
                return ent
        for filt in self._filters:
            refs = filt.referenced_models()
            if refs:
                return refs[0]
        for target, _ in self._joins:
            return target
        raise ValueError(f"Cannot infer primary table model from query entities {self._entities!r}")

    def filter(self, *criteria: Expr) -> SqliteQuery:
        q = self._clone()
        q._filters.extend(criteria)
        return q

    def filter_by(self, **kwargs: Any) -> SqliteQuery:
        q = self._clone()
        model = self._primary_model()
        cols = model.__table__.columns
        for k, v in kwargs.items():
            if k not in cols:
                raise AttributeError(f"Model {model.__name__} has no column {k!r}")
            q._filters.append(cols[k] == v)
        return q

    def join(self, target: Type[Any], onclause: Optional[Expr] = None) -> SqliteQuery:
        q = self._clone()
        q._joins.append((target, onclause))
        return q

    def order_by(self, *criteria: Expr) -> SqliteQuery:
        q = self._clone()
        q._order_bys.extend(criteria)
        return q

    def distinct(self) -> SqliteQuery:
        q = self._clone()
        q._distinct = True
        return q

    def limit(self, n: Optional[int]) -> SqliteQuery:
        q = self._clone()
        q._limit_val = n
        return q

    def offset(self, n: Optional[int]) -> SqliteQuery:
        q = self._clone()
        q._offset_val = n
        return q

    def yield_per(self, count: int) -> SqliteQuery:
        q = self._clone()
        q._yield_batch = max(1, int(count))
        return q

    def enable_eagerloads(self, value: bool) -> SqliteQuery:
        return self

    def _infer_join_condition(self, joined_models: List[Type[Any]], target: Type[Any]) -> str:
        target_tbl = target.__tablename__
        # Check FK from any joined model -> target
        for m in joined_models:
            for col in m.__table__.columns.values():
                for fk in col.foreign_keys:
                    if fk.target_table == target_tbl:
                        return f'"{m.__tablename__}"."{col.name}" = "{target_tbl}"."{fk.target_column}"'
        # Check FK from target -> any joined model
        for col in target.__table__.columns.values():
            for fk in col.foreign_keys:
                for m in joined_models:
                    if fk.target_table == m.__tablename__:
                        return f'"{target_tbl}"."{col.name}" = "{m.__tablename__}"."{fk.target_column}"'
        raise ValueError(f"Cannot infer JOIN ON clause for {target.__name__} from {[m.__name__ for m in joined_models]}")

    def _build_from_where(self, params: List[Any]) -> str:
        base_model = self._primary_model()
        joined_models: List[Type[Any]] = [base_model]
        sql = f'FROM "{base_model.__tablename__}"'
        for target, onclause in self._joins:
            if onclause is not None:
                on_sql = onclause.compile_sql(params)
            else:
                on_sql = self._infer_join_condition(joined_models, target)
            sql += f' JOIN "{target.__tablename__}" ON {on_sql}'
            joined_models.append(target)
        if self._filters:
            where_parts = [f.compile_sql(params) for f in self._filters]
            sql += " WHERE " + " AND ".join(where_parts)
        return sql

    def _compile_select(self) -> Tuple[str, List[Any], bool]:
        params: List[Any] = []
        single_model = (
            len(self._entities) == 1
            and not isinstance(self._entities[0], (Column, Expr))
            and hasattr(self._entities[0], "__tablename__")
        )
        if single_model:
            select_cols = self._entities[0]._orm_col_sql
        else:
            parts: List[str] = []
            for ent in self._entities:
                if isinstance(ent, Column):
                    parts.append(ent.compile_sql(params))
                elif isinstance(ent, Expr):
                    parts.append(ent.compile_sql(params))
                else:
                    parts.append(ent._orm_col_sql)
            select_cols = ", ".join(parts)
        distinct_kw = "DISTINCT " if self._distinct else ""
        from_where = self._build_from_where(params)
        sql = f"SELECT {distinct_kw}{select_cols} {from_where}"
        if self._order_bys:
            order_parts = [o.compile_sql(params) for o in self._order_bys]
            sql += " ORDER BY " + ", ".join(order_parts)
        if self._limit_val is not None:
            sql += f" LIMIT {int(self._limit_val)}"
        elif self._offset_val is not None:
            sql += " LIMIT -1"
        if self._offset_val is not None:
            sql += f" OFFSET {int(self._offset_val)}"
        return sql, params, single_model

    def _decode_row(self, row: Sequence[Any], single_model: bool) -> Any:
        if single_model:
            return self._session._hydrate(self._entities[0], row)
        out: List[Any] = []
        idx = 0
        for ent in self._entities:
            if isinstance(ent, Column):
                raw_val = row[idx]
                out.append(ent.type.process_result_value(raw_val, None) if raw_val is not None else None)
                idx += 1
            elif isinstance(ent, Expr):
                out.append(row[idx])
                idx += 1
            else:
                ncols = len(ent._orm_col_names)
                out.append(self._session._hydrate(ent, row[idx : idx + ncols]))
                idx += ncols
        return tuple(out)

    def all(self) -> List[Any]:
        sql, params, single_model = self._compile_select()
        rows = self._session._conn.execute(sql, params).fetchall()
        if single_model:
            hydrate = self._session._hydrate
            model_cls = self._entities[0]
            return [hydrate(model_cls, r) for r in rows]
        return [self._decode_row(r, False) for r in rows]

    def first(self) -> Any:
        q = self.limit(1) if self._limit_val is None else self
        sql, params, single_model = q._compile_select()
        row = self._session._conn.execute(sql, params).fetchone()
        if row is None:
            return None
        return self._decode_row(row, single_model)

    def one_or_none(self) -> Any:
        q = self.limit(2) if self._limit_val is None else self
        sql, params, single_model = q._compile_select()
        rows = self._session._conn.execute(sql, params).fetchall()
        if not rows:
            return None
        if len(rows) > 1:
            raise RuntimeError("Multiple rows were found when one or none was required")
        return self._decode_row(rows[0], single_model)

    def one(self) -> Any:
        res = self.one_or_none()
        if res is None:
            raise RuntimeError("No row was found when one was required")
        return res

    def scalar(self) -> Any:
        row = self.first()
        if row is None:
            return None
        if isinstance(row, tuple) and len(row) == 1:
            return row[0]
        return row

    def count(self) -> int:
        if self._distinct or self._limit_val is not None or self._offset_val is not None:
            sql, params, _ = self._compile_select()
            row = self._session._conn.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()
        else:
            params = []
            from_where = self._build_from_where(params)
            row = self._session._conn.execute(f"SELECT COUNT(*) {from_where}", params).fetchone()
        return int(row[0]) if row is not None else 0

    def delete(self, synchronize_session: Any = False) -> int:
        base_model = self._primary_model()
        tbl = base_model.__tablename__
        params: List[Any] = []
        if not self._joins:
            sql = f'DELETE FROM "{tbl}"'
            if self._filters:
                where_parts = [f.compile_sql(params) for f in self._filters]
                sql += " WHERE " + " AND ".join(where_parts)
        else:
            pk_name = base_model._orm_pk_name
            from_where = self._build_from_where(params)
            sql = f'DELETE FROM "{tbl}" WHERE "{pk_name}" IN (SELECT "{tbl}"."{pk_name}" {from_where})'
        cur = self._session._conn.execute(sql, params)
        # Evict cached instances of the affected model so subsequent get() reads fresh DB state
        stale_keys = [k for k in self._session._identity_map if k[0] is base_model]
        for k in stale_keys:
            self._session._identity_map.pop(k, None)
        return int(cur.rowcount)

    def __iter__(self) -> Iterator[Any]:
        sql, params, single_model = self._compile_select()
        cur = self._session._conn.execute(sql, params)
        batch_size = self._yield_batch
        if single_model:
            hydrate = self._session._hydrate
            model_cls = self._entities[0]
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for r in batch:
                    yield hydrate(model_cls, r)
        else:
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for r in batch:
                    yield self._decode_row(r, False)

    def __getitem__(self, key: Union[int, slice]) -> Any:
        if isinstance(key, slice):
            start, stop, step = key.start, key.stop, key.step
            if step not in (None, 1) or (start is not None and start < 0) or (stop is not None and stop < 0):
                return self.all()[key]
            offset = start or 0
            limit = None if stop is None else max(0, stop - offset)
            if limit == 0:
                return []
            return self.offset(offset).limit(limit).all()
        idx = int(key)
        if idx < 0:
            total = self.count()
            idx = total + idx
            if idx < 0:
                raise IndexError("Query index out of range")
        rows = self.offset(idx).limit(1).all()
        if not rows:
            raise IndexError("Query index out of range")
        return rows[0]


def sessionmaker(bind: Optional[SqliteEngine] = None, **kwargs: Any) -> Any:
    """Return a callable session factory compatible with ``sqlalchemy.orm.sessionmaker``."""

    def _factory(**override_kwargs: Any) -> SqliteSession:
        eng = override_kwargs.get("bind", bind)
        if eng is None:
            raise ValueError("sessionmaker requires a bound SqliteEngine")
        return SqliteSession(eng)

    return _factory


__all__ = [
    "BLOB",
    "Column",
    "Expr",
    "Float",
    "ForeignKey",
    "Integer",
    "MetaData",
    "PickleType",
    "Relationship",
    "SqliteEngine",
    "SqliteQuery",
    "SqliteSession",
    "String",
    "TableSchema",
    "Text",
    "TypeDecorator",
    "TypeEngine",
    "create_engine",
    "declarative_base",
    "func",
    "inspect",
    "relationship",
    "sessionmaker",
]
