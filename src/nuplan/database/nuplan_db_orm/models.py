from nuplan.database.common.sqlite_orm import declarative_base


class _LegacyUnmappedBase:
    """Base mixin for nuPlan ORM models backed by native sqlite3."""

    __allow_unmapped__ = True


Base = declarative_base(cls=_LegacyUnmappedBase)
