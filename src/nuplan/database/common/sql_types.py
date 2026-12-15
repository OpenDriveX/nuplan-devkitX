"""
Custom SQLite ORM types backed by standard library sqlite3.
"""
import pickle
import uuid
from typing import Any, Optional

from nuplan.database.common.data_types import RLE, Bbox, CameraIntrinsic, Rotation, Size, Translation, Visibility
from nuplan.database.common.sqlite_orm import BLOB, String, TypeDecorator, TypeEngine


class UUID(TypeDecorator):
    """
    Use BLOB(16) for sqlite.(bigint for mysql and uuid for postgresql)
    """

    impl = BLOB

    # Necessary caching flag since SQLAlchemy version 1.4.14
    # https://docs.sqlalchemy.org/en/14/core/custom_types.html#sqlalchemy.types.TypeDecorator
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> TypeEngine:
        """Inherited, see superclass."""
        return BLOB(16)

    def process_bind_param(self, value: Optional[str], dialect: Any = None) -> Optional[bytes]:
        """Inherited, see superclass."""
        if not value:
            return None
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        return uuid.UUID(value).bytes

    def process_result_value(self, value: Optional[bytes], dialect: Any = None) -> Optional[str]:
        """Inherited, see superclass."""
        if not value:
            return None
        return value.hex()


class HexLen8(TypeDecorator):
    """
    Use BLOB(8) for sqlite.
    """

    impl = BLOB
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> Any:
        """Inherited, see superclass."""
        return BLOB(8)

    def process_bind_param(self, value: Any, dialect: Any = None) -> Optional[bytes]:
        """Inherited, see superclass."""
        if not value:
            return None
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        return bytes.fromhex(value)

    def process_result_value(self, value: Any, dialect: Any = None) -> Optional[str]:
        """Inherited, see superclass."""
        if not value:
            return None

        return value.hex()  # type: ignore


class SimplePickleType(TypeDecorator):
    """
    Use pickle for dict/list type of objects.
    """

    impl = BLOB
    cache_ok = True
    class_type: Any = None

    def process_bind_param(self, value: Any, dialect: Any = None) -> Optional[bytes]:
        """Inherited, see superclass."""
        if not value:
            return None

        return pickle.dumps(value)

    def process_result_value(self, value: Optional[bytes], dialect: Any = None) -> Any:
        """Inherited, see superclass."""
        if not value:
            return None

        assert self.class_type is not None
        ret = pickle.loads(value)
        return self.class_type(ret)


class SqlRLE(SimplePickleType):
    """Sql type for RLE."""

    class_type = RLE


class SqlTranslation(SimplePickleType):
    """Sql type for Translation."""

    class_type = Translation


class SqlRotation(SimplePickleType):
    """Sql type for Rotation."""

    class_type = Rotation


class SqlBbox(SimplePickleType):
    """Sql type for SimplePickleType."""

    class_type = Bbox


class SqlSize(SimplePickleType):
    """Sql type for Size."""

    class_type = Size


class SqlCameraIntrinsic(SimplePickleType):
    """Sql type for CameraIntrinsic."""

    class_type = CameraIntrinsic


class SqlVisibility(TypeDecorator):
    """Sql type for Visibility."""

    impl = String
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> TypeEngine:
        """Inherited, see superclass."""
        return String(8)

    def process_bind_param(self, value: Optional[Visibility], dialect: Any = None) -> Any:
        """Inherited, see superclass."""
        if not value:
            value = Visibility.unknown

        return value.value

    def process_result_value(self, value: Optional[str], dialect: Any = None) -> Visibility:
        """Inherited, see superclass."""
        if not value:
            return Visibility.unknown

        return Visibility(value)
