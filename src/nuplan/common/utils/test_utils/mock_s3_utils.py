import asyncio
import os
import tempfile
import uuid
from contextlib import ContextDecorator
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, Optional, Type, cast
from unittest.mock import MagicMock, patch

from nuplan.common.utils.s3_utils import (
    download_file_from_s3,
    get_async_s3_session,
    upload_file_to_s3,
    upload_file_to_s3_async,
)


class mock_async_s3(ContextDecorator):
    """
    Class for mocking S3 that can be used as both a context manager, and function decorator.
    """

    def __init__(self) -> None:
        super().__init__()
        from moto import mock_s3

        self.s3_mocker = mock_s3()

    def __enter__(self) -> Type["mock_async_s3"]:
        self.s3_mocker.start()
        return cast(Type["mock_async_s3"], self)

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        exc_traceback: Optional[TracebackType],
    ) -> None:
        self.s3_mocker.stop()
        return None


async def create_mock_bucket(bucket_name: str) -> None:
    """
    Create a bucket using S3 client via asyncio.to_thread.
    :param bucket_name: Name to create bucket with.
    """
    client = get_async_s3_session().client("s3")
    await asyncio.to_thread(client.create_bucket, Bucket=bucket_name)


async def setup_mock_s3_directory(
    expected_relative_path_and_contents: Dict[str, str], directory: Path, bucket: str
) -> None:
    """
    Setup download directory with the expected files and structure.
    Assumes that upload_file_to_s3_async works correctly.
    :param expected_relative_path_and_contents: Dictionary mapping paths to contents of expected files.
    :param directory: Directory path to upload to in s3.
    :param bucket: Bucket to upload to in s3.
    """
    await create_mock_bucket(bucket)

    with tempfile.TemporaryDirectory() as temp_dir:
        for relative_path, contents in expected_relative_path_and_contents.items():
            local_path = Path(os.path.join(temp_dir, relative_path))
            local_path.parents[0].mkdir(parents=True, exist_ok=True)

            await asyncio.to_thread(local_path.write_text, contents, encoding="utf-8")

            await upload_file_to_s3_async(local_path, directory / relative_path, bucket)


def set_mock_object_from_aws(s3_key: Path, s3_bucket: str) -> None:
    """
    Retrieve an object from real S3 and upload it to mock S3.
    :param s3_key: The S3 key to retrieve and store.
    :param s3_bucket: The S3 bucket to retrieve from and store to. Created if it doesn't exist.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        dump_file = Path(tmp_dir) / f"{str(uuid.uuid4())}.dat"
        download_file_from_s3(dump_file, s3_key, s3_bucket)

        with mock_async_s3():
            _ = get_async_s3_session(force_new=True)

            asyncio.run(create_mock_bucket(s3_bucket))
            upload_file_to_s3(dump_file, s3_key, s3_bucket)
