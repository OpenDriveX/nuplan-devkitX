from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import ssl
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Dict, List, Optional, Tuple, Type, TypeVar, Union
from urllib import parse

from nuplan.common.utils.retry_utils import retry

if TYPE_CHECKING:
    import boto3


class _UnavailableS3Error(Exception):
    """Sentinel exception class used when optional botocore is not installed."""


_S3_DEPS_LOADED: bool = False
_HAS_S3_DEPS: Optional[bool] = None
_URLLIB3_EXCEPTIONS: Tuple[Type[BaseException], ...] = ()
_boto3_mod: Any = None
_Config_cls: Any = None
_ClientError_cls: Type[BaseException] = _UnavailableS3Error
_BotoCoreError_cls: Type[BaseException] = _UnavailableS3Error
_ConnectTimeoutError_cls: Type[BaseException] = _UnavailableS3Error
_NoCredentialsError_cls: Type[BaseException] = _UnavailableS3Error
_RETRYABLE_EXCEPTIONS_CACHE: Optional[Tuple[Type[BaseException], ...]] = None


def _ensure_s3_deps() -> None:
    """Lazily import optional urllib3/boto3/botocore dependencies on first S3 usage."""
    global _S3_DEPS_LOADED, _HAS_S3_DEPS, _URLLIB3_EXCEPTIONS
    global _boto3_mod, _Config_cls, _ClientError_cls, _BotoCoreError_cls
    global _ConnectTimeoutError_cls, _NoCredentialsError_cls
    global _RETRYABLE_EXCEPTIONS_CACHE

    if _S3_DEPS_LOADED:
        return
    try:
        import urllib3

        _URLLIB3_EXCEPTIONS = (
            urllib3.exceptions.ProtocolError,
            urllib3.exceptions.SSLError,
        )
    except ImportError:
        _URLLIB3_EXCEPTIONS = ()

    try:
        import boto3 as _boto3
        from botocore.config import Config as _Config
        from botocore.errorfactory import ClientError as _ClientError
        from botocore.exceptions import BotoCoreError as _BotoCoreError
        from botocore.exceptions import ConnectTimeoutError as _ConnectTimeoutError
        from botocore.exceptions import NoCredentialsError as _NoCredentialsError

        _boto3_mod = _boto3
        _Config_cls = _Config
        _ClientError_cls = _ClientError
        _BotoCoreError_cls = _BotoCoreError
        _ConnectTimeoutError_cls = _ConnectTimeoutError
        _NoCredentialsError_cls = _NoCredentialsError
        if _HAS_S3_DEPS is None:
            _HAS_S3_DEPS = True
    except ImportError:
        _boto3_mod = None
        _Config_cls = None
        _ClientError_cls = _UnavailableS3Error
        _BotoCoreError_cls = _UnavailableS3Error
        _ConnectTimeoutError_cls = _UnavailableS3Error
        _NoCredentialsError_cls = _UnavailableS3Error
        if _HAS_S3_DEPS is None:
            _HAS_S3_DEPS = False

    _RETRYABLE_EXCEPTIONS_CACHE = (
        *_URLLIB3_EXCEPTIONS,
        ssl.SSLError,
        _BotoCoreError_cls,
        _NoCredentialsError_cls,
        _ConnectTimeoutError_cls,
    )
    _S3_DEPS_LOADED = True


_LAZY_ATTRS: Tuple[str, ...] = (
    "RETRYABLE_EXCEPTIONS",
    "boto3",
    "Config",
    "ClientError",
    "BotoCoreError",
    "ConnectTimeoutError",
    "NoCredentialsError",
)


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported S3 attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    _ensure_s3_deps()
    return {
        "boto3": _boto3_mod,
        "Config": _Config_cls,
        "ClientError": _ClientError_cls,
        "BotoCoreError": _BotoCoreError_cls,
        "ConnectTimeoutError": _ConnectTimeoutError_cls,
        "NoCredentialsError": _NoCredentialsError_cls,
    }[name]


def _get_retryable_exceptions() -> Tuple[Type[BaseException], ...]:
    if "RETRYABLE_EXCEPTIONS" in globals():
        return globals()["RETRYABLE_EXCEPTIONS"]  # type: ignore[no-any-return]
    _ensure_s3_deps()
    assert _RETRYABLE_EXCEPTIONS_CACHE is not None
    return _RETRYABLE_EXCEPTIONS_CACHE


def __getattr__(name: str) -> Any:
    if name == "RETRYABLE_EXCEPTIONS":
        return _get_retryable_exceptions()
    if name in ("boto3", "Config", "ClientError", "BotoCoreError", "ConnectTimeoutError", "NoCredentialsError"):
        return _get_lazy_attr(name)
    if name == "urllib3":
        try:
            import urllib3

            return urllib3
        except ImportError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    names = set(globals()) | set(_LAZY_ATTRS)
    if "urllib3" in sys.modules:
        names.add("urllib3")
    return sorted(names)


_T = TypeVar("_T")


def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _require_s3_deps() -> None:
    if _HAS_S3_DEPS is False:
        raise ImportError(
            "S3 support requires optional dependencies. Install them with: pip install 'nuplan-devkitX[s3]'"
        )
    _ensure_s3_deps()
    if not _HAS_S3_DEPS:
        raise ImportError(
            "S3 support requires optional dependencies. Install them with: pip install 'nuplan-devkitX[s3]'"
        )


logger = logging.getLogger(__name__)

# S3 sessions are created lazily and cached globally.
# This way, it can be shared with forked processes.
G_ASYNC_SESSION = None
G_SYNC_SESSION = None


def _get_session_internal(
    profile_name: Optional[str],
    aws_access_key_id: Optional[str],
    aws_secret_access_key: Optional[str],
    create_session_func: Callable[..., Any],
    set_session_func: Callable[[Any], None],
) -> Any:
    """
    Get synchronous boto3 session.
    :param profile_name: Optional profile name to authenticate with.
    :param aws_access_key_id: Optional access key to authenticate with.
    :param aws_secret_access_key: Optional secret access key to authenticate with.
    :param create_session_func: Session creation function.
    :param set_session_func: Session caching function.
    :return: Session object.
    """
    args: Dict[str, Any] = {}

    # If an AWS_WEB_IDENTITY_TOKEN_FILE is present, use that for credentials.
    # This file is typically present on S3 infra (e.g. EKS clusters).
    if os.getenv("AWS_WEB_IDENTITY_TOKEN_FILE") is not None:
        logger.debug("Using AWS_WEB_IDENTITY_TOKEN_FILE for credentials.")

    # If no credential information is provided, use the default authentication chain.
    # This would be typically used with AWS SSO.
    elif profile_name is None and aws_access_key_id is None and aws_secret_access_key is None:
        logger.debug("Using default credentials for AWS session.")

    # If profile / key information is provided, then attempt to use that for the credentials.
    # This could be the case e.g. for external users during NuPlan competition.
    else:
        logger.debug("Attempting to use credentialed authentication for S3 client...")
        args = {"profile_name": os.getenv("NUPLAN_S3_PROFILE", "") if profile_name is None else profile_name}

        # External users could (theoretically) have a public bucket.
        if aws_access_key_id and aws_secret_access_key:
            args['aws_access_key_id'] = aws_access_key_id
            args['aws_secret_access_key'] = aws_secret_access_key

    try:
        # If credentialed authentication is needed, a profile must be specified.
        # This can be done either in the web_identity_token_file or provided as an argument.
        # For backward compatibility, set the profile name from the environment variable if not specified.
        session = create_session_func(**args)
        set_session_func(session)
    except _get_lazy_attr("BotoCoreError") as e:
        # If we tried authenticating with a profile, try again with default credentials chain.
        if "profile_name" in args:
            logger.info(
                "Trying default AWS credential chain, since we got this exception "
                f"while trying to use AWS profile [{args['profile_name']}]: {e}"
            )

        session = create_session_func()
        set_session_func(session)

    return session


def get_async_s3_session(
    profile_name: Optional[str] = None,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    force_new: bool = False,
) -> Any:
    """Return a boto3.Session used by async S3 helpers (executed via asyncio.to_thread)."""
    global G_ASYNC_SESSION
    _require_s3_deps()
    if not force_new and G_ASYNC_SESSION is not None:
        return G_ASYNC_SESSION

    def _set_async_session_func(session: Any) -> None:
        global G_ASYNC_SESSION
        G_ASYNC_SESSION = session

    def _create_session_func(**kwargs: Any) -> Any:
        boto3_mod = _get_lazy_attr("boto3")
        return boto3_mod.Session(**kwargs)

    return _get_session_internal(
        profile_name, aws_access_key_id, aws_secret_access_key, _create_session_func, _set_async_session_func
    )


def _get_sync_session(
    profile_name: Optional[str] = None,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
    force_new: bool = False,
) -> Any:
    """
    Get synchronous boto3 session.
    :param profile_name: Optional profile name to authenticate with.
    :param aws_access_key_id: Optional access key to authenticate with.
    :param aws_secret_access_key: Optional secret access key to authenticate with.
    :param force_new: If true, ignore any cached session and get a new one.
                      Any existing cached session will be overwritten.
    :return: Session object.
    """
    global G_SYNC_SESSION
    _require_s3_deps()
    if not force_new and G_SYNC_SESSION is not None:
        return G_SYNC_SESSION

    def _set_sync_session_func(session: Any) -> None:
        global G_SYNC_SESSION
        G_SYNC_SESSION = session

    def _create_session_func(**kwargs: Any) -> Any:
        boto3_mod = _get_lazy_attr("boto3")
        return boto3_mod.Session(**kwargs)

    return _get_session_internal(
        profile_name, aws_access_key_id, aws_secret_access_key, _create_session_func, _set_sync_session_func
    )


# No need to retry - only retryable operation would be the IAM cache,
#  which is already covered by retry decorators.
def get_s3_client(
    profile_name: Optional[str] = None,
    max_attempts: int = 10,
    aws_access_key_id: Optional[str] = None,
    aws_secret_access_key: Optional[str] = None,
) -> boto3.client:
    """
    Start a Boto3 session and retrieve the client.
    :param profile_name: S3 profile name to use when creating the session.
    :param aws_access_key_id: Aws access key id.
    :param aws_secret_access_key: Aws secret access key.
    :param max_attempts: Maximum number of attempts in loading the client.
    :return: The instantiated client object.
    """
    _require_s3_deps()
    session = _get_sync_session(profile_name, aws_access_key_id, aws_secret_access_key)

    config_cls = _get_lazy_attr("Config")
    config = config_cls(retries={"max_attempts": max_attempts})
    client = session.client("s3", config=config)

    return client


def _trim_leading_slash_if_exists(path: Union[str, Path]) -> Path:
    """
    Trims the leading slash in a path if it exists.
    :param path: The path to trim.
    :return: The trimmed path.
    """
    path_str = str(path)
    if path_str == "/":
        raise ValueError("Path is the root path '/'. This should never happen.")
    path_str = path_str[1:] if path_str.startswith("/") else path_str
    return Path(path_str)


def is_s3_path(candidate: Union[Path, str]) -> bool:
    """
    Returns true if the path points to a location in S3, false otherwise.
    :param candidate: The candidate path.
    :return: True if the path points to a location in S3, false otherwise.
    """
    candidate_str = str(candidate)
    return candidate_str.startswith(("s3:/", "s3:\\"))


def split_s3_path(s3_path: Path) -> Tuple[str, Path]:
    """
    Splits a S3 path into a (bucket, path) set of identifiers.
    :param s3_path: The full S3 path.
    :return: A tuple of (bucket, path).
    """
    # Expect path of the form:
    # s3://ml-caches/folder/folder2/folder3/file.txt
    #
    # Would result in:
    #  bucket = "ml-caches"
    #  path = "folder/folder2/folder3/file.txt"
    if not is_s3_path(s3_path):
        raise ValueError(f"{str(s3_path)} is not an s3 path.")

    chunks = [v.strip() for v in str(s3_path).replace("\\", "/").split("/") if len(v.strip()) > 0]

    bucket = chunks[1]
    path = Path("/".join(chunks[2:]))

    return bucket, path


def download_directory_from_s3(local_dir: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Downloads a directory to the local machine.
    :param local_dir: The directory to which to download.
    :param s3_key: The directory in S3 to download, without the bucket.
    :param s3_bucket: The bucket name to use.
    """
    _run_async(download_directory_from_s3_async(local_dir, s3_key, s3_bucket))


async def download_directory_from_s3_async(local_dir: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Downloads a directory to the local machine asynchronously.
    :param local_dir: The directory to download.
    :param s3_key: The directory in S3 to download, without the bucket.
    :param s3_bucket: The bucket name to use.
    """
    paths = await list_files_in_s3_directory_async(s3_key, s3_bucket)
    tasks: List[asyncio.Task[None]] = []
    for path in paths:
        local_path = local_dir / _trim_leading_slash_if_exists(Path(str(path).replace(str(s3_key), "")))
        tasks.append(asyncio.create_task(download_file_from_s3_async(local_path, path, s3_bucket)))

    _ = await asyncio.gather(*tasks)


def download_file_from_s3(local_path: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Downloads a file to local disk from S3.
    :param local_path: The path to which to download.
    :param s3_key: The S3 path from which to download, without the bucket.
    :param s3_bucket: The bucket name to use.
    """
    _run_async(download_file_from_s3_async(local_path, s3_key, s3_bucket))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def download_file_from_s3_async(local_path: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Downloads a file to local disk from S3 asynchronously.
    :param local_path: The path to which to download.
    :param s3_key: The S3 path from which to download, without the bucket.
    :param s3_bucket: The bucket name to use.
    """
    if not local_path.parent.exists():
        local_path.parent.mkdir(exist_ok=True, parents=True)

    client = get_async_s3_session().client("s3")
    logger.info(f"Downloading {s3_key} to {local_path} in bucket {s3_bucket}...")
    await asyncio.to_thread(client.download_file, s3_bucket, str(s3_key), str(local_path))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
def upload_file_to_s3(local_path: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Uploads a file from the local disk to S3.
    :param local_path: The local path to the file.
    :param s3_key: The S3 path for the file, without the bucket.
    :param s3_bucket: The name of the bucket to write to.
    """
    _run_async(upload_file_to_s3_async(local_path, s3_key, s3_bucket))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def upload_file_to_s3_async(local_path: Path, s3_key: Path, s3_bucket: str) -> None:
    """
    Uploads a file from local disk to S3 asynchronously.
    :param local_path: The local path to the file.
    :param s3_key: The S3 path for the file, without the bucket.
    :param s3_bucket: The name of the bucket to write to.
    """
    client = get_async_s3_session().client("s3")
    logger.info(f"Uploading {local_path} to {s3_key} in bucket {s3_bucket}...")
    await asyncio.to_thread(client.upload_file, str(local_path), s3_bucket, str(s3_key))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
def delete_file_from_s3(s3_key: Path, s3_bucket: str) -> None:
    """
    Deletes a single file from S3.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    """
    _run_async(delete_file_from_s3_async(s3_key, s3_bucket))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def delete_file_from_s3_async(s3_key: Path, s3_bucket: str) -> None:
    """
    Deletes a single file from S3 asynchronously.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    """
    client = get_async_s3_session().client("s3")
    await asyncio.to_thread(client.delete_object, Bucket=s3_bucket, Key=str(s3_key))


def read_text_file_contents_from_s3(s3_key: Path, s3_bucket: str) -> str:
    """
    Reads the entire contents of a text file from S3.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    :return: The contents of the file, decoded as a UTF-8 string.
    """
    return _run_async(read_text_file_contents_from_s3_async(s3_key, s3_bucket))


async def read_text_file_contents_from_s3_async(s3_key: Path, s3_bucket: str) -> str:
    """
    Reads the entire contents of a text file from S3 asynchronously.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    :return: The contents of the file, decoded as a UTF-8 string.
    """
    result_binary: bytes = await read_binary_file_contents_from_s3_async(s3_key, s3_bucket)
    return result_binary.decode("utf-8")


def read_binary_file_contents_from_s3(s3_key: Path, s3_bucket: str) -> bytes:
    """
    Reads the entire contents of a file from S3.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    :return: The contents of the file.
    """
    return _run_async(read_binary_file_contents_from_s3_async(s3_key, s3_bucket))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def read_binary_file_contents_from_s3_async(s3_key: Path, s3_bucket: str) -> bytes:
    """
    Reads the entire contents of a file from S3 asynchronously.
    :param s3_key: The path pointing to the file, without the bucket.
    :param s3_bucket: The name of the bucket.
    :return: The contents of the file.
    """
    def _download() -> bytes:
        with tempfile.NamedTemporaryFile() as fp:
            client = get_async_s3_session().client("s3")
            client.download_file(s3_bucket, str(s3_key), fp.name)
            with open(fp.name, "rb") as second_fp:
                return second_fp.read()

    return await asyncio.to_thread(_download)


@retry(_get_retryable_exceptions, backoff=2, tries=7, delay=0.5, jitter=(0.5, 3))
def check_s3_path_exists(s3_path: Optional[str]) -> bool:
    """
    Check whether the S3 path exists.
    If "None" is passed, then the return will be false, because a "None" path will never exist.
    :param s3_path: S3 path to check.
    :return: Whether the path exists or not.
    """
    if s3_path is None:
        return False

    return _run_async(check_s3_path_exists_async(s3_path))


async def check_s3_path_exists_async(s3_path: str) -> bool:
    """
    Check whether the S3 path exists.
    :param s3_path: S3 path to check.
    :return: Whether the path exists or not.
    """
    url = parse.urlparse(s3_path)
    client = get_async_s3_session().client("s3")
    response = await asyncio.to_thread(client.list_objects, Bucket=url.netloc, Prefix=url.path.lstrip("/"))
    return "Contents" in response


def check_s3_object_exists(s3_key: Path, s3_bucket: str) -> bool:
    """
    Checks if an object in S3 exists.
    Returns False if the path is to a directory.
    :param s3_key: The path to list, without the bucket.
    :param s3_bucket: The bucket to list.
    :return: True if the object exists, false otherwise.
    """
    return _run_async(check_s3_object_exists_async(s3_key, s3_bucket))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def check_s3_object_exists_async(s3_key: Path, s3_bucket: str) -> bool:
    """
    Checks if an object in S3 exists asynchronously.
    Returns False if the path is to a directory.
    :param s3_key: The path to list, without the bucket.
    :param s3_bucket: The bucket to list.
    :return: True if the object exists, false otherwise.
    """
    client = get_async_s3_session().client("s3")
    try:
        await asyncio.to_thread(client.head_object, Bucket=s3_bucket, Key=str(s3_key))
        return True
    except _get_lazy_attr("ClientError"):
        return False


@retry(_get_retryable_exceptions, backoff=2, tries=7, delay=0.5, jitter=(0.5, 3))
def expand_s3_dir(
    s3_path: str,
    client: Optional[boto3.client] = None,
    filter_suffix: str = "",
) -> List[str]:
    """
    Expand S3 path dir to a list of S3 path files.
    :param s3_path: S3 path dir to expand.
    :param client: Boto3 client to use, if None create a new one.
    :param filter_suffix: Optional suffix to filter S3 filenames with.
    :return: List of S3 filenames discovered.
    """
    logger.warning("Function expand_s3_dir will soon be removed in favor of list_files_in_s3_directory")

    client = get_s3_client() if client is None else client

    url = parse.urlparse(s3_path)

    paginator = client.get_paginator("list_objects_v2")

    page_iterator = paginator.paginate(Bucket=url.netloc, Prefix=url.path.lstrip("/"))
    filenames = [str(content["Key"]) for page in page_iterator for content in page["Contents"]]
    filenames = [f"s3://{url.netloc}/{path}" for path in filenames if path.endswith(filter_suffix)]

    return filenames


def list_files_in_s3_directory(s3_key: Path, s3_bucket: str, filter_suffix: str = "") -> List[Path]:
    """
    Lists the files available in a particular S3 directory.
    :param s3_key: The path to list, without the bucket.
    :param s3_bucket: The bucket to list.
    :param filter_suffix: Optional suffix to filter S3 filenames with.
    :return: The s3 keys of files in the folder.
    """
    return _run_async(list_files_in_s3_directory_async(s3_key, s3_bucket, filter_suffix))


@retry(_get_retryable_exceptions, backoff=1, tries=3, delay=0.5)
async def list_files_in_s3_directory_async(s3_key: Path, s3_bucket: str, filter_suffix: str = "") -> List[Path]:
    """
    Lists the files available in a particular S3 directory asynchronously.
    :param s3_key: The path to list, without the bucket.
    :param s3_bucket: The bucket to list.
    :param filter_suffix: Optional suffix to filter S3 filenames with.
    :return: The s3 keys of files in the folder.
    """
    def _list() -> List[Path]:
        client = get_async_s3_session().client("s3")
        paginator = client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=s3_bucket, Prefix=str(s3_key))
        filepaths: List[Path] = []
        for page in page_iterator:
            if "Contents" not in page:
                continue
            for content in page["Contents"]:
                filename = str(content["Key"])
                if filename.endswith(filter_suffix):
                    filepaths.append(Path(filename))
        return filepaths

    return await asyncio.to_thread(_list)


def get_cache_metadata_paths(
    s3_key: Path,
    s3_bucket: str,
    metadata_folder: str = "metadata",
    filter_suffix: str = "csv",
) -> List[str]:
    """
    Find metadata file paths in S3 cache path provided.
    :param s3_key: The path of cache outputs.
    :param s3_bucket: The bucket of cache outputs.
    :param metadata_folder: Metadata folder name.
    :param filter_suffix: Optional suffix to filter S3 filenames with.
    :return: List of S3 filenames discovered.
    """
    return _run_async(get_cache_metadata_paths_async(s3_key, s3_bucket, metadata_folder, filter_suffix))


@retry(_get_retryable_exceptions, backoff=2, tries=7, delay=0.5, jitter=(0.5, 3))
async def get_cache_metadata_paths_async(
    s3_key: Path,
    s3_bucket: str,
    metadata_folder: str = "metadata",
    filter_suffix: str = "csv",
) -> List[str]:
    """
    Find metadata file paths in S3 cache path provided asynchronously.
    :param s3_key: The path of cache outputs.
    :param s3_bucket: The bucket of cache outputs.
    :param metadata_folder: Metadata folder name.
    :param filter_suffix: Optional suffix to filter S3 filenames with.
    :return: List of S3 filenames discovered.
    """
    s3_paths: List[str] = []
    try:
        filepaths = await list_files_in_s3_directory_async(s3_key / metadata_folder, s3_bucket, filter_suffix)
        s3_paths = [f"s3://{s3_bucket}/{str(path)}" for path in filepaths]
    except KeyError as err:
        logger.info(
            "Error: %s. No metadata found in directory provided! Please ensure cache contains metadata and directory provided is correct.",
            err,
        )

    return s3_paths
