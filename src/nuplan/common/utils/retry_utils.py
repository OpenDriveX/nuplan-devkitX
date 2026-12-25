"""Stdlib retry decorator replacing the deprecated third-party ``retry`` package."""

from __future__ import annotations

import asyncio
import inspect
import random
import time
from functools import wraps
from typing import Any, Callable, Optional, Tuple, Type, Union


def retry(
    exceptions: Union[
        Type[BaseException],
        Tuple[Type[BaseException], ...],
        Callable[[], Union[Type[BaseException], Tuple[Type[BaseException], ...]]],
    ] = Exception,
    tries: int = -1,
    delay: float = 0.0,
    max_delay: Optional[float] = None,
    backoff: float = 1.0,
    jitter: Union[float, Tuple[float, float]] = 0.0,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Retry sync or async callables on specified exceptions with optional backoff and jitter."""

    def _resolve_exceptions() -> Union[Type[BaseException], Tuple[Type[BaseException], ...]]:
        if callable(exceptions) and not isinstance(exceptions, type):
            return exceptions()
        return exceptions

    def _next_delay(cur: float) -> float:
        nxt = cur * float(backoff)
        if isinstance(jitter, tuple):
            nxt += random.uniform(float(jitter[0]), float(jitter[1]))
        elif jitter:
            nxt += float(jitter)
        if max_delay is not None:
            nxt = min(nxt, float(max_delay))
        return max(0.0, nxt)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):

            @wraps(fn)
            async def _async_wrapped(*args: Any, **kwargs: Any) -> Any:
                remaining = tries
                cur_delay = float(delay)
                exc_types = _resolve_exceptions()
                while True:
                    try:
                        return await fn(*args, **kwargs)
                    except exc_types:
                        if remaining == 1:
                            raise
                        if remaining > 0:
                            remaining -= 1
                        if cur_delay > 0.0:
                            await asyncio.sleep(cur_delay)
                        cur_delay = _next_delay(cur_delay)

            return _async_wrapped

        @wraps(fn)
        def _sync_wrapped(*args: Any, **kwargs: Any) -> Any:
            remaining = tries
            cur_delay = float(delay)
            exc_types = _resolve_exceptions()
            while True:
                try:
                    return fn(*args, **kwargs)
                except exc_types:
                    if remaining == 1:
                        raise
                    if remaining > 0:
                        remaining -= 1
                    if cur_delay > 0.0:
                        time.sleep(cur_delay)
                    cur_delay = _next_delay(cur_delay)

        return _sync_wrapped

    return _decorator
