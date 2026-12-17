from typing import Any, Callable, List, Optional, Union

import numpy as np

from nuplan._fast.hardware import compute_conservative_workers
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerPool


def chunk_list(input_list: List[Any], num_chunks: Optional[Union[int, str]] = None) -> List[List[Any]]:
    """
    Chunks a list to equal sized lists. The size of the last list might be truncated.
    :param input_list: List to be chunked.
    :param num_chunks: Number of chunks; None or 'auto' selects the hardware-adaptive conservative ceiling.
    :return: List of equal sized lists.
    """
    resolved_chunks = compute_conservative_workers(num_chunks)
    chunks = np.array_split(input_list, resolved_chunks)  # type: ignore
    return [chunk.tolist() for chunk in chunks if len(chunk) != 0]


def worker_map(worker: WorkerPool, fn: Callable[..., List[Any]], input_objects: List[Any]) -> List[Any]:
    """
    Map a list of objects through a worker.
    :param worker: Worker pool to use for parallelization.
    :param fn: Function to use when mapping.
    :param input_objects: List of objects to map.
    :return: List of mapped objects.
    """
    if worker.number_of_threads == 0:
        return fn(input_objects)

    object_chunks = chunk_list(input_objects, worker.number_of_threads)
    scattered_objects = worker.map(Task(fn=fn), object_chunks)
    output_objects = [result for results in scattered_objects for result in results]

    return output_objects
