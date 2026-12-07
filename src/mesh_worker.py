"""Run CPU-heavy mesh steps in a child process to keep the server alive."""

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import TypeVar

T = TypeVar("T")
CRASH_MESSAGE = (
    "Процесс обработки сетки завершился аварийно, вероятно из-за нехватки оперативной памяти. "
    "Закройте другие программы, отключите «Замкнутое тело для печати» или задайте меньшее число граней."
)


class MeshWorkerError(RuntimeError):
    pass


def isolated(function: Callable[..., T], *args, **kwargs) -> T:
    # Spawn matches Windows and avoids forking a process that holds CUDA state.
    # A fresh child also returns all of its memory to the system when it exits.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        try:
            return pool.submit(function, *args, **kwargs).result()
        except (BrokenProcessPool, MemoryError) as exc:
            raise MeshWorkerError(CRASH_MESSAGE) from exc
