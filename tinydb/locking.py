"""
Cross-thread and cross-process locking primitives used by TinyDB's optional
concurrency support (locking=True).
"""

import os
import sys
import threading
from typing import Optional

if sys.platform == 'win32':
    import msvcrt
else:
    import fcntl


class DatabaseLock:

    def __init__(self, lock_path: Optional[str]):
        # lock_path is None for MemoryStorage: there's nothing to share
        # across processes, so we only need the thread lock.
        self._lock_path = lock_path
        self._thread_lock = threading.RLock()
        self._depth = 0          # how many times *this* lock is nested
        self._fd: Optional[int] = None

    def __enter__(self) -> bool:
        self._thread_lock.acquire()
        self._depth += 1
        outermost = self._depth == 1

        if outermost and self._lock_path is not None:
            self._acquire_file_lock()

        return outermost

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._depth -= 1
        if self._depth == 0 and self._lock_path is not None:
            self._release_file_lock()
        self._thread_lock.release()

    def _acquire_file_lock(self) -> None:
        # Open (or create) the lock file. We never write TinyDB data into
        # it — it exists purely as something the OS can put a lock on.
        assert self._lock_path is not None
        self._fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        if sys.platform == 'win32':
            self._msvcrt_lock()
        else:
            fcntl.flock(self._fd, fcntl.LOCK_EX)   # blocks until available

    def _release_file_lock(self) -> None:
        assert self._fd is not None
        if sys.platform == 'win32':
            self._msvcrt_unlock()
        else:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        self._fd = None

    def _msvcrt_lock(self) -> None:  # pragma: no cover - Windows only
        assert self._fd is not None
        os.lseek(self._fd, 0, os.SEEK_SET)
        while True:
            try:
                # LK_LOCK blocks ~10s then raises; loop so we keep waiting.
                msvcrt.locking(  # type: ignore[name-defined]
                    self._fd, msvcrt.LK_LOCK, 1  # type: ignore[name-defined]
                )
                return
            except OSError:
                continue

    def _msvcrt_unlock(self) -> None:  # pragma: no cover - Windows only
        assert self._fd is not None
        os.lseek(self._fd, 0, os.SEEK_SET)
        msvcrt.locking(  # type: ignore[name-defined]
            self._fd, msvcrt.LK_UNLCK, 1  # type: ignore[name-defined]
        )

    def close(self) -> None:
        """Release everything if the DB is closed mid-lock (safety net)."""
        if self._fd is not None:
            self._release_file_lock()
