"""
Contains the :class:`base class <tinydb.storages.Storage>` for storages and
implementations.
"""

import io
import json
import os
import tempfile
import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional

from .locking import DatabaseLock

__all__ = ('Storage', 'JSONStorage', 'MemoryStorage')


def touch(path: str, create_dirs: bool):
    """
    Create a file if it doesn't exist yet.

    :param path: The file to create.
    :param create_dirs: Whether to create all missing parent directories.
    """
    if create_dirs:
        base_dir = os.path.dirname(path)

        # Check if we need to create missing parent directories
        if not os.path.exists(base_dir):
            os.makedirs(base_dir)

    # Create the file by opening it in 'a' mode which creates the file if it
    # does not exist yet but does not modify its contents
    with open(path, 'a'):
        pass


class Storage(ABC):
    """
    The abstract base class for all Storages.

    A Storage (de)serializes the current state of the database and stores it in
    some place (memory, file on disk, ...).
    """

    # Using ABCMeta as metaclass allows instantiating only storages that have
    # implemented read and write

    @abstractmethod
    def read(self) -> Optional[dict[str, dict[str, Any]]]:
        """
        Read the current state.

        Any kind of deserialization should go here.

        Return ``None`` here to indicate that the storage is empty.
        """

        raise NotImplementedError('To be overridden!')

    @abstractmethod
    def write(self, data: dict[str, dict[str, Any]]) -> None:
        """
        Write the current state of the database to the storage.

        Any kind of serialization should go here.

        :param data: The current state of the database.
        """

        raise NotImplementedError('To be overridden!')

    def close(self) -> None:
        """
        Optional: Close open file handles, etc.
        """

        pass


class JSONStorage(Storage):
    """
    Store the data in a JSON file.
    """

    def __init__(
        self,
        path: str,
        create_dirs=False,
        encoding=None,
        access_mode='r+',
        locking=False,
        **kwargs
    ):
        """
        Create a new instance.

        Also creates the storage file, if it doesn't exist and the access mode
        is appropriate for writing.

        **Note:** Using an access mode other than `r` or `r+` will probably
        lead to data loss or data corruption!

        **Note:** **Never** pass untrusted or user-controlled code as ``kwargs``
        members like ``cls`` or ``default`` will be called on every write
        operation.

        :param path: Where to store the JSON data.
        :param access_mode: mode in which the file is opened (r, r+)
        :type access_mode: str
        """

        super().__init__()

        self._mode = access_mode
        self._path = path
        self._encoding = encoding
        self._locking = locking
        self.kwargs = kwargs

        if access_mode not in ('r', 'rb', 'r+', 'rb+'):
            warnings.warn(
                'Using an `access_mode` other than \'r\', \'rb\', \'r+\' '
                'or \'rb+\' can cause data loss or corruption'
            )

        # Create the file if it doesn't exist and the access mode
        # is not read-only.
        if any([character in self._mode for character in ('+', 'w', 'a')]):
            touch(path, create_dirs=create_dirs)

        # The lock used by TinyDB's tables. None means locking is off,
        # so there's zero overhead for the default case.
        self.lock: Optional[DatabaseLock] = (
            DatabaseLock(path + '.lock') if locking else None
        )

        self._handle: Any
        if locking:
            # No persistent handle in locking mode — see read()/write() below.
            self._handle = None
        else:
            # Open the file for reading/writing (original behaviour)
            self._handle = open(path, mode=self._mode, encoding=encoding)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
        if self.lock is not None:
            self.lock.close()

    def read(self) -> Optional[dict[str, dict[str, Any]]]:
        if self._locking:
            # Always re-read from disk so we see other processes' writes.
            if not os.path.exists(self._path):
                return None

            with open(self._path, mode='r', encoding=self._encoding) as handle:
                handle.seek(0, os.SEEK_END)
                if not handle.tell():
                    return None    # empty file
                handle.seek(0)
                return json.load(handle)
 
        self._handle.seek(0, os.SEEK_END)
        size = self._handle.tell()

        if not size:
            # File is empty, so we return ``None`` so TinyDB can properly
            # initialize the database
            return None
        else:
            # Return the cursor to the beginning of the file
            self._handle.seek(0)

            # Load the JSON contents of the file
            return json.load(self._handle)

    def write(self, data: dict[str, dict[str, Any]]):
        serialized = json.dumps(data, **self.kwargs)

        if self._locking:
            self._write_atomic(serialized)
            return

        # --- original code below, unchanged ---
        self._handle.seek(0)
        try:
            self._handle.write(serialized)
        except io.UnsupportedOperation:
            raise IOError('Cannot write to the database. Access mode is "{0}"'.format(self._mode))
        self._handle.flush()
        os.fsync(self._handle.fileno())

        self._handle.truncate()

    def _write_atomic(self, serialized: str) -> None:
        # Write to a temp file in the SAME directory (so the rename stays
        # on one filesystem, which is required for it to be atomic).
        directory = os.path.dirname(os.path.abspath(self._path))
        fd, tmp_path = tempfile.mkstemp(
            dir=directory, prefix='.tinydb-', suffix='.tmp'
        )

        try:
            with os.fdopen(fd, 'w', encoding=self._encoding) as tmp_handle:
                tmp_handle.write(serialized)
                tmp_handle.flush()
                os.fsync(tmp_handle.fileno())

            # Atomic swap on both POSIX and Windows.
            os.replace(tmp_path, self._path)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise


class MemoryStorage(Storage):
    """
    Store the data as JSON in memory.
    """

    def __init__(self, locking=False):
        """
        Create a new instance.

        :param locking: Opt in to serializing write operations across
            threads sharing this storage instance. Since in-memory data is
            never shared between processes, only a thread lock is used.
            Defaults to ``False``.
        :type locking: bool
        """

        super().__init__()
        self.memory = None

        # No separate processes share in-memory data, so a thread-only
        # lock (no lock file, path=None) is enough here.
        self.lock: Optional[DatabaseLock] = (
            DatabaseLock(None) if locking else None
        )

    def read(self) -> Optional[dict[str, dict[str, Any]]]:
        return self.memory

    def write(self, data: dict[str, dict[str, Any]]):
        self.memory = data
