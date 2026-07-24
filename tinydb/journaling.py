"""
This module implements journaling for TinyDB: an append-only, crash-safe
write-ahead log that records every document change as it happens.

On top of the raw log it provides a set of tools that operate purely on the
journal file:

* :class:`JournalingMiddleware` transparently records ``insert``/``update``/
  ``remove`` operations while forwarding reads and writes to the wrapped
  storage.
* :func:`replay` / :func:`replay_state` reconstruct the database state (up to
  an optional checkpoint) from the log.
* :func:`log` / :func:`format_log_entry` inspect the recorded history.
* :func:`backup` / :func:`restore` / :func:`restore_backup` create and apply
  incremental backups.
* :func:`recover_journal` repairs a journal after an interrupted write.
* :func:`compact` archives old entries to keep the live journal small.

Each journal entry is a single JSON object stored on its own line (JSON
Lines). Entries are flushed and ``fsync``-ed on write, so at most the last,
partially written entry can be lost on a crash -- and :func:`recover_journal`
truncates that remainder back to the last valid entry.
"""

import copy
import json
import os
import time
import zipfile
from typing import Any, Final, Optional, Union

from tinydb.middlewares import Middleware
from tinydb.database import TinyDB
from tinydb.storages import MemoryStorage

__all__ = (
    'JournalingMiddleware',
    'JournalWriter',
    'read_journal_entries',
    'recover_journal',
    'replay',
    'replay_state',
    'log',
    'format_log_entry',
    'backup',
    'restore',
    'restore_backup',
    'compact',
)

#: A single journal entry, deserialized from one JSON Lines record.
JournalEntry = dict[str, Any]

#: The raw storage shape shared with :class:`~tinydb.storages.Storage`:
#: ``{table_name: {doc_id_str: {field: value, ...}, ...}, ...}``.
State = dict[str, dict[str, Any]]

#: A single document-level change produced by :func:`_diff_states`, shaped as
#: ``(table, op, doc_id, value, diff)``.
Change = tuple[str, str, str, Optional[dict], Optional[dict]]

# Sentinel marking a field that is absent from a document. It is only ever
# used for identity comparisons and is never serialized to JSON.
_MISSING: Final = object()


def read_journal_entries(journal_path: str) -> list[JournalEntry]:
    """
    Read all valid entries from a journal file.

    The journal may be a plain JSON Lines file or a ``.zip`` archive produced
    by :func:`compact` (in which case the entries are read from the contained
    ``journal.jsonl``). A missing file is treated as an empty journal.

    Reading stops at the first line that fails to parse: because entries are
    strictly ordered, anything after a corrupted line cannot be trusted.

    :param journal_path: Path to the journal file or archive.
    :return: The parsed entries in the order they appear in the file.
    """
    if not os.path.exists(journal_path):
        return []

    if zipfile.is_zipfile(journal_path):
        with zipfile.ZipFile(journal_path) as zf:
            content = zf.read('journal.jsonl').decode('utf-8')
        lines = content.splitlines()
    else:
        with open(journal_path, encoding='utf-8') as fh:
            lines = fh.readlines()

    entries: list[JournalEntry] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return entries


def _scan_journal(journal_path: str) -> tuple[list[JournalEntry], int, bool]:
    """
    Scan a journal byte-for-byte to find the extent of its valid content.

    Unlike :func:`read_journal_entries` this works on the raw bytes so it can
    tell exactly how many bytes belong to complete, parseable entries and
    whether the final entry is missing its terminating newline.

    :param journal_path: Path to the journal file.
    :return: A ``(entries, valid_length, needs_newline)`` tuple where
        ``valid_length`` is the number of leading bytes that are safe to keep
        and ``needs_newline`` indicates that the last valid entry lacks a
        trailing newline.
    """
    if not os.path.exists(journal_path):
        return [], 0, False

    with open(journal_path, 'rb') as fh:
        raw = fh.read()

    entries: list[JournalEntry] = []
    valid_length = 0
    needs_newline = False
    offset = 0

    for raw_line in raw.splitlines(keepends=True):
        stripped = raw_line.rstrip(b'\n').strip()
        ends_with_newline = raw_line.endswith(b'\n')

        # Blank lines carry no data but their bytes are still valid to keep.
        if not stripped:
            offset += len(raw_line)
            if ends_with_newline:
                valid_length = offset
            continue

        try:
            entry = json.loads(stripped.decode('utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # A partially written trailing entry: stop and let the caller
            # truncate everything from here on.
            break

        entries.append(entry)
        offset += len(raw_line)
        valid_length = offset

        if not ends_with_newline:
            # Valid JSON that was flushed before its delimiter byte. Keep it,
            # but flag that the newline must be added back.
            needs_newline = True
            break

    return entries, valid_length, needs_newline


def _recovery_report(repaired: bool, valid_entry_count: int,
                     truncated_bytes: int) -> dict[str, Any]:
    """Build the result mapping returned by :func:`recover_journal`."""
    return {
        'repaired': repaired,
        'valid_entry_count': valid_entry_count,
        'truncated_bytes': truncated_bytes,
    }


def recover_journal(journal_path: str) -> dict[str, Any]:
    """
    Repair a journal left in an inconsistent state by an interrupted write.

    Two kinds of damage are handled: trailing garbage from a half-written
    entry (truncated back to the last valid entry) and a final valid entry
    that is missing its terminating newline (the newline is appended). After
    this call the journal is safe to append to again.

    :param journal_path: Path to the journal file. A missing file is a no-op.
    :return: A report mapping with the keys ``repaired`` (whether any change
        was made), ``valid_entry_count`` and ``truncated_bytes``.
    """
    if not os.path.exists(journal_path):
        return _recovery_report(repaired=False, valid_entry_count=0,
                                truncated_bytes=0)

    actual_size = os.path.getsize(journal_path)
    entries, valid_length, needs_newline = _scan_journal(journal_path)

    truncated_bytes = actual_size - valid_length
    repaired = truncated_bytes > 0 or needs_newline

    if truncated_bytes > 0:
        os.truncate(journal_path, valid_length)

    if needs_newline:
        with open(journal_path, 'ab') as fh:
            fh.write(b'\n')
            fh.flush()
            os.fsync(fh.fileno())

    return _recovery_report(
        repaired=repaired,
        valid_entry_count=len(entries),
        truncated_bytes=truncated_bytes,
    )


class JournalWriter:
    """
    Owns the on-disk, append-only journal file.

    Every entry is flushed and ``fsync``-ed immediately after writing so a
    crash can lose at most the final, partially written entry. On construction
    the writer recovers any such remainder (see :func:`recover_journal`) and
    resumes the sequence and write-id counters from the existing entries so a
    reopened journal continues seamlessly.
    """

    def __init__(self, journal_path: str) -> None:
        """
        Open (creating if necessary) and prepare a journal for appending.

        :param journal_path: Path to the journal file.
        """
        self.journal_path = journal_path

        # Repair a possibly interrupted last write before touching the file.
        self.last_recovery = recover_journal(journal_path)

        # Append mode creates the file if it does not exist yet.
        self._handle = open(journal_path, mode='a', encoding='utf-8')

        # Resume the counters from the entries already on disk so a reopened
        # journal keeps producing strictly increasing sequence numbers.
        existing = read_journal_entries(journal_path)
        self._seq = max((e['seq'] for e in existing), default=0)

        # Checkpoint entries carry no write_id, so they are excluded here.
        self._write_id = max(
            (e['write_id'] for e in existing if e.get('write_id') is not None),
            default=0,
        )
        self._checkpoint_names = {
            e['name'] for e in existing if e['op'] == 'checkpoint'
        }

    def checkpoint(self, name: str) -> JournalEntry:
        """
        Record a named checkpoint at the current position in the journal.

        Checkpoints are markers only; they do not change the database state
        but let :func:`replay`, :func:`log`, :func:`backup` and :func:`compact`
        refer to a point in history by name.

        :param name: A non-empty, journal-unique checkpoint name.
        :return: The checkpoint entry that was written.
        :raises ValueError: If ``name`` is empty or already used.
        """
        if not isinstance(name, str) or not name:
            raise ValueError('Checkpoint name must be a non-empty string')

        if name in self._checkpoint_names:
            raise ValueError(f'Checkpoint {name!r} already exists')

        self._seq += 1

        entry: JournalEntry = {
            'seq': self._seq,
            'write_id': None,  # not part of any document write batch
            'timestamp': time.time(),
            'op': 'checkpoint',
            'name': name,
        }

        self._write_entry(entry)
        self._checkpoint_names.add(name)

        return entry

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """
        List every checkpoint recorded in the journal, in sequence order.

        :return: One ``{'name', 'seq', 'timestamp'}`` mapping per checkpoint.
        """
        entries = read_journal_entries(self.journal_path)
        return [
            {'name': e['name'], 'seq': e['seq'], 'timestamp': e['timestamp']}
            for e in entries if e['op'] == 'checkpoint'
        ]

    def begin_write(self) -> int:
        """
        Start a new write batch and return its write id.

        Call this once before persisting the individual document changes of a
        single storage write. Every :meth:`append` in that batch then shares
        the returned ``write_id`` while still receiving its own sequence
        number, which lets a multi-document operation be recognised as one
        atomic write during replay.

        :return: The write id for the batch that is about to be appended.
        """
        self._write_id += 1
        return self._write_id

    def append(self, table: str, op: str, doc_id: Any,
               value: Optional[dict] = None,
               diff: Optional[dict] = None) -> None:
        """
        Append a single document change to the journal.

        :param table: Name of the table the document belongs to.
        :param op: The operation, one of ``'insert'``, ``'update'`` or
            ``'remove'``.
        :param doc_id: The document's id (stored as a string).
        :param value: The full document, carried by ``insert`` and ``remove``.
        :param diff: The field-level diff, carried by ``update``.
        """
        self._seq += 1

        entry: JournalEntry = {
            'seq': self._seq,
            'write_id': self._write_id,
            'timestamp': time.time(),
            'table': table,
            'op': op,
            'doc_id': str(doc_id),
        }

        if value is not None:
            entry['value'] = value
        if diff is not None:
            entry['diff'] = diff

        self._write_entry(entry)

    def _write_entry(self, entry: JournalEntry) -> None:
        """Serialize one entry and durably flush it to disk."""
        self._handle.write(json.dumps(entry) + '\n')

        # Flush the Python and OS buffers so the entry survives a crash.
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        """Close the underlying journal file handle."""
        self._handle.close()


def _diff_documents(old_doc: Optional[dict],
                    new_doc: Optional[dict]) -> dict[str, dict[str, Any]]:
    """
    Compute the field-level diff between two versions of one document.

    :param old_doc: The document's previous fields (``None`` counts as empty).
    :param new_doc: The document's new fields (``None`` counts as empty).
    :return: A mapping ``{field: {'status', 'old', 'new'}}`` where ``status``
        is ``'added'``, ``'removed'`` or ``'changed'``. Unchanged fields are
        omitted.
    """
    diff: dict[str, dict[str, Any]] = {}

    old_doc = old_doc or {}
    new_doc = new_doc or {}

    for field in set(old_doc.keys()) | set(new_doc.keys()):
        old_value = old_doc.get(field, _MISSING)
        new_value = new_doc.get(field, _MISSING)

        if old_value is _MISSING:
            diff[field] = {'status': 'added', 'old': None, 'new': new_value}
        elif new_value is _MISSING:
            diff[field] = {'status': 'removed', 'old': old_value, 'new': None}
        elif old_value != new_value:
            diff[field] = {'status': 'changed', 'old': old_value,
                           'new': new_value}
        # old_value == new_value: the field is unchanged, so skip it.

    return diff


def _diff_states(old_state: Optional[State],
                 new_state: Optional[State]) -> list[Change]:
    """
    Compute the document-level changes between two full database states.

    Both states use the raw storage shape (see :data:`State`). Tables are
    processed in sorted order so the resulting change list is deterministic.

    :param old_state: The previously journaled state (``None`` is empty).
    :param new_state: The state about to be written (``None`` counts as empty).
    :return: A list of :data:`Change` tuples: ``insert`` and ``remove`` carry
        the full document as ``value``, ``update`` carries a field-level
        ``diff``.
    """
    old_state = old_state or {}
    new_state = new_state or {}

    changes: list[Change] = []

    for table in sorted(set(old_state.keys()) | set(new_state.keys())):
        old_docs = old_state.get(table, {})
        new_docs = new_state.get(table, {})

        for doc_id, new_doc in new_docs.items():
            if doc_id not in old_docs:
                changes.append((table, 'insert', doc_id, new_doc, None))
            elif old_docs[doc_id] != new_doc:
                diff = _diff_documents(old_docs[doc_id], new_doc)
                changes.append((table, 'update', doc_id, None, diff))

        for doc_id, old_doc in old_docs.items():
            if doc_id not in new_docs:
                changes.append((table, 'remove', doc_id, old_doc, None))

    return changes


class JournalingMiddleware(Middleware):
    """
    A middleware that records every document change in an append-only journal.

    It wraps a storage class just like any other
    :class:`~tinydb.middlewares.Middleware` and forwards all reads and writes
    to it. On each write it diffs the new state against the last known state
    and appends the resulting ``insert``/``update``/``remove`` entries to the
    journal *before* the storage is updated, so the journal never lags behind
    the data on disk.

    Usage::

        from tinydb import TinyDB
        from tinydb.storages import JSONStorage
        from tinydb.journaling import JournalingMiddleware

        db = TinyDB('db.json',
                    storage=JournalingMiddleware(JSONStorage, 'db.journal'))
    """

    def __init__(self, storage_cls, journal_path: str) -> None:
        """
        :param storage_cls: The storage class to wrap.
        :param journal_path: Path to the journal file to append changes to.
        """
        super().__init__(storage_cls)
        self.journal_path = journal_path
        self._writer = JournalWriter(journal_path)

        # Cached snapshot of the last full DB state, used to diff the next
        # write. Loaded lazily so opening the database stays cheap.
        self._last_state: Optional[State] = None
        self._last_state_loaded = False

    def _load_last_state(self) -> Optional[State]:
        """Return the cached last state, reading from storage on first use."""
        if not self._last_state_loaded:
            raw = self.storage.read()
            self._last_state = copy.deepcopy(raw) if raw is not None else None
            self._last_state_loaded = True
        return self._last_state

    def read(self) -> Optional[State]:
        data = self.storage.read()

        # Deep-copy the snapshot: some storages (e.g. MemoryStorage) return the
        # same dict object every call and TinyDB mutates nested documents in
        # place, which would otherwise silently corrupt the diff baseline.
        self._last_state = copy.deepcopy(data) if data is not None else None
        self._last_state_loaded = True
        return data

    def write(self, data: State) -> None:
        old_state = self._load_last_state()
        changes = _diff_states(old_state, data)

        # Journal first, then update the storage, so the log can never be
        # missing a change that already reached the data file.
        if changes:
            self._writer.begin_write()
            for table, op, doc_id, value, diff in changes:
                self._writer.append(table, op, doc_id, value=value, diff=diff)

        self.storage.write(data)

        self._last_state = copy.deepcopy(data) if data is not None else None
        self._last_state_loaded = True

    def checkpoint(self, name: str) -> JournalEntry:
        """Record a named checkpoint. See :meth:`JournalWriter.checkpoint`."""
        return self._writer.checkpoint(name)

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """List recorded checkpoints (see :class:`JournalWriter`)."""
        return self._writer.list_checkpoints()

    @property
    def last_recovery(self) -> dict[str, Any]:
        """The recovery report produced when the journal was opened."""
        return self._writer.last_recovery

    def close(self) -> None:
        # Close both resources: the journal writer and the wrapped storage.
        self._writer.close()
        self.storage.close()


def _apply_entry(state: State, entry: JournalEntry) -> None:
    """
    Apply a single journal entry to a mutable state in place.

    :param state: The state being reconstructed; mutated in place.
    :param entry: The journal entry to apply.
    :raises ValueError: If the entry has an unknown ``op``.
    """
    op = entry['op']

    if op == 'checkpoint':
        # A marker only; it does not change the state.
        return

    table = entry['table']
    doc_id = entry['doc_id']

    if table not in state:
        state[table] = {}

    if op == 'insert':
        state[table][doc_id] = entry['value']

    elif op == 'update':
        doc = state[table].setdefault(doc_id, {})
        for field, change in entry['diff'].items():
            if change['status'] == 'removed':
                doc.pop(field, None)
            else:
                doc[field] = change['new']

    elif op == 'remove':
        state[table].pop(doc_id, None)

    else:
        raise ValueError(f'Unknown journal op: {op!r}')


def replay_state(journal_path: str, to_checkpoint: Optional[str] = None,
                 initial_state: Optional[State] = None) -> State:
    """
    Reconstruct the raw database state by replaying a journal.

    Entries are applied in sequence order on top of ``initial_state``, which
    makes this the building block for both full replays and incremental
    backup restores.

    :param journal_path: Path to the journal file or archive.
    :param to_checkpoint: If given, stop replaying after this checkpoint
        instead of at the end of the journal.
    :param initial_state: A base state to apply the entries on top of. It is
        copied, not mutated. Defaults to an empty database.
    :return: The reconstructed state in raw storage shape.
    :raises ValueError: If ``to_checkpoint`` is not found in the journal.
    """
    entries = read_journal_entries(journal_path)
    entries.sort(key=lambda e: e['seq'])

    target_seq: Optional[int] = None
    if to_checkpoint is not None:
        matching = [
            e for e in entries
            if e['op'] == 'checkpoint' and e['name'] == to_checkpoint
        ]
        if not matching:
            raise ValueError(
                f'No checkpoint named {to_checkpoint!r} found in journal'
            )
        target_seq = matching[-1]['seq']

    state: State = copy.deepcopy(initial_state) if initial_state else {}
    for entry in entries:
        if target_seq is not None and entry['seq'] > target_seq:
            break
        _apply_entry(state, entry)

    return state


def replay(journal_path: str, to_checkpoint: Optional[str] = None) -> TinyDB:
    """
    Reconstruct a queryable in-memory database from a journal.

    This is a convenience wrapper around :func:`replay_state` that loads the
    reconstructed state into a fresh :class:`~tinydb.database.TinyDB` backed by
    :class:`~tinydb.storages.MemoryStorage`.

    :param journal_path: Path to the journal file or archive.
    :param to_checkpoint: If given, reconstruct the state as of this
        checkpoint instead of the latest entry.
    :return: A new in-memory ``TinyDB`` holding the reconstructed state.
    :raises ValueError: If ``to_checkpoint`` is not found in the journal.
    """
    state = replay_state(journal_path, to_checkpoint=to_checkpoint)

    db = TinyDB(storage=MemoryStorage)
    db.storage.write(state)
    return db


# Sentinel default for log()'s ``since_checkpoint`` parameter, distinguishing
# "use the last checkpoint automatically" from an explicit ``None`` ("ignore
# checkpoints, show everything").
class _Auto:
    def __repr__(self) -> str:
        return '<AUTO>'


_AUTO: Final = _Auto()


def log(journal_path: str,
        since_checkpoint: Union[str, None, _Auto] = _AUTO
        ) -> list[JournalEntry]:
    """
    Return the journal entries recorded after a checkpoint boundary.

    :param journal_path: Path to the journal file or archive.
    :param since_checkpoint: Controls where the returned slice starts:

        * left at its default -- start after the most recent checkpoint (or at
          the beginning if there are none);
        * a checkpoint name -- start after that specific checkpoint;
        * ``None`` -- ignore checkpoints entirely and return every entry.

    :return: The matching entries in sequence order. Checkpoint markers after
        the boundary are included.
    :raises ValueError: If a named checkpoint is not found in the journal.
    """
    entries = read_journal_entries(journal_path)
    entries.sort(key=lambda e: e['seq'])

    boundary_seq = 0

    if isinstance(since_checkpoint, _Auto):
        checkpoints = [e for e in entries if e['op'] == 'checkpoint']
        if checkpoints:
            boundary_seq = max(e['seq'] for e in checkpoints)

    elif since_checkpoint is not None:
        matching = [
            e for e in entries
            if e['op'] == 'checkpoint' and e['name'] == since_checkpoint
        ]
        if not matching:
            raise ValueError(
                f'No checkpoint named {since_checkpoint!r} found in journal'
            )
        boundary_seq = matching[-1]['seq']

    return [e for e in entries if e['seq'] > boundary_seq]


def format_log_entry(entry: JournalEntry) -> str:
    """
    Render a single journal entry as a human-readable one-line summary.

    :param entry: The journal entry to format.
    :return: A readable description of the entry.
    :raises ValueError: If the entry has an unknown ``op``.
    """
    op = entry['op']

    if op == 'checkpoint':
        return f"checkpoint {entry['name']!r}"

    table = entry['table']
    doc_id = entry['doc_id']

    if op == 'insert':
        return f"[{table}] insert doc {doc_id}: {entry['value']!r}"

    if op == 'remove':
        return f"[{table}] remove doc {doc_id}: {entry['value']!r}"

    if op == 'update':
        field_summaries = []
        for field, change in entry['diff'].items():
            if change['status'] == 'added':
                field_summaries.append(f"{field}: (added) {change['new']!r}")
            elif change['status'] == 'removed':
                field_summaries.append(f"{field}: (removed) {change['old']!r}")
            else:
                field_summaries.append(
                    f"{field}: {change['old']!r} -> {change['new']!r}"
                )
        return f"[{table}] update doc {doc_id}: " + ', '.join(field_summaries)

    raise ValueError(f'Unknown journal op: {op!r}')


def backup(journal_path: str, backup_path: str,
           since_checkpoint: Union[str, None, _Auto] = _AUTO
           ) -> dict[str, Any]:
    """
    Write an incremental backup: the journal slice since a checkpoint.

    The backup is itself a valid journal file, so it can be read with
    :func:`read_journal_entries`, inspected with :func:`log` and replayed with
    :func:`replay` / :func:`restore`. Pair each backup with a checkpoint (see
    :meth:`JournalWriter.checkpoint`) to mark the boundary for the next one.

    :param journal_path: Path to the source journal.
    :param backup_path: Destination path; must not already exist.
    :param since_checkpoint: Which slice to back up. See :func:`log` for the
        meaning of the default, a checkpoint name and ``None``.
    :return: A metadata mapping with ``backup_path``, ``entry_count`` and the
        ``from_seq``/``to_seq`` bounds (both ``None`` for an empty slice).
    :raises ValueError: If ``backup_path`` already exists or a named
        checkpoint is not found.
    """
    if os.path.exists(backup_path):
        raise ValueError(f'Backup file already exists: {backup_path!r}')

    entries = log(journal_path, since_checkpoint=since_checkpoint)

    with open(backup_path, mode='w', encoding='utf-8') as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + '\n')
        fh.flush()
        os.fsync(fh.fileno())

    return {
        'backup_path': backup_path,
        'entry_count': len(entries),
        'from_seq': entries[0]['seq'] if entries else None,
        'to_seq': entries[-1]['seq'] if entries else None,
    }


def restore_backup(backup_path: str,
                   base_state: Optional[State] = None) -> State:
    """
    Apply one backup slice on top of an already-known base state.

    :param backup_path: Path to a backup produced by :func:`backup`.
    :param base_state: The state to apply the slice on top of. Defaults to an
        empty database.
    :return: The resulting raw state.
    """
    return replay_state(backup_path, initial_state=base_state)


def restore(backup_paths: Union[str, list[str]],
            base_state: Optional[State] = None) -> TinyDB:
    """
    Restore a queryable database from a chain of incremental backups.

    The backups are applied in the order given, each on top of the state
    produced by the previous one, so a full backup followed by its
    incrementals reconstructs the database at the time of the last slice.

    :param backup_paths: A single backup path or an ordered list of them.
    :param base_state: An optional starting state to apply the chain on top of.
    :return: A new in-memory ``TinyDB`` holding the restored state.
    """
    if isinstance(backup_paths, str):
        backup_paths = [backup_paths]

    state: State = copy.deepcopy(base_state) if base_state else {}
    for path in backup_paths:
        state = restore_backup(path, base_state=state)

    db = TinyDB(storage=MemoryStorage)
    db.storage.write(state)
    return db


def compact(journal_path: str, archive_path: str,
            up_to_checkpoint: str) -> dict[str, Any]:
    """
    Archive old journal entries to keep the live journal small.

    Every entry up to and including ``up_to_checkpoint`` is moved into a
    compressed ``.zip`` archive (readable by :func:`read_journal_entries`,
    :func:`log` and :func:`replay`) and the live journal is rewritten to
    contain only the entries after the checkpoint. Replaying the archive
    followed by the trimmed journal reproduces the original state.

    Ensure no writer holds the journal open while compacting, as the file is
    atomically replaced.

    :param journal_path: Path to the live journal to compact.
    :param archive_path: Destination archive path; must not already exist.
    :param up_to_checkpoint: Name of the checkpoint marking the cut-off.
    :return: A metadata mapping with ``archive_path``,
        ``archived_entry_count`` and ``remaining_entry_count``.
    :raises ValueError: If ``archive_path`` already exists or the checkpoint
        is not found.
    """
    if os.path.exists(archive_path):
        raise ValueError(f'Archive file already exists: {archive_path!r}')

    entries = read_journal_entries(journal_path)
    entries.sort(key=lambda e: e['seq'])

    matching = [
        e for e in entries
        if e['op'] == 'checkpoint' and e['name'] == up_to_checkpoint
    ]
    if not matching:
        raise ValueError(
            f'No checkpoint named {up_to_checkpoint!r} found in journal'
        )
    target_seq = matching[-1]['seq']

    archived_entries = [e for e in entries if e['seq'] <= target_seq]
    remaining_entries = [e for e in entries if e['seq'] > target_seq]

    jsonl_content = '\n'.join(json.dumps(e) for e in archived_entries) + '\n'
    with zipfile.ZipFile(archive_path, mode='w',
                         compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('journal.jsonl', jsonl_content)

    # Rewrite the live journal via a temporary file and an atomic replace so a
    # crash mid-compaction can never leave a half-written journal in place.
    tmp_path = f'{journal_path}.compact.tmp'
    with open(tmp_path, mode='w', encoding='utf-8') as fh:
        for entry in remaining_entries:
            fh.write(json.dumps(entry) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, journal_path)

    return {
        'archive_path': archive_path,
        'archived_entry_count': len(archived_entries),
        'remaining_entry_count': len(remaining_entries),
    }
