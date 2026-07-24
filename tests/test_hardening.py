import json
import zipfile

import pytest

from tinydb import TinyDB
from tinydb.storages import JSONStorage
from tinydb.journaling import (
    JournalingMiddleware, JournalWriter, recover_journal,
    read_journal_entries, log, replay_state, restore, compact,
)


def make_db(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    return db, journal_path


# ---- crash / interrupted-write recovery ----

def test_recover_journal_no_op_when_file_is_clean(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    report = recover_journal(str(journal_path))
    assert report['repaired'] is False
    assert report['truncated_bytes'] == 0
    assert report['valid_entry_count'] == 1


def test_recover_journal_truncates_invalid_trailing_garbage(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    good_size = journal_path.stat().st_size

    # Simulate a crash mid-write: half a JSON object got flushed, no
    # closing brace, no trailing newline.
    with open(journal_path, 'a', encoding='utf-8') as fh:
        fh.write('{"seq": 2, "op": "insert", "table": "_defau')

    report = recover_journal(str(journal_path))

    assert report['repaired'] is True
    assert report['truncated_bytes'] > 0
    assert report['valid_entry_count'] == 1
    assert journal_path.stat().st_size == good_size

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 1
    assert entries[0]['value'] == {'name': 'Alice'}


def test_recover_journal_repairs_missing_trailing_newline(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    # Simulate a crash between writing the JSON content and writing the
    # delimiter byte: valid JSON, but no trailing '\n'.
    entry = {'seq': 2, 'write_id': 2, 'timestamp': 0, 'table': '_default',
              'op': 'insert', 'doc_id': '2', 'value': {'name': 'Bob'}}
    with open(journal_path, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry))  # no trailing newline

    report = recover_journal(str(journal_path))

    assert report['repaired'] is True
    assert report['valid_entry_count'] == 2  # no data was lost this time

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 2
    assert entries[1]['value'] == {'name': 'Bob'}

    # The file must now be safely appendable without corrupting anything
    writer = JournalWriter(str(journal_path))
    writer.append('_default', 'insert', '3', value={'name': 'Carol'})
    writer.close()

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 3
    assert entries[2]['value'] == {'name': 'Carol'}
    assert [e['seq'] for e in entries] == [1, 2, 3]


def test_journal_writer_auto_recovers_and_continues_seq_correctly(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    with open(journal_path, 'a', encoding='utf-8') as fh:
        fh.write('{"seq": 2, "op": "in')

    db2 = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    assert db2.storage.last_recovery['repaired'] is True

    db2.insert({'name': 'Bob'})
    db2.close()

    entries = read_journal_entries(str(journal_path))
    assert [e['seq'] for e in entries] == [1, 2]
    assert entries[1]['value'] == {'name': 'Bob'}


def test_journal_writer_reports_clean_when_nothing_to_recover(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    db2 = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    assert db2.storage.last_recovery['repaired'] is False
    db2.close()


def test_recover_journal_on_missing_file_is_a_safe_no_op(tmp_path):
    report = recover_journal(str(tmp_path / 'does_not_exist.journal'))
    assert report == {'repaired': False, 'valid_entry_count': 0, 'truncated_bytes': 0}


# ---- compaction / archiving ----

def test_compact_moves_old_entries_into_zip_and_shrinks_live_journal(tmp_path):
    db, journal_path = make_db(tmp_path)
    archive_path = tmp_path / 'archive.zip'

    alice_id = db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    bob_id = db.insert({'name': 'Bob'})
    db.close()

    full_state_before = replay_state(str(journal_path))

    meta = compact(str(journal_path), str(archive_path), 'cp1')

    assert zipfile.is_zipfile(str(archive_path))
    assert meta['archived_entry_count'] == 2   # insert Alice + checkpoint cp1
    assert meta['remaining_entry_count'] == 1  # insert Bob

    live_entries = read_journal_entries(str(journal_path))
    assert len(live_entries) == 1
    assert live_entries[0]['value'] == {'name': 'Bob'}

    restored = restore([str(archive_path), str(journal_path)])
    assert restored.get(doc_id=alice_id)['name'] == 'Alice'
    assert restored.get(doc_id=bob_id)['name'] == 'Bob'

    combined_state = replay_state(str(journal_path), initial_state=replay_state(str(archive_path)))
    assert combined_state == full_state_before


def test_compact_refuses_to_overwrite_existing_archive(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.close()

    archive_path = tmp_path / 'archive.zip'
    archive_path.write_text('junk')

    with pytest.raises(ValueError):
        compact(str(journal_path), str(archive_path), 'cp1')


def test_compact_raises_for_unknown_checkpoint(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    with pytest.raises(ValueError):
        compact(str(journal_path), str(tmp_path / 'archive.zip'), 'nope')


def test_read_journal_entries_and_log_work_directly_on_archive(tmp_path):
    db, journal_path = make_db(tmp_path)
    archive_path = tmp_path / 'archive.zip'

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.close()

    compact(str(journal_path), str(archive_path), 'cp1')

    entries = log(str(archive_path), since_checkpoint=None)
    assert [e['op'] for e in entries] == ['insert', 'checkpoint']