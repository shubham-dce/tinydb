import pytest

from tinydb import TinyDB
from tinydb.storages import JSONStorage
from tinydb.journaling import (
    JournalingMiddleware, backup, restore, restore_backup,
    log, replay_state,
)


def make_db(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    return db, journal_path


def test_backup_writes_slice_since_last_checkpoint(tmp_path):
    db, journal_path = make_db(tmp_path)
    backup_path = tmp_path / 'b1.backup'

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.insert({'name': 'Bob'})
    db.close()

    meta = backup(str(journal_path), str(backup_path))

    slice_entries = log(str(backup_path), since_checkpoint=None)
    assert len(slice_entries) == 1
    assert slice_entries[0]['op'] == 'insert'
    assert meta['entry_count'] == 1
    assert meta['backup_path'] == str(backup_path)


def test_backup_refuses_to_overwrite_existing_file(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    backup_path = tmp_path / 'b1.backup'
    backup_path.write_text('junk')

    with pytest.raises(ValueError):
        backup(str(journal_path), str(backup_path))


def test_backup_empty_slice_when_nothing_changed_since_checkpoint(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.close()

    backup_path = tmp_path / 'b1.backup'
    meta = backup(str(journal_path), str(backup_path))

    assert meta['entry_count'] == 0
    assert meta['from_seq'] is None
    assert meta['to_seq'] is None


def test_backup_then_manual_checkpoint_marks_position_for_next_backup(tmp_path):
    db, journal_path = make_db(tmp_path)
    b1 = tmp_path / 'b1.backup'
    b2 = tmp_path / 'b2.backup'

    db.insert({'name': 'Alice'})
    backup(str(journal_path), str(b1))
    
    db.storage.checkpoint('backup-1')

    db.insert({'name': 'Bob'})
    db.close()

    meta2 = backup(str(journal_path), str(b2))
    entries = log(str(b2), since_checkpoint=None)

    assert meta2['entry_count'] == 1
    assert entries[0]['value'] == {'name': 'Bob'}

    assert 'backup-1' in [c['name'] for c in db.storage.list_checkpoints()]


def test_backup_file_is_a_valid_journal_reusable_by_log_and_replay(tmp_path):
    db, journal_path = make_db(tmp_path)
    backup_path = tmp_path / 'b1.backup'

    doc_id = db.insert({'name': 'Alice', 'age': 30})
    db.update({'age': 31}, doc_ids=[doc_id])
    db.close()

    backup(str(journal_path), str(backup_path))

    entries = log(str(backup_path), since_checkpoint=None)
    assert [e['op'] for e in entries] == ['insert', 'update']

    state = replay_state(str(backup_path))
    assert state['_default'][str(doc_id)] == {'name': 'Alice', 'age': 31}


def test_restore_backup_applies_slice_on_top_of_base_state(tmp_path):
    db, journal_path = make_db(tmp_path)
    full_backup = tmp_path / 'full.backup'
    incr_backup = tmp_path / 'incr.backup'

    alice_id = db.insert({'name': 'Alice'})
    backup(str(journal_path), str(full_backup))
    db.storage.checkpoint('snapshot-1')

    bob_id = db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[bob_id])
    db.close()

    backup(str(journal_path), str(incr_backup))

    base_state = restore_backup(str(full_backup))
    final_state = restore_backup(str(incr_backup), base_state=base_state)

    assert final_state['_default'][str(alice_id)] == {'name': 'Alice'}
    assert final_state['_default'][str(bob_id)] == {'name': 'Bobby'}
    assert final_state == replay_state(str(journal_path))


def test_restore_returns_queryable_tinydb_from_backup_chain(tmp_path):
    db, journal_path = make_db(tmp_path)
    b1 = tmp_path / 'b1.backup'
    b2 = tmp_path / 'b2.backup'
    b3 = tmp_path / 'b3.backup'

    db.insert({'name': 'Alice'})
    backup(str(journal_path), str(b1))
    db.storage.checkpoint('cp-1')

    bob_id = db.insert({'name': 'Bob'})
    backup(str(journal_path), str(b2))
    db.storage.checkpoint('cp-2')

    db.remove(doc_ids=[bob_id])
    backup(str(journal_path), str(b3))
    db.close()

    restored = restore([str(b1), str(b2), str(b3)])
    docs = restored.all()

    assert len(docs) == 1
    assert docs[0]['name'] == 'Alice'
    restored.close()