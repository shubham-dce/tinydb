import pytest

from tinydb import TinyDB
from tinydb.storages import JSONStorage
from tinydb.journaling import JournalingMiddleware, read_journal_entries


def make_db(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    return db, journal_path


def test_checkpoint_appends_checkpoint_entry(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.storage.checkpoint('before-migration')      # stored as an entry in the journal
    db.close()

    entries = read_journal_entries(str(journal_path))
    assert entries[1]['op'] == 'checkpoint'
    assert entries[1]['name'] == 'before-migration'
    assert entries[1]['seq'] == entries[0]['seq'] + 1
    assert entries[1]['write_id'] is None


def test_checkpoint_name_must_be_unique(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.storage.checkpoint('v1')

    with pytest.raises(ValueError):
        db.storage.checkpoint('v1')

    db.close()

    entries = read_journal_entries(str(journal_path))
    checkpoint_entries = [e for e in entries if e['op'] == 'checkpoint']
    assert len(checkpoint_entries) == 1  # the failed attempt wrote nothing


def test_checkpoint_name_must_be_non_empty_string(tmp_path):
    db, journal_path = make_db(tmp_path)

    with pytest.raises(ValueError):
        db.storage.checkpoint('')

    with pytest.raises(ValueError):
        db.storage.checkpoint(None)

    db.close()
    assert read_journal_entries(str(journal_path)) == []


def test_list_checkpoints_returns_in_order_while_open(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('after-alice')
    db.insert({'name': 'Bob'})
    db.storage.checkpoint('after-bob')

    checkpoints = db.storage.list_checkpoints()
    db.close()

    names = [c['name'] for c in checkpoints]
    assert names == ['after-alice', 'after-bob']
    assert checkpoints[1]['seq'] > checkpoints[0]['seq']


def test_checkpoint_survives_reopen_and_enforces_uniqueness_across_restart(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db_path = str(tmp_path / 'db.json')

    db1 = TinyDB(db_path, storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    db1.storage.checkpoint('v1')
    db1.close()

    db2 = TinyDB(db_path, storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    with pytest.raises(ValueError):
        db2.storage.checkpoint('v1')
    db2.close()


def test_checkpoints_interleave_correctly_with_document_entries_in_seq_order(tmp_path):
    db, journal_path = make_db(tmp_path)

    alice_id = db.insert({'name': 'Alice'})
    db.storage.checkpoint('after-alice')
    bob_id = db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[bob_id])
    db.storage.checkpoint('after-bob-update')
    db.close()

    entries = read_journal_entries(str(journal_path))
    ops_in_order = [(e['op'], e.get('name') or e.get('doc_id')) for e in entries]

    assert ops_in_order == [
        ('insert', str(alice_id)),
        ('checkpoint', 'after-alice'),
        ('insert', str(bob_id)),
        ('update', str(bob_id)),
        ('checkpoint', 'after-bob-update'),
    ]

    seqs = [e['seq'] for e in entries]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)