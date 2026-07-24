import pytest

from tinydb import TinyDB
from tinydb.storages import JSONStorage
from tinydb.journaling import JournalingMiddleware, log, format_log_entry, replay_state


def make_db(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    return db, journal_path


def test_log_empty_journal_returns_empty_list(tmp_path):
    journal_path = tmp_path / 'nonexistent.journal'
    assert log(str(journal_path)) == []


def test_log_with_no_checkpoints_shows_everything_since_beginning(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.insert({'name': 'Bob'})
    db.close()

    entries = log(str(journal_path))
    assert len(entries) == 2
    assert [e['op'] for e in entries] == ['insert', 'insert']


def test_log_default_shows_only_since_last_checkpoint(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[2])
    db.close()

    entries = log(str(journal_path))

    # Only the entries AFTER cp1 - not Alice's insert, not the cp1
    # checkpoint entry itself.
    assert [e['op'] for e in entries] == ['insert', 'update']
    assert all(e.get('name') != 'cp1' for e in entries)


def test_log_since_specific_checkpoint_includes_later_checkpoints_as_markers(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.insert({'name': 'Bob'})
    db.storage.checkpoint('cp2')
    db.insert({'name': 'Carol'})
    db.close()

    entries = log(str(journal_path), since_checkpoint='cp1')

    ops_and_names = [(e['op'], e.get('name')) for e in entries]
    assert ops_and_names == [
        ('insert', None),          # Bob
        ('checkpoint', 'cp2'),     # cp2 shows up as a marker
        ('insert', None),          # Carol
    ]


def test_log_explicit_none_ignores_checkpoints_shows_everything(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice'})
    db.storage.checkpoint('cp1')
    db.insert({'name': 'Bob'})
    db.close()

    entries = log(str(journal_path), since_checkpoint=None)
    assert len(entries) == 3  # insert, checkpoint, insert - everything


def test_log_unknown_checkpoint_raises(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    with pytest.raises(ValueError):
        log(str(journal_path), since_checkpoint='does-not-exist')


def test_log_ordering_is_strictly_by_seq(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice'})
    db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[2])
    db.remove(doc_ids=[1])
    db.close()

    entries = log(str(journal_path))
    seqs = [e['seq'] for e in entries]
    assert seqs == sorted(seqs)


def test_log_does_not_reconstruct_state(tmp_path):
    # key distinguishing behavior in replay vs log. Replay builds the db state from the journal while log does not
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    entries = log(str(journal_path))
    state = replay_state(str(journal_path))

    assert isinstance(entries, list)
    assert 'seq' in entries[0] and 'op' in entries[0]
    assert isinstance(state, dict)
    assert 'seq' not in state  # state is keyed by table name, not entries


def test_format_log_entry_readable_lines(tmp_path):
    db, journal_path = make_db(tmp_path)

    alice_id = db.insert({'name': 'Alice', 'age': 30})
    db.update({'age': 31, 'city': 'NYC'}, doc_ids=[alice_id])
    db.remove(doc_ids=[alice_id])
    db.storage.checkpoint('done')
    db.close()

    entries = log(str(journal_path), since_checkpoint=None)
    lines = [format_log_entry(e) for e in entries]

    assert 'insert' in lines[0] and 'Alice' in lines[0]
    assert 'age' in lines[1] and '30' in lines[1] and '31' in lines[1]
    assert 'city' in lines[1] and 'added' in lines[1]
    assert 'remove' in lines[2]
    assert lines[3] == "checkpoint 'done'"