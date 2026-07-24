import pytest

from tinydb import TinyDB, where
from tinydb.storages import JSONStorage
from tinydb.journaling import JournalingMiddleware, replay, replay_state


def make_db(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    return db, journal_path


def test_replay_empty_journal_returns_empty_db(tmp_path):
    journal_path = tmp_path / 'nonexistent.journal'

    replayed = replay(str(journal_path))
    assert replayed.all() == []


def test_replay_reconstructs_full_state_to_head(tmp_path):
    db, journal_path = make_db(tmp_path)

    alice_id = db.insert({'name': 'Alice'})
    bob_id = db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[bob_id])
    db.remove(doc_ids=[alice_id])
    db.close()

    replayed = replay(str(journal_path))
    docs = replayed.all()

    assert len(docs) == 1
    assert docs[0]['name'] == 'Bobby'
    assert docs[0].doc_id == bob_id


def test_replay_to_checkpoint_stops_there(tmp_path):
    db, journal_path = make_db(tmp_path)

    alice_id = db.insert({'name': 'Alice'})
    db.storage.checkpoint('after-alice')
    db.insert({'name': 'Bob'})
    db.close()

    replayed = replay(str(journal_path), to_checkpoint='after-alice')
    docs = replayed.all()

    assert len(docs) == 1
    assert docs[0]['name'] == 'Alice'
    assert docs[0].doc_id == alice_id


def test_replay_to_unknown_checkpoint_raises(tmp_path):
    db, journal_path = make_db(tmp_path)
    db.insert({'name': 'Alice'})
    db.close()

    with pytest.raises(ValueError):
        replay(str(journal_path), to_checkpoint='does-not-exist')


def test_replay_multi_table(tmp_path):
    db, journal_path = make_db(tmp_path)

    users = db.table('users')
    orders = db.table('orders')

    users.insert({'name': 'Alice'})
    orders.insert({'item': 'Book'})
    orders.insert({'item': 'Pen'})
    db.close()

    replayed = replay(str(journal_path))

    assert len(replayed.table('users').all()) == 1
    assert len(replayed.table('orders').all()) == 2
    assert replayed.table('orders').search(where('item') == 'Book')


def test_replay_applies_add_change_and_remove_field_diffs(tmp_path):
    db, journal_path = make_db(tmp_path)

    doc_id = db.insert({'a': 1, 'b': 2})
    # a: changed, b: removed, c: added - all in one update call
    db.update(lambda doc: (doc.update({'a': 10, 'c': 3}), doc.pop('b')), doc_ids=[doc_id])
    db.close()

    state = replay_state(str(journal_path))
    doc = state['_default'][str(doc_id)]

    assert doc == {'a': 10, 'c': 3}


def test_replay_reinsert_after_remove_uses_final_value(tmp_path):
    db, journal_path = make_db(tmp_path)

    from tinydb.table import Document

    doc_id = db.insert({'name': 'Alice'})
    db.remove(doc_ids=[doc_id])
    # Re-insert with the SAME doc_id but different content
    db.insert(Document({'name': 'Alice v2'}, doc_id))
    db.close()

    replayed = replay(str(journal_path))
    docs = replayed.all()

    assert len(docs) == 1
    assert docs[0]['name'] == 'Alice v2'


def test_replayed_db_is_a_normal_queryable_tinydb(tmp_path):
    db, journal_path = make_db(tmp_path)

    db.insert({'name': 'Alice', 'age': 30})
    db.insert({'name': 'Bob', 'age': 25})
    db.close()

    replayed = replay(str(journal_path))

    results = replayed.search(where('age') > 26)
    assert len(results) == 1
    assert results[0]['name'] == 'Alice'
    replayed.close()