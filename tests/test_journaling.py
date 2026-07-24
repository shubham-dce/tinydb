import os

from tinydb import TinyDB
from tinydb.storages import MemoryStorage, JSONStorage
from tinydb.journaling import JournalingMiddleware, read_journal_entries


def test_backward_compat_no_journal_file(tmp_path):
    db_path = tmp_path / "db.json"
    db = TinyDB(str(db_path)) # plain TinyDB, no middleware, must behave exactly as before and does not create any journal file
    db.insert({'name' : 'Alice'})
    assert len(db) == 1
    db.close()

    assert not any(f.endswith('.journal') for f in os.listdir(tmp_path))

def test_journal_file_created_only_when_opted_in(tmp_path):
    db_path = tmp_path / "db.json"
    journal_path = tmp_path / "db.journal"

    db = TinyDB(str(db_path), storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    db.insert({'name' : 'Alice'})
    db.close()

    assert journal_path.exists()

def test_insert_produces_insert_entry(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    doc_id = db.insert({'name': 'Alice', 'age': 30})
    db.close()

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 1
    entry = entries[0]
    assert entry['op'] == 'insert'
    assert entry['table'] == '_default'
    assert entry['doc_id'] == str(doc_id)
    assert entry['value'] == {'name': 'Alice', 'age': 30}

def test_insert_multiple_shares_write_id_and_increments_seq(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    db.insert_multiple([{'name': 'Alice'}, {'name': 'Bob'}, {'name': 'Carol'}])
    db.close()

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 3
    assert all(e['op'] == 'insert' for e in entries)

    # All three came from one insert_multiple call -> same write_id
    write_ids = {e['write_id'] for e in entries}
    assert write_ids == {1}

    # But each entry still gets its own strictly increasing seq
    seqs = [e['seq'] for e in entries]
    assert seqs == [1, 2, 3]
    assert len(set(seqs)) == 3

def test_update_produces_field_level_diff(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    doc_id = db.insert({'name': 'Bob', 'age': 30})
    db.update({'age': 31, 'city': 'NYC'}, doc_ids=[doc_id])
    db.close()

    entries = read_journal_entries(str(journal_path))
    update_entries = [e for e in entries if e['op'] == 'update']
    assert len(update_entries) == 1

    diff = update_entries[0]['diff']
    assert diff['age'] == {'status': 'changed', 'old': 30, 'new': 31}
    assert diff['city'] == {'status': 'added', 'old': None, 'new': 'NYC'}
    assert 'name' not in diff  # untouched field must not appear

def test_remove_produces_remove_entry_with_value(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    doc_id = db.insert({'name': 'Alice'})
    db.remove(doc_ids=[doc_id])
    db.close()

    entries = read_journal_entries(str(journal_path))
    remove_entries = [e for e in entries if e['op'] == 'remove']
    assert len(remove_entries) == 1
    assert remove_entries[0]['value'] == {'name': 'Alice'}
    assert remove_entries[0]['doc_id'] == str(doc_id)

def test_multi_table_scoping(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    users = db.table('users')
    orders = db.table('orders')

    uid = users.insert({'name': 'Alice'})
    oid = orders.insert({'item': 'Book'})
    db.close()

    entries = read_journal_entries(str(journal_path))
    tables_seen = {(e['table'], e['doc_id']) for e in entries}
    assert ('users', str(uid)) in tables_seen
    assert ('orders', str(oid)) in tables_seen

def test_ordering_across_operations(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(str(tmp_path / 'db.json'), storage=JournalingMiddleware(JSONStorage, str(journal_path)))

    alice_id = db.insert({'name': 'Alice'})
    bob_id = db.insert({'name': 'Bob'})
    db.update({'name': 'Bobby'}, doc_ids=[bob_id])
    db.remove(doc_ids=[alice_id])
    db.close()

    entries = read_journal_entries(str(journal_path))
    ops_in_order = [(e['op'], e['doc_id']) for e in entries]

    assert ops_in_order == [
        ('insert', str(alice_id)),
        ('insert', str(bob_id)),
        ('update', str(bob_id)),
        ('remove', str(alice_id)),
    ]

def test_resuming_after_reopen_continues_seq_and_write_id(tmp_path):
    journal_path = tmp_path / 'db.journal'
    db_path = str(tmp_path / 'db.json')

    db1 = TinyDB(db_path, storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    db1.insert_multiple([{'name': 'Alice'},{'name' : 'John'} ])
    db1.close()

    # Simulate a fresh process re-opening the same DB + journal
    db2 = TinyDB(db_path, storage=JournalingMiddleware(JSONStorage, str(journal_path)))
    db2.insert({'name': 'Bob'})
    db2.close()

    entries = read_journal_entries(str(journal_path))
    assert len(entries) == 3
    assert entries[0]['seq'] == 1
    assert entries[1]['seq'] == 2
    assert entries[2]['seq'] == 3
    assert entries[0]['write_id'] == 1
    assert entries[1]['write_id'] == 1 # entries[0] and entries[1] written in the same write operation
    assert entries[2]['write_id'] == 2

def test_memory_storage_does_not_alias_state(tmp_path):
    # MemoryStorage.read() returns the SAME dict object every call, and
    # TinyDB's Table code mutates nested dicts in place on update. This
    # guards against the middleware diffing a cached "old state" that got
    # silently mutated to look like the "new state" via shared references.
    journal_path = tmp_path / 'db.journal'
    db = TinyDB(storage=JournalingMiddleware(MemoryStorage, str(journal_path)))

    doc_id = db.insert({'name': 'Alice', 'age': 30})
    db.update({'age': 31}, doc_ids=[doc_id])
    db.remove(doc_ids=[doc_id])
    db.close()

    entries = read_journal_entries(str(journal_path))
    ops = [e['op'] for e in entries]
    assert ops == ['insert', 'update', 'remove']

    update_entry = entries[1]
    assert update_entry['diff']['age'] == {'status': 'changed', 'old': 30, 'new': 31}


def test_dup_write_produces_no_entries(tmp_path):
    journal_path = tmp_path / 'db.journal'

    middleware = JournalingMiddleware(MemoryStorage, str(journal_path))()
    data = {'_default': {'1': {'name': 'Alice'}}}

    middleware.write(data)
    middleware.write(data)  # identical write -> should not add new entries
    middleware.close()

    entries = read_journal_entries(str(journal_path))
    insert_entries = [e for e in entries if e['op'] == 'insert']
    assert len(insert_entries) == 1

                


