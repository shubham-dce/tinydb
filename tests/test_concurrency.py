import json
import multiprocessing as mp
import os
import threading
import time

import pytest

from tinydb import TinyDB, Query
from tinydb.storages import JSONStorage
from tinydb.middlewares import CachingMiddleware


def _mp_insert_worker(path, n_inserts, worker_id):
    db = TinyDB(path, locking=True)
    for i in range(n_inserts):
        db.insert({'worker': worker_id, 'i': i})
    db.close()


def _mp_increment_worker(path, doc_id, n_increments):
    db = TinyDB(path, locking=True)
    Counter = Query()
    for _ in range(n_increments):
        db.update(
            lambda doc: doc.update(counter=doc['counter'] + 1),
            doc_ids=[doc_id],
        )
    db.close()


def _mp_upsert_worker(path, n_attempts):
    db = TinyDB(path, locking=True)
    Key = Query()
    for _ in range(n_attempts):
        db.upsert({'key': 'shared', 'value': os.getpid()}, Key.key == 'shared')
    db.close()


def _mp_hold_lock_then_die(path):
    db = TinyDB(path, locking=True)
    table = db.table('_default')
    with table._write_transaction():
        # Sleep "forever" while holding the lock, so the parent can kill us
        # mid-critical-section and check nothing stays locked afterward.
        time.sleep(30)


def test_threaded_inserts_no_lost_writes(tmp_path):
    path = str(tmp_path / 'db.json')
    db = TinyDB(path, locking=True)

    n_threads = 8
    n_inserts = 50  # per thread

    def worker():
        for i in range(n_inserts):
            db.insert({'i': i})

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    docs = db.all()
    assert len(docs) == n_threads * n_inserts

    ids = [d.doc_id for d in docs]
    assert len(ids) == len(set(ids))  # all unique, none collided/overwritten


def test_multiprocess_inserts_no_lost_writes(tmp_path):
    path = str(tmp_path / 'db.json')
    TinyDB(path, locking=True).close()  # create the file up front

    n_procs = 6
    n_inserts = 40  # per process

    procs = [
        mp.Process(target=_mp_insert_worker, args=(path, n_inserts, w))
        for w in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    db = TinyDB(path, locking=True)
    docs = db.all()
    assert len(docs) == n_procs * n_inserts

    ids = [d.doc_id for d in docs]
    assert len(ids) == len(set(ids))

    # The file must still be valid, parseable JSON not corrupted by two
    # processes writing at once.
    with open(path) as f:
        json.load(f)  # raises if corrupt


# Module level, alongside _mp_insert_worker etc.
def _mp_caching_insert_worker(path, n_inserts, worker_id):
    db = TinyDB(path, storage=CachingMiddleware(JSONStorage), locking=True)
    for i in range(n_inserts):
        db.insert({'worker': worker_id, 'i': i})
    db.close()


def test_multiprocess_inserts_with_caching_middleware(tmp_path):
    path = str(tmp_path / 'db.json')
    TinyDB(path, storage=CachingMiddleware(JSONStorage), locking=True).close()

    n_procs = 4
    n_inserts = 25

    procs = [
        mp.Process(target=_mp_caching_insert_worker, args=(path, n_inserts, w))
        for w in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    db = TinyDB(path, storage=CachingMiddleware(JSONStorage), locking=True)
    assert len(db.all()) == n_procs * n_inserts


def test_threaded_updates_no_lost_writes(tmp_path):
    path = str(tmp_path / 'db.json')
    db = TinyDB(path, locking=True)
    db.insert({'counter': 0})
    doc_id = db.all()[0].doc_id

    n_threads = 8
    n_increments = 50  # per thread

    def worker():
        for _ in range(n_increments):
            db.update(
                lambda doc: doc.update(counter=doc['counter'] + 1),
                doc_ids=[doc_id],
            )

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    final = db.get(doc_id=doc_id)
    assert final['counter'] == n_threads * n_increments


def test_multiprocess_updates_no_lost_writes(tmp_path):
    path = str(tmp_path / 'db.json')
    db = TinyDB(path, locking=True)
    doc_id = db.insert({'counter': 0})
    db.close()

    n_procs = 4
    n_increments = 25  # per process

    procs = [
        mp.Process(
            target=_mp_increment_worker, args=(path, doc_id, n_increments)
        )
        for _ in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    db = TinyDB(path, locking=True)
    final = db.get(doc_id=doc_id)
    assert final['counter'] == n_procs * n_increments


def test_threaded_upsert_race_exactly_one_row(tmp_path):
    path = str(tmp_path / 'db.json')
    db = TinyDB(path, locking=True)
    Key = Query()

    n_threads = 10

    def worker(thread_id):
        db.upsert({'key': 'shared', 'value': thread_id}, Key.key == 'shared')

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(n_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    matches = db.search(Key.key == 'shared')
    assert len(matches) == 1  # never two, no matter which thread "won"


def test_multiprocess_upsert_race_exactly_one_row(tmp_path):
    path = str(tmp_path / 'db.json')
    TinyDB(path, locking=True).close()

    n_procs = 5
    n_attempts = 3  # each process tries a few times, to stress the race harder

    procs = [
        mp.Process(target=_mp_upsert_worker, args=(path, n_attempts))
        for _ in range(n_procs)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    db = TinyDB(path, locking=True)
    Key = Query()
    matches = db.search(Key.key == 'shared')
    assert len(matches) == 1


# Module level, indented at column 0, alongside _mp_hold_lock_then_die.
def _mp_try_insert_after_crash(path, result_path):
    db = TinyDB(path, locking=True)
    db.insert({'after_crash': True})
    db.close()
    with open(result_path, 'w') as f:
        f.write('ok')


def test_killed_process_does_not_deadlock_others(tmp_path):
    path = str(tmp_path / 'db.json')
    TinyDB(path, locking=True).close()

    holder = mp.Process(target=_mp_hold_lock_then_die, args=(path,))
    holder.start()

    time.sleep(1.0)
    holder.kill()
    holder.join(timeout=10)
    assert holder.exitcode != 0

    # A fresh process/instance must be able to acquire the lock immediately.
    # If this hangs, the test will fail on timeout that IS the deadlock.
    result_path = str(tmp_path / 'result.txt')
    follower = mp.Process(
        target=_mp_try_insert_after_crash, args=(path, result_path)
    )
    follower.start()
    follower.join(timeout=10)

    assert follower.exitcode == 0, (
    )
    assert os.path.exists(result_path)


def test_lock_is_released_on_close(tmp_path):
    path = str(tmp_path / 'db.json')
    db1 = TinyDB(path, locking=True)
    db1.insert({'a': 1})
    db1.close()

    db2 = TinyDB(path, locking=True)
    db2.insert({'a': 2})  # must not hang
    db2.close()

    db3 = TinyDB(path, locking=True)
    assert len(db3.all()) == 2


@pytest.mark.xfail(
    reason="Demonstrates the race that exists WITHOUT locking=True; "
           "an unexpected pass here would mean the race stopped reproducing.",
    strict=False,
)
def test_without_locking_writes_are_lost(tmp_path):
    path = str(tmp_path / 'db.json')
    db = TinyDB(path)  # locking NOT enabled

    n_threads = 8
    n_inserts = 50

    def worker():
        for i in range(n_inserts):
            try:
                db.insert({'i': i})
            except Exception:
                pass  # a corrupted read mid-race can raise; that's the point

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    docs = db.all()
    # Without locking this should come up short of n_threads * n_inserts.
    assert len(docs) == n_threads * n_inserts
