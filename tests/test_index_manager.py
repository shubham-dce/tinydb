import pytest

from tinydb.index import HashIndex
from tinydb.index_manager import IndexManager

# ---- create index ----

def test_create_index_builds_from_existing_documents():
    manager = IndexManager()
    documents = [
        (1, {'status': 'active'}),
        (2, {'status': 'inactive'}),
        (3, {'status': 'active'})
    ]

    manager.create_index('status', 'hash', documents)

    index = manager.get_index('status', 'hash')
    assert index.lookup('active') == {1, 3}
    assert index.lookup('inactive') == {2}

def test_create_index_skips_documents_missing_the_field():
    manager = IndexManager()
    documents = [
        (1, {'status' : 'active'}),
        (2, {'other_field' : 'x'})
    ]

    manager.create_index('status', 'hash', documents)

    index = manager.get_index('status', 'hash')
    assert index.lookup('active') == {1}
    assert 2 not in index.lookup('active')

def test_create_index_is_a_no_op_when_called_again_without_rebuild():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status' : 'active'})])

    manager.create_index('status', 'hash', [(2, {'status': 'inactive'})])
    index = manager.get_index('status', 'hash')
    assert index.lookup('active') == {1}
    assert index.lookup('inactive') == set() # should not be present in index as it was already built when this document was not added

def test_create_index_with_rebuild_true_replaces_the_index():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status' : 'active'})])
    manager.create_index(
        'status', 'hash', [(2, {'status' : 'inactive'})], rebuild=True
    )

    index = manager.get_index('status', 'hash')
    assert index.lookup('active') == set()
    assert index.lookup('inactive') == {2}

def test_create_index_invalid_kind_raises_value_error():
    manager = IndexManager()

    with pytest.raises(ValueError):
        manager.create_index('status', 'not_a_real_kind', [])

def test_create_index_text_kind_builds_a_text_index():
    manager = IndexManager()
    documents = [(1, {'bio' : 'loves hiking and coffee'})]

    manager.create_index('bio', 'text', documents)

    index = manager.get_index('bio', 'text')
    assert index.lookup('hiking') == {1}

# --- has_index / get_index

def test_has_index_false_before_creation():
    manager = IndexManager()
    assert manager.has_index('status', 'hash') is False

def test_has_index_true_after_creation():
    manager = IndexManager()
    manager.create_index('status', 'hash', [])
    assert manager.has_index('status', 'hash') is True

def test_get_index_returns_none_when_not_created():
    manager = IndexManager()
    assert manager.get_index('status', 'hash') is None

def test_indexes_on_different_fields_are_independent():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])
    manager.create_index('role', 'hash', [(1, {'role': 'admin'})])

    assert manager.get_index('status', 'hash').lookup('active') == {1}
    assert manager.get_index('role', 'hash').lookup('admin') == {1}
    
    assert manager.get_index('status', 'hash').lookup('admin') == set()

# ---- on insert ----
def test_on_insert_adds_to_matching_index():
    manager = IndexManager()
    manager.create_index('status', 'hash', [])

    manager.on_insert(1, {'status': 'active'})

    assert manager.get_index('status', 'hash').lookup('active') == {1}

def test_on_insert_skips_index_when_field_missing_from_new_document():
    manager = IndexManager()
    manager.create_index('status', 'hash', [])

    manager.on_insert(1, {'other_field': 'active'})  # no 'status' field

    assert manager.get_index('status', 'hash').lookup('active') == set()

def test_on_insert_updates_every_registered_index_for_present_fields():
    manager = IndexManager()
    manager.create_index('status', 'hash', [])
    manager.create_index('bio', 'text', [])

    manager.on_insert(1, {'status': 'active', 'bio': 'loves coffee'})

    assert manager.get_index('status', 'hash').lookup('active') == {1}
    assert manager.get_index('bio', 'text').lookup('coffee') == {1}

def test_on_insert_is_a_no_op_if_no_indexes_registered():
    manager = IndexManager()
    # should not raise even with nothing registered
    manager.on_insert(1, {'status': 'active'})

# --- on_remove ---

def test_on_remove_removes_doc_from_index():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    manager.on_remove(1, {'status': 'active'})

    assert manager.get_index('status', 'hash').lookup('active') == set()

def test_on_remove_skips_index_when_field_missing_from_document():
    manager = IndexManager()
    manager.create_index('status', 'hash', [])

    manager.on_remove(1, {'other_field': 'x'})

def test_on_remove_only_affects_the_given_doc():
    manager = IndexManager()
    manager.create_index(
        'status', 'hash',
        [(1, {'status': 'active'}), (2, {'status': 'active'})]
    )

    manager.on_remove(1, {'status': 'active'})

    assert manager.get_index('status', 'hash').lookup('active') == {2}

# --- on_update ---

def test_on_update_moves_doc_between_buckets():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    manager.on_update(1, {'status': 'active'}, {'status': 'inactive'})

    index = manager.get_index('status', 'hash')
    assert index.lookup('active') == set()
    assert index.lookup('inactive') == {1}


def test_on_update_handles_field_being_added():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {})])  # no status yet

    manager.on_update(1, {}, {'status': 'active'})

    assert manager.get_index('status', 'hash').lookup('active') == {1}


def test_on_update_handles_field_being_removed():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    manager.on_update(1, {'status': 'active'}, {})

    assert manager.get_index('status', 'hash').lookup('active') == set()


def test_on_update_skips_reindexing_when_value_is_unchanged():
    # Behavioural check: an update that doesn't touch the indexed field's
    # value must leave the index result exactly as it was.
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    manager.on_update(
        1, {'status': 'active', 'age': 20}, {'status': 'active', 'age': 21}
    )

    assert manager.get_index('status', 'hash').lookup('active') == {1}


def test_on_update_skip_optimization_avoids_extra_add_remove_calls():
    # White-box check that the "value unchanged" case is actually
    # short-circuited, not just correct by coincidence of remove-then-add.
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    class CountingHashIndex(HashIndex):
        def __init__(self):
            super().__init__()
            self.add_calls = 0
            self.remove_calls = 0

        def add(self, doc_id, value):
            self.add_calls += 1
            super().add(doc_id, value)

        def remove(self, doc_id, value):
            self.remove_calls += 1
            super().remove(doc_id, value)

    counting_index = CountingHashIndex()
    counting_index.add(1, 'active')
    manager._indexes[('status', 'hash')] = counting_index

    manager.on_update(
        1, {'status': 'active'}, {'status': 'active', 'age': 21}
    )

    assert counting_index.add_calls == 1   # only the setup call above
    assert counting_index.remove_calls == 0


# --- clear_all ---

def test_clear_all_empties_indexes_but_keeps_registration():
    manager = IndexManager()
    manager.create_index('status', 'hash', [(1, {'status': 'active'})])

    manager.clear_all()

    assert manager.has_index('status', 'hash') is True
    assert manager.get_index('status', 'hash').lookup('active') == set()

    # registration survives -- future inserts still get indexed
    manager.on_insert(2, {'status': 'active'})
    assert manager.get_index('status', 'hash').lookup('active') == {2}