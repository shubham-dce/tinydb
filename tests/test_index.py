
from tinydb.index import HashIndex

# ---------- basic add / lookup ------

def test_lookup_on_empty_index_returns_empty_set():
    index = HashIndex()
    assert index.lookup('anything') == set()

def test_add_value_and_then_lookup_returns_doc_id():
    index = HashIndex()
    index.add(1, 'active')
    index.lookup('active') == {1}

def test_add_multiple_docs_with_same_value():
    index = HashIndex()
    index.add(1, 'active')
    index.add(2, 'active')
    index.add(3, 'active')
    assert index.lookup('active') == {1, 2, 3}

def test_add_different_values_and_does_not_collide():
    index = HashIndex()
    index.add(1, 'active')
    index.add(2, 'inactive')
    assert index.lookup('active') == {1}
    assert index.lookup('inactive') == {2}

def test_lookup_for_not_added_value_returns_empty_set():
    index = HashIndex()
    index.add(1, 'active')
    assert index.lookup('inactive') == set()

def test_lookup_result_is_a_copy_not_the_internal_set():
    index = HashIndex()
    index.add(1, 'active')
    result = index.lookup('active')
    result.add(1001)
    # changing result should not affect the internat set
    assert index.lookup('active') == {1}

# --------- removal --------

def test_remove_doc_id_from_bucket():
    index = HashIndex()
    index.add(1, 'active')
    index.add(2, 'active')
    index.remove(1, 'active')
    assert index.lookup('active') == {2}

def test_remove_last_doc_id_cleans_up_empty_bucket():
    index = HashIndex()
    index.add(1, 'active')
    index.remove(1, 'active')
    assert len(index) == 0 # internal index dictionary should not have any empty set

def test_remove_nonexistent_doc_id_is_a_no_op():
    index = HashIndex()
    index.add(1, 'active')
    index.remove(2, 'active')   # this doc was never added
    assert index.lookup('active') == {1}

def test_remove_from_never_indexed_value_is_a_no_op():
    index = HashIndex()
    index.remove(1, 'active')
    assert index.lookup('active') == set()

# ------ unhashable values ------
def test_add_unhashable_value_does_not_raise():
    index = HashIndex()
    index.add(1, ['a', 'b']) # lists are unhashable as they are mutable
    assert index.lookup(['a', 'b']) == {1} # this goes to the unindexed set where the values are unhashable

def test_unhashable_value_is_returned_as_candidate_for_any_lookup():
    index = HashIndex()
    index.add(1, ['a', 'b'])
    index.add(2, 'active')
    assert index.lookup('active') == {1, 2}
    assert index.lookup('inactive') == {1}  # 'inactive' is hashable, returns the union of the indexed and unindexset, and since indexed set is empty it contains only the unindexed set

def test_lookup_with_unhashable_query_value_returns_only_unindexed_docs():
    index = HashIndex()
    index.add(1, ['a', 'b'])
    index.add(2, 'active')
    assert index.lookup(['x', 'y']) == {1} 

def test_remove_unhashable_value_from_fallback_set():
    index = HashIndex()
    index.add(1, ['a', 'b'])
    index.remove(1, ['a', 'b'])
    assert index.lookup('anything') == set()

# ----- clear / len -------

def test_clear_removes_all_entries_including_unindexed():
    index = HashIndex()
    index.add(1, 'active')
    index.add(2, ['unhashable'])
    index.clear()
    assert index.lookup('active') == set()
    assert len(index) == 0

def test_len_counts_distinct_values_not_documents():
    index = HashIndex()
    index.add(1, 'active')
    index.add(2, 'active')
    index.add(3, 'inactive')
    assert len(index) == 2