import pytest

from tinydb.index import TextIndex

# ---- basic add / lookup ----

def test_lookup_on_empty_index_return_empty_set():
    index = TextIndex()
    assert index.lookup('hello') == set()

def test_add_then_lookup_single_word():
    index = TextIndex()
    index.add(1, 'hello')
    assert index.lookup('hello') == {1}

def test_add_indexes_every_word_in_the_text():
    # one field value produces multiple index entries
    index = TextIndex()
    index.add(1, 'the quick brown fox')
    assert index.lookup('quick') == {1}
    assert index.lookup('fox') == {1}
    assert index.lookup('the') == {1}

def test_tokenization_is_case_insensitive():
    index = TextIndex()
    index.add(1, 'Hello World')
    assert index.lookup('hello') == {1}
    assert index.lookup('world') == {1}

def test_lookup_is_a_copy_not_the_internal_set():
    index = TextIndex()
    index.add(1, 'hello')
    result = index.lookup('hello')
    result.add(999)
    assert index.lookup('hello') == {1}

def test_multiple_docs_sharing_a_word_both_returned():
    index = TextIndex()
    index.add(1, 'red apple')
    index.add(2, 'green apple')
    assert index.lookup('apple') == {1, 2}
    assert index.lookup('red') == {1}

# ---- removal ----

def test_remove_removes_doc_from_all_its_token():
    index = TextIndex()
    index.add(1, 'the quick brown fox')
    index.remove(1, 'the quick brown fox')
    assert index.lookup('quick') == set()
    assert index.lookup('fox') == set()

def test_remove_only_affects_the_given_doc():
    index = TextIndex()
    index.add(1, 'quick fox')
    index.add(2, 'quick rabit')
    index.remove(1, 'quick fox')
    assert index.lookup('quick') == {2}
    assert index.lookup('fox') == set()

def test_update_pattern_remove_old_then_add_new():
    index = TextIndex()
    index.add(1, 'red apple')

    index.remove(1, 'red apple')
    index.add(1, 'green apple')

    assert index.lookup('red') == set()
    assert index.lookup('green') == {1}
    assert index.lookup('apple') == {1}

def test_remove_nonexistent_doc_is_a_no_op():
    index = TextIndex()
    index.add(1, 'hello')
    index.remove(2, 'hello')
    assert index.lookup('hello') == {1}

def test_remove_last_doc_cleans_up_empty_bucket():
    index = TextIndex()
    index.add(1, 'hello')
    index.remove(1, 'hello')
    assert len(index) == 0

# ---- non-string values ----

def test_add_non_string_value_does_not_raise():
    index = TextIndex()
    index.add(1, 123)
    index.add(2, None)

def test_non_string_value_returned_as_candidate_for_any_lookup():
    index = TextIndex()
    index.add(1, 123)
    index.add(2, 'hello')
    assert index.lookup('hello') == {1, 2}
    assert index.lookup('anything') == {1}

def test_lookup_non_string_value_returns_only_unindexed_docs():
    index = TextIndex()
    index.add(1, 123)
    index.add(2, 'hello')
    assert index.lookup(456) == {1}


def test_remove_non_string_value_removes_from_fallback_set():
    index = TextIndex()
    index.add(1, 123)
    index.remove(1, 123)
    assert index.lookup('anything') == set()

# ---- edge cases in lookup ----

def test_lookup_with_no_extractable_tokens_returns_only_unindexed():
    index = TextIndex()
    index.add(1, 123)  # unindexed
    assert index.lookup('   !!!   ') == {1}

def test_lookup_with_multiple_words_raises_value_error():
    index = TextIndex()
    index.add(1, 'hello world')
    with pytest.raises(ValueError):
        index.lookup('hello world')

# ---- clear / len ----

def test_clear_removes_all_entries():
    index = TextIndex()
    index.add(1, 'hello world')
    index.add(2, 123)
    index.clear()
    assert index.lookup('hello') == set()
    assert len(index) == 0


def test_len_counts_distinct_tokens():
    index = TextIndex()
    index.add(1, 'red apple')
    index.add(2, 'red banana')
    assert len(index) == 3