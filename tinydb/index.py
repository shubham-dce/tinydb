"""
Secondary indexes used to speed up queries on a single field.

An index maps field values to the ``doc_id``\\ s that carry them, letting
:class:`~tinydb.table.Table` fetch candidate documents directly instead of
scanning the whole table.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Set

class Index(ABC):
    """
    Interface shared by all index types (:class:`HashIndex`, :class:`TextIndex`).

    An index is kept in sync with the table by the
    :class:`~tinydb.index_manager.IndexManager`, which forwards insert, update
    and remove events to the ``add``/``remove`` methods.
    """

    @abstractmethod
    def add(self, doc_id: int, value: Any) -> None:
        """Register ``doc_id`` under ``value`` (called when a document is inserted)."""
        raise NotImplementedError

    @abstractmethod
    def remove(self, doc_id: int, value: Any) -> None:
        """Drop ``doc_id`` from ``value`` (called when a document is removed or updated)."""
        raise NotImplementedError

    @abstractmethod
    def lookup(self, value: Any) -> Set[int]:
        """Return the set of candidate ``doc_id``\\ s matching ``value``."""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        """Discard all entries, resetting the index to an empty state."""
        raise NotImplementedError


class HashIndex(Index):
    """
    Exact-match index backed by a ``dict`` mapping each value to its doc_ids.

    Used for equality queries (``Query().field == value``).
    """

    def __init__(self) -> None:
        # Maps each hashable field value to the set of doc_ids holding it.
        self._index: Dict[Any, Set[int]] = {}

        # doc_ids whose value can't be hashed (e.g. a list or dict); these are
        # kept aside and always returned as candidates so no match is missed.
        self._unindexed_doc_ids: Set[int] = set()

    def add(self, doc_id: int, value: Any) -> None:
        try:
            hash(value)
        except TypeError:
            self._unindexed_doc_ids.add(doc_id)
            return
        
        self._index.setdefault(value, set()).add(doc_id)

    def remove(self, doc_id: int, value: Any) -> None:
        try:
            hash(value)
        except TypeError:
            # if value is not hashable then it goes to the unindexed store
            self._unindexed_doc_ids.discard(doc_id)
            return
        
        bucket = self._index.get(value)
        if bucket is None:
            return #nothing to remove
        
        bucket.discard(doc_id)

        # removing the empty sets
        if not bucket:
            del self._index[value]
        
    def lookup(self, value: Any) -> Set[int]:
        try:
            hash(value)
        except TypeError:
            # Unhashable query value: only unindexed docs can match.
            return set(self._unindexed_doc_ids)

        # Return a fresh set (union) so callers can't mutate our buckets.
        return self._index.get(value, set()) | self._unindexed_doc_ids

    def clear(self) -> None:
        self._index.clear()
        self._unindexed_doc_ids.clear()

    def __len__(self) -> int:
        # Number of distinct indexed values.
        return len(self._index)

import re

# Words are lowercased runs of letters/digits; everything else is a separator.
_TOKEN_PATTERN = re.compile(r'[a-z0-9]+')

def tokenize(text: str) -> Set[str]:
    """Split ``text`` into a set of lowercase word tokens."""
    return set(_TOKEN_PATTERN.findall(text.lower()))

class TextIndex(Index):
    """
    Full-text index mapping each word token to the doc_ids that contain it.

    Powers :meth:`Query.search_text <tinydb.queries.Query.search_text>`, which
    matches a single search word against tokenized string fields.
    """

    def __init__(self) -> None:
        # Maps each token to the set of doc_ids whose field contains it.
        self._index: Dict[str, Set[int]] = {}

        # doc_ids whose value is not a string and so can't be tokenized.
        self._unindexed_doc_ids: Set[int] = set()

    def add(self, doc_id: int, value: Any) -> None:
        if not isinstance(value, str):
            self._unindexed_doc_ids.add(doc_id)
            return
        
        for token in tokenize(value):
            self._index.setdefault(token, set()).add(doc_id)

    def remove(self, doc_id:int, value: Any) -> None:
        if not isinstance(value, str):
            self._unindexed_doc_ids.discard(doc_id)
            return
    
        for token in tokenize(value):
            bucket = self._index.get(token)
            if bucket is None:
                continue

            bucket.discard(doc_id)

            if not bucket:
                del self._index[token]

    def lookup(self, value: Any) -> Set[int]:
        """
        Return doc_ids containing the single word in ``value``.

        :raises ValueError: if ``value`` tokenizes to more than one word.
        """
        if not isinstance(value, str):
            return set(self._unindexed_doc_ids)

        tokens = tokenize(value)

        if not tokens:
            return set(self._unindexed_doc_ids)

        if len(tokens) > 1:
            raise ValueError(
                f'TextIndex.lookup() expects a single search term, got '
                f'{value!r} which tokenizes to multiple words: {tokens}'
            )
        
        token = next(iter(tokens))
        return self._index.get(token, set()) | self._unindexed_doc_ids
    
    def clear(self) -> None:
        self._index.clear()
        self._unindexed_doc_ids.clear()

    def __len__(self) -> int:
        return len(self._index)


