"""
Owns the set of secondary indexes for a single table and keeps them in sync.

A :class:`~tinydb.table.Table` holds one ``IndexManager`` and notifies it of
every insert, update and remove so the indexes stay consistent with the data.
"""

from typing import Dict, Iterable, Mapping, Optional, Tuple

from .index import HashIndex, Index, TextIndex

# valid values for the 'kind' arg passed to create_index
_INDEX_CLASSES = {
    'hash' : HashIndex,
    'text' : TextIndex
}

# An index is identified by the (field, kind) pair it was created for.
_IndexKey = Tuple[str, str]

class IndexManager:
    """Registry of the indexes defined on a table, keyed by ``(field, kind)``."""

    def __init__(self) -> None:
        self._indexes: Dict[_IndexKey, Index] = {}

    def create_index(
            self,
            field: str,
            kind: str,
            documents: Iterable[Tuple[int, Mapping]],
            rebuild: bool = False
    ) -> None:
        """
        Build an index over ``field`` and populate it from ``documents``.

        :param field: the document field to index
        :param kind: the index type, one of ``'hash'`` or ``'text'``
        :param documents: ``(doc_id, document)`` pairs to index initially
        :param rebuild: if ``True``, rebuild an already existing index;
                        otherwise an existing index is left untouched
        :raises ValueError: if ``kind`` is not a known index type
        """
        if kind not in _INDEX_CLASSES:
            raise ValueError(
                f"Unknow index kind {kind!r}, expected one of "
                f"{sorted(_INDEX_CLASSES)}"
            )
        
        key = (field, kind)

        if key in self._indexes and not rebuild:
            return

        index = _INDEX_CLASSES[kind]()

        # Only documents that actually carry the field get indexed.
        for doc_id, document in documents:
            if field in document:
                index.add(doc_id, document[field])

        self._indexes[key] = index

    def has_index(self, field: str, kind: str) -> bool:
        """Return whether an index of ``kind`` exists on ``field``."""
        return (field, kind) in self._indexes

    def get_index(self, field: str, kind: str) -> Optional[Index]:
        """Return the index of ``kind`` on ``field``, or ``None`` if absent."""
        return self._indexes.get((field, kind))

    def on_insert(self, doc_id: int, document: Mapping) -> None:
        """Add ``document`` to every index that covers one of its fields."""
        for (field, _kind), index in self._indexes.items():
            if field in document:
                index.add(doc_id, document[field])

    def on_remove(self, doc_id: int, document: Mapping) -> None:
        """Remove ``document`` from every index that covers one of its fields."""
        for (field, _kind), index in self._indexes.items():
            if field in document:
                index.remove(doc_id, document[field])

    def on_update(
            self,
            doc_id: int,
            old_document: Mapping,
            new_document: Mapping,
    ) -> None:
        """Reconcile every index with a document's change from old to new."""
        for (field, _kind), index in self._indexes.items():
            old_present = field in old_document
            new_present = field in new_document

            if (
                old_present and new_present
                and old_document[field] == new_document[field]
            ):
                # Nothing to do -- same value before and after.
                continue

            if old_present:
                index.remove(doc_id, old_document[field])

            if new_present:
                index.add(doc_id, new_document[field])
    
    def clear_all(self) -> None:
        """Empty every index without removing the index definitions themselves."""
        for index in self._indexes.values():
            index.clear()
        

