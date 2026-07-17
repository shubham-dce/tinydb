"""
Opt-in schema validation for TinyDB documents.

This is independent of :mod:`tinydb.aggregation` and can be used on its
own, e.g. to validate documents before or after running a pipeline:

>>> from tinydb.schema import validate_schema, Optional_
>>> validate_schema(
...     db.table('users').all(),
...     {'id': int, 'name': str, 'nickname': Optional_(str)},
... )
"""

from collections.abc import Iterable, Mapping
from typing import Any, Union

__all__ = (
    'validate_schema',
    'Optional_',
    'SchemaValidationError',
)

# Sentinel used to tell "field is absent" apart from "field is present
# and set to None".
_MISSING = object()


def _get_field(document: Mapping, field: str) -> Any:
    """Return ``document[field]``, or ``_MISSING`` if it isn't set."""
    if isinstance(document, Mapping) and field in document:
        return document[field]
    return _MISSING


class SchemaValidationError(Exception):
    """
    Raised by :func:`validate_schema` when one or more documents don't
    match the given schema.

    All violations are collected first and reported together via
    ``self.errors`` (one human-readable message per violation) instead of
    raising on the first mismatch found.
    """

    def __init__(self, errors: list[str]):
        self.errors = errors
        message = f'{len(errors)} schema validation error(s):\n' + \
            '\n'.join(f'  - {err}' for err in errors)
        super().__init__(message)


class Optional_:
    """
    Marks a schema field as optional, allowing it to be missing or
    ``None`` on a document.

    Use it in a schema mapping instead of a bare type or tuple of types:

    >>> {'nickname': Optional_(str)}
    """

    def __init__(self, type_: Union[type, tuple[type, ...]]):
        self.type_ = type_


def validate_schema(
    documents: Iterable[Mapping],
    schema: Mapping[str, Any],
    *,
    allow_extra_fields: bool = True,
) -> None:
    """
    Validate that every document matches ``schema``.

    ``schema`` maps field names to an expected type, a tuple of
    acceptable types, or an :class:`Optional_` wrapping either of those.
    Fields not listed in ``schema`` are ignored unless
    ``allow_extra_fields`` is ``False``, in which case they're reported
    as errors.

    Raises :class:`SchemaValidationError` (with every violation found
    across all documents, not just the first) if validation fails.
    """
    errors: list[str] = []

    for index, document in enumerate(documents):
        doc_id = getattr(document, 'doc_id', index)

        for field, expected in schema.items():
            is_optional = isinstance(expected, Optional_)
            raw_types = expected.type_ if is_optional else expected
            expected_types: tuple[type, ...] = (
                (raw_types,) if isinstance(raw_types, type) else raw_types
            )

            value = _get_field(document, field)

            if value is _MISSING or value is None:
                if not is_optional:
                    reason = 'missing' if value is _MISSING else 'None'
                    errors.append(
                        f'document {doc_id}: field {field!r} is {reason} '
                        f'but is required'
                    )
                # Whether optional or not, there's no type to check
                # against a missing/None value, so move on to the next
                # field.
                continue

            if not isinstance(value, expected_types):
                type_names = ' or '.join(t.__name__ for t in expected_types)
                errors.append(
                    f'document {doc_id}: field {field!r} expected type '
                    f'{type_names} but got {type(value).__name__} '
                    f'({value!r})'
                )

        if not allow_extra_fields:
            extra_fields = set(document.keys()) - set(schema.keys())
            if extra_fields:
                errors.append(
                    f'document {doc_id}: unexpected field(s) '
                    f'{", ".join(sorted(map(repr, extra_fields)))}'
                )

    if errors:
        raise SchemaValidationError(errors)
