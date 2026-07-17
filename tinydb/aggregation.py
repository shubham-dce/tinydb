"""
A MongoDB-style aggregation pipeline for TinyDB.

An :class:`Aggregator` runs a list of pipeline *stages* (``$lookup``,
``$group``, ``$unwind``, ``$match``, ``$project``, ``$sort``, ``$limit``,
``$skip``) over a table, feeding the output of each stage into the next:

>>> Aggregator(db).aggregate('users', [
...     {'$lookup': {
...         'from': 'orders', 'localField': 'id',
...         'foreignField': 'user_id', 'as': 'orders',
...     }},
...     {'$unwind': '$orders'},
...     {'$group': {'_id': '$name', 'order_count': {'$count': {}}}},
... ])

For opt-in document schema validation, see :mod:`tinydb.schema`.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Union

from .table import Table

__all__ = (
    'Aggregator',
    'AggregationError',
)

# Sentinel used to tell "field is absent" apart from "field is present
# and set to None". Needed because several stages (e.g. $lookup,
# $group) treat those two cases the same way, but still need to
# distinguish them from a field that is genuinely absent vs. one whose
# value happens to be None.
_MISSING = object()


class AggregationError(Exception):
    """
    Raised when a pipeline stage is malformed, e.g. a required key is
    missing from a stage's spec, or an unknown stage name is used.

    This signals a mistake in how the pipeline was written, not a
    problem with the underlying data.
    """
    pass


def _get_field(document: Mapping, field: str) -> Any:
    """Return ``document[field]``, or ``_MISSING`` if it isn't set."""
    if isinstance(document, Mapping) and field in document:
        return document[field]
    return _MISSING


def _normalize(value: Any) -> Any:
    """Collapse ``_MISSING`` to ``None`` so both sentinels can be
    compared/used interchangeably (e.g. as a $lookup/$group key)."""
    return None if value is _MISSING else value


def _resolve(document: Mapping, expr: Any) -> Any:
    """
    Evaluate an expression against a document.

    A string starting with ``$`` is a field reference (``'$name'`` reads
    ``document['name']``); anything else is treated as a literal value.
    """
    if isinstance(expr, str) and expr.startswith('$'):
        return _get_field(document, expr[1:])
    return expr


def _stage_lookup(
    documents: list[dict],
    spec: Mapping,
    aggregator: 'Aggregator',
) -> list[dict]:
    """
    Implements ``$lookup``: a left outer join against another table,
    matching on equality of ``localField``/``foreignField`` only (no
    arbitrary join conditions).

    Expected shape of `spec`::

        {
            'from': 'orders',            # name of the table to join against
            'localField': 'id',          # field on the CURRENT documents
            'foreignField': 'user_id',   # field on the OTHER table's documents
            'as': 'orders',              # name of the new array field to add
        }
    """

    required_keys = {'from', 'localField', 'foreignField', 'as'} # required keys in spec
    missing_keys = required_keys - spec.keys() # gives a set of the missing keys
    if missing_keys:
        raise AggregationError(
            f'$lookup is missing required key(s): {missing_keys}'
        )

    foreign_table = aggregator._resolve_table(spec['from'])
    foreign_documents = list(foreign_table.all()) # get all the documents from the foreign table

    # Bucket the foreign documents by their join key up front so each
    # local document only needs an O(1) dict lookup instead of scanning
    # the whole foreign table.
    index: dict[Any, list[Mapping]] = {}
    for foreign_doc in foreign_documents:
        key = _normalize(_get_field(foreign_doc, spec['foreignField']))
        index.setdefault(key, []).append(foreign_doc)

    as_field = spec['as']
    result = []
    for document in documents:
        key = _normalize(_get_field(document, spec['localField']))
        matches = index.get(key, [])

        new_document = dict(document)
        # storing the result of the matches in the new field with the label specifiec by spec['as']
        new_document[as_field] = [dict(match) for match in matches]
        #appending the results to the original document
        result.append(new_document)

    return result


def _stage_unwind(documents: list[dict], spec: Any) -> list[dict]:
    """
    Implements ``$unwind``: turns an array field into one document per
    element (like a flat-map). ``spec`` is either a field reference
    string (``'$tags'``), or a mapping ``{'path': '$tags',
    'preserveNullAndEmptyArrays': bool}`` to control what happens to
    documents where the field is missing, None, or an empty array -
    by default they're dropped; with the flag set, one document is kept
    with the field set to None.
    """
    if isinstance(spec, str):
        path = spec
        preserve = False
    else:
        path = spec['path']
        preserve = spec.get('preserveNullAndEmptyArrays', False)


    field_name = path[1:] if path.startswith('$') else path

    result = []
    for document in documents:
        value = _get_field(document, field_name)
        is_empty_array = isinstance(value, list) and len(value) == 0

        if value is _MISSING or value is None or is_empty_array:
            if preserve:
                new_document = dict(document)
                new_document[field_name] = None
                result.append(new_document)
            continue

        if not isinstance(value, list):
            raise AggregationError(
                f'$unwind: field {path!r} is not an array '
                f'(got {type(value).__name__})'
            )

        for element in value:
            new_document = dict(document)
            new_document[field_name] = element
            result.append(new_document)

    return result


def _stage_match(documents: list[dict], cond: Any) -> list[dict]:
    """Implements ``$match``: keeps only documents for which the given
    query (any TinyDB ``QueryLike``/callable) returns truthy."""
    return [document for document in documents if cond(document)]


def _stage_project(documents: list[dict], spec: Mapping) -> list[dict]:
    """
    Implements ``$project``: reshapes each document by either including
    or excluding fields (the two can't be mixed, except ``_id`` may
    always be excluded alongside an inclusion spec). An inclusion value
    of ``1``/``True`` keeps the field as-is; any other value is
    evaluated with :func:`_resolve`, which allows renaming
    (``{'new_name': '$old_name'}``) or computing literal values.
    """
    exclusions = { key for key, value in spec.items() if value in (0, False) and key != '_id'}
    inclusions = { key: value for key, value in spec.items() if key not in exclusions}

    if exclusions and inclusions:
        raise AggregationError(
            '$project cannot mix field inclusion and exclusion'
            '(except for _id)'
        )

    result = []
    for document in documents:
        if exclusions:
            new_document = {key: value for key, value in document.items() if key not in exclusions}
        else:
            new_document = {}
            for output_field, field_spec in inclusions.items():
                if field_spec in (1, True):
                    value = _get_field(document, output_field)
                else:
                    value = _resolve(document, field_spec)
                if value is not _MISSING:
                    new_document[output_field] = value
        result.append(new_document)

    return result


def _stage_sort(documents: list[dict], spec: Mapping) -> list[dict]:
    """
    Implements ``$sort``: orders documents by one or more fields.
    ``spec`` maps field name to direction (``1`` ascending, ``-1``
    descending), applied in the given order. Missing/None values sort
    before any real value, regardless of direction. Sorting is stable
    and applied one field at a time (in reverse) so earlier keys remain
    the primary sort criteria.
    """
    sorted_documents = list(documents)

    for field, direction in reversed(list(spec.items())):
        def sort_key(document, field = field):
            value = _normalize(_get_field(document, field))
            return (0, None) if value is None else (1, value)

        sorted_documents = sorted(sorted_documents, key=sort_key, reverse=(direction == -1))

    return sorted_documents


def _stage_limit(documents: list[dict], n: int) -> list[dict]:
    """Implements ``$limit``: keeps at most the first ``n`` documents."""
    return documents[:n]


def _stage_skip(documents: list[dict], n: int) -> list[dict]:
    """Implements ``$skip``: drops the first ``n`` documents."""
    return documents[n:]


Numeric = Union[int, float]


def _as_number(value: Any, *, accumulator: str, field: str) -> Union[Numeric, None]:
    """
    Coerce a resolved value for use by a numeric accumulator (``$sum``,
    ``$avg``). Missing/None values become None so callers can skip them;
    anything else that isn't an ``int``/``float`` (booleans excluded,
    since ``bool`` is a subtype of ``int``) raises.
    """
    if value is _MISSING or value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AggregationError(
            f'{accumulator}: expected a numeric value for {field!r} but got {type(value).__name__} ({value!r})'
        )

    return value


def _accumulate(accumulator_spec: Mapping, group_documents: list[dict]) -> Any:
    """
    Evaluate one accumulator (e.g. ``{'$sum': '$amount'}``) over every
    document in a single ``$group`` bucket, and return the resulting
    value for that group's output field.

    Supported accumulators:
      - ``$sum``/``$avg``: numeric only; missing/None values are skipped.
      - ``$min``/``$max``: any comparable value; missing/None are ignored.
      - ``$push``: collects every resolved value, including None.
      - ``$addToSet``: like $push, but drops duplicates.
      - ``$count``: number of documents in the group (operand is ignored).
    """
    if len(accumulator_spec) != 1:
        raise AggregationError(
            f'Accumulator must have exactly one operator, '
            f'got {list(accumulator_spec.keys())}'
        )

    (op, operand), = accumulator_spec.items()
    if op == '$sum':
        total: Numeric = 0
        for doc in group_documents:
            num = _as_number(_resolve(doc, operand), accumulator='$sum', field=str(operand))
            if num is not None:
                total += num
        return total

    if op == '$avg':
        numbers: list[Numeric] = []
        for doc in group_documents:
            num = _as_number(_resolve(doc, operand), accumulator='$avg', field=str(operand))
            if num is not None:
                numbers.append(num)
        return sum(numbers) / len(numbers) if numbers else None

    if op in ('$min', '$max'):
        values = [
            v for v in (_resolve(doc, operand) for doc in group_documents)
            if v is not _MISSING and v is not None
        ]
        if not values:
            return None
        return min(values) if op == '$min' else max(values)

    if op == '$push':
        return [_normalize(_resolve(doc, operand)) for doc in group_documents]

    if op == '$addToSet':
        seen: list[Any] = []
        for doc in group_documents:
            value = _normalize(_resolve(doc, operand))
            if value not in seen:
                seen.append(value)
        return seen

    if op == '$count':
        return len(group_documents)

    raise AggregationError(f'Unsupported accumulator: {op!r}')


def _stage_group(documents: list[dict], spec: Mapping) -> list[dict]:
    """
    Implements ``$group``: buckets documents by ``spec['_id']`` (a field
    reference, a literal, or ``None`` to form a single group over
    everything), then evaluates every other key in ``spec`` as an
    accumulator over each bucket.

    Expected shape of `spec`::

        {
            '_id': '$region',                    # what to group by
            'total': {'$sum': '$amount'},         # an accumulator, ...
            'count': {'$count': {}},              # ... any number of them
        }

    Groups are emitted in first-seen order. List keys (e.g. grouping by
    an array field) are made hashable via a tuple, but the original
    (unhashed) key is what ends up in the output's ``_id``.
    """
    if '_id' not in spec:
        raise AggregationError("$group requires an '_id' key")

    id_expr = spec['_id']
    accumulators = {key : value for key, value in spec.items() if key != '_id'}

    groups: dict[Any, list[dict]] = {}
    group_order: list[tuple[Any, Any]] = []

    for document in documents:
        key = _normalize(_resolve(document, id_expr))
        hashable_key = tuple(key) if isinstance(key, list) else key

        if hashable_key not in groups:
            groups[hashable_key] = []
            group_order.append((hashable_key, key))

        groups[hashable_key].append(document)


    result = []
    for hashable_key, original_key in group_order:
        group_documents = groups[hashable_key]
        new_document: dict[str, Any] = {'_id': original_key}

        for output_field, accumulator_spec in accumulators.items():
            new_document[output_field] = _accumulate(accumulator_spec, group_documents)

        result.append(new_document)

    return result


class Aggregator:
    """
    Runs MongoDB-style aggregation pipelines against tables in a
    :class:`~tinydb.database.TinyDB` instance.

    Supported stages: ``$lookup``, ``$group``, ``$unwind``, ``$match``,
    ``$project``, ``$sort``, ``$limit``, ``$skip``.
    """

    def __init__(self, db):
        self.db = db

    def _resolve_table(self, table: Union[str, Table]) -> Table:
        """Accept either a table name or an already-resolved ``Table``."""
        if isinstance(table, Table):
            return table
        return self.db.table(table)

    def aggregate(self, table: Union[str, Table], pipeline: Sequence[Mapping]) -> list[dict]:
        """
        Run ``pipeline`` against ``table`` and return the resulting
        documents. Each stage's output becomes the next stage's input;
        the initial input is every document currently in ``table``.

        Each stage must be a single-key mapping, e.g.
        ``{'$match': where('n') > 1}``. Raises :class:`AggregationError`
        for a malformed or unsupported stage.
        """

        # creating a list of all the documents available in the specified table
        documents: list[dict] = [dict(doc) for doc in self._resolve_table(table).all()]


        for stage in pipeline:
            if len(stage) != 1:
                raise AggregationError(
                    f'Pipeline stage must have exactly one operator, '
                    f'got {list(stage.keys())}'
                )

            (stage_name, stage_spec), = stage.items()

            if stage_name == '$lookup':
                documents = _stage_lookup(documents, stage_spec, self)
            elif stage_name == '$group':
                documents = _stage_group(documents, stage_spec)
            elif stage_name == '$unwind':
                documents = _stage_unwind(documents, stage_spec)
            elif stage_name == '$match':
                documents = _stage_match(documents, stage_spec)
            elif stage_name == '$project':
                documents = _stage_project(documents, stage_spec)
            elif stage_name == '$sort':
                documents = _stage_sort(documents, stage_spec)
            elif stage_name == '$limit':
                documents = _stage_limit(documents, stage_spec)
            elif stage_name == '$skip':
                documents = _stage_skip(documents, stage_spec)
            else:
                raise AggregationError(f'Unsupported pipeline stage: {stage_name!r}')

        return documents
