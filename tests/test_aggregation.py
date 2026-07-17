import pytest
from tinydb import TinyDB, where
from tinydb.storages import MemoryStorage

from tinydb.aggregation import Aggregator, AggregationError

@pytest.fixture
def db():

    db_ = TinyDB(storage=MemoryStorage)
    yield db_
    db_.close()


class TestLookup:
    def test_basic_one_to_many_join(self, db):
        users = db.table('users')
        orders = db.table('orders')

        users.insert({'id' : 1, 'name': 'Alice'})
        users.insert({'id' : 2, 'name': 'Bob'})
        orders.insert({'user_id' : 1, 'item': 'Widget'})
        orders.insert({'user_id' : 1, 'item': 'Gadget'})
        orders.insert({'user_id' : 2, 'item': 'Gizmo'})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from' : 'orders',
                'localField' : 'id',
                'foreignField' : 'user_id',
                'as' : 'orders'
            }}
        ])

        by_name = {doc['name']: doc for doc in result}
        assert {o['item'] for o in by_name['Alice']['orders']} == {'Widget', 'Gadget'}
        assert [o['item'] for o in by_name['Bob']['orders']] == ['Gizmo']

    def test_no_match_is_left_outer_join(self, db):
        db.table('users').insert({'id' : 1, 'name': 'Alice'})
        db.table('orders')

        result = Aggregator(db).aggregate('users', [
            { '$lookup' : {
                'from' : 'orders', 'localField': 'id',
                'foreignField' : 'user_id', 'as' : 'orders',
            }},
        ])

        assert result[0]['orders'] == []

    def test_missing_local_field_matches_missing_foreign_fielf(self, db):
        # source and destination tables both have missing fields
        users = db.table('users')
        orders = db.table('orders')

        users.insert({'name' : 'NoId'})
        orders.insert({'item' : 'Orphan order'})
        orders.insert({'user_id': 1, 'item' : 'Belongs to someone else'})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from': 'orders', 'localField': 'id',
                'foreignField': 'user_id', 'as': 'orders',
            }},
        ])

        assert [o['item'] for o in result[0]['orders']] == ['Orphan order']

    def test_type_mismatch_does_not_match_and_does_not_raise(self, db):
        # No implicit type coercion: int 1 and str "1" are different keys
        db.table('users').insert({'id': 1, 'name': 'Alice'})
        db.table('orders').insert({'user_id': '1', 'item': 'Mismatched type'})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from': 'orders', 'localField': 'id',
                'foreignField': 'user_id', 'as': 'orders',
            }},
        ])

        assert result[0]['orders'] == []

    def test_missing_required_keys_raises(self, db):
        # A malformed stage definition (missing 'foreignField'/'as') should fail loudly — that's a programmer mistake, not data.
        db.table('users').insert({'id': 1})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('users', [
                {'$lookup': {'from': 'orders', 'localField': 'id'}},
            ])


# ---- $group stage ----

class TestGroup:

    def test_group_by_field_with_sum(self, db):
        # bucket docs by each region and then sum up their sales
        sales = db.table('sales')
        sales.insert({'region': 'east', 'amount': 10})
        sales.insert({'region': 'east', 'amount': 5})
        sales.insert({'region': 'west', 'amount': 7})

        result = Aggregator(db).aggregate(
            'sales',
            [
                {'$group' : {
                    '_id' : '$region',
                    'total' : {'$sum' : '$amount'},
                }},
            ]
        )

        totals = {doc['_id']: doc['total'] for doc in result}
        assert totals == {'east' : 15, 'west' : 7}

    def test_group_missing_key_field_forms_none_bucket(self, db):
        # missing key treated as None
        sales = db.table('sales')
        sales.insert({'region': 'east', 'amount': 10})
        sales.insert({'amount': 3})  # no 'region' key

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': '$region', 'total': {'$sum': '$amount'}}},
        ])

        totals = {doc['_id']: doc['total'] for doc in result}
        assert totals == {'east': 10, None: 3}

    def test_sum_skips_missing_and_none_values_gracefully(self, db):
        sales = db.table('sales')
        sales.insert({'region': 'east', 'amount': 10})
        sales.insert({'region': 'east', 'amount': None})
        sales.insert({'region': 'east'})  # 'amount' missing

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': '$region', 'total': {'$sum': '$amount'}}},
        ])

        assert result[0]['total'] == 10

    def test_sum_raises_on_non_numeric_value(self, db):
        # raises when a wrong-typed value is encountered
        sales = db.table('sales')
        sales.insert({'region': 'east', 'amount': 10})
        sales.insert({'region': 'east', 'amount': 'not-a-number'})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('sales', [
                {'$group': {'_id': '$region', 'total': {'$sum': '$amount'}}},
            ])

    def test_avg_min_max(self, db):
        # Three more numeric accumulators, all evaluated in the same
        # group at once, to check they don't interfere with each other.
        sales = db.table('sales')
        for amount in (10, 20, 30):
            sales.insert({'region': 'east', 'amount': amount})

        result = Aggregator(db).aggregate('sales', [
            {'$group': {
                '_id': '$region',
                'avg': {'$avg': '$amount'},
                'min': {'$min': '$amount'},
                'max': {'$max': '$amount'},
            }},
        ])[0]

        assert result['avg'] == 20
        assert result['min'] == 10
        assert result['max'] == 30

    def test_push_includes_none_values(self, db):
        # $push just collects every value as-is, in document order -
        # including None. Unlike $sum, it has no reason to skip or
        # reject anything, since it's not doing arithmetic.
        sales = db.table('sales')
        sales.insert({'region': 'east', 'note': 'ok'})
        sales.insert({'region': 'east', 'note': None})

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': '$region', 'notes': {'$push': '$note'}}},
        ])[0]

        assert result['notes'] == ['ok', None]

    def test_add_to_set_deduplicates(self, db):
        # $addToSet is like $push, but drops duplicate values.
        sales = db.table('sales')
        for item in ('a', 'a', 'b'):
            sales.insert({'region': 'east', 'item': item})

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': '$region', 'items': {'$addToSet': '$item'}}},
        ])[0]

        assert sorted(result['items']) == ['a', 'b']

    def test_count_accumulator(self, db):
        # $count just counts how many documents ended up in each group -
        # it doesn't look at any particular field.
        sales = db.table('sales')
        sales.insert({'region': 'east'})
        sales.insert({'region': 'east'})
        sales.insert({'region': 'west'})

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': '$region', 'n': {'$count': {}}}},
        ])

        counts = {doc['_id']: doc['n'] for doc in result}
        assert counts == {'east': 2, 'west': 1}

    def test_group_everything_with_id_none(self, db):
        # Passing a literal None (not a field reference string) for '_id'
        # means "don't split into groups at all - one big group total".
        sales = db.table('sales')
        sales.insert({'amount': 1})
        sales.insert({'amount': 2})

        result = Aggregator(db).aggregate('sales', [
            {'$group': {'_id': None, 'total': {'$sum': '$amount'}}},
        ])

        assert result == [{'_id': None, 'total': 3}]

    def test_group_requires_id_key(self, db):
        # Forgetting '_id' entirely is a stage-definition mistake, not
        # a data issue, so it should raise immediately and clearly.
        db.table('sales').insert({'amount': 1})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('sales', [
                {'$group': {'total': {'$sum': '$amount'}}},
            ])


class TestUnwind:

    def test_basic_unwind(self, db):
        db.table('t').insert({'name': 'a', 'tags': ['x', 'y']})

        result = Aggregator(db).aggregate('t', [{'$unwind': '$tags'}])

        assert [d['tags'] for d in result] == ['x', 'y']
        assert all(d['name'] == 'a' for d in result)

    def test_empty_array_dropped_by_default(self, db):
        db.table('t').insert({'name': 'a', 'tags': []})

        result = Aggregator(db).aggregate('t', [{'$unwind': '$tags'}])

        assert result == []

    def test_missing_field_dropped_by_default(self, db):
        db.table('t').insert({'name': 'a'})

        result = Aggregator(db).aggregate('t', [{'$unwind': '$tags'}])

        assert result == []

    def test_preserve_null_and_empty_arrays(self, db):
        
        db.table('t').insert({'name': 'a', 'tags': []})
        db.table('t').insert({'name': 'b'})

        result = Aggregator(db).aggregate('t', [
            {'$unwind': {'path': '$tags', 'preserveNullAndEmptyArrays': True}},
        ])

        assert len(result) == 2
        assert all(d['tags'] is None for d in result)

    def test_non_array_field_raises(self, db):
        db.table('t').insert({'name': 'a', 'tags': 'not-a-list'})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('t', [{'$unwind': '$tags'}])

class TestMatch:

    def test_match_keeps_only_documents_satisfying_query(self, db):
        
        t = db.table('t')
        t.insert({'n': 1})
        t.insert({'n': 2})

        result = Aggregator(db).aggregate('t', [{'$match': where('n') > 1}])

        assert [d['n'] for d in result] == [2]


class TestProject:

    def test_include_keeps_only_listed_fields(self, db):
        
        db.table('t').insert({'a': 1, 'b': 2, 'c': 3})

        result = Aggregator(db).aggregate('t', [{'$project': {'a': 1}}])

        assert result == [{'a': 1}]

    def test_exclude_drops_only_listed_fields(self, db):
        
        db.table('t').insert({'a': 1, 'b': 2, 'c': 3})

        result = Aggregator(db).aggregate('t', [{'$project': {'b': 0}}])

        assert result == [{'a': 1, 'c': 3}]

    def test_rename_field_using_field_reference(self, db):
        
        db.table('t').insert({'old_name': 'x'})

        result = Aggregator(db).aggregate('t', [
            {'$project': {'new_name': '$old_name'}},
        ])

        assert result == [{'new_name': 'x'}]

    def test_mixing_include_and_exclude_raises(self, db):
       
        db.table('t').insert({'a': 1, 'b': 2})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('t', [{'$project': {'a': 1, 'b': 0}}])


class TestSort:

    def test_sort_ascending_and_descending(self, db):
        t = db.table('t')
        t.insert({'n': 3})
        t.insert({'n': 1})
        t.insert({'n': 2})

        # 1 means ascending, -1 means descending - same convention as
        # MongoDB's $sort.
        asc = Aggregator(db).aggregate('t', [{'$sort': {'n': 1}}])
        desc = Aggregator(db).aggregate('t', [{'$sort': {'n': -1}}])

        assert [d['n'] for d in asc] == [1, 2, 3]
        assert [d['n'] for d in desc] == [3, 2, 1]

    def test_missing_sort_field_sorts_first(self, db):
        # A document missing the sort field is treated the same way as
        # our other "missing" rules
        t = db.table('t')
        t.insert({'n': 2})
        t.insert({})  # no 'n' field 

        result = Aggregator(db).aggregate('t', [{'$sort': {'n': 1}}])

        assert 'n' not in result[0]
        assert result[1]['n'] == 2


class TestLimitAndSkip:

    def test_limit_and_skip_together(self, db):
        
        t = db.table('t')
        for i in range(5):
            t.insert({'n': i})

        result = Aggregator(db).aggregate('t', [
            {'$sort': {'n': 1}},
            {'$skip': 1},
            {'$limit': 2},
        ])

        assert [d['n'] for d in result] == [1, 2]


class TestStageErrors:

    def test_unsupported_stage_name_raises(self, db):
        db.table('t').insert({'a': 1})

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('t', [{'$doesNotExist': {}}])

    def test_stage_with_more_than_one_key_raises(self, db):
       
        db.table('t').insert({'a': 1})
        bad_stage = {'$match': where('a') == 1, '$sort': {'a': 1}}

        with pytest.raises(AggregationError):
            Aggregator(db).aggregate('t', [bad_stage])

# ---- end to end test for pipeline ---- 

class TestEndToEnd:

    def test_lookup_unwind_group_sort(self, db):
        
        users = db.table('users')
        orders = db.table('orders')

        users.insert({'id': 1, 'name': 'Alice'})
        users.insert({'id': 2, 'name': 'Bob'})
        orders.insert({'user_id': 1, 'amount': 10})
        orders.insert({'user_id': 1, 'amount': 5})
        orders.insert({'user_id': 2, 'amount': 7})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from': 'orders', 'localField': 'id',
                'foreignField': 'user_id', 'as': 'orders',
            }},
            {'$unwind': '$orders'},
            {'$group': {'_id': '$name', 'order_count': {'$count': {}}}},
            {'$sort': {'_id': 1}},
        ])

        assert result == [
            {'_id': 'Alice', 'order_count': 2},
            {'_id': 'Bob', 'order_count': 1},
        ]

    def test_users_with_no_orders_are_dropped_after_unwind(self, db):
       
        users = db.table('users')
        orders = db.table('orders')
        users.insert({'id': 1, 'name': 'Alice'})
        users.insert({'id': 2, 'name': 'NoOrders'})
        orders.insert({'user_id': 1, 'amount': 10})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from': 'orders', 'localField': 'id',
                'foreignField': 'user_id', 'as': 'orders',
            }},
            {'$unwind': '$orders'},
        ])

        assert len(result) == 1
        assert result[0]['name'] == 'Alice'

    def test_realistic_messy_dataset_end_to_end(self, db):
        
        users = db.table('users')
        orders = db.table('orders')

        users.insert({'id': 1, 'name': 'Alice'})
        users.insert({'id': 2, 'name': 'Bob'})
        users.insert({'name': 'Ghost'})               # no 'id' 
        orders.insert({'user_id': 1, 'amount': 10})
        orders.insert({'user_id': 1, 'amount': None})  # None amount
        orders.insert({'user_id': '2', 'amount': 99})  # type mismatch
        orders.insert({'user_id': 2, 'amount': 3})

        result = Aggregator(db).aggregate('users', [
            {'$lookup': {
                'from': 'orders', 'localField': 'id',
                'foreignField': 'user_id', 'as': 'orders',
            }},
            
            {'$unwind': {'path': '$orders', 'preserveNullAndEmptyArrays': True}},
            {'$group': {
                '_id': '$name',
                'order_count': {'$count': {}},
            }},
            {'$sort': {'_id': 1}},
        ])

        counts = {doc['_id']: doc['order_count'] for doc in result}
        # Alice: 2 orders matched (the amount=10 one and the None one -
        # $count doesn't care about the amount field's validity at all).
        assert counts['Alice'] == 2
        # Bob: only 1 order matched - the type-mismatched '2' string
        # never matched his int id 2, so that order is invisible to him.
        assert counts['Bob'] == 1
        # preserved by $unwind despite having zero real orders,
        # counted as exactly 1 "row" (the None placeholder).
        assert counts['Ghost'] == 1
