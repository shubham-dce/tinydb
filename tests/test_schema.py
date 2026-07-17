import pytest

from tinydb.schema import validate_schema, SchemaValidationError, Optional_


class TestValidateSchema:

    def test_valid_documents_pass_silently(self):

        docs = [{'name': 'Alice', 'age': 30}, {'name': 'Bob', 'age': 25}]

        validate_schema(docs, {'name': str, 'age': int})

    def test_missing_required_field_raises(self):

        docs = [{'name': 'Alice'}]

        with pytest.raises(SchemaValidationError) as exc_info:
            validate_schema(docs, {'name': str, 'age': int})

        assert 'age' in str(exc_info.value)

    def test_none_value_for_required_field_raises(self):

        docs = [{'name': 'Alice', 'age': None}]

        with pytest.raises(SchemaValidationError):
            validate_schema(docs, {'name': str, 'age': int})

    def test_optional_field_may_be_missing_or_none(self):

        docs = [{'name': 'Alice'}, {'name': 'Bob', 'age': None}]

        validate_schema(docs, {'name': str, 'age': Optional_(int)})

    def test_wrong_type_raises(self):

        docs = [{'name': 'Alice', 'age': 'thirty'}]

        with pytest.raises(SchemaValidationError) as exc_info:
            validate_schema(docs, {'name': str, 'age': int})

        assert 'age' in str(exc_info.value)

    def test_tuple_of_types_allowed(self):

        docs = [{'value': 1}, {'value': 1.5}]

        validate_schema(docs, {'value': (int, float)})

    def test_multiple_errors_collected_in_one_report(self):

        docs = [
            {'name': 'Alice', 'age': 'thirty'},  # wrong type
            {'age': 25},                          # missing name
        ]

        with pytest.raises(SchemaValidationError) as exc_info:
            validate_schema(docs, {'name': str, 'age': int})

        assert len(exc_info.value.errors) == 2

    def test_extra_fields_allowed_by_default(self):

        docs = [{'name': 'Alice', 'extra': 'field'}]

        validate_schema(docs, {'name': str})

    def test_extra_fields_rejected_when_disallowed(self):

        docs = [{'name': 'Alice', 'extra': 'field'}]

        with pytest.raises(SchemaValidationError):
            validate_schema(docs, {'name': str}, allow_extra_fields=False)
