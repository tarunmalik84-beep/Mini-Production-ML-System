import pytest
from pydantic import ValidationError

from serving.schemas import MAX_BATCH, BatchIn, TransactionIn


def test_valid_payload_parses(valid_payload):
    t = TransactionIn(**valid_payload)
    assert t.Amount == 120.5 and t.V1 == 0.1


@pytest.mark.parametrize("field", ["Amount", "Time", "V14"])
def test_missing_required_field_rejected(valid_payload, field):
    valid_payload.pop(field)
    with pytest.raises(ValidationError):
        TransactionIn(**valid_payload)


def test_null_pca_feature_allowed(valid_payload):
    valid_payload["V3"] = None
    assert TransactionIn(**valid_payload).V3 is None


@pytest.mark.parametrize("field,value", [("Amount", -1.0), ("Amount", 5e6), ("Time", -5),
                                         ("V1", 1e6), ("Amount", "abc"), ("Amount", float("nan")),
                                         ("V2", float("inf"))])
def test_out_of_range_or_bad_type_rejected(valid_payload, field, value):
    valid_payload[field] = value
    with pytest.raises(ValidationError):
        TransactionIn(**valid_payload)


def test_unknown_field_rejected(valid_payload):
    valid_payload["ammount"] = 10
    with pytest.raises(ValidationError):
        TransactionIn(**valid_payload)


def test_batch_size_limits(valid_payload):
    with pytest.raises(ValidationError):
        BatchIn(transactions=[])
    with pytest.raises(ValidationError):
        BatchIn(transactions=[valid_payload] * (MAX_BATCH + 1))
