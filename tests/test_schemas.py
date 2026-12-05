"""Schema contract tests (no model needed)."""
import math

import pytest
from pydantic import ValidationError

from src.serving.schemas import MAX_BATCH, BatchRequest, Transaction

VALID = {"transaction_id": "t1", "Time": 100.0, "Amount": 12.5, **{f"V{i}": 0.1 for i in range(1, 29)}}


def test_valid_payload_parses():
    t = Transaction(**VALID)
    assert t.Amount == 12.5 and t.V28 == 0.1


def test_pca_fields_optional():
    t = Transaction(transaction_id="t", Time=0.0, Amount=1.0)
    assert t.V1 is None


@pytest.mark.parametrize("field,value", [
    ("Amount", "12.5"),        # string, even if numeric-looking
    ("Amount", -1.0),
    ("Time", -3.0),
    ("V1", math.nan),
    ("V2", math.inf),
    ("V3", 1e12),
    ("V4", "abc"),
])
def test_bad_values_rejected(field, value):
    with pytest.raises(ValidationError):
        Transaction(**{**VALID, field: value})


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Transaction(**{**VALID, "merchant": "x"})


@pytest.mark.parametrize("missing", ["transaction_id", "Time", "Amount"])
def test_required_fields(missing):
    with pytest.raises(ValidationError):
        Transaction(**{k: v for k, v in VALID.items() if k != missing})


def test_batch_limits():
    BatchRequest(transactions=[VALID] * MAX_BATCH)
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[VALID] * (MAX_BATCH + 1))
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
