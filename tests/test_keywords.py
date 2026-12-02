"""Pydantic agrees with the payloads that js/test.js checks with Ajv."""

import pytest
from pydantic import BaseModel, ValidationError

from .keyword_cases import CASES


@pytest.mark.parametrize(
    ("model", "valid", "invalid"), CASES, ids=[case[0].__name__ for case in CASES]
)
def test_keyword_cases(
    model: type[BaseModel], valid: list[object], invalid: list[object]
) -> None:
    for payload in valid:
        model.model_validate(payload)
    for payload in invalid:
        with pytest.raises(ValidationError) as error:
            model.model_validate(payload)
        assert error.value.errors()[0]["type"] == "xrule"
