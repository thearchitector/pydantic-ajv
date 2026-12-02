"""Models using custom Ajv keywords, with payloads Pydantic and Ajv both judge.

``test_keywords.py`` validates the payloads with Pydantic. ``js/test.js`` runs this
file for each model's exported schema and validates the same payloads with Ajv.
"""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from pydantic_ajv import NoDataJsonSchema, Rule, RuleModel, rule


class UserType(BaseModel):
    type: Literal["user"]


class TextType(BaseModel):
    type: Literal["text", "number"]


class Column(BaseModel):
    field_id: str = Field(alias="fieldId", default="name")
    type_config: Annotated[UserType | TextType, Field(discriminator="type")] = Field(
        default=TextType(type="text")
    )
    multi: bool = False


class Table(BaseModel):
    column_ids: list[str] = ["name"]


class Section(BaseModel):
    tables: list[Table] | None = None


class Gathered(BaseModel):
    fields_: list[Column] = Field(alias="fields", default=[Column(fieldId="default")])
    sections: list[Section] = []
    key_ids: list[str] = []
    overview: str | None = None
    column: str | None = None

    @rule(error="overview must name a field")
    @classmethod
    def overview_exists(cls, x: RuleModel) -> Rule:
        return x.overview.when(str).in_(x.fields_.field_id) | (x.overview == "status")

    @rule
    @classmethod
    def column_exists(cls, x: RuleModel) -> Rule:
        return x.sections.tables.when(list).column_ids.contains(x.column.when(str))


type Case = tuple[type[BaseModel], list[object], list[object]]

CASES: list[Case] = [
    (
        Gathered,
        [
            {},
            {"overview": None},
            {"overview": "default"},
            {"overview": "status"},
            {"overview": "a", "fields": [{"fieldId": "b"}, {"fieldId": "a"}]},
            {"overview": "name", "fields": [{}]},
            {
                "column": "a",
                "sections": [
                    {"tables": [{"column_ids": []}]},
                    {"tables": None},
                    {"tables": [{"column_ids": ["b"]}, {"column_ids": ["a"]}]},
                ],
            },
            {"column": "name", "sections": [{"tables": [{}]}]},
        ],
        [
            {"overview": "a"},
            {"overview": "a", "fields": []},
            {"overview": "default", "fields": [{"fieldId": "a"}]},
            {"column": "a"},
            {"column": "a", "sections": [{}, {"tables": [{"column_ids": ["b"]}]}]},
        ],
    )
]

if __name__ == "__main__":
    print(
        json.dumps([
            {
                "name": model.__name__,
                "schema": model.model_json_schema(schema_generator=NoDataJsonSchema),
                "valid": valid,
                "invalid": invalid,
            }
            for model, valid, invalid in CASES
        ])
    )
