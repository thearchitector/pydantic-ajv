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


class Filtered(BaseModel):
    fields_: list[Column] = Field(
        alias="fields",
        default=[
            Column(fieldId="text", type_config=TextType(type="text")),
            Column(fieldId="owner", type_config=UserType(type="user")),
        ],
    )
    owner: str | None = None
    single: str | None = None

    @rule
    @classmethod
    def owner_is_user(cls, x: RuleModel) -> Rule:
        users = x.fields_.where(lambda f: f.type_config.type == "user")
        return x.owner.when(str).in_(users.field_id)

    @rule
    @classmethod
    def single_is_single(cls, x: RuleModel) -> Rule:
        singles = x.fields_.where(
            lambda f: (f.multi == False) & (f.field_id != "reserved")
        )
        return x.single.when(str).in_(singles.field_id)


class Content(BaseModel):
    type: Literal["field", "table"]
    id: str


class Page(BaseModel):
    contents: list[Content] = []


class NoOverlap(BaseModel):
    pages: list[Page] = []
    tables: list[Table] = []
    key_ids: list[str] = []

    @rule
    @classmethod
    def page_fields_not_in_tables(cls, x: RuleModel) -> Rule:
        contents = x.pages.contents.where(lambda c: c.type == "field")
        return contents.id.disjoint(x.tables.column_ids)

    @rule
    @classmethod
    def keys_not_in_tables(cls, x: RuleModel) -> Rule:
        return x.key_ids.disjoint(x.tables.column_ids) & x.key_ids.disjoint(["id"])


type Case = tuple[type[BaseModel], list[object], list[object]]

USER = {"fieldId": "a", "type_config": {"type": "user"}, "multi": True}

FIELD_A = {"type": "field", "id": "a"}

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
    ),
    (
        Filtered,
        [
            {"owner": "owner"},
            {"owner": "a", "fields": [USER]},
            {"single": "b", "fields": [USER, {"fieldId": "b"}]},
            {"single": "name", "fields": [{}]},
        ],
        [
            {"owner": "text"},
            {"owner": "a", "fields": [{"fieldId": "a"}]},
            {"owner": "a", "fields": []},
            {"single": "b", "fields": [{"fieldId": "b", "multi": True}]},
            {"single": "reserved", "fields": [{"fieldId": "reserved"}]},
        ],
    ),
    (
        NoOverlap,
        [
            {},
            {"pages": [{"contents": [FIELD_A]}], "tables": [{}]},
            {
                "pages": [{"contents": [{"type": "table", "id": "a"}]}],
                "tables": [{"column_ids": ["a"]}],
            },
            {"key_ids": ["a"], "tables": [{"column_ids": ["b"]}]},
        ],
        [
            {
                "pages": [{}, {"contents": [FIELD_A]}],
                "tables": [{}, {"column_ids": ["b", "a"]}],
            },
            {
                "pages": [{"contents": [{"type": "field", "id": "name"}]}],
                "tables": [{}],
            },
            {"key_ids": ["b", "a"], "tables": [{"column_ids": ["a"]}]},
            {"key_ids": ["id"]},
        ],
    ),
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
