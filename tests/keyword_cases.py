"""Models using custom Ajv keywords, with payloads Pydantic and Ajv both judge.

``test_keywords.py`` validates the payloads with Pydantic. ``js/test.js`` runs this
file for each model's exported schema and validates the same payloads with Ajv.
"""

import json
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, RootModel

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


class Locale(StrEnum):
    EN = "en"
    FR = "fr"


class Localized(RootModel[str | dict[Locale, str]]):
    pass


class Named(BaseModel):
    name: Localized = Localized("unnamed")
    group: str = "main"
    tags: list[str] = []


class Level(BaseModel):
    named: list[Named] = []
    allowed: list[str] = ["main"]


class Outer(BaseModel):
    locale: Locale = Locale.EN
    level: Level = Level()
    groups: list[Named] = [Named()]
    nested: list[Level] = []
    limited: list[str] = []

    @rule(error="every name needs the default locale")
    @classmethod
    def default_locale(cls, x: RuleModel) -> Rule:
        return x.level.named.every(
            lambda n: x.locale.in_(n.name.root.when(dict).keys())
        )

    @rule
    @classmethod
    def nested_groups(cls, x: RuleModel) -> Rule:
        return x.nested.every(
            lambda level: level.named.every(
                lambda n: (
                    n.group.in_(x.groups.group)
                    & n.group.in_(level.allowed)
                    & n.tags.disjoint(x.limited)
                )
            )
        )

    @rule
    @classmethod
    def limited_tags(cls, x: RuleModel) -> Rule:
        used = x.groups.where(lambda g: g.group.in_(x.level.allowed))
        return x.limited.every(lambda tag: tag.in_(used.tags))


class Wrapped(BaseModel):
    outers: dict[str, Outer]


def localized(*locales: str) -> object:
    return {"named": [{"name": dict.fromkeys(locales, "x")}]}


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
    (
        Outer,
        [
            {},
            {"level": localized("en", "fr")},
            {"locale": "fr", "level": localized("fr")},
            {"locale": "fr", "level": {"named": [{"name": "plain"}, {}]}},
            {"nested": [{}, {"named": [{}]}]},
            {
                "groups": [{"group": "a"}],
                "nested": [{"allowed": ["a"], "named": [{"group": "a"}]}],
            },
            {"limited": ["t"], "groups": [{"tags": ["t"]}]},
        ],
        [
            {"level": localized("fr")},
            {"level": localized()},
            {"locale": "fr", "level": localized("en")},
            {"nested": [{}, {"named": [{}, {"group": "a"}]}]},
            {"groups": [{"group": "a"}], "nested": [{"named": [{"group": "a"}]}]},
            {"groups": [], "nested": [{"named": [{}]}]},
            {
                "groups": [{"tags": ["t"]}],
                "limited": ["t"],
                "nested": [{"named": [{"tags": ["u", "t"]}]}],
            },
            {"limited": ["t"], "groups": [{"tags": ["t"], "group": "a"}]},
        ],
    ),
    (
        Wrapped,
        [{"outers": {"a/b~": {"locale": "fr", "level": localized("fr")}}}],
        [{"outers": {"a/b~": {"locale": "fr", "level": localized("en")}}}],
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
