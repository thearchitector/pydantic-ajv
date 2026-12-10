"""Public JSON output contracts, compared with independently authored references."""

import json
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationInfo,
    field_validator,
)
from pydantic.json_schema import JsonSchemaValue

from pydantic_ajv import NoDataJsonSchema, Rule, RuleDefinitionError, RuleModel, rule


def reference(filename: str, case: str | None = None) -> JsonSchemaValue:
    document: object = json.loads(
        (Path(__file__).parent / "fixtures" / "schemas" / filename).read_text()
    )
    assert isinstance(document, dict)
    selected = document if case is None else document[case]
    assert isinstance(selected, dict)
    return selected


@pytest.mark.parametrize(
    ("case", "expression"),
    [
        ("eq", lambda x: x == 2),
        ("ne", lambda x: x != 2),
        ("lt", lambda x: x < 2),
        ("le", lambda x: x <= 2),
        ("gt", lambda x: x > 2),
        ("ge", lambda x: x >= 2),
        ("and", lambda x: (x >= 0) & (x <= 10)),
        ("or", lambda x: (x == 1) | (x == 3)),
        ("membership", lambda x: x.in_([1, 1, 3])),
        ("empty_membership", lambda x: x.in_([])),
        ("large_integer", lambda x: x < 9007199254740993),
    ],
)
def test_root_rules(case: str, expression: Callable[[RuleModel], Rule]) -> None:
    class Value(RootModel[int]):
        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x.root)

    assert Value.model_json_schema() == reference("root_rules.json", case)


@pytest.mark.parametrize(
    ("case", "expression"),
    [
        ("mixed_membership", lambda x: x.in_([1, True, None, "yes"])),
        ("guard", lambda x: x.when(int | float) > 0),
    ],
)
def test_primitive_union_rules(
    case: str, expression: Callable[[RuleModel], Rule]
) -> None:
    class Value(RootModel[int | float | str | bool | None]):
        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x.root)

    assert Value.model_json_schema() == reference("root_rules.json", case)


def test_default_bounds() -> None:
    class Ordered(BaseModel):
        low: int = 2
        high: int = 5

        @rule(error="low must precede high")
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            """Bounds must be ordered."""
            return x.low < x.high

    assert Ordered.model_json_schema() == reference("default_bounds.json")


@pytest.mark.parametrize("validated", [False, True])
def test_nested_default_schema(validated: bool) -> None:
    class Child(BaseModel):
        value: int = Field(alias="v", default=3)

    class Parent(BaseModel):
        child: Child = Field(default={}, validate_default=validated)

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return x.child.value > 3

    # An unvalidated child default is a dict without a value, so its omission is
    # skipped; validated, it is Child(v=3), which fails. An omitted value uses its
    # default, 3, which fails too.
    omitted_child = [{"if": omitted("child"), "then": False}] if validated else []
    assert Parent.model_json_schema()["allOf"] == [
        {
            "title": "check",
            "allOf": [
                {
                    "if": {
                        "type": "object",
                        "properties": {
                            "child": {
                                "type": "object",
                                "properties": {"v": True},
                                "required": ["v"],
                            }
                        },
                        "required": ["child"],
                    },
                    "then": {
                        "type": "object",
                        "properties": {
                            "child": {
                                "type": "object",
                                "properties": {
                                    "v": {"type": "number", "exclusiveMinimum": 3}
                                },
                            }
                        },
                    },
                },
                *omitted_child,
                {
                    "if": {
                        "type": "object",
                        "properties": {
                            "child": {"type": "object", "not": {"required": ["v"]}}
                        },
                        "required": ["child"],
                    },
                    "then": False,
                },
            ],
        }
    ]


@pytest.mark.parametrize(("by_alias", "case"), [(True, "by_alias"), (False, "by_name")])
def test_aliases_and_pointer_escaping(by_alias: bool, case: str) -> None:
    class Aliased(BaseModel):
        low: int = Field(alias="a/b~", title="Lower")
        high: int = Field(validation_alias=AliasChoices("upper", "high"), title="Upper")

        @rule
        @classmethod
        def bounds(cls, x: RuleModel) -> Rule:
            return x.high > x.low

    assert Aliased.model_json_schema(by_alias=by_alias) == reference(
        "aliases.json", case
    )


def test_dynamic_membership() -> None:
    class Member(BaseModel):
        value: int
        allowed: list[int]

        @rule
        @classmethod
        def contains(cls, x: RuleModel) -> Rule:
            return x.value.in_(x.allowed)

    assert Member.model_json_schema() == reference("dynamic_membership.json")


def test_fixed_array_indexes() -> None:
    class Increasing(RootModel[list[int]]):
        @rule
        @classmethod
        def order(cls, x: RuleModel) -> Rule:
            return x.root[0] < x.root[1]

    assert Increasing.model_json_schema() == reference("array_indexes.json")


def test_every_item() -> None:
    class Range(BaseModel):
        low: int
        high: int = 10

    class Ranges(BaseModel):
        ranges: list[Range] = [Range(low=11)]

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.ranges.every(lambda r: r.low < r.high)

    assert Ranges.model_json_schema() == reference("every.json")


def test_outside_values() -> None:
    class Group(BaseModel):
        size: int

    class Groups(BaseModel):
        limit: int = 5
        groups: list[Group]

        @rule
        @classmethod
        def within(cls, x: RuleModel) -> Rule:
            return x.groups.every(lambda g: g.size <= x.limit)

    assert Groups.model_json_schema() == reference("outside.json")


def escaped_item(x: RuleModel) -> Rule:
    items: list[RuleModel] = []
    x.groups.every(lambda g: items.append(g) or g.size > 0)
    return items[0].size > 0


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (
            lambda x: x.groups.every(lambda g: x.groups.every(lambda h: h.size > 0)),
            "can only be compared with a value of the item",
        ),
        (escaped_item, "inside the function it was passed to"),
    ],
    ids=["every", "escaped_item"],
)
def test_outside_values_only_compare(
    expression: Callable[[RuleModel], Rule], message: str
) -> None:
    class Group(BaseModel):
        size: int = 1

    class Outer(BaseModel):
        groups: list[Group]

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x)

    with pytest.raises(RuleDefinitionError, match=message):
        Outer.model_json_schema()


def test_gathered_values() -> None:
    class Entry(BaseModel):
        id: str = Field(alias="entryId")

    class Choice(BaseModel):
        entries: list[Entry] = [Entry(entryId="home")]
        pick: str

        @rule
        @classmethod
        def known(cls, x: RuleModel) -> Rule:
            return x.pick.in_(x.entries.id)

    assert Choice.model_json_schema() == reference("gathered.json")


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (lambda x: x.entries.id.every(lambda i: i != ""), "no single location"),
        (lambda x: x.entries.details.unique_by("id"), "no single location"),
        (
            lambda x: x.picks.every(lambda pick: pick.in_(x.entries.id)),
            "gathered from outside the item",
        ),
    ],
    ids=["every", "unique_by", "item_in_outside_values"],
)
def test_gathered_values_only_hold_a_value(
    expression: Callable[[RuleModel], Rule], message: str
) -> None:
    class Detail(BaseModel):
        id: str

    class Entry(BaseModel):
        id: str
        details: list[Detail]

    class Gathered(BaseModel):
        entries: list[Entry]
        picks: list[str]

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x)

    assert Gathered(entries=[], picks=[])
    with pytest.raises(RuleDefinitionError, match=message):
        Gathered.model_json_schema()


def test_gathered_default_is_compared_where_the_subject_is() -> None:
    class Entry(BaseModel):
        id: str = "home"

    class Choice(BaseModel):
        entries: list[Entry]
        pick: str

        @rule
        @classmethod
        def known(cls, x: RuleModel) -> Rule:
            return x.pick.in_(x.entries.id)

    known = Choice.model_json_schema()["allOf"][0]
    # An entry that omits id holds "home", which only the root can compare with pick.
    assert known["if"] == {"type": "object", "properties": {"pick": {"const": "home"}}}
    omitted = {"type": "object", "not": {"required": ["id"]}}
    contains = known["then"]["then"]["properties"]["entries"]["contains"]
    assert contains["anyOf"][1] == omitted
    assert "anyOf" not in known["else"]["then"]["properties"]["entries"]["contains"]


def test_filtered_values_and_keys() -> None:
    class Entry(BaseModel):
        id: str
        kind: str
        labels: dict[str, str]

    class Choice(BaseModel):
        entries: list[Entry]
        pick: str
        kind: str

        @rule
        @classmethod
        def filtered(cls, x: RuleModel) -> Rule:
            return x.pick.in_(x.entries.where(lambda e: e.kind == "a").id)

        @rule
        @classmethod
        def labelled(cls, x: RuleModel) -> Rule:
            return x.entries.every(lambda e: x.pick.in_(e.labels.keys()))

    filtered, labelled = Choice.model_json_schema()["allOf"]
    # An entry counts when the filter holds for it and its id is the pick.
    assert filtered["then"]["properties"]["entries"]["contains"]["allOf"] == [
        {
            "if": present("kind"),
            "then": {"type": "object", "properties": {"kind": {"const": "a"}}},
        },
        {
            "allOf": [
                present("id"),
                {
                    "type": "object",
                    "properties": {"id": {"const": {"$data": "3/pick"}}},
                },
            ]
        },
    ]
    # No keyword finds a key, so the schema says that not every key differs.
    item = labelled["then"]["then"]["properties"]["entries"]["items"]
    assert item["then"]["properties"]["labels"] == {
        "type": "object",
        "not": {"propertyNames": {"not": {"const": {"$data": "4/pick"}}}},
    }


def test_defaults_filtered_by_outside_values_are_skipped() -> None:
    class Group(BaseModel):
        name: str
        kind: str = "a"

    class Outer(BaseModel):
        kind: str = "a"
        groups: list[Group] = [Group(name="b")]

        @rule
        @classmethod
        def filtered(cls, x: RuleModel) -> Rule:
            named = x.groups.where(lambda g: g.kind == x.kind)
            return named.name.contains("a")

    # Omitting groups leaves the rule unchecked: its default depends on the kind.
    assert "allOf" not in Outer.model_json_schema()["allOf"][0]
    with pytest.raises(ValueError, match="filtered"):
        Outer()


def test_disjoint_arrays() -> None:
    class Table(BaseModel):
        column_ids: list[str]

    class Report(BaseModel):
        tables: list[Table]
        key_ids: list[str]

        @rule
        @classmethod
        def apart(cls, x: RuleModel) -> Rule:
            return x.tables.column_ids.disjoint(x.key_ids)

        @rule
        @classmethod
        def reversed_(cls, x: RuleModel) -> Rule:
            return x.key_ids.disjoint(x.tables.column_ids)

        @rule
        @classmethod
        def literal(cls, x: RuleModel) -> Rule:
            return x.key_ids.disjoint(["id", "id"]) & x.key_ids.disjoint([])

    apart, reversed_, literal = Report.model_json_schema()["allOf"]
    # Every column id of every table is checked against the key ids it can read.
    tables = apart["then"]["properties"]["tables"]
    column_ids = tables["items"]["then"]["properties"]["column_ids"]
    assert column_ids == {
        "type": "array",
        "items": {"not": {"enum": {"$data": "4/key_ids"}}},
    }
    # The gathered side is the one checked, whichever side it was written on.
    assert reversed_["then"] == apart["then"]
    listed, empty = literal["allOf"]
    assert listed["then"]["properties"]["key_ids"] == {
        "type": "array",
        "items": {"not": {"enum": ["id"]}},
    }
    # Nothing is shared with an empty list.
    assert empty["then"]["properties"]["key_ids"] == {"type": "array", "items": True}


@pytest.mark.parametrize(
    "expression",
    [
        lambda x: x.tables.column_ids.disjoint(x.others.column_ids),
        lambda x: x.tables.every(lambda t: t.column_ids.disjoint(x.others.column_ids)),
    ],
    ids=["both_gathered", "gathered_outside"],
)
def test_disjoint_gathers_one_array(expression: Callable[[RuleModel], Rule]) -> None:
    class Table(BaseModel):
        column_ids: list[str]

    class Report(BaseModel):
        tables: list[Table]
        others: list[Table]
        key_ids: list[str]

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x)

    assert Report(tables=[], others=[], key_ids=[])
    with pytest.raises(RuleDefinitionError, match="disjoint can gather the values"):
        Report.model_json_schema()


def test_no_data_export() -> None:
    class Positive(BaseModel):
        low: int

        @rule
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.low > 0

    class Ordered(BaseModel):
        low: int
        high: int

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.low < x.high

    class Parent(BaseModel):
        child: Ordered

    assert (
        Positive.model_json_schema(schema_generator=NoDataJsonSchema)
        == Positive.model_json_schema()
    )
    for model in (Ordered, Parent):
        with pytest.raises(RuleDefinitionError, match=r"'ordered' compares fields"):
            model.model_json_schema(schema_generator=NoDataJsonSchema)


def test_no_data_export_tells_a_field_named_data_from_a_reference() -> None:
    class Named(BaseModel):
        value: int = Field(alias="$data")
        limit: int = 10

        @rule
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.value > 0

    class Compared(Named):
        @rule
        @classmethod
        def limited(cls, x: RuleModel) -> Rule:
            return x.value < x.limit

    # The property is named $data; nothing reads a value through a reference.
    schema = Named.model_json_schema(schema_generator=NoDataJsonSchema)
    assert schema == Named.model_json_schema()
    assert schema["allOf"][0]["then"]["properties"] == {
        "$data": {"type": "number", "exclusiveMinimum": 0}
    }
    with pytest.raises(RuleDefinitionError, match=r"'limited' compares fields"):
        Compared.model_json_schema(schema_generator=NoDataJsonSchema)


def test_unique_properties_with_aliases() -> None:
    class Item(BaseModel):
        id: str = Field(alias="itemId")

    class Items(RootModel[list[Item]]):
        @rule(error="IDs must be unique")
        @classmethod
        def ids(cls, x: RuleModel) -> Rule:
            return x.root.unique_by("id")

    assert Items.model_json_schema() == reference("unique_properties.json")


def test_nested_model_in_unruled_parent() -> None:
    class Amount(RootModel[int]):
        @rule
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.root > 0

    class Parent(BaseModel):
        amount: Amount

    assert Parent.model_json_schema() == reference("nested.json")


def test_recursive_model() -> None:
    class Node(BaseModel):
        value: int
        child: "Node | None" = None

        @rule
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.value > 0

    assert Node.model_json_schema() == reference("recursive.json")


def test_empty_key_pointer() -> None:
    class EmptyKey(RootModel[dict[str, int]]):
        @rule
        @classmethod
        def same(cls, x: RuleModel) -> Rule:
            return x.root["left"] == x.root[""]

    assert EmptyKey.model_json_schema() == reference("empty_key.json")


@pytest.mark.parametrize(("case", "expression"), [("ne", lambda x: x["a"] != 1)])
def test_missing_operand_inequality(
    case: str, expression: Callable[[RuleModel], Rule]
) -> None:
    class Missing(RootModel[dict[str, int]]):
        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x.root)

    assert Missing.model_json_schema() == reference("missing.json", case)


@pytest.mark.parametrize(
    ("case", "options"),
    [
        ("docstring", {}),
        ("explicit", {"description": "Explicit description"}),
        ("empty", {"description": "", "error": ""}),
        ("escaped", {"error": "literal ${value}"}),
    ],
)
def test_annotations(case: str, options: dict[str, str]) -> None:
    class Value(RootModel[int]):
        @rule(description=options.get("description"), error=options.get("error"))
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            """Must be positive.

            Documented separately from the error.
            """
            return x.root > 0

    assert Value.model_json_schema() == reference("annotations.json", case)


def test_serialization_schema_omits_rules() -> None:
    class Value(RootModel[int]):
        @rule(error="positive only")
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.root > 0

    assert Value.model_json_schema(mode="serialization") == {
        "title": "Value",
        "type": "integer",
    }


def test_discriminator_guard_preserves_base_union() -> None:
    class Number(BaseModel):
        kind: Literal["number"]
        value: int = -1

    class Text(BaseModel):
        kind: Literal["text"]
        text: str

    class Choice(BaseModel):
        child: Annotated[Number | Text, Field(discriminator="kind")]

        @rule
        @classmethod
        def positive_number(cls, x: RuleModel) -> Rule:
            return x.child.when(Number).value > 0

    assert Choice.model_json_schema() == reference("discriminator_guard.json")


def test_rules_are_independently_required() -> None:
    class Value(RootModel[int]):
        @rule(error="Must be positive")
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.root > 0

        @rule(error="Must be below ten")
        @classmethod
        def bounded(cls, x: RuleModel) -> Rule:
            return x.root < 10

    assert Value.model_json_schema() == reference("independent_rules.json")


def default_branches(model: type[BaseModel]) -> list[JsonSchemaValue]:
    """The branches a model's only rule adds for omitted fields."""
    fragment = model.model_json_schema()["allOf"][0]
    branches = fragment.get("allOf", [fragment])
    assert all("if" in branch for branch in branches)
    return branches[1:]


def omitted(*names: str) -> JsonSchemaValue:
    required = [{"required": [name]} for name in names]
    return {
        "type": "object",
        "not": required[0] if len(required) == 1 else {"anyOf": required},
    }


def under(key: str, leaf: JsonSchemaValue) -> JsonSchemaValue:
    return {"type": "object", "properties": {key: leaf}, "required": [key]}


def test_defaults_without_a_known_value_are_skipped() -> None:
    class Defaults(BaseModel):
        model_config = ConfigDict(validate_default=True)
        invalid: int = "nine"  # type: ignore[assignment]
        produced: int = Field(default_factory=lambda data: 9)
        negative: int = Field(default=9, validation_alias=AliasPath("a", -1))
        limit: int

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return (
                (x.invalid < x.limit) & (x.produced < x.limit) & (x.negative < x.limit)
            )

    # Each omission still skips its check, so Ajv stays more lenient.
    assert "not" not in json.dumps(Defaults.model_json_schema()["allOf"])


@pytest.mark.parametrize(
    "expression",
    [lambda x: x.value < x.limit, lambda x: x.value < 5],
    ids=["reference", "literal"],
)
def test_unserializable_defaults_are_skipped(
    expression: Callable[[RuleModel], Rule],
) -> None:
    sentinel = object()

    class Sentinel(BaseModel):
        value: int = sentinel  # type: ignore[assignment]
        limit: int

        @rule
        @classmethod
        def check(cls, x: RuleModel) -> Rule:
            return expression(x)

    # Like Pydantic, which warns and leaves the default out, export still works.
    with pytest.warns(UserWarning, match="not JSON serializable"):
        assert default_branches(Sentinel) == []


def test_validated_defaults_reading_validation_info_are_skipped() -> None:
    class Bounds(BaseModel):
        low: int
        high: int = Field(default=0, validate_default=True)

        @field_validator("high")
        @classmethod
        def above_low(cls, value: int, info: ValidationInfo) -> int:
            return value or info.data["low"] + 1

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.low < x.high

    # The default depends on low, so it has no value known at export.
    assert Bounds(low=50).high == 51
    assert default_branches(Bounds) == []


def test_empty_validation_alias() -> None:
    class Bounds(BaseModel):
        low: int = Field(default=10, validation_alias="")
        high: int

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.low <= x.high

    # "" is the only input name, so the default applies when "" is absent.
    assert Bounds.model_validate({"": 1, "high": 5}).low == 1
    assert default_branches(Bounds) == [
        {
            "if": {"allOf": [omitted(""), present("high")]},
            "then": {
                "type": "object",
                "properties": {"high": {"type": "number", "minimum": 10}},
            },
        }
    ]


def test_produced_validated_and_nested_defaults() -> None:
    class Defaults(BaseModel):
        produced: int = Field(default_factory=lambda: 9)
        validated: int = Field(default="4", validate_default=True)
        nested: int = Field(default=9, validation_alias=AliasPath("a", 0, "b"))

        @field_validator("validated")
        @classmethod
        def double(cls, value: int) -> int:
            return value * 2

        @rule
        @classmethod
        def produced_small(cls, x: RuleModel) -> Rule:
            return x.produced < 5

        @rule
        @classmethod
        def validated_large(cls, x: RuleModel) -> Rule:
            return x.validated > 6

        @rule
        @classmethod
        def nested_small(cls, x: RuleModel) -> Rule:
            return x.nested < 5

    produced, validated, nested = Defaults.model_json_schema()["allOf"]
    # The factory produces 9, which fails.
    assert produced["allOf"][1] == {"if": omitted("produced"), "then": False}
    # "4" validates to 8, which passes and needs no branch.
    assert "allOf" not in validated
    # Pydantic reads nested from a[0].b, so that path must not resolve.
    assert nested["allOf"][1] == {
        "if": {
            "type": "object",
            "not": {
                "required": ["a"],
                "properties": {
                    "a": {
                        "type": "array",
                        "prefixItems": [
                            {
                                "type": "object",
                                "properties": {"b": True},
                                "required": ["b"],
                            }
                        ],
                        "minItems": 1,
                    }
                },
            },
        },
        "then": False,
    }


def test_validated_defaults_in_recursive_models() -> None:
    class Node(BaseModel):
        value: int = Field(default="2", validate_default=True)
        child: "Node | None" = None

        @field_validator("value")
        @classmethod
        def negate(cls, value: int) -> int:
            return -value

        @rule
        @classmethod
        def positive(cls, x: RuleModel) -> Rule:
            return x.value > 0

    # Recursive models keep their fields behind a definition reference; "2"
    # still validates to -2, which fails.
    branches = Node.model_json_schema()["$defs"]["Node"]["allOf"][0]["allOf"]
    assert branches[1] == {"if": omitted("value"), "then": False}


def test_omitted_parents_use_their_defaults() -> None:
    class Leaf(BaseModel):
        value: int = Field(alias="v", default=4)

    class Middle(BaseModel):
        leaf: Leaf = Leaf(v=1)

    class Root(BaseModel):
        middle: Middle = Middle()

        @rule
        @classmethod
        def large(cls, x: RuleModel) -> Rule:
            return x.middle.leaf.value > 2

    # middle and leaf default to a value of 1, which fails; v defaults to 4, which
    # passes and needs no branch.
    assert default_branches(Root) == [
        {"if": omitted("middle"), "then": False},
        {"if": under("middle", omitted("leaf")), "then": False},
    ]


def test_static_guards_and_json_values() -> None:
    class Kind(StrEnum):
        A = "a"
        B = "b"

    class Child(BaseModel):
        value: int = 4

    class Example(BaseModel):
        child: Child | None = None
        kind: Kind = Kind.B
        expected: str

        @rule
        @classmethod
        def large(cls, x: RuleModel) -> Rule:
            return x.child.when(Child).value > 5

    class Matching(Example):
        @rule
        @classmethod
        def matching(cls, x: RuleModel) -> Rule:
            return x.kind == x.expected

    # A null child fails the guard, so only an omitted value needs a branch.
    guard = under("child", {"type": "object"})
    assert default_branches(Example) == [
        {"if": {"allOf": [under("child", omitted("value")), guard]}, "then": False}
    ]
    matching = Matching.model_json_schema()["allOf"][1]["allOf"][1]
    assert matching == {
        "if": {
            "allOf": [
                omitted("kind"),
                {
                    "type": "object",
                    "properties": {"expected": True},
                    "required": ["expected"],
                },
            ]
        },
        "then": {"type": "object", "properties": {"expected": {"const": "b"}}},
    }


def present(key: str) -> JsonSchemaValue:
    return {"type": "object", "properties": {key: True}, "required": [key]}


def test_defaults_cover_every_input_name() -> None:
    class Bounds(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        low: int = Field(alias="lo", default=7)
        high: int = Field(
            validation_alias=AliasChoices("upper", AliasPath("high")), default=3
        )

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.low < x.high

    # Pydantic reads each field from any of its names, so all must be absent.
    assert default_branches(Bounds) == [
        {
            "if": {"allOf": [omitted("high", "upper"), present("lo")]},
            "then": {
                "type": "object",
                "properties": {"lo": {"type": "number", "exclusiveMaximum": 3}},
            },
        },
        {
            "if": {"allOf": [omitted("lo", "low"), present("upper")]},
            "then": {
                "type": "object",
                "properties": {"upper": {"type": "number", "exclusiveMinimum": 7}},
            },
        },
        {
            "if": {"allOf": [omitted("lo", "low"), omitted("high", "upper")]},
            "then": False,
        },
    ]


def test_default_collections() -> None:
    class Item(BaseModel):
        sku: str

    class Cart(BaseModel):
        items: list[Item] = [Item(sku="a"), Item(sku="a")]

        @rule
        @classmethod
        def unique(cls, x: RuleModel) -> Rule:
            return x.items.unique_by("sku")

    class Tagged(BaseModel):
        tags: list[str] = ["x"]
        primary: str = "y"

        @rule
        @classmethod
        def tagged(cls, x: RuleModel) -> Rule:
            return x.primary.in_(x.tags)

    assert default_branches(Cart) == [{"if": omitted("items"), "then": False}]
    assert default_branches(Tagged) == [
        {
            "if": {"allOf": [omitted("tags"), present("primary")]},
            "then": {"type": "object", "properties": {"primary": {"enum": ["x"]}}},
        },
        {
            "if": {"allOf": [omitted("primary"), present("tags")]},
            "then": {
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "minItems": 1, "contains": {"const": "y"}}
                },
            },
        },
        {"if": {"allOf": [omitted("primary"), omitted("tags")]}, "then": False},
    ]


def test_required_operand_with_a_defaulted_field() -> None:
    class Bounds(BaseModel):
        low: int = 10
        high: int

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.low <= x.high

    # An omitted low is checked as 10 <= high, so the result doesn't depend on
    # whether Ajv's useDefaults has inserted it yet. high is required and has no
    # default, so it needs no branch.
    assert Bounds.model_json_schema()["allOf"] == [
        {
            "title": "ordered",
            "allOf": [
                {
                    "if": {"allOf": [present("low"), present("high")]},
                    "then": {
                        "type": "object",
                        "properties": {
                            "low": {"type": "number", "maximum": {"$data": "1/high"}}
                        },
                    },
                },
                {
                    "if": {"allOf": [omitted("low"), present("high")]},
                    "then": {
                        "type": "object",
                        "properties": {"high": {"type": "number", "minimum": 10}},
                    },
                },
            ],
        }
    ]


def test_missing_dictionary_keys_skip_the_check() -> None:
    class Budget(BaseModel):
        limits: dict[str, int]

        @rule
        @classmethod
        def ordered(cls, x: RuleModel) -> Rule:
            return x.limits["low"] <= x.limits["high"]

    # Dictionary keys have no defaults: the check applies only when both exist,
    # and a document missing either matches no branch and passes.
    assert Budget.model_json_schema()["allOf"] == [
        {
            "title": "ordered",
            "if": {
                "allOf": [
                    under("limits", present("low")),
                    under("limits", present("high")),
                ]
            },
            "then": {
                "type": "object",
                "properties": {
                    "limits": {
                        "type": "object",
                        "properties": {
                            "low": {
                                "type": "number",
                                "maximum": {"$data": "2/limits/high"},
                            }
                        },
                    }
                },
            },
        }
    ]
